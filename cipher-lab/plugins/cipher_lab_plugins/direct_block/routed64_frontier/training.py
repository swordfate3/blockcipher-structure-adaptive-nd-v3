"""Own the TRAIN, strict CPU reload, and serial TEST barriers for the fixed matrix."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Protocol

import numpy as np

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, RunStore, _encode
from cipher_lab.execution import Meter

from ..fit import (
    Best,
    Engine,
    FitSettings,
    Floats,
    Labels,
    assert_source,
    batch_indices,
    fit_final,
    predict_batch,
    reload_best,
    seeded_order,
)
from ..present_r3_key_control.training import _checked_counts
from . import config

if TYPE_CHECKING:
    from ..present_r45_transfer.data import Panel


class Panels(Protocol):
    @property
    def audit(self) -> Mapping[str, object]: ...

    def panel(self, slot: str, split: str) -> Panel: ...


class RoutedEngine(Engine, Protocol):
    def activate(self) -> None: ...


def _predict(engine: RoutedEngine, test: Panel, meter: Meter, batch_size: int) -> Floats:
    logits = np.empty((len(test), config.WIDTH), dtype=np.float32)
    for at in batch_indices(len(test), batch_size):
        meter.check()
        inputs, labels = test.batch(at)
        if inputs.shape != (len(at), config.WIDTH) or labels.shape != inputs.shape:
            raise ValueError('invalid TEST batch shape')
        logits[at] = predict_batch(engine, inputs, labels, meter)
    logits.setflags(write=False)
    return logits


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], make_panels: Callable[[Meter], Panels],
        make: Callable[[str, dict[str, object]], RoutedEngine],
        measure: Callable[[str, Labels, Floats, Labels], dict[str, object]],
        aggregate: Callable[[Mapping[str, object]], dict[str, object]]) -> None:
    arms: dict[str, dict[str, object]] = {}
    results: dict[str, object] = {}
    activated: dict[str, bool] = {}
    test_summary: dict[str, object] = {'keys': results, 'activated': activated, 'boundary': None}
    summary.update(arms=arms, test=test_summary, active_slot=None)
    store._failure_evidence_key = 'test'
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    order = seeded_order(config.TRAIN_ROWS, config.ORDER_SEED)

    def phase(name: str) -> None:
        summary['phase'] = name

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})
        meter.check()

    def check() -> None:
        meter.check()
        assert_source(store)
        meter.check()

    mark('KAT')
    check()
    _checked_counts(meter, config.counts())
    gate(meter)
    check()
    baseline = config.counts(kat=True)
    _checked_counts(meter, baseline)
    summary['public_kat'] = 'PASSED'
    mark('PANELS')
    panels = make_panels(meter)
    check()
    _checked_counts(meter, baseline)
    summary['panel'] = dict(panels.audit)
    plaintext_ids: dict[str, str] = {}

    def load(slot: str, split: str) -> Panel:
        check()
        panel = panels.panel(slot, split)
        check()
        rows = config.TRAIN_ROWS if split == 'train' else config.TEST_ROWS
        if len(panel) != rows or panel.labels.shape != (rows, config.WIDTH):
            raise ValueError('invalid Routed64 panel shape')
        plaintext = panel.plaintext_sha256
        if plaintext_ids.setdefault(split, plaintext) != plaintext:
            raise ValueError('inconsistent shared plaintext panel')
        summary[f'{split}_plaintext_sha256'] = plaintext
        arms[slot][f'{split}_label_sha256'] = panel.label_sha256
        return panel

    trains: dict[str, Labels] = {}
    prepared: dict[str, RoutedEngine] = {}
    checkpoints: dict[str, Best] = {}
    for finished, slot in enumerate(config.SLOTS):
        cipher, rounds, key = config.CELLS[slot]
        arm: dict[str, object] = {
            'slot': slot, 'cipher': cipher, 'rounds': rounds, 'key': key,
            'init_seed': config.INIT_SEED, 'epochs_completed': 0, 'fit_attempted': False,
            'fit_completed': False, 'best_reloaded': False, 'test_activated': False,
        }
        arms[slot] = arm
        summary['active_slot'] = slot
        mark('TRAIN_LABELS')
        train = load(slot, 'train')
        _checked_counts(meter, config.counts(finished, kat=True, train_panels=finished + 1))
        mark('MODEL')
        check()
        engine = make(slot, arm)
        if any(engine is previous for previous in prepared.values()):
            raise ValueError('Routed64 requires independent engines')
        check()
        arm['fit_attempted'] = True
        mark('FIT')
        best = fit_final(train, engine, order, slot, arm, summary, settings, meter, store,
                         phase=phase)
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete Routed64 fit')
        _checked_counts(meter, config.counts(finished + 1, kat=True, train_panels=finished + 1))
        arm['fit_completed'] = True
        mark('FIT_COMPLETE')
        # restore() drops accelerator training state and strictly restores on CPU.
        reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store,
                    phase=phase)
        prepared[slot], checkpoints[slot] = engine, best
        trains[slot] = train.labels
        del engine, train

    summary['active_slot'] = None
    mark('TEST_BARRIER')
    if tuple(prepared) != config.SLOTS or not all(
        arms[slot]['fit_completed'] is True and arms[slot]['best_reloaded'] is True
        for slot in config.SLOTS
    ):
        raise ValueError('all final checkpoints must be strictly restored before TEST')
    # The earliest slot may have been restored hours ago. Recheck persisted bytes
    # through the live owner once more before opening any TEST panel.
    for slot, (ref, digest) in checkpoints.items():
        summary['active_slot'] = slot
        meter.check()
        store.read_model(ref, digest, settings.checkpoint_bytes)
    check()
    summary['test_admitted'] = True

    fits = len(config.SLOTS)
    for index, slot in enumerate(config.SLOTS):
        summary['active_slot'] = slot
        mark('TEST_ACTIVATE')
        check()
        engine = prepared.pop(slot)
        engine.activate()
        phase('TEST_LABELS')
        test = load(slot, 'test')
        _checked_counts(meter, config.counts(fits, kat=True, train_panels=fits,
                                            test_panels=index + 1, predictions=index))
        phase('TEST_FORWARD')
        logits = _predict(engine, test, meter, settings.batch_size)
        del engine
        phase('TEST_SCORE')
        check()
        result = measure(config.CELLS[slot][0], trains.pop(slot), logits, test.labels)
        del logits, test
        check()
        counts = _checked_counts(meter, config.counts(fits, kat=True, train_panels=fits,
                                                      test_panels=index + 1, predictions=index + 1))
        arms[slot]['test_activated'] = activated[slot] = True
        results[slot] = result
        if len(_encode({'test': test_summary})) > _MAX_FAILURE_EVIDENCE:
            raise ValueError('TEST evidence exceeds the RunStore failure record ceiling')
        phase('TEST_SCORED')
        store.write_snapshot({'summary': summary, 'counts': counts})

    summary['active_slot'] = None
    phase('FINALIZE')
    check()
    boundary = aggregate(results)
    check()
    expected = config.counts(fits, kat=True, train_panels=fits, test_panels=fits, predictions=fits)
    counts = _checked_counts(meter, expected)
    terminal = {**summary, 'phase': 'COMPLETE', 'test': {**test_summary, 'boundary': boundary},
                'work': config.work_summary(counts, arms)}
    store.finalize({'status': 'SUCCEEDED', 'summary': terminal, 'counts': counts})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    assert_source(store)
    import torch

    from ..present_r3_key_control.runtime import configure
    from . import data, geometry, model, runtime, score

    assert_source(store)
    meter.check()
    device = torch.device(config.GPU_DEVICE)
    summary['runtime'] = configure(device)
    assert_source(store)
    run(meter, store, summary, gate=data.gate, make_panels=data.production,
        make=runtime.engine_factory(device, build=model.build, wiring_sha=geometry.wiring_sha),
        measure=score.measure, aggregate=score.aggregate)
