"""Fit the frozen matrix and strictly restore all four weights before TEST labels."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from cipher_lab.artifacts import RunStore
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
    from .data import Panel


class TransferEngine(Engine, Protocol):
    def activate(self) -> None: ...


def _predict(engine: TransferEngine, test: Panel, meter: Meter) -> Floats:
    logits = np.empty((len(test), config.WIDTH), dtype=np.float32)
    for at in batch_indices(len(test), config.BATCH_SIZE):
        meter.check()
        inputs, labels = test.batch(at)
        if inputs.shape != (len(at), config.WIDTH) or labels.shape != inputs.shape:
            raise ValueError('invalid transfer TEST batch shape')
        logits[at] = predict_batch(engine, inputs, labels, meter)
    logits.setflags(write=False)
    return logits


def run[Prefix](
    meter: Meter, store: RunStore, summary: dict[str, object], *,
    gate: Callable[[Meter], None], load_prefix: Callable[[], Mapping[str, Prefix]],
    make_panels: Callable[[Meter], Callable[[int, str], Panel]],
    make: Callable[[str, Mapping[str, Prefix] | None, dict[str, object]], TransferEngine],
    measure: Callable[[Labels, Mapping[str, Floats], Labels], dict[str, object]],
) -> None:
    arms: dict[str, dict[str, object]] = {}
    panel_ids: dict[str, dict[str, object]] = {}
    summary.update(method=config.METHOD, key_id=config.KEY_ID, key_batch_id=config.KEY_BATCH_ID,
                   key_batch_sha256=config.KEY_BATCH_SHA256, retry_count=0, active_slot=None,
                   active_panel=None, arms=arms, panel_identities=panel_ids, test_admitted=False,
                   dev_selections=0)
    store._failure_evidence_key = 'arms'
    store._failure_counts_supplier = meter.snapshot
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

    mark('WARM_SOURCE')
    assert_source(store)
    _checked_counts(meter, config.counts())
    prefix = load_prefix()
    _checked_counts(meter, config.counts())
    summary['warm_source'] = {**config.warm_source(), 'verified': True}

    mark('KAT')
    assert_source(store)
    gate(meter)
    kat_counts = config.counts(kat=True)
    _checked_counts(meter, kat_counts)
    summary['public_kat'] = 'PASSED'
    mark('PANELS')
    assert_source(store)
    label = make_panels(meter)
    _checked_counts(meter, kat_counts)

    plaintext_ids: dict[str, str] = {}

    def panel(rounds: int, split: str, *, fits: int, train_panels: int,
              test_panels: int = 0, predictions: int = 0) -> Panel:
        summary.update(active_slot=None, active_panel={'rounds': rounds, 'split': split})
        mark(f'{split.upper()}_LABELS')
        assert_source(store)
        result = label(rounds, split)
        rows = config.TRAIN_ROWS if split == 'train' else config.TEST_ROWS
        if len(result) != rows or result.labels.shape != (rows, config.WIDTH):
            raise ValueError('invalid transfer panel shape')
        plaintext = result.plaintext_sha256
        if plaintext_ids.setdefault(split, plaintext) != plaintext:
            raise ValueError('transfer plaintext order differs across rounds')
        _checked_counts(meter, config.counts(fits, kat=True, train_panels=train_panels,
                                            test_panels=test_panels, predictions=predictions))
        summary[f'{split}_plaintext_sha256'] = plaintext
        panel_ids.setdefault(str(rounds), {}).update({
            f'{split}_rows': rows, f'{split}_plaintext_sha256': plaintext,
            f'{split}_label_sha256': result.label_sha256,
            f'{split}_panel_sha256': result.panel_sha256,
        })
        summary['active_panel'] = None
        mark(f'{split.upper()}_LABELS_VERIFIED')
        return result

    trains: dict[int, Panel] = {}
    prepared: dict[str, tuple[TransferEngine, Best]] = {}
    for fits, (slot, (rounds, kind)) in enumerate(config.ARMS.items()):
        if rounds not in trains:
            trains[rounds] = panel(rounds, 'train', fits=fits, train_panels=len(trains) + 1)
        arm: dict[str, object] = {
            'slot': slot, 'rounds': rounds, 'arm': kind, 'init_seed': config.INIT_SEED,
            'epochs_completed': 0, 'fit_attempted': False, 'fit_completed': False,
            'best_reloaded': False, 'test_activated': False,
        }
        if kind == 'warm':
            arm['warm_source_sha256'] = config.WARM_SOURCE_SHA256
        arms[slot] = arm
        summary['active_slot'] = slot
        mark('MODEL')
        assert_source(store)
        engine = make(slot, prefix if kind == 'warm' else None, arm)
        if any(engine is previous for previous, _ in prepared.values()):
            raise ValueError('transfer arms require independent engines')
        before = _checked_counts(meter, config.counts(fits, kat=True, train_panels=len(trains)))
        arm['fit_attempted'] = True
        mark('FIT')
        best = fit_final(trains[rounds], engine, order, slot, arm, summary, settings, meter, store,
                         phase=phase)
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete transfer fit')
        after = _checked_counts(meter, config.counts(fits + 1, kat=True, train_panels=len(trains)))
        prepared[slot] = engine, best
        arm.update(fit_completed=True, prepared_counts={
            key: cast(int, after[key]) - cast(int, value)
            for key, value in before.items() if key.startswith(('attempted_', 'completed_'))
        })
        mark('FIT_COMPLETE')
    del engine, prefix

    for slot, (engine, best) in prepared.items():
        summary['active_slot'] = slot
        reload_best(engine, best, arms[slot], summary, settings.checkpoint_bytes, meter, store,
                    phase=phase)
    del engine
    if not all(arms[slot]['fit_completed'] is True and arms[slot]['best_reloaded'] is True
               for slot in config.SLOTS):
        raise ValueError('must complete and strictly restore all four fits before TEST')

    results: dict[str, object] = {}
    for index, rounds in enumerate(config.ROUNDS):
        slots = tuple(slot for slot, (depth, _) in config.ARMS.items() if depth == rounds)
        for slot in slots:
            summary['active_slot'] = slot
            mark('TEST_ACTIVATE')
            assert_source(store)
            prepared[slot][0].activate()
            meter.check()
            arms[slot]['test_activated'] = True
        summary['test_admitted'] = True
        test = panel(rounds, 'test', fits=len(config.SLOTS), train_panels=len(config.ROUNDS),
                     test_panels=index + 1, predictions=2 * index)
        logits: dict[str, Floats] = {}
        for slot in slots:
            summary['active_slot'] = slot
            phase('TEST_FORWARD')
            assert_source(store)
            logits[slot] = _predict(prepared.pop(slot)[0], test, meter)
        summary['active_slot'] = None
        mark('TEST_SCORE')
        assert_source(store)
        result = measure(trains.pop(rounds).labels, logits, test.labels)
        del logits, test
        meter.check()
        counts = _checked_counts(meter, config.counts(
            len(config.SLOTS), kat=True, train_panels=len(config.ROUNDS),
            test_panels=index + 1, predictions=2 * (index + 1),
        ))
        results[str(rounds)] = result
        summary['test'] = results
        phase('TEST_SCORED')
        store.write_snapshot({'summary': summary, 'counts': counts})

    phase('FINALIZE')
    assert_source(store)
    expected = config.counts(len(config.SLOTS), kat=True, train_panels=len(config.ROUNDS),
                             test_panels=len(config.ROUNDS), predictions=len(config.SLOTS))
    counts = _checked_counts(meter, expected)
    terminal = {**summary, 'phase': 'COMPLETE', 'work': config.work_summary(counts, arms)}
    meter.check()
    store.finalize({'status': 'SUCCEEDED', 'summary': terminal, 'counts': counts})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..present64_frontier.data import gate
    from ..present_r3_key_control.runtime import configure
    from . import data, runtime, score

    device = torch.device(config.GPU_DEVICE)
    summary['runtime'] = configure(device)
    run(meter, store, summary, gate=gate, load_prefix=runtime.load_prefix,
        make_panels=data.production, make=runtime.engine_factory(device), measure=score.measure)
