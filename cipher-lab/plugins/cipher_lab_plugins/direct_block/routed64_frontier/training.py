"""Own each fixed slot's TRAIN, strict CPU reload, and committed TEST."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, RunStore, _encode
from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import Counts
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
    """Provide panels and public audit fields, including the verified archive SHA-256."""

    @property
    def audit(self) -> Mapping[str, object]: ...

    def panel(self, slot: str, split: str) -> Panel: ...


class RoutedEngine(Engine, Protocol):
    def activate(self) -> None: ...


class RunRecipe(Protocol):
    SLOTS: tuple[str, ...]
    CELLS: dict[str, tuple[str, int, int]]
    EPOCHS: int
    BATCH_SIZE: int
    CHECKPOINT_BYTES: int
    TRAIN_ROWS: int
    TEST_ROWS: int
    WIDTH: int
    ORDER_SEED: int
    INIT_SEED: int

    def counts(self, fits: int = 0, *, kat: bool = False, train_panels: int = 0,
               test_panels: int = 0, predictions: int = 0) -> Counts: ...

    def work_summary(self, actual: Mapping[str, object], arms: Mapping[str, object], *,
                     test_forwards: Mapping[str, int]) -> dict[str, object]: ...


def _predict(engine: RoutedEngine, test: Panel, meter: Meter, batch_size: int,
             width: int) -> Floats:
    logits = np.empty((len(test), width), dtype=np.float32)
    for at in batch_indices(len(test), batch_size):
        meter.check()
        inputs, labels = test.batch(at)
        if inputs.shape != (len(at), width) or labels.shape != inputs.shape:
            raise ValueError('invalid TEST batch shape')
        logits[at] = predict_batch(engine, inputs, labels, meter)
    logits.setflags(write=False)
    return logits


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], make_panels: Callable[[Meter], Panels],
        make: Callable[[str, dict[str, object]], RoutedEngine],
        measure: Callable[[str, Labels, Floats, Labels], dict[str, object]] | None = None,
        aggregate: Callable[[Mapping[str, object]], dict[str, object]],
        test_forwards: dict[str, int], recipe: RunRecipe = config,
        measure_slot: Callable[[str, str, Labels, Floats, Labels],
                               dict[str, object]] | None = None,
        audit_panel: Callable[[str, Literal['train', 'test'], Panel, dict[str, object]],
                              None] | None = None,
        before_finalize: Callable[[dict[str, object]], None] | None = None) -> None:
    if (measure is None) == (measure_slot is None):
        raise ValueError('provide exactly one TEST scorer')
    arms: dict[str, dict[str, object]] = {}
    checkpoints: dict[str, Best] = {}
    results: dict[str, object] = {}
    activated: dict[str, bool] = {}
    test_summary: dict[str, object] = (
        dict(cast(Mapping[str, object], summary.get('test', {}))) if audit_panel is not None else {}
    )
    test_summary.update(keys=results, activated=activated, boundary=None)
    summary.update(arms=arms, test=test_summary, active_slot=None, test_admitted=False)
    store._failure_evidence_key = 'test'
    settings = FitSettings(recipe.EPOCHS, recipe.BATCH_SIZE, recipe.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    order = seeded_order(recipe.TRAIN_ROWS, recipe.ORDER_SEED)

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

    def mark_test(name: str, counts: Mapping[str, object]) -> None:
        phase(name)
        if len(_encode({'test': test_summary})) > _MAX_FAILURE_EVIDENCE:
            raise ValueError('TEST evidence exceeds the RunStore failure record ceiling')
        meter.check()
        store.write_snapshot({'summary': summary, 'counts': counts})
        meter.check()

    def verify_checkpoints() -> None:
        check()
        for ref, digest in checkpoints.values():
            meter.check()
            store.read_model(ref, digest, settings.checkpoint_bytes)
        check()

    mark('KAT')
    check()
    _checked_counts(meter, recipe.counts())
    gate(meter)
    check()
    baseline = recipe.counts(kat=True)
    _checked_counts(meter, baseline)
    summary['public_kat'] = 'PASSED'
    mark('PANELS')
    panels = make_panels(meter)
    check()
    _checked_counts(meter, baseline)
    audit = dict(panels.audit)
    summary['panel'] = audit
    # Compact failures keep the committed TEST field and its archive binding.
    test_summary['key_archive_sha256'] = audit['key_archive_sha256']
    plaintext_ids: dict[str, str] = {}

    def load(slot: str, split: Literal['train', 'test']) -> Panel:
        check()
        panel = panels.panel(slot, split)
        check()
        rows = recipe.TRAIN_ROWS if split == 'train' else recipe.TEST_ROWS
        if len(panel) != rows or panel.labels.shape != (rows, recipe.WIDTH):
            raise ValueError('invalid Routed64 panel shape')
        plaintext = panel.plaintext_sha256
        if plaintext_ids.setdefault(split, plaintext) != plaintext:
            raise ValueError('inconsistent shared plaintext panel')
        summary[f'{split}_plaintext_sha256'] = plaintext
        if audit_panel is None:
            arms[slot][f'{split}_label_sha256'] = panel.label_sha256
        else:
            audit_panel(slot, split, panel, arms[slot])
        return panel

    for index, slot in enumerate(recipe.SLOTS):
        cipher, rounds, key = recipe.CELLS[slot]
        fits = index + 1
        arm: dict[str, object] = {
            'slot': slot, 'cipher': cipher, 'rounds': rounds, 'key': key,
            'init_seed': recipe.INIT_SEED, 'epochs_completed': 0, 'fit_attempted': False,
            'fit_completed': False, 'best_reloaded': False, 'test_activated': False,
        }
        arms[slot] = arm
        summary['active_slot'] = slot
        # Accounting from the preceding TEST cannot describe work in a new slot.
        test_summary.pop('work', None)
        mark('TRAIN_LABELS')
        train = load(slot, 'train')
        _checked_counts(meter, recipe.counts(index, kat=True, train_panels=fits,
                                            test_panels=index, predictions=index))
        mark('MODEL')
        check()
        engine = make(slot, arm)
        check()
        arm['fit_attempted'] = True
        mark('FIT')
        best = fit_final(train, engine, order, slot, arm, summary, settings, meter, store,
                         phase=phase)
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete Routed64 fit')
        checkpoints[slot] = best
        _checked_counts(meter, recipe.counts(fits, kat=True, train_panels=fits,
                                            test_panels=index, predictions=index))
        arm['fit_completed'] = True
        mark('FIT_COMPLETE')
        # restore() drops accelerator training state and strictly restores on CPU.
        reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store,
                    phase=phase)
        summary['test_admitted'] = True  # At least one slot has passed strict reload.
        mark('TEST_ACTIVATE')
        check()
        engine.activate()
        phase('TEST_LABELS')
        test = load(slot, 'test')
        _checked_counts(meter, recipe.counts(fits, kat=True, train_panels=fits,
                                            test_panels=fits, predictions=index))
        phase('TEST_FORWARD')
        before = meter.snapshot()
        try:
            logits = _predict(engine, test, meter, settings.batch_size, recipe.WIDTH)
        finally:
            # Attribute only this owner's TEST delta, including a failed batch.
            after = meter.snapshot()
            for stage in ('attempted', 'completed'):
                counter = f'{stage}_forward_rows'
                delta = cast(int, after[counter]) - cast(int, before[counter])
                test_forwards[stage] = test_forwards.get(stage, 0) + delta
        del engine
        expected = recipe.counts(fits, kat=True, train_panels=fits,
                                 test_panels=fits, predictions=fits)
        counts = _checked_counts(meter, expected)
        test_summary['work'] = recipe.work_summary(counts, arms, test_forwards=test_forwards)
        # Keep completed forwards even if measurement or the score commit fails.
        mark_test('TEST_FORWARDED', counts)
        phase('TEST_SCORE')
        check()
        if measure_slot is not None:
            result = measure_slot(slot, cipher, train.labels, logits, test.labels)
        else:
            assert measure is not None
            result = measure(cipher, train.labels, logits, test.labels)
        del train, logits, test
        check()
        counts = _checked_counts(meter, expected)
        arm['test_activated'] = activated[slot] = True
        results[slot] = result
        mark_test('TEST_SCORED', counts)

    summary['active_slot'] = None
    phase('FINALIZE')
    if tuple(results) != recipe.SLOTS or tuple(checkpoints) != recipe.SLOTS:
        raise ValueError('incomplete Routed64 TEST matrix')
    verify_checkpoints()
    boundary = aggregate(results)
    fits = len(recipe.SLOTS)
    expected = recipe.counts(fits, kat=True, train_panels=fits, test_panels=fits, predictions=fits)
    # Recheck after aggregation, before publishing any boundary.
    verify_checkpoints()
    counts = _checked_counts(meter, expected)
    terminal = {**summary, 'phase': 'COMPLETE', 'test': {**test_summary, 'boundary': boundary},
                'work': recipe.work_summary(counts, arms, test_forwards=test_forwards)}
    update: dict[str, object] = {'status': 'SUCCEEDED', 'summary': terminal, 'counts': counts}
    if before_finalize is not None:
        before_finalize(update)
        verify_checkpoints()
        update['counts'] = _checked_counts(meter, expected)
    store.finalize(update)
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object], *,
               test_forwards: dict[str, int]) -> None:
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
        measure=score.measure, aggregate=score.aggregate, test_forwards=test_forwards)
