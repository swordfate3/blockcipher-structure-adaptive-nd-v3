"""Fit, strictly reload and activate six selected models, then score one shared TEST."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import Protocol, cast

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter
from cipher_lab.training.early_stopping import Settings
from cipher_lab_plugins.direct_block.fit import (
    BatchPanel,
    Best,
    FitSettings,
    Floats,
    Labels,
    assert_source,
    batch_indices,
    fit,
    predict_batch,
    reload_best,
    seeded_order,
)

from ..mask_aux.training import _counts, _require_capacity
from ..prefix_bridge.data import Split
from ..prefix_bridge.training import ArmRuntime
from ..present_card_fresh import config as pure
from ..s2_window.training import _hashes
from . import config


class Panels(Protocol):
    @property
    def hashes(self) -> Mapping[str, str]: ...
    @property
    def key_audit(self) -> Mapping[str, object]: ...
    def view(self, split: Split, slot: str) -> BatchPanel: ...
    def test(self) -> None: ...
    def close(self) -> None: ...


class FitRuntime(ArmRuntime, Protocol):
    @property
    def geometry(self) -> dict[str, str]: ...
    @property
    def classifier_initial_sha(self) -> str: ...


def _predict(engine: FitRuntime, test: BatchPanel, labels: Labels, first: bool,
             arm: dict[str, object], meter: Meter, batch_size: int) -> Floats:
    logits = np.empty(labels.shape, dtype=np.float32)
    arm['test_prediction_rows'] = 0
    for at in batch_indices(len(test), batch_size):
        x, batch_labels = test.batch(at)
        if (len(x) != len(at) or batch_labels.shape != (len(at), 1)
                or batch_labels.dtype != np.uint8 or (batch_labels > 1).any()):
            raise ValueError('INVALID_TEST_LABELS')
        if first:
            labels[at] = batch_labels
        elif not np.array_equal(labels[at], batch_labels):
            raise ValueError('UNALIGNED_TEST_PAIRS')
        logits[at] = predict_batch(engine, x, batch_labels, meter)
        arm['test_prediction_rows'] = int(at[-1]) + 1
    return logits


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], panels_for: Callable[[Meter], Panels],
        make: Callable[[str, dict[str, object], bool, int], FitRuntime],
        peaks: Callable[[], dict[str, int]],
        measure: Callable[[dict[str, Floats], Labels], object]) -> None:
    store._failure_counts_supplier = meter.snapshot
    arms: dict[str, dict[str, object]] = {}
    bests: dict[str, Best] = {}
    epochs: list[int] = []
    summary.update(method=config.METHOD, arms=arms)

    def snapshot(*, reload_evidence: bool = False) -> None:
        meter.check()
        saved = summary
        if reload_evidence:
            # RunStore can retain one committed field when read_model seals it.
            evidence = {name: summary[name] for name in (
                'method', 'phase', 'active_slot', 'arms', 'panel_hashes', 'key_audit',
                'epochs_total', 'train_presentations', 'partial_epoch_updates')}
            saved = {**summary, 'failure_evidence': evidence}
        store.write_snapshot({'counts': meter.snapshot(), 'summary': saved})
        meter.check()

    def record_training_progress() -> None:
        # fit owns each epoch's durable count, even if the current fit is interrupted.
        completed = sum(n for arm in arms.values() if type(n := arm.get('epochs_completed')) is int)
        full_epoch_updates = completed * pure._steps(1)
        counts = meter.snapshot()
        summary.update(epochs_total=completed, train_presentations=completed * config.TRAIN_ROWS,
                       partial_epoch_updates={
                           status: cast(int, counts[f'{status}_optimizer_updates'])
                           - full_epoch_updates for status in ('attempted', 'completed')})

    def phase(stage: str) -> None:
        summary['phase'] = stage
        if stage == 'BEST_SAVE':
            snapshot()
            assert_source(store)
            meter.check()

    def start(stage: str) -> None:
        phase(stage)
        assert_source(store)
        meter.check()

    start('KAT')
    _require_capacity(meter, config.CAPS)
    _counts(meter, real_blocks=0)
    gate(meter)
    _counts(meter, real_blocks=config.KAT_BLOCKS)
    summary['kat'] = dict(status='PASSED', name=config.KAT_NAME, real_blocks=config.KAT_BLOCKS)
    snapshot()

    start('TRAIN_DEV_DATA')
    with ExitStack() as cleanup:
        panels = panels_for(meter)
        def close_panels() -> None:
            panels.close()
            summary['key_audit'] = dict(panels.key_audit)

        cleanup.callback(close_panels)
        summary['key_audit'] = dict(panels.key_audit)
        dev = panels.view('dev', config.FIXED)
        trains = {condition: panels.view('train', condition) for condition in config.CONDITIONS}
        if len(dev) != config.DEV_ROWS or any(len(p) != config.TRAIN_ROWS for p in trains.values()):
            raise ValueError('INVALID_PANEL_SIZE')
        hashes = _hashes(panels.hashes, set(config.TRAIN_DEV_HASHES))
        summary['panel_hashes'] = hashes
        _counts(meter, **config.counts((), test=False))
        snapshot()

        settings = FitSettings(pure.EPOCHS, pure.BATCH_SIZE, pure.CHECKPOINT_BYTES,
                               early_stopping=Settings(pure.WARMUP, pure.PATIENCE, pure.MIN_DELTA))
        order = seeded_order(config.TRAIN_ROWS, pure.ORDER_SEED)
        initials: dict[int, str] = {}
        geometry: dict[str, str] | None = None
        cleanup.callback(record_training_progress)
        for slot in config.SLOTS:
            summary['active_slot'] = slot
            start('FIT_START')
            started = cast(float, meter.snapshot()['wall_elapsed_seconds'])
            seed, condition, repeat = config.slot_identity(slot)
            arm: dict[str, object] = dict(slot=slot, seed=seed, condition=condition, repeat=repeat,
                                          method=config.METHOD, objective='classification-bce',
                                          unit='pair', round=config.ROUNDS[0])
            arms[slot] = arm
            origin = config.counts(tuple(epochs), test=False)['optimizer_updates']
            runtime = make(slot, arm, True, origin)
            try:
                sha = runtime.initial_sha
                actual_geometry = dict(runtime.geometry)
                previous = initials.get(seed)
                mismatched = sha in initials.values() if previous is None else previous != sha
                if (runtime.parameters != pure.PARAMETERS or sha != runtime.classifier_initial_sha
                        or (geometry is not None and geometry != actual_geometry) or mismatched):
                    raise ValueError('MODEL_INITIAL_IDENTITY')
                initials[seed], geometry = sha, actual_geometry
                arm.update(initial_sha256=sha, classifier_initial_sha256=sha,
                           geometry=actual_geometry, parameters=pure.PARAMETERS)
                best = fit(trains[condition], dev, runtime, order, slot, arm, summary,
                           settings, meter, store, phase=phase, batch_update=runtime.batch_update)
                n = arm.get('epochs_completed')
                if best is None or best[0] != f'model/{slot}.pt' or type(n) is not int:
                    raise ValueError('FIT_INCOMPLETE')
                if not pure.MIN_EPOCHS <= n <= pure.EPOCHS or arm['stop_reason'] != (
                        'EPOCH_CEILING' if n == pure.EPOCHS else 'EARLY_STOPPING'):
                    raise ValueError('FIT_STOP_REASON')
                bests[slot] = best
                epochs.append(n)
                _counts(meter, **config.counts(tuple(epochs), test=False))
            finally:
                runtime.release()
            meter.check()
            arm['fit_elapsed_seconds'] = (
                cast(float, meter.snapshot()['wall_elapsed_seconds']) - started)
        record_training_progress()
        before = config.counts(tuple(epochs), test=False)
        totals = config.counts(tuple(epochs))
        restored: dict[str, FitRuntime] = {}
        store._failure_evidence_key = 'failure_evidence'
        for slot in config.SLOTS:
            summary['active_slot'] = slot
            start('BEST_RELOAD')
            arm = arms[slot]
            engine = make(slot, arm, False, 0)
            cleanup.callback(engine.release)
            snapshot(reload_evidence=True)
            reload_best(engine, bests[slot], arm, summary, settings.checkpoint_bytes,
                        meter, store, phase=phase)
            if arm.get('best_reloaded') is not True:
                raise ValueError('BEST_RELOAD_REQUIRED')
            restored[slot] = engine

        for slot, engine in restored.items():
            summary['active_slot'] = slot
            start('BEST_ACTIVATE')
            engine.activate()
            arms[slot]['best_activated'] = True
        _counts(meter, **before)
        summary.pop('active_slot')
        snapshot()

        start('TEST_DATA')
        panels.test()
        summary['key_audit'] = dict(panels.key_audit)
        test = panels.view('test', config.FIXED)
        if len(test) != config.TEST_ROWS:
            raise ValueError('INVALID_PANEL_SIZE')
        final_hashes = _hashes(panels.hashes, {*config.TRAIN_DEV_HASHES, 'test'})
        if any(final_hashes[k] != value for k, value in hashes.items()):
            raise ValueError('PANEL_IDENTITY')
        _counts(meter, real_blocks=totals['real_blocks'],
                optimizer_updates=before['optimizer_updates'], forward_rows=before['forward_rows'])
        summary['panel_hashes'] = final_hashes
        snapshot()

        labels = np.empty((len(test), 1), dtype=np.uint8)
        logits: dict[str, Floats] = {}
        for slot, engine in restored.items():
            summary['active_slot'] = slot
            start('TEST_SCORE')
            logits[slot] = _predict(engine, test, labels, slot == config.SLOTS[0], arms[slot],
                                    meter, settings.batch_size)
            snapshot()

    summary.pop('active_slot')
    start('FINAL_ACCOUNTING')
    _counts(meter, **totals)
    summary['cuda_peaks'] = peaks()
    snapshot()
    start('TEST_AGGREGATE')
    scores = measure(logits, labels)
    start('FINALIZE')
    store.finalize({'status': 'SUCCEEDED', 'counts': meter.snapshot(),
                    'summary': {**summary, 'phase': 'COMPLETE', 'test': scores}})
