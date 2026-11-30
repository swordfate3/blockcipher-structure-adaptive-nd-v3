"""Train both depths on a shared panel, then score the disk-restored models."""
from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Protocol

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..bit_scale.training import _assert_counts
from ..bit_structure import metrics
from ..bit_structure.data import Bytes, Panel, Words, panel_digest
from ..fit import (
    Best,
    Engine,
    FitSettings,
    Indices,
    assert_source,
    batch_indices,
    fit,
    predict_batch,
    reload_best,
)
from . import config


class PanelAccess(Protocol):
    def points(self, split: str) -> Words: ...
    def label(self, rounds: int, split: str) -> Bytes: ...


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], make_panel: Callable[[Meter], PanelAccess],
        make: Callable[[str, dict[str, object], int], Engine],
        peaks: Callable[[], dict[str, int]] | None = None,
        method: str = config.METHOD, parameters: int = config.PARAMS,
        checkpoint_bytes: int = config.CHECKPOINT_BYTES) -> None:
    started = perf_counter()
    arms: dict[str, dict[str, object]] = {}
    hashes: dict[str, dict[str, str]] = {}
    summary.update(method=method, rounds=list(config.ROUNDS), phase='KAT', arms=arms,
                   split_hashes=hashes)
    assert_source(store)
    meter.check()
    gate(meter)
    _assert_counts(meter, dict(real_blocks=config.KAT_BLOCKS, null_words=0,
                              optimizer_updates=0, forward_rows=0))
    summary.update(public_kat='PASSED', phase='PANELS')
    store.write_snapshot({'counts': meter.snapshot(), 'summary': summary})
    panel = make_panel(meter)
    pending: dict[str, tuple[Engine, Best]] = {}
    probabilities: dict[str, float] = {}
    settings = FitSettings(1, config.BATCH, checkpoint_bytes, allow_partial_batch=True,
                           dev_steps=config.DEV_STEPS)
    initial = None

    def phase(name: str) -> None:
        summary['phase'] = name

    def order(epoch: int) -> Indices:
        if epoch != 0:
            raise ValueError('expected a single training pass')
        return np.arange(config.TRAIN, dtype=np.intp)

    def load(depth: int, slot: str, split: str, rows: int) -> tuple[Panel, Bytes]:
        assert_source(store)
        meter.check()
        points = panel.points(split)
        if len(points) != rows:
            raise ValueError('unexpected panel length')
        labels = panel.label(depth, split)
        hashes[slot][split] = panel_digest(points, labels)
        return Panel(points, labels), labels

    for depth, slot in zip(config.ROUNDS, config.SLOTS, strict=True):
        hashes[slot] = {}
        summary.update(phase='TRAIN_DEV_LABELS', active_slot=slot)
        train, labels = load(depth, slot, 'train', config.TRAIN)
        dev, _ = load(depth, slot, 'dev', config.DEV)
        probabilities[slot] = metrics.train_constant(labels)
        arm: dict[str, object] = {'init_seed': config.INIT_SEED, 'train_unique_rows': len(labels)}
        arms[slot] = arm
        phase('MODEL')
        meter.check()
        engine = make(slot, arm, config.INIT_SEED)
        digest = arm.get('initial_sha256')
        if (arm.get('parameters') != parameters or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or (initial is not None and initial != digest)
                or any(engine is other for other, _ in pending.values())):
            raise ValueError('invalid model identity')
        initial = digest
        fit_start = perf_counter()
        best = fit(train, dev, engine, order, slot, arm, summary, settings, meter, store,
                   phase=phase)
        if best is None or best[0] != f'model/{slot}.pt' or arm.get('epochs_completed') != 1:
            raise ValueError('incomplete fit')
        arm.update(fit_elapsed_seconds=perf_counter() - fit_start,
                   train_presentations=config.TRAIN, optimizer_updates=config.STEPS)
        pending[slot] = engine, best
        del train, dev, labels

    _assert_counts(meter, dict(config.counts(test=False)))
    for slot, (engine, best) in pending.items():
        summary['active_slot'] = slot
        reload_best(engine, best, arms[slot], summary, checkpoint_bytes, meter, store,
                    phase=phase)
    phase('TEST')
    tests: dict[str, object] = {}
    for depth, slot in zip(config.ROUNDS, config.SLOTS, strict=True):
        summary['active_slot'] = slot
        test, labels = load(depth, slot, 'test', config.TEST)
        engine, _ = pending[slot]
        logits = np.concatenate([predict_batch(engine, *test.batch(at), meter)
                                 for at in batch_indices(len(test), config.BATCH)])
        score, _ = metrics.score(logits, labels)
        constant = metrics.constant_score(probabilities[slot], labels)
        tests[slot] = {'model': score, 'constant': constant}
    summary.pop('active_slot')
    _assert_counts(meter, dict(config.counts()))
    assert_source(store)
    meter.check()
    if peaks is not None:
        summary['gpu_peaks'] = peaks()
    summary.update(phase='COMPLETE', stop_reason='FIXED_MATRIX_COMPLETE', test=tests,
                   elapsed_seconds=perf_counter() - started,
                   dev_evaluations=len(config.SLOTS) * len(config.DEV_STEPS),
                   train_presentations=len(config.SLOTS) * config.TRAIN)
    store.finalize({'status': 'SUCCEEDED', 'counts': meter.snapshot(), 'summary': summary})
