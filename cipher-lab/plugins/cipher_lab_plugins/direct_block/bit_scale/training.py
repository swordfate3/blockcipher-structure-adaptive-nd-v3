"""Fit the matched MLPs, then score each pair on its shared untouched TEST."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..bit_structure import metrics
from ..bit_structure.data import Bytes, Panel, Panels, panel_digest
from ..fit import (
    Best,
    Engine,
    FitSettings,
    assert_source,
    batch_indices,
    fit,
    predict_batch,
    reload_best,
)
from . import config
from .data import RepeatedPanel


def _assert_counts(meter: Meter, expected: Mapping[str, object]) -> None:
    snapshot = meter.snapshot()
    if any(snapshot[f'{state}_{key}'] != value for key, value in expected.items()
           for state in ('attempted', 'completed')):
        raise ValueError('experiment accounting mismatch')


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], make_panels: Callable[[Meter], Panels],
        make: Callable[[str, dict[str, object], int], Engine],
        peaks: Callable[[], dict[str, int]] | None = None) -> None:
    started = perf_counter()
    arms: dict[str, dict[str, object]] = {}
    hashes: dict[str, dict[str, str]] = {}
    summary.update(method=config.METHOD, rounds=config.ROUNDS, phase='KAT', arms=arms,
                   panel_hashes=hashes)
    assert_source(store)
    meter.check()
    gate(meter)
    _assert_counts(meter, dict(config.counts(test=False), real_blocks=config.KAT_BLOCKS,
                              optimizer_updates=0, forward_rows=0))
    summary.update(public_kat='PASSED', phase='PANELS')
    store.write_snapshot({'counts': meter.snapshot(), 'summary': summary})
    panels = make_panels(meter)
    pending: dict[str, tuple[Engine, Best]] = {}
    probabilities: dict[str, float] = {}
    settings = FitSettings(1, config.BATCH, config.CHECKPOINT_BYTES, allow_partial_batch=True,
                           dev_steps=config.DEV_STEPS)

    def phase(name: str) -> None:
        summary['phase'] = name

    def order(epoch: int) -> NDArray[np.intp]:
        if epoch != 0:
            raise ValueError('expected one fixed training pass')
        return np.arange(config.TRAIN_LARGE, dtype=np.intp)

    def load(index: int, split: str, rows: int) -> tuple[Panel, Bytes, str]:
        assert_source(store)
        meter.check()
        points = panels.points(index, split)
        if len(points) != rows:
            raise ValueError('unexpected panel length')
        labels = panels.label(index, split)
        return Panel(points, labels), labels, panel_digest(points, labels)

    for index, seed in enumerate(config.INIT_SEEDS):
        panel = f'r{index + 1}'
        phase('TRAIN_DEV_LABELS')
        large, large_labels, large_hash = load(index, 'train', config.TRAIN_LARGE)
        dev, _, dev_hash = load(index, 'dev', config.DEV)
        small_points = panels.points(index, 'train')[:config.TRAIN_SMALL]
        small_labels = large_labels[:config.TRAIN_SMALL]
        small = RepeatedPanel(Panel(small_points, small_labels), config.TRAIN_LARGE,
                              config.ORDER_SEED + index)
        hashes[panel] = {'train_small': panel_digest(small_points, small_labels),
                         'train_large': large_hash, 'dev': dev_hash}
        for name, train, labels in (('small', small, small_labels), ('large', large, large_labels)):
            slot = f'{panel}-{name}'
            probabilities[slot] = metrics.train_constant(labels)
            arm: dict[str, object] = {'init_seed': seed, 'train_unique_rows': len(labels)}
            arms[slot] = arm
            summary.update(phase='MODEL', active_slot=slot)
            meter.check()
            engine = make(slot, arm, seed)
            initial = arm.get('initial_sha256')
            if (arm.get('parameters') != config.PARAMS or not isinstance(initial, str)
                    or len(initial) != 64 or any(c not in '0123456789abcdef' for c in initial)
                    or (name == 'large' and initial != arms[f'{panel}-small']['initial_sha256'])
                    or any(engine is other for other, _ in pending.values())):
                raise ValueError('invalid paired model identity')
            fit_started = perf_counter()
            best = fit(train, dev, engine, order, slot, arm, summary, settings, meter, store,
                       phase=phase)
            if best is None or best[0] != f'model/{slot}.pt' or arm.get('epochs_completed') != 1:
                raise ValueError('incomplete fit')
            arm.update(fit_elapsed_seconds=perf_counter() - fit_started,
                       train_presentations=config.TRAIN_LARGE, optimizer_updates=config.STEPS)
            pending[slot] = engine, best

    if tuple(pending) != config.SLOTS:
        raise ValueError('unexpected checkpoint slots')
    _assert_counts(meter, dict(config.counts(test=False)))
    for slot, (engine, best) in pending.items():
        summary['active_slot'] = slot
        reload_best(engine, best, arms[slot], summary, config.CHECKPOINT_BYTES, meter, store,
                    phase=phase)
    summary.pop('active_slot')

    phase('TEST')
    tests: dict[str, dict[str, object]] = {}
    for index in range(config.REPEATS):
        panel = f'r{index + 1}'
        test, labels, hashes[panel]['test'] = load(index, 'test', config.TEST)
        scores = {}
        vectors = {}
        constants = {}
        for name in config.ARMS:
            engine, _ = pending[f'{panel}-{name}']
            logits = np.concatenate([predict_batch(engine, *test.batch(at), meter)
                                     for at in batch_indices(len(test), config.BATCH)])
            scores[name], vectors[name] = metrics.score(logits, labels)
            constants[name] = metrics.constant_score(probabilities[f'{panel}-{name}'], labels)
        paired = metrics.paired(vectors['large'], vectors['small'])
        tests[panel] = {'arms': scores, 'constants': constants, 'paired_large_minus_small': paired}
    _assert_counts(meter, dict(config.counts()))
    assert_source(store)
    meter.check()
    if peaks is not None:
        summary['gpu_peaks'] = peaks()
    summary.update(phase='COMPLETE', stop_reason='FIXED_MATRIX_COMPLETE', test=tests,
                   elapsed_seconds=perf_counter() - started,
                   dev_evaluations=len(config.SLOTS) * len(config.DEV_STEPS),
                   train_presentations=len(config.SLOTS) * config.TRAIN_LARGE)
    store.finalize({'status': 'SUCCEEDED', 'counts': meter.snapshot(), 'summary': summary})
