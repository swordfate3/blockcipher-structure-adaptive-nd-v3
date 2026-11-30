"""Fixed paired-panel lifecycle. Panel, metric and engine owners are injected."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from time import perf_counter
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter
from cipher_lab.training.early_stopping import Settings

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

Score = dict[str, object]


class Panel(Protocol):
    @property
    def labels(self) -> NDArray[np.uint8]: ...
    def digest(self) -> str: ...
    def batch(self, at: NDArray[np.intp], /) -> tuple[NDArray[np.float32], NDArray[np.uint8]]: ...


class _FitPanel:
    def __init__(self, panel: Panel) -> None:
        self.panel = panel

    def __len__(self) -> int:
        return len(self.panel.labels)

    def batch(self, indices: NDArray[np.intp]) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        return self.panel.batch(indices)


class Panels(Protocol):
    def panel(self, rounds: int, repeat: int, split: str, /) -> Panel: ...


class Scoring(Protocol):
    def score(self, logits: NDArray[np.float32], target: NDArray[np.uint8], /) -> Score: ...
    def constant_score(self, train: NDArray[np.uint8], target: NDArray[np.uint8], /) -> Score: ...
    def positive(self, scores: Sequence[Score], /) -> bool: ...
    def near_random(self, scores: Sequence[Score], /) -> bool: ...


def _check_counts(meter: Meter, completed: int) -> None:
    actual = meter.snapshot()
    for key, value in config.counts(completed).items():
        if any(actual[f'{status}_{key}'] != value for status in ('attempted', 'completed')):
            raise ValueError('round count mismatch')


def run(meter: Meter, store: RunStore, summary: dict[str, object], *, gate: Callable[[Meter], None],
        make_panels: Callable[[Meter], Panels], make: Callable[[int, str, Score, int], Engine],
        read_snapshot: Callable[[], dict[str, object]], metrics: Scoring,
        peaks: Callable[[], dict[str, int]] | None = None, method: str = config.METHOD) -> None:
    start = perf_counter()
    rounds: dict[str, Score] = {}
    summary.update(rounds=rounds, first_near_random_round=None, phase='KAT', method=method)
    assert_source(store)
    meter.check()
    gate(meter)
    _check_counts(meter, 0)
    summary.update(public_kat='PASSED', phase='PANELS')
    panels = make_panels(meter)
    _check_counts(meter, 0)
    settings = FitSettings(config.EPOCHS, config.BATCH, config.CHECKPOINT_BYTES,
                           early_stopping=Settings(config.EPOCHS, 1, 0.0))

    def phase(name: str) -> None:
        summary['phase'] = name

    reason = 'FIXED_MATRIX_COMPLETE'
    for depth in config.ROUNDS:
        arms: dict[str, Score] = {}
        fitted: list[tuple[Engine, Best, Score]] = []
        hashes: dict[str, dict[str, str]] = {}
        labels: list[NDArray[np.uint8]] = []
        summary.update(current_round=depth, arms=arms, panel_hashes=hashes)

        def load(index: int, split: str, rows: int, current: int = depth,
                 hashes_for_round: dict[str, dict[str, str]] = hashes) -> Panel:
            assert_source(store)
            meter.check()
            panel = panels.panel(current, index, split)
            if len(panel.labels) != rows:
                raise ValueError('wrong panel length')
            hashes_for_round.setdefault(f'r{index + 1}', {})[split] = panel.digest()
            return panel

        for i, seed in enumerate(config.INIT_SEEDS):
            slot = f'c{depth}-r{i + 1}'
            summary.update(phase='TRAIN_DEV_LABELS', active_slot=slot)
            train, dev = load(i, 'train', config.TRAIN), load(i, 'dev', config.DEV)
            labels.append(train.labels)
            phase('MODEL')
            arm: Score = {'init_seed': seed}
            arms[slot] = arm
            engine = make(depth, slot, arm, seed)
            if any(engine is prior[0] for prior in fitted):
                raise ValueError('shared engine')

            def order(epoch: int, index: int = i) -> NDArray[np.intp]:
                seq = np.random.SeedSequence([config.ORDER_SEED, index, epoch])
                return np.random.default_rng(seq).permutation(config.TRAIN)

            best = fit(_FitPanel(train), _FitPanel(dev), engine, order, slot, arm, summary,
                       settings, meter, store, phase=phase)
            if (best is None or best[0] != f'model/{slot}.pt' or 'selected' not in arm
                    or arm.get('epochs_completed') != config.EPOCHS
                    or arm.get('stop_reason') != 'EPOCH_CEILING'):
                raise ValueError('incomplete fit')
            fitted.append((engine, best, arm))
        for slot, (engine, best, arm) in zip(arms, fitted, strict=True):
            summary['active_slot'] = slot
            reload_best(engine, best, arm, summary, config.CHECKPOINT_BYTES, meter, store,
                        phase=phase)
        summary.pop('active_slot')
        phase('TEST')
        tests = {}
        scores = []
        for i, (engine, _, _) in enumerate(fitted):
            panel = load(i, 'test', config.TEST)
            logits = np.concatenate([predict_batch(engine, *panel.batch(at), meter)
                                     for at in batch_indices(config.TEST, config.BATCH)])
            score = metrics.score(logits, panel.labels)
            tests[f'r{i + 1}'] = {'model': score, 'constant': metrics.constant_score(
                labels[i], panel.labels)}
            scores.append(score)
        _check_counts(meter, len(rounds) + 1)
        near = metrics.near_random(scores)
        failed = depth == 1 and not metrics.positive(scores)
        if not failed and near and summary['first_near_random_round'] is None:
            summary['first_near_random_round'] = depth
        if failed:
            reason = 'POSITIVE_CONTROL_FAILED'
        result = {'arms': arms, 'test': tests, 'panel_hashes': hashes, 'near_random': near,
                  'decision': reason if failed or depth == config.ROUNDS[-1] else 'CONTINUE'}
        rounds[str(depth)] = result
        summary.pop('arms')
        summary.pop('panel_hashes')
        summary.update(phase='ROUND_SAVED', last_completed_round=depth,
                       elapsed_seconds=perf_counter() - start)
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})
        saved = read_snapshot()
        saved_summary = saved.get('summary')
        if (saved.get('status') != 'RUNNING' or not isinstance(saved_summary, dict)
                or saved_summary.get('rounds') != rounds):
            raise ValueError('saved round mismatch')
        if failed:
            break
    if peaks is not None:
        summary['gpu_peaks'] = peaks()
    assert_source(store)
    meter.check()
    complete = reason == 'FIXED_MATRIX_COMPLETE'
    summary.update(phase='COMPLETE' if complete else 'CONTROL_STOP', matrix_completed=complete,
                   stop_reason=reason, elapsed_seconds=perf_counter() - start)
    store.finalize({'status': 'SUCCEEDED', 'summary': summary, 'counts': meter.snapshot()})
