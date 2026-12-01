"""Two serial final-weight fits and one TEST crossing after both strict reloads."""
from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import Counts
from ..fit import (
    Best,
    Engine,
    FitSettings,
    Indices,
    assert_source,
    batch_indices,
    fit_final,
    predict_batch,
    reload_then,
    seeded_order,
)
from ..present64_frontier.data import Panel
from . import config, score


def _checked_counts(meter: Meter, expected: Counts) -> dict[str, object]:
    counts = meter.snapshot()
    for kind, value in expected.items():
        if any(counts[f'{status}_{kind}'] != value for status in ('attempted', 'completed')):
            raise ValueError('matched count mismatch')
    return counts


def _fit_delta(before: dict[str, object], after: dict[str, object]) -> dict[str, int]:
    result: dict[str, int] = {}
    for kind in config.fit_counts():
        for status in ('attempted', 'completed'):
            key = f'{status}_{kind}'
            result[key] = cast(int, after[key]) - cast(int, before[key])
    return result


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], make_panels: Callable[[Meter], Callable[[int, str], Panel]],
        make: Callable[[str], Engine], peaks: Callable[[], dict[str, int]] | None = None) -> None:
    arms: dict[str, dict[str, object]] = {}
    # If the owner cannot save a new summary, it retains fit_progress from the
    # last durable snapshot. Failure meter counts can be newer than this evidence.
    progress: dict[str, object] = {'basis': 'last_durable_snapshot', 'attempted': 0,
                                  'completed': 0, 'arms': arms}
    hashes: dict[str, str] = {}
    summary.update(method=config.METHOD, rounds=config.ROUNDS, retry_count=0,
                   active_slot=None, panel_hashes=hashes, fit_progress=progress)
    store._failure_evidence_key = 'fit_progress'
    store._failure_counts_supplier = meter.snapshot

    def phase(name: str) -> None:
        summary['phase'] = name

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        actual = meter.snapshot()
        store.write_snapshot({'summary': summary, 'counts': actual})
        store.append_event({'kind': 'stage', 'counts': actual,
                            'summary': {'phase': name, 'slot': summary['active_slot'],
                                        'fits_attempted': progress['attempted'],
                                        'fits_completed': progress['completed']}})

    def wall() -> float:
        return cast(float, meter.snapshot()['wall_elapsed_seconds'])

    mark('KAT')
    assert_source(store)
    gate(meter)
    _checked_counts(meter, config.counts(0, train=False))
    summary['public_kat'] = 'PASSED'
    mark('PANELS')
    panels = make_panels(meter)
    _checked_counts(meter, config.counts(0, train=False))
    mark('TRAIN_LABELS')
    assert_source(store)
    train = panels(config.ROUNDS, 'train')
    if len(train) != config.TRAIN_ROWS:
        raise ValueError('wrong TRAIN panel length')
    hashes['train'] = train.digest()
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    order = seeded_order(len(train), config.ORDER_SEED)

    def prepare(name: str, slot: str, index: int) -> tuple[Engine, Best, dict[str, object]]:
        epoch_wall: list[float] = []
        arm: dict[str, object] = {'slot': slot, 'init_seed': config.INIT_SEED,
                                  'epochs_completed': 0, 'epoch_wall_seconds': epoch_wall}
        arms[name] = arm
        summary['active_slot'] = slot
        mark('MODEL')
        assert_source(store)
        meter.check()
        initial = _checked_counts(meter, config.counts(index - 1))
        started = wall()
        engine = make(name)
        progress['attempted'] = index
        mark('FIT')
        epoch_started = wall()

        def finish_epoch() -> None:
            # fit_final marks completed epochs before persisting their snapshots.
            # Record duration at the next order/final-save boundary.
            if arm['epochs_completed'] != len(epoch_wall):
                epoch_wall.append(wall() - epoch_started)

        def timed_order(epoch: int) -> Indices:
            nonlocal epoch_started
            finish_epoch()
            epoch_started = wall()
            return order(epoch)

        def fit_phase(name: str) -> None:
            if name == 'FINAL_SAVE':
                finish_epoch()
            phase(name)

        try:
            best = fit_final(train, engine, timed_order, slot, arm, summary, settings,
                             meter, store, phase=fit_phase)
        finally:
            finish_epoch()
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete final fit')
        actual = _checked_counts(meter, config.counts(index))
        arm.update(prepared_wall_seconds=wall() - started,
                   prepared_counts=_fit_delta(initial, actual))
        progress['completed'] = index
        mark('ARM_PREPARED')
        return engine, best, arm

    reloads = [prepare(arm, slot, index) for index, (arm, slot) in enumerate(
        zip(config.ARMS, config.SLOTS, strict=True), 1)]
    summary['active_slot'] = None
    mark('RELOAD')

    def label_test() -> Panel:
        _checked_counts(meter, config.counts(len(config.ARMS)))
        mark('TEST')
        assert_source(store)
        meter.check()
        return panels(config.ROUNDS, 'test')

    test = reload_then(reloads, summary, settings, meter, store, label_test, phase=phase)
    if len(test) != config.TEST_ROWS:
        raise ValueError('wrong TEST panel length')
    hashes['test'] = test.digest()
    sharedm, lstm = (entry[0] for entry in reloads)
    logits_m = np.empty((len(test), 64), dtype=np.float32)
    logits_lstm = np.empty_like(logits_m)
    for at in batch_indices(len(test), settings.batch_size):
        x, y = test.batch(at)
        logits_m[at] = predict_batch(sharedm, x, y, meter)
        logits_lstm[at] = predict_batch(lstm, x, y, meter)

    mark('TEST_SCORE')
    expected = config.counts(len(config.ARMS), test=True)
    _checked_counts(meter, expected)
    scores = score.measure(train.labels, logits_m, logits_lstm, test.labels)
    if peaks is not None:
        summary['gpu_peaks'] = peaks()
    assert_source(store)
    meter.check()
    actual = _checked_counts(meter, expected)
    # Scores enter the public record only as part of a complete scientific terminal.
    store.finalize({'status': 'SUCCEEDED', 'counts': actual,
                    'summary': {**summary, 'phase': 'COMPLETE', 'test': scores}})
