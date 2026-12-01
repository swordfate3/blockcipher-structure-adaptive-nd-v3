"""One final-weight fit per round, followed by strictly gated TEST evaluation."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..fit import (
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
from . import config

if TYPE_CHECKING:
    from ...innovation1.prefix_bridge.config import Counts
    from ..present64_frontier.data import Panel


def _check_counts(meter: Meter, expected: Counts) -> dict[str, object]:
    actual = meter.snapshot()
    for kind, value in expected.items():
        if any(actual[f'{status}_{kind}'] != value for status in ('attempted', 'completed')):
            raise ValueError('round count mismatch')
    return actual


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], make_panels: Callable[[Meter], Callable[[int, str], Panel]],
        make: Callable[[int], Engine],
        measure: Callable[[Labels, Floats, Labels], Mapping[str, object]],
        read_snapshot: Callable[[], dict[str, object]],
        peaks: Callable[[], dict[str, int]] | None = None) -> None:
    # The fixed 100-point TRAIN curves and aggregate TEST scores fit together
    # under RunStore's 128 KiB failure-evidence cap.
    store._failure_evidence_key = 'rounds'
    store._failure_counts_supplier = meter.snapshot
    rounds: dict[str, dict[str, object]] = {}
    summary.update(rounds=rounds, highest_hit_round=None, phase='KAT', method=config.METHOD,
                   retry_count=0)

    def phase(name: str) -> None:
        summary['phase'] = name

    assert_source(store)
    meter.check()
    gate(meter)
    _check_counts(meter, config.counts(0))
    summary.update(public_kat='PASSED', phase='PANELS')
    panels = make_panels(meter)
    _check_counts(meter, config.counts(0))
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    control_stop = False
    completed = 0
    for completed, (depth, slot) in enumerate(zip(config.ROUNDS, config.SLOTS, strict=True), 1):
        arm: dict[str, object] = {'init_seed': config.INIT_SEED}
        hashes: dict[str, str] = {}
        summary.update(current_round=depth, active_slot=slot, arm=arm, panel_hashes=hashes,
                       phase='TRAIN_LABELS')
        train_rows = config.TRAIN_ROWS[depth]
        assert_source(store)
        meter.check()
        train = panels(depth, 'train')
        if len(train) != train_rows:
            raise ValueError('wrong TRAIN panel length')
        hashes['train'] = train.digest()
        phase('MODEL')
        meter.check()
        engine = make(depth)
        best = fit_final(train, engine, seeded_order(train_rows, config.ORDER_SEED), slot,
                         arm, summary, settings, meter, store, phase=phase)
        if best[0] != f'model/{slot}.pt' or arm.get('epochs_completed') != config.EPOCHS:
            raise ValueError('incomplete final fit')
        arm['final_checkpoint'] = {'ref': best[0], 'sha256': best[1]}
        expected = config.counts(completed)
        before_test = expected.copy()
        before_test['real_blocks'] -= config.TEST_ROWS
        before_test['forward_rows'] -= config.TEST_ROWS
        _check_counts(meter, before_test)
        reload_best(engine, best, arm, summary, config.CHECKPOINT_BYTES, meter, store, phase=phase)
        phase('TEST')
        assert_source(store)
        meter.check()
        test = panels(depth, 'test')
        if len(test) != config.TEST_ROWS:
            raise ValueError('wrong TEST panel length')
        hashes['test'] = test.digest()
        logits = np.concatenate([predict_batch(engine, *test.batch(at), meter)
                                 for at in batch_indices(config.TEST_ROWS, config.BATCH_SIZE)])
        del engine
        scores = measure(train.labels, logits, test.labels)
        del train, logits, test
        model_score, constant_score = scores.get('model'), scores.get('constant')
        if not isinstance(model_score, dict) or not isinstance(constant_score, dict):
            raise ValueError('missing model or constant score')
        hits = model_score['correct_blocks']
        if (type(hits) is not int or not 0 <= hits <= config.TEST_ROWS
                or model_score['paper_hit'] is not (hits > 0)):
            raise ValueError('invalid paper hit')
        control_stop = depth == 1 and hits == 0
        phase('ROUND_SAVE')
        assert_source(store)
        meter.check()
        actual = _check_counts(meter, expected)
        test_scores = {'model': model_score, 'constant': constant_score}
        next_rounds = {**rounds, str(depth): {'arm': arm, 'test': test_scores,
                                             'panel_hashes': hashes, 'counts': actual}}
        pending = {**summary, 'phase': 'ROUND_SAVED', 'last_completed_round': depth,
                   'rounds': next_rounds,
                   'highest_hit_round': depth if hits else summary['highest_hit_round']}
        for key in ('active_slot', 'arm', 'panel_hashes'):
            del pending[key]
        store.write_snapshot({'summary': pending, 'counts': actual})
        saved = read_snapshot()
        if (saved.get('status') != 'RUNNING' or saved.get('summary') != pending
                or saved.get('counts') != actual):
            raise ValueError('saved round mismatch')
        summary.clear()
        summary.update(pending)
        rounds = next_rounds
        if control_stop:
            break

    if peaks is not None:
        summary['gpu_peaks'] = peaks()
    assert_source(store)
    meter.check()
    actual = _check_counts(meter, config.counts(completed))
    reason = 'POSITIVE_CONTROL_FAILED' if control_stop else 'FIXED_MATRIX_COMPLETE'
    summary.update(phase='CONTROL_STOP' if control_stop else 'COMPLETE',
                   matrix_completed=not control_stop, stop_reason=reason)
    store.finalize({'status': 'SUCCEEDED', 'summary': summary, 'counts': actual})
