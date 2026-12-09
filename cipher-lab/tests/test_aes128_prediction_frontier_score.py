from __future__ import annotations

import json
from math import exp, log, log1p, sqrt
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.aes128_prediction_frontier.score import measure, valid_metrics
from numpy.typing import NDArray


def test_single_wrong_bit_costs_a_whole_block_and_bytes_keep_column_order() -> None:
    labels = np.zeros((3, 128), dtype=np.uint8)
    logits = np.full((3, 128), -2, dtype=np.float32)
    logits[0, 7] = 0.0
    logits[1, 8] = -0.0
    logits[1, 127] = 2.0

    score = cast(dict[str, object], measure(labels, logits, positive_counts=[0] * 128,
                                            train_rows=2)['model'])
    assert score['rows'] == 3
    assert score['correct_bits'] == 381
    assert score['total_bits'] == 384
    assert score['accuracy'] == 381 / 384
    assert score['correct_blocks'] == 1
    assert score['block_accuracy'] == 1 / 3
    byte_groups = [{'correct_bits': 24, 'total_bits': 24, 'accuracy': 1.0}] * 16
    for byte in (0, 1, 15):
        byte_groups[byte] = {'correct_bits': 23, 'total_bits': 24, 'accuracy': 23 / 24}
    assert score['bytes'] == byte_groups

    repaired = logits.copy()
    repaired[0, 7] = -2.0
    score = cast(dict[str, object], measure(labels, repaired, positive_counts=[0] * 128,
                                            train_rows=2)['model'])
    assert score['correct_bits'] == 382
    assert score['correct_blocks'] == 2


def test_constant_uses_jeffreys_train_frequencies_and_zero_majority_ties() -> None:
    labels = np.zeros((2, 128), dtype=np.uint8)
    labels[:, :8] = 1
    labels[0, 16:24] = 1
    logits = np.zeros((2, 128), dtype=np.float32)
    counts = np.array([0] * 8 + [1] * 8 + [2] * 8 + [1] * 104, dtype=np.uint64)

    result = measure(labels, logits, positive_counts=counts, train_rows=2)
    constant = cast(dict[str, object], result['constant'])
    expected = (24 * log(6) + 224 * log(2) + 8 * log(6 / 5)) / 256
    assert constant['bce'] == pytest.approx(expected)
    assert result['bce_gain'] == pytest.approx(expected - log(2))
    assert constant['correct_bits'] == 232
    assert constant['correct_blocks'] == 0
    groups = cast(list[dict[str, object]], constant['bytes'])
    assert [byte['correct_bits'] for byte in groups] == [0, 16, 8] + [16] * 13


def test_bce_stays_finite_with_extreme_float32_logits() -> None:
    labels = np.zeros((1, 128), dtype=np.uint8)
    labels[:, 64:] = 1
    extreme = np.finfo(np.float32).max
    logits = np.array([[-extreme] * 48 + [extreme] * 16 + [-extreme] * 16 +
                       [extreme] * 48], dtype=np.float32)
    with np.errstate(all='raise'):
        result = measure(labels, logits, positive_counts=[1] * 128, train_rows=2)
    model = cast(dict[str, object], result['model'])
    assert model['bce'] == pytest.approx(float(extreme) / 4)


def test_bce_preserves_small_losses_for_confident_correct_predictions() -> None:
    labels = np.tile(np.array([0, 1], dtype=np.uint8), (1, 64))
    logits = np.tile(np.array([-100, 100], dtype=np.float32), (1, 64))
    result = measure(labels, logits, positive_counts=[1] * 128, train_rows=2)
    model = cast(dict[str, object], result['model'])
    assert model['bce'] == pytest.approx(log1p(exp(-100)), rel=1e-12, abs=0)


@pytest.mark.parametrize('logit, label, center', [(-1., 1, 0.), (-1., 0, 1.), (0., 0, .5)])
def test_model_ci_uses_eight_cells_and_one_observation_per_block_row(
    logit: float, label: int, center: float,
) -> None:
    labels = np.full((128, 128), label, dtype=np.uint8).T
    if center == .5:
        labels[::2] = 1
    logits = np.full((128, 128), logit, dtype=np.float32)
    labels.flags.writeable = logits.flags.writeable = False

    result = measure(labels, logits, positive_counts=(0,) * 128, train_rows=1)
    model = cast(dict[str, object], result['model'])
    radius = sqrt(log(320) / 256)
    assert model['accuracy'] == center
    assert model['ci_lo'] == pytest.approx(max(0., center - radius))
    assert model['ci_hi'] == pytest.approx(min(1., center + radius))


@pytest.mark.parametrize('labels', [
    pytest.param([[0] * 128], id='list'),
    pytest.param(np.zeros((0, 128), dtype=np.uint8), id='empty'),
    pytest.param(np.zeros(128, dtype=np.uint8), id='rank'),
    pytest.param(np.zeros((1, 127), dtype=np.uint8), id='width'),
    pytest.param(np.zeros((1, 128), dtype=np.int8), id='dtype'),
    pytest.param(np.full((1, 128), 2, dtype=np.uint8), id='nonbinary'),
])
def test_measure_rejects_bad_labels(labels: object) -> None:
    with pytest.raises(ValueError, match='labels'):
        measure(cast(NDArray[np.uint8], labels), np.zeros((1, 128), dtype=np.float32),
                positive_counts=[0] * 128, train_rows=1)


@pytest.mark.parametrize('logits', [
    pytest.param([[0.0] * 128], id='list'),
    pytest.param(np.zeros((2, 128), dtype=np.float32), id='unaligned'),
    pytest.param(np.zeros((1, 128), dtype=np.float64), id='dtype'),
    pytest.param(np.full((1, 128), np.nan, dtype=np.float32), id='nan'),
    pytest.param(np.full((1, 128), np.inf, dtype=np.float32), id='inf'),
    pytest.param(np.full((1, 128), -np.inf, dtype=np.float32), id='neg-inf'),
])
def test_measure_rejects_bad_logits(logits: object) -> None:
    with pytest.raises(ValueError, match='logits'):
        measure(np.zeros((1, 128), dtype=np.uint8), cast(NDArray[np.float32], logits),
                positive_counts=[0] * 128, train_rows=1)


@pytest.mark.parametrize('counts', [
    pytest.param([0] * 127, id='width'),
    pytest.param(np.zeros((1, 128), dtype=np.int64), id='rank'),
    pytest.param(np.zeros(128, dtype=np.float64), id='float-array'),
    pytest.param([0] * 127 + [0.0], id='float-element'),
    pytest.param([0] * 127 + [False], id='bool-element'),
    pytest.param(np.zeros(128, dtype=np.bool_), id='bool-array'),
    pytest.param([0] * 127 + [-1], id='negative'),
    pytest.param([0] * 127 + [3], id='above-train-rows'),
])
def test_measure_rejects_bad_train_counts(counts: object) -> None:
    with pytest.raises(ValueError, match='positive_counts'):
        measure(np.zeros((1, 128), dtype=np.uint8), np.zeros((1, 128), dtype=np.float32),
                positive_counts=counts, train_rows=2)


@pytest.mark.parametrize('rows', [0, -1, True, 2.0])
def test_measure_rejects_nonpositive_or_noninteger_train_rows(rows: object) -> None:
    with pytest.raises(ValueError, match='train_rows'):
        measure(np.zeros((1, 128), dtype=np.uint8), np.zeros((1, 128), dtype=np.float32),
                positive_counts=[0] * 128, train_rows=cast(int, rows))


@pytest.fixture
def saved_metrics() -> dict[str, object]:
    labels = np.zeros((2, 128), dtype=np.uint8)
    logits = np.full((2, 128), -1, dtype=np.float32)
    logits[0, :8] = 1
    logits[1, :7] = 1
    return measure(labels, logits, positive_counts=[0] * 128, train_rows=2)


def test_valid_metrics_accepts_json_round_trip(saved_metrics: dict[str, object]) -> None:
    assert valid_metrics(json.loads(json.dumps(saved_metrics, allow_nan=False)), 2)
    assert cast(float, saved_metrics['bce_gain']) < 0


@pytest.mark.parametrize('rows', [0, -2, True, 2.0, 3])
def test_valid_metrics_rejects_wrong_row_count(
    saved_metrics: dict[str, object], rows: object,
) -> None:
    assert not valid_metrics(saved_metrics, rows)


@pytest.mark.parametrize('arm, field, value', [
    ('model', 'rows', 2.0),
    ('constant', 'correct_bits', 256.0),
    ('model', 'total_bits', 255),
    ('constant', 'correct_blocks', True),
    ('model', 'correct_blocks', 3),
    ('model', 'accuracy', .5),
    ('constant', 'bce', float('inf')),
    ('model', 'ci_lo', .5),
    ('model', 'bytes', []),
])
def test_valid_metrics_rejects_bad_saved_model_or_constant_fields(
    saved_metrics: dict[str, object], arm: str, field: str, value: object,
) -> None:
    cast(dict[str, object], saved_metrics[arm])[field] = value
    assert not valid_metrics(saved_metrics, 2)


@pytest.mark.parametrize('updates', [
    {'total_bits': 15},
    {'correct_bits': True},
    {'correct_bits': 2, 'accuracy': 2 / 16},
])
def test_valid_metrics_checks_byte_counts_and_reconciles_total_hits(
    saved_metrics: dict[str, object], updates: dict[str, object],
) -> None:
    model = cast(dict[str, object], saved_metrics['model'])
    groups = cast(list[dict[str, object]], model['bytes'])
    groups[0].update(updates)
    assert not valid_metrics(saved_metrics, 2)


@pytest.mark.parametrize('arm', ['model', 'constant'])
def test_valid_metrics_rejects_infeasible_block_and_byte_counts(
    saved_metrics: dict[str, object], arm: str,
) -> None:
    # The model's 15 errors in byte zero require two imperfect blocks. The
    # constant has no bit errors, so both blocks must be perfect.
    cast(dict[str, object], saved_metrics[arm]).update(correct_blocks=1, block_accuracy=.5)
    assert not valid_metrics(saved_metrics, 2)


@pytest.mark.parametrize('updates', [{'bce_gain': 0.}, {'labels': [[0] * 128]}])
def test_valid_metrics_rejects_wrong_bce_gain_and_extra_fields(
    saved_metrics: dict[str, object], updates: dict[str, object],
) -> None:
    saved_metrics.update(updates)
    assert not valid_metrics(saved_metrics, 2)
