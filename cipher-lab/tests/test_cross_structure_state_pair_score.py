"""Artificial-only checks for the binary and paired scoring contract."""
from __future__ import annotations

import json
from math import log, nextafter, sqrt
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.cross_structure_state_pair import score
from numpy.typing import NDArray


def _labels(rows: int = 4) -> NDArray[np.uint8]:
    return np.tile(np.array([[0], [1]], dtype=np.uint8), (rows // 2, 1))


def test_binary_baseline_and_json_roundtrip() -> None:
    labels = _labels()
    zero = np.zeros_like(labels, dtype=np.float32)
    arm = score.measure(labels, zero)
    assert arm == {'rows': 4, 'correct': 2, 'accuracy': 0.5, 'bce': log(2),
                   'tp': 2, 'tn': 0, 'fp': 2, 'fn': 0,
                   'positive_recall': 1., 'negative_recall': 0.}
    value = score.test(labels, zero, zero)
    assert score.valid_metrics(arm, 4) is True
    assert score.valid_test(json.loads(json.dumps(value)), 4) is True
    assert score.valid_test(value, 6) is False
    assert score.valid_metrics(arm, 6) is False
    assert score.valid_test(value, True) is False
    assert score.valid_test(value, 4.0) is False


def test_full_denominator_family_and_decline() -> None:
    labels = _labels(65_536)
    perfect = 2 * labels.astype(np.float32) - 1
    result: dict[str, Any] = score.test(labels, perfect, -perfect)
    radius = sqrt(log(600) / (2 * len(labels)))
    assert result['accuracy_intervals'] == {
        'c7': {'radius': radius, 'ci_lo': 1. - radius, 'ci_hi': 1.},
        'c10': {'radius': radius, 'ci_lo': 0., 'ci_hi': radius},
    }
    assert result['paired'] == {
        'candidate': 'c10', 'baseline': 'c7', 'rows': len(labels), 'wins': 0,
        'losses': len(labels), 'ties': 0, 'difference': -1., 'radius': 2 * radius,
        'ci_lo': -1., 'ci_hi': -1. + 2 * radius,
    }
    assert result['decision']['accuracy_advantage_supported'] == {'c7': True, 'c10': False}
    assert result['decision']['decline_supported'] is True
    assert result['decision']['ci_family'] == 15
    assert score.valid_test(result, len(labels)) is True


def test_pairing_uses_ordered_rows_and_class_feasibility() -> None:
    labels = _labels()
    c7 = np.array([[1.], [1.], [1.], [-1.]], dtype=np.float32)
    c10 = np.array([[-1.], [-1.], [1.], [-1.]], dtype=np.float32)
    value: dict[str, Any] = score.test(labels, c7, c10)
    assert tuple(value['paired'][k] for k in ('wins', 'losses', 'ties')) == (1, 1, 2)
    assert score.valid_test(value, 4) is True
    # The overall correct totals tie, but the correct rows are in opposite classes.
    value['paired'].update(wins=0, losses=0, ties=4)
    assert score.valid_test(value, 4) is False


@pytest.mark.parametrize('bad', [True, float('nan'), float('inf'), -1., '0.69'])
def test_invalid_saved_bce(bad: object) -> None:
    labels = _labels()
    logits = labels.astype(np.float32)
    value: dict[str, Any] = score.test(labels, logits, logits)
    value['arms']['c7']['bce'] = bad
    assert score.valid_metrics(value['arms']['c7'], 4) is False
    assert score.valid_test(value, 4) is False


def test_saved_bce_respects_incorrect_fraction_lower_bound() -> None:
    labels = _labels()
    logits = np.zeros_like(labels, dtype=np.float32)
    value: dict[str, Any] = score.test(labels, logits, logits)
    arm = value['arms']['c7']
    lower_bound = 0.5 * log(2)
    for bce in (lower_bound, nextafter(lower_bound, 0.)):
        arm['bce'] = bce
        assert score.valid_metrics(arm, 4) is True
        assert score.valid_test(value, 4) is True
    arm['bce'] = lower_bound - 1e-6
    assert score.valid_metrics(arm, 4) is False
    assert score.valid_test(value, 4) is False


@pytest.mark.parametrize(('path', 'bad'), [
    (('arms', 'c10', 'tp'), True),
    (('arms', 'c10', 'accuracy'), 0.75),
    (('paired', 'difference'), float('nan')),
    (('paired', 'ties'), 2),
    (('decision', 'decline_supported'), 0),
    (('accuracy_intervals', 'c7', 'ci_hi'), 0.99),
])
def test_invalid_saved_consistency(path: tuple[str, ...], bad: object) -> None:
    labels = _labels()
    logits = labels.astype(np.float32)
    value: dict[str, Any] = score.test(labels, logits, logits)
    entry = value
    for key in path[:-1]:
        entry = entry[key]
    entry[path[-1]] = bad
    assert score.valid_test(value, 4) is False


def test_invalid_arrays_and_extreme_finite_logits() -> None:
    labels = _labels()
    logits = labels.astype(np.float32)
    for invalid in (labels[:0], labels[:3], labels[:, 0], labels.astype(np.int64),
                    np.zeros_like(labels), np.full_like(labels, 2)):
        with pytest.raises(ValueError):
            score.measure(cast(NDArray[np.uint8], invalid), logits)
    for invalid_logit in (logits[:2], logits[:, 0], logits.astype(np.float64),
                          np.full_like(logits, np.nan), np.full_like(logits, np.inf)):
        with pytest.raises(ValueError):
            score.test(labels, logits, cast(NDArray[np.float32], invalid_logit))
    extreme = np.full_like(logits, np.finfo(np.float32).max)
    assert score.valid_metrics(score.measure(labels, extreme), 4) is True
