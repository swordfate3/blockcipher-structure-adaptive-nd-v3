"""Schema2 per-cell TEST aggregates: per-label 2x8 joint correctness, no rows."""
from __future__ import annotations

from collections.abc import Mapping
from math import isclose, isfinite, log, sqrt
from typing import cast

import numpy as np
from numpy.typing import NDArray

from . import config

Labels = NDArray[np.uint8]
Logits = NDArray[np.float32]
Mask = NDArray[np.bool_]
_COUNT_KEYS = ('rows', 'correct', 'tp', 'tn', 'fp', 'fn')
_METRIC_KEYS = {*_COUNT_KEYS, 'accuracy', 'bce', 'positive_recall', 'negative_recall'}


def _positive(labels: Labels) -> Mask:
    if (type(labels) is not np.ndarray or labels.dtype != np.uint8
            or labels.ndim != 2 or labels.shape[1:] != (1,) or not len(labels)
            or len(labels) % 2 or np.any(labels > 1)
            or np.count_nonzero(labels) != len(labels) // 2):
        raise ValueError('expected a balanced binary UINT8 [N,1] label column')
    return cast(Mask, labels[:, 0] == 1)


def _measure(positive: Mask, logits: Logits) -> tuple[dict[str, object], Mask]:
    rows = len(positive)
    if (type(logits) is not np.ndarray or logits.dtype != np.float32
            or logits.shape != (rows, 1) or not np.isfinite(logits).all()):
        raise ValueError('expected a finite FP32 [N,1] logit column aligned with labels')
    flat = logits[:, 0].astype(np.float64)
    predicts_positive = flat >= 0.
    tp = int(np.count_nonzero(predicts_positive & positive))
    tn = int(np.count_nonzero(~predicts_positive & ~positive))
    half = rows // 2
    with np.errstate(under='ignore'):
        bce = float(np.logaddexp(0., np.where(positive, -flat, flat)).mean())
    return {
        'rows': rows, 'correct': tp + tn, 'accuracy': (tp + tn) / rows, 'bce': bce,
        'tp': tp, 'tn': tn, 'fp': half - tn, 'fn': half - tp,
        'positive_recall': tp / half, 'negative_recall': tn / half,
    }, predicts_positive == positive


def measure(labels: Labels, logits: Logits) -> dict[str, object]:
    """Score one balanced panel with a positive prediction for logit >= 0."""
    result, _ = _measure(_positive(labels), logits)
    return result


def _rows(rows: object) -> bool:
    return type(rows) is int and 0 < rows <= np.iinfo(np.intp).max and rows % 2 == 0


def _same(value: object, expected: object) -> bool:
    """Compare JSON fields without Python's bool/int/float equality coercions."""
    if type(value) is not type(expected):
        return False
    if isinstance(value, dict) and isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _same(value[key], entry) for key, entry in expected.items())
    if isinstance(value, list) and isinstance(expected, list):
        return len(value) == len(expected) and all(
            _same(left, right) for left, right in zip(value, expected, strict=True))
    return bool(value == expected)


def valid_metrics(value: object, rows: object) -> bool:
    """Check exact denominators, confusion counts, recalls, and a feasible BCE."""
    if not _rows(rows) or type(value) is not dict or value.keys() != _METRIC_KEYS:
        return False
    rows = cast(int, rows)
    half = rows // 2
    tp, tn, bce = value['tp'], value['tn'], value['bce']
    if (type(tp) is not int or not 0 <= tp <= half
            or type(tn) is not int or not 0 <= tn <= half
            or type(bce) is not float or not isfinite(bce) or bce < 0.):
        return False
    minimum_bce = ((rows - tp - tn) / rows) * log(2)
    if bce < minimum_bce and not isclose(bce, minimum_bce, rel_tol=1e-12):
        return False
    return _same(value, {
        'rows': rows, 'correct': tp + tn, 'accuracy': (tp + tn) / rows, 'bce': bce,
        'tp': tp, 'tn': tn, 'fp': half - tn, 'fn': half - tp,
        'positive_recall': tp / half, 'negative_recall': tn / half,
    })


def _interval(point: float, radius: float, minimum: float) -> dict[str, float]:
    return {'radius': radius, 'ci_lo': max(minimum, point - radius),
            'ci_hi': min(1., point + radius)}


def _label(candidate: str, baseline: str) -> str:
    return f'{candidate}-vs-{baseline}'


def _differences(joint: list[list[int]]) -> dict[tuple[str, str], tuple[int, int]]:
    """Cell bits (MSB first): true, predicted, predicted-correct; 1 means correct."""
    bits = {arm: 1 << (2 - index) for index, arm in enumerate(config.ANCHOR_ARMS)}
    return {(a, b): (
        sum(count for label in joint for cell, count in enumerate(label)
            if cell & bits[a] and not cell & bits[b]),
        sum(count for label in joint for cell, count in enumerate(label)
            if cell & bits[b] and not cell & bits[a]),
    ) for a, b in config.PAIRED}


def _endpoint(rounds: int, arms: dict[str, dict[str, object]], rows: int,
              joint: list[list[int]]) -> dict[str, object]:
    radius = sqrt(log(2 * config.CI_FAMILY / .05) / (2 * rows))
    intervals = {arm: _interval(cast(float, measure_['accuracy']), radius, 0.)
                 for arm, measure_ in arms.items()}
    pairs: dict[str, dict[str, object]] = {}
    for (candidate, baseline), (wins, losses) in _differences(joint).items():
        change = (wins - losses) / rows
        pairs[_label(candidate, baseline)] = {
            'candidate': candidate, 'baseline': baseline, 'rows': rows,
            'wins': wins, 'losses': losses, 'ties': rows - wins - losses, 'difference': change,
            **base_interval(change, 2 * radius, -1.),
        }
    return {'d': rounds, 'arms': arms, 'accuracy_intervals': intervals, 'paired': pairs,
            'joint_correctness': joint}


def base_interval(point: float, radius: float, minimum: float) -> dict[str, float]:
    return _interval(point, radius, minimum)


def test(labels: Labels, logits: Mapping[int, Mapping[str, Logits]]) -> dict[str, object]:
    positive = _positive(labels)
    rows = len(positive)
    if (not isinstance(logits, Mapping) or len(logits) != 1):
        raise ValueError('expected exactly one frozen endpoint')
    rounds = next(iter(logits))
    if (type(rounds) is not int or rounds not in config.CI_ENDPOINTS
            or not isinstance(logits[rounds], Mapping)
            or set(logits[rounds]) != set(config.ANCHOR_ARMS)):
        raise ValueError('expected exactly the frozen arm set at one endpoint')
    arms: dict[str, dict[str, object]] = {}
    cells = np.zeros(rows, dtype=np.uint8)
    for index, arm in enumerate(config.ANCHOR_ARMS):
        arms[arm], correct = _measure(positive, logits[rounds][arm])
        cells |= correct.astype(np.uint8) << (2 - index)
    joint = [np.bincount(cells[positive == label], minlength=8).tolist() for label in (0, 1)]
    endpoint = _endpoint(rounds, arms, rows, joint)
    return {'schema': 2, 'rows': rows, 'endpoints': [endpoint]}


def _saved_endpoint(value: object, rows: int, rounds: int | None) -> bool:
    if (type(value) is not dict or value.keys()
            != {'d', 'arms', 'accuracy_intervals', 'paired', 'joint_correctness'}):
        return False
    saved_rounds = value['d']
    if (type(saved_rounds) is not int or saved_rounds not in config.CI_ENDPOINTS
            or (rounds is not None and saved_rounds != rounds)):
        return False
    arms, joint = value['arms'], value['joint_correctness']
    if (type(arms) is not dict or arms.keys() != set(config.ANCHOR_ARMS)
            or not all(valid_metrics(arm, rows) for arm in arms.values())
            or type(joint) is not list or len(joint) != 2):
        return False
    for label in joint:
        if (type(label) is not list or len(label) != 8
                or any(type(count) is not int or count < 0 for count in label)
                or sum(label) != rows // 2):
            return False
    for index, arm in enumerate(config.ANCHOR_ARMS):
        tn, tp = (sum(count for cell, count in enumerate(label) if cell & (1 << (2 - index)))
                  for label in joint)
        if arms[arm]['tn'] != tn or arms[arm]['tp'] != tp or arms[arm]['correct'] != tn + tp:
            return False
    return _same(value, _endpoint(saved_rounds, arms, rows, joint))


def valid_test(value: object, rows: object, rounds: int | None = None) -> bool:
    if (not _rows(rows) or type(value) is not dict
            or value.keys() != {'schema', 'rows', 'endpoints'}
            or not _same(value['schema'], 2) or not _same(value['rows'], rows)):
        return False
    entries = value['endpoints']
    checked_rows = cast(int, rows)
    return (type(entries) is list and len(entries) == 1
            and _saved_endpoint(cast(list[object], entries)[0], checked_rows, rounds))
