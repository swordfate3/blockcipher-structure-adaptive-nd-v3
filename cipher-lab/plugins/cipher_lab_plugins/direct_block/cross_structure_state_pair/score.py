"""Binary scores and simultaneous accuracy bounds for aligned C7/C10 TEST rows."""
from __future__ import annotations

from math import isclose, isfinite, log, sqrt
from typing import cast

import numpy as np
from numpy.typing import NDArray

from . import config

Labels = NDArray[np.uint8]
Logits = NDArray[np.float32]
Mask = NDArray[np.bool_]
ARMS = ('c7', 'c10')
_ALPHA = .05
_CHANCE = .5
_COUNT_KEYS = ('rows', 'correct', 'tp', 'tn', 'fp', 'fn')
_METRIC_KEYS = {*_COUNT_KEYS, 'accuracy', 'bce', 'positive_recall', 'negative_recall'}


def _positive(labels: Labels) -> Mask:
    if (type(labels) is not np.ndarray or labels.dtype != np.uint8
            or labels.ndim != 2 or labels.shape[1:] != (1,) or not len(labels)
            or len(labels) % 2 or np.any(labels > 1)):
        raise ValueError('expected a balanced binary UINT8 [N,1] label column')
    positive = cast(Mask, labels[:, 0] == 1)
    if np.count_nonzero(positive) != len(labels) // 2:
        raise ValueError('expected a balanced binary UINT8 [N,1] label column')
    return positive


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


def _interval(point: float, radius: float, minimum: float) -> dict[str, float]:
    return {'radius': radius, 'ci_lo': max(minimum, point - radius),
            'ci_hi': min(1., point + radius)}


def _aggregate(arms: dict[str, dict[str, object]], rows: int,
               wins: int, losses: int) -> dict[str, object]:
    family = config.CI_FAMILY
    radius = sqrt(log(2 * family / _ALPHA) / (2 * rows))
    intervals = {arm: _interval(cast(float, arms[arm]['accuracy']), radius, 0.) for arm in ARMS}
    change = (wins - losses) / rows
    paired_interval = _interval(change, 2 * radius, -1.)
    return {
        'arms': arms, 'accuracy_intervals': intervals,
        'paired': {
            'candidate': 'c10', 'baseline': 'c7', 'rows': rows,
            'wins': wins, 'losses': losses, 'ties': rows - wins - losses,
            'difference': change, **paired_interval,
        },
        'decision': {
            'alpha': _ALPHA, 'ci_family': family, 'chance': _CHANCE, 'paired_width': 2,
            'criterion': 'paired_upper_bound_lt_zero', 'primary': 'c10-c7',
            'accuracy_advantage_supported': {arm: item['ci_lo'] > _CHANCE
                                             for arm, item in intervals.items()},
            'decline_supported': paired_interval['ci_hi'] < 0.,
        },
    }


def test(labels: Labels, c7_logits: Logits, c10_logits: Logits) -> dict[str, object]:
    """Score aligned rows and the paired change in correctness from C7 to C10."""
    positive = _positive(labels)
    c7, c7_correct = _measure(positive, c7_logits)
    c10, c10_correct = _measure(positive, c10_logits)
    wins = int(np.count_nonzero(c10_correct & ~c7_correct))
    losses = int(np.count_nonzero(c7_correct & ~c10_correct))
    return _aggregate({'c7': c7, 'c10': c10}, len(positive), wins, losses)


def _rows(rows: object) -> bool:
    return type(rows) is int and 0 < rows <= np.iinfo(np.intp).max and rows % 2 == 0


def _same(value: object, expected: object) -> bool:
    """Compare JSON fields without Python's bool/int/float equality coercions."""
    if type(value) is not type(expected):
        return False
    if isinstance(value, dict) and isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _same(value[key], entry) for key, entry in expected.items())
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
    # Every incorrect prediction contributes at least log(2) to the loss.
    minimum_bce = ((rows - tp - tn) / rows) * log(2)
    if bce < minimum_bce and not isclose(bce, minimum_bce, rel_tol=1e-12):
        return False
    return _same(value, {
        'rows': rows, 'correct': tp + tn, 'accuracy': (tp + tn) / rows, 'bce': bce,
        'tp': tp, 'tn': tn, 'fp': half - tn, 'fn': half - tp,
        'positive_recall': tp / half, 'negative_recall': tn / half,
    })


def valid_test(value: object, rows: object) -> bool:
    """Check saved metrics, class-feasible joint counts, intervals, and decisions."""
    if type(value) is not dict or not _rows(rows):
        return False
    rows = cast(int, rows)
    arms, paired = value.get('arms'), value.get('paired')
    if (type(arms) is not dict or set(arms) != set(ARMS) or type(paired) is not dict
            or not all(valid_metrics(arms[arm], rows) for arm in ARMS)):
        return False
    c7, c10 = (cast(dict[str, int], arms[arm]) for arm in ARMS)
    wins, losses = paired.get('wins'), paired.get('losses')
    if type(wins) is not int or type(losses) is not int or not 0 <= losses <= rows:
        return False
    # Each class contributes an integer number of wins within its overlap bounds.
    half = rows // 2
    low = sum(max(0, c10[k] - c7[k]) for k in ('tp', 'tn'))
    high = sum(min(c10[k], half - c7[k]) for k in ('tp', 'tn'))
    if not low <= wins <= high or wins - losses != c10['correct'] - c7['correct']:
        return False
    return _same(value, _aggregate(arms, rows, wins, losses))
