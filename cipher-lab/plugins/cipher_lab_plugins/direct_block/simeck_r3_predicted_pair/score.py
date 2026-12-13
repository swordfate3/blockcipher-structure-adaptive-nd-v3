"""Paired d-scan scores with simultaneous accuracy bounds for fixed-key TEST rows."""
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
ANCHOR_ARMS = ('true', 'predicted')
CONTROL_ARMS = ('plaintext', 'shuffled')
_ALPHA = .05
_CHANCE = .5
_COUNT_KEYS = ('rows', 'correct', 'tp', 'tn', 'fp', 'fn')
_METRIC_KEYS = {*_COUNT_KEYS, 'accuracy', 'bce', 'positive_recall', 'negative_recall'}
_PAIRED_KEYS = {'candidate', 'baseline', 'rows', 'wins', 'losses', 'ties', 'difference',
                'radius', 'ci_lo', 'ci_hi'}
_ANCHOR_KEYS = {'d', 'arms', 'accuracy_intervals', 'paired', 'decision'}
_CONTROL_KEYS = {'d', 'arms', 'accuracy_intervals'}
_DECISION_KEYS = {'accuracy_advantage_supported', 'predicted_decline_supported',
                  'predicted_benefit_supported'}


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


def _radius(rows: int) -> float:
    """Two-sided Hoeffding radius under the frozen two-key Bonferroni family.

    The denominator is always the full 56-member family, including for the per-key
    intervals, so no per-key view is reported with a narrower interval.
    """
    return sqrt(log(2 * config.CI_FAMILY / _ALPHA) / (2 * rows))


def _interval(point: float, radius: float, minimum: float) -> dict[str, float]:
    return {'radius': radius, 'ci_lo': max(minimum, point - radius),
            'ci_hi': min(1., point + radius)}


def decision() -> dict[str, object]:
    return {'alpha': _ALPHA, 'ci_family': config.CI_FAMILY, 'chance': _CHANCE,
            'paired_width': 2, 'criterion': 'paired_two_sided_hoeffding',
            'primary': 'predicted-true'}


def _anchor(rounds: int, arms: dict[str, dict[str, object]], rows: int,
            wins: int, losses: int) -> dict[str, object]:
    radius = _radius(rows)
    intervals = {arm: _interval(cast(float, arms[arm]['accuracy']), radius, 0.)
                 for arm in ANCHOR_ARMS}
    change = (wins - losses) / rows
    paired_interval = _interval(change, 2 * radius, -1.)
    return {
        'd': rounds, 'arms': arms, 'accuracy_intervals': intervals,
        'paired': {
            'candidate': 'predicted', 'baseline': 'true', 'rows': rows,
            'wins': wins, 'losses': losses, 'ties': rows - wins - losses,
            'difference': change, **paired_interval,
        },
        'decision': {
            'accuracy_advantage_supported': {arm: item['ci_lo'] > _CHANCE
                                             for arm, item in intervals.items()},
            'predicted_decline_supported': paired_interval['ci_hi'] < 0.,
            'predicted_benefit_supported': paired_interval['ci_lo'] > 0.,
        },
    }


def _control(rounds: int, arms: dict[str, dict[str, object]], rows: int) -> dict[str, object]:
    radius = _radius(rows)
    return {'d': rounds, 'arms': arms,
            'accuracy_intervals': {arm: _interval(cast(float, arms[arm]['accuracy']),
                                                  radius, 0.) for arm in CONTROL_ARMS}}


def _validate(logits: Mapping[int, Mapping[str, Logits]], arms: tuple[str, ...],
              rows: int) -> None:
    if (not isinstance(logits, Mapping) or not logits
            or any(type(rounds) is not int or rounds <= 0 for rounds in logits)):
        raise ValueError('expected positive per-d endpoint keys')
    for endpoints in logits.values():
        if not isinstance(endpoints, Mapping) or tuple(sorted(endpoints)) != tuple(sorted(arms)):
            raise ValueError('expected exactly the frozen arms at every endpoint')
        for logit in endpoints.values():
            if (type(logit) is not np.ndarray or logit.dtype != np.float32
                    or logit.shape != (rows, 1)):
                raise ValueError('expected aligned FP32 [N,1] logit columns')


def test(labels: Labels, anchor_logits: Mapping[int, Mapping[str, Logits]],
         control_logits: Mapping[int, Mapping[str, Logits]]) -> dict[str, object]:
    """Score the anchor d-scan and the control endpoints on one shared label column."""
    positive = _positive(labels)
    rows = len(positive)
    _validate(anchor_logits, ANCHOR_ARMS, rows)
    _validate(control_logits, CONTROL_ARMS, rows)
    anchors: list[dict[str, object]] = []
    for rounds in sorted(anchor_logits):
        arms: dict[str, dict[str, object]] = {}
        correct: dict[str, Mask] = {}
        for arm in ANCHOR_ARMS:
            arms[arm], correct[arm] = _measure(positive, anchor_logits[rounds][arm])
        wins = int(np.count_nonzero(correct['predicted'] & ~correct['true']))
        losses = int(np.count_nonzero(correct['true'] & ~correct['predicted']))
        anchors.append(_anchor(rounds, arms, rows, wins, losses))
    controls = [_control(rounds, {arm: measure(labels, control_logits[rounds][arm])
                                  for arm in CONTROL_ARMS}, rows)
                for rounds in sorted(control_logits)]
    return {'rows': rows, 'anchor': anchors, 'controls': controls, 'decision': decision()}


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
    # Every incorrect prediction contributes at least log(2) to the loss.
    minimum_bce = ((rows - tp - tn) / rows) * log(2)
    if bce < minimum_bce and not isclose(bce, minimum_bce, rel_tol=1e-12):
        return False
    return _same(value, {
        'rows': rows, 'correct': tp + tn, 'accuracy': (tp + tn) / rows, 'bce': bce,
        'tp': tp, 'tn': tn, 'fp': half - tn, 'fn': half - tp,
        'positive_recall': tp / half, 'negative_recall': tn / half,
    })


def _saved_anchor(value: object, rows: int) -> dict[str, object] | None:
    """Rebuild one saved anchor entry from its own counts, if it is self-consistent."""
    if type(value) is not dict or value.keys() != _ANCHOR_KEYS or type(value['d']) is not int:
        return None
    arms, paired = value['arms'], value['paired']
    if (type(arms) is not dict or arms.keys() != set(ANCHOR_ARMS)
            or type(paired) is not dict or paired.keys() != _PAIRED_KEYS
            or not all(valid_metrics(arms[arm], rows) for arm in ANCHOR_ARMS)):
        return None
    wins, losses = paired['wins'], paired['losses']
    if (type(wins) is not int or type(losses) is not int or not 0 <= losses <= rows
            or not 0 <= wins <= rows):
        return None
    true, predicted = (cast(dict[str, int], arms[arm]) for arm in ANCHOR_ARMS)
    # Each class contributes an integer number of wins within its overlap bounds.
    half = rows // 2
    low = sum(max(0, predicted[key] - true[key]) for key in ('tp', 'tn'))
    high = sum(min(predicted[key], half - true[key]) for key in ('tp', 'tn'))
    if (not low <= wins <= high or wins + losses > rows
            or wins - losses != predicted['correct'] - true['correct']):
        return None
    rebuilt = _anchor(value['d'], cast(dict[str, dict[str, object]], arms),
                      rows, wins, losses)
    return rebuilt if _same(value, rebuilt) else None


def _saved_control(value: object, rows: int) -> dict[str, object] | None:
    if type(value) is not dict or value.keys() != _CONTROL_KEYS or type(value['d']) is not int:
        return None
    arms = value['arms']
    if (type(arms) is not dict or arms.keys() != set(CONTROL_ARMS)
            or not all(valid_metrics(arms[arm], rows) for arm in CONTROL_ARMS)):
        return None
    rebuilt = _control(value['d'], cast(dict[str, dict[str, object]], arms), rows)
    return rebuilt if _same(value, rebuilt) else None


def valid_test(value: object, rows: object) -> bool:
    """Check saved per-endpoint metrics, paired joint counts, intervals and decisions."""
    if not _rows(rows) or type(value) is not dict or value.keys() != {
            'rows', 'anchor', 'controls', 'decision'}:
        return False
    rows = cast(int, rows)
    anchors, controls = value['anchor'], value['controls']
    if (not _same(value['rows'], rows) or not _same(value['decision'], decision())
            or type(anchors) is not list or not anchors
            or type(controls) is not list or not controls):
        return False
    rebuilt = [_saved_anchor(entry, rows) for entry in cast(list[object], anchors)]
    if any(entry is None for entry in rebuilt):
        return False
    control_rebuilt = [_saved_control(entry, rows) for entry in cast(list[object], controls)]
    if any(entry is None for entry in control_rebuilt):
        return False
    # A scan is the frozen endpoint list in order, never a self-consistent subset.
    if ([cast(dict[str, object], entry)['d'] for entry in rebuilt] != list(config.D_ROUNDS)
            or [cast(dict[str, object], entry)['d'] for entry in control_rebuilt]
            != list(config.CONTROL_D)):
        return False
    return True
