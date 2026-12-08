"""Score the two-arm screened-minus-baseline TEST contrast.

Both arms consume the same full 128-bit seven-round ciphertext pairs. Screening
changes only which TRAIN pairs each arm sees, never the shared TEST panel.
"""
from __future__ import annotations

from math import isclose, isfinite, log, sqrt
from typing import cast

import numpy as np
from numpy.typing import NDArray

from ..present_w3_10_pair.score import measure, valid_metrics

Bits = NDArray[np.uint8]
Floats = NDArray[np.float32]
Mask = NDArray[np.bool_]

ARMS = ('baseline', 'screened')
_PAIRED_KEYS = frozenset(('candidate', 'baseline', 'rows', 'wins', 'losses', 'ties',
                          'difference', 'radius', 'ci_lo', 'ci_hi'))
_DECISION_KEYS = frozenset(('alpha', 'ci_family', 'chance', 'paired_width', 'criterion',
                            'primary', 'supported', 'screened_benefit_supported'))
_ALPHA = .05
_FAMILY = 1
_CHANCE = .5
_PRIMARY = 'screened-baseline'

__all__ = ('ARMS', 'measure', 'test', 'valid_metrics', 'valid_test')


def _number(value: object) -> float | None:
    if type(value) is int:
        return float(value) if abs(value).bit_length() < 1024 else None
    if type(value) is float and isfinite(value):
        return value
    return None


def _integer(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _labels(labels: object) -> Mask:
    if (type(labels) is not np.ndarray or labels.dtype != np.uint8
            or labels.ndim != 2 or labels.shape[1:] != (1,)):
        raise ValueError('labels must be a balanced binary UINT8 column')
    rows = len(labels)
    if (not rows or rows % 2 or not np.all((labels == 0) | (labels == 1))):
        raise ValueError('labels must be a balanced binary UINT8 column')
    positive = cast(Mask, labels[:, 0] == 1)
    if int(np.count_nonzero(positive)) != rows // 2:
        raise ValueError('labels must be a balanced binary UINT8 column')
    return positive


def _logits(logits: object, rows: int, name: str) -> Floats:
    if (type(logits) is not np.ndarray or logits.shape != (rows, 1)
            or logits.dtype != np.dtype(np.float32) or not np.all(np.isfinite(logits))):
        raise ValueError(f'{name} must be a finite FP32 [N,1] column aligned with labels')
    return cast(Floats, logits)


def _radius(rows: int) -> float:
    # Fixed two-sided 95% Hoeffding radius for the single paired contrast.
    return sqrt(2 * log(40) / rows)


def test(labels: Bits, baseline: Floats, screened: Floats) -> dict[str, object]:
    """Score the two aligned TEST arms and the sole screened-minus-baseline contrast.

    Both arms use the original hard pair labels on the same unscreened direct
    seven-round TEST panel. The paired unit is one row and the only inference
    interval is the two-sided 95% Hoeffding reference bound.
    """
    positive = _labels(labels)
    rows = len(positive)
    baseline_logits = _logits(baseline, rows, 'baseline')
    screened_logits = _logits(screened, rows, 'screened')
    arms = {
        'baseline': measure(labels, baseline_logits),
        'screened': measure(labels, screened_logits),
    }
    for slot in ARMS:
        metrics = arms[slot]
        if (metrics.get('rows') != rows or type(metrics.get('correct')) is not int
                or type(metrics.get('accuracy')) is not float
                or not isfinite(cast(float, metrics['accuracy']))):
            raise ValueError(f'invalid {slot} aggregate')
    baseline_correct = cast(Mask, (baseline_logits[:, 0] >= 0) == positive)
    screened_correct = cast(Mask, (screened_logits[:, 0] >= 0) == positive)
    wins = int(np.count_nonzero(screened_correct & ~baseline_correct))
    losses = int(np.count_nonzero(~screened_correct & baseline_correct))
    ties = rows - wins - losses
    difference = (wins - losses) / rows
    if wins - losses != (cast(int, arms['screened']['correct'])
                         - cast(int, arms['baseline']['correct'])):
        raise ValueError('inconsistent paired correctness counts')
    radius = _radius(rows)
    paired = {
        'candidate': 'screened', 'baseline': 'baseline', 'rows': rows,
        'wins': wins, 'losses': losses, 'ties': ties, 'difference': difference,
        'radius': radius, 'ci_lo': max(-1., difference - radius),
        'ci_hi': min(1., difference + radius),
    }
    supported = cast(float, paired['ci_lo']) > 0
    decision = {
        'alpha': _ALPHA, 'ci_family': _FAMILY, 'chance': _CHANCE,
        'paired_width': 2, 'criterion': 'paired_lower_bound_gt_zero',
        'primary': _PRIMARY, 'supported': supported,
        'screened_benefit_supported': supported,
    }
    return {'arms': arms, 'paired': paired, 'decision': decision}


def _paired_bounds(rows: int, baseline: dict[str, object],
                   candidate: dict[str, object]) -> tuple[int, int, int, int]:
    """Return feasible total wins and losses from each arm's class confusions."""
    half = rows // 2
    baseline_tp, baseline_tn = cast(int, baseline['tp']), cast(int, baseline['tn'])
    candidate_tp, candidate_tn = cast(int, candidate['tp']), cast(int, candidate['tn'])
    wins_low = (max(0, candidate_tp - baseline_tp)
                + max(0, candidate_tn - baseline_tn))
    wins_high = (min(candidate_tp, half - baseline_tp)
                 + min(candidate_tn, half - baseline_tn))
    losses_low = (max(0, baseline_tp - candidate_tp)
                  + max(0, baseline_tn - candidate_tn))
    losses_high = (min(baseline_tp, half - candidate_tp)
                   + min(baseline_tn, half - candidate_tn))
    return wins_low, wins_high, losses_low, losses_high


def valid_test(value: object, rows: object) -> dict[str, object] | None:
    """Return the exact persisted TEST aggregate, or None when inconsistent."""
    if (not isinstance(value, dict)
            or set(value) != {'arms', 'paired', 'decision'}
            or type(rows) is not int or rows <= 0 or rows % 2):
        return None
    test = cast(dict[str, object], value)
    arms = test.get('arms')
    paired = test.get('paired')
    decision = test.get('decision')
    if (not isinstance(arms, dict) or not isinstance(paired, dict)
            or not isinstance(decision, dict)
            or set(arms) != set(ARMS) or set(paired) != _PAIRED_KEYS
            or set(decision) != _DECISION_KEYS):
        return None
    valid = {name: valid_metrics(arms.get(name), rows) for name in ARMS}
    if any(entry is None for entry in valid.values()):
        return None
    counts = [_integer(paired.get(name)) for name in ('rows', 'wins', 'losses', 'ties')]
    if any(count is None for count in counts):
        return None
    paired_rows, wins, losses, ties = cast(list[int], counts)
    difference, radius = _number(paired.get('difference')), _number(paired.get('radius'))
    lo, hi = _number(paired.get('ci_lo')), _number(paired.get('ci_hi'))
    candidate = cast(dict[str, object], valid['screened'])
    baseline = cast(dict[str, object], valid['baseline'])
    wins_low, wins_high, losses_low, losses_high = _paired_bounds(rows, baseline, candidate)
    if (paired.get('candidate') != 'screened'
            or paired.get('baseline') != 'baseline'
            or paired_rows != rows or wins + losses + ties != rows
            or not wins_low <= wins <= wins_high
            or not losses_low <= losses <= losses_high
            or difference != (wins - losses) / rows or radius is None
            or not isclose(radius, sqrt(2 * log(40) / rows), rel_tol=1e-12, abs_tol=1e-15)
            or difference is None or lo is None or hi is None
            or wins - losses != cast(int, candidate['correct']) - cast(int, baseline['correct'])
            or (lo, hi) != (max(-1., difference - radius), min(1., difference + radius))):
        return None
    supported = decision.get('supported')
    if (decision.get('alpha') != .05 or decision.get('ci_family') != 1
            or decision.get('chance') != .5 or decision.get('paired_width') != 2
            or decision.get('criterion') != 'paired_lower_bound_gt_zero'
            or decision.get('primary') != _PRIMARY
            or type(supported) is not bool or supported is not (lo > 0)
            or decision.get('screened_benefit_supported') is not supported):
        return None
    return test
