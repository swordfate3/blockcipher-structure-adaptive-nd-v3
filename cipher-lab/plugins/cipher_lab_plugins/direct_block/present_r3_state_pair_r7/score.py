"""Score aligned TEST rows and validate the persisted state-pair aggregates."""
from __future__ import annotations

from math import log, sqrt
from typing import cast

import numpy as np

from ..present_r3_r7_screen.score import Bits as Bits
from ..present_r3_r7_screen.score import Floats as Floats
from ..present_r3_r7_screen.score import _paired_bounds, measure, valid_metrics

ARMS = ('true', 'predicted')
_ALPHA = .05
_FAMILY = 3
_CHANCE = .5

__all__ = ('ARMS', 'measure', 'test', 'valid_metrics', 'valid_test')


def _interval(point: float, radius: float, lower: float) -> dict[str, float]:
    return {'radius': radius, 'ci_lo': max(lower, point - radius),
            'ci_hi': min(1., point + radius)}


def _aggregate(arms: dict[str, dict[str, object]], rows: int,
               wins: int, losses: int) -> dict[str, object]:
    # 2 * family / alpha = 120. The paired accuracy change is in [-1, 1].
    radius = sqrt(log(120) / (2 * rows))
    intervals = {name: _interval(cast(float, arms[name]['accuracy']), radius, 0.)
                 for name in ARMS}
    difference = (wins - losses) / rows
    paired_interval = _interval(difference, 2 * radius, -1.)
    return {
        'arms': arms,
        'accuracy_intervals': intervals,
        'paired': {
            'candidate': 'predicted', 'baseline': 'true', 'rows': rows,
            'wins': wins, 'losses': losses, 'ties': rows - wins - losses,
            'difference': difference, **paired_interval,
        },
        'decision': {
            'alpha': _ALPHA, 'ci_family': _FAMILY, 'chance': _CHANCE, 'paired_width': 2,
            'criterion': 'paired_lower_bound_gt_zero', 'primary': 'predicted-true',
            'accuracy_advantage_supported': {name: item['ci_lo'] > _CHANCE
                                             for name, item in intervals.items()},
            'predicted_benefit_supported': paired_interval['ci_lo'] > 0.,
        },
    }


def test(labels: Bits, true: Floats, predicted: Floats) -> dict[str, object]:
    """Measure the two arms on the same balanced panel with three simultaneous bounds."""
    arms = {'true': measure(labels, true), 'predicted': measure(labels, predicted)}
    positive = labels[:, 0] == 1
    true_correct = (true[:, 0] >= 0) == positive
    predicted_correct = (predicted[:, 0] >= 0) == positive
    wins = int(np.count_nonzero(predicted_correct & ~true_correct))
    losses = int(np.count_nonzero(true_correct & ~predicted_correct))
    return _aggregate(arms, len(positive), wins, losses)


def _same(value: object, expected: object) -> bool:
    """Compare JSON aggregates without accepting bool/int/float coercion."""
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict) and isinstance(value, dict):
        return set(value) == set(expected) and all(
            _same(value[key], child) for key, child in expected.items())
    return bool(value == expected)


def valid_test(value: object, rows: object) -> dict[str, object] | None:
    """Return the saved aggregate when all fields and joint counts are consistent."""
    if (type(value) is not dict or type(rows) is not int or rows <= 0 or rows % 2
            or rows > np.iinfo(np.intp).max):
        return None
    arms, paired = value.get('arms'), value.get('paired')
    if type(arms) is not dict or type(paired) is not dict:
        return None
    true = valid_metrics(arms.get('true'), rows)
    predicted = valid_metrics(arms.get('predicted'), rows)
    wins, losses = paired.get('wins'), paired.get('losses')
    if true is None or predicted is None or type(wins) is not int or type(losses) is not int:
        return None
    win_min, win_max, loss_min, loss_max = _paired_bounds(rows, true, predicted)
    if (not win_min <= wins <= win_max or not loss_min <= losses <= loss_max
            or wins + losses > rows
            or wins - losses != cast(int, predicted['correct']) - cast(int, true['correct'])):
        return None
    expected = _aggregate({'true': true, 'predicted': predicted}, rows, wins, losses)
    return cast(dict[str, object], value) if _same(value, expected) else None
