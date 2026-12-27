"""Schema2 TEST aggregates: per-label joint correctness for the single peeled arm."""
from __future__ import annotations

from collections.abc import Mapping
from math import log, sqrt
from typing import cast

import numpy as np

from ..simeck_r3_predicted_pair import score as base
from ..simeck_r3_predicted_pair.score import measure as measure
from . import config

_CELLS = 1 << len(config.ARMS)
_KEYS = ('schema', 'rows', 'arms', 'accuracy_intervals', 'paired', 'joint_correctness')
_LN2_BOUND = log(2.0) + 1e-6


def valid_metrics(value: object, rows: object) -> bool:
    """Validate aggregate metrics including the exact ln(2) BCE upper bound at 100% accuracy."""
    if not base.valid_metrics(value, rows):
        return False
    record = cast(dict[str, object], value)
    if record['correct'] == record['rows'] and cast(float, record['bce']) > _LN2_BOUND:
        return False
    return True


def _differences(joint: list[list[int]]) -> dict[tuple[str, str], tuple[int, int]]:
    """Cell bits (MSB first) follow ``config.ARMS`` order; 1 means correct."""
    bits = {arm: 1 << (len(config.ARMS) - 1 - index) for index, arm in enumerate(config.ARMS)}
    return {
        (a, b): (
            sum(count for label in joint for cell, count in enumerate(label)
                if cell & bits[a] and not cell & bits[b]),
            sum(count for label in joint for cell, count in enumerate(label)
                if cell & bits[b] and not cell & bits[a]),
        )
        for a, b in config.PAIRED
    }


def _radius(rows: int) -> float:
    return sqrt(log(2 * config.CI_FAMILY / .05) / (2 * rows))


def _endpoint(arms: dict[str, dict[str, object]], rows: int,
              joint: list[list[int]]) -> dict[str, object]:
    radius = _radius(rows)
    intervals = {arm: base._interval(cast(float, arms[arm]['accuracy']), radius, 0.)
                 for arm in config.ARMS}
    pairs: dict[str, dict[str, object]] = {}
    for (candidate, baseline), (wins, losses) in _differences(joint).items():
        change = (wins - losses) / rows
        pairs[f'{candidate}-vs-{baseline}'] = {
            'candidate': candidate,
            'baseline': baseline,
            'rows': rows,
            'wins': wins,
            'losses': losses,
            'ties': rows - wins - losses,
            'difference': change,
            **base._interval(change, 2 * radius, -1.),
        }
    return {'arms': arms, 'accuracy_intervals': intervals, 'paired': pairs,
            'joint_correctness': joint}


def test(labels: base.Labels, logits_by_arm: Mapping[str, base.Logits]) -> dict[str, object]:
    """Score the single arm of one key on one shared label column."""
    positive = base._positive(labels)
    rows = len(positive)
    base._validate({config.SOURCE_ROUND: logits_by_arm}, config.ARMS, rows)
    arms: dict[str, dict[str, object]] = {}
    cells = np.zeros(rows, dtype=np.uint8)
    for index, arm in enumerate(config.ARMS):
        arms[arm], correct = base._measure(positive, logits_by_arm[arm])
        cells |= correct.astype(np.uint8) << (len(config.ARMS) - 1 - index)
    joint = [np.bincount(cells[positive == label], minlength=_CELLS).tolist() for label in (0, 1)]
    return {'schema': 2, 'rows': rows, **_endpoint(arms, rows, joint)}


def valid_test(value: object, rows: object) -> bool:
    if (not base._rows(rows) or type(value) is not dict or value.keys() != set(_KEYS)
            or not base._same(value['schema'], 2) or not base._same(value['rows'], rows)):
        return False
    rows = cast(int, rows)
    arms, joint = value['arms'], value['joint_correctness']
    if (type(arms) is not dict or arms.keys() != set(config.ARMS)
            or not all(valid_metrics(arm, rows) for arm in arms.values())
            or type(joint) is not list or len(joint) != 2):
        return False
    for label in joint:
        if (type(label) is not list or len(label) != _CELLS
                or any(type(count) is not int or count < 0 for count in label)
                or sum(label) != rows // 2):
            return False
    for index, arm in enumerate(config.ARMS):
        bit = 1 << (len(config.ARMS) - 1 - index)
        tn, tp = (sum(count for cell, count in enumerate(label) if cell & bit) for label in joint)
        if arms[arm]['tn'] != tn or arms[arm]['tp'] != tp or arms[arm]['correct'] != tn + tp:
            return False
    return base._same({key: value[key] for key in _KEYS if key not in ('schema', 'rows')},
                      _endpoint(cast(dict[str, dict[str, object]], arms), rows,
                                cast(list[list[int]], joint)))
