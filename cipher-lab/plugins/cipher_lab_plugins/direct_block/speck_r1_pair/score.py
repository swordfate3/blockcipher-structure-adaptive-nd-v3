"""Schema2 TEST aggregates: per-label 2x8 joint correctness, no per-row outputs."""
from __future__ import annotations

from collections.abc import Mapping
from math import log, sqrt
from typing import cast

import numpy as np

from ..simeck_r3_predicted_pair import score as base
from ..simeck_r3_predicted_pair.score import measure as measure
from ..simeck_r3_predicted_pair.score import valid_metrics as valid_metrics
from . import config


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
    intervals = {arm: base._interval(cast(float, measure_['accuracy']), radius, 0.)
                 for arm, measure_ in arms.items()}
    pairs: dict[str, dict[str, object]] = {}
    for (candidate, baseline), (wins, losses) in _differences(joint).items():
        change = (wins - losses) / rows
        pairs[_label(candidate, baseline)] = {
            'candidate': candidate, 'baseline': baseline, 'rows': rows,
            'wins': wins, 'losses': losses, 'ties': rows - wins - losses, 'difference': change,
            **base._interval(change, 2 * radius, -1.),
        }
    return {'d': rounds, 'arms': arms, 'accuracy_intervals': intervals, 'paired': pairs,
            'joint_correctness': joint}


def test(labels: base.Labels, logits: Mapping[int, Mapping[str, base.Logits]]) -> dict[str, object]:
    positive = base._positive(labels)
    rows = len(positive)
    base._validate(logits, config.ANCHOR_ARMS, rows)
    if set(logits) != set(config.D_ROUNDS):
        raise ValueError('expected exactly the frozen TEST endpoints')
    endpoints: list[dict[str, object]] = []
    for rounds in config.D_ROUNDS:
        arms: dict[str, dict[str, object]] = {}
        cells = np.zeros(rows, dtype=np.uint8)
        for index, arm in enumerate(config.ANCHOR_ARMS):
            arms[arm], correct = base._measure(positive, logits[rounds][arm])
            cells |= correct.astype(np.uint8) << (2 - index)
        joint = [np.bincount(cells[positive == label], minlength=8).tolist() for label in (0, 1)]
        endpoints.append(_endpoint(rounds, arms, rows, joint))
    return {'schema': 2, 'rows': rows, 'endpoints': endpoints}


def _saved_endpoint(value: object, rows: int, rounds: int) -> bool:
    if (type(value) is not dict or value.keys()
            != {'d', 'arms', 'accuracy_intervals', 'paired', 'joint_correctness'}):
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
    # Reconstruct all three pair tables from one realizable joint distribution.
    return base._same(value, _endpoint(rounds, arms, rows, joint))


def valid_test(value: object, rows: int) -> bool:
    if (not base._rows(rows) or type(value) is not dict
            or value.keys() != {'schema', 'rows', 'endpoints'}
            or not base._same(value['schema'], 2) or not base._same(value['rows'], rows)):
        return False
    entries = value['endpoints']
    return (type(entries) is list and len(entries) == len(config.D_ROUNDS)
            and all(_saved_endpoint(entry, rows, rounds)
                    for entry, rounds in zip(entries, config.D_ROUNDS, strict=True)))
