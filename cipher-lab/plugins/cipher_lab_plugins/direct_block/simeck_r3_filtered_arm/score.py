"""Accuracy and paired correctness contrasts for the three shared TEST arms."""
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


def _endpoint(rounds: int, arms: dict[str, dict[str, object]], rows: int,
              differences: dict[tuple[str, str], tuple[int, int]]) -> dict[str, object]:
    radius = sqrt(log(2 * config.CI_FAMILY / .05) / (2 * rows))
    intervals = {arm: base._interval(cast(float, measure_['accuracy']), radius, 0.)
                 for arm, measure_ in arms.items()}
    pairs: dict[str, dict[str, object]] = {}
    for (candidate, baseline), (wins, losses) in differences.items():
        change = (wins - losses) / rows
        pairs[_label(candidate, baseline)] = {
            'candidate': candidate, 'baseline': baseline, 'rows': rows,
            'wins': wins, 'losses': losses, 'ties': rows - wins - losses, 'difference': change,
            **base._interval(change, 2 * radius, -1.),
        }
    return {'d': rounds, 'arms': arms, 'accuracy_intervals': intervals, 'paired': pairs}


def test(labels: base.Labels, logits: Mapping[int, Mapping[str, base.Logits]]) -> dict[str, object]:
    positive = base._positive(labels)
    rows = len(positive)
    base._validate(logits, config.ANCHOR_ARMS, rows)
    if set(logits) != set(config.D_ROUNDS):
        raise ValueError('expected exactly the frozen TEST endpoints')
    endpoints: list[dict[str, object]] = []
    for rounds in config.D_ROUNDS:
        arms: dict[str, dict[str, object]] = {}
        correct: dict[str, base.Mask] = {}
        for arm in config.ANCHOR_ARMS:
            arms[arm], correct[arm] = base._measure(positive, logits[rounds][arm])
        differences = {(a, b): (int(np.count_nonzero(correct[a] & ~correct[b])),
                                int(np.count_nonzero(correct[b] & ~correct[a])))
                       for a, b in config.PAIRED}
        endpoints.append(_endpoint(rounds, arms, rows, differences))
    return {'rows': rows, 'endpoints': endpoints}


def _saved_endpoint(value: object, rows: int, rounds: int) -> bool:
    if type(value) is not dict or value.keys() != {'d', 'arms', 'accuracy_intervals', 'paired'}:
        return False
    arms, pairs = value['arms'], value['paired']
    if (type(arms) is not dict or arms.keys() != set(config.ANCHOR_ARMS)
            or type(pairs) is not dict or pairs.keys() != {_label(a, b) for a, b in config.PAIRED}
            or not all(valid_metrics(arm, rows) for arm in arms.values())):
        return False
    differences: dict[tuple[str, str], tuple[int, int]] = {}
    for a, b in config.PAIRED:
        pair = pairs[_label(a, b)]
        if type(pair) is not dict:
            return False
        wins, losses = pair.get('wins'), pair.get('losses')
        if type(wins) is not int or type(losses) is not int or not 0 <= losses <= rows:
            return False
        candidate, baseline = arms[a], arms[b]
        low = sum(max(0, candidate[k] - baseline[k]) for k in ('tp', 'tn'))
        high = sum(min(candidate[k], rows // 2 - baseline[k]) for k in ('tp', 'tn'))
        if (not low <= wins <= high or wins + losses > rows
                or wins - losses != candidate['correct'] - baseline['correct']):
            return False
        differences[a, b] = wins, losses
    # Disagreement counts are Hamming distances on the shared TEST rows.
    disagreements = [wins + losses for wins, losses in differences.values()]
    if 2 * max(disagreements) > sum(disagreements):
        return False
    return base._same(value, _endpoint(rounds, arms, rows, differences))


def valid_test(value: object, rows: int) -> bool:
    if (not base._rows(rows) or type(value) is not dict or value.keys() != {'rows', 'endpoints'}
            or not base._same(value['rows'], rows)):
        return False
    entries = value['endpoints']
    return (type(entries) is list and len(entries) == len(config.D_ROUNDS)
            and all(_saved_endpoint(entry, rows, rounds)
                    for entry, rounds in zip(entries, config.D_ROUNDS, strict=True)))
