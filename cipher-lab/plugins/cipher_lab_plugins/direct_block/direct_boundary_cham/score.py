"""Simultaneous TEST intervals and the preregistered two-key transition rule."""
from __future__ import annotations

from collections.abc import Mapping
from math import log, sqrt
from typing import TypedDict

from ..cross_structure_state_pair.score import measure as measure
from ..cross_structure_state_pair.score import valid_metrics as valid_metrics
from . import config


class Interval(TypedDict):
    radius: float
    ci_lo: float
    ci_hi: float


class Decision(TypedDict):
    boundary: int | None
    reason: str
    suggested_predictor_offset: int | None


def interval(correct: int, rows: int) -> Interval:
    if type(rows) is not int or type(correct) is not int or not 0 <= correct <= rows or not rows:
        raise ValueError('invalid TEST counts')
    point = correct / rows
    radius = sqrt(log(2 * config.CI_FAMILY / config.ALPHA) / (2 * rows))
    return dict(radius=radius, ci_lo=max(0., point - radius), ci_hi=min(1., point + radius))


def boundaries(intervals: Mapping[str, Interval]) -> dict[str, Decision]:
    def decide(cipher: str, rounds: tuple[int, ...]) -> Decision:
        pending: Decision = dict(boundary=None, reason='UNBRACKETED',
                                 suggested_predictor_offset=None)
        if intervals.keys() != set(config.SLOTS):
            return {**pending, 'reason': 'INCOMPLETE'}
        by_round = [[intervals[f'{cipher}-r{r}-{key}'] for key in config.KEY_IDS] for r in rounds]
        low, high = config.EQUIVALENCE

        def at_chance(bounds: Interval) -> bool:
            return low <= bounds['ci_lo'] <= .5 <= bounds['ci_hi'] <= high

        equivalent = [all(at_chance(bounds) for bounds in pair) for pair in by_round]
        above = [all(x['ci_lo'] > .5 for x in pair) for pair in by_round]
        # Track reversals per key, even when the other key was not equivalent.
        for key_rounds in zip(*by_round, strict=True):
            seen_equivalent = False
            for bounds in key_rounds:
                if bounds['ci_hi'] < .5 or (seen_equivalent and bounds['ci_lo'] > .5):
                    return {**pending, 'reason': 'CONTRADICTORY'}
                seen_equivalent |= at_chance(bounds)
        for at in range(1, len(rounds) - 1):
            if above[at - 1] and equivalent[at] and equivalent[at + 1]:
                boundary = rounds[at]
                return dict(boundary=boundary, reason='BRACKETED',
                            suggested_predictor_offset=boundary - 1)
        return pending

    return {cipher: decide(cipher, rounds) for cipher, rounds in config.ROUNDS.items()}
