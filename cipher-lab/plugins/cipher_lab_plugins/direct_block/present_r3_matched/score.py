"""Read-only scoring from one shared TEST panel and the two existing logit arrays."""
from __future__ import annotations

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from ..fit import Floats, Labels, _bce_sum
from ..present64_frontier.metrics import _validate_labels
from ..present_kimura.score import _summarize
from .config import paired_radius

Correct = NDArray[np.bool_]


class Scores(TypedDict):
    sharedm: dict[str, object]
    lstm: dict[str, object]
    constant: dict[str, object]
    paired: dict[str, object]


def _score(correct: Correct, bce: float) -> dict[str, object]:
    result = _summarize(correct, bce)
    groups = {}
    for index in range(4):
        subset = correct[:, index::4]
        hits = int(subset.sum())
        groups[str(index)] = dict(correct_bits=hits, total_bits=subset.size,
                                  accuracy=hits / subset.size)
    result['groups'] = groups
    return result


def _interval(sharedm: Correct, lstm: Correct, radius: float) -> dict[str, float]:
    # Average paired differences across plaintexts. Bits within a row are dependent.
    difference = float((sharedm.mean(axis=1) - lstm.mean(axis=1)).mean())
    return dict(difference=difference, ci_lo=max(-1., difference - radius),
                ci_hi=min(1., difference + radius))


def measure(train: Labels, sharedm: Floats, lstm: Floats, target: Labels) -> Scores:
    if type(train) is not np.ndarray or type(target) is not np.ndarray:
        raise ValueError('expected label arrays')
    _validate_labels(train)
    _validate_labels(target)
    for logits in (sharedm, lstm):
        if (type(logits) is not np.ndarray or logits.dtype != np.float32
                or logits.shape != target.shape or not np.isfinite(logits).all()):
            raise ValueError('invalid logit panel')
    hits_m = (sharedm >= 0) == target
    hits_lstm = (lstm >= 0) == target
    radius = paired_radius(len(target))

    train_ones = train.sum(axis=0)
    majority = 2 * train_ones > len(train)
    probability = (train_ones + .5) / (len(train) + 1)
    test_ones = target.sum(axis=0)
    loss = -np.dot(test_ones, np.log(probability)) - np.dot(
        len(target) - test_ones, np.log1p(-probability))
    constant = _score(target == majority, float(loss) / target.size)
    constant.update(train_rows=len(train), train_ones=train_ones.tolist(),
                    train_majority=majority.astype(np.uint8).tolist(),
                    train_probability_ones=probability.tolist())
    return {
        'sharedm': _score(hits_m, _bce_sum(sharedm, target) / target.size),
        'lstm': _score(hits_lstm, _bce_sum(lstm, target) / target.size),
        'constant': constant,
        'paired': dict(rows=len(target), radius=radius,
                       overall=_interval(hits_m, hits_lstm, radius),
                       group0=_interval(hits_m[:, ::4], hits_lstm[:, ::4], radius)),
    }
