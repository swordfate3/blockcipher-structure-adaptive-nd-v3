"""Evaluate complete bit predictions with plaintext-level confidence intervals."""
from __future__ import annotations

from collections.abc import Sequence
from math import log, sqrt
from typing import cast

import numpy as np

from ..fit import Floats, Labels, _bce_sum
from . import config

Score = dict[str, object]


def _validate_labels(labels: Labels) -> None:
    if (labels.dtype != np.uint8 or labels.ndim != 2 or labels.shape[1] != 64
            or not len(labels) or (labels > 1).any()):
        raise ValueError('expected nonempty 64-bit labels')


def _counts(correct: np.ndarray[tuple[int, ...], np.dtype[np.bool_]], bce: float) -> Score:
    per_bit = correct.sum(axis=0).tolist()
    hits = sum(per_bit)
    return dict(rows=len(correct), correct_bits=hits, total_bits=correct.size,
                accuracy=hits / correct.size, per_bit_correct=per_bit, bce=bce)


def score(logits: Floats, target: Labels) -> Score:
    _validate_labels(target)
    if logits.dtype != np.float32 or logits.shape != target.shape or not np.isfinite(logits).all():
        raise ValueError('invalid logit panel')
    result = _counts((logits >= 0) == target, _bce_sum(logits, target) / target.size)
    center = cast(float, result['accuracy'])
    radius = sqrt(log(2 * len(config.SLOTS) / .05) / (2 * len(target)))
    result.update(ci_lo=max(0., center - radius), ci_hi=min(1., center + radius))
    return result


def constant_score(train: Labels, target: Labels) -> Score:
    _validate_labels(train)
    _validate_labels(target)
    train_ones = train.sum(axis=0)
    majority = 2 * train_ones > len(train)
    probability = (train_ones + .5) / (len(train) + 1)
    test_ones = target.sum(axis=0)
    loss = -np.dot(test_ones, np.log(probability)) - np.dot(
        len(target) - test_ones, np.log1p(-probability))
    return _counts(target == majority, float(loss) / target.size)


def positive(scores: Sequence[Score]) -> bool:
    return len(scores) == config.REPEATS and all(cast(float, s['ci_lo']) > .51 for s in scores)


def near_random(scores: Sequence[Score]) -> bool:
    return len(scores) == config.REPEATS and all(
        .49 <= cast(float, s['ci_lo']) <= cast(float, s['ci_hi']) <= .51 for s in scores)
