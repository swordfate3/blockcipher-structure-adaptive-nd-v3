"""Full-word hits and bit scores across the Kimura round counts."""
from __future__ import annotations

from math import log, sqrt
from typing import cast

import numpy as np
from numpy.typing import NDArray

from ..fit import Floats, Labels, _bce_sum
from ..present64_frontier.metrics import _counts, _validate_labels


def _summarize(correct: NDArray[np.bool_], bce: float) -> dict[str, object]:
    result = _counts(correct, bce)
    blocks = int(correct.all(axis=1).sum())
    result.update(correct_blocks=blocks, block_accuracy=blocks / len(correct))
    return result


def measure(train: Labels, logits: Floats, target: Labels) -> dict[str, object]:
    """Score hard predictions and BCE, plus the TRAIN-only constant baseline."""
    if type(train) is not np.ndarray or type(target) is not np.ndarray:
        raise ValueError('expected label arrays')
    _validate_labels(train)
    _validate_labels(target)
    if (type(logits) is not np.ndarray or logits.dtype != np.float32
            or logits.shape != target.shape or not np.isfinite(logits).all()):
        raise ValueError('invalid logit panel')

    model = _summarize((logits >= 0) == target, _bce_sum(logits, target) / target.size)
    # A row's fraction of correct bits is one bounded observation. Bonferroni
    # across the three round counts is valid even though they share plaintexts.
    center = cast(float, model['accuracy'])
    radius = sqrt(log(2 * 3 / .05) / (2 * len(target)))
    # For this panel, beating 1 / (2**64 - q) requires at least one exact block.
    model.update(ci_lo=max(0., center - radius), ci_hi=min(1., center + radius),
                 paper_hit=model['correct_blocks'] != 0)

    train_ones = train.sum(axis=0)
    majority = 2 * train_ones > len(train)
    probability = (train_ones + .5) / (len(train) + 1)
    test_ones = target.sum(axis=0)
    loss = -np.dot(test_ones, np.log(probability)) - np.dot(
        len(target) - test_ones, np.log1p(-probability))
    constant = _summarize(target == majority, float(loss) / target.size)
    return {'model': model, 'constant': constant}
