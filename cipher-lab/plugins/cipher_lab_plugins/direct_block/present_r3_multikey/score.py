"""Score one shared logit panel against the ordered synthetic key labels."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import sqrt
from statistics import fmean, stdev
from typing import TypedDict

import numpy as np

from ..fit import Floats, Labels, _bce_sum
from ..routed_lstm.score import _arm_score, _ArmScore, _validate_labels
from . import config

_T_CRITICAL = 2.131449545559323  # t(15), two-sided 95% interval


class _KeyScore(TypedDict):
    key_id: str
    model: _ArmScore
    constant: _ArmScore


def _summarize(keys: Sequence[_KeyScore], *, interval: bool) -> dict[str, float | int]:
    model = [key['model'] for key in keys]
    constant = [key['constant'] for key in keys]
    differences = [m['accuracy'] - c['accuracy'] for m, c in zip(model, constant, strict=True)]
    mean_difference = fmean(differences)
    result: dict[str, float | int] = {
        'mean_accuracy': fmean(item['accuracy'] for item in model),
        'mean_constant_accuracy': fmean(item['accuracy'] for item in constant),
        'mean_bce': fmean(item['bce'] for item in model),
        'mean_constant_bce': fmean(item['bce'] for item in constant),
        'correct_blocks': sum(item['correct_blocks'] for item in model),
        'constant_correct_blocks': sum(item['correct_blocks'] for item in constant),
        'rows': sum(item['rows'] for item in model),
        'mean_accuracy_difference': mean_difference,
    }
    if interval:
        # Keys are the units. Condition on the common plaintexts and fixed model.
        radius = _T_CRITICAL * stdev(differences) / sqrt(len(differences))
        result.update(difference_ci_lo=mean_difference - radius,
                      difference_ci_hi=mean_difference + radius)
    return result


def measure(train_labels: Labels, logits: Floats,
            tests: Iterable[tuple[str, Labels]]) -> dict[str, object]:
    """Consume each configured key once and score its labels before requesting the next."""
    _validate_labels(train_labels, config.WIDTH)
    if len(train_labels) != config.TRAIN_ROWS:
        raise ValueError('invalid TRAIN label row count')
    if (type(logits) is not np.ndarray or logits.dtype != np.float32
            or logits.shape != (config.TEST_ROWS, config.WIDTH)
            or not np.isfinite(logits).all()):
        raise ValueError('invalid shared TEST logits')

    train_ones = train_labels.sum(axis=0)
    train_zeros = config.TRAIN_ROWS - train_ones
    majority = train_ones > train_zeros
    log_odds = np.log((train_ones + .5) / (train_zeros + .5))
    positive_loss = np.logaddexp(0., -log_odds)
    negative_loss = np.logaddexp(0., log_odds)
    predicted = logits >= 0

    keys: list[_KeyScore] = []
    stream = iter(tests)
    for expected in (*config.TRAIN_IDS, *config.HOLDOUT_IDS):
        try:
            key_id, labels = next(stream)
        except StopIteration:
            raise ValueError('incomplete TEST key stream') from None
        if key_id != expected:
            raise ValueError('unexpected or out-of-order TEST key')
        _validate_labels(labels, config.WIDTH)
        if len(labels) != config.TEST_ROWS:
            raise ValueError('invalid TEST label row count')
        ones = labels.sum(axis=0)
        constant_loss = ones @ positive_loss + (config.TEST_ROWS - ones) @ negative_loss
        keys.append({
            'key_id': expected,
            'model': _arm_score(predicted == labels, _bce_sum(logits, labels) / labels.size, {}),
            'constant': _arm_score(majority == labels, float(constant_loss) / labels.size, {}),
        })
        del labels  # release the current panel before advancing the producer

    end = object()
    if next(stream, end) is not end:
        raise ValueError('unexpected extra TEST key')
    split = len(config.TRAIN_IDS)
    return {'keys': keys, 'seen': _summarize(keys[:split], interval=False),
            'held_out': _summarize(keys[split:], interval=True)}
