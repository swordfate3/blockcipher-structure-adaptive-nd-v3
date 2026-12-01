"""Score frozen PRESENT logits per key and summarize across keys."""
from __future__ import annotations

from collections.abc import Sequence
from math import sqrt
from statistics import fmean, stdev
from typing import Literal

import numpy as np

from .score import _GROUPS, Labels, Logits, _arm_score, _ArmScore, _validate_labels

_METRICS: tuple[Literal['accuracy', 'block_accuracy', 'bce'], ...] = (
    'accuracy', 'block_accuracy', 'bce',
)
_CI_KEYS = 64
_T_CRITICAL = 1.9983405425


def measure(logits: Logits, labels: Labels) -> _ArmScore:
    """Measure one key's absolute ciphertext bits with routed score conventions."""
    _validate_labels(labels, 64)
    if (type(logits) is not np.ndarray or logits.dtype != np.float32
            or logits.shape != labels.shape or not np.isfinite(logits).all()):
        raise ValueError('invalid logit panel')

    positive = labels != 0
    signed = np.where(positive, -logits, logits).astype(np.float64)
    bce = float(np.logaddexp(0., signed).mean())
    return _arm_score((logits >= 0) == positive, bce, _GROUPS['present'])


def summarize(scores: Sequence[_ArmScore]) -> dict[str, dict[str, float]]:
    """Weight keys equally and give an approximate 95% t interval only at 64 keys.

    The interval is conditional on the shared plaintext panel.
    """
    if not scores:
        raise ValueError('expected at least one key score')
    summary: dict[str, dict[str, float]] = {}
    for metric in _METRICS:
        values = [score[metric] for score in scores]
        mean = fmean(values)
        entry = {'mean': mean, 'min': min(values), 'max': max(values)}
        if metric == 'accuracy' and len(values) == _CI_KEYS:
            radius = _T_CRITICAL * stdev(values) / sqrt(_CI_KEYS)
            entry.update(ci_lo=mean - radius, ci_hi=mean + radius)
        summary[metric] = entry
    return summary
