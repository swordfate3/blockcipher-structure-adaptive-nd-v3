"""Summarize the three arms on an already collected common TEST panel."""
from __future__ import annotations

from collections.abc import Mapping
from math import log, sqrt
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

Labels = NDArray[np.uint8]
Logits = NDArray[np.float32]
Correct = NDArray[np.bool_]
Columns = slice | tuple[int, ...]

ARMS = ('baseline', 'routed', 'scrambled')
PRIMARY_GROUPS = {'present': ('group0', 'other48'), 'simon': ('high', 'low')}
_GROUPS: dict[str, dict[str, Columns]] = {
    'present': {
        'group0': slice(0, None, 4),
        'other48': tuple(i for i in range(64) if i % 4),
        'mod1': slice(1, None, 4),
        'mod2': slice(2, None, 4),
        'mod3': slice(3, None, 4),
    },
    'simon': {'high': slice(0, 16), 'low': slice(16, 32)},
}


class _BitScore(TypedDict):
    correct_bits: int
    total_bits: int
    accuracy: float


class _ArmScore(_BitScore):
    rows: int
    correct_blocks: int
    block_accuracy: float
    bce: float
    per_bit_correct: list[int]
    groups: dict[str, _BitScore]


def _validate_labels(labels: Labels, width: int) -> None:
    if (type(labels) is not np.ndarray or labels.dtype != np.uint8 or labels.ndim != 2
            or labels.shape[1] != width or not len(labels) or (labels > 1).any()):
        raise ValueError('expected a nonempty uint8 panel of binary labels')


def _bit_score(hits: int, total: int) -> _BitScore:
    return {'correct_bits': hits, 'total_bits': total, 'accuracy': hits / total}


def _arm_score(correct: Correct, bce: float, groups: Mapping[str, Columns]) -> _ArmScore:
    rows = len(correct)
    per_bit: list[int] = correct.sum(axis=0).tolist()
    blocks = int(correct.all(axis=1).sum())
    group_scores = {}
    for name, columns in groups.items():
        counts = per_bit[columns] if isinstance(columns, slice) else [per_bit[i] for i in columns]
        group_scores[name] = _bit_score(sum(counts), rows * len(counts))
    return {**_bit_score(sum(per_bit), correct.size), 'rows': rows, 'correct_blocks': blocks,
            'block_accuracy': blocks / rows, 'bce': bce, 'per_bit_correct': per_bit,
            'groups': group_scores}


def _paired(routed: Correct, other: Correct, radius: float) -> dict[str, float]:
    # Each row contributes its difference in bit accuracy, bounded by [-1, 1].
    row_hit_difference = routed.sum(axis=1) - other.sum(axis=1)
    difference = int(row_hit_difference.sum()) / routed.size
    return {'difference': difference, 'ci_lo': max(-1., difference - radius),
            'ci_hi': min(1., difference + radius)}


def measure(cipher: str, train_labels: Labels, logits: Mapping[str, Logits],
            test_labels: Labels) -> dict[str, object]:
    """Score common TEST rows in MSB0 order, with a TRAIN-only constant baseline."""
    if cipher not in _GROUPS:
        raise ValueError('unsupported cipher')
    width = 64 if cipher == 'present' else 32
    groups = _GROUPS[cipher]
    _validate_labels(train_labels, width)
    _validate_labels(test_labels, width)
    if set(logits) != set(ARMS):
        raise ValueError('expected baseline, routed and scrambled logits')

    bce: dict[str, float] = {}
    hits: dict[str, Correct] = {}
    result: dict[str, object] = {}
    rows, bits = len(test_labels), test_labels.size
    positive = test_labels != 0
    for arm in ARMS:
        panel = logits[arm]
        if (type(panel) is not np.ndarray or panel.dtype != np.float32
                or panel.shape != test_labels.shape or not np.isfinite(panel).all()):
            raise ValueError('invalid logit panel')
        signed = np.where(positive, -panel, panel).astype(np.float64)
        bce[arm] = float(np.logaddexp(0., signed).sum()) / bits
        hits[arm] = (panel >= 0) == positive
        result[arm] = _arm_score(hits[arm], bce[arm], groups)

    train_ones = train_labels.sum(axis=0)
    train_zeros = len(train_labels) - train_ones
    majority = train_ones > train_zeros
    # Jeffreys p = (ones + 1/2) / (train_rows + 1), evaluated in log-odds space.
    log_odds = np.log((train_ones + .5) / (train_zeros + .5))
    test_ones = test_labels.sum(axis=0)
    loss = (test_ones @ np.logaddexp(0., -log_odds)
            + (rows - test_ones) @ np.logaddexp(0., log_odds))
    result['constant'] = _arm_score(positive == majority, float(loss) / bits, groups)

    # Two sides × 12 prespecified comparisons at family alpha .05.
    radius = sqrt(2 * log(480) / rows)
    paired: dict[str, object] = {'rows': rows, 'radius': radius}
    for other in ('baseline', 'scrambled'):
        routed, control = hits['routed'], hits[other]
        contrast: dict[str, object] = {'overall': _paired(routed, control, radius),
                                       'bce_difference': bce['routed'] - bce[other]}
        for name in PRIMARY_GROUPS[cipher]:
            columns = groups[name]
            contrast[name] = _paired(routed[:, columns], control[:, columns], radius)
        paired[f'routed-{other}'] = contrast
    result['paired'] = paired
    return result
