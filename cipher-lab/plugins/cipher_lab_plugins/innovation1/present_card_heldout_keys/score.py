"""Aggregate aligned held-out predictions over anonymous contiguous key groups."""
from __future__ import annotations

from collections.abc import Mapping
from math import sqrt
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

# Student t(63) inverse survival at 1/40, 1/60, 1/120. Reproducible with
# mpmath 1.3.0 at mp.dps=70 by solving I_x(63/2, 1/2)/2 = tail, x=63/(63+t²).
# Rounded to 12 decimal places (absolute rounding error <= 5e-13).
_DF = 63
_ARM_T = 1.998340542521
_CROSS_KEY_T = 2.175742481602
_PAIRED_T = 2.459584073854
_QUANTILE_SOURCE = 'mpmath 1.3.0 (70 decimal digits, inverse regularized incomplete beta)'

Floats = NDArray[np.float32]
Labels = NDArray[np.uint8]
_Doubles = NDArray[np.float64]
_Bools = NDArray[np.bool_]


class Interval(TypedDict):
    lower: float
    upper: float


class _Range(TypedDict):
    min: float
    max: float


class ArmKey(TypedDict):
    group: int
    correct_pairs: int
    accuracy: float
    bce: float


class Arm(TypedDict):
    pairs: int
    correct_pairs: int
    accuracy: float
    accuracy_ci95: Interval
    bce: float
    recall: dict[str, float]
    confusion: dict[str, int]
    by_key: list[ArmKey]


class PairedKey(TypedDict):
    group: int
    accuracy_delta: float
    bce_delta: float


class Paired(TypedDict):
    both_correct: int
    per_pair_only_correct: int
    fixed_only_correct: int
    both_wrong: int
    accuracy_delta: float
    accuracy_delta_ci95_simultaneous: Interval
    bce_delta: float
    by_key: list[PairedKey]


class _Inference(TypedDict):
    method: str
    df: int
    family_alpha: float
    family_size: int
    critical_values: dict[str, float]
    source: str
    decimal_places: int


class _CrossSeed(TypedDict):
    lower: float
    passed: bool


class _CrossFamily(TypedDict):
    all_pass: bool
    by_seed: dict[str, _CrossSeed]


class _PairedFamily(TypedDict):
    all_pass: bool
    by_seed: dict[str, bool]


class _Acceptance(TypedDict):
    cross_key: _CrossFamily
    training_advantage: _PairedFamily


class Result(TypedDict):
    schema: int
    seeds: list[int]
    slots: list[str]
    test_keys: int
    rows_per_key: int
    arms: dict[str, Arm]
    paired: dict[str, Paired]
    inference: _Inference
    acceptance: _Acceptance
    seed_ranges: dict[str, _Range]


def _half_width(values: _Doubles, critical: float) -> float:
    return critical * float(values.std(ddof=1)) / sqrt(len(values))


def _interval(mean: float, values: _Doubles, critical: float) -> Interval:
    half = _half_width(values, critical)
    return {'lower': mean - half, 'upper': mean + half}


def _arm(z: Floats, y: _Bools, rows_per_key: int) -> tuple[Arm, _Bools, _Doubles, _Doubles]:
    prediction = z >= 0
    correct = prediction == y
    tp, tn = int((prediction & y).sum()), int((~prediction & ~y).sum())
    pairs = int(y.size)
    correct_by_key = correct.sum(axis=1)
    accuracy = correct_by_key / rows_per_key
    # FP64 softplus of the signed margin avoids cancellation and exp overflow.
    bce = np.logaddexp(0., np.where(y, -z, z).astype(np.float64)).mean(axis=1)
    mean = float(accuracy.mean())
    return ({
        'pairs': pairs,
        'correct_pairs': tp + tn,
        'accuracy': mean,
        'accuracy_ci95': _interval(mean, accuracy, _ARM_T),
        'bce': float(bce.mean()),
        'recall': {'0': tn / (pairs // 2), '1': tp / (pairs // 2)},
        'confusion': {'tn': tn, 'fp': pairs // 2 - tn, 'fn': pairs // 2 - tp, 'tp': tp},
        'by_key': [ArmKey(group=i, correct_pairs=int(count), accuracy=float(acc), bce=float(loss))
                   for i, (count, acc, loss) in enumerate(zip(correct_by_key, accuracy, bce,
                                                             strict=True))],
    }, correct, accuracy, bce)


def _paired(fixed: _Bools, per_pair: _Bools, bce_delta: _Doubles) -> Paired:
    per_pair_only = per_pair & ~fixed
    fixed_only = fixed & ~per_pair
    accuracy_delta = (per_pair_only.sum(axis=1) - fixed_only.sum(axis=1)) / fixed.shape[1]
    mean = float(accuracy_delta.mean())
    return {
        'both_correct': int((fixed & per_pair).sum()),
        'per_pair_only_correct': int(per_pair_only.sum()),
        'fixed_only_correct': int(fixed_only.sum()),
        'both_wrong': int((~fixed & ~per_pair).sum()),
        'accuracy_delta': mean,
        'accuracy_delta_ci95_simultaneous': _interval(mean, accuracy_delta, _PAIRED_T),
        'bce_delta': float(bce_delta.mean()),
        'by_key': [PairedKey(group=i, accuracy_delta=float(acc), bce_delta=float(loss))
                   for i, (acc, loss) in enumerate(zip(accuracy_delta, bce_delta, strict=True))],
    }


def _range(values: list[float]) -> _Range:
    return {'min': min(values), 'max': max(values)}


def measure(logits: Mapping[str, Floats], labels: Labels) -> Result:
    """Score the six frozen slots in panel row order. Group identity is positional.

    The caller owns row ordering across slots. With only logits and labels we
    can enforce the common shape and balance, but cannot detect a permutation
    within an otherwise valid column.
    """
    from . import config

    keys, rows = config.TEST_KEYS, config.TEST_ROWS_PER_KEY
    seeds, slots = config.SEEDS, config.SLOTS
    if (keys, rows, len(seeds), len(set(seeds))) != (_DF + 1, 2048, 3, 3) or slots != tuple(
        f's{seed}-{arm}' for seed in seeds for arm in ('fixed-key', 'per-pair-key')
    ):
        raise ValueError('INVALID_TEST_RECIPE')
    if set(logits) != set(slots):
        raise ValueError('INVALID_TEST_SLOTS')
    shape = (keys * rows, 1)
    if (not isinstance(labels, np.ndarray) or labels.dtype != np.uint8
            or labels.shape != shape or not (labels <= 1).all()):
        raise ValueError('INVALID_TEST_LABELS')
    y = labels.reshape(keys, rows) == 1
    if not (y.sum(axis=1) == rows // 2).all():
        raise ValueError('INVALID_TEST_KEY_BALANCE')
    for slot in slots:
        z = logits[slot]
        if (not isinstance(z, np.ndarray) or z.dtype != np.float32 or z.shape != shape
                or not np.isfinite(z).all()):
            raise ValueError('INVALID_TEST_LOGITS')

    arms: dict[str, Arm] = {}
    paired: dict[str, Paired] = {}
    cross: dict[str, _CrossSeed] = {}
    training: dict[str, bool] = {}
    for i, seed in enumerate(seeds):
        fixed, per_pair = slots[2 * i:2 * i + 2]
        arms[fixed], fixed_ok, _, fixed_bce = _arm(logits[fixed].reshape(keys, rows), y, rows)
        arms[per_pair], pair_ok, acc, pair_bce = _arm(logits[per_pair].reshape(keys, rows), y, rows)
        result = paired[str(seed)] = _paired(fixed_ok, pair_ok, pair_bce - fixed_bce)
        lower = arms[per_pair]['accuracy'] - _half_width(acc, _CROSS_KEY_T)
        cross[str(seed)] = {'lower': lower, 'passed': lower > 0.5}
        training[str(seed)] = result['accuracy_delta_ci95_simultaneous']['lower'] > 0.0

    return {
        'schema': 1,
        'seeds': list(seeds),
        'slots': list(slots),
        'test_keys': keys,
        'rows_per_key': rows,
        'arms': arms,
        'paired': paired,
        'inference': {
            'method': 'student-t-key-means-v1', 'df': _DF, 'family_alpha': 0.05,
            'family_size': len(seeds), 'source': _QUANTILE_SOURCE, 'decimal_places': 12,
            'critical_values': {'arm_two_sided': _ARM_T, 'cross_key_one_sided': _CROSS_KEY_T,
                                'paired_two_sided': _PAIRED_T},
        },
        'acceptance': {
            'cross_key': {'all_pass': all(seed['passed'] for seed in cross.values()),
                          'by_seed': cross},
            'training_advantage': {'all_pass': all(training.values()), 'by_seed': training},
        },
        'seed_ranges': {
            'fixed_key_accuracy': _range([arms[slot]['accuracy'] for slot in slots[::2]]),
            'per_pair_key_accuracy': _range([arms[slot]['accuracy'] for slot in slots[1::2]]),
            'accuracy_delta': _range([result['accuracy_delta'] for result in paired.values()]),
        },
    }
