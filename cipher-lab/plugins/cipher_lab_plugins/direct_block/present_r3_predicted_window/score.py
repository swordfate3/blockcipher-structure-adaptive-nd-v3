"""Score paired hard-window inputs and save the simultaneous reference intervals."""
from __future__ import annotations

from math import isfinite, log, sqrt
from typing import cast

import numpy as np
from numpy.typing import NDArray

Bits = NDArray[np.uint8] | NDArray[np.float32]
Logits = NDArray[np.float32]
Mask = NDArray[np.bool_]

_ALPHA = .05
_FAMILY = 6
_CHANCE = .5
_MARGIN = .02


def _hard(values: Bits, shape: tuple[int, int], name: str) -> Mask:
    if (not isinstance(values, np.ndarray) or values.shape != shape
            or values.dtype not in (np.dtype(np.uint8), np.dtype(np.float32))
            or not np.all((values == 0) | (values == 1))):
        raise ValueError(f'{name} must be a uint8 or FP32 binary array of shape {shape}')
    return cast(Mask, values == 1)


def _labels(labels: Bits) -> Mask:
    if not isinstance(labels, np.ndarray) or labels.ndim != 2 or not len(labels):
        raise ValueError('labels must be a nonempty binary column')
    return _hard(labels, (len(labels), 1), 'labels')[:, 0]


def _measure(positive: Mask, logits: Logits) -> tuple[dict[str, object], Mask]:
    rows = len(positive)
    if (not isinstance(logits, np.ndarray) or logits.shape != (rows, 1)
            or logits.dtype != np.dtype(np.float32) or not np.all(np.isfinite(logits))):
        raise ValueError('logits must be a finite FP32 column aligned with labels')
    decision = logits[:, 0] >= 0
    correct = int(np.count_nonzero(decision == positive))
    tp = int(np.count_nonzero(decision & positive))
    tn = int(np.count_nonzero(~decision & ~positive))
    fp = int(np.count_nonzero(decision & ~positive))
    fn = int(np.count_nonzero(~decision & positive))
    # Promote before computing and reducing the loss, even for extreme finite FP32 logits.
    signed = np.where(positive, -logits[:, 0], logits[:, 0]).astype(np.float64)
    with np.errstate(under='ignore'):
        bce = float(np.logaddexp(0., signed).mean())
    if not (isfinite(bce) and bce >= 0 and correct == tp + tn and rows == correct + fp + fn):
        raise ValueError('invalid BCE or confusion counts')
    return {
        'rows': rows, 'correct': correct, 'accuracy': correct / rows, 'bce': bce,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'positive_recall': tp / (tp + fn) if tp + fn else None,
        'negative_recall': tn / (tn + fp) if tn + fp else None,
    }, decision


def measure(labels: Bits, logits: Logits) -> dict[str, object]:
    """Measure one aligned panel with logit >= 0 as the positive decision."""
    metrics, _ = _measure(_labels(labels), logits)
    return metrics


def _interval(mean: float, radius: float, lower: float = 0.) -> dict[str, float]:
    return {'ci_lo': max(lower, mean - radius), 'ci_hi': min(1., mean + radius)}


def test(labels: Bits, a: Logits, b: Logits, c: Logits,
         real_windows: Bits, predicted_windows: Bits) -> dict[str, object]:
    """Measure A/B/C on one fixed TEST order, without modifying any input."""
    positive = _labels(labels)
    rows = len(positive)
    real = _hard(real_windows, (rows, 32), 'real windows')
    predicted = _hard(predicted_windows, (rows, 32), 'predicted windows')
    bit_match = real == predicted
    end_match = bit_match.reshape(rows, 2, 16).all(axis=2)
    pair_match = end_match.all(axis=1)

    # The family comprises three accuracies, two paired differences, and pair agreement.
    radius = sqrt(log(2 * _FAMILY / _ALPHA) / (2 * rows))
    arms, hard_decisions = {}, {}
    for name, logits in zip(('A', 'B', 'C'), (a, b, c), strict=True):
        arm, hard = _measure(positive, logits)
        arms[name] = {**arm, **_interval(cast(float, arm['accuracy']), radius)}
        hard_decisions[name] = hard
    if np.any(pair_match & (hard_decisions['A'] != hard_decisions['C'])):
        raise ValueError('A and C must agree on hard decisions for identical windows')

    baseline = hard_decisions['A'] == positive
    paired: dict[str, dict[str, object]] = {}
    within_band: dict[str, bool | None] = {}
    a_above_chance = cast(float, arms['A']['ci_lo']) > _CHANCE
    for name in ('B', 'C'):
        correct = hard_decisions[name] == positive
        wins = int(np.count_nonzero(correct & ~baseline))
        losses = int(np.count_nonzero(~correct & baseline))
        # Identical windows contribute zero to C-A, so nonzero differences are
        # bounded by the number of pairs with at least one bit mismatch.
        delta = (wins - losses) / rows
        ci = _interval(delta, 2 * radius, -1.)
        key = f'{name}-A'
        paired[key] = {'difference': delta, 'wins': wins, 'losses': losses,
                       'ties': rows - wins - losses, **ci}
        within_band[key] = (-_MARGIN <= ci['ci_lo'] <= ci['ci_hi'] <= _MARGIN
                            if a_above_chance else None)

    groups = {}
    for name, mask in (('positive', positive), ('negative', ~positive)):
        groups[name] = {
            'rows': int(np.count_nonzero(mask)),
            'bit_errors': int(np.count_nonzero(~bit_match[mask])),
            'end_errors': int(np.count_nonzero(~end_match[mask])),
            'pair_errors': int(np.count_nonzero(~pair_match[mask])),
        }
    correct_pairs = int(np.count_nonzero(pair_match))
    pair_accuracy = correct_pairs / rows
    return {
        'arms': arms, 'paired': paired,
        'window': {
            'rows': rows, 'correct_bits': int(np.count_nonzero(bit_match)), 'total_bits': rows * 32,
            'correct_ends': int(np.count_nonzero(end_match)), 'total_ends': rows * 2,
            'correct_pairs': correct_pairs, 'pair_accuracy': pair_accuracy,
            'per_bit_correct': np.count_nonzero(bit_match, axis=0).tolist(), 'groups': groups,
            **_interval(pair_accuracy, radius),
        },
        'decision': {'alpha': _ALPHA, 'ci_family': _FAMILY, 'chance': _CHANCE, 'margin': _MARGIN,
                     'a_above_chance': a_above_chance, 'within_band': within_band},
    }
