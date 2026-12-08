"""Score the aligned PRESENT W(3,10) arms and the three-round window diagnostics."""
from __future__ import annotations

from collections.abc import Mapping
from math import isfinite, log, sqrt
from typing import cast

import numpy as np
from numpy.typing import NDArray

Bits = NDArray[np.uint8]
Floats = NDArray[np.float32]
Mask = NDArray[np.bool_]

ARMS = ('diff10', 'score3-only', 'joint')
PAIRS = (('joint-score3-only', 'joint', 'score3-only'),
         ('joint-diff10', 'joint', 'diff10'))
_ALPHA = .05
_FAMILY = 6
_CHANCE = .5


def _hard(values: object, shape: tuple[int, int], name: str) -> Mask:
    if (type(values) is not np.ndarray or values.shape != shape
            or values.dtype not in (np.dtype(np.uint8), np.dtype(np.float32))
            or not np.all((values == 0) | (values == 1))):
        raise ValueError(f'{name} must be a uint8 or FP32 binary array of shape {shape}')
    return cast(Mask, values == 1)


def _labels(labels: object) -> Mask:
    if not isinstance(labels, np.ndarray) or labels.ndim != 2 or labels.shape[1:] != (1,):
        raise ValueError('labels must be a balanced binary UINT8 column')
    rows = len(labels)
    if (not rows or rows % 2 or labels.dtype != np.dtype(np.uint8)
            or not np.all((labels == 0) | (labels == 1))):
        raise ValueError('labels must be a balanced binary UINT8 column')
    positive = cast(Mask, labels[:, 0] == 1)
    if int(np.count_nonzero(positive)) != rows // 2:
        raise ValueError('labels must be a balanced binary UINT8 column')
    return positive


def _logits(logits: object, rows: int, name: str = 'logits') -> Floats:
    if (type(logits) is not np.ndarray or logits.shape != (rows, 1)
            or logits.dtype != np.dtype(np.float32) or not np.all(np.isfinite(logits))):
        raise ValueError(f'{name} must be a finite FP32 [N,1] column aligned with labels')
    return cast(Floats, logits)


def _measure(positive: Mask, logits: Floats) -> tuple[dict[str, object], Mask]:
    rows = len(positive)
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
        'positive_recall': tp / (tp + fn),
        'negative_recall': tn / (tn + fp),
    }, decision


def measure(labels: Bits, logits: Floats) -> dict[str, object]:
    """Measure one balanced aligned DEV panel with logit >= 0 as the positive decision."""
    positive = _labels(labels)
    metrics, _ = _measure(positive, _logits(logits, len(positive)))
    return metrics


def _radius(rows: int) -> float:
    # Six two-sided 95% simultaneous Hoeffding–Bonferroni reference intervals.
    return sqrt(log(2 * _FAMILY / _ALPHA) / (2 * rows))


def _interval(mean: float, radius: float, lower: float = 0.) -> dict[str, float]:
    return {'ci_lo': max(lower, mean - radius), 'ci_hi': min(1., mean + radius)}


def _group(match: Mask) -> dict[str, int]:
    rows = len(match)
    correct_bits = int(np.count_nonzero(match))
    correct_windows = int(np.count_nonzero(np.all(match, axis=1)))
    return {
        'rows': rows, 'correct_bits': correct_bits,
        'wrong_bits': rows * 16 - correct_bits,
        'correct_windows': correct_windows,
        'wrong_windows': rows - correct_windows,
    }


def test(labels: Bits, downstream_logits: Mapping[str, Floats],
         predicted_diff3: Bits | Floats, true_diff3: Bits | Floats,
         predicted_score3: Floats, true_score3: Floats) -> dict[str, object]:
    """Score three downstream arms, two paired contrasts and one window agreement.

    ``downstream_logits`` must contain exactly ``diff10``, ``score3-only`` and
    ``joint`` in a shared row order. The source score columns are the frozen
    three-round classifier's logits on the predicted and true hard XOR windows;
    they remain descriptive and are not new comparison arms.
    """
    if (not isinstance(downstream_logits, Mapping)
            or set(downstream_logits) != set(ARMS)):
        raise ValueError(f'logits must contain exactly {", ".join(ARMS)}')
    positive = _labels(labels)
    rows = len(positive)
    predicted = _hard(predicted_diff3, (rows, 16), 'predicted_diff3')
    true = _hard(true_diff3, (rows, 16), 'true_diff3')
    source_predicted = _logits(predicted_score3, rows, 'predicted_score3')
    source_true = _logits(true_score3, rows, 'true_score3')

    match = predicted == true
    identical = np.all(match, axis=1)
    predicted_hard = source_predicted[:, 0] >= 0
    true_hard = source_true[:, 0] >= 0
    if np.any(identical & (predicted_hard != true_hard)):
        raise ValueError('identical score3 feature rows cannot flip hard predictions')

    radius = _radius(rows)
    arms: dict[str, dict[str, object]] = {}
    correct: dict[str, Mask] = {}
    for name in ARMS:
        logits = _logits(downstream_logits[name], rows, name)
        metrics, decision = _measure(positive, logits)
        arms[name] = {**metrics, **_interval(cast(float, metrics['accuracy']), radius)}
        correct[name] = cast(Mask, decision == positive)

    paired: dict[str, dict[str, object]] = {}
    for name, candidate, baseline in PAIRS:
        wins = int(np.count_nonzero(correct[candidate] & ~correct[baseline]))
        losses = int(np.count_nonzero(~correct[candidate] & correct[baseline]))
        difference = (wins - losses) / rows
        paired[name] = {
            'wins': wins, 'losses': losses, 'ties': rows - wins - losses,
            'difference': difference, **_interval(difference, 2 * radius, -1.),
        }

    correct_bits = int(np.count_nonzero(match))
    correct_windows = int(np.count_nonzero(identical))
    wrong_bits = rows * 16 - correct_bits
    wrong_windows = rows - correct_windows
    predicted_correct = cast(Mask, predicted_hard == positive)
    true_correct = cast(Mask, true_hard == positive)
    wins = int(np.count_nonzero(predicted_correct & ~true_correct))
    losses = int(np.count_nonzero(~predicted_correct & true_correct))
    if wins + losses > wrong_windows:
        raise ValueError('fixed score3 wins and losses exceed wrong windows')
    agreement = correct_windows / rows
    window = {
        'rows': rows, 'total_bits': rows * 16,
        'correct_bits': correct_bits, 'wrong_bits': wrong_bits,
        'correct_windows': correct_windows, 'wrong_windows': wrong_windows,
        'agreement': agreement,
        'per_bit_correct': np.count_nonzero(match, axis=0).tolist(),
        'groups': {
            'positive': _group(cast(Mask, match[positive])),
            'negative': _group(cast(Mask, match[~positive])),
        },
        'raw_score3': {
            'predicted': _measure(positive, source_predicted)[0],
            'true': _measure(positive, source_true)[0],
            'comparison': {'wins': wins, 'losses': losses,
                           'ties': rows - wins - losses},
        },
        **_interval(agreement, radius),
    }

    primary = cast(float, paired['joint-score3-only']['ci_lo']) > 0
    secondary = cast(float, paired['joint-diff10']['ci_lo']) > 0
    classification = ('JOINT_INPUTS' if primary and secondary
                      else 'SCORE3_ONLY' if secondary
                      else 'DIFF10_ONLY' if primary else 'INCONCLUSIVE')
    return {
        'arms': arms, 'paired': paired, 'window': window,
        'decision': {
            'alpha': _ALPHA, 'ci_family': _FAMILY, 'chance': _CHANCE,
            'primary': 'joint-score3-only', 'secondary': 'joint-diff10',
            'primary_positive': primary, 'secondary_positive': secondary,
            'joint_inputs_supported': primary and secondary,
            'score3_benefit_supported': secondary,
            'diff10_benefit_supported': primary,
            'classification': classification,
        },
    }
