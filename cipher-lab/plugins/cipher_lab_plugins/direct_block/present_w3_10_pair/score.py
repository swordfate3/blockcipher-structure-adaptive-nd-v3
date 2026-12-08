"""Score the paired assisted-minus-baseline TEST contrast and descriptive source arm."""
from __future__ import annotations

from math import isfinite, log, sqrt
from typing import cast

import numpy as np
from numpy.typing import NDArray

Bits = NDArray[np.uint8]
Floats = NDArray[np.float32]
Mask = NDArray[np.bool_]

ARMS = ('baseline', 'assisted', 'frozen-source')
_METRIC_KEYS = frozenset(('rows', 'correct', 'accuracy', 'bce', 'tp', 'tn', 'fp', 'fn',
                          'positive_recall', 'negative_recall'))
_ALPHA = .05
_FAMILY = 1
_CHANCE = .5


def _labels(labels: object) -> Mask:
    if (type(labels) is not np.ndarray or labels.dtype != np.uint8
            or labels.ndim != 2 or labels.shape[1:] != (1,)):
        raise ValueError('labels must be a balanced binary UINT8 column')
    rows = len(labels)
    if (not rows or rows % 2 or not np.all((labels == 0) | (labels == 1))):
        raise ValueError('labels must be a balanced binary UINT8 column')
    positive = cast(Mask, labels[:, 0] == 1)
    if int(np.count_nonzero(positive)) != rows // 2:
        raise ValueError('labels must be a balanced binary UINT8 column')
    return positive


def _logits(logits: object, rows: int, name: str) -> Floats:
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
    # Promote before computing the loss, even for extreme finite FP32 logits.
    signed = np.where(positive, -logits[:, 0], logits[:, 0]).astype(np.float64)
    with np.errstate(under='ignore'):
        bce = float(np.logaddexp(0., signed).mean())
    if not (isfinite(bce) and bce >= 0 and correct == tp + tn
            and rows == correct + fp + fn):
        raise ValueError('invalid BCE or confusion counts')
    return {
        'rows': rows, 'correct': correct, 'accuracy': correct / rows, 'bce': bce,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'positive_recall': tp / (tp + fn),
        'negative_recall': tn / (tn + fp),
    }, cast(Mask, decision == positive)


def measure(labels: Bits, logits: Floats) -> dict[str, object]:
    """Measure one balanced aligned DEV panel with logit >= 0 as the positive decision."""
    positive = _labels(labels)
    metrics, _ = _measure(positive, _logits(logits, len(positive), 'logits'))
    return metrics


def valid_metrics(value: object, rows: int) -> dict[str, object] | None:
    """Return the exact persisted DEV/TEST aggregate, or None when inconsistent."""
    if (type(value) is not dict or set(value) != _METRIC_KEYS
            or type(rows) is not int or rows <= 0 or rows % 2):
        return None
    counts = {}
    for name in ('rows', 'correct', 'tp', 'tn', 'fp', 'fn'):
        number = value.get(name)
        if type(number) is not int or number < 0:
            return None
        counts[name] = number
    actual = counts['rows']
    correct, tp, tn = counts['correct'], counts['tp'], counts['tn']
    fp, fn = counts['fp'], counts['fn']
    accuracy, bce = value.get('accuracy'), value.get('bce')
    positive, negative = value.get('positive_recall'), value.get('negative_recall')
    if (actual != rows or correct != tp + tn or tp + fn != rows // 2
            or tn + fp != rows // 2 or actual != correct + fp + fn
            or type(accuracy) is not float or not isfinite(accuracy)
            or accuracy != correct / rows
            or type(positive) is not float or not isfinite(positive)
            or positive != tp / (tp + fn)
            or type(negative) is not float or not isfinite(negative)
            or negative != tn / (tn + fp)
            or type(bce) is not float or not isfinite(bce) or bce < 0):
        return None
    return cast(dict[str, object], dict(value))


def _radius(rows: int) -> float:
    # Fixed two-sided 95% Hoeffding radius for the single paired contrast.
    return sqrt(2 * log(40) / rows)


def test(labels: Bits, baseline: Floats, assisted: Floats, s3: Floats) -> dict[str, object]:
    """Score the three aligned TEST arms and the single assisted-minus-baseline contrast.

    ``baseline`` and ``assisted`` are the two downstream classifiers. ``s3`` is
    the frozen three-round source score on the same rows and is descriptive only.
    """
    positive = _labels(labels)
    rows = len(positive)
    baseline_logits = _logits(baseline, rows, 'baseline')
    assisted_logits = _logits(assisted, rows, 'assisted')
    source_logits = _logits(s3, rows, 's3')
    radius = _radius(rows)
    measured = {
        'baseline': _measure(positive, baseline_logits),
        'assisted': _measure(positive, assisted_logits),
        'frozen-source': _measure(positive, source_logits),
    }
    arms = {name: metrics for name, (metrics, _) in measured.items()}
    baseline_correct = measured['baseline'][1]
    assisted_correct = measured['assisted'][1]
    wins = int(np.count_nonzero(assisted_correct & ~baseline_correct))
    losses = int(np.count_nonzero(~assisted_correct & baseline_correct))
    ties = rows - wins - losses
    difference = (wins - losses) / rows
    if wins - losses != (cast(int, arms['assisted']['correct'])
                         - cast(int, arms['baseline']['correct'])):
        raise ValueError('inconsistent paired correctness counts')
    paired = {
        'candidate': 'assisted', 'baseline': 'baseline', 'rows': rows,
        'wins': wins, 'losses': losses, 'ties': ties, 'difference': difference,
        'radius': radius, 'ci_lo': max(-1., difference - radius),
        'ci_hi': min(1., difference + radius),
    }
    supported = cast(float, paired['ci_lo']) > 0
    decision = {
        'alpha': _ALPHA, 'ci_family': _FAMILY, 'chance': _CHANCE,
        'paired_width': 2, 'criterion': 'paired_lower_bound_gt_zero',
        'primary': 'assisted-baseline', 'supported': supported,
        'assisted_benefit_supported': supported,
    }
    return {'arms': arms, 'paired': paired, 'decision': decision}
