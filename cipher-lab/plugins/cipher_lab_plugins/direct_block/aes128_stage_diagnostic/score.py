"""Saved-only-safe model position counts; TRAIN frequencies never leave the scorer."""
from __future__ import annotations

from math import log
from typing import cast

import numpy as np
from numpy.typing import NDArray

from ..aes128_prediction_frontier import score as aggregate

_BITS = 128
_POSITION_KEYS = {'correct_bits', 'total_bits', 'accuracy', 'ci_lo', 'ci_hi'}


def measure(labels: NDArray[np.uint8], logits: NDArray[np.float32], *,
            positive_counts: object, train_rows: int) -> dict[str, object]:
    """Keep the existing aggregates/BCE; add only model's 128 ordered MSB0 positions.

    Overall model CI: two-target family, one bounded observation per plaintext
    row. Position CIs: 256-member simultaneous family (two targets x 128).
    Constant retains only old aggregates, byte counts and BCE, not positions.
    """
    result = aggregate.measure(labels, logits, positive_counts=positive_counts,
                               train_rows=train_rows, family=2)
    model = cast(dict[str, object], result['model'])
    hits = np.count_nonzero((logits >= 0) == labels, axis=0)
    rows = len(labels)
    positions = []
    for count in hits:
        correct = int(count)
        accuracy = correct / rows
        lo, hi = aggregate._interval(accuracy, rows, family=256)
        positions.append({'correct_bits': correct, 'total_bits': rows, 'accuracy': accuracy,
                          'ci_lo': lo, 'ci_hi': hi})
    model['positions'] = positions
    return result


def valid_metrics(value: object, rows: object) -> bool:
    """Reconcile positions, bytes, overall counts, row CI families and shared BCE schema."""
    if type(value) is not dict or value.keys() != {'model', 'constant', 'bce_gain'}:
        return False
    model = value['model']
    if type(model) is not dict or 'positions' not in model:
        return False
    base_model = {name: field for name, field in model.items() if name != 'positions'}
    if not aggregate.valid_metrics({**value, 'model': base_model}, rows, family=2):
        return False
    # Every misclassified bit incurs at least ln(2) BCE under the shared >=0 rule.
    # Allow 1e-12 absolute (float64 reduction/serialization) plus 1e-7 relative
    # (less than one float32 epsilon). Scale only by the lower bound <= ln(2),
    # not by arbitrary recorded BCE; this cannot hide a substantive deficit.
    for fields in (base_model, cast(dict[str, object], value['constant'])):
        total = cast(int, fields['total_bits'])
        wrong = total - cast(int, fields['correct_bits'])
        lower = wrong / total * log(2)
        tolerance = 1e-12 + 1e-7 * lower
        if cast(float, fields['bce']) < lower - tolerance:
            return False
    # Shared validation established exact integer rows and the full aggregate schema.
    rows = cast(int, rows)
    positions = model['positions']
    if type(positions) is not list or len(positions) != _BITS:
        return False
    counts = []
    for position in positions:
        if type(position) is not dict or position.keys() != _POSITION_KEYS:
            return False
        hits = aggregate._bit_hits(position, rows)
        if hits is None or rows - hits > rows - model['correct_blocks']:
            return False
        lo, hi = aggregate._interval(hits / rows, rows, family=256)
        if (not aggregate._same_float(position['ci_lo'], lo)
                or not aggregate._same_float(position['ci_hi'], hi)):
            return False
        counts.append(hits)
    if sum(counts) != model['correct_bits']:
        return False
    return all(sum(counts[8 * byte:8 * (byte + 1)]) == group['correct_bits']
               for byte, group in enumerate(model['bytes']))
