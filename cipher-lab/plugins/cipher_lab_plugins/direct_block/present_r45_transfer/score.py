"""Score one supplied same-round PRESENT-80 TEST pair and its TRAIN baseline."""
from __future__ import annotations

from collections.abc import Mapping
from math import log, sqrt

import numpy as np

from ..fit import Floats, Labels
from ..present_r34_transfer.score import _PRESENT_GROUPS, _model
from ..routed_lstm.score import _arm_score, _paired, _validate_labels

_PAIRS = (('r4-warm', 'r4-cold'), ('r5-warm', 'r5-cold'))


def _constant(train: Labels, test: Labels) -> dict[str, object]:
    ones = train.sum(axis=0)
    zeros = len(train) - ones
    majority = ones > zeros
    test_ones = test.sum(axis=0)
    # Use log-odds for stable BCE and retain the TRAIN-only frequencies for inspection.
    log_odds = np.log((ones + .5) / (zeros + .5))
    loss = (test_ones @ np.logaddexp(0., -log_odds)
            + (len(test) - test_ones) @ np.logaddexp(0., log_odds))
    return {**_arm_score((test != 0) == majority, float(loss) / test.size, _PRESENT_GROUPS),
            'train_rows': len(train), 'train_ones': ones.tolist(),
            'majority': majority.astype(np.uint8).tolist(),
            'jeffreys_frequency': ((ones + .5) / (len(train) + 1)).tolist()}


def measure(train: Labels, logits: Mapping[str, Floats], test: Labels) -> dict[str, object]:
    """Return the two slot scores, TRAIN constant and paired warm-minus-cold result."""
    keys = set(logits)
    pair = next((slots for slots in _PAIRS if keys == set(slots)), None)
    if pair is None:
        raise ValueError('expected exactly one same-round warm and cold logit pair (R4 or R5)')
    warm, cold = pair
    _validate_labels(train, 64)
    scores = {slot: _model(logits[slot], test) for slot in pair}
    positive = test != 0
    # Two sides × two prespecified rounds at family alpha .05. Each common
    # plaintext contributes one difference in row bit accuracy in [-1, 1].
    radius = sqrt(2 * log(80) / len(test))
    overall = _paired((logits[warm] >= 0) == positive, (logits[cold] >= 0) == positive, radius)
    return {**scores, 'constant': _constant(train, test), 'paired': {'warm-cold': {
        'overall': overall, 'bce_difference': scores[warm]['bce'] - scores[cold]['bce'],
    }}}
