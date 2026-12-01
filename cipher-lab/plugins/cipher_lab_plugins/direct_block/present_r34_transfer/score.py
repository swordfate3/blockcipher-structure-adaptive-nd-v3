"""Score supplied R3 and R4 TEST panels, including the cached R3 logits."""
from __future__ import annotations

from collections.abc import Mapping
from math import log, sqrt

import numpy as np

from ..routed_lstm.config import WIDTHS
from ..routed_lstm.cross_key_score import measure
from ..routed_lstm.score import (
    _GROUPS,
    Labels,
    Logits,
    _arm_score,
    _ArmScore,
    _paired,
    _validate_labels,
)

_PRESENT_GROUPS = {name: _GROUPS['present'][name] for name in ('group0', 'mod1', 'mod2', 'mod3')}
_R4_ARMS = ('direct', 'warm', 'cold')


def _model(logits: Logits, test_labels: Labels) -> _ArmScore:
    score = measure(logits, test_labels)
    # Keep the four disjoint MSB0 residue classes.
    del score['groups']['other48']
    return score


def _constant(train_labels: Labels, test_labels: Labels) -> _ArmScore:
    _validate_labels(train_labels, WIDTHS['present'])
    ones = train_labels.sum(axis=0)
    zeros = len(train_labels) - ones
    test_ones = test_labels.sum(axis=0)
    # Jeffreys smoothing for BCE, with TRAIN majority (ties to 0) for hard hits.
    log_odds = np.log((ones + .5) / (zeros + .5))
    loss = (test_ones @ np.logaddexp(0., -log_odds)
            + (len(test_labels) - test_ones) @ np.logaddexp(0., log_odds))
    return _arm_score((test_labels != 0) == (ones > zeros), float(loss) / test_labels.size,
                      _PRESENT_GROUPS)


def round3(train_labels: Labels, logits: Logits, test_labels: Labels) -> dict[str, object]:
    """Score the strictly reloaded R3 model and the R3 TRAIN-only baseline."""
    return {
        'pretrain': _model(logits, test_labels),
        'constant': _constant(train_labels, test_labels),
    }


def round4(train_labels: Labels, logits: Mapping[str, Logits],
           test_labels: Labels) -> dict[str, object]:
    """Score three predictions and one prespecified warm-minus-cold contrast."""
    if set(logits) != set(_R4_ARMS):
        raise ValueError('expected direct, warm and cold logits')
    scores = {arm: _model(logits[arm], test_labels) for arm in _R4_ARMS}
    constant = _constant(train_labels, test_labels)
    positive = test_labels != 0
    # Two-sided 95% Hoeffding, one contrast, paired plaintext differences in [-1, 1].
    radius = sqrt(2 * log(40) / len(test_labels))
    overall = _paired((logits['warm'] >= 0) == positive, (logits['cold'] >= 0) == positive, radius)
    return {**scores, 'constant': constant, 'paired': {'warm-cold': {
        'overall': overall, 'bce_difference': scores['warm']['bce'] - scores['cold']['bce'],
    }}}
