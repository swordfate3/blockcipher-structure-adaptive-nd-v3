"""Score each arm against its own keyed labels on the common TEST points."""
from __future__ import annotations

from collections.abc import Mapping
from math import log, sqrt
from typing import TypedDict

from ..present_r34_transfer.score import _constant, _model
from ..routed_lstm.score import Labels, Logits, _ArmScore, _paired, _validate_labels
from .config import ARMS, SLOTS

_CONTRASTS = {'s71': ('k02-s71', 'k01-s71'), 's73': ('k02-s73', 'k01-s73')}


class _ConstantScore(_ArmScore):
    train_rows: int
    train_ones: list[int]


class _Contrast(TypedDict):
    overall: dict[str, float]
    bce_difference: float


def measure(train: Mapping[str, Labels], logits: Mapping[str, Logits],
            test: Mapping[str, Labels]) -> dict[str, object]:
    """Use MSB0 labels ordered by common plaintext within each split."""
    keys = tuple(sorted({key for key, _ in ARMS.values()}))
    if set(train) != set(keys) or set(test) != set(keys) or set(logits) != set(SLOTS):
        raise ValueError('expected the two keyed panels and four arm logits')
    for key in keys:
        _validate_labels(test[key], 64)
    rows = len(test[keys[0]])
    if any(len(test[key]) != rows for key in keys):
        raise ValueError('expected equal TEST rows on the common plaintext panel')

    arms = {slot: _model(logits[slot], test[ARMS[slot][0]]) for slot in SLOTS}
    constant: dict[str, _ConstantScore] = {}
    for key in keys:
        labels = train[key]
        constant[key] = {**_constant(labels, test[key]), 'train_rows': len(labels),
                         'train_ones': labels.sum(axis=0).tolist()}

    # Two tails times two fixed contrasts at family alpha .05. TEST plaintext,
    # rather than each of its 64 bits, is the unit of the bounded difference.
    radius = sqrt(2 * log(80) / rows)
    positive = {key: test[key] != 0 for key in keys}
    paired: dict[str, _Contrast] = {}
    for seed, (k02, k01) in _CONTRASTS.items():
        hits02 = (logits[k02] >= 0) == positive[ARMS[k02][0]]
        hits01 = (logits[k01] >= 0) == positive[ARMS[k01][0]]
        paired[seed] = {'overall': _paired(hits02, hits01, radius),
                        'bce_difference': arms[k02]['bce'] - arms[k01]['bce']}
    return {'arms': arms, 'constant': constant, 'paired': paired}
