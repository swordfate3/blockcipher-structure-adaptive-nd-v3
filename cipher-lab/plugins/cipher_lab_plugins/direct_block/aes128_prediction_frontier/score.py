"""Aggregate scores for supplied 128-bit labels and logits."""
from __future__ import annotations

from collections.abc import Sequence
from math import isfinite, log, sqrt
from sys import maxsize
from typing import cast

import numpy as np
from numpy.typing import NDArray

_BLOCK_BITS = 128
_BYTE_BITS = 8
_BYTE_COUNT = _BLOCK_BITS // _BYTE_BITS
_CI_FAMILY = 8  # Four rounds across two keys.
_ALPHA = .05
_BIT_KEYS = {'correct_bits', 'total_bits', 'accuracy'}
_SCORE_KEYS = _BIT_KEYS | {'rows', 'correct_blocks', 'block_accuracy', 'bytes', 'bce'}
_MODEL_KEYS = _SCORE_KEYS | {'ci_lo', 'ci_hi'}


def _train_counts(value: object, rows: int) -> list[int]:
    if type(rows) is not int or rows <= 0:
        raise ValueError('train_rows must be a positive integer')
    message = 'positive_counts must contain 128 integer counts between 0 and train_rows'
    values: Sequence[object]
    if type(value) is np.ndarray and value.shape == (_BLOCK_BITS,) and value.dtype.kind in 'iu':
        values = value.tolist()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        values = value
    else:
        raise ValueError(message)
    if len(values) != _BLOCK_BITS:
        raise ValueError(message)
    counts = []
    for item in values:
        if type(item) is not int and not isinstance(item, np.integer):
            raise ValueError(message)
        count = int(item)
        if not 0 <= count <= rows:
            raise ValueError(message)
        counts.append(count)
    return counts


def _bit_score(correct_bits: int, total_bits: int) -> dict[str, object]:
    return {'correct_bits': correct_bits, 'total_bits': total_bits,
            'accuracy': correct_bits / total_bits}


def _counts(correct: NDArray[np.bool_]) -> dict[str, object]:
    rows = len(correct)
    blocks = int(np.count_nonzero(correct.all(axis=1)))
    by_byte = correct.reshape(rows, _BYTE_COUNT, _BYTE_BITS)
    byte_hits = np.count_nonzero(by_byte, axis=(0, 2))
    return {
        **_bit_score(int(byte_hits.sum()), rows * _BLOCK_BITS),
        'rows': rows, 'correct_blocks': blocks, 'block_accuracy': blocks / rows,
        'bytes': [_bit_score(int(hits), rows * _BYTE_BITS) for hits in byte_hits],
    }


def _interval(accuracy: float, rows: int, *, family: int = _CI_FAMILY) -> tuple[float, float]:
    # Each row supplies one bounded observation, its fraction of correct bits.
    if type(family) is not int or family <= 0:
        raise ValueError('family must be a positive integer')
    radius = sqrt(log(2 * family / _ALPHA) / (2 * rows))
    return max(0., accuracy - radius), min(1., accuracy + radius)


def _constant(labels: NDArray[np.uint8], counts: list[int],
              train_rows: int) -> tuple[dict[str, object], float]:
    zeros = [train_rows - ones for ones in counts]
    majority = np.array([ones > zero for ones, zero in zip(counts, zeros, strict=True)])
    # For Jeffreys p = (ones + .5) / (train_rows + 1), compute log(p / (1 - p))
    # from both smoothed counts to avoid rounding p to 1.
    log_odds = np.array([log(2 * ones + 1) - log(2 * zero + 1)
                         for ones, zero in zip(counts, zeros, strict=True)])
    label_ones = labels.sum(axis=0, dtype=np.int64)
    loss = (label_ones @ np.logaddexp(0., -log_odds)
            + (len(labels) - label_ones) @ np.logaddexp(0., log_odds))
    bce = float(loss) / labels.size
    return {**_counts(majority == labels), 'bce': bce}, bce


def measure(labels: NDArray[np.uint8], logits: NDArray[np.float32], *,
            positive_counts: object, train_rows: int,
            family: int = _CI_FAMILY) -> dict[str, object]:
    """Score aligned [N,128] arrays using per-column TRAIN positive counts.

    Return model and constant aggregates and baseline-minus-model BCE in nats.
    Each byte group covers eight consecutive columns in input order. The model
    interval defaults to one member of the prespecified eight-slot family.
    """
    if type(family) is not int or family <= 0:
        raise ValueError('family must be a positive integer')
    if (type(labels) is not np.ndarray or labels.dtype != np.uint8
            or labels.ndim != 2 or labels.shape[1] != _BLOCK_BITS or not len(labels)
            or (labels > 1).any()):
        raise ValueError('expected nonempty binary uint8 [N,128] labels')
    if (type(logits) is not np.ndarray or logits.dtype != np.float32
            or logits.shape != labels.shape or not np.isfinite(logits).all()):
        raise ValueError('expected finite float32 logits aligned with labels')
    counts = _train_counts(positive_counts, train_rows)

    model = _counts((logits >= 0) == labels)
    lo, hi = _interval(cast(float, model['accuracy']), len(labels), family=family)
    loss = np.where(labels, -logits, logits).astype(np.float64)
    with np.errstate(under='ignore'):
        np.logaddexp(0., loss, out=loss)
        model_bce = float(loss.mean())
        constant, constant_bce = _constant(labels, counts, train_rows)
    model.update(bce=model_bce, ci_lo=lo, ci_hi=hi)
    return {'model': model, 'constant': constant, 'bce_gain': constant_bce - model_bce}


def _same_float(value: object, expected: float) -> bool:
    return type(value) is float and value == expected


def _bit_hits(value: dict[str, object], denominator: int) -> int | None:
    hits, total = value['correct_bits'], value['total_bits']
    if (type(hits) is not int or not 0 <= hits <= denominator
            or type(total) is not int or total != denominator
            or not _same_float(value['accuracy'], hits / denominator)):
        return None
    return hits


def _validated_bce(value: object, rows: int, *, model: bool,
                   family: int = _CI_FAMILY) -> float | None:
    if type(value) is not dict or value.keys() != (_MODEL_KEYS if model else _SCORE_KEYS):
        return None
    fields = cast(dict[str, object], value)
    recorded_rows, blocks, bce = fields['rows'], fields['correct_blocks'], fields['bce']
    hits = _bit_hits(fields, rows * _BLOCK_BITS)
    if (type(recorded_rows) is not int or recorded_rows != rows or hits is None
            or type(blocks) is not int or not 0 <= blocks <= rows
            or not _same_float(fields['block_accuracy'], blocks / rows)
            or type(bce) is not float or not isfinite(bce) or bce < 0.):
        return None

    groups = fields['bytes']
    if type(groups) is not list or len(groups) != _BYTE_COUNT:
        return None
    missed_blocks = rows - blocks
    byte_total = rows * _BYTE_BITS
    byte_hits = 0
    for group in groups:
        if type(group) is not dict or group.keys() != _BIT_KEYS:
            return None
        correct = _bit_hits(group, byte_total)
        # A wrong row can contribute at most eight errors to each byte group.
        if correct is None or byte_total - correct > missed_blocks * _BYTE_BITS:
            return None
        byte_hits += correct
    if hits != byte_hits or missed_blocks > rows * _BLOCK_BITS - hits:
        return None

    if model:
        lo, hi = _interval(hits / (rows * _BLOCK_BITS), rows, family=family)
        if not _same_float(fields['ci_lo'], lo) or not _same_float(fields['ci_hi'], hi):
            return None
    return bce


def valid_metrics(value: object, rows: object, *, family: int = _CI_FAMILY) -> bool:
    """Check the saved aggregate schema and count, rate, and interval consistency."""
    if (type(family) is not int or family <= 0
            or type(rows) is not int or not 0 < rows <= maxsize // _BLOCK_BITS
            or type(value) is not dict or value.keys() != {'model', 'constant', 'bce_gain'}):
        return False
    model = _validated_bce(value['model'], rows, model=True, family=family)
    constant = _validated_bce(value['constant'], rows, model=False, family=family)
    return (model is not None and constant is not None
            and _same_float(value['bce_gain'], constant - model))
