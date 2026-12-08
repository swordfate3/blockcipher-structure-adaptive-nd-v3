"""Build TRAIN-only equal-weight teacher targets from the two frozen providers."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter

from ..present64_frontier.data import _binary
from ..present_w3_10_pair.data import PairRows
from . import config  # type: ignore[attr-defined, unused-ignore]

Floats = NDArray[np.float32]
Predict = Callable[[Floats], Floats]
Score3 = Callable[[Floats], Floats]
_SHA256_HEX = set('0123456789abcdef')


@dataclass(frozen=True, slots=True, init=False, repr=False)
class TrainTargets:
    """Immutable finite FP32 teacher targets [N,1] and their endpoint identity."""

    _targets: bytes
    _endpoints_sha256: str

    def __init__(self, targets: Floats, endpoints_sha256: str) -> None:
        if (type(targets) is not np.ndarray or targets.dtype != np.float32
                or targets.ndim != 2 or targets.shape[1] != 1 or not len(targets)
                or not np.isfinite(targets).all()
                or np.any(targets < 0) or np.any(targets > 1)):
            raise ValueError('targets must be finite FP32 [N,1] in [0,1]')
        if (type(endpoints_sha256) is not str or len(endpoints_sha256) != 64
                or not set(endpoints_sha256) <= _SHA256_HEX):
            raise ValueError('endpoints_sha256 must be a lowercase SHA-256 digest')
        object.__setattr__(self, '_targets', targets.tobytes(order='C'))
        object.__setattr__(self, '_endpoints_sha256', endpoints_sha256)

    def __len__(self) -> int:
        return len(self._targets) // 4

    @property
    def targets(self) -> Floats:
        return np.frombuffer(self._targets, dtype=np.float32).reshape(-1, 1)

    @property
    def endpoints_sha256(self) -> str:
        return self._endpoints_sha256


def _sigmoid(values: Floats) -> Floats:
    """Numerically stable sigmoid without overflow for large finite logits."""
    magnitude = np.abs(values)
    with np.errstate(over='ignore', under='ignore'):
        negative = np.exp(-magnitude)
    result = np.where(values >= 0, np.float32(1) / (np.float32(1) + negative),
                      negative / (np.float32(1) + negative))
    return result.astype(np.float32, copy=False)


def validate_endpoint_logits(value: object, rows: int,
                             width: int | None = None) -> Floats:
    expected = config.WIDTH if width is None else width
    if (type(value) is not np.ndarray or value.dtype != np.float32
            or value.shape != (rows, expected) or not np.isfinite(value).all()):
        raise ValueError('invalid endpoint predictor logits')
    return value


def validate_score_logits(value: object, rows: int) -> Floats:
    if (type(value) is not np.ndarray or value.dtype != np.float32
            or value.shape != (rows, 1) or not np.isfinite(value).all()):
        raise ValueError('invalid score3 logits')
    return value


def prepare_train(pairs: PairRows, predict: Predict, score3: Score3,
                  meter: Meter) -> TrainTargets:
    """Return ``q = 0.5*y + 0.5*sigmoid(s3)`` bound to the TRAIN row order.

    ``predict`` receives one endpoint at a time as FP32 [n,64] plaintext bits
    and its first 16 MSB0 logit signs become the hard window. ``score3`` then
    receives the left-then-right 32-bit window concatenation once per row.
    Endpoint predictions and pair scores each charge one ``forward_rows`` unit
    per row. The original labels are read in the same order; no teacher value
    is appended to the classifier input.
    """
    if not isinstance(pairs, PairRows):
        raise ValueError('prepare_train requires prior PairRows')
    rows = len(pairs)
    width, cap = config.WINDOW_BITS, config.BATCH_SIZE
    if type(width) is not int or width <= 0 or width > config.WIDTH:
        raise ValueError('invalid predicted window width')
    if type(cap) is not int or cap <= 0:
        raise ValueError('invalid endpoint batch size')
    meter.check()

    points = pairs.points
    windows = np.empty((rows, 2 * width), dtype=np.uint8)
    for side in range(2):
        columns = slice(side * width, (side + 1) * width)
        for start in range(0, rows, cap):
            end = min(start + cap, rows)
            inputs = _binary(points[start:end, side]).astype(np.float32)
            meter.reserve('forward_rows', end - start)
            logits = validate_endpoint_logits(predict(inputs), end - start)
            windows[start:end, columns] = logits[:, :width] >= 0
            meter.complete('forward_rows', end - start)

    score_logits = np.empty((rows, 1), dtype=np.float32)
    for start in range(0, rows, cap):
        end = min(start + cap, rows)
        inputs = windows[start:end].astype(np.float32)
        meter.reserve('forward_rows', end - start)
        score_logits[start:end] = validate_score_logits(score3(inputs), end - start)
        meter.complete('forward_rows', end - start)
    meter.check()

    labels = pairs.labels.astype(np.float32, copy=False)
    targets = (np.float32(0.5) * labels
               + np.float32(0.5) * _sigmoid(score_logits))
    return TrainTargets(targets, pairs.endpoints_sha256)
