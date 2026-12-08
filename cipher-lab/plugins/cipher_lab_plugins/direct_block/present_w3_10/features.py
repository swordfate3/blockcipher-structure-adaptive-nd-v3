"""Build frozen R3 window predictions and the three aligned downstream panels."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter

from ..present64_frontier.data import _binary
from . import config
from .data import PairRows

Floats = NDArray[np.float32]
Bits = NDArray[np.uint8]
_SHA256 = re.compile(r'[0-9a-f]{64}')


def _hash(value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError('endpoints_sha256 must be a lowercase SHA256 hex digest')
    return value


def _logits(value: object, rows: int) -> Floats:
    if (type(value) is not np.ndarray or value.dtype != np.float32
            or value.shape != (rows, 1) or not np.isfinite(value).all()):
        raise ValueError('logits must be a finite FP32 [N,1] column')
    return cast(Floats, value)


@dataclass(frozen=True, slots=True, init=False, repr=False)
class ScoredRows:
    """Immutable endpoint identity plus aligned FP32 continuous score column."""

    _endpoints_sha256: str
    _logits: bytes

    def __init__(self, endpoints_sha256: str, logits: Floats) -> None:
        digest = _hash(endpoints_sha256)
        if (type(logits) is not np.ndarray or logits.dtype != np.float32
                or logits.ndim != 2 or logits.shape[1] != 1 or not len(logits)
                or not np.isfinite(logits).all()):
            raise ValueError('logits must be a finite FP32 [N,1] column')
        object.__setattr__(self, '_endpoints_sha256', digest)
        object.__setattr__(self, '_logits', logits.tobytes(order='C'))

    def __len__(self) -> int:
        return len(self._logits) // 4

    @property
    def endpoints_sha256(self) -> str:
        return self._endpoints_sha256

    @property
    def logits(self) -> Floats:
        return np.frombuffer(self._logits, dtype=np.float32).reshape(-1, 1)


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Panel:
    """Immutable float32 features [N,65] and aligned binary labels [N,1]."""

    _features: bytes
    _labels: bytes

    def __init__(self, features: Floats, labels: Bits) -> None:
        if (type(features) is not np.ndarray or features.dtype != np.float32
                or features.ndim != 2 or features.shape[1] != config.WIDTH + 1
                or not len(features) or not np.isfinite(features).all()):
            raise ValueError('features must be finite FP32 [N,65]')
        if not np.all((features[:, :config.WIDTH] == 0)
                      | (features[:, :config.WIDTH] == 1)):
            raise ValueError('the first 64 feature columns must be binary')
        if (type(labels) is not np.ndarray or labels.dtype != np.uint8
                or labels.shape != (len(features), 1) or np.any(labels > 1)):
            raise ValueError('labels must be binary uint8 [N,1]')
        object.__setattr__(self, '_features', features.tobytes(order='C'))
        object.__setattr__(self, '_labels', labels.tobytes(order='C'))

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def features(self) -> Floats:
        return np.frombuffer(self._features, dtype=np.float32).reshape(len(self), -1)

    @property
    def labels(self) -> Bits:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 1)

    def batch(self, indices: NDArray[np.intp]) -> tuple[Floats, Bits]:
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in 'iu':
            raise ValueError('expected a vector of row indices')
        return self.features[indices], self.labels[indices]


def _points(value: PairRows | NDArray[np.uint64]) -> NDArray[np.uint64]:
    points = value.points if isinstance(value, PairRows) else value
    if (type(points) is not np.ndarray or points.dtype != np.uint64
            or points.ndim != 2 or points.shape[1] != 2 or not len(points)):
        raise ValueError('points must be uint64 [N,2]')
    return points


def predicted_diff3(points: PairRows | NDArray[np.uint64],
                    predict: Callable[[Floats], Floats], meter: Meter) -> Floats:
    """Return binary FP32 [N,16] predicted XOR, one endpoint per predictor row.

    ``predict`` receives only one 64-bit MSB0 plaintext per row and must return
    finite FP32 absolute logits [n,64]. The first 16 logits give hard bits via
    ``>= 0``; left and right batches are always kept separate.
    """
    meter.check()
    endpoints = _points(points)
    rows, cap = len(endpoints), config.BATCH_SIZE
    if type(cap) is not int or cap <= 0:
        raise ValueError('invalid endpoint batch size')
    predicted = [np.empty((rows, config.WINDOW_BITS), dtype=np.float32) for _ in range(2)]
    for side in range(2):
        for start in range(0, rows, cap):
            end = min(start + cap, rows)
            inputs = _binary(endpoints[start:end, side]).astype(np.float32)
            meter.reserve('forward_rows', end - start)
            logits = predict(inputs)
            if (type(logits) is not np.ndarray or logits.dtype != np.float32
                    or logits.shape != (end - start, config.WIDTH)
                    or not np.isfinite(logits).all()):
                raise ValueError('invalid endpoint predictor logits')
            predicted[side][start:end] = logits[:, :config.WINDOW_BITS] >= 0
            meter.complete('forward_rows', end - start)
    meter.check()
    result = np.bitwise_xor(predicted[0].astype(np.uint8),
                            predicted[1].astype(np.uint8)).astype(np.float32)
    result.flags.writeable = False
    return result


def downstream(pairs: PairRows, score3: ScoredRows) -> dict[str, Panel]:
    """Align frozen s3 logits with D10 under the three fixed zeroing rules."""
    if not isinstance(pairs, PairRows) or not isinstance(score3, ScoredRows):
        raise ValueError('downstream requires PairRows and ScoredRows')
    if score3.endpoints_sha256 != pairs.endpoints_sha256:
        raise ValueError('downstream row identity mismatch')
    diff10 = pairs.diff10
    if diff10 is None:
        raise ValueError('downstream split requires diff10')
    logits = score3.logits
    if len(logits) != len(pairs):
        raise ValueError('downstream rows must align with endpoint rows')
    if tuple(config.DOWNSTREAM_SLOTS) != ('diff10', 'score3-only', 'joint'):
        raise ValueError('invalid downstream slot recipe')
    diff = diff10.astype(np.float32)
    zero_d10 = np.zeros_like(diff)
    zero_s3 = np.zeros_like(logits)
    values = {
        'diff10': np.concatenate((diff, zero_s3), axis=1),
        'score3-only': np.concatenate((zero_d10, logits), axis=1),
        'joint': np.concatenate((diff, logits), axis=1),
    }
    return {name: Panel(values[name], pairs.labels) for name in config.DOWNSTREAM_SLOTS}
