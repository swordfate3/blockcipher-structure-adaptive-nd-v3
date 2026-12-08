"""Materialize the shared ten-round ciphertext features for both fixed arms."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter

from ..present64_frontier.data import _binary
from . import config  # type: ignore[attr-defined, unused-ignore]
from .data import PairRows

Floats = NDArray[np.float32]
Bits = NDArray[np.uint8]
Predict = Callable[[Floats], Floats]
Score3 = Callable[[Floats], Floats]


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Panel:
    """Immutable FP32 features [N,129] and aligned binary uint8 labels [N,1]."""

    _features: bytes
    _labels: bytes

    def __init__(self, features: Floats, labels: Bits) -> None:
        width = 2 * config.WIDTH
        if config.INPUT_BITS != width + 1:
            raise ValueError('invalid classifier input recipe')
        if (type(features) is not np.ndarray or features.dtype != np.float32
                or features.ndim != 2 or features.shape[1] != config.INPUT_BITS
                or not len(features) or not np.isfinite(features).all()):
            raise ValueError('features must be finite FP32 [N,129]')
        if not np.all((features[:, :width] == 0) | (features[:, :width] == 1)):
            raise ValueError('the first 128 feature columns must be binary')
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


def _slots() -> tuple[str, ...]:
    slots = tuple(config.SLOTS)
    if slots != ('baseline', 'assisted'):
        raise ValueError('invalid paired slot recipe')
    return slots


def _logits(value: object, rows: int, columns: int = 1) -> Floats:
    if (type(value) is not np.ndarray or value.dtype != np.float32
            or value.shape != (rows, columns) or not np.isfinite(value).all()):
        raise ValueError('logits must be a finite FP32 [N,1] column')
    return value


def materialize(pairs: PairRows, predict: Predict, score3: Score3,
                meter: Meter) -> tuple[dict[str, Panel], Floats]:
    """Return baseline/assisted panels and the frozen three-round score column.

    Columns 0..63 hold the left cumulative ten-round ciphertext and 64..127
    the right ciphertext, both as MSB0 hard bits. Column 128 is zero for
    ``baseline`` and the original finite FP32 ``score3`` logit for ``assisted``.
    ``predict`` sees one endpoint at a time as FP32 [n,64] plaintext bits.
    ``score3`` sees each pair exactly once as the left then right 16-bit hard
    predicted windows concatenated into [n,32]. Endpoint predictions and pair
    scores each charge one ``forward_rows`` unit per row.
    """
    if not isinstance(pairs, PairRows):
        raise ValueError('materialize requires PairRows')
    slots = _slots()
    rows = len(pairs)
    width, cap = config.WINDOW_BITS, config.BATCH_SIZE
    if type(width) is not int or width <= 0 or 2 * width > config.WIDTH:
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
            logits = predict(inputs)
            if (type(logits) is not np.ndarray or logits.dtype != np.float32
                    or logits.shape != (end - start, config.WIDTH)
                    or not np.isfinite(logits).all()):
                raise ValueError('invalid endpoint predictor logits')
            windows[start:end, columns] = logits[:, :width] >= 0
            meter.complete('forward_rows', end - start)

    score_logits = np.empty((rows, 1), dtype=np.float32)
    for start in range(0, rows, cap):
        end = min(start + cap, rows)
        inputs = windows[start:end].astype(np.float32)
        meter.reserve('forward_rows', end - start)
        values = score3(inputs)
        score_logits[start:end] = _logits(values, end - start)
        meter.complete('forward_rows', end - start)
    meter.check()

    cipher = pairs.cipher10.astype(np.float32)
    baseline = np.concatenate((cipher, np.zeros((rows, 1), dtype=np.float32)), axis=1)
    assisted = np.concatenate((cipher, score_logits), axis=1)
    labels = pairs.labels
    panels = {
        'baseline': Panel(baseline, labels),
        'assisted': Panel(assisted, labels),
    }
    if tuple(panels) != slots:
        raise ValueError('invalid paired slot order')
    score_logits.setflags(write=False)
    return panels, score_logits
