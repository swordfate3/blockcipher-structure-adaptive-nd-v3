"""Assemble aligned classifier panels using a graph-independent endpoint predictor."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter

from ..present64_frontier.data import _binary
from . import config
from .data import EndpointPairs


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Panel:
    """Read-only float32 features [N,32] and uint8 labels [N,1].

    ``batch(indices)`` returns independent, writable copies in index order.
    Only the ordered hard windows and classification labels are retained.
    """

    _features: bytes
    _labels: bytes

    def __init__(self, features: NDArray[np.float32], labels: NDArray[np.uint8]) -> None:
        if (labels.ndim != 2 or labels.shape[1] != 1 or not len(labels)
                or labels.dtype != np.uint8 or np.any(labels > 1)):
            raise ValueError('expected binary uint8 labels')
        if (features.dtype != np.float32 or features.shape != (len(labels), 2 * config.WINDOW_BITS)
                or not np.all((features == 0) | (features == 1))):
            raise ValueError('expected binary float32 windows')
        object.__setattr__(self, '_features', features.tobytes())
        object.__setattr__(self, '_labels', labels.tobytes())

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def features(self) -> NDArray[np.float32]:
        return np.frombuffer(self._features, dtype=np.float32).reshape(len(self), -1)

    @property
    def labels(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 1)

    def batch(self, indices: NDArray[np.intp]) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in 'iu':
            raise ValueError('expected a vector of row indices')
        return self.features[indices], self.labels[indices]


def materialize(pairs: EndpointPairs, predict: Callable[[NDArray[np.float32]], NDArray[np.float32]],
                meter: Meter) -> tuple[Panel, Panel]:
    """Return separate true and predicted panels in the original row order.

    ``predict`` receives only MSB0 plaintext bits (float32 [n,64]) and must
    return finite float32 logits of the same shape. It sees one endpoint per
    row, with left and right batches kept separate. The meter counts endpoint
    rows here. The first ``WINDOW_BITS`` logits give hard bits via >= 0.
    """
    meter.check()
    points = pairs.points
    rows = len(points)
    width, cap = config.WINDOW_BITS, config.BATCH_SIZE
    if type(cap) is not int or cap <= 0:
        raise ValueError('invalid endpoint batch size')
    predicted = np.empty((rows, 2 * width), dtype=np.float32)
    for side in range(2):
        columns = slice(side * width, (side + 1) * width)
        for start in range(0, rows, cap):
            end = min(start + cap, rows)
            inputs = _binary(points[start:end, side]).astype(np.float32)
            meter.reserve('forward_rows', end - start)
            logits = predict(inputs)
            if (type(logits) is not np.ndarray or logits.dtype != np.float32
                    or logits.shape != (end - start, 64) or not np.isfinite(logits).all()):
                raise ValueError('invalid endpoint predictor logits')
            predicted[start:end, columns] = logits[:, :width] >= 0
            meter.complete('forward_rows', end - start)
    real_panel = Panel(pairs.true.astype(np.float32), pairs.labels)
    predicted_panel = Panel(predicted, pairs.labels)
    meter.check()
    return real_panel, predicted_panel
