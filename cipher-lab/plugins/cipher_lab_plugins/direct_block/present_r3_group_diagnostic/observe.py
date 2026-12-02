"""Observe MSB0 modulo-four TRAIN groups on the replay engine's native logits."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..fit import Engine, Floats, Labels

if TYPE_CHECKING:
    from ..present_r3_key_control.runtime import ReplayableEngine

_GROUPS = 4
_BITS_PER_ROW_PER_GROUP = 16
_Batch = tuple[Callable[[Labels], float], Tensor]


class _ObservedEngine:
    def __init__(self, engine: ReplayableEngine, rows: int, curve: list[dict[str, object]]) -> None:
        self._engine = engine
        self._rows = rows
        self._curve = curve
        self._epoch = 1
        self._seen = 0
        self._totals: Tensor | None = None
        self._pending: tuple[int, Tensor] | None = None

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        self._pending = None
        rows = len(inputs)
        if not 0 < rows <= self._rows - self._seen:
            raise ValueError('training batch crosses the group observation epoch boundary')
        captured: Tensor | None = None

        def capture(_model: nn.Module, _inputs: tuple[object, ...], output: Tensor) -> None:
            nonlocal captured
            captured = output.detach()

        handle = self._engine._model.register_forward_hook(capture)
        try:
            backward = self._engine.train_forward(inputs)
        finally:
            handle.remove()
        if captured is None:
            raise RuntimeError('training forward produced no observed logits')

        batch: _Batch | None = backward, captured

        def observe_backward(labels: Labels) -> float:
            nonlocal batch
            if batch is None:
                raise RuntimeError('observed backward already consumed')
            (native_backward, logits), batch = batch, None
            loss = native_backward(labels)
            with torch.no_grad(), torch.autocast(device_type=logits.device.type, enabled=False):
                targets = torch.from_numpy(labels).to(logits.device, non_blocking=True)
                per_bit = F.binary_cross_entropy_with_logits(
                    logits, targets.to(dtype=logits.dtype), reduction='none')
                correct = (logits >= 0).eq(targets)
                shape = (rows, _BITS_PER_ROW_PER_GROUP, _GROUPS)
                # The last dimension orders the four interleaved MSB0 groups.
                totals = torch.stack((per_bit.reshape(shape).sum((0, 1), dtype=torch.float64),
                                      correct.reshape(shape).sum((0, 1), dtype=torch.float64)),
                                     dim=1)
                if self._totals is not None:
                    totals.add_(self._totals)
            # Stage only the cumulative group totals for the next update.
            self._pending = rows, totals
            return loss

        return observe_backward

    def update(self) -> None:
        pending, self._pending = self._pending, None
        self._engine.update()
        if pending is None:
            return
        rows, totals = pending
        self._seen += rows
        if self._seen < self._rows:
            self._totals = totals
            return

        bits = self._rows * _BITS_PER_ROW_PER_GROUP
        groups = []
        for bce_sum, correct_sum in totals.cpu().tolist():
            correct = int(correct_sum)
            groups.append({'bce': bce_sum / bits, 'correct_bits': correct,
                           'bits': bits, 'accuracy': correct / bits})
        self._curve.append({'epoch': self._epoch, 'rows': self._rows, 'groups': groups})
        self._epoch += 1
        self._seen = 0
        self._totals = None

    def predict(self, inputs: Floats) -> Floats:
        return self._engine.predict(inputs)

    def dump(self) -> bytes:
        return self._engine.dump()

    def restore(self, raw: bytes) -> None:
        self._engine.restore(raw)


def wrap(engine: ReplayableEngine, rows: int, curve: list[dict[str, object]]) -> Engine:
    """Append one group_train point per successfully updated epoch of the fit."""
    if type(rows) is not int or rows <= 0:
        raise ValueError('invalid group observation epoch size')
    return _ObservedEngine(engine, rows, curve)
