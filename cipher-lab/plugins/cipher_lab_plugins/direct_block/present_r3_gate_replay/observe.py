"""Sample native TRAIN gate and gradient aggregates alongside epoch group metrics."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import Tensor, nn

from ..fit import Engine, Floats, Labels
from ..present_r3_group_diagnostic import observe as group_observe

if TYPE_CHECKING:
    from ..present_r3_key_control.runtime import ReplayableEngine

_Native = tuple[Tensor, tuple[Tensor, Tensor]]
_Backward = Callable[[Labels], float | None]
_GROUPS = 4


def _rms(values: Tensor) -> float:
    return float(values.square().mean().sqrt().item())


def _finite_gradient_rms(value: float) -> float:
    if not isfinite(value):
        raise RuntimeError('non-finite gradient RMS in gate replay probe')
    return value


def _gradient(parameter: Tensor) -> Tensor:
    if parameter.grad is None:
        raise RuntimeError('missing parameter gradient in gate replay probe')
    return parameter.grad.detach().double()


def _parameter_grad_rms(module: nn.Module) -> float:
    sums = []
    entries = 0
    for parameter in module.parameters():
        grad = _gradient(parameter)
        sums.append(grad.square().sum())
        entries += grad.numel()
    if not entries:
        raise RuntimeError('missing parameter entries in gate replay probe')
    return _finite_gradient_rms(float((torch.stack(sums).sum() / entries).sqrt().item()))


def _head_groups(head: nn.Linear, h: Tensor, logits: Tensor,
                 labels: Labels) -> list[dict[str, float]]:
    w = head.weight.detach().double()
    dw = _gradient(head.weight)
    y = torch.from_numpy(labels).to(device=logits.device, dtype=torch.float64)
    residual = logits.double().sigmoid() - y
    centered_h = h - h.mean(dim=0)
    centered_y = y - y.mean(dim=0)
    groups = []
    for group in range(_GROUPS):
        cols = slice(group, None, _GROUPS)
        contribution = (residual[:, cols] @ w[cols]) / logits.numel()
        covariance = (centered_y[:, cols].T @ centered_h) / len(h)
        groups.append({'weight_rms': _rms(w[cols]),
                       'weight_grad_rms': _finite_gradient_rms(_rms(dw[cols])),
                       'hidden_grad_contribution_rms': _rms(contribution),
                       'label_hidden_cov_rms': _rms(covariance)})
    return groups


class _ObservedEngine:
    def __init__(self, engine: ReplayableEngine, group_engine: Engine,
                 probes: tuple[int, ...], trace: list[dict[str, object]]) -> None:
        self._model = engine._model
        self._group_engine = group_engine
        self._probes = frozenset(probes)
        self._trace = trace
        self._step = 0
        self._pending: dict[str, object] | None = None

    def train_forward(self, inputs: Floats) -> _Backward:
        self._pending = None
        if self._step not in self._probes:
            return self._group_engine.train_forward(inputs)
        return self._sample_forward(inputs, self._step)

    def _sample_forward(self, inputs: Floats, step: int) -> _Backward:
        blocks = cast(nn.ModuleList, self._model.blocks)
        block = cast(nn.LSTM, blocks[2])
        head = cast(nn.Linear, self._model.head)
        block_capture: tuple[Tensor, _Native] | None = None
        head_capture: tuple[Tensor, Tensor] | None = None
        hidden_grad: Tensor | None = None
        gradient_hook = ExitStack()

        def capture_block(_block: nn.Module, args: tuple[Tensor, ...], native: _Native) -> None:
            nonlocal block_capture
            output, (hidden, cell) = native
            block_capture = args[0].detach(), (output.detach(), (hidden.detach(), cell.detach()))

        def capture_hidden_grad(grad: Tensor) -> None:
            nonlocal hidden_grad
            hidden_grad = grad.detach()

        def capture_head(_head: nn.Module, args: tuple[Tensor, ...], logits: Tensor) -> None:
            nonlocal head_capture
            hidden = args[0]
            head_capture = hidden.detach(), logits.detach()
            # Tensor.register_hook is untyped in the supported PyTorch stubs.
            handle = hidden.register_hook(capture_hidden_grad)  # type: ignore[no-untyped-call]
            gradient_hook.callback(handle.remove)

        try:
            with ExitStack() as forward_hooks:
                forward_hooks.callback(block.register_forward_hook(capture_block).remove)
                forward_hooks.callback(head.register_forward_hook(capture_head).remove)
                native_backward = self._group_engine.train_forward(inputs)
            if block_capture is None or head_capture is None:
                raise RuntimeError('missing native forward capture in gate replay probe')
            # Hash the public TRAIN batch in row order with a fixed FP32 byte order.
            digest = sha256(np.ascontiguousarray(inputs, dtype='<f4').tobytes()).hexdigest()
        except BaseException:
            gradient_hook.close()
            raise

        rows = len(inputs)
        pending_batch: tuple[_Backward, tuple[Tensor, _Native], tuple[Tensor, Tensor]] | None = (
            native_backward, block_capture, head_capture,
        )

        def observe_backward(labels: Labels) -> float | None:
            nonlocal pending_batch, hidden_grad
            if pending_batch is None:
                raise RuntimeError('observed backward already consumed')
            backward, (block_inputs, native), (hidden, logits) = pending_batch
            pending_batch = None
            try:
                with gradient_hook:
                    loss = backward(labels)
                if hidden_grad is None:
                    raise RuntimeError('missing native hidden gradient in gate replay probe')
                from .gates import reconstruct

                with torch.no_grad(), torch.autocast(device_type=logits.device.type, enabled=False):
                    modules = blocks[0], blocks[1], block, head
                    grad_rms = [_parameter_grad_rms(module) for module in modules]
                    native_hidden_grad_rms = _finite_gradient_rms(_rms(hidden_grad.double()))
                    h = hidden.double()
                    self._pending = {
                        'step': step, 'rows': rows, 'input_sha256': digest,
                        'gates': reconstruct(block, block_inputs, native),
                        'hidden_std_rms': float(h.var(dim=0, correction=0).mean().sqrt().item()),
                        'native_hidden_grad_rms': native_hidden_grad_rms,
                        'grad_rms': grad_rms, 'groups': _head_groups(head, h, logits, labels),
                    }
                return loss
            finally:
                hidden_grad = None

        return observe_backward

    def update(self) -> None:
        pending, self._pending = self._pending, None
        self._group_engine.update()
        self._step += 1
        if pending is not None:
            self._trace.append(pending)

    def predict(self, inputs: Floats) -> Floats:
        return self._group_engine.predict(inputs)

    def dump(self) -> bytes:
        return self._group_engine.dump()

    def restore(self, raw: bytes) -> None:
        self._group_engine.restore(raw)


def wrap(engine: ReplayableEngine, rows: int, group_curve: list[dict[str, object]],
         probes: tuple[int, ...], trace: list[dict[str, object]]) -> Engine:
    """Publish sampled aggregates after updates, indexed by the prior completed step."""
    return _ObservedEngine(engine, group_observe.wrap(engine, rows, group_curve), probes, trace)
