"""Sample native TRAIN readout branches and gradients alongside epoch group metrics."""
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
from .config import INVALID_PROBE_REASON

if TYPE_CHECKING:
    from ..present_r3_key_control.runtime import ReplayableEngine

_Native = tuple[Tensor, tuple[Tensor, Tensor]]
_Backward = Callable[[Labels], float | None]
_GROUPS = 4


class _InvalidProbeNumerics(Exception):
    """A missing or non-finite value makes the sampled aggregates undefined."""


def _parameter_grad_rms(module: nn.Module) -> float:
    sums = []
    entries = 0
    for parameter in module.parameters():
        grad = parameter.grad
        if grad is None:
            raise _InvalidProbeNumerics
        sums.append(grad.detach().double().square().sum())
        entries += grad.numel()
    if not entries:
        raise _InvalidProbeNumerics
    rms = float((torch.stack(sums).sum() / entries).sqrt().item())
    if not isfinite(rms):
        raise _InvalidProbeNumerics
    return rms


def _branch_metrics(branch: Tensor, centered_labels: Tensor) -> dict[str, object]:
    features = branch.double()
    std_rms = float(features.var(dim=0, correction=0).mean().sqrt().item())
    centered_features = features - features.mean(dim=0)
    # Each label bit has a covariance with each feature. Reduce interleaved MSB0 groups.
    covariance = (centered_labels.T @ centered_features) / len(features)
    group_cov_rms = [float(covariance[group::_GROUPS].square().mean().sqrt().item())
                     for group in range(_GROUPS)]
    if not all(isfinite(value) for value in (std_rms, *group_cov_rms)):
        raise _InvalidProbeNumerics
    return {'std_rms': std_rms, 'group_cov_rms': group_cov_rms}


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
        head = cast(nn.Module, self._model.head)
        block_capture: tuple[Tensor, Tensor] | None = None
        readout_capture: Tensor | None = None

        def capture_block(_module: nn.Module, args: tuple[Tensor, ...], output: _Native) -> None:
            nonlocal block_capture
            _, (hidden, _) = output
            block_capture = hidden.detach()[-1], args[0].detach()[:, -1, :]

        def capture_readout(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
            nonlocal readout_capture
            readout_capture = args[0].detach()

        with ExitStack() as hooks:
            hooks.callback(blocks[2].register_forward_hook(capture_block).remove)
            hooks.callback(head.register_forward_pre_hook(capture_readout).remove)
            native_backward = self._group_engine.train_forward(inputs)
        if block_capture is None or readout_capture is None:
            raise RuntimeError('missing native forward capture in residual probe')
        rows = len(inputs)
        digest = sha256(np.ascontiguousarray(inputs, dtype='<f4').tobytes()).hexdigest()
        pending_batch: tuple[_Backward, tuple[Tensor, Tensor], Tensor] | None = (
            native_backward, block_capture, readout_capture,
        )

        def observe_backward(labels: Labels) -> float | None:
            nonlocal pending_batch
            if pending_batch is None:
                raise RuntimeError('observed backward already consumed')
            (backward, (native, skip), readout), pending_batch = pending_batch, None
            loss = backward(labels)
            point: dict[str, object] = {'step': step, 'rows': rows, 'input_sha256': digest}
            try:
                with (
                    torch.no_grad(),
                    torch.autocast(device_type=readout.device.type, enabled=False),
                ):
                    grad_rms = [_parameter_grad_rms(module) for module in (*blocks, head)]
                    targets = torch.from_numpy(labels).to(
                        device=readout.device, dtype=torch.float64,
                    )
                    centered_labels = targets - targets.mean(dim=0)
                    branches = {
                        name: _branch_metrics(branch, centered_labels) for name, branch in
                        (('native', native), ('skip', skip), ('readout', readout))
                    }
            except _InvalidProbeNumerics:
                point.update(branches=None, grad_rms=None, status='INVALID',
                             reason=INVALID_PROBE_REASON)
            else:
                point.update(branches=branches, grad_rms=grad_rms)
            self._pending = point
            return loss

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
    """Publish sampled aggregates or invalid placeholders after successful updates.

    Index each point by the number of updates completed before its batch.
    """
    return _ObservedEngine(engine, group_observe.wrap(engine, rows, group_curve), probes, trace)
