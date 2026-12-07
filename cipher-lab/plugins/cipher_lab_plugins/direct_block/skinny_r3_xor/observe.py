"""Bounded aggregate diagnostics on the first and last TRAIN updates."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from .model import _SoftXorMix


def _abs_summary(values: Tensor) -> dict[str, int | float | None]:
    if values.numel() == 0:
        return {'finite_count': 0, 'mean': None, 'max': None}
    magnitude = values.detach().abs()
    finite = magnitude.isfinite()
    masked = magnitude.masked_fill(~finite, 0.)
    # Accumulate FP32 magnitudes in FP64 to keep the sum finite. Copy only scalars.
    count, total, peak = torch.stack((finite.sum(), masked.sum(dtype=torch.float64),
                                     masked.max())).tolist()
    return {'finite_count': int(count), 'mean': total / count if count else None,
            'max': peak if count else None}


def _record(bridge: dict[str, object], soft: Tensor) -> None:
    bridge.update(shape=list(soft.shape), abs_soft=_abs_summary(soft), abs_grad=None)
    if soft.requires_grad:
        def on_grad(grad: Tensor) -> None:
            bridge['abs_grad'] = _abs_summary(grad)

        soft.register_hook(on_grad)  # type: ignore[no-untyped-call]  # PyTorch stub


def instrument(model: nn.Module, arm: dict[str, object], *, last_step: int) -> None:
    """Call once before engine creation. Each grad-enabled TRAIN forward starts an update.

    The arm starts with ``soft_xor={}``. ``first``/``last`` entries hold a 1-based
    ``step`` and ``bridges`` in execution order. Each bridge records ``shape``,
    ``abs_soft``, and ``abs_grad`` for the post-tanh, pre-routing [N,16,4] values.
    Summaries contain finite count, mean magnitude and maximum magnitude. Missing
    gradient evidence and mean/max with zero finite values use None.
    """
    if type(last_step) is not int or last_step < 1:
        raise ValueError('last_step must be a positive integer')
    if 'soft_xor' in arm:
        raise ValueError('soft XOR diagnostics already installed for this arm')
    mixers = tuple(model.get_submodule(f'routes.{index}.mix') for index in (0, 1))
    if not all(isinstance(mix, _SoftXorMix) for mix in mixers):
        raise ValueError('soft XOR diagnostics require both fixed mixers')
    samples: dict[str, object] = {}
    arm['soft_xor'] = samples
    step = 0

    def tap(bridge: dict[str, object], mix: nn.Module) -> RemovableHandle:
        def on_mix(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
            _record(bridge, args[0])

        return mix.register_forward_pre_hook(on_mix)

    def on_start(module: nn.Module, _args: tuple[object, ...]) -> None:
        nonlocal step
        if not module.training or not torch.is_grad_enabled():
            return
        step += 1
        if step != 1 and step != last_step:
            return
        bridges: list[dict[str, object]] = [{}, {}]
        sample = {'step': step, 'bridges': bridges}
        if step == 1:
            samples['first'] = sample
        if step == last_step:
            samples['last'] = sample
            start_handle.remove()

        taps = [tap(bridge, mix) for bridge, mix in zip(bridges, mixers, strict=True)]

        def on_end(_module: nn.Module, _args: tuple[object, ...], _output: object) -> None:
            for handle in taps:
                handle.remove()
            end_handle.remove()

        end_handle = module.register_forward_hook(on_end, always_call=True)

    start_handle = model.register_forward_pre_hook(on_start)
