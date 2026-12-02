"""Check the fixed residual with CPU tensors and artificial recurrent blocks."""
from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest
import torch
from cipher_lab_plugins.direct_block.routed_lstm.model import build
from torch import Tensor, nn

_TENSOR_BACKWARD = cast(Callable[[Tensor], None], Tensor.backward)
_AUTOGRAD_BACKWARD = torch.autograd.backward
_Native = tuple[Tensor, tuple[Tensor, Tensor]]


class _Block(nn.Module):
    def __init__(self, *, zero_grad: bool = False) -> None:
        super().__init__()
        self._zero_grad = zero_grad
        self.inputs: Tensor
        self.output: Tensor
        self.hidden: Tensor

    def forward(self, x: Tensor) -> _Native:
        self.inputs = x
        copies = 300 // x.shape[-1]
        self.output = x.repeat(1, 1, copies) + torch.arange(300, dtype=x.dtype) / 32
        # Distinguish the terminal state from both layers' sequence endpoints.
        top = 3 + (0 if self._zero_grad else 2) * self.output[:, 0, :]
        self.hidden = torch.stack((self.output[:, 1, :], top))
        return self.output, (self.hidden, -self.hidden)


class _Head(nn.Module):
    inputs: Tensor

    def forward(self, x: Tensor) -> Tensor:
        self.inputs = x
        return x[:, :64] - x[:, 64:128]


def _substitute(model: nn.Module, *, zero_grad: bool = False) -> tuple[_Block, _Block, _Head]:
    middle, final = _Block(), _Block(zero_grad=zero_grad)
    head = _Head()
    model.blocks = nn.ModuleList([_Block(), middle, final])
    model.head = head
    return middle, final, head


def _inputs() -> Tensor:
    return (torch.arange(128, dtype=torch.float32).reshape(2, 64) % 23 - 11) / 16


def test_variants_share_seeded_initialization_and_wiring() -> None:
    rng = torch.random.get_rng_state()
    original = build('present', 'routed', seed=71)
    residual = build('present', 'routed', seed=71, residual=True)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert [(n, type(m)) for n, m in original.named_modules()] == [
        (n, type(m)) for n, m in residual.named_modules()]
    original_params, residual_params = map(dict, (original.named_parameters(),
                                                  residual.named_parameters()))
    assert original_params.keys() == residual_params.keys()
    assert sum(p.numel() for p in residual_params.values()) == 3_998_464
    assert original.state_dict().keys() == residual.state_dict().keys() == original_params.keys()
    for name, parameter in original_params.items():
        assert parameter.dtype == torch.float32 and parameter.device.type == 'cpu'
        assert parameter.shape == residual_params[name].shape
        assert torch.equal(parameter, residual_params[name])
        assert parameter.data_ptr() != residual_params[name].data_ptr()
    original_buffers, residual_buffers = map(dict, (original.named_buffers(),
                                                    residual.named_buffers()))
    assert original_buffers.keys() == residual_buffers.keys() and len(original_buffers) == 2
    for name, indices in original_buffers.items():
        assert torch.equal(indices, residual_buffers[name])
        assert indices.data_ptr() != residual_buffers[name].data_ptr()


@pytest.mark.parametrize(('cipher', 'arm'), [
    ('present', 'baseline'), ('present', 'scrambled'), ('simon', 'baseline'),
    ('simon', 'routed'), ('simon', 'scrambled'),
])
def test_residual_requires_present_routed(cipher: str, arm: str) -> None:
    with pytest.raises(ValueError, match='residual'):
        build(cipher, arm, seed=71, residual=True)


@torch.no_grad()
def test_original_and_fixed_addition_match_the_readout() -> None:
    original = build('present', 'routed', seed=71)
    residual = build('present', 'routed', seed=71, residual=True)
    _, original_block, original_head = _substitute(original)
    middle, final, residual_head = _substitute(residual)
    inputs = _inputs()

    first, _ = original.get_submodule('blocks.0')(inputs.reshape(2, 16, 4))
    second, _ = original.get_submodule('blocks.1')(original.get_submodule('routes.0')(first))
    _, (hidden, _) = original_block(original.get_submodule('routes.1')(second))
    expected = original_head(hidden[-1])
    assert torch.equal(original(inputs), expected)
    assert torch.equal(original_head.inputs, hidden[-1])

    logits = residual(inputs)
    skip = final.inputs[:, 15, :]
    assert not torch.equal(middle.output[:, 15, :], skip)
    assert not torch.equal(final.output[:, 15, :], final.hidden[-1])
    assert torch.equal(final.hidden, original_block.hidden)
    expected_readout = final.hidden[-1] + skip
    assert torch.equal(residual_head.inputs, expected_readout)
    assert torch.equal(logits, expected_readout[:, :64] - expected_readout[:, 64:128])


@pytest.mark.parametrize('residual', [False, True])
def test_direct_gradient_at_the_routed_last_token(
    monkeypatch: pytest.MonkeyPatch, residual: bool,
) -> None:
    model = build('present', 'routed', seed=71, residual=residual)
    _, final, _ = _substitute(model, zero_grad=True)
    inputs = _inputs().requires_grad_()
    loss = model(inputs).sum()
    final.inputs.retain_grad()
    with monkeypatch.context() as native:
        native.setattr(torch.autograd, 'backward', _AUTOGRAD_BACKWARD)
        _TENSOR_BACKWARD(loss)
    expected = torch.zeros_like(final.inputs)
    if residual:
        expected[:, 15, :64] = 1
        expected[:, 15, 64:128] = -1
    torch.testing.assert_close(final.inputs.grad, expected, rtol=0, atol=0)
    assert inputs.grad is not None
    assert bool(inputs.grad.count_nonzero()) == residual
