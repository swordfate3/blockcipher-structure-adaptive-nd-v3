"""Synthetic CPU fixtures for the read-only LSTM gate probe."""
from __future__ import annotations

from math import exp, tanh
from statistics import mean, pstdev
from typing import Literal, cast

import pytest
import torch
from cipher_lab_plugins.direct_block.present_r3_gate_replay.gates import ATOL, RTOL, reconstruct
from torch import Tensor, nn
from torch.nn import functional as F

_GATES = ('i', 'f', 'g', 'o')
_NATIVE_FIELDS = ('output', 'hidden', 'cell')
_LINEAR = F.linear


@pytest.fixture(autouse=True)
def _manual_cpu_ops(default_science_poison: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep the suite's other guards. These fixtures explicitly fill every parameter.
    monkeypatch.setattr(F, 'linear', _LINEAR)
    monkeypatch.setattr(nn.LSTM, 'reset_parameters', lambda self: None)


def _block(input_width: int, width: int) -> nn.LSTM:
    block = nn.LSTM(input_width, width, num_layers=2, batch_first=True,
                    device='cpu', dtype=torch.float32)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()
    return block


def _native(block: nn.LSTM, inputs: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    # Authorize only this synthetic native forward, leaving the __call__ guard in place.
    return block.forward(inputs)


def _layers(result: dict[str, object]) -> list[dict[str, dict[str, float]]]:
    assert set(result) == {'layers', 'native_max_abs_error'}
    layers = cast(list[dict[str, dict[str, float]]], result['layers'])
    assert isinstance(layers, list) and len(layers) == 2
    for layer in layers:
        assert set(layer) == set(_GATES)
        for stats in layer.values():
            assert set(stats) == {'mean', 'std', 'fraction_le_0_1', 'fraction_ge_0_9'}
            assert all(type(value) is float for value in stats.values())
    return layers


def test_constant_biases_match_manual_gate_and_state_oracle() -> None:
    block = _block(3, 2)
    inputs = torch.zeros((2, 4, 3), dtype=torch.float32)
    biases = ((-3.0, 3.0, -2.0, 0.0), (3.0, -3.0, 2.0, 3.0))
    final_hidden, final_cell = [], []
    with torch.no_grad():
        for layer, logits in enumerate(biases):
            packed = torch.tensor(logits, dtype=torch.float32).repeat_interleave(2)
            getattr(block, f'bias_ih_l{layer}').copy_(0.25 * packed)
            getattr(block, f'bias_hh_l{layer}').copy_(0.75 * packed)
        native = _native(block, inputs)
    result = reconstruct(block, inputs, native)

    for stats, logits in zip(_layers(result), biases, strict=True):
        i_logit, f_logit, g_logit, o_logit = logits
        i = 1 / (1 + exp(-i_logit))
        f = 1 / (1 + exp(-f_logit))
        g = tanh(g_logit)
        o = 1 / (1 + exp(-o_logit))
        for gate, value in zip(_GATES, (i, f, g, o), strict=True):
            assert stats[gate] == pytest.approx({
                'mean': value, 'std': 0.0,
                'fraction_le_0_1': float(value <= 0.1),
                'fraction_ge_0_9': float(value >= 0.9),
            }, abs=1e-6)
        c = i * g * sum(f**step for step in range(4))
        final_cell.append(c)
        final_hidden.append(o * tanh(c))
    h_native, c_native = native[1]
    assert h_native[:, 0, 0].tolist() == pytest.approx(final_hidden, abs=1e-6)
    assert c_native[:, 0, 0].tolist() == pytest.approx(final_cell, abs=1e-6)
    errors = cast(dict[str, float], result['native_max_abs_error'])
    assert set(errors) == set(_NATIVE_FIELDS)
    assert all(type(value) is float and 0.0 <= value <= 1e-6 for value in errors.values())


def test_gate_statistics_include_all_batches_tokens_and_units() -> None:
    block = _block(1, 2)
    inputs = torch.tensor([[[-2.0], [0.0]], [[1.0], [2.0]]], dtype=torch.float32)
    with torch.no_grad():
        block.get_parameter('weight_ih_l0')[4:6, 0] = torch.tensor([1.0, -0.5])
        native = _native(block, inputs)
    samples = [tanh(x) for x in (-2.0, 1.0, 0.0, 0.0, 1.0, -0.5, 2.0, -1.0)]

    layers = _layers(reconstruct(block, inputs, native))

    assert layers[0]['g'] == pytest.approx({
        'mean': mean(samples), 'std': pstdev(samples),
        'fraction_le_0_1': 5 / 8, 'fraction_ge_0_9': 1 / 8,
    }, abs=1e-6)
    assert layers[1]['g']['std'] == 0.0


@pytest.mark.parametrize(('batch', 'tokens', 'input_width', 'width'), [(2, 3, 4, 5), (1, 1, 2, 1)])
def test_replay_uses_detached_affines_without_mutating_model(
    batch: int, tokens: int, input_width: int, width: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    block = _block(input_width, width)
    parameters = tuple(block.parameters())
    with torch.no_grad():
        for index, parameter in enumerate(parameters):
            parameter.copy_(torch.linspace(-0.3, 0.3, parameter.numel()).reshape_as(parameter)
                            + 0.03 * index)
    before = [(p.detach().clone(), p._version) for p in parameters]
    existing_grad = torch.full_like(parameters[0], 0.25)
    parameters[0].grad = existing_grad
    inputs = torch.linspace(-0.6, 0.7, batch * tokens * input_width).reshape(
        batch, tokens, input_width,
    ).requires_grad_()
    native = _native(block, inputs)
    output, (hidden, cell) = native
    assert output.grad_fn is not None
    versions = tuple(tensor._version for tensor in (inputs, output, hidden, cell))
    affine_shapes: list[torch.Size] = []

    def linear(data: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        assert not torch.is_grad_enabled()
        assert not any(tensor.requires_grad for tensor in (data, weight, bias))
        result = _LINEAR(data, weight, bias)
        assert result.dtype == torch.float32
        affine_shapes.append(data.shape)
        return result

    def unexpected_forward(*args: object, **kwargs: object) -> Tensor:
        raise AssertionError('replay called LSTM.forward')

    monkeypatch.setattr(F, 'linear', linear)
    monkeypatch.setattr(nn.LSTM, 'forward', unexpected_forward)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        result = reconstruct(block, inputs, native)
        assert torch.is_autocast_enabled('cpu')

    _layers(result)
    assert affine_shapes == [
        (batch, tokens, input_width), *([(batch, width)] * tokens),
        (batch, tokens, width), *([(batch, width)] * tokens),
    ]
    assert torch.is_grad_enabled() and block.training
    assert inputs.grad is None
    assert versions == tuple(tensor._version for tensor in (inputs, output, hidden, cell))
    assert len(tuple(block.parameters())) == len(parameters)
    pairs = zip(block.parameters(), before, strict=True)
    for index, (parameter, (value, version)) in enumerate(pairs):
        assert parameter is parameters[index] and parameter.requires_grad
        assert torch.equal(parameter, value) and parameter._version == version
        if index == 0:
            assert parameter.grad is existing_grad
            assert torch.equal(existing_grad, torch.full_like(parameter, 0.25))
        else:
            assert parameter.grad is None


@pytest.mark.parametrize(('index', 'field'), tuple(enumerate(_NATIVE_FIELDS)))
@pytest.mark.parametrize('defect', ['mismatch', 'shape', 'dtype', 'nonfinite'])
def test_rejects_wrong_native_tensor(
    index: int, field: str, defect: Literal['mismatch', 'shape', 'dtype', 'nonfinite'],
) -> None:
    block = _block(2, 3)
    inputs = torch.ones((3, 4, 2), dtype=torch.float32)
    with torch.no_grad():
        output, (hidden, cell) = _native(block, inputs)
    tensors = [output, hidden, cell]
    wrong = tensors[index].clone()
    if defect == 'mismatch':
        wrong[0, 0, 0] += 0.02
    elif defect == 'shape':
        wrong = wrong[..., :-1]
    elif defect == 'dtype':
        wrong = wrong.to(torch.float64)
    else:
        wrong[0, 0, 0] = float('nan')
    tensors[index] = wrong

    with pytest.raises(ValueError, match=field):
        reconstruct(block, inputs, (tensors[0], (tensors[1], tensors[2])))


def test_native_comparison_combines_absolute_and_relative_tolerance() -> None:
    block = _block(1, 1)
    inputs = torch.zeros((1, 5, 1), dtype=torch.float32)
    with torch.no_grad():
        block.get_parameter('bias_ih_l0')[:3].fill_(6.0)
        output, (hidden, cell) = _native(block, inputs)
    reference = cell[0, 0, 0].item()
    assert reference > 4.0
    delta = ATOL + RTOL * reference
    within = cell.clone()
    within[0, 0, 0] += 0.9 * delta
    assert (within[0, 0, 0] - cell[0, 0, 0]).item() > RTOL * reference

    result = reconstruct(block, inputs, (output, (hidden, within)))

    errors = cast(dict[str, float], result['native_max_abs_error'])
    assert errors['cell'] == pytest.approx(0.9 * delta, abs=2e-6)
    outside = cell.clone()
    outside[0, 0, 0] += 1.1 * delta
    with pytest.raises(ValueError, match='cell'):
        reconstruct(block, inputs, (output, (hidden, outside)))


@pytest.mark.parametrize(
    ('num_layers', 'batch_first', 'bidirectional', 'bias', 'dropout', 'proj_size'),
    [(1, True, False, True, 0.0, 0), (2, False, False, True, 0.0, 0),
     (2, True, True, True, 0.0, 0), (2, True, False, False, 0.0, 0),
     (2, True, False, True, 0.1, 0), (2, True, False, True, 0.0, 1)],
)
def test_rejects_unsupported_lstm_configuration(
    num_layers: int, batch_first: bool, bidirectional: bool, bias: bool,
    dropout: float, proj_size: int,
) -> None:
    block = nn.LSTM(2, 3, num_layers=num_layers, batch_first=batch_first,
                    bidirectional=bidirectional, bias=bias, dropout=dropout, proj_size=proj_size,
                    device='cpu', dtype=torch.float32)
    inputs = torch.zeros((1, 2, 2), dtype=torch.float32)
    states = torch.zeros((2, 1, 3), dtype=torch.float32)
    with pytest.raises(ValueError, match='LSTM'):
        reconstruct(block, inputs, (torch.zeros((1, 2, 3)), (states, states)))


def test_rejects_nonfinite_input_and_non_fp32_parameter() -> None:
    block = _block(2, 3)
    inputs = torch.zeros((1, 2, 2), dtype=torch.float32)
    with torch.no_grad():
        native = _native(block, inputs)
    with pytest.raises(ValueError, match='inputs'):
        reconstruct(block, torch.full_like(inputs, float('inf')), native)
    with pytest.raises(ValueError, match='weight_ih_l0'):
        reconstruct(block.double(), inputs, native)
