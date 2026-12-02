"""Exercise gate replay with tiny CPU models and artificial inputs and labels."""
from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable
from copy import deepcopy
from hashlib import sha256
from types import MethodType, ModuleType
from typing import NoReturn, cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r3_gate_replay import observe
from cipher_lab_plugins.direct_block.present_r3_group_diagnostic import observe as group_observe
from cipher_lab_plugins.direct_block.present_r3_key_control.runtime import ReplayableEngine
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.hooks import RemovableHandle

_TENSOR_BACKWARD = cast(Callable[[Tensor], None], Tensor.backward)
_AUTOGRAD_BACKWARD = torch.autograd.backward
_MODULE_CALL = nn.Module._call_impl
_LINEAR = F.linear
_Native = tuple[Tensor, tuple[Tensor, Tensor]]
_Doubles = NDArray[np.float64]
_GATES: dict[str, object] = {
    'layers': [{gate: {'mean': 0.5, 'std': 0.1, 'fraction_le_0_1': 0., 'fraction_ge_0_9': 0.}
                for gate in 'ifgo'} for _ in range(2)],
    'native_max_abs_error': {'output': 0., 'hidden': 0., 'cell': 0.},
}


class _Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.first = nn.Parameter(torch.randn(width, 5) / width**0.5)
        self.second = nn.Parameter(torch.randn(5, 5) / 5**0.5)
        self.last: tuple[Tensor, _Native] | None = None

    def forward(self, x: Tensor) -> _Native:
        first = (x @ self.first).tanh()
        output = (first @ self.second).tanh()
        hidden = torch.stack((first[:, -1], output[:, -1]))
        cell = hidden + 0.5
        self.last = (x.detach(), (output.detach(), (hidden.detach(), cell.detach())))
        return output, (hidden, cell)


class _Head(nn.Linear):
    last_input: Tensor
    last_logits: Tensor

    def forward(self, x: Tensor) -> Tensor:
        assert self.bias is not None
        self.last_input = x
        self.last_logits = x @ self.weight.T + self.bias
        return self.last_logits


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block(16), _Block(5), _Block(5)])
        self.head = _Head(5, 64)
        self.calls = 0

    def forward(self, x: Tensor) -> Tensor:
        self.calls += 1
        sequence = x.reshape(-1, 4, 16)
        for block in self.blocks:
            sequence, (hidden, _) = block(sequence)
        logits: Tensor = self.head(hidden[-1])
        return logits


@pytest.fixture
def backward_calls(default_science_poison: None, monkeypatch: pytest.MonkeyPatch) -> list[None]:
    calls: list[None] = []

    def backward(loss: Tensor) -> None:
        assert loss.device.type == 'cpu' and loss.ndim == 0
        calls.append(None)
        with monkeypatch.context() as native:
            native.setattr(torch.autograd, 'backward', _AUTOGRAD_BACKWARD)
            _TENSOR_BACKWARD(loss)

    # Allow native backward for the fixture loss. Keep autograd.grad poisoned.
    monkeypatch.setattr(Tensor, 'backward', backward)
    return calls


class _Momentum:
    """Stateful optimizer for the artificial fixture, using CPU tensor operations."""

    def __init__(self, params: Iterable[nn.Parameter]) -> None:
        self.params = list(params)
        self.velocity = [torch.zeros_like(param) for param in self.params]

    def zero_grad(self, set_to_none: bool = True) -> None:
        assert set_to_none
        for param in self.params:
            param.grad = None

    def step(self) -> None:
        with torch.no_grad():
            for param, velocity in zip(self.params, self.velocity, strict=True):
                if param.grad is not None:
                    velocity.mul_(0.2).add_(param.grad)
                    param.add_(velocity, alpha=-0.01)

    def state_dict(self) -> dict[str, list[Tensor]]:
        return {'velocity': self.velocity}


def _engine(model: _TinyModel) -> ReplayableEngine:
    def optimizer(params: Iterable[nn.Parameter]) -> torch.optim.Optimizer:
        return cast(torch.optim.Optimizer, _Momentum(params))

    return ReplayableEngine(model, torch.device('cpu'), identity='artificial', width=64,
                            optimizer_factory=optimizer, clip=None)


def _data(rows: int) -> tuple[Floats, Labels]:
    indices = np.arange(rows * 128).reshape(rows, 128)
    x = (((indices * 17) % 31) - 15).astype(np.float32)[:, ::2] / np.float32(16)
    y = ((indices[:, 1::2] * 11 + (indices[:, ::2] // 128) * 5) % 29 < 14).astype(np.uint8)
    return np.asfortranarray(x), y


def _stub_gates(monkeypatch: pytest.MonkeyPatch, model: _TinyModel) -> list[int]:
    calls: list[int] = []

    def reconstruct(block: _Block, inputs: Tensor, native: _Native) -> dict[str, object]:
        assert block is model.blocks[2] and block.last is not None
        expected_inputs, (output, (hidden, cell)) = block.last
        assert not torch.is_grad_enabled()
        for value, expected in zip((inputs, native[0], *native[1]),
                                   (expected_inputs, output, hidden, cell), strict=True):
            assert not value.requires_grad
            torch.testing.assert_close(value, expected, rtol=0., atol=0.)
        assert all(param.grad is not None for param in model.parameters() if param.requires_grad)
        calls.append(model.calls)
        return _GATES

    gates = ModuleType(f'{observe.__package__}.gates')
    monkeypatch.setattr(gates, 'reconstruct', reconstruct, raising=False)
    monkeypatch.setitem(sys.modules, gates.__name__, gates)
    return calls


def _values(tensor: Tensor) -> _Doubles:
    return cast(_Doubles, tensor.detach().double().numpy())


def _rms(values: _Doubles) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _gradient(parameter: Tensor) -> _Doubles:
    assert parameter.grad is not None
    return _values(parameter.grad)


def _input_digest(x: Floats) -> str:
    return sha256(x.astype('<f4', copy=False).tobytes(order='C')).hexdigest()


def _expected(model: _TinyModel, x: Floats, y: Labels, step: int) -> dict[str, object]:
    head = model.head
    h = _values(head.last_input)
    z = _values(head.last_logits)
    w = _values(head.weight)
    weight_grad = _gradient(head.weight)
    delta = 1 / (1 + np.exp(-z)) - y
    hc = h - h.mean(axis=0)
    yc = y - y.mean(axis=0)
    measure = []
    for group in range(4):
        cols = slice(group, None, 4)
        measure.append({
            'weight_rms': _rms(w[cols]), 'weight_grad_rms': _rms(weight_grad[cols]),
            'hidden_grad_contribution_rms': _rms(delta[:, cols] @ w[cols] / z.size),
            'label_hidden_cov_rms': _rms(yc[:, cols].T @ hc / len(x)),
        })
    return {
        'step': step, 'rows': len(x), 'input_sha256': _input_digest(x),
        'gates': _GATES, 'hidden_std_rms': float(np.sqrt(np.var(h, axis=0).mean())),
        'native_hidden_grad_rms': _rms(_gradient(head.last_input)),
        'grad_rms': [_rms(np.concatenate([_gradient(p).ravel() for p in module.parameters()]))
                     for module in (*model.blocks, head)],
        'groups': measure,
    }


def _match_trace(actual: dict[str, object], expected: dict[str, object]) -> None:
    json.dumps(actual, allow_nan=False)
    assert actual.keys() == expected.keys()
    for field in ('step', 'rows', 'input_sha256', 'gates'):
        assert actual[field] == expected[field]
    for field in ('hidden_std_rms', 'native_hidden_grad_rms', 'grad_rms'):
        assert actual[field] == pytest.approx(expected[field], rel=1e-10, abs=1e-12)
    actual_groups = cast(list[dict[str, float]], actual['groups'])
    expected_groups = cast(list[dict[str, float]], expected['groups'])
    assert len(actual_groups) == len(expected_groups) == 4
    for group, reference in zip(actual_groups, expected_groups, strict=True):
        assert group == pytest.approx(reference, rel=1e-10, abs=1e-12)


def _hooks_removed(model: _TinyModel) -> None:
    assert not model._forward_hooks
    assert all(not module._forward_hooks and not module._forward_pre_hooks
               for module in (*model.blocks, model.head))
    assert not model.head.last_input._backward_hooks


def test_sampled_and_unsampled_updates_are_identical(
    monkeypatch: pytest.MonkeyPatch, backward_calls: list[None],
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        model = _TinyModel()
    reference = deepcopy(model)
    engine, reference_engine = _engine(model), _engine(reference)
    trace: list[dict[str, object]] = []
    curve: list[dict[str, object]] = []
    reference_curve: list[dict[str, object]] = []
    gate_calls = _stub_gates(monkeypatch, model)
    observed = observe.wrap(engine, 6, curve, (0, 2), trace)
    baseline = group_observe.wrap(reference_engine, 6, reference_curve)

    def retain_hidden(_head: nn.Module, args: tuple[Tensor, ...], _logits: Tensor) -> None:
        args[0].retain_grad()

    handle = reference.head.register_forward_hook(retain_hidden)
    x, y = _data(6)
    assert not x.flags.c_contiguous
    for step, batch in enumerate((slice(0, 2), slice(2, 5), slice(5, 6))):
        targets = y[batch]
        baseline_loss = baseline.train_forward(x[batch])(targets)
        backward = observed.train_forward(x[batch])
        assert not model.head._forward_hooks and not model.blocks[2]._forward_hooks
        assert bool(model.head.last_input._backward_hooks) == (step in (0, 2))
        assert backward(targets) == baseline_loss
        _hooks_removed(model)
        assert len(trace) == int(step > 0)
        for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(param.grad, ref.grad, rtol=0., atol=0.)
        expected = _expected(reference, x[batch], targets, step)
        observed.update()
        baseline.update()
        if step in (0, 2):
            _match_trace(trace[-1], expected)
        torch.testing.assert_close(engine.replay_state(), reference_engine.replay_state(),
                                   rtol=0., atol=0.)
        torch.testing.assert_close(engine._optimizer.state_dict(),
                                   reference_engine._optimizer.state_dict(), rtol=0., atol=0.)
    handle.remove()
    assert [point['step'] for point in trace] == [0, 2]
    assert trace[1]['hidden_std_rms'] == 0.
    assert len(curve) == 1 and curve == reference_curve
    assert gate_calls == [1, 3]
    assert model.calls == reference.calls == 3 and len(backward_calls) == 6
    np.testing.assert_array_equal(observed.predict(x), baseline.predict(x))
    assert len(trace) == 2 and gate_calls == [1, 3]


def test_native_lstm_reconstruction_smoke(
    monkeypatch: pytest.MonkeyPatch, backward_calls: list[None],
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(19)
        model = _TinyModel()
        block = nn.LSTM(5, 5, num_layers=2, batch_first=True, device='cpu', dtype=torch.float32)
    model.blocks[2] = block
    # Authorize the real module call only for this artificial LSTM instance.
    monkeypatch.setattr(block, '_call_impl', MethodType(_MODULE_CALL, block))
    param_pointers = {parameter.data_ptr() for parameter in block.parameters()}

    def linear(inputs: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        assert not torch.is_grad_enabled() and inputs.device.type == 'cpu'
        assert weight.data_ptr() in param_pointers and bias.data_ptr() in param_pointers
        return _LINEAR(inputs, weight, bias)

    monkeypatch.setattr(F, 'linear', linear)
    trace: list[dict[str, object]] = []
    engine = observe.wrap(_engine(model), 2, [], (0,), trace)
    x, y = _data(2)
    engine.train_forward(x)(y)
    assert not trace
    engine.update()
    result = cast(dict[str, object], trace[0]['gates'])
    errors = cast(dict[str, float], result['native_max_abs_error'])
    assert set(errors) == {'output', 'hidden', 'cell'}
    assert all(0 <= value < 1e-6 for value in errors.values())
    layers = cast(list[dict[str, dict[str, float]]], result['layers'])
    assert len(layers) == 2 and all(set(layer) == set('ifgo') for layer in layers)
    assert all(layer['g']['std'] > 0 for layer in layers)
    assert model.calls == len(backward_calls) == 1
    _hooks_removed(model)
    json.dumps(trace, allow_nan=False)


@pytest.mark.parametrize('point', ['forward', 'backward', 'gates', 'update'])
def test_failed_sample_leaves_step_and_hooks_clean(
    monkeypatch: pytest.MonkeyPatch, backward_calls: list[None], point: str,
) -> None:
    model = _TinyModel()
    engine = _engine(model)
    gate_calls = _stub_gates(monkeypatch, model)
    curve: list[dict[str, object]] = []
    trace: list[dict[str, object]] = []
    x, y = _data(2)
    observed = observe.wrap(engine, 2, curve, (0,), trace)
    native_forward = engine.train_forward

    def fail(*args: object) -> NoReturn:
        raise ValueError('artificial failure')

    def train_forward(inputs: Floats) -> Callable[[Labels], float]:
        native_backward = native_forward(inputs)
        if point == 'forward':
            fail()

        def backward(labels: Labels) -> float:
            native_backward(labels)
            fail()

        return backward

    with monkeypatch.context() as broken:
        if point in ('forward', 'backward'):
            broken.setattr(engine, 'train_forward', train_forward)
        elif point == 'gates':
            broken.setattr(sys.modules[f'{observe.__package__}.gates'], 'reconstruct', fail)
        else:
            broken.setattr(engine, 'update', fail)
        with pytest.raises(ValueError, match='artificial failure'):
            observed.train_forward(x)(y)
            observed.update()
    _hooks_removed(model)
    assert not trace and not curve
    assert len(backward_calls) == int(point != 'forward')
    observed.train_forward(x)(1 - y)
    observed.update()
    assert [sample['step'] for sample in trace] == [0]
    assert trace[0]['input_sha256'] == _input_digest(x)
    assert len(curve) == 1 and gate_calls == ([1, 2] if point == 'update' else [2])


def test_missing_parameter_gradient_fails_probe(
    monkeypatch: pytest.MonkeyPatch, backward_calls: list[None],
) -> None:
    model = _TinyModel()
    model.blocks[0].register_parameter('unused', nn.Parameter(torch.ones(3)))
    engine = _engine(model)
    _stub_gates(monkeypatch, model)
    trace: list[dict[str, object]] = []
    x, y = _data(2)
    observed = observe.wrap(engine, 2, [], (0,), trace)
    with pytest.raises(RuntimeError, match='missing parameter gradient'):
        observed.train_forward(x)(y)
    _hooks_removed(model)
    assert len(backward_calls) == 1 and not trace


@pytest.mark.parametrize('source', ['head_weight', 'hidden'])
@pytest.mark.parametrize('bad_value', [float('inf'), float('nan')], ids=['inf', 'nan'])
def test_nonfinite_gradient_rejects_sample_before_update(
    monkeypatch: pytest.MonkeyPatch, backward_calls: list[None], source: str, bad_value: float,
) -> None:
    model = _TinyModel()
    engine = _engine(model)
    _stub_gates(monkeypatch, model)
    curve: list[dict[str, object]] = []
    trace: list[dict[str, object]] = []
    x, y = _data(2)
    observed = observe.wrap(engine, 2, curve, (0,), trace)
    native_forward = engine.train_forward
    register = cast(Callable[[Tensor, Callable[[Tensor], None]], RemovableHandle],
                    Tensor.register_hook)

    def register_hidden_hook(tensor: Tensor, capture: Callable[[Tensor], None]) -> RemovableHandle:
        assert tensor is model.head.last_input

        def inject(grad: Tensor) -> None:
            # Isolate the observed hidden gradient from the parameter gradients.
            assert bool(grad.isfinite().all())
            bad_grad = grad.clone()
            bad_grad[0, 0] = bad_value
            capture(bad_grad)

        return register(tensor, inject)

    def train_forward(inputs: Floats) -> Callable[[Labels], float]:
        native_backward = native_forward(inputs)

        def backward(labels: Labels) -> float:
            loss = native_backward(labels)
            assert np.isfinite(loss)
            for param in model.parameters():
                assert param.grad is not None and bool(param.grad.isfinite().all())
            if source == 'head_weight':
                grad = model.head.weight.grad
                assert grad is not None
                grad[0, 0] = bad_value
            return loss

        return backward

    with monkeypatch.context() as broken:
        broken.setattr(engine, 'train_forward', train_forward)
        if source == 'hidden':
            broken.setattr(Tensor, 'register_hook', register_hidden_hook)
        with pytest.raises(RuntimeError, match='non-finite gradient RMS in gate replay probe'):
            observed.train_forward(x)(y)
    _hooks_removed(model)
    assert len(backward_calls) == 1 and not trace and not curve

    observed.train_forward(x)(y)
    observed.update()
    assert len(curve) == 1 and [sample['step'] for sample in trace] == [0]
    json.dumps(trace, allow_nan=False)
