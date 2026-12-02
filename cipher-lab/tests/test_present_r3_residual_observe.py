"""Check residual probes against independent calculations on artificial CPU batches."""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from copy import deepcopy
from hashlib import sha256
from typing import NoReturn, cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r3_group_diagnostic import observe as group_observe
from cipher_lab_plugins.direct_block.present_r3_key_control.runtime import ReplayableEngine
from cipher_lab_plugins.direct_block.present_r3_residual_stability import observe
from numpy.typing import NDArray
from torch import Tensor, nn

_TENSOR_BACKWARD = cast(Callable[[Tensor], None], Tensor.backward)
_AUTOGRAD_BACKWARD = torch.autograd.backward
_Doubles = NDArray[np.float64]


class _Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(width, 5) / width**0.5)
        self.inputs: Tensor
        self.native: Tensor

    def forward(self, x: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        self.inputs = x.detach()
        output = (x @ self.weight).tanh()
        # A distinct top-layer terminal state detects reading the sequence output instead.
        hidden = torch.stack((output[:, -1], output[:, 0]))
        self.native = hidden[-1].detach()
        return output, (hidden, hidden)


class _Head(nn.Linear):
    inputs: Tensor

    def forward(self, x: Tensor) -> Tensor:
        self.inputs = x.detach()
        assert self.bias is not None
        return x @ self.weight.T + self.bias


class _Model(nn.Module):
    def __init__(self, residual: bool) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            self.blocks = nn.ModuleList([_Block(16), _Block(5), _Block(5)])
            self.head = _Head(5, 64)
        self.residual = residual
        self.calls = 0

    def forward(self, x: Tensor) -> Tensor:
        self.calls += 1
        first, _ = self.blocks[0](x.reshape(-1, 4, 16))
        second, _ = self.blocks[1](first)
        _, (hidden, _) = self.blocks[2](second)
        h = hidden[-1]
        logits: Tensor = self.head(h + second[:, -1, :] if self.residual else h)
        return logits


class _ToyOptimizer:
    def __init__(self, params: Iterable[nn.Parameter]) -> None:
        self.params = list(params)
        self.velocity = [torch.zeros_like(p) for p in self.params]
        self.updates = 0

    def zero_grad(self, *, set_to_none: bool) -> None:
        assert set_to_none
        for param in self.params:
            param.grad = None

    def step(self) -> None:
        with torch.no_grad():
            for param, velocity in zip(self.params, self.velocity, strict=True):
                if param.grad is not None:
                    velocity.mul_(0.2).add_(param.grad)
                    param.add_(velocity, alpha=-0.01)
        self.updates += 1


def _engine(model: _Model) -> ReplayableEngine:
    def optimizer(params: Iterable[nn.Parameter]) -> torch.optim.Optimizer:
        return cast(torch.optim.Optimizer, _ToyOptimizer(params))

    return ReplayableEngine(model, torch.device('cpu'), identity='artificial', width=64,
                            optimizer_factory=optimizer, clip=None)


@pytest.fixture
def backward_calls(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    calls: list[None] = []

    def backward(loss: Tensor) -> None:
        assert loss.device.type == 'cpu' and loss.ndim == 0
        calls.append(None)
        with monkeypatch.context() as native:
            native.setattr(torch.autograd, 'backward', _AUTOGRAD_BACKWARD)
            _TENSOR_BACKWARD(loss)

    monkeypatch.setattr(Tensor, 'backward', backward)
    return calls


def _batch(rows: int) -> tuple[Floats, Labels]:
    i = np.arange(rows * 64).reshape(rows, 64)
    x = np.asfortranarray((((i * 17) % 31) - 15).astype(np.float32) / np.float32(16))
    y = ((i * 11 + (i // 64) * 5) % 29 < 14).astype(np.uint8)
    return x, y


def _values(tensor: Tensor) -> _Doubles:
    return cast(_Doubles, tensor.detach().double().numpy())


def _rms(values: _Doubles) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _grad_rms(module: nn.Module) -> float:
    gradients = []
    for parameter in module.parameters():
        assert parameter.grad is not None
        gradients.append(_values(parameter.grad).ravel())
    return _rms(np.concatenate(gradients))


def _match_trace(point: dict[str, object], model: _Model, step: int, x: Floats, y: Labels) -> None:
    json.dumps(point, allow_nan=False)
    assert point.keys() == {'step', 'rows', 'input_sha256', 'branches', 'grad_rms'}
    assert point['step'] == step and point['rows'] == len(x)
    assert point['input_sha256'] == sha256(x.astype('<f4').tobytes(order='C')).hexdigest()
    assert point['grad_rms'] == pytest.approx([_grad_rms(m) for m in (*model.blocks, model.head)])
    block = cast(_Block, model.blocks[2])
    features = dict(native=block.native, skip=block.inputs[:, -1, :], readout=model.head.inputs)
    if len(x) > 1:
        assert not torch.equal(features['native'], features['skip'])
        assert torch.equal(features['readout'], features['native']) == (not model.residual)
    branches = cast(dict[str, dict[str, object]], point['branches'])
    assert branches.keys() == features.keys()
    for name, data in features.items():
        h = _values(data)
        hc = h - h.mean(axis=0)
        yc = y - y.mean(axis=0)
        actual = branches[name]
        assert actual.keys() == {'std_rms', 'group_cov_rms'}
        assert actual['std_rms'] == pytest.approx(_rms(h.std(axis=0)), rel=1e-10, abs=1e-12)
        covariance = [_rms(yc[:, group::4].T @ hc / len(x)) for group in range(4)]
        assert actual['group_cov_rms'] == pytest.approx(covariance, rel=1e-10, abs=1e-12)
        if len(x) == 1:
            assert actual == {'std_rms': 0., 'group_cov_rms': [0.] * 4}


def _hooks_removed(model: _Model) -> None:
    assert all(not module._forward_pre_hooks and not module._forward_hooks
               for module in model.modules())


@pytest.mark.parametrize('residual', [False, True])
def test_samples_are_transparent_and_match_all_three_branches(
    backward_calls: list[None], residual: bool,
) -> None:
    model = _Model(residual)
    reference = deepcopy(model)
    native, control = _engine(model), _engine(reference)
    curve: list[dict[str, object]] = []
    control_curve: list[dict[str, object]] = []
    trace: list[dict[str, object]] = []
    observed = observe.wrap(native, 6, curve, (0, 2, 2), trace)
    baseline = group_observe.wrap(control, 6, control_curve)
    checkpoint = observed.dump()
    initial = native.replay_state()
    x, y = _batch(6)
    assert not x.flags.c_contiguous

    for step, batch in enumerate((slice(0, 2), slice(2, 5), slice(5, 6))):
        expected_loss = baseline.train_forward(x[batch])(y[batch])
        backward = observed.train_forward(x[batch])
        _hooks_removed(model)
        assert backward(y[batch]) == expected_loss
        if step == 0:
            with pytest.raises(RuntimeError, match='already consumed'):
                backward(y[batch])
        assert len(trace) == int(step > 0)
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
        observed.update()
        baseline.update()
        torch.testing.assert_close(native.replay_state(), control.replay_state(), rtol=0, atol=0)
        torch.testing.assert_close(cast(_ToyOptimizer, native._optimizer).velocity,
                                   cast(_ToyOptimizer, control._optimizer).velocity, rtol=0, atol=0)
        if step in (0, 2):
            _match_trace(trace[-1], reference, step, x[batch], y[batch])

    assert model.calls == reference.calls == 3 and len(backward_calls) == 6
    assert len(curve) == 1 and curve == control_curve
    assert [point['step'] for point in trace] == [0, 2]
    np.testing.assert_array_equal(observed.predict(x), baseline.predict(x))
    observed.restore(checkpoint)
    torch.testing.assert_close(native.replay_state(), initial, rtol=0, atol=0)
    assert len(trace) == 2 and len(curve) == 1
    _hooks_removed(model)


@pytest.mark.parametrize('point', ['hook', 'forward', 'backward', 'probe', 'update'])
def test_failure_cleans_hooks_and_next_success_keeps_step(
    monkeypatch: pytest.MonkeyPatch, backward_calls: list[None], point: str,
) -> None:
    model = _Model(True)
    native = _engine(model)
    curve: list[dict[str, object]] = []
    trace: list[dict[str, object]] = []
    observed = observe.wrap(native, 2, curve, (0,), trace)
    x, y = _batch(2)
    native_forward = native.train_forward

    def fail(*_args: object) -> NoReturn:
        raise RuntimeError('artificial failure')

    def train_forward(inputs: Floats) -> Callable[[Labels], float]:
        native_backward = native_forward(inputs)
        if point == 'forward':
            fail()

        def backward(labels: Labels) -> float:
            native_backward(labels)
            fail()

        return backward

    with monkeypatch.context() as broken:
        if point == 'hook':
            broken.setattr(model.head, 'register_forward_pre_hook', fail)
        elif point == 'probe':
            broken.setattr(observe, '_branch_metrics', fail)
        elif point == 'update':
            broken.setattr(native, 'update', fail)
        else:
            broken.setattr(native, 'train_forward', train_forward)
        with pytest.raises(RuntimeError, match='artificial failure'):
            observed.train_forward(x)(y)
            observed.update()
    _hooks_removed(model)
    assert not trace and not curve
    assert len(backward_calls) == int(point not in ('hook', 'forward'))

    observed.train_forward(-x)(1 - y)
    observed.update()
    assert len(curve) == len(trace) == 1
    _match_trace(trace[0], model, 0, -x, 1 - y)


def _inject_numerical_fault(monkeypatch: pytest.MonkeyPatch, engine: ReplayableEngine,
                            model: _Model, source: str, bad_value: float | None) -> None:
    native_forward = engine.train_forward

    def train_forward(inputs: Floats) -> Callable[[Labels], float]:
        native_backward = native_forward(inputs)

        def backward(labels: Labels) -> float:
            loss = native_backward(labels)
            if source == 'branch':
                assert bad_value is not None
                # Poison the detached skip capture after logits and gradients are computed.
                cast(_Block, model.blocks[2]).inputs[:, -1, 0] = bad_value
            elif bad_value is None:
                model.head.weight.grad = None
            else:
                grad = model.head.weight.grad
                assert grad is not None
                grad[0, 0] = bad_value
            return loss

        return backward

    monkeypatch.setattr(engine, 'train_forward', train_forward)


@pytest.mark.parametrize(('source', 'bad_value'), [
    ('gradient', None), ('gradient', float('inf')), ('gradient', float('nan')),
    ('branch', float('inf')), ('branch', float('nan')),
], ids=['missing-gradient', 'inf-gradient', 'nan-gradient', 'inf-branch', 'nan-branch'])
def test_invalid_probe_preserves_the_native_step(
    monkeypatch: pytest.MonkeyPatch, backward_calls: list[None],
    source: str, bad_value: float | None,
) -> None:
    model = _Model(False)
    reference = deepcopy(model)
    native, control = _engine(model), _engine(reference)
    trace: list[dict[str, object]] = []
    control_trace: list[dict[str, object]] = []
    curve: list[dict[str, object]] = []
    control_curve: list[dict[str, object]] = []
    observed = observe.wrap(native, 4, curve, (1,), trace)
    unsampled = observe.wrap(control, 4, control_curve, (2,), control_trace)
    x, y = _batch(4)
    assert observed.train_forward(x[:2])(y[:2]) == unsampled.train_forward(x[:2])(y[:2])
    observed.update()
    unsampled.update()

    with monkeypatch.context() as broken:
        _inject_numerical_fault(broken, native, model, source, bad_value)
        _inject_numerical_fault(broken, control, reference, source, bad_value)
        expected_loss = unsampled.train_forward(x[2:])(y[2:])
        assert observed.train_forward(x[2:])(y[2:]) == expected_loss
        assert not trace and not control_trace and not curve and not control_curve
        observed.update()
        unsampled.update()

    assert trace == [{
        'step': 1, 'rows': 2, 'input_sha256': sha256(x[2:].astype('<f4').tobytes()).hexdigest(),
        'status': 'INVALID', 'reason': 'INVALID_PROBE_NUMERICS', 'grad_rms': None, 'branches': None,
    }]
    json.dumps(trace, allow_nan=False)
    assert not control_trace and len(curve) == 1 and curve == control_curve
    assert model.calls == reference.calls == 2 and len(backward_calls) == 4
    _hooks_removed(model)
    _hooks_removed(reference)
    actual_optim = cast(_ToyOptimizer, native._optimizer)
    control_optim = cast(_ToyOptimizer, control._optimizer)
    assert actual_optim.updates == control_optim.updates == 2
    torch.testing.assert_close(actual_optim.velocity, control_optim.velocity,
                               rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(native.replay_state(), control.replay_state(),
                               rtol=0, atol=0, equal_nan=True)


def test_failed_native_update_drops_the_invalid_probe(
    monkeypatch: pytest.MonkeyPatch, backward_calls: list[None],
) -> None:
    model = _Model(False)
    native = _engine(model)
    trace: list[dict[str, object]] = []
    curve: list[dict[str, object]] = []
    observed = observe.wrap(native, 2, curve, (0,), trace)
    x, y = _batch(2)

    def fail() -> NoReturn:
        raise RuntimeError('artificial update failure')

    with monkeypatch.context() as broken:
        _inject_numerical_fault(broken, native, model, 'gradient', None)
        broken.setattr(native, 'update', fail)
        observed.train_forward(x)(y)
        assert not trace and not curve
        with pytest.raises(RuntimeError, match='artificial update failure'):
            observed.update()
    assert not trace and not curve
    assert len(backward_calls) == 1
    _hooks_removed(model)

    observed.train_forward(-x)(y)
    observed.update()
    assert len(curve) == len(trace) == 1
    _match_trace(trace[0], model, 0, -x, y)
