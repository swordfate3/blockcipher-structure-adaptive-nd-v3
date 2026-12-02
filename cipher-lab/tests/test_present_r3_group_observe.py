"""Exercise group observation with manual CPU logits and mock training effects."""
from __future__ import annotations

import math
import weakref
from typing import cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r3_group_diagnostic import observe
from cipher_lab_plugins.direct_block.present_r3_key_control.runtime import ReplayableEngine
from torch import Tensor, nn
from torch.nn import functional as F


class _ManualLogits(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []
        self.last_logits: weakref.ReferenceType[Tensor] | None = None
        self.gradient: float | None = None
        self.state = 0.
        self.fail_update = False

    def forward(self, inputs: Tensor) -> Tensor:
        self.calls.append('forward')
        logits = inputs.requires_grad_(torch.is_grad_enabled())
        self.last_logits = weakref.ref(logits)
        return logits

    def zero_grad(self, set_to_none: bool = True) -> None:
        assert set_to_none
        self.calls.append('zero_grad')
        self.gradient = None

    def step(self) -> None:
        self.calls.append('step')
        if self.fail_update:
            raise ValueError('mock update failure')
        assert self.gradient is not None
        self.state -= self.gradient


def _runtime(monkeypatch: pytest.MonkeyPatch) -> tuple[ReplayableEngine, _ManualLogits]:
    model = _ManualLogits()

    def backward(loss: Tensor) -> None:
        model.calls.append('backward')
        assert loss.requires_grad and loss.grad_fn is not None
        # Use the native loss as a stand-in for the gradient in the fake optimizer.
        model.gradient = float(loss.detach().item())

    monkeypatch.setattr(Tensor, 'backward', backward)
    engine = ReplayableEngine(model, torch.device('cpu'), identity='manual', width=64,
                              optimizer_factory=lambda _: cast(torch.optim.Optimizer, model),
                              clip=None)
    return engine, model


def _batch() -> tuple[Floats, Labels]:
    logits = np.tile(np.array([[0., -0., -2., 1.], [2., -1., 2., -1.],
                               [-3., 1., 4., -2.]], dtype=np.float32), (1, 16))
    labels = np.tile(np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 0, 1]], dtype=np.uint8),
                     (1, 16))
    labels[2, 60] = 1
    return logits, labels


def _expected(logits: Floats, labels: Labels) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for group in range(4):
        entries = [(float(row[i]), int(target[i]))
                   for row, target in zip(logits, labels, strict=True) for i in range(group, 64, 4)]
        bits = len(entries)
        correct = sum((value >= 0.) == bit for value, bit in entries)
        signed = [-value if bit else value for value, bit in entries]
        bce = math.fsum(max(value, 0.) + math.log1p(math.exp(-abs(value))) for value in signed)
        result.append({'bce': pytest.approx(bce / bits, abs=2e-7), 'correct_bits': correct,
                       'bits': bits, 'accuracy': correct / bits})
    return result


def test_group_curve_uses_msb0_interleaving_ties_and_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, model = _runtime(monkeypatch)
    curve: list[dict[str, object]] = []
    observed = observe.wrap(engine, 3, curve)
    logits, labels = _batch()
    host_reads: list[tuple[str, int]] = []
    original_cpu = Tensor.cpu
    original_tolist = Tensor.tolist

    def cpu(value: Tensor) -> Tensor:
        host_reads.append(('cpu', value.numel()))
        return original_cpu(value)

    def tolist(value: Tensor) -> object:
        host_reads.append(('tolist', value.numel()))
        return original_tolist(value)

    monkeypatch.setattr(Tensor, 'cpu', cpu)
    monkeypatch.setattr(Tensor, 'tolist', tolist)
    for epoch, targets in enumerate((labels, 1 - labels), 1):
        for batch_index, batch in enumerate((slice(0, 2), slice(2, 3))):
            backward = observed.train_forward(logits[batch])
            assert not model._forward_hooks
            backward(targets[batch])
            assert len(curve) == epoch - 1 and len(host_reads) == 2 * len(curve)
            observed.update()
            assert len(curve) == epoch - 1 + batch_index and len(host_reads) == 2 * len(curve)
        assert curve[-1] == {'epoch': epoch, 'rows': 3, 'groups': _expected(logits, targets)}
    assert host_reads == [('cpu', 8), ('tolist', 8)] * 2
    assert model.calls == ['zero_grad', 'forward', 'backward', 'step'] * 4


def test_native_training_and_other_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline, plain = _runtime(monkeypatch)
    logits, labels = _batch()
    baseline_loss = baseline.train_forward(logits)(labels)
    baseline.update()
    engine, model = _runtime(monkeypatch)
    curve: list[dict[str, object]] = []
    observed = observe.wrap(engine, len(logits), curve)
    original_bce = F.binary_cross_entropy_with_logits
    observations: list[Tensor] = []

    def bce(inputs: Tensor, targets: Tensor, *, reduction: str = 'mean') -> Tensor:
        if reduction == 'none':
            assert not torch.is_grad_enabled() and not inputs.requires_grad
            observations.append(inputs.clone())
            assert model.calls[-1] == 'backward'
        return original_bce(inputs, targets, reduction=reduction)

    monkeypatch.setattr(F, 'binary_cross_entropy_with_logits', bce)
    backward = observed.train_forward(logits)
    assert not model._forward_hooks
    assert backward(labels) == baseline_loss and model.gradient == plain.gradient
    assert len(observations) == 1
    torch.testing.assert_close(observations[0], torch.from_numpy(logits))
    assert model.last_logits is not None and model.last_logits() is None
    observed.update()
    assert model.calls == plain.calls and model.state == plain.state

    restored: list[bytes] = []
    monkeypatch.setattr(engine, 'dump', lambda: b'manual checkpoint')
    monkeypatch.setattr(engine, 'restore', restored.append)
    observed.restore(observed.dump())
    assert restored == [b'manual checkpoint']
    np.testing.assert_array_equal(observed.predict(logits), logits)
    assert model.calls == [*plain.calls, 'forward'] and len(curve) == 1
    assert len(observations) == 1 and not model._forward_hooks


@pytest.mark.parametrize('fault', ['forward', 'backward', 'update'])
def test_failed_tail_never_publishes_epoch(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    engine, model = _runtime(monkeypatch)
    curve: list[dict[str, object]] = []
    observed = observe.wrap(engine, 3, curve)
    logits, labels = _batch()
    observed.train_forward(logits[:2])(labels[:2])
    observed.update()
    assert not curve

    forward = engine.train_forward
    with monkeypatch.context() as broken:
        if fault == 'forward':
            def fail_forward(inputs: Floats) -> None:
                forward(inputs)
                raise ValueError('mock forward failure')

            broken.setattr(engine, 'train_forward', fail_forward)
        if fault == 'update':
            broken.setattr(model, 'fail_update', True)
        targets = np.full_like(labels[2:], 2) if fault == 'backward' else labels[2:]
        with pytest.raises(ValueError, match='failure|invalid training labels'):
            observed.train_forward(logits[2:])(targets)
            observed.update()
    assert not curve and not model._forward_hooks

    observed.train_forward(logits[2:])(labels[2:])
    observed.update()
    assert curve == [{'epoch': 1, 'rows': 3, 'groups': _expected(logits, labels)}]
