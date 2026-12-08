"""Artificial RED/GREEN checks for the optional soft-target training interface."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from typing import cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block import fit as training
from cipher_lab_plugins.direct_block.present_w3_10_distill import config, runtime
from cipher_lab_plugins.direct_block.present_w3_10_pair import runtime as pair_runtime
from torch import Tensor, nn

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter


class _Panel:
    def __init__(self, rows: int = 5) -> None:
        self.features = np.arange(rows, dtype=np.float32).reshape(-1, 1)
        self.labels = (np.arange(rows, dtype=np.uint8) % 2).reshape(-1, 1)

    def __len__(self) -> int:
        return len(self.labels)

    def batch(self, indices: training.Indices) -> tuple[training.Floats, training.Labels]:
        return self.features[indices], self.labels[indices]


class _Engine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.steps = 0

    def train_forward(self, inputs: training.Floats) -> Callable[[training.Labels], float]:
        self.calls.append(('hard_forward', inputs.copy()))

        def backward(labels: training.Labels) -> float:
            self.calls.append(('hard_labels', labels.copy()))
            return .5

        return backward

    def update(self) -> None:
        self.calls.append(('update', None))
        self.steps += 1

    def predict(self, inputs: training.Floats) -> training.Floats:
        pytest.fail('fit_final accessed prediction')

    def dump(self) -> bytes:
        self.calls.append(('dump', None))
        return b'fake-student'

    def restore(self, raw: bytes) -> None:
        self.calls.append(('restore', raw))


class _Store:
    def __init__(self) -> None:
        self.source = 'original'
        self.models: dict[str, bytes] = {}
        self.writes: list[str] = []
        self.snapshots: list[dict[str, object]] = []
        self.events: list[dict[str, object]] = []

    def source_snapshot(self) -> dict[str, str]:
        return {'fake.py': 'original'}

    def current_source_identity(self) -> dict[str, str]:
        return {'fake.py': self.source}

    def write_snapshot(self, value: dict[str, object]) -> None:
        self.writes.append('snapshot')
        self.snapshots.append(deepcopy(value))

    def append_event(self, value: dict[str, object]) -> None:
        self.writes.append('event')
        self.events.append(deepcopy(value))

    def write_model(self, name: str, content: bytes, *, replace: bool = False) -> str:
        self.writes.append('model')
        ref = f'model/{name}.pt'
        if ref in self.models and not replace:
            raise ArtifactError('OCCUPIED')
        self.models[ref] = content
        return ref


def _meter(*, forward_rows: int = 100, optimizer_updates: int = 100) -> Meter:
    policy = Policy(2, 60., 60., '2027-01-01T00:00:00Z', real_blocks=0, null_words=0,
                    rss_stop_bytes=4096, output_bytes=4096,
                    optimizer_updates=optimizer_updates, forward_rows=forward_rows)
    clocks = Clocks(lambda: 0., lambda: 0., lambda: datetime(2026, 1, 1, tzinfo=UTC))
    return Meter(policy, clocks, lambda: 0)


def _order(epoch: int) -> training.Indices:
    del epoch
    return np.array([4, 0, 2, 1, 3], dtype=np.intp)


_ORDERED = np.array([4, 0, 2, 1, 3], dtype=np.intp)


def _final(panel: _Panel, engine: _Engine, store: _Store, meter: Meter,
           *, soft_training: training.SoftTraining | None = None,
           settings: training.FitSettings | None = None,
           arm: dict[str, object] | None = None) -> training.Best:
    return training.fit_final(
        panel, engine, _order, 'distilled', {} if arm is None else arm, {},
        training.FitSettings(1, 3, 64) if settings is None else settings,
        meter, cast(RunStore, store), soft_training=soft_training,
    )


def test_default_final_fit_keeps_hard_label_forward_and_update_order() -> None:
    panel, engine, store, meter = _Panel(), _Engine(), _Store(), _meter()
    best = _final(panel, engine, store, meter)

    assert [name for name, _ in engine.calls] == [
        'hard_forward', 'hard_labels', 'update',
        'hard_forward', 'hard_labels', 'update', 'dump',
    ]
    np.testing.assert_array_equal(
        np.concatenate([cast(np.ndarray, value) for name, value in engine.calls
                        if name == 'hard_labels']),
        panel.labels[_ORDERED],
    )
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 5
    assert counts['attempted_optimizer_updates'] == counts['completed_optimizer_updates'] == 2
    assert best == ('model/distilled.pt', sha256(b'fake-student').hexdigest())
    assert store.writes == ['snapshot', 'event', 'model', 'snapshot']


def test_soft_targets_bind_the_batch_and_only_q_reaches_the_loss() -> None:
    panel, engine, store, meter = _Panel(), _Engine(), _Store(), _meter()
    calls: list[tuple[str, object]] = []

    def targets(indices: training.Indices,
                labels: training.Labels) -> training.Floats:
        calls.append(('targets', (indices.copy(), labels.copy())))
        return (.25 + .5 * labels).astype(np.float32)

    def train_forward(inputs: training.Floats) -> Callable[[training.Floats], float]:
        calls.append(('soft_forward', inputs.copy()))

        def backward(q: training.Floats) -> float:
            calls.append(('soft_backward', q.copy()))
            return .5

        return backward

    best = _final(panel, engine, store, meter, soft_training=training.SoftTraining(
        targets=targets, train_forward=train_forward))

    assert not [name for name, _ in engine.calls if name.startswith('hard_')]
    assert [name for name, _ in calls] == [
        'targets', 'soft_forward', 'soft_backward',
        'targets', 'soft_forward', 'soft_backward',
    ]
    target_batches = [cast(tuple[np.ndarray, np.ndarray], value)
                      for name, value in calls if name == 'targets']
    np.testing.assert_array_equal(target_batches[0][0], np.array([4, 0, 2], np.intp))
    np.testing.assert_array_equal(target_batches[0][1], panel.labels[[4, 0, 2]])
    np.testing.assert_array_equal(target_batches[1][0], np.array([1, 3], np.intp))
    np.testing.assert_array_equal(target_batches[1][1], panel.labels[[1, 3]])
    forward_batches = [cast(np.ndarray, value) for name, value in calls
                       if name == 'soft_forward']
    np.testing.assert_array_equal(forward_batches[0], panel.features[[4, 0, 2]])
    np.testing.assert_array_equal(forward_batches[1], panel.features[[1, 3]])
    expected_q = [np.array([[.25], [.25], [.25]], np.float32),
                  np.array([[.75], [.75]], np.float32)]
    np.testing.assert_array_equal(
        np.concatenate([cast(np.ndarray, value) for name, value in calls
                        if name == 'soft_backward']),
        np.concatenate(expected_q),
    )
    assert [name for name, _ in engine.calls] == ['update', 'update', 'dump']
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 5
    assert counts['attempted_optimizer_updates'] == counts['completed_optimizer_updates'] == 2
    assert best == ('model/distilled.pt', sha256(b'fake-student').hexdigest())


@pytest.mark.parametrize('fault', ['dtype', 'shape', 'nonfinite', 'low', 'high'])
def test_fit_rejects_invalid_soft_targets_before_forward(fault: str) -> None:
    panel, engine, store, meter = _Panel(), _Engine(), _Store(), _meter()
    calls: list[str] = []

    def targets(indices: training.Indices,
                labels: training.Labels) -> training.Floats:
        del indices
        rows = len(labels)
        if fault == 'dtype':
            return np.full((rows, 1), .5, dtype=np.float64)
        if fault == 'shape':
            return np.full((rows, 2), .5, dtype=np.float32)
        value = {'nonfinite': np.nan, 'low': -.1, 'high': 1.1}[fault]
        return np.full((rows, 1), value, dtype=np.float32)

    def train_forward(inputs: training.Floats) -> Callable[[training.Floats], float]:
        calls.append('forward')
        return lambda q: .5

    with pytest.raises(ValueError, match='soft training targets'):
        _final(panel, engine, store, meter, soft_training=training.SoftTraining(
            targets=targets, train_forward=train_forward))
    assert calls == []
    assert not engine.calls and not store.writes
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 0
    assert counts['attempted_optimizer_updates'] == counts['completed_optimizer_updates'] == 0


class _FakeOptimizer:
    def __init__(self, params: Iterable[nn.Parameter], **options: object) -> None:
        assert options
        self.param_groups = [{'params': tuple(params)}]
        self.state: dict[object, object] = {}

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        assert set_to_none


class _Logits(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([.125], dtype=torch.float32))

    def forward(self, inputs: Tensor) -> Tensor:
        return torch.zeros((len(inputs), 1), dtype=torch.float32) + self.bias


def _engine(monkeypatch: pytest.MonkeyPatch, slot: str = 'baseline'
            ) -> tuple[runtime.StudentEngine, dict[str, object]]:
    monkeypatch.setattr(torch.optim, 'RMSprop', _FakeOptimizer)
    arm: dict[str, object] = {}
    return runtime.make_engine(torch.device('cpu'), slot, arm), arm


def test_runtime_reuses_previous_source_and_runtime_bindings() -> None:
    assert runtime.load_sources is pair_runtime.load_sources
    assert runtime.configure is pair_runtime.configure
    assert runtime.device is pair_runtime.device


def test_make_engine_builds_the_frozen_128_bit_student_and_strict_restore(
        monkeypatch: pytest.MonkeyPatch) -> None:
    engine, arm = _engine(monkeypatch)

    assert isinstance(engine, runtime.StudentEngine)
    assert arm == {
        'parameters': config.PARAMETERS,
        'checkpoint_identity': f'{config.METHOD}/baseline/e{config.EPOCHS}',
        'input_bits': config.INPUT_BITS,
    }
    assert config.PARAMETERS == 33_153
    assert engine._width == 128
    assert sum(parameter.numel() for parameter in engine._model.parameters()) == 33_153
    inputs = np.zeros((2, config.INPUT_BITS), dtype=np.float32)
    with pytest.raises(ValueError, match='strict checkpoint restore'):
        engine.predict(inputs)
    engine._model = _Logits()
    raw = engine.dump()
    engine.restore(raw)
    logits = engine.predict(inputs)
    assert logits.dtype == np.float32 and logits.shape == (2, 1)
    with pytest.raises(ValueError, match='invalid.*slot'):
        runtime.make_engine(torch.device('cpu'), 'assisted', {})


@pytest.mark.parametrize('fault', ['dtype', 'shape', 'nonfinite', 'low', 'high'])
def test_soft_forward_rejects_invalid_targets_and_accepts_valid_probabilities(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    engine, _ = _engine(monkeypatch, 'distilled')
    engine._model = _Logits()
    inputs = np.zeros((2, config.INPUT_BITS), dtype=np.float32)
    if fault == 'dtype':
        bad = np.full((2, 1), .5, dtype=np.float64)
    elif fault == 'shape':
        bad = np.full((2, 2), .5, dtype=np.float32)
    else:
        bad = np.full((2, 1), {'nonfinite': np.nan, 'low': -.1, 'high': 1.1}[fault],
                      dtype=np.float32)
    with pytest.raises(ValueError, match='soft training targets'):
        engine.train_forward_soft(inputs)(cast(training.Floats, bad))

    backwards: list[Tensor] = []
    monkeypatch.setattr(torch.Tensor, 'backward',
                        lambda self, *args, **kwargs: backwards.append(self))
    valid = np.full((2, 1), .5, dtype=np.float32)
    loss = engine.train_forward_soft(inputs)(valid)
    assert np.isfinite(loss) and loss >= 0
    assert len(backwards) == 1
    with pytest.raises(ValueError, match='FP32 plaintext'):
        engine.train_forward_soft(np.zeros((2, config.INPUT_BITS + 1), dtype=np.float32))
