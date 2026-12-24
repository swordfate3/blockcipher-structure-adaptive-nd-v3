"""Artificial control-flow tests only: no real tensors, NN, Adam or CUDA work."""
from __future__ import annotations

import inspect
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import cast

import pytest
import torch

from cipher_lab.evaluation.metrics import Model
from cipher_lab.execution import Meter, Stopped
from cipher_lab.training import steps


@dataclass
class Truth:
    value: bool

    def all(self) -> Truth:
        return self

    def __bool__(self) -> bool:
        return self.value

    def __or__(self, other: Truth) -> Truth:
        return Truth(self.value or other.value)


@dataclass(eq=False)
class FakeTensor:
    device: torch.device = field(default_factory=lambda: torch.device('cpu'))
    dtype: torch.dtype = torch.float32
    shape: tuple[int, ...] = (2, 1)
    finite: bool = True
    binary: bool = True
    owner: Rig | None = None

    def __len__(self) -> int:
        return self.shape[0]

    def __eq__(self, other: object) -> Truth:  # type: ignore[override]
        assert other in (0, 1)
        return Truth(self.binary)

    def backward(self) -> None:
        assert self.owner is not None
        self.owner.event('backward')

    def detach(self) -> FakeTensor:
        assert self.owner is not None
        self.owner.event('detach')
        return self

    def __float__(self) -> float:
        assert self.owner is not None
        self.owner.event('scalar')
        return .625


class FakeModel:
    def __init__(self, rig: Rig) -> None:
        self.rig = rig
        self.weights = [FakeTensor(device=rig.inputs.device)]
        self.fixed = [FakeTensor(device=rig.inputs.device, dtype=torch.bool)]

    def parameters(self) -> Iterator[FakeTensor]:
        return iter(self.weights)

    def buffers(self) -> Iterator[FakeTensor]:
        return iter(self.fixed)

    def train(self) -> None:
        self.rig.event('train')

    def __call__(self, inputs: FakeTensor, public: FakeTensor | None = None,
                 *, rounds: int | None = None) -> FakeTensor:
        assert inputs is self.rig.inputs
        self.rig.public = public
        self.rig.rounds = rounds
        self.rig.event('forward')
        return self.rig.logits


class FakeOptimizer:
    def __init__(self, rig: Rig) -> None:
        self.rig = rig

    def zero_grad(self, *, set_to_none: bool) -> None:
        assert set_to_none is True
        self.rig.event('zero')

    def step(self) -> None:
        self.rig.event('step')


class FakeMeter:
    def __init__(self, rig: Rig) -> None:
        self.rig = rig
        self.attempted: dict[str, int] = {}
        self.completed: dict[str, int] = {}

    def reserve(self, kind: str, amount: int) -> None:
        self.rig.event(f'reserve:{kind}')
        self.attempted[kind] = self.attempted.get(kind, 0) + amount

    def complete(self, kind: str, amount: int) -> None:
        self.rig.event(f'complete:{kind}')
        assert self.completed.get(kind, 0) + amount <= self.attempted[kind]
        self.completed[kind] = self.completed.get(kind, 0) + amount

    def check(self) -> None:
        self.rig.event('check')


@dataclass
class Task:
    cipher: str = 'SIMON'
    rounds: int = 3


class Rig:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, device: str = 'cpu') -> None:
        self.events: list[str] = []
        self.failures: dict[str, Exception] = {}
        self.inputs = FakeTensor(device=torch.device(device), shape=(2, 2, 4, 32))
        self.labels = FakeTensor(device=self.inputs.device)
        self.logits = FakeTensor(device=self.inputs.device)
        self.loss = FakeTensor(device=self.inputs.device, shape=(), owner=self)
        self.model = FakeModel(self)
        self.optimizer = FakeOptimizer(self)
        self.meter = FakeMeter(self)
        self.public: FakeTensor | None = None
        self.rounds: int | None = None
        self.syncs = 0
        monkeypatch.setattr(torch, 'isfinite', lambda tensor: Truth(tensor.finite))
        monkeypatch.setattr(torch.nn.functional, 'binary_cross_entropy_with_logits', self.bce)
        monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', self.clip)
        monkeypatch.setattr(torch.cuda, 'synchronize', self.synchronize)
        # Any attempt to choose a fallback/current device is forbidden, even on CPU.
        for name in ('is_available', 'current_device', 'device_count', 'init', '_lazy_init'):
            monkeypatch.setattr(torch.cuda, name, self.forbidden)
        monkeypatch.setattr(torch, 'tensor', self.tensor)

    @staticmethod
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('unexpected CUDA API or device fallback')

    def event(self, name: str) -> None:
        self.events.append(name)
        if name in self.failures:
            raise self.failures[name]

    def bce(self, logits: FakeTensor, labels: FakeTensor) -> FakeTensor:
        assert logits is self.logits and labels is self.labels
        self.event('bce')
        return self.loss

    def clip(self, parameters: Iterator[FakeTensor], max_norm: float,
             *, error_if_nonfinite: bool) -> None:
        assert list(parameters) == self.model.weights
        assert max_norm == 1. and error_if_nonfinite is True
        self.event('clip')

    def synchronize(self, device: torch.device | str | None = None) -> None:
        assert device == self.inputs.device
        self.syncs += 1
        self.event(f'sync:{self.syncs}')

    def tensor(self, values: object, *, dtype: torch.dtype,
               device: torch.device | str = 'cpu') -> FakeTensor:
        assert values == [0.] * 13
        self.event('public')
        return FakeTensor(device=torch.device(device), dtype=dtype, shape=(13,))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs is cast(torch.Tensor, self.inputs)
        self.event('custom-forward')
        return cast(torch.Tensor, self.logits)

    def run(self, *, device: str | torch.device | None = None,
            forward: bool = False) -> float:
        args = (cast(Model, self.model), cast(torch.Tensor, self.inputs),
                cast(torch.Tensor, self.labels), Task(),
                cast(torch.optim.Optimizer, self.optimizer), cast(Meter, self.meter))
        if device is None:
            return steps.train_step(*args, forward=self.forward if forward else None)
        return steps.train_step(*args, forward=self.forward if forward else None, device=device)


def test_signature_preserves_positions_and_forward() -> None:
    params = inspect.signature(steps.train_step).parameters
    assert list(params) == ['model', 'inputs', 'labels', 'public_context', 'optimizer',
                            'meter', 'forward', 'device']
    assert all(params[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
               for name in list(params)[:6])
    assert params['forward'].kind is inspect.Parameter.KEYWORD_ONLY
    assert params['forward'].default is None
    assert params['device'].kind is inspect.Parameter.KEYWORD_ONLY
    assert params['device'].default == 'cpu'


@pytest.mark.parametrize('forward', [False, True])
@pytest.mark.parametrize('device', [None, 'cpu', torch.device('cpu')])
def test_cpu_exact_order_without_cuda(monkeypatch: pytest.MonkeyPatch,
                                      device: str | torch.device | None, forward: bool) -> None:
    rig = Rig(monkeypatch)
    assert rig.run(device=device, forward=forward) == .625
    assert rig.events == [
        'reserve:optimizer_updates', 'train', 'zero', 'reserve:forward_rows',
        'custom-forward' if forward else 'forward', 'complete:forward_rows',
        'bce', 'backward', 'clip', 'check', 'step', 'complete:optimizer_updates',
        'detach', 'scalar',
    ]
    assert rig.meter.attempted == rig.meter.completed == {
        'optimizer_updates': 1, 'forward_rows': 2}


@pytest.mark.parametrize('device', ['cuda', 'cuda:2', torch.device('cuda:2')])
@pytest.mark.parametrize('forward', [False, True])
def test_cuda_sync_order_and_exact_device(monkeypatch: pytest.MonkeyPatch,
                                          device: str | torch.device, forward: bool) -> None:
    rig = Rig(monkeypatch, 'cuda:2')
    assert rig.run(device=device, forward=forward) == .625
    assert rig.events == [
        'reserve:optimizer_updates', 'train', 'zero', 'reserve:forward_rows',
        'custom-forward' if forward else 'forward', 'sync:1', 'complete:forward_rows',
        'bce', 'backward', 'clip', 'check', 'step', 'sync:2',
        'complete:optimizer_updates', 'detach', 'scalar',
    ]
    assert rig.meter.attempted == rig.meter.completed == {
        'optimizer_updates': 1, 'forward_rows': 2}


@pytest.mark.parametrize('device', [None, 'cpu', 'cuda:2'])
def test_shared_public_branch_preserved(monkeypatch: pytest.MonkeyPatch,
                                       device: str | None) -> None:
    rig = Rig(monkeypatch, 'cuda:2' if device == 'cuda:2' else 'cpu')
    monkeypatch.setattr(steps, 'SharedM', FakeModel)
    monkeypatch.setattr(steps, 'public_features', lambda cipher: [0.] * 13)
    assert rig.run(device=device) == .625
    assert rig.public is not None
    assert rig.public.device == rig.inputs.device and rig.public.dtype == torch.float32
    assert rig.rounds == 3
    assert rig.events.index('public') < rig.events.index('forward')


@pytest.mark.parametrize('bad', ['input-device', 'label-device', 'model-device', 'mixed-model',
                                'buffer-device', 'input-dtype', 'label-dtype', 'model-dtype',
                                'label-shape', 'empty', 'nonfinite', 'input-bits', 'label-bits'])
@pytest.mark.parametrize('device', ['cpu', 'cuda:2'])
def test_reject_before_work_without_refund(monkeypatch: pytest.MonkeyPatch,
                                          device: str, bad: str) -> None:
    rig = Rig(monkeypatch, device)
    other = torch.device('cpu' if device != 'cpu' else 'cuda:2')
    if bad == 'input-device':
        rig.inputs.device = other
    elif bad == 'label-device':
        rig.labels.device = other
    elif bad == 'model-device':
        rig.model.weights[0].device = other
    elif bad == 'mixed-model':
        rig.model.weights.append(FakeTensor(device=other))
    elif bad == 'buffer-device':
        rig.model.fixed[0].device = other
    elif bad == 'input-dtype':
        rig.inputs.dtype = torch.float64
    elif bad == 'label-dtype':
        rig.labels.dtype = torch.float64
    elif bad == 'model-dtype':
        rig.model.weights[0].dtype = torch.float64
    elif bad == 'label-shape':
        rig.labels.shape = (2,)
    elif bad == 'empty':
        rig.inputs.shape = (0, 2, 4, 32)
        rig.labels.shape = (0, 1)
    elif bad == 'nonfinite':
        rig.inputs.finite = False
    elif bad == 'input-bits':
        rig.inputs.binary = False
    else:
        rig.labels.binary = False
    with pytest.raises(ValueError, match='^TRAIN_STEP_FAILED$'):
        rig.run(device=device)
    assert rig.events == ['reserve:optimizer_updates']
    assert rig.meter.attempted == {'optimizer_updates': 1}
    assert rig.meter.completed == {}


@pytest.mark.parametrize('dtype', [torch.float16, torch.float64, torch.complex64,
                                  torch.complex128])
@pytest.mark.parametrize('device', ['cpu', 'cuda:2'])
def test_reject_non_fp32_or_complex_buffer(monkeypatch: pytest.MonkeyPatch,
                                           device: str, dtype: torch.dtype) -> None:
    rig = Rig(monkeypatch, device)
    rig.model.fixed[0].dtype = dtype
    with pytest.raises(ValueError, match='^TRAIN_STEP_FAILED$'):
        rig.run(device=device)
    assert rig.events == ['reserve:optimizer_updates']
    assert rig.meter.attempted == {'optimizer_updates': 1}
    assert rig.meter.completed == {}


@pytest.mark.parametrize('dtype', [torch.int32, torch.int64, torch.bool, torch.float32])
@pytest.mark.parametrize('device', ['cpu', 'cuda:2'])
def test_accept_integer_bool_or_fp32_buffer(monkeypatch: pytest.MonkeyPatch,
                                           device: str, dtype: torch.dtype) -> None:
    rig = Rig(monkeypatch, device)
    rig.model.fixed[0].dtype = dtype
    assert rig.run(device=device) == .625
    assert rig.meter.attempted == rig.meter.completed == {
        'optimizer_updates': 1, 'forward_rows': 2}
    assert rig.syncs == (2 if device == 'cuda:2' else 0)


@pytest.mark.parametrize(('actual', 'requested'), [('cpu', 'cuda'), ('cuda:2', 'cuda:1'),
                                                  ('cuda:2', None), ('cpu', 'mps'),
                                                  ('cpu', 'invalid-device')])
def test_no_implicit_move_or_fallback(monkeypatch: pytest.MonkeyPatch,
                                     actual: str, requested: str | None) -> None:
    rig = Rig(monkeypatch, actual)
    with pytest.raises(ValueError, match='^TRAIN_STEP_FAILED$'):
        rig.run(device=requested)
    assert rig.events == ['reserve:optimizer_updates']
    assert rig.meter.attempted == {'optimizer_updates': 1}
    assert rig.meter.completed == {}


@pytest.mark.parametrize(('failure', 'forward_done'), [
    ('forward', False), ('sync:1', False), ('backward', True), ('clip', True),
    ('step', True), ('sync:2', True),
])
def test_cuda_failures_never_falsely_complete(monkeypatch: pytest.MonkeyPatch,
                                             failure: str, forward_done: bool) -> None:
    rig = Rig(monkeypatch, 'cuda:2')
    rig.failures[failure] = RuntimeError('PRIVATE')
    with pytest.raises(ValueError, match='^TRAIN_STEP_FAILED$'):
        rig.run(device='cuda:2')
    assert rig.meter.attempted == {'optimizer_updates': 1, 'forward_rows': 2}
    assert rig.meter.completed == ({'forward_rows': 2} if forward_done else {})
    assert 'complete:optimizer_updates' not in rig.events
    assert 'detach' not in rig.events


@pytest.mark.parametrize('bad', ['shape', 'finite', 'loss'])
def test_output_and_loss_validation_keeps_reservations(monkeypatch: pytest.MonkeyPatch,
                                                       bad: str) -> None:
    rig = Rig(monkeypatch, 'cuda:2')
    if bad == 'shape':
        rig.logits.shape = (2,)
    elif bad == 'finite':
        rig.logits.finite = False
    else:
        rig.loss.finite = False
    with pytest.raises(ValueError, match='^TRAIN_STEP_FAILED$'):
        rig.run(device='cuda:2')
    assert rig.meter.attempted == {'optimizer_updates': 1, 'forward_rows': 2}
    assert rig.meter.completed == ({'forward_rows': 2} if bad == 'loss' else {})
    assert 'step' not in rig.events


@pytest.mark.parametrize('device', ['cpu', 'cuda:2'])
@pytest.mark.parametrize('failure', ['detach', 'scalar'])
@pytest.mark.parametrize('stopped', [False, True])
def test_completed_update_survives_later_extraction_failure(monkeypatch: pytest.MonkeyPatch,
                                                            device: str, failure: str,
                                                            stopped: bool) -> None:
    rig = Rig(monkeypatch, device)
    error = Stopped('WALL_LIMIT') if stopped else RuntimeError('PRIVATE')
    rig.failures[failure] = error
    with pytest.raises(Stopped if stopped else ValueError) as caught:
        rig.run(device=device)
    if stopped:
        assert caught.value is error
    else:
        assert str(caught.value) == 'TRAIN_STEP_FAILED'
    assert rig.meter.completed == rig.meter.attempted == {
        'optimizer_updates': 1, 'forward_rows': 2}
    assert rig.events.index('complete:optimizer_updates') < rig.events.index(failure)


@pytest.mark.parametrize('failure', ['reserve:optimizer_updates', 'reserve:forward_rows',
                                    'forward', 'sync:1', 'check', 'sync:2'])
def test_stopped_is_never_swallowed(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    rig = Rig(monkeypatch, 'cuda:2')
    error = Stopped('WALL_LIMIT')
    rig.failures[failure] = error
    with pytest.raises(Stopped) as caught:
        rig.run(device='cuda:2')
    assert caught.value is error
    assert rig.meter.attempted == (
        {} if failure == 'reserve:optimizer_updates' else
        {'optimizer_updates': 1} if failure == 'reserve:forward_rows' else
        {'optimizer_updates': 1, 'forward_rows': 2})
    assert rig.meter.completed == ({'forward_rows': 2} if failure in ('check', 'sync:2') else {})
    assert 'complete:optimizer_updates' not in rig.events
