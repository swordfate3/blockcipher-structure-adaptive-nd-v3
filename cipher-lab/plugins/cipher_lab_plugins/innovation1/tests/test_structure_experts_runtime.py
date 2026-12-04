"""Inert lifecycle/codec and hand-written policy inputs: zero scientific work."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch
from cipher_lab_plugins.innovation1.checkpoint import encode
from cipher_lab_plugins.innovation1.four_single.config import SLOT
from cipher_lab_plugins.innovation1.four_single.speck_runtime import _live_binding
from cipher_lab_plugins.innovation1.structure_experts.config import EXPERIMENT, EXPERTS, SLOTS
from torch import nn

from cipher_lab.representations.tasks import public_features

SOURCE = {'fixture/experts.py': '1' * 64}
TASK_NAMES = ('SPECK', 'SIMON', 'PRESENT')
COSTS = [[.2, .6, .8], [.7, .3, .9], [.8, .5, .4]]


class Inert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((2, 2)))
        self.bn = nn.BatchNorm1d(2)

    def forward(self, bits: torch.Tensor, card: torch.Tensor) -> torch.Tensor:
        raise AssertionError('bind explicit fake expert forward')


class InertRouter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((2, 2)))
        self.cards: list[torch.Tensor] = []
        self.outputs = ([2., 2., 1.], [0., 3., 1.], [1., 0., 4.])
        self.fail_at: int | None = None

    def forward(self, card: torch.Tensor) -> torch.Tensor:
        assert card.shape == (13,) and card.dtype == torch.float32
        assert not card.requires_grad
        index = len(self.cards)
        self.cards.append(card.detach().clone())
        if self.fail_at == index:
            raise ValueError('fake forward failure')
        return torch.tensor(self.outputs[index % 3], dtype=torch.float32)


class EmptyAdam:
    """No real constructor, step, zero_grad, or numerical optimization exists."""
    def __init__(self, parameters: Any, **kwargs: Any) -> None:
        self.defaults = kwargs
        self.param_groups = [dict(kwargs, params=list(parameters))]
        self.state: dict[Any, Any] = {}


def pools() -> dict[str, Any]:
    """Actual Task2 evidence schema, without opening any source pool."""
    result = {}
    for i, pin in enumerate(EXPERIMENT.sources):
        row = {split: dict(origin='reused', ref=f'dataset/{split}-{pin.cipher}.npz',
            **asdict(file), digest=digest, groups=groups, namespace=pin.namespace,
            source_record=dict(root=pin.root, run_id=pin.run_id, record=asdict(pin.record),
                               record_ref=f'data/{pin.run_id}/run.json'))
            for split, file, digest, groups in (
                ('train', pin.train, pin.train_digest, 9_000_000),
                ('dev', pin.dev, pin.dev_digest, 1_000_000))}
        for j, (name, groups) in enumerate((('fit', 8_000_000), ('calibration', 1_000_000))):
            row[name] = dict(view=name, groups=groups, class_groups=groups // 2,
                namespace=pin.namespace, source_digest=pin.train_digest,
                digest=f'{i * 2 + j + 2:x}' * 64, row_index_encoding='uint64-big-endian',
                row_index_sha256=f'{i * 2 + j + 8:x}' * 64,
                order='class0-class1-interleaved-original-within-class')
        result[pin.cipher] = row
    return result


def expert_runtime(monkeypatch: pytest.MonkeyPatch, expert: str = 'W', *,
                   construction: dict[str, Any] | None = None) -> tuple[Any, Inert, list[str]]:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module

    model, events = Inert(), []

    def build(view: Any, name: str) -> nn.Module:
        assert view.expert == name == expert and view.tasks == EXPERIMENT.tasks
        events.append('build')
        return model

    def move(*args: Any, **kwargs: Any) -> nn.Module:
        events.append('move')
        return model

    monkeypatch.setattr(module, 'build_expert', build)
    monkeypatch.setattr(model, 'to', move)
    monkeypatch.setattr(torch.optim, 'Adam', EmptyAdam)
    live = module.ExpertRuntime(EXPERIMENT, expert, lambda: None, construction=construction)
    live.device = torch.device('cpu')
    return live, model, events


def router_runtime(monkeypatch: pytest.MonkeyPatch, *,
                   construction: dict[str, Any] | None = None, recipe: Any = EXPERIMENT,
                   check: Callable[[], None] = lambda: None) -> tuple[Any, InertRouter]:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module

    model = InertRouter()
    monkeypatch.setattr(module, 'build_router', lambda recipe: model)
    monkeypatch.setattr(model, 'to', lambda *args, **kwargs: model)
    monkeypatch.setattr(torch.optim, 'Adam', EmptyAdam)
    live = module.RouterRuntime(recipe, check, construction=construction)
    live.device = torch.device('cpu')
    return live, model


@pytest.fixture(autouse=True)
def cpu_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep construction/inference transport inert; preserve the default science poison."""
    from cipher_lab_plugins.innovation1.models import TorchRuntime

    original = TorchRuntime.__init__

    def transport(self: Any, recipe: Any, device: str, *, inference_only: bool) -> None:
        assert device == 'cuda:0' and inference_only
        original(self, recipe, device, inference_only=inference_only)
        self.device = torch.device('cpu')

    monkeypatch.setattr(TorchRuntime, '__init__', transport)
    # Router's standalone transport is patched at the tensor factory, not CUDA guards.
    original_tensor = torch.tensor

    def tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        if str(kwargs.get('device')) == 'cuda:0':
            kwargs['device'] = 'cpu'
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', tensor)


def test_four_once_constructions_and_exact_fresh_adam_coverage(
        monkeypatch: pytest.MonkeyPatch) -> None:
    constructions = []
    for expert, slot in zip(EXPERTS, SLOTS[:3], strict=True):
        counts = dict(model=dict(attempted=0, completed=0),
                      optimizer=dict(attempted=0, completed=0))
        live, model, events = expert_runtime(monkeypatch, expert, construction=counts)
        constructions.append(counts)
        assert events == ['build', 'move'] and live.external_slot == slot
        assert set(live.models) == set(live.optimizers) == {SLOT}
        assert live.contract.tasks == EXPERIMENT.tasks
        evidence = live.optimizer_evidence()
        assert evidence['parameter_names'] == list(dict(model.named_parameters()))
        assert evidence['initial_state_entries'] == evidence['initial_step'] == 0
        assert evidence['defaults'] == dict(lr=.001, betas=[.9, .999], eps=1e-8,
                                             weight_decay=0., amsgrad=False)
        evidence['parameter_names'].clear()
        assert live.optimizer_evidence()['parameter_names']
        assert live.observation()['expert'] == expert
    counts = dict(model=dict(attempted=0, completed=0), optimizer=dict(attempted=0, completed=0))
    router, _ = router_runtime(monkeypatch, construction=counts)
    constructions.append(counts)
    assert router.optimizer_evidence()['defaults'] == dict(lr=.01, betas=[.9, .999],
        eps=1e-8, weight_decay=0., amsgrad=False)
    assert constructions == [dict(model=dict(attempted=1, completed=1),
                                 optimizer=dict(attempted=1, completed=1))] * 4


@pytest.mark.parametrize('kind', ['expert', 'router'])
@pytest.mark.parametrize('fault', ['missing-parameter', 'duplicate-parameter', 'nonempty-state'])
def test_bad_optimizer_coverage_or_freshness_is_rejected(
        monkeypatch: pytest.MonkeyPatch, kind: str, fault: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module

    model = Inert() if kind == 'expert' else InertRouter()
    monkeypatch.setattr(module, 'build_expert', lambda *args: model)
    monkeypatch.setattr(module, 'build_router', lambda *args: model)
    monkeypatch.setattr(model, 'to', lambda *args, **kwargs: model)

    class BadAdam(EmptyAdam):
        def __init__(self, parameters: Any, **kwargs: Any) -> None:
            super().__init__(parameters, **kwargs)
            group = self.param_groups[0]['params']
            if fault == 'missing-parameter':
                group.pop()
            elif fault == 'duplicate-parameter':
                group.append(group[0])
            else:
                self.state[group[0]] = {'step': torch.tensor(1.)}

    monkeypatch.setattr(torch.optim, 'Adam', BadAdam)
    with pytest.raises(ValueError, match='OPTIMIZER'):
        if kind == 'expert':
            module.ExpertRuntime(EXPERIMENT, 'W', lambda: None)
        else:
            module.RouterRuntime(EXPERIMENT, lambda: None)


@pytest.mark.parametrize('kind', ['expert', 'router'])
@pytest.mark.parametrize('phase', ['model', 'optimizer'])
def test_failed_construction_keeps_attempted_not_completed(
        monkeypatch: pytest.MonkeyPatch, kind: str, phase: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module

    model = Inert()

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise ValueError('fake construction failure')

    monkeypatch.setattr(module, 'build_expert', fail if phase == 'model' else lambda *args: model)
    monkeypatch.setattr(module, 'build_router', fail if phase == 'model' else lambda *args: model)
    monkeypatch.setattr(model, 'to', lambda *args, **kwargs: model)
    monkeypatch.setattr(torch.optim, 'Adam', fail)
    counts = dict(model=dict(attempted=0, completed=0), optimizer=dict(attempted=0, completed=0))
    with pytest.raises(ValueError, match='fake construction'):
        if kind == 'expert':
            module.ExpertRuntime(EXPERIMENT, 'W', lambda: None, construction=counts)
        else:
            module.RouterRuntime(EXPERIMENT, lambda: None, construction=counts)
    assert counts == dict(model=dict(attempted=1, completed=int(phase == 'optimizer')),
                          optimizer=dict(attempted=int(phase == 'optimizer'), completed=0))
    with pytest.raises(ValueError, match='CONSTRUCTION_REUSED'):
        module.ExpertRuntime(EXPERIMENT, 'W', lambda: None, construction=counts)


def test_builders_reject_non_fp32_before_any_core_constructor(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module
    from cipher_lab_plugins.innovation1.structure_experts.config import fit_recipe

    def forbidden() -> nn.Module:
        pytest.fail('non-FP32 build entered a model constructor')

    for name in ('WordExpert', 'RotationExpert', 'NibbleExpert', 'StructureRouter'):
        monkeypatch.setattr(module, name, forbidden)
    before = torch.get_rng_state().clone()
    try:
        torch.set_default_dtype(torch.float64)
        with pytest.raises(ValueError, match='FP32'):
            module.build_expert(fit_recipe(EXPERIMENT, 'W'), 'W')
        with pytest.raises(ValueError, match='FP32'):
            module.build_router(EXPERIMENT)
    finally:
        torch.set_default_dtype(torch.float32)
    assert torch.equal(before, torch.get_rng_state())


def test_live_reload_copies_all_bn_without_replacing_or_rewinding_optimizer(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, events = expert_runtime(monkeypatch, 'R')
    identity = live.checkpoint_identity(SOURCE, pools(), epoch=2, score=.5)
    assert identity['expert'] == 'R' and identity['slot'] == 'R-best'
    assert identity['tasks'] == [asdict(t) for t in EXPERIMENT.tasks]
    assert set(identity['pools']) == set(TASK_NAMES)
    with torch.no_grad():
        model.get_buffer('bn.running_mean').fill_(.25)
        model.get_buffer('bn.running_var').fill_(1.75)
        model.get_buffer('bn.num_batches_tracked').fill_(4)
    raw = live.checkpoint(SLOT, identity)
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = live.optimizers[SLOT]
    parameter = next(model.parameters())
    optimizer.state[parameter] = dict(step=torch.tensor(17.),
                                      exp_avg=torch.full_like(parameter, .3))
    optimizer.param_groups[0]['lr'] = .0002
    before_binding = _live_binding(model, optimizer)
    with torch.no_grad():
        for tensor in model.state_dict().values():
            tensor.zero_()
    proof = live.reload_live(raw, identity)
    assert _live_binding(model, optimizer) == before_binding
    assert events == ['build', 'move'] and live.models[SLOT] is model
    assert all(torch.equal(model.state_dict()[k], t) for k, t in expected.items())
    assert proof['checkpoint_slot'] == 'R-best' and proof['optimizer_rewound'] is False
    assert proof['optimizer_signature_before'] == proof['optimizer_signature_after']
    assert not model.training and not model.bn.training
    frozen = live.freeze()
    assert frozen['identity'] == identity
    assert frozen['checkpoint_sha256'] == proof['checkpoint_sha256']
    assert len(frozen['state_sha256']) == 64
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert live.freeze() == frozen
    live.assert_frozen()  # No forward is available on this model.
    with pytest.raises(ValueError):
        live.reload_live(raw, identity)
    with pytest.raises(ValueError):
        live.restore(SLOT, raw, identity)


@pytest.mark.parametrize('fault', ['missing', 'extra', 'dtype', 'shape', 'nan', 'infinity',
    'bn-counter-dtype', 'expert', 'slot', 'spec', 'source', 'pools', 'tasks', 'epoch', 'score'])
def test_strict_expert_codec_rejects_before_any_state_or_optimizer_mutation(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    live, model, _ = expert_runtime(monkeypatch)
    metadata = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    if fault == 'missing':
        state.pop('bn.running_mean')
    elif fault == 'extra':
        state['unexpected'] = torch.zeros(1)
    elif fault == 'dtype':
        state['bn.running_var'] = state['bn.running_var'].double()
    elif fault == 'shape':
        state['bn.running_mean'] = torch.zeros((1, 2))
    elif fault in ('nan', 'infinity'):
        state['bn.running_mean'].fill_(float('nan' if fault == 'nan' else 'inf'))
    elif fault == 'bn-counter-dtype':
        state['bn.num_batches_tracked'] = torch.zeros((), dtype=torch.float32)
    else:
        metadata[fault] = {'different': True} if fault in ('spec', 'source', 'pools') else 'bad'
    before = {k: v.clone() for k, v in model.state_dict().items()}
    binding = _live_binding(model, live.optimizers[SLOT])
    with pytest.raises(ValueError):
        live.reload_live(encode(metadata, state), metadata)
    assert all(torch.equal(model.state_dict()[k], t) for k, t in before.items())
    assert _live_binding(model, live.optimizers[SLOT]) == binding
    with pytest.raises(ValueError):
        live.freeze()


@pytest.mark.parametrize('fault', ['source', 'train-pin', 'dev-namespace', 'view-digest',
    'view-count', 'view-source', 'view-row-sha', 'view-missing', 'view-extra', 'task-missing'])
def test_binding_validates_all_three_sources_and_both_views(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    live, _, _ = expert_runtime(monkeypatch)
    source, evidence = dict(SOURCE), pools()
    if fault == 'source':
        source['fixture/experts.py'] = 'not-a-sha'
    elif fault == 'train-pin':
        evidence['SIMON']['train']['sha256'] = '0' * 64
    elif fault == 'dev-namespace':
        evidence['PRESENT']['dev']['namespace'] = EXPERIMENT.namespace
    elif fault == 'view-digest':
        evidence['SIMON']['fit']['digest'] = 'wrong'
    elif fault == 'view-count':
        evidence['PRESENT']['calibration']['groups'] += 2
    elif fault == 'view-source':
        evidence['SIMON']['fit']['source_digest'] = '0' * 64
    elif fault == 'view-row-sha':
        evidence['PRESENT']['fit']['row_index_sha256'] = False
    elif fault == 'view-missing':
        evidence['PRESENT'].pop('calibration')
    elif fault == 'view-extra':
        evidence['PRESENT']['fit']['key'] = 'no'
    else:
        evidence.pop('PRESENT')
    with pytest.raises(ValueError):
        live.checkpoint_identity(source, evidence, epoch=1, score=.6)


def test_binding_is_immutable_and_no_freeze_of_unloaded_or_modified_weights(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, _ = expert_runtime(monkeypatch)
    with pytest.raises(ValueError):
        live.freeze()
    meta = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    changed = pools()
    changed['SIMON']['calibration']['digest'] = 'f' * 64
    with pytest.raises(ValueError):
        live.checkpoint_identity(SOURCE, changed, epoch=2, score=.5)
    live.reload_live(live.checkpoint(SLOT, meta), meta)
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(ValueError):
        live.freeze()


@pytest.mark.parametrize('fault', ['bn-mean', 'bn-var', 'bn-count', 'weight', 'requires-grad',
                                  'gradient', 'train', 'nested-train'])
def test_assert_frozen_checks_bytes_flags_gradients_and_every_module_mode_without_forward(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    live, model, _ = expert_runtime(monkeypatch)
    meta = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    live.reload_live(live.checkpoint(SLOT, meta), meta)
    live.freeze()
    with torch.no_grad():
        if fault == 'bn-mean':
            model.get_buffer('bn.running_mean').add_(1)
        elif fault == 'bn-var':
            model.get_buffer('bn.running_var').add_(1)
        elif fault == 'bn-count':
            model.get_buffer('bn.num_batches_tracked').add_(1)
        elif fault == 'weight':
            model.weight.add_(1)
        elif fault == 'requires-grad':
            model.weight.requires_grad_(True)
        elif fault == 'gradient':
            model.weight.grad = torch.zeros_like(model.weight)
        elif fault == 'train':
            model.train()
        else:
            model.bn.train()
    with pytest.raises(ValueError, match='FROZEN'):
        live.assert_frozen()


def test_shared_prepare_update_predict_delegation_and_frozen_update_never_enters_train(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.models import TorchRuntime

    live, model, _ = expert_runtime(monkeypatch)
    calls = []

    def update(self: Any, *args: Any) -> float:
        calls.append(args)
        return .4

    monkeypatch.setattr(TorchRuntime, 'update', update)
    resources = object()
    assert live.prepare.__func__ is TorchRuntime.prepare
    assert live.update(SLOT, EXPERIMENT.tasks[1], 'x', 'y', .001, resources) == .4
    assert len(calls) == 1
    cards = []

    def forward(bits: torch.Tensor, card: torch.Tensor) -> torch.Tensor:
        assert not model.training and not model.bn.training
        cards.append(card.clone())
        return torch.zeros((len(bits), 1))

    monkeypatch.setattr(model, 'forward', forward)
    for task in EXPERIMENT.tasks:
        predicted = live.predict(SLOT, task, torch.zeros((4, 1, 2, 64)))
        assert predicted.shape == (4, 1) and model.training
    assert all(torch.equal(card, torch.tensor(public_features(task.cipher)))
               for card, task in zip(cards, EXPERIMENT.tasks, strict=True))
    with pytest.raises(ValueError):
        live.predict('W-best', EXPERIMENT.tasks[0], torch.zeros((4, 1, 2, 64)))
    meta = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    live.reload_live(live.checkpoint(SLOT, meta), meta)
    live.freeze()
    with pytest.raises(ValueError, match='FROZEN'):
        live.update(SLOT, EXPERIMENT.tasks[0], 'x', 'y', .001, resources)
    assert len(calls) == 1
    live.predict(SLOT, EXPERIMENT.tasks[0], torch.zeros((4, 1, 2, 64)))
    assert not model.training and not model.bn.training
    live.assert_frozen()


class Counter:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, int]] = []

    def reserve(self, kind: str, n: int) -> None:
        assert kind == 'forward_rows'
        self.events.append(('reserve', kind, n))

    def complete(self, kind: str, n: int) -> None:
        assert kind == 'forward_rows'
        self.events.append(('complete', kind, n))

    def check(self) -> None:
        pass


def fake_updates(monkeypatch: pytest.MonkeyPatch, live: Any,
                 model: InertRouter) -> list[str]:
    """No Tensor.backward, actual Adam, optimizer.step or leaf layer is unpoisoned."""
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module

    events: list[str] = []

    class FakeLoss:
        shape: tuple[int, ...] = ()

        def backward(self) -> None:
            events.append('backward')
            for p in model.parameters():
                p.grad = torch.ones_like(p)

        def detach(self) -> torch.Tensor:
            return torch.tensor(.375)

    class UpdateDouble(EmptyAdam):
        def zero_grad(self, *, set_to_none: bool) -> None:
            assert set_to_none
            events.append('zero')
            for p in model.parameters():
                p.grad = None

        def step(self) -> None:
            assert all(p.grad is not None for p in model.parameters())
            events.append('step')

    def objective(scores: torch.Tensor, costs: torch.Tensor) -> Any:
        assert scores.shape == costs.shape == (3, 3) and not costs.requires_grad
        assert costs.dtype == torch.float64
        events.append('objective')
        return FakeLoss()

    def clip(parameters: Any, value: float, *, error_if_nonfinite: bool) -> None:
        assert list(parameters) == list(model.parameters())
        assert value == 1. and error_if_nonfinite
        events.append('clip')

    original_finite = torch.isfinite
    monkeypatch.setattr(torch, 'isfinite', lambda value: torch.tensor(True)
                        if isinstance(value, FakeLoss) else original_finite(value))
    monkeypatch.setattr(module, 'calibration_objective', objective)
    monkeypatch.setattr(nn.utils, 'clip_grad_norm_', clip)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: events.append('sync'))
    live.optimizer = UpdateDouble(model.parameters(), **live.optimizer.defaults)
    return events


def frozen_experts(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    proofs = {}
    for expert in EXPERTS:
        live, _, _ = expert_runtime(monkeypatch, expert)
        meta = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
        live.reload_live(live.checkpoint(SLOT, meta), meta)
        proofs[expert] = live.freeze()
    return proofs


def final_router(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, InertRouter, dict[str, Any], bytes]:
    proofs = frozen_experts(monkeypatch)
    live, model = router_runtime(monkeypatch)
    events = fake_updates(monkeypatch, live, model)
    resources = Counter()
    costs = torch.tensor(COSTS, dtype=torch.float64, requires_grad=True)
    for _ in range(200):
        assert live.update(costs, resources) == .375
    assert len(model.cards) == 600
    assert resources.events == [('reserve', 'forward_rows', 1),
                                ('complete', 'forward_rows', 1)] * 600
    assert events == ['zero', 'objective', 'backward', 'clip', 'step', 'sync', 'zero'] * 200
    assert costs.grad is None
    metadata = live.checkpoint_identity(SOURCE, pools(), proofs, COSTS, step=200)
    assert metadata['step'] == 200 and metadata['slot'] == 'router-final'
    assert metadata['experts'] == proofs
    assert metadata['calibration'] == COSTS  # Preserve owner's FP64 BCE, not rounded FP32.
    return live, model, metadata, live.checkpoint(metadata)


def test_router_fake_200_updates_final_strict_reload_and_three_cached_stable_choices(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, metadata, raw = final_router(monkeypatch)
    with torch.no_grad():
        model.weight.add_(2)
    live.optimizer.state[model.weight] = dict(step=torch.tensor(200.),
                                            exp_avg=torch.full_like(model.weight, .2))
    before = _live_binding(model, live.optimizer)
    proof = live.reload_live(raw, metadata)
    assert _live_binding(model, live.optimizer) == before
    assert torch.equal(model.weight, torch.zeros_like(model.weight))
    assert proof['step'] == 200 and proof['optimizer_rewound'] is False
    resources = Counter()
    choices = live.choices(resources)
    assert choices == {'SPECK': 0, 'SIMON': 1, 'PRESENT': 2}
    choices['SPECK'] = 2
    assert live.choices(resources) == {'SPECK': 0, 'SIMON': 1, 'PRESENT': 2}
    assert len(model.cards) == 603
    assert resources.events == [('reserve', 'forward_rows', 1),
                                ('complete', 'forward_rows', 1)] * 3
    assert not model.training
    for i, card in enumerate(model.cards):
        assert torch.equal(card, torch.tensor(public_features(TASK_NAMES[i % 3])))
    with pytest.raises(ValueError):
        live.update(torch.tensor(COSTS, dtype=torch.float64), resources)
    live.release()
    with pytest.raises(ValueError):
        live.choices(resources)


def test_router_no_early_checkpoint_choice_or_nonfinal_identity(
        monkeypatch: pytest.MonkeyPatch) -> None:
    proofs = frozen_experts(monkeypatch)
    live, model = router_runtime(monkeypatch)
    meta = live.checkpoint_identity(SOURCE, pools(), proofs, COSTS, step=200)
    for step in (0, 1, 199, 201, True):
        with pytest.raises(ValueError):
            live.checkpoint_identity(SOURCE, pools(), proofs, COSTS, step=step)
    with pytest.raises(ValueError):
        live.checkpoint(meta)
    with pytest.raises(ValueError):
        live.reload_live(encode(meta, model.state_dict()), meta)
    with pytest.raises(ValueError):
        live.choices(Counter())
    assert not model.cards


@pytest.mark.parametrize('fault', ['missing', 'extra', 'dtype', 'shape', 'nonfinite', 'source',
                                  'pools', 'experts', 'calibration', 'spec', 'slot', 'step'])
def test_router_strict_reload_rejects_without_mutation(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    live, model, meta, _ = final_router(monkeypatch)
    state = {k: t.clone() for k, t in model.state_dict().items()}
    if fault == 'missing':
        state.pop('weight')
    elif fault == 'extra':
        state['extra'] = torch.zeros(1)
    elif fault == 'dtype':
        state['weight'] = state['weight'].double()
    elif fault == 'shape':
        state['weight'] = torch.zeros(4)
    elif fault == 'nonfinite':
        state['weight'].fill_(float('nan'))
    else:
        meta[fault] = 'wrong'
    before = {k: t.clone() for k, t in model.state_dict().items()}
    binding = _live_binding(model, live.optimizer)
    with pytest.raises(ValueError):
        live.reload_live(encode(meta, state), meta)
    assert all(torch.equal(t, model.state_dict()[k]) for k, t in before.items())
    assert _live_binding(model, live.optimizer) == binding


@pytest.mark.parametrize('fault', ['missing-expert', 'unfrozen', 'wrong-source', 'wrong-pools',
                                  'wrong-spec', 'bad-state-digest', 'bad-checkpoint-digest'])
def test_router_identity_requires_exact_three_frozen_checkpoint_proofs(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    proofs = frozen_experts(monkeypatch)
    live, _ = router_runtime(monkeypatch)
    if fault == 'missing-expert':
        proofs.pop('S')
    elif fault == 'unfrozen':
        proofs['R']['requires_grad'] = True
    elif fault == 'wrong-source':
        proofs['R']['identity']['source'] = {'wrong.py': 'f' * 64}
    elif fault == 'wrong-pools':
        proofs['R']['identity']['pools']['SIMON']['fit']['digest'] = 'f' * 64
    elif fault == 'wrong-spec':
        proofs['R']['identity']['spec']['parameters'] = 1
    elif fault == 'bad-state-digest':
        proofs['R']['state_sha256'] = False
    else:
        proofs['S']['checkpoint_sha256'] = 'bad'
    with pytest.raises(ValueError):
        live.checkpoint_identity(SOURCE, pools(), proofs, COSTS, step=200)


def test_router_forward_failure_accounts_partial_and_finally_zeros_without_retry(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model = router_runtime(monkeypatch)
    events = fake_updates(monkeypatch, live, model)
    model.fail_at = 1
    resources = Counter()
    with pytest.raises(ValueError, match='fake forward'):
        live.update(torch.tensor(COSTS, dtype=torch.float64), resources)
    assert resources.events == [('reserve', 'forward_rows', 1), ('complete', 'forward_rows', 1),
                                ('reserve', 'forward_rows', 1)]
    assert events == ['zero', 'zero']
    assert all(p.grad is None for p in model.parameters())
    with pytest.raises(ValueError):
        live.update(torch.tensor(COSTS, dtype=torch.float64), resources)
    assert len(model.cards) == 2


def test_router_refuses_changing_calibration_without_extra_forward(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model = router_runtime(monkeypatch)
    fake_updates(monkeypatch, live, model)
    live.update(torch.tensor(COSTS, dtype=torch.float64), Counter())
    changed = torch.tensor(COSTS, dtype=torch.float64)
    changed[0, 0] = .1
    with pytest.raises(ValueError):
        live.update(changed, Counter())
    assert len(model.cards) == 3


def test_router_choice_partial_failure_cannot_be_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, metadata, raw = final_router(monkeypatch)
    live.reload_live(raw, metadata)
    model.fail_at = 601
    res = Counter()
    with pytest.raises(ValueError):
        live.choices(res)
    assert res.events == [('reserve', 'forward_rows', 1), ('complete', 'forward_rows', 1),
                          ('reserve', 'forward_rows', 1)]
    with pytest.raises(ValueError):
        live.choices(res)
    assert len(model.cards) == 602


def test_expected_calibration_formula_and_cost_detach_without_backward() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.routing import calibration_objective

    # Scores give probabilities (1/2,1/4,1/4), (1/3,1/3,1/3), (1/4,1/2,1/4).
    scores = torch.tensor([[2., 1., 1.], [1., 1., 1.], [1., 2., 1.]],
                          dtype=torch.float64).log()
    costs = torch.tensor([[.2 + 1e-12, .6, .8], [.7, .3, .9], [.8, .5, .4]],
                         dtype=torch.float64, requires_grad=True)
    value = calibration_objective(scores, costs)
    expected = ((.2 + 1e-12) / 2 + .6 / 4 + .8 / 4 + (.7 + .3 + .9) / 3
                + .8 / 4 + .5 / 2 + .4 / 4) / 3
    assert float(value) == pytest.approx(expected, abs=1e-15, rel=0)
    assert value.dtype == torch.float64
    assert value.shape == () and not value.requires_grad and costs.grad is None


@pytest.mark.parametrize('fault', ['shape', 'dtype', 'nan', 'infinity', 'negative'])
def test_invalid_costs_rejected_before_any_router_forward(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.routing import calibration_objective

    costs = torch.tensor(COSTS, dtype=torch.float64)
    if fault == 'shape':
        costs = costs.reshape(9)
    elif fault == 'dtype':
        costs = costs.long()
    else:
        costs[0, 0] = {'nan': float('nan'), 'infinity': float('inf'), 'negative': -.1}[fault]
    with pytest.raises(ValueError):
        calibration_objective(torch.zeros((3, 3)), costs)
    live, model = router_runtime(monkeypatch)
    with pytest.raises(ValueError):
        live.update(costs, Counter())
    assert not model.cards


def matrix() -> dict[str, Any]:
    # Different task sizes must not weight the macro or favor S's first-task score.
    return {task: {expert: dict(groups=groups, bce=values[i], accuracy=.5 + .1 * i)
                  for i, expert in enumerate(EXPERTS)}
            for task, groups, values in (
                ('SPECK', 10000, (.3, .3, .1)), ('SIMON', 10, (.1, .1, .7)),
                ('PRESENT', 10, (.2, .2, .5)))}


def test_policies_use_equal_task_macro_stable_ties_and_saved_column_equivalence() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.routing import (
        choose_policies,
        summarize_policies,
    )

    dev = matrix()
    learned = {'SPECK': 0, 'SIMON': 1, 'PRESENT': 2}
    policies = choose_policies(dev, learned)
    assert policies == dict(always_W=dict.fromkeys(TASK_NAMES, 0),
        always_R=dict.fromkeys(TASK_NAMES, 1), always_S=dict.fromkeys(TASK_NAMES, 2),
        best_single=dict.fromkeys(TASK_NAMES, 0), fixed=learned,
        dev_lookup={'SPECK': 2, 'SIMON': 0, 'PRESENT': 0}, learned=learned)
    before = deepcopy((dev, policies))
    summary = summarize_policies(dev, policies)
    assert summary['policies']['always_W']['macro_bce'] == pytest.approx(.2)
    assert summary['policies']['dev_lookup']['macro_bce'] == pytest.approx(.4 / 3)
    assert summary['policies']['fixed']['macro_accuracy'] == pytest.approx(.6)
    assert summary['equivalent_mappings'] == [['always_W', 'best_single'], ['fixed', 'learned']]
    assert (dev, policies) == before
    # Aggregation of TEST columns must not reselect a policy using TEST minima.
    dev['SPECK']['W']['bce'] = .9
    test_summary = summarize_policies(dev, policies)
    assert test_summary['policies']['learned']['choices'] == learned
    policies['learned']['SPECK'] = 2
    assert policies['fixed']['SPECK'] == 0 and learned['SPECK'] == 0


@pytest.mark.parametrize('fault', ['task', 'expert', 'nonfinite', 'accuracy', 'groups',
                                  'learned-task', 'learned-bool', 'learned-range'])
def test_policy_inputs_fail_closed_without_sampling_or_mutation(fault: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.routing import choose_policies

    dev, learned = matrix(), {'SPECK': 0, 'SIMON': 1, 'PRESENT': 2}
    if fault == 'task':
        dev.pop('SIMON')
    elif fault == 'expert':
        dev['SIMON'].pop('R')
    elif fault == 'nonfinite':
        dev['PRESENT']['S']['bce'] = float('inf')
    elif fault == 'accuracy':
        dev['SPECK']['W']['accuracy'] = 1.1
    elif fault == 'groups':
        dev['SPECK']['W']['groups'] = False
    elif fault == 'learned-task':
        learned['other'] = 1
    elif fault == 'learned-bool':
        learned['SPECK'] = True
    else:
        learned['SPECK'] = 3
    before = deepcopy((dev, learned))
    with pytest.raises(ValueError):
        choose_policies(dev, learned)
    assert (dev, learned) == before


def test_router_final_identity_rejects_even_sub_fp32_change_to_constant_costs(
        monkeypatch: pytest.MonkeyPatch) -> None:
    proofs = frozen_experts(monkeypatch)
    live, model = router_runtime(monkeypatch)
    fake_updates(monkeypatch, live, model)
    costs = torch.tensor(COSTS, dtype=torch.float64)
    live.update(costs, Counter())
    changed = deepcopy(COSTS)
    changed[0][0] += 1e-10
    with pytest.raises(ValueError, match='CALIBRATION'):
        live.checkpoint_identity(SOURCE, pools(), proofs, changed, step=200)
    assert len(model.cards) == 3


@pytest.mark.parametrize('fault', ['bn-write', 'train-mode'])
def test_frozen_predict_detects_fake_forward_mutation_and_restores_eval(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    live, model, _ = expert_runtime(monkeypatch)
    metadata = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    live.reload_live(live.checkpoint(SLOT, metadata), metadata)
    live.freeze()

    def forward(bits: torch.Tensor, card: torch.Tensor) -> torch.Tensor:
        if fault == 'bn-write':
            model.get_buffer('bn.num_batches_tracked').add_(1)
        else:
            model.bn.train()
        return torch.zeros((len(bits), 1))

    monkeypatch.setattr(model, 'forward', forward)
    with pytest.raises(ValueError, match='FROZEN'):
        live.predict(SLOT, EXPERIMENT.tasks[0], torch.zeros((4, 1, 2, 64)))
    assert not model.training and not model.bn.training


def test_frozen_digest_rejects_replacing_live_model_even_with_same_values(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, _ = expert_runtime(monkeypatch)
    metadata = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    live.reload_live(live.checkpoint(SLOT, metadata), metadata)
    live.freeze()
    replacement = Inert().eval().requires_grad_(False)
    assert all(torch.equal(t, replacement.state_dict()[k])
               for k, t in model.state_dict().items())
    live.models[SLOT] = replacement
    with pytest.raises(ValueError, match='FROZEN'):
        live.assert_frozen()


@pytest.mark.parametrize('kind', ['expert', 'router'])
def test_embedded_checkpoint_identity_cannot_differ_from_valid_expected_metadata(
        monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    model: nn.Module
    if kind == 'expert':
        live, model, _ = expert_runtime(monkeypatch)
        meta = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
        optimizer = live.optimizers[SLOT]
    else:
        live, model, meta, _ = final_router(monkeypatch)
        optimizer = live.optimizer
    corrupted = deepcopy(meta)
    corrupted['source'] = {'wrong.py': 'a' * 64}
    before = _live_binding(model, optimizer)
    state = {k: t.clone() for k, t in model.state_dict().items()}
    with pytest.raises(ValueError, match='CHECKPOINT_INVALID'):
        live.reload_live(encode(corrupted, state), meta)
    assert _live_binding(model, optimizer) == before
    assert all(torch.equal(t, model.state_dict()[k]) for k, t in state.items())


def test_router_refuses_duplicate_201st_update_before_any_forward(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, _, _ = final_router(monkeypatch)
    resources = Counter()
    with pytest.raises(ValueError):
        live.update(torch.tensor(COSTS, dtype=torch.float64), resources)
    assert len(model.cards) == 600 and resources.events == []


def test_builders_seed_cpu_constructors_once_without_external_rng_changes(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module
    from cipher_lab_plugins.innovation1.structure_experts.config import fit_recipe

    calls = []
    for name, count in (('WordExpert', 85025), ('RotationExpert', 85153),
                        ('NibbleExpert', 52897), ('StructureRouter', 275)):
        def build(_count: int = count, _name: str = name) -> nn.Module:
            calls.append((_name, torch.initial_seed(), str(torch.get_default_device())))
            # Inventory is covered by Task1; this spy draws no random numbers.
            model = nn.Module()
            model.register_parameter('weight', nn.Parameter(torch.zeros(_count)))
            return model

        monkeypatch.setattr(module, name, build)
    before = torch.get_rng_state().clone()
    for expert in EXPERTS:
        model = module.build_expert(fit_recipe(EXPERIMENT, expert), expert)
        assert all(p.device.type == 'cpu' for p in model.parameters())
        assert torch.equal(before, torch.get_rng_state())
    module.build_router(EXPERIMENT)
    assert calls == [('WordExpert', 26120311, 'cpu'), ('RotationExpert', 26120311, 'cpu'),
                     ('NibbleExpert', 26120311, 'cpu'), ('StructureRouter', 26120312, 'cpu')]
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize('phase', ['backward', 'clip', 'step', 'sync'])
def test_router_fake_numerical_failure_zeros_gradients_and_consumes_attempt(
        monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module

    live, model = router_runtime(monkeypatch)
    events = fake_updates(monkeypatch, live, model)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise ValueError('fake numerical failure')

    if phase == 'backward':
        class BadLoss:
            def backward(self) -> None:
                for p in model.parameters():
                    p.grad = torch.ones_like(p)
                fail()

        monkeypatch.setattr(module, 'calibration_objective', lambda *args: BadLoss())
        finite = torch.isfinite
        monkeypatch.setattr(torch, 'isfinite', lambda value: torch.tensor(True)
                            if isinstance(value, BadLoss) else finite(value))
    elif phase == 'clip':
        monkeypatch.setattr(nn.utils, 'clip_grad_norm_', fail)
    elif phase == 'step':
        monkeypatch.setattr(live.optimizer, 'step', fail)
    else:
        monkeypatch.setattr(torch.cuda, 'synchronize', fail)
    resources = Counter()
    with pytest.raises(ValueError, match='fake numerical'):
        live.update(torch.tensor(COSTS, dtype=torch.float64), resources)
    assert resources.events == [('reserve', 'forward_rows', 1),
                                ('complete', 'forward_rows', 1)] * 3
    assert events[0] == events[-1] == 'zero'
    assert all(p.grad is None for p in model.parameters())
    with pytest.raises(ValueError):
        live.update(torch.tensor(COSTS, dtype=torch.float64), resources)
    assert len(model.cards) == 3


@pytest.mark.parametrize('fault,completed,forward,terminal', [
    ('wall-after-sync', 2, 6, ('STOPPED', 'ARM_WALL_LIMIT')),
    ('final-zero', 2, 6, ('FAILED', 'EXECUTION_FAILED')),
    ('first-zero', 1, 3, ('FAILED', 'EXECUTION_FAILED')),
    ('step', 1, 6, ('FAILED', 'EXECUTION_FAILED')),
    ('sync', 1, 6, ('FAILED', 'EXECUTION_FAILED')),
    ('loss-read', 2, 6, ('FAILED', 'EXECUTION_FAILED')),
])
def test_owner_counts_only_synchronized_router_updates_even_on_stop_or_cleanup_error(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str,
        completed: int, forward: int, terminal: tuple[str, str]) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module
    from cipher_lab_plugins.innovation1.tests.test_structure_experts import Harness

    h = Harness(monkeypatch, tmp_path)
    model: InertRouter | None = None
    events: list[str] = []

    def build(recipe: Any, check: Callable[[], None], *, construction: Any) -> Any:
        nonlocal model, events
        live, model = router_runtime(monkeypatch, construction=construction,
                                     recipe=recipe, check=check)
        events = fake_updates(monkeypatch, live, model)
        step = live.optimizer.step
        zero = live.optimizer.zero_grad
        sync = torch.cuda.synchronize
        objective = getattr(module, 'calibration_objective')

        def step_or_fail() -> None:
            step()
            if fault == 'step' and events.count('step') == 2:
                raise RuntimeError('fake step failure')

        def sync_or_fail(device: Any) -> None:
            sync(device)
            if events.count('sync') == 2:
                if fault == 'wall-after-sync':
                    h.wall += 7200
                if fault == 'sync':
                    raise RuntimeError('fake sync failure')

        def zero_or_fail(*, set_to_none: bool) -> None:
            zero(set_to_none=set_to_none)
            if (fault, events.count('zero')) in (('first-zero', 3), ('final-zero', 4)):
                raise RuntimeError('fake zero failure')

        def read_or_fail(*args: Any) -> Any:
            loss = objective(*args)
            if fault == 'loss-read' and events.count('step') == 1:
                def bad_read() -> Any:
                    raise RuntimeError('fake loss read failure')

                monkeypatch.setattr(loss, 'detach', bad_read)
            return loss

        monkeypatch.setattr(live.optimizer, 'step', step_or_fail)
        monkeypatch.setattr(live.optimizer, 'zero_grad', zero_or_fail)
        monkeypatch.setattr(torch.cuda, 'synchronize', sync_or_fail)
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        monkeypatch.setattr(module, 'calibration_objective', read_or_fail)
        return live

    monkeypatch.setattr(h.training, 'RouterRuntime', build)
    saved = h.run()
    summary, counts = saved['summary'], saved['counts']
    assert (saved['status'], summary['reason']) == terminal
    assert model is not None and len(model.cards) == forward
    assert events.count('step') == (1 if fault == 'first-zero' else 2)
    assert counts['attempted_optimizer_updates'] == 144002
    assert counts['completed_optimizer_updates'] == 144000 + completed
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 655200 + forward
    assert summary['router']['updates'] == dict(attempted=2, completed=completed)
    assert len(summary['router']['curve']) == (1 if fault == 'loss-read' else completed)
    assert summary['location'] == dict(phase='router-train', step=2)
    assert summary['router']['final'] is None and summary['test'] is None
    assert h.gates == 0 and counts['attempted_real_blocks'] == 0


def test_successful_choice_cache_detects_post_reload_state_tamper_without_forward(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, metadata, raw = final_router(monkeypatch)
    live.reload_live(raw, metadata)
    res = Counter()
    live.choices(res)
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(ValueError, match='FROZEN'):
        live.choices(res)
    assert len(model.cards) == 603 and len(res.events) == 6


@pytest.mark.parametrize('kind', ['expert', 'router'])
def test_frozen_parameter_rejected_before_optimizer_constructor(
        monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module

    model = Inert().requires_grad_(False)
    monkeypatch.setattr(module, 'build_expert', lambda *args: model)
    monkeypatch.setattr(module, 'build_router', lambda *args: model)
    monkeypatch.setattr(model, 'to', lambda *args, **kwargs: model)
    counts = dict(model=dict(attempted=0, completed=0), optimizer=dict(attempted=0, completed=0))
    # The unmodified default guard would raise AssertionError on real Adam.
    with pytest.raises(ValueError, match='OPTIMIZER_PARAMETER_COVERAGE'):
        if kind == 'expert':
            module.ExpertRuntime(EXPERIMENT, 'W', lambda: None, construction=counts)
        else:
            module.RouterRuntime(EXPERIMENT, lambda: None, construction=counts)
    assert counts['optimizer'] == dict(attempted=0, completed=0)


def test_router_early_identity_cannot_be_reused_for_different_training_costs(
        monkeypatch: pytest.MonkeyPatch) -> None:
    proofs = frozen_experts(monkeypatch)
    live, model = router_runtime(monkeypatch)
    live.checkpoint_identity(SOURCE, pools(), proofs, COSTS, step=200)
    fake_updates(monkeypatch, live, model)
    costs = torch.tensor(COSTS, dtype=torch.float64)
    costs[0, 0] += .01
    with pytest.raises(ValueError, match='CALIBRATION'):
        live.update(costs, Counter())
    assert not model.cards


def test_expert_freeze_cannot_replace_checkpoint_loaded_instance_with_equal_state(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, _, _ = expert_runtime(monkeypatch)
    metadata = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    live.reload_live(live.checkpoint(SLOT, metadata), metadata)
    live.models[SLOT] = Inert()
    with pytest.raises(ValueError):
        live.freeze()


def test_frozen_prediction_failure_restores_eval_without_additional_forward(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, _ = expert_runtime(monkeypatch)
    metadata = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    live.reload_live(live.checkpoint(SLOT, metadata), metadata)
    live.freeze()
    calls = []

    def fail(bits: torch.Tensor, card: torch.Tensor) -> torch.Tensor:
        calls.append(card)
        raise ValueError('fake inference failure')

    monkeypatch.setattr(model, 'forward', fail)
    with pytest.raises(ValueError, match='fake inference'):
        live.predict(SLOT, EXPERIMENT.tasks[0], torch.zeros((4, 1, 2, 64)))
    assert len(calls) == 1 and not model.training and not model.bn.training
    live.assert_frozen()


def test_summary_marks_identical_predictions_within_each_task() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.routing import (
        choose_policies,
        summarize_policies,
    )

    dev = matrix()
    summary = summarize_policies(dev, choose_policies(dev, dict(zip(TASK_NAMES, range(3)))))
    assert summary['equivalent_by_task']['SPECK'] == [
        ['always_W', 'best_single', 'fixed', 'learned'], ['always_S', 'dev_lookup']]
    assert summary['equivalent_by_task']['SIMON'] == [
        ['always_W', 'best_single', 'dev_lookup'], ['always_R', 'fixed', 'learned']]


def test_router_failed_final_zero_cannot_publish_a_final_checkpoint(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model = router_runtime(monkeypatch)
    fake_updates(monkeypatch, live, model)
    for _ in range(199):
        live.update(torch.tensor(COSTS, dtype=torch.float64), Counter())
    original = live.optimizer.zero_grad
    calls = []

    def zero(*, set_to_none: bool) -> None:
        calls.append(1)
        original(set_to_none=set_to_none)
        if len(calls) == 2:
            raise ValueError('fake final zero failure')

    monkeypatch.setattr(live.optimizer, 'zero_grad', zero)
    with pytest.raises(ValueError, match='final zero'):
        live.update(torch.tensor(COSTS, dtype=torch.float64), Counter())
    proofs = frozen_experts(monkeypatch)
    metadata = live.checkpoint_identity(SOURCE, pools(), proofs, COSTS, step=200)
    with pytest.raises(ValueError):
        live.checkpoint(metadata)


def test_frozen_predict_rejects_preexisting_train_mode_without_forward_and_restores_eval(
        monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, _ = expert_runtime(monkeypatch)
    metadata = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    live.reload_live(live.checkpoint(SLOT, metadata), metadata)
    live.freeze()
    model.bn.train()
    with pytest.raises(ValueError, match='FROZEN'):
        live.predict(SLOT, EXPERIMENT.tasks[0], torch.zeros((4, 1, 2, 64)))
    assert not model.training and not model.bn.training


@pytest.mark.parametrize('entry', ['update', 'objective', 'identity'])
def test_calibration_entry_rejects_fp32_instead_of_upcasting_rounded_costs(
        monkeypatch: pytest.MonkeyPatch, entry: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.routing import calibration_objective

    proofs = frozen_experts(monkeypatch)
    live, model = router_runtime(monkeypatch)
    fake_updates(monkeypatch, live, model)
    costs = torch.tensor(COSTS, dtype=torch.float32)
    resources = Counter()
    with pytest.raises(ValueError, match='CALIBRATION_COSTS'):
        if entry == 'update':
            live.update(costs, resources)
        elif entry == 'objective':
            calibration_objective(torch.zeros((3, 3)), costs)
        else:
            live.checkpoint_identity(SOURCE, pools(), proofs, costs, step=200)
    assert not model.cards and resources.events == []


@pytest.mark.parametrize('callback', ['owner-check', 'resource-check', 'reserve', 'complete'])
def test_router_loss_and_identity_use_same_independent_fp64_snapshot_despite_callback_write(
        monkeypatch: pytest.MonkeyPatch, callback: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import runtime as module

    proofs = frozen_experts(monkeypatch)
    live, model = router_runtime(monkeypatch)
    fake_updates(monkeypatch, live, model)
    costs = torch.tensor(COSTS, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        costs[0, 0] += 1e-12  # The bound and actual loss value must retain FP64 precision.
    expected = costs.detach().clone()
    objective = getattr(module, 'calibration_objective')
    actual = []

    def capture(scores: torch.Tensor, constant: torch.Tensor) -> Any:
        actual.append(constant.detach().clone())
        assert constant.dtype == torch.float64 and not constant.requires_grad
        assert constant.data_ptr() != costs.data_ptr()
        return objective(scores, constant)

    monkeypatch.setattr(module, 'calibration_objective', capture)
    resources = Counter()
    writes: list[int] = []

    def mutate() -> None:
        if not writes:
            with torch.no_grad():
                costs.add_(.125)
            writes.append(1)

    if callback == 'owner-check':
        live._check = mutate
    elif callback == 'resource-check':
        monkeypatch.setattr(resources, 'check', mutate)
    else:
        original = getattr(resources, callback)

        def metered(kind: str, n: int) -> None:
            original(kind, n)
            mutate()

        monkeypatch.setattr(resources, callback, metered)
    assert live.update(costs, resources) == .375
    assert writes == [1] and len(actual) == 1
    assert torch.equal(actual[0], expected) and not torch.equal(costs, expected)
    identity = live.checkpoint_identity(SOURCE, pools(), proofs, expected, step=200)
    assert identity['calibration'] == actual[0].tolist()
    assert costs.grad is None and len(model.cards) == 3
    with pytest.raises(ValueError, match='CALIBRATION'):
        live.update(costs, resources)
    assert len(model.cards) == 3


@pytest.mark.parametrize('task_index', [0, 1, 2])
def test_successful_expert_reload_forbids_update_before_freeze_without_clearing_proof(
        monkeypatch: pytest.MonkeyPatch, task_index: int) -> None:
    from cipher_lab_plugins.innovation1.models import TorchRuntime

    live, model, _ = expert_runtime(monkeypatch)
    metadata = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    proof = live.reload_live(live.checkpoint(SLOT, metadata), metadata)
    loaded, loaded_binding = live._loaded, live._loaded_binding
    before = {k: t.clone() for k, t in model.state_dict().items()}
    binding = _live_binding(model, live.optimizers[SLOT])
    calls = []

    def update(self: Any, *args: Any) -> float:
        calls.append(args)
        return .4

    monkeypatch.setattr(TorchRuntime, 'update', update)
    with pytest.raises(ValueError):
        live.update(SLOT, EXPERIMENT.tasks[task_index], 'x', 'y', .001, Counter())
    assert calls == []
    assert live._loaded is loaded and live._loaded_binding is loaded_binding
    assert _live_binding(model, live.optimizers[SLOT]) == binding
    assert all(torch.equal(t, model.state_dict()[k]) for k, t in before.items())
    frozen = live.freeze()
    assert frozen['checkpoint_sha256'] == proof['checkpoint_sha256']
    assert frozen['identity'] == metadata
