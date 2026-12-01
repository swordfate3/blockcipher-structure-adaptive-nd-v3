"""Artificial CPU state only. No construction, RNG, optimizer or forward at reload."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from plugin_isolation import forbidden


@pytest.fixture(autouse=True)
def explicit_science_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import random
    import secrets

    import numpy as np
    import torch
    from cipher_lab_plugins.innovation1.four_single.models import SinglePairM

    from cipher_lab.ciphers import speck64

    for obj, key in ((speck64, 'encrypt_many'), (secrets, 'token_bytes'),
                     (random, 'Random'), (np.random, 'default_rng'), (torch, 'manual_seed'),
                     (SinglePairM, 'forward')):
        monkeypatch.setattr(obj, key, forbidden)
    for obj, names in (
        (random, ('random', 'getrandbits', 'shuffle', 'seed')),
        (np.random, ('seed', 'rand', 'randn', 'permutation', 'shuffle', 'RandomState')),
        (torch, ('rand', 'randn', 'randint', 'randperm', 'seed')),
    ):
        for name in names:
            monkeypatch.setattr(obj, name, forbidden)


def artificial_live(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from cipher_lab_plugins.innovation1.four_single import models
    from cipher_lab_plugins.innovation1.four_single.config import SLOT
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import CURRICULUM
    from cipher_lab_plugins.innovation1.four_single.speck_runtime import SpeckRuntime
    from torch import nn

    class ManualModel(models.SinglePairM):
        extra_fixed_buffers = frozenset({'speck_word'})

        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.weight = nn.Parameter(torch.tensor([1., 2.]))
            self.unused = nn.Parameter(torch.tensor([3.]))
            self.register_buffer('skinny_column', torch.tensor([[0, 64]], dtype=torch.int64))
            self.register_buffer('speck_word', torch.tensor([[1, 64]], dtype=torch.int64))
            self.add_module('shared', nn.Module())
            self.shared.stems = nn.ModuleDict()
            for name in ('word', 'nibble', 'byte', 'bit'):
                stem = nn.Module()
                stem.register_buffer('indices', torch.tensor([[2, 64]], dtype=torch.int64))
                self.shared.stems[name] = stem

    # Use the actual fixed-name inventory; no random network is constructed.
    from cipher_lab.models.shared_m.spec import STEM_NAMES

    model = ManualModel()
    model.shared.stems = nn.ModuleDict()
    for name in STEM_NAMES:
        stem = nn.Module()
        stem.register_buffer('indices', torch.tensor([[2, 64]], dtype=torch.int64))
        model.shared.stems[name] = stem

    class ManualAdam:
        def __init__(self) -> None:
            self.param_groups = [dict(params=[model.weight, model.unused], lr=.0001,
                                      betas=(.9, .999), eps=1e-8)]
            self.state = {model.weight: dict(step=torch.tensor(36000.),
                exp_avg=torch.tensor([.2, -.3]), exp_avg_sq=torch.tensor([.4, .5]))}

        def load_state_dict(self, *args: Any) -> None:
            forbidden()

    runtime = object.__new__(SpeckRuntime)
    runtime.models = {SLOT: model}
    runtime.optimizers = {SLOT: ManualAdam()}
    runtime.contract = CURRICULUM
    runtime.public = {CURRICULUM.tasks[0]: torch.tensor([0.])}
    runtime.tables = models.geometry(model)
    metadata = dict(schema=2, geometry=runtime.tables, stage='r5',
                    recipe=CURRICULUM.to_dict(), task={'rounds': 5})
    for attr in ('_build', 'release', 'restore', 'add_adam'):
        monkeypatch.setattr(SpeckRuntime, attr, forbidden)
    monkeypatch.setattr(model, 'load_state_dict', forbidden)
    return runtime, model, metadata


@pytest.mark.parametrize('case', ['', 'metadata', 'keys', 'dtype', 'shape', 'nan',
                                   'buffer', 'geometry'])
def test_strict_live_reload_validates_all_before_any_copy(
        case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.innovation1.checkpoint import encode
    from cipher_lab_plugins.innovation1.four_single.config import SLOT

    runtime, model, metadata = artificial_live(monkeypatch)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    original = {k: v.clone() for k, v in state.items()}
    state['weight'][:] = 11.
    state['unused'][:] = 12.
    saved_meta = deepcopy(metadata)
    if case == 'metadata':
        saved_meta['stage'] = 'r6'
    if case == 'keys':
        state['extra'] = torch.tensor([0.])
    if case == 'dtype':
        state['unused'] = state['unused'].double()
    if case == 'shape':
        state['unused'] = torch.tensor([0., 1.])
    if case == 'nan':
        state['unused'][:] = float('nan')
    if case == 'buffer':
        state['speck_word'][0, 0] = 33
    if case == 'geometry':
        metadata['geometry'] = {'other': '0' * 64}
        saved_meta = metadata
    optimizer = runtime.optimizers[SLOT]
    state_container = optimizer.state
    state_entry = state_container[model.weight]
    moments = {k: (id(v), v.clone()) for k, v in state_entry.items()}
    params = tuple(model.parameters())
    bindings = tuple(optimizer.param_groups[0]['params'])
    raw = encode(saved_meta, state)
    if case:
        with pytest.raises(ValueError, match='CHECKPOINT_INVALID'):
            runtime.reload_live(SLOT, raw, metadata)
        assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())
    else:
        proof = runtime.reload_live(SLOT, raw, metadata)
        assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
        assert model.training is False
        assert proof['model_preserved'] and proof['optimizer_preserved']
        assert proof['parameter_bindings_preserved']
        assert not proof['optimizer_rebuilt'] and not proof['optimizer_rewound']
        assert proof['optimizer_signature_before'] == proof['optimizer_signature_after']
        assert proof['parameters_with_state'] == 1 and proof['parameters_without_state'] == 1
    assert runtime.models[SLOT] is model and runtime.optimizers[SLOT] is optimizer
    assert optimizer.state is state_container and optimizer.state[model.weight] is state_entry
    assert model.unused not in optimizer.state
    assert all(a is b for a, b in zip(params, model.parameters(), strict=True))
    assert all(a is b for a, b in zip(bindings, optimizer.param_groups[0]['params'], strict=True))
    assert all(id(state_entry[k]) == ident and torch.equal(state_entry[k], v)
               for k, (ident, v) in moments.items())


def test_select_task_reuses_public_binding_without_science(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import CURRICULUM

    runtime, model, _ = artificial_live(monkeypatch)
    card = next(iter(runtime.public.values()))
    for stage in CURRICULUM.stages:
        runtime.select_task(stage.task)
        assert runtime.current_task == stage.task and runtime.public == {stage.task: card}
        assert next(iter(runtime.models.values())) is model
    with pytest.raises(ValueError, match='STAGE_TASK'):
        from dataclasses import replace

        runtime.select_task(replace(CURRICULUM.tasks[0], rounds=8))


def test_reload_uses_cpu_schema_and_forwards_selected_rounds(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.checkpoint import encode
    from cipher_lab_plugins.innovation1.four_single import models
    from cipher_lab_plugins.innovation1.four_single.config import SLOT
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import CURRICULUM

    runtime, model, metadata = artificial_live(monkeypatch)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    from cipher_lab_plugins.innovation1.single_train.weights import decode_state

    decode = decode_state
    templates = []

    def cpu_decode(raw: bytes, expected: Any, template: Any, fixed: Any) -> Any:
        for name, tensor in template.items():
            assert tensor.device.type == 'cpu' and not tensor.requires_grad
            assert tensor.data_ptr() != model.state_dict()[name].data_ptr()
        templates.append(template)
        return decode(raw, expected, template, fixed)

    monkeypatch.setattr(models, 'decode_state', cpu_decode)
    runtime.reload_live(SLOT, encode(metadata, state), metadata)
    assert len(templates) == 1
    seen = []

    def fake_forward(bits: Any, card: Any, *, rounds: int) -> Any:
        seen.append((bits, id(card), rounds))
        return 'artificial-output'

    monkeypatch.setattr(model, 'forward', fake_forward)
    card_id = id(next(iter(runtime.public.values())))
    for stage in CURRICULUM.stages:
        runtime.select_task(stage.task)
        assert runtime._forward(SLOT, stage.task, 'artificial-input') == 'artificial-output'
    assert seen == [('artificial-input', card_id, r) for r in (5, 6, 7)]


@pytest.mark.parametrize('case', ['binding', 'step', 'moment', 'unused-state', 'groups-list'])
def test_live_reload_proof_rejects_optimizer_or_binding_mutation(
        case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.checkpoint import encode
    from cipher_lab_plugins.innovation1.four_single import speck_runtime
    from cipher_lab_plugins.innovation1.four_single.config import SLOT

    runtime, model, metadata = artificial_live(monkeypatch)
    optimizer = runtime.optimizers[SLOT]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    from cipher_lab_plugins.innovation1.four_single.models import load_live_state

    real_load = load_live_state

    def mutation(*args: Any) -> None:
        real_load(*args)
        if case == 'binding':
            optimizer.param_groups[0]['params'][0] = model.unused
        elif case == 'step':
            optimizer.state[model.weight]['step'].fill_(0.)
        elif case == 'moment':
            optimizer.state[model.weight]['exp_avg'].zero_()
        elif case == 'unused-state':
            optimizer.state[model.unused] = {}
        else:
            optimizer.param_groups = list(optimizer.param_groups)

    monkeypatch.setattr(speck_runtime, 'load_live_state', mutation)
    with pytest.raises(ValueError, match='LIVE_RELOAD_'):
        runtime.reload_live(SLOT, encode(metadata, state), metadata)
