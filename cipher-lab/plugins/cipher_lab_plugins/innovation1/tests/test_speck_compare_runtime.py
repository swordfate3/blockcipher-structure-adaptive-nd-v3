"""Artificial state codecs and construction plumbing; no NN/optimizer execution."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Any

import pytest
import torch
from cipher_lab_plugins.innovation1.checkpoint import encode
from cipher_lab_plugins.innovation1.four_single.config import SLOT
from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_DIFFALIGN
from torch import nn

SOURCE = {'fixture/compare.py': '1' * 64}


class Inert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((2, 2)))
        self.bn = nn.BatchNorm1d(2)


class EmptyAdam:
    """Only binds identities/options. No optimizer API capable of updating exists."""
    def __init__(self, parameters: Any, **kwargs: Any) -> None:
        self.defaults = kwargs
        self.param_groups = [dict(kwargs, params=list(parameters))]
        self.state: dict[Any, Any] = {}


def pools() -> dict[str, Any]:
    from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE

    pin = COMPARE.pool_source
    record = dict(asdict(pin), record_ref=f'data/{pin.run_id}/run.json')
    return {'SPECK': {split: dict(origin='reused', ref=f'dataset/{split}-SPECK.npz',
        **asdict(file), digest=digest, groups=groups, namespace=SPECK_R7_DIFFALIGN.namespace,
        source_record=record) for split, file, digest, groups in (
            ('train', pin.train, pin.train_digest, 9_000_000),
            ('dev', pin.dev, pin.dev_digest, 1_000_000))}}


def runtime(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Inert, list[str]]:
    from cipher_lab_plugins.innovation1.speck_compare import runtime as module
    from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE

    model, events = Inert(), []

    def build(view: Any, arm: str) -> nn.Module:
        assert arm == 'ResNet' and view.namespace == SPECK_R7_DIFFALIGN.namespace
        events.append('build')
        return model

    def move(*args: Any, **kwargs: Any) -> nn.Module:
        events.append('move')
        return model

    monkeypatch.setattr(module, 'build_arm', build)
    monkeypatch.setattr(model, 'to', move)
    monkeypatch.setattr(torch.optim, 'Adam', EmptyAdam)
    live = module.CompareRuntime(COMPARE, 'ResNet', lambda: None)
    assert events == ['build', 'move']
    assert live.optimizer_evidence()['initial_state_entries'] == 0
    assert live.optimizer_evidence()['defaults'] == dict(lr=.001, betas=[.9, .999],
        eps=1e-8, weight_decay=0., amsgrad=False)
    assert live.optimizer_evidence()['parameter_names'] == list(dict(model.named_parameters()))
    return live, model, events


def test_bn_buffers_are_learned_strictly_reloaded_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, events = runtime(monkeypatch)
    identity = live.checkpoint_identity(SOURCE, pools(), epoch=2, score=.5)
    assert identity['arm'] == 'ResNet' and identity['slot'] == 'ResNet-best'
    assert identity['geometry'] == {}  # BN stats must NOT become immutable geometry.
    with torch.no_grad():
        model.get_buffer('bn.running_mean').fill_(.25)
        model.get_buffer('bn.running_var').fill_(1.75)
        model.get_buffer('bn.num_batches_tracked').fill_(4)
    raw = live.checkpoint(SLOT, identity)
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for value in model.state_dict().values():
            value.zero_()
    ids = [id(p) for p in model.parameters()]
    optimizer = live.optimizers[SLOT]
    proof = live.reload_live(raw, identity)
    assert events == ['build', 'move'] and live.models[SLOT] is model
    assert live.optimizers[SLOT] is optimizer and ids == [id(p) for p in model.parameters()]
    assert not model.training
    assert all(torch.equal(model.state_dict()[key], value) for key, value in expected.items())
    assert proof['model_preserved'] is proof['parameter_bindings_preserved'] is True
    assert proof['checkpoint_slot'] == 'ResNet-best'
    assert proof['optimizer_signature_before'] == proof['optimizer_signature_after']
    assert live.update.__func__.__qualname__ == 'TorchRuntime.update'
    assert live.predict.__func__.__qualname__ == 'TorchRuntime.predict'


@pytest.mark.parametrize('fault', ['missing', 'extra', 'dtype', 'shape', 'nan', 'bn-counter-dtype',
                                  'arm', 'slot', 'spec', 'source', 'pools'])
def test_codec_rejects_corruption_before_copy(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    live, model, _ = runtime(monkeypatch)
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
    elif fault == 'nan':
        state['bn.running_mean'].fill_(float('nan'))
    elif fault == 'bn-counter-dtype':
        state['bn.num_batches_tracked'] = torch.zeros((), dtype=torch.float32)
    else:
        metadata = deepcopy(metadata)
        metadata[fault] = {'different': True} if fault in ('spec', 'source', 'pools') else 'M'
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError):
        live.reload_live(encode(metadata, state), metadata)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())


def test_new_models_have_static_inventory_and_isolated_seed() -> None:
    from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE, fit_recipe
    from cipher_lab_plugins.innovation1.speck_compare.runtime import build_arm

    before = torch.get_rng_state().clone()
    for arm, count in (('M', 1087509), ('ResNet', 85025)):
        model = build_arm(fit_recipe(COMPARE, arm), arm)
        assert sum(p.numel() for p in model.parameters()) == count
        assert all(p.requires_grad for p in model.parameters())
        assert torch.equal(before, torch.get_rng_state())


def test_predict_uses_eval_without_updating_bn_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    live, model, _ = runtime(monkeypatch)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    def inert(bits: torch.Tensor) -> torch.Tensor:
        assert not model.training and not model.bn.training
        return torch.zeros((len(bits), 1), dtype=torch.float32)

    monkeypatch.setattr(model, 'forward', inert)
    model.train()
    predicted = live.predict(SLOT, live.contract.tasks[0], torch.zeros((4, 1, 2, 64)))
    assert predicted.shape == (4, 1) and model.training and model.bn.training
    assert all(torch.equal(model.state_dict()[key], tensor) for key, tensor in before.items())


def test_resnet_rejects_nonfp32_default_before_initialization() -> None:
    from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE, fit_recipe
    from cipher_lab_plugins.innovation1.speck_compare.runtime import build_arm

    try:
        torch.set_default_dtype(torch.float64)
        with pytest.raises(ValueError, match='FP32'):
            build_arm(fit_recipe(COMPARE, 'ResNet'), 'ResNet')
    finally:
        torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize('fault', ['checkpoint-fixed', 'live-fixed'])
def test_m_fixed_tables_cannot_be_loaded_as_learned_buffers(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from cipher_lab_plugins.innovation1.models import TorchRuntime
    from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE
    from cipher_lab_plugins.innovation1.speck_compare.runtime import CompareRuntime

    original = TorchRuntime.__init__

    def cpu_transport(self: Any, recipe: Any, device: str, *, inference_only: bool) -> None:
        assert device == 'cuda:0' and inference_only
        original(self, recipe, device, inference_only=inference_only)
        self.device = torch.device('cpu')  # no CUDA initialization/transport in this format test

    monkeypatch.setattr(TorchRuntime, '__init__', cpu_transport)
    monkeypatch.setattr(torch.optim, 'Adam', EmptyAdam)
    live = CompareRuntime(COMPARE, 'M', lambda: None)
    meta = live.checkpoint_identity(SOURCE, pools(), epoch=1, score=.6)
    state = {k: v.clone() for k, v in live.models[SLOT].state_dict().items()}
    if fault == 'live-fixed':
        live.models[SLOT].get_buffer('speck_word')[0, 0] += 1
        state['speck_word'][0, 0] += 1
    else:
        state['speck_word'][0, 0] += 1
    before = {k: v.clone() for k, v in live.models[SLOT].state_dict().items()}
    with pytest.raises(ValueError):
        live.reload_live(encode(meta, state), meta)
    assert all(torch.equal(live.models[SLOT].state_dict()[k], v) for k, v in before.items())
