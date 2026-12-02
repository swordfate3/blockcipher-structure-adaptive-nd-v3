from __future__ import annotations

import io
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from cipher_lab_plugins.innovation1.checkpoint import encode
from cipher_lab_plugins.innovation1.four_single import speck_tuning_runtime as tuning
from cipher_lab_plugins.innovation1.four_single.config import SLOT
from cipher_lab_plugins.innovation1.four_single.models import (
    SinglePairM,
    build,
    load_live_state,
)
from cipher_lab_plugins.innovation1.four_single.speck_config import (
    SPECK_R7_DIFFALIGN,
    SpeckRecipe,
)
from cipher_lab_plugins.innovation1.four_single.speck_runtime import SpeckM
from cipher_lab_plugins.innovation1.four_single.speck_tuning_config import (
    LR_CANDIDATES,
    TUNING,
    FitSpec,
    final_fit,
    fit_recipe,
    official,
    optimizer_candidates,
)
from cipher_lab_plugins.innovation1.four_single.speck_tuning_data import fit_reader
from cipher_lab_plugins.innovation1.four_single.speck_tuning_weights import (
    load_weight_source,
)
from cipher_lab_plugins.innovation1.tests.test_speck64_r7_40epoch import (
    ArtificialRng,
    _archive,
)
from cipher_lab_plugins.innovation1.tests.test_speck64_tuning_weights import (
    GEOMETRY,
    SOURCE_SHA,
    source_archive,
    source_metadata,
)
from torch import Tensor

OWNER_SOURCE = {'artificial/tuning.py': '9' * 64}


def _replay_provenance() -> dict[str, Any]:
    # Only provenance is needed for this boundary. No panel files are opened.
    pin = TUNING.pool_source
    owner = dict(asdict(pin), record_ref=f'data/{pin.run_id}/run.json')
    return {'SPECK': {
        'train': dict(origin='reused', ref='dataset/train-SPECK.npz', bytes=153017420,
            sha256=pin.train.sha256, digest=pin.train_digest, groups=9_000_000,
            namespace=SPECK_R7_DIFFALIGN.namespace, source_record=deepcopy(owner)),
        'dev': dict(origin='reused', ref='dataset/dev-SPECK.npz', bytes=17017418,
            sha256=pin.dev.sha256, digest=pin.dev_digest, groups=1_000_000,
            namespace=SPECK_R7_DIFFALIGN.namespace, source_record=deepcopy(owner)),
    }}


def _source_evidence(raw: bytes) -> dict[str, Any]:
    pin = TUNING.weight_source
    return dict(source_commit=pin.source_commit, run_id=pin.run_id,
        record_ref=f'data/{pin.run_id}/run.json', record=dict(bytes=24_000, sha256='d' * 64),
        source_sha256=SOURCE_SHA, checkpoint_ref='model/M-r6-best.pt',
        checkpoint=dict(bytes=len(raw), sha256=sha256(raw).hexdigest()), checkpoint_schema=2,
        checkpoint_family='speck64-curriculum-M', checkpoint_slot='M-r6-best', best_epoch=6,
        best_local_updates=10800, best_global_updates=46800, best_dev_bce=.23678025895517982,
        stage_end_local_updates=36000, stage_end_global_updates=72000,
        upstream_sha256=source_metadata()['upstream_sha256'])


@pytest.fixture(scope='module')
def format_schema() -> Iterator[SinglePairM]:
    # CPU parameter/buffer initialization and tensor format operations only.
    yield build(fit_recipe(TUNING, LR_CANDIDATES[0]), SpeckM)


class Harness:
    def __init__(self, schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
        self.model = deepcopy(schema)
        self.model.register_parameter('scalar_fixture', torch.nn.Parameter(torch.zeros(())))
        self.model.register_parameter('frozen_fixture', torch.nn.Parameter(torch.zeros((2, 2)),
                                                                            requires_grad=False))
        self.parameters = dict(self.model.named_parameters())
        self.state = {name: (torch.full_like(tensor, .125) if name in self.parameters else tensor)
                      for name, tensor in self.model.state_dict().items()}
        self.events: list[str] = []
        self.classes: dict[str, type[Any]] = {}
        self.corrupt_optimizer = ''
        self.instance: Any = None
        self.groups_at_constructor: list[dict[str, Any]] = []
        self.kwargs_at_constructor: dict[str, Any] = {}
        original_load = self.model.load_state_dict

        def construct(view: Any, model_class: type[SinglePairM]) -> SinglePairM:
            assert view.streams.optimizer == view.fit.optimizer
            assert model_class is SpeckM
            assert all(t.device.type == 'cpu' for t in self.model.state_dict().values())
            self.events.append('schema')
            return self.model

        def strict_load(state: Any, *, strict: bool) -> Any:
            assert strict is True
            assert set(state) == set(self.model.state_dict())
            self.events.append('strict-load')
            return original_load(state, strict=strict)

        def move(device: torch.device, *, dtype: torch.dtype) -> SinglePairM:
            assert str(device) == 'cuda:0' and dtype == torch.float32
            assert self.events == ['schema', 'strict-load']
            assert all(torch.equal(self.model.state_dict()[name], t) for name, t in self.state.items())
            self.events.append('device')
            return self.model  # Simulate transport, with tensors remaining on CPU.

        def test_constructor(instance: Any, groups: list[dict[str, Any]], **kwargs: Any) -> None:
            assert self.events == ['schema', 'strict-load', 'device']
            self.events.append(type(instance).__name__)
            self.instance = instance
            self.groups_at_constructor = groups
            self.kwargs_at_constructor = kwargs
            instance.defaults = dict(kwargs, maximize=False, capturable=False, differentiable=False,
                decoupled_weight_decay=type(instance).__name__ == 'AdamW')
            instance.param_groups = [dict(instance.defaults, **group) for group in groups]
            instance.state = {}  # The harness never invokes any optimizer operations.
            if self.corrupt_optimizer == 'state':
                instance.state[groups[0]['params'][0]] = {'step': torch.ones(())}
            if self.corrupt_optimizer == 'groups':
                instance.param_groups[0]['params'] = groups[0]['params'][:-1]
            if self.corrupt_optimizer == 'defaults':
                instance.defaults['foreach'] = True
            if self.corrupt_optimizer == 'semantics':
                instance.defaults['decoupled_weight_decay'] = False

        for name in ('Adam', 'AdamW'):
            cls = type(name, (), {'__init__': test_constructor})
            self.classes[name] = cls
            monkeypatch.setattr(torch.optim, name, cls)
        monkeypatch.setattr(tuning, 'build', construct)
        monkeypatch.setattr(self.model, 'load_state_dict', strict_load)
        monkeypatch.setattr(self.model, 'to', move)
        monkeypatch.setattr(self.model, 'forward', lambda *a, **k: pytest.fail('model forward'))

    def runtime(self, fit: FitSpec, raw: bytes | None = None,
                expected: dict[str, Any] | None = None, *, evidence: dict[str, Any] | None = None,
                owner_source: dict[str, str] | None = None,
                pools: dict[str, Any] | None = None) -> tuning.TuningRuntime:
        meta = source_metadata()
        raw = encode(meta, self.state) if raw is None else raw
        return tuning.TuningRuntime(TUNING, fit, lambda: None, source_raw=raw,
            source_metadata=meta if expected is None else expected,
            source_evidence=_source_evidence(raw) if evidence is None else evidence,
            owner_source=dict(OWNER_SOURCE) if owner_source is None else owner_source,
            pools=_replay_provenance() if pools is None else pools)


@pytest.mark.parametrize(('fit', 'name', 'amsgrad', 'wd'), [
    (LR_CANDIDATES[0], 'Adam', False, .0),
    (optimizer_candidates(1e-4)[0], 'Adam', True, .0),
    (optimizer_candidates(1e-4)[1], 'AdamW', False, .0125),
    (optimizer_candidates(1e-4)[2], 'AdamW', False, .1),
])
def test_full_strict_load_precedes_device_and_fresh_optimizer_with_actual_witness(
        fit: FitSpec, name: str, amsgrad: bool, wd: float, format_schema: SinglePairM,
        monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    runtime = h.runtime(fit)
    assert h.events == ['schema', 'strict-load', 'device', name]
    kwargs = dict(lr=.0001, betas=(.9, .999), eps=1e-8, weight_decay=wd,
        amsgrad=amsgrad, foreach=None, fused=None)
    assert h.kwargs_at_constructor == kwargs
    expected_names = [[key for key, param in h.parameters.items() if param.requires_grad and param.ndim >= 2],
                      [key for key, param in h.parameters.items() if param.requires_grad and param.ndim <= 1]]
    assert 'scalar_fixture' in expected_names[1]
    assert all('frozen_fixture' not in names for names in expected_names)
    for group, names, group_name, decay in zip(h.groups_at_constructor, expected_names,
            ('ndim_ge_2', 'ndim_le_1'), (wd, 0.), strict=True):
        assert group['name'] == group_name and group['weight_decay'] == decay
        assert [id(p) for p in group['params']] == [id(h.parameters[key]) for key in names]
    actual = type(h.instance)
    defaults = dict(kwargs, betas=[.9, .999], maximize=False, capturable=False, differentiable=False,
        decoupled_weight_decay=name == 'AdamW')
    evidence = runtime.optimizer_evidence()
    assert evidence == dict(class_module=actual.__module__, class_name=actual.__qualname__,
        torch_version=str(torch.__version__), defaults=defaults, groups=[
            dict(name=group_name, parameter_names=names, options=dict(defaults, weight_decay=decay))
            for names, group_name, decay in zip(expected_names, ('ndim_ge_2', 'ndim_le_1'),
                                               (wd, 0.), strict=True)],
        initial_state_entries=0, initial_step=0)
    evidence['groups'][0]['parameter_names'].clear()
    assert runtime.optimizer_evidence()['groups'][0]['parameter_names'] == expected_names[0]
    assert runtime.metadata()[SLOT]['geometry'] == GEOMETRY
    assert runtime.read_tables()['SPECK']['word']['sha256'] == GEOMETRY['speck_word']


@pytest.mark.parametrize('fault', ['metadata-source', 'metadata-task', 'metadata-geometry',
    'metadata-upstream', 'metadata-extra', 'schema1', 'generic-slot', 'keys-missing', 'keys-extra',
    'shape', 'dtype', 'nonfinite', 'fixed-buffer'])
def test_bad_checkpoint_fails_before_any_weight_copy_device_or_optimizer(
        fault: str, format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    before = {k: v.clone() for k, v in h.model.state_dict().items()}
    meta = source_metadata()
    state = dict(h.state)
    key = next(reversed(h.parameters))
    tensor = state[key]
    if fault == 'keys-missing':
        state.pop(key)
    elif fault == 'keys-extra':
        state['extra'] = tensor
    elif fault == 'shape':
        state[key] = tensor.unsqueeze(0)
    elif fault == 'dtype':
        state[key] = tensor.double()
    elif fault == 'nonfinite':
        state[key] = torch.full_like(tensor, float('nan'))
    elif fault == 'fixed-buffer':
        state['speck_word'] = state['speck_word'].clone()
        state['speck_word'][0, 0] += 1
    else:
        if fault == 'metadata-source':
            meta['source'] = {'artificial/other.py': 'f' * 64}
        elif fault == 'metadata-task':
            meta['task']['rounds'] = 7
        elif fault == 'metadata-geometry':
            meta['geometry']['speck_word'] = '1' * 64
        elif fault == 'metadata-upstream':
            meta['upstream_sha256'] = '0' * 64
        elif fault == 'metadata-extra':
            meta['optimizer'] = {}
        elif fault == 'schema1':
            meta['schema'] = 1
        elif fault == 'generic-slot':
            meta['slot'] = 'M-best'
    with pytest.raises(ValueError):
        h.runtime(LR_CANDIDATES[0], encode(meta, state))
    assert h.events == ['schema']
    assert all(torch.equal(h.model.state_dict()[k], v) for k, v in before.items())


@pytest.mark.parametrize('fault', ['schema', 'family', 'slot', 'geometry', 'upstream_sha256'])
def test_runtime_rejects_self_consistent_but_wrong_r6_expected_metadata(
        fault: str, format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    meta = source_metadata()
    meta[fault] = {'schema': 1, 'family': 'four-single-M', 'slot': 'M-best',
                   'geometry': {}, 'upstream_sha256': '0' * 64}[fault]
    with pytest.raises(ValueError):
        h.runtime(LR_CANDIDATES[0], encode(meta, h.state), meta)
    assert 'strict-load' not in h.events
    assert h.instance is None


@pytest.mark.parametrize('fault', ['state', 'groups', 'defaults', 'semantics'])
def test_runtime_refuses_untruthful_optimizer_configuration(
        fault: str, format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    h.corrupt_optimizer = fault
    with pytest.raises(ValueError):
        h.runtime(optimizer_candidates(1e-4)[1])
    assert h.events == ['schema', 'strict-load', 'device', 'AdamW']


def test_explicit_source_bytes_and_same_fit_live_reload_preserve_model_and_optimizer(
        tmp_path: Path, format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    fit = final_fit(optimizer_candidates(1e-4)[1])
    raw = encode(source_metadata(), h.state)
    pin, _, _ = source_archive(tmp_path, raw)
    source = load_weight_source(lambda: None, pin=pin, source_sha256=SOURCE_SHA)
    monkeypatch.setattr(Path, 'open', lambda *a, **k: pytest.fail('runtime source I/O'))
    runtime = h.runtime(fit, source.raw, source.metadata, evidence=source.evidence)
    expected = {k: (torch.full_like(v, .25) if k in h.parameters else v)
                for k, v in h.state.items()}
    params = dict(h.model.named_parameters())
    optimizer_entry: dict[str, Tensor] = {'step': torch.tensor(42.),
        'exp_avg': torch.full_like(params['scalar_fixture'], .5)}
    h.instance.state[params['scalar_fixture']] = optimizer_entry
    h.instance.param_groups[0]['lr'] = 0.000032
    pools = _replay_provenance()
    new_source = dict(OWNER_SOURCE)
    identity = runtime.checkpoint_identity(new_source, pools, epoch=2, score=.25)
    assert identity == dict(schema=2, method=TUNING.method, run_id=TUNING.run_id,
        recipe=TUNING.to_dict(), source=new_source, backend='ciphers', slot='M-final-best',
        epoch=2, score=.25, family='speck64-tuning-M', task=vars(TUNING.tasks[0]),
        fit=fit.to_dict(), pools=pools, geometry=GEOMETRY, r6_source=source.evidence)
    assert identity['r6_source']['checkpoint'] == dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
    assert identity['r6_source']['checkpoint']['sha256'] != TUNING.weight_source.checkpoint.sha256
    for p in params.values():
        p.detach().fill_(.25)
    saved = runtime.checkpoint(SLOT, identity)
    for p in params.values():
        p.detach().fill_(.375)
    with pytest.raises(ValueError):
        runtime.reload_live(SLOT, source.raw, source.metadata)
    bad = dict(expected)
    bad['frozen_fixture'] = bad['frozen_fixture'].double()
    with pytest.raises(ValueError):
        runtime.reload_live(SLOT, encode(identity, bad), identity)
    assert all(torch.equal(p, torch.full_like(p, .375)) for p in params.values())
    proof = runtime.reload_live(SLOT, saved, identity)
    assert proof == dict(fit=fit.to_dict(), checkpoint_slot='M-final-best',
        checkpoint_sha256=sha256(saved).hexdigest(), checkpoint_bytes=len(saved), epoch=2,
        dev_bce=.25, model_preserved=True, optimizer_preserved=True, optimizer_rebuilt=False,
        optimizer_rewound=False, parameter_bindings_preserved=True,
        optimizer_signature_before=proof['optimizer_signature_after'],
        optimizer_signature_after=proof['optimizer_signature_before'], parameters_with_state=1,
        parameters_without_state=sum(p.requires_grad for p in params.values()) - 1)
    assert len(proof['optimizer_signature_before']) == 64
    assert h.events == ['schema', 'strict-load', 'device', 'AdamW']
    assert not h.model.training
    assert all(p is dict(h.model.named_parameters())[k] for k, p in params.items())
    assert all(torch.equal(expected[k], value) for k, value in h.model.state_dict().items())
    assert h.instance.param_groups[0]['lr'] == 0.000032
    assert h.instance.state[params['scalar_fixture']] is optimizer_entry
    assert float(optimizer_entry['step']) == 42.
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    runtime.release()
    assert runtime.metadata() == {}


def test_live_reload_refuses_optimizer_mutation_even_if_weights_loaded(
        format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    runtime = h.runtime(final_fit(LR_CANDIDATES[0]))
    meta = runtime.checkpoint_identity(dict(OWNER_SOURCE), _replay_provenance(), epoch=1, score=.3)
    raw = runtime.checkpoint(SLOT, meta)
    step = torch.zeros(())
    h.instance.state[h.parameters['scalar_fixture']] = {'step': step}

    def corrupt_live_reload(model: SinglePairM, data: bytes, expected: dict[str, object]) -> None:
        load_live_state(model, data, expected)
        step.fill_(1.)

    monkeypatch.setattr(tuning, 'load_live_state', corrupt_live_reload)
    with pytest.raises(ValueError, match='LIVE_RELOAD_MUTATED_OPTIMIZER'):
        runtime.reload_live(SLOT, raw, meta)
    assert h.events == ['schema', 'strict-load', 'device', 'Adam']


@pytest.mark.parametrize('fault', ['source', 'train', 'dev'])
def test_checkpoint_identity_rejects_rebinding(fault: str, format_schema: SinglePairM,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    runtime = h.runtime(final_fit(LR_CANDIDATES[0]))
    source, pools = dict(OWNER_SOURCE), _replay_provenance()
    runtime.checkpoint_identity(source, pools, epoch=1, score=.3)
    if fault == 'source':
        source['artificial/tuning.py'] = '8' * 64
    elif fault == 'train':
        pools['SPECK']['train']['digest'] = '8' * 64
    else:
        pools['SPECK']['dev']['source_record']['dev']['sha256'] = '8' * 64
    with pytest.raises(ValueError, match='IDENTITY'):
        runtime.checkpoint_identity(source, pools, epoch=1, score=.3)


@pytest.mark.parametrize('fault', ['source', 'train', 'dev', 'r6-sha', 'r6-owner-pin'])
@pytest.mark.parametrize('entry', ['checkpoint', 'reload'])
def test_checkpoint_and_live_reload_refuse_substituted_provenance(
        fault: str, entry: str, format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    runtime = h.runtime(final_fit(LR_CANDIDATES[0]))
    meta = runtime.checkpoint_identity(dict(OWNER_SOURCE), _replay_provenance(), epoch=1, score=.3)
    if fault == 'source':
        meta['source']['artificial/tuning.py'] = '8' * 64
    elif fault == 'train':
        meta['pools']['SPECK']['train']['digest'] = '8' * 64
    elif fault == 'dev':
        meta['pools']['SPECK']['dev']['source_record']['record']['sha256'] = '8' * 64
    elif fault == 'r6-sha':
        meta['r6_source']['checkpoint']['sha256'] = TUNING.weight_source.checkpoint.sha256
    else:
        meta['r6_source']['record']['sha256'] = '8' * 64
    if entry == 'checkpoint':
        with pytest.raises(ValueError, match='IDENTITY'):
            runtime.checkpoint(SLOT, meta)
    else:
        # Re-encode matching metadata and valid replacement tensors. A strict
        # codec would accept this pair if the runtime treats it as its own identity.
        altered = dict(h.state, scalar_fixture=torch.full_like(h.state['scalar_fixture'], .75))
        with pytest.raises(ValueError, match='IDENTITY'):
            runtime.reload_live(SLOT, encode(meta, altered), meta)
        assert float(h.parameters['scalar_fixture'].detach()) == .125


@pytest.mark.parametrize('fault', ['raw', 'checkpoint-size', 'checkpoint-sha', 'old-source',
                                  'source-ref', 'upstream', 'empty-pools', 'ref-only', 'origin',
                                  'ref', 'groups', 'namespace', 'owner-ref', 'train-file', 'dev-digest',
                                  'both-pin-copies', 'record-only'])
def test_constructor_refuses_unbound_inputs_before_copy(
        fault: str, format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    metadata = source_metadata()
    raw = encode(metadata, h.state)
    evidence, pools = _source_evidence(raw), _replay_provenance()
    if fault == 'raw':
        raw = encode(metadata, dict(h.state, scalar_fixture=torch.full_like(h.state['scalar_fixture'], .75)))
        assert len(raw) == evidence['checkpoint']['bytes']
    elif fault in ('checkpoint-size', 'checkpoint-sha'):
        pin_key, pin_value = ('bytes', len(raw) - 1) if fault == 'checkpoint-size' else ('sha256', '6' * 64)
        evidence['checkpoint'][pin_key] = pin_value
    elif fault == 'old-source':
        evidence['source_sha256'] = '6' * 64
    elif fault == 'source-ref':
        evidence['checkpoint_ref'] = 'model/M-best.pt'
    elif fault == 'upstream':
        evidence['upstream_sha256'] = '6' * 64
    elif fault == 'empty-pools':
        pools.clear()
    elif fault == 'ref-only':
        pools['SPECK']['train'] = {'ref': 'dataset/train-SPECK.npz'}
    else:
        train, dev = (pools['SPECK'][split] for split in ('train', 'dev'))
        changes: dict[str, tuple[dict[str, Any], str, Any]] = {
            'origin': (train, 'origin', 'fresh'),
            'ref': (train, 'ref', 'model/M-best.pt'),
            'groups': (dev, 'groups', 999_999),
            'namespace': (dev, 'namespace', TUNING.namespace),
            'owner-ref': (dev['source_record'], 'record_ref', 'dataset/test-SPECK.npz'),
            'train-file': (train, 'sha256', '6' * 64),
            'dev-digest': (dev, 'digest', '6' * 64),
            'record-only': (train, 'source_record', {'record': train['source_record']['record']}),
        }
        if fault == 'both-pin-copies':
            train['sha256'] = '6' * 64
            for entry in (train, dev):
                entry['source_record']['train']['sha256'] = '6' * 64
        else:
            target, key, value = changes[fault]
            target[key] = value
    with pytest.raises(ValueError, match='BINDING'):
        tuning.TuningRuntime(TUNING, LR_CANDIDATES[0], lambda: None, source_raw=raw,
            source_metadata=metadata, source_evidence=evidence, owner_source=dict(OWNER_SOURCE), pools=pools)
    assert h.events == []


def test_checkpoint_binding_is_independent_of_mutable_inputs_and_metadata(
        format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(format_schema, monkeypatch)
    raw = encode(source_metadata(), h.state)
    evidence = _source_evidence(raw)
    source, pools = dict(OWNER_SOURCE), _replay_provenance()
    runtime = h.runtime(final_fit(LR_CANDIDATES[0]), raw, evidence=evidence,
                        owner_source=source, pools=pools)
    identity = runtime.checkpoint_identity(source, pools, epoch=1, score=.3)
    original = deepcopy(identity)
    source['artificial/tuning.py'] = '3' * 64
    pools['SPECK']['train']['source_record']['train']['sha256'] = '3' * 64
    evidence['checkpoint']['sha256'] = '3' * 64
    identity['geometry'].clear()
    identity['r6_source']['record'].clear()
    rebuilt = runtime.checkpoint_identity(dict(OWNER_SOURCE), _replay_provenance(), epoch=1, score=.3)
    assert rebuilt == original
    with pytest.raises(ValueError, match='IDENTITY'):
        runtime.checkpoint(SLOT, identity)
    assert runtime.checkpoint(SLOT, rebuilt)


def test_scaled_replay_reader_provenance_binds_to_runtime_checkpoint(
        tmp_path: Path, format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    old, _, train = _archive(tmp_path)
    recipe = replace(TUNING, training=replace(old.training, epochs=TUNING.training.epochs))
    fit = LR_CANDIDATES[0]
    view = replace(fit_recipe(recipe, fit), pool_source=old.pool_source)
    with pytest.raises(ValueError, match='CONFIG_EXACT'):
        official(replace(TUNING, pool_source=old.pool_source), TUNING.run_id)
    monkeypatch.setattr(np.random, 'default_rng', ArtificialRng)
    reader = fit_reader(view, lambda: None)
    dev, pools = reader.bind(lambda cipher: None)
    assert pools['SPECK']['train']['groups'] == 36
    assert pools['SPECK']['train']['digest'] == train.digest
    assert pools['SPECK']['dev']['groups'] == dev['SPECK'].groups == 4

    h = Harness(format_schema, monkeypatch)
    metadata = source_metadata()
    raw = encode(metadata, h.state)
    evidence = _source_evidence(raw)
    monkeypatch.setattr(Path, 'open', lambda *a, **k: pytest.fail('runtime source I/O'))
    with pytest.raises(ValueError, match='REPLAY_PROVENANCE_BINDING'):
        tuning.TuningRuntime(recipe, fit, lambda: None, source_raw=raw, source_metadata=metadata,
            source_evidence=evidence, owner_source=dict(OWNER_SOURCE), pools=pools)
    assert h.events == []
    runtime = tuning.TuningRuntime(recipe, fit, lambda: None, source_raw=raw,
        source_metadata=metadata, source_evidence=evidence, owner_source=dict(OWNER_SOURCE),
        pools=pools, replay_view=view)
    assert h.events == ['schema', 'strict-load', 'device', 'Adam']
    assert runtime.contract is view and runtime.recipe == view.streams

    reader.activate()
    batch = reader.train(runtime.contract.tasks[0], 0)
    assert (batch.split, batch.index, batch.groups, batch.namespace) == ('train', 0, 4, view.namespace)
    reader.release_train()
    identity = runtime.checkpoint_identity(dict(OWNER_SOURCE), pools, epoch=1, score=.3)
    saved = runtime.checkpoint(SLOT, identity)
    written = torch.load(io.BytesIO(saved), map_location='cpu', weights_only=True)['metadata']
    assert written['recipe'] == recipe.to_dict()
    assert written['pools'] == pools
    assert written['r6_source']['checkpoint']['sha256'] == sha256(raw).hexdigest()
    proof = runtime.reload_live(SLOT, saved, identity)
    assert proof['checkpoint_sha256'] == sha256(saved).hexdigest()
    assert h.events == ['schema', 'strict-load', 'device', 'Adam']


@pytest.mark.parametrize('fault', ['type', 'fit', 'task', 'namespace', 'training', 'optimizer', 'method'])
def test_changed_private_replay_view_fails_before_model_construction(
        fault: str, format_schema: SinglePairM, monkeypatch: pytest.MonkeyPatch) -> None:
    fit = LR_CANDIDATES[0]
    view = fit_recipe(TUNING, fit)
    wrong: Any = {
        'type': SpeckRecipe(),
        'fit': replace(view, fit=LR_CANDIDATES[1]),
        'task': replace(view, tasks=(replace(view.tasks[0], rounds=6),)),
        'namespace': replace(view, namespace=TUNING.namespace),
        'training': replace(view, training=replace(view.training, batches_per_epoch=9)),
        'optimizer': replace(view, fit=replace(fit, optimizer=replace(fit.optimizer, eps=0.1))),
        'method': replace(view, method=SPECK_R7_DIFFALIGN.method),
    }[fault]
    h = Harness(format_schema, monkeypatch)
    metadata = source_metadata()
    raw = encode(metadata, h.state)
    with pytest.raises(ValueError, match='REPLAY_VIEW_IDENTITY'):
        tuning.TuningRuntime(TUNING, fit, lambda: None, source_raw=raw, source_metadata=metadata,
            source_evidence=_source_evidence(raw), owner_source=dict(OWNER_SOURCE),
            pools=_replay_provenance(), replay_view=wrong)
    assert h.events == []
