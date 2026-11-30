"""Weights-only 6→8 and source-pool replay, exclusively synthetic local evidence."""
from __future__ import annotations

import io
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from typing import Any, cast
from zipfile import ZipFile

import numpy as np
import pytest
from plugin_isolation import forbidden

CONFIG = Path('configs/innovation1-speck64-single-pair-r8-warm6.json')
RUN_ID = 'innovation1-speck64-single-pair-r8-warm6-20261130-01'
ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-warm6-01'
NAMESPACE = 'innovation1-speck64-single-pair-v1-20261130-r8-warm6'
SOURCE = {'artificial/source.py': 'a' * 64}


def test_warm_check_counts_and_exact_admission(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    # Catches regenerated/copied TRAIN/DEV, a second fit, or unpinned launch overrides.
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.four_single import speck_config as config
    from cipher_lab_plugins.innovation1.four_single.config import estimate

    from cipher_lab.artifacts import RunStore

    assert CONFIG.is_file(), 'missing approved warm6 exact configuration'
    assert cli.main(['check', '--config', str(CONFIG)]) == 0
    checked = json.loads(capsys.readouterr().out)
    recipe = load_config(CONFIG)
    assert recipe is config.SPECK_R8_WARM6
    assert checked['scope'] == 'STATIC_ONLY_NO_DEVICE_ADMISSION'
    value = checked['recipe']
    assert value == recipe.to_dict()
    assert (value['run_id'], value['output_root'], value['namespace']) == (RUN_ID, ROOT, NAMESPACE)
    assert value['tasks'] == [{'cipher': 'SPECK', 'rounds': 8, 'difference': 0x8080000000}]
    assert value['training'] == dict(epochs=10, batches_per_epoch=1800, batch_groups=5000,
        dev_groups=1_000_000, test_groups=262144, eval_batch_groups=512, pairs_per_group=1,
        gradient_accumulation=1, retries=0)
    n = checked['estimate']
    assert [n[k] for k in ('fits', 'retries', 'optimizer_updates', 'train_rows', 'forward_rows',
        'fresh_pool_real_blocks', 'test_real_blocks', 'real_blocks', 'null_words',
        'batch_artifacts', 'registered_artifacts')] == [
            1, 0, 18000, 90000000, 100262144, 0, 524288, 524288, 0, 80, 82]
    assert estimate(recipe) == n
    assert n['panel_bound_bytes'] < 9 * 2**20
    init = value['initialization']
    assert init['protocol'] == 'strict-pinned-state-only-v1'
    assert init['optimizer'] == 'fresh-Adam'
    assert init['source']['record'] == dict(bytes=27277,
        sha256='1f34276179996501187b627f71f8c3aa655734d7fb5263536ec0057e329f9ded')
    assert init['source']['model'] == dict(bytes=4419245,
        sha256='4fc7694596630f70982ecb2b844666076415f7802b1a59f83bc7987c272c4397')
    assert init['source']['release'] == 'be26f58c9256f8155ef49086eca3eca25cd6d525'
    data = value['data']['SPECK']
    assert data['namespace'] == data['shuffle_namespace'] == (
        'innovation1-speck64-single-pair-v1-20261130-r8-diffalign')
    assert data['shuffle_seed'] == 26111743
    assert data['test_namespace'] == NAMESPACE and data['test_domain'] == 'test'
    assert data['source']['record'] == dict(bytes=38954,
        sha256='df41369af222589eaa0305fc4a030b0a1823c6c946aab0e19d419f16addd9502')
    assert data['source']['train'] == dict(bytes=153017420,
        sha256='7f1384eace44ee3e83e65060f75d1011362142175b6cc6a97595dc33617f0907')
    assert data['source']['dev'] == dict(bytes=17017418,
        sha256='b749d5bede9d52a739cadf5a0c63f882d95296482502451b98f2773b7076d7aa')
    assert data['source']['train_digest'] == (
        '00f70cf76c25477e0f17dbf258179402a66ea26d467bc046d6a894d70c2b4d4a')
    assert data['source']['dev_digest'] == (
        'c9411be9bb65b9a391cb4d417d0bd2d5635dfd3f66dcfb00158fd5bf02d9a319')
    config.validate_launch(PureWindowsPath(ROOT), value['gpu_uuid'], recipe=recipe)
    monkeypatch.setattr(RunStore, 'claim', forbidden)
    monkeypatch.setattr(application, 'make_resources', forbidden)
    monkeypatch.setattr(cli, 'validate_speck_launch', lambda root, gpu, *, recipe:
        config.validate_launch(PureWindowsPath(root), gpu, recipe=recipe))
    for root, ident in ((ROOT, config.SPECK.run_id), (config.SPECK.output_root, RUN_ID),
                        (config.SPECK_R8_DIFFALIGN.output_root, RUN_ID)):
        assert cli.main(['run', '--config', str(CONFIG), '--root', root, '--id', ident,
                         '--gpu-uuid', value['gpu_uuid']]) == 2
        capsys.readouterr()
    bad = tmp_path / 'override.json'
    assert recipe.initialization is not None
    for changed in (
        replace(recipe, initialization=None), replace(recipe, pool_source=None),
        replace(recipe, namespace=config.SPECK_R8_DIFFALIGN.namespace),
        replace(recipe, training=replace(recipe.training, epochs=9)),
        replace(recipe, initialization=replace(recipe.initialization, model=replace(
            recipe.initialization.model, sha256='0' * 64))),
    ):
        bad.write_text(json.dumps(changed.to_dict()), encoding='ascii')
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            load_config(bad)
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            config.official(changed, RUN_ID)
    # Old recipes must not silently acquire new lineage fields.
    assert 'initialization' not in config.SPECK.to_dict()
    assert 'initialization' not in config.SPECK_R8_DIFFALIGN.to_dict()


def test_warm_source_inventory_contains_both_mandatory_readers() -> None:
    # Missing source closure entries would leave execution code unhashed.
    from cipher_lab_plugins.innovation1.source import source_identity

    closure = source_identity()
    for name in ('speck_weights', 'speck_replay'):
        assert f'cipher_lab_plugins/innovation1/four_single/{name}.py' in closure


def test_warm_report_names_reuse_and_cross_difference_without_rescoring() -> None:
    # Catches reporting replayed 9M/1M as fresh 90万/10万 or implying paired TESTs.
    from cipher_lab_plugins.innovation1.four_single import speck_config as config
    from cipher_lab_plugins.innovation1.four_single.report import render

    assert hasattr(config, 'SPECK_R8_WARM6'), 'warm6 contract not implemented'
    recipe = config.SPECK_R8_WARM6.to_dict()
    saved: dict[str, Any] = dict(recipe=recipe, status='FAILED', summary={'reason': 'fixture'},
        counts={}, source=SOURCE, artifacts={}, run_id=RUN_ID, run_ref=f'data/{RUN_ID}/run.json',
        run_sha256='b' * 64)
    original = deepcopy(saved)
    files = render(saved)
    text = files['report.md'].decode()
    assert '900 万' in text and '100 万' in text
    assert '六轮' in text and '新 Adam' in text and '跨差分' in text
    assert '旧 TEST 不读取' in text and '非配对' in text
    assert saved == original


def _warm() -> Any:
    from cipher_lab_plugins.innovation1.four_single import speck_config

    assert hasattr(speck_config, 'SPECK_R8_WARM6'), 'warm6 contract not implemented'
    return speck_config.SPECK_R8_WARM6


def _pin(raw: bytes) -> Any:
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin

    return FilePin(len(raw), sha256(raw).hexdigest())


def _tiny_model() -> Any:
    import torch
    from torch import nn

    class Tiny(nn.Module):
        extra_fixed_buffers = frozenset({'speck_word'})

        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2))
            self.register_buffer('skinny_column', torch.tensor([[3, 4]], dtype=torch.int64))
            self.register_buffer('speck_word', torch.tensor([[5, 6]], dtype=torch.int64))
            self.shared = nn.Module()
            self.shared.stems = nn.ModuleDict({s: nn.Module() for s in ('local', 'word', 'nibble')})
            for stem in self.shared.stems.values():
                stem.register_buffer('indices', torch.tensor([[1, 2]], dtype=torch.int64))

    return Tiny()


def _info(split: str, groups: int, namespace: str, raw: bytes | None = None,
          digest: str = 'c' * 64) -> dict[str, Any]:
    return dict(origin='fresh', ref=f'dataset/{split}-SPECK.npz',
                bytes=(25 if split == 'test' else 17) * groups + 1500 if raw is None else len(raw),
                sha256='d' * 64 if raw is None else sha256(raw).hexdigest(),
                digest=digest, groups=groups, namespace=namespace)


def _owner(old: Any, pools: dict[str, Any], geometry: dict[str, str],
           model_raw: bytes = b'old model poison') -> dict[str, Any]:
    from cipher_lab_plugins.innovation1.four_single.speck_config import expected_tables

    best = dict(ref='model/M-best.pt', sha256=sha256(model_raw).hexdigest(), epoch=10,
                macro_dev_bce=.40120887767860547,
                routes={'SPECK': {'word': .5, 'nibble': .5}}, read_tables=expected_tables())
    artifacts = {info['ref']: dict(kind='dataset', bytes=info['bytes'], sha256=info['sha256'])
                 for info in pools['SPECK'].values()}
    artifacts['model/M-best.pt'] = dict(kind='model', **asdict(_pin(model_raw)))
    test = _info('test', old.training.test_groups, old.namespace)
    artifacts[test['ref']] = dict(kind='dataset', bytes=test['bytes'], sha256=test['sha256'])
    return dict(schema=2, run_id=old.run_id, recipe=old.to_dict(), source=SOURCE,
        environment=dict(python_implementation='CPython', python_version='3.12.15',
                         os='Linux', architecture='x86_64'),
        policy={}, counts={}, status='SUCCEEDED', artifacts=artifacts,
        summary=dict(method=old.method, backend_identity='ciphers', synthetic=False,
            scientific_validation=False, pool_status='READY', reason='COMPLETE', pools=pools,
            models={'M-best': dict(parameters=1087509, geometry=geometry)}, best=best,
            persisted_reload=deepcopy(best), test={'SPECK': dict(panel=test, scores=dict(
                groups=old.training.test_groups, accuracy=.5, bce=.7))}))


def _weight_archive(tmp_path: Path, fault: str = '') -> tuple[Any, Any, dict[str, Any], bytes]:
    import torch
    from cipher_lab_plugins.innovation1.checkpoint import encode
    from cipher_lab_plugins.innovation1.four_single.models import geometry
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK

    from cipher_lab.artifacts import _encode

    recipe = _warm()
    model = _tiny_model()
    pools = {'SPECK': {split: _info(split, groups, SPECK.namespace)
                      for split, groups in (('train', 900000), ('dev', 100000))}}
    expected = dict(schema=1, method=SPECK.method, run_id=SPECK.run_id, recipe=SPECK.to_dict(),
        source=SOURCE, backend='ciphers', slot='M-best', epoch=10, score=.40120887767860547,
        family='speck64-single-pair-M', pools=pools, geometry=geometry(model))
    metadata = deepcopy(expected)
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    state['weight'].fill_(7.)
    if fault.startswith('metadata-'):
        key = fault.removeprefix('metadata-')
        metadata[key] = {'wrong': '0' * 64} if key in ('source', 'pools', 'geometry') else 'wrong'
    if fault == 'missing-key':
        del state['weight']
    if fault == 'extra-key':
        state['extra'] = torch.zeros(1)
    if fault == 'shape':
        state['weight'] = torch.zeros(3)
    if fault == 'dtype':
        state['weight'] = state['weight'].double()
    if fault in ('nan', 'inf'):
        state['weight'][0] = float(fault)
    if fault.startswith('buffer-'):
        state[fault.removeprefix('buffer-')][0, 0] += 1
    raw = encode(metadata, state)
    owner = _owner(SPECK, pools, geometry(model), raw)
    if fault in ('status', 'reason', 'backend_identity', 'synthetic', 'pool_status'):
        if fault == 'status':
            owner['status'] = 'FAILED'
        else:
            owner['summary'][fault] = {'reason': 'NOT_COMPLETE', 'backend_identity': 'artificial',
                'synthetic': True, 'pool_status': 'PREPARING'}[fault]
    if fault == 'source-recipe':
        owner['recipe']['tasks'][0]['rounds'] = 8
    if fault == 'source-map':
        owner['source'] = {'artificial/other.py': 'b' * 64}
    if fault == 'source-pools':
        owner['summary']['pools']['SPECK']['train']['digest'] = 'e' * 64
    if fault == 'source-geometry':
        owner['summary']['models']['M-best']['geometry']['speck_word'] = '0' * 64
    if fault == 'persisted':
        owner['summary']['persisted_reload']['epoch'] = 9
    root = tmp_path / 'six-source'
    owner_path = root / 'data' / SPECK.run_id / 'run.json'
    model_path = root / 'models' / SPECK.run_id / 'M-best.pt'
    owner_path.parent.mkdir(parents=True)
    model_path.parent.mkdir(parents=True)
    owner_raw = _encode(owner)
    owner_path.write_bytes(owner_raw if fault != 'owner-hash' else owner_raw + b' ')
    model_path.write_bytes(raw if fault != 'model-hash' else raw[:-1] + bytes([raw[-1] ^ 1]))
    pin = replace(recipe.initialization, root=str(root), record=_pin(owner_raw), model=_pin(raw))
    return pin, model, expected, raw


def test_initialization_uses_original_six_identity_and_all_state(tmp_path: Path) -> None:
    # Replacing source expected metadata by target metadata must fail this round trip.
    import torch

    pin, model, expected, _ = _weight_archive(tmp_path)
    from cipher_lab_plugins.innovation1.four_single.speck_weights import load_initialization

    lineage = load_initialization(model, pin, lambda: None)
    assert torch.equal(model.weight, torch.full((2,), 7.))
    assert lineage == dict(protocol='strict-pinned-state-only-v1', status='LOADED_STRICT',
        source=asdict(pin), source_metadata=expected, before_optimizer=True,
        optimizer='fresh-Adam', optimizer_state_inherited=False)
    assert lineage['source_metadata']['recipe']['tasks'][0]['rounds'] == 6
    assert lineage['source_metadata']['run_id'] != RUN_ID


@pytest.mark.parametrize('fault', [
    'owner-hash', 'model-hash', 'status', 'reason', 'backend_identity', 'synthetic',
    'pool_status', 'source-recipe', 'source-map', 'source-pools', 'source-geometry', 'persisted',
    'metadata-recipe', 'metadata-source', 'metadata-run_id', 'metadata-pools', 'metadata-geometry',
    'metadata-score', 'missing-key', 'extra-key', 'shape', 'dtype', 'nan', 'inf',
    'buffer-speck_word', 'buffer-skinny_column', 'buffer-shared.stems.local.indices',
    'buffer-shared.stems.word.indices', 'buffer-shared.stems.nibble.indices',
])
def test_bad_initialization_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         fault: str) -> None:
    # No corrupt/misidentified source may fall back to random parameters or weaken the codec.
    import torch

    pin, model, _, _ = _weight_archive(tmp_path, fault)
    from cipher_lab_plugins.innovation1.four_single import speck_weights

    original = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    if fault in ('owner-hash', 'status', 'reason', 'backend_identity', 'synthetic',
                 'pool_status', 'source-recipe', 'source-geometry', 'persisted'):
        original_open = Path.open

        def no_weight_read(path: Path, *args: Any, **kwargs: Any) -> Any:
            assert path.suffix != '.pt', 'invalid owner must be rejected before weight access'
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'open', no_weight_read)
    with pytest.raises(speck_weights.WeightSourceError):
        speck_weights.load_initialization(model, pin, lambda: None)
    assert all(torch.equal(tensor, model.state_dict()[name]) for name, tensor in original.items())


@pytest.mark.parametrize('fault', [False, True], ids=['load-once', 'invalid-source'])
def test_runtime_initializes_before_adam_and_restore_never_reinitializes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: bool) -> None:
    # Moving warm initialization into _build/restore or after add_adam breaks this lifecycle.
    import torch
    from cipher_lab_plugins.innovation1.four_single import runtime as base
    from cipher_lab_plugins.innovation1.four_single import speck_weights
    from cipher_lab_plugins.innovation1.four_single.speck_runtime import SpeckRuntime
    from cipher_lab_plugins.innovation1.models import TorchRuntime

    recipe = _warm()
    pin, model, expected, _ = _weight_archive(tmp_path, 'model-hash' if fault else '')
    recipe = replace(recipe, initialization=pin)
    events: list[str] = []
    load = speck_weights.load_initialization

    def initialize(current: Any, source: Any, check: Callable[[], None]) -> dict[str, Any]:
        assert not obj.optimizers and current is model
        events.append('source')
        return load(current, source, check)

    def build(self: Any) -> Any:
        events.append('build')
        return model if events == ['build'] else _tiny_model()

    def adam(self: Any, slot: str) -> None:
        assert events == ['build', 'source']
        assert torch.equal(self.models[slot].weight, torch.full((2,), 7.))
        events.append('fresh-Adam')
        self.optimizers[slot] = object()  # no optimizer construction or steps

    monkeypatch.setattr(base, 'DEVICE', 'cuda:0')
    monkeypatch.setattr(SpeckRuntime, '_build', build)
    monkeypatch.setattr(speck_weights, 'load_initialization', initialize)
    monkeypatch.setattr(TorchRuntime, 'add_adam', adam)
    original_init = TorchRuntime.__init__

    def cpu_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self.device = torch.device('cpu')

    monkeypatch.setattr(TorchRuntime, '__init__', cpu_init)
    obj = SpeckRuntime.__new__(SpeckRuntime)
    if fault:
        with pytest.raises(speck_weights.WeightSourceError):
            SpeckRuntime.__init__(obj, recipe, lambda: None)
        assert events == ['build', 'source'] and not obj.optimizers
        return
    SpeckRuntime.__init__(obj, recipe, lambda: None)
    assert events == ['build', 'source', 'fresh-Adam']
    assert obj.initialization is not None
    assert obj.initialization['source_metadata'] == expected
    from cipher_lab_plugins.innovation1.checkpoint import encode
    from cipher_lab_plugins.innovation1.four_single.models import geometry

    identity: dict[str, Any] = dict(geometry=geometry(model), initialization=obj.initialization)
    state = model.state_dict()
    state['weight'] = torch.full((2,), 9.)
    raw = encode(identity, state)
    obj.models.clear()
    obj.optimizers.clear()
    monkeypatch.setattr(speck_weights, 'load_initialization', forbidden)
    obj.restore('M-best', raw, identity)
    assert events == ['build', 'source', 'fresh-Adam', 'build']
    assert torch.equal(cast(Any, obj.models['M-best']).weight, torch.full((2,), 9.))
    obj.models.clear()
    with pytest.raises(ValueError, match='CHECKPOINT_INVALID'):
        obj.restore('M-best', raw, dict(identity, initialization={'forged': True}))


def _batch(groups: int, split: str, namespace: str, offset: int = 0) -> Any:
    from cipher_lab_plugins.innovation1.single_train.data import PairBatch

    x = (np.arange(groups * 16, dtype=np.uint16) + offset).astype(np.uint8).reshape(-1, 1, 2, 8)
    y = np.tile(np.array([[0], [1]], np.uint8), (groups // 2, 1))
    return PairBatch(x, y, split, 0, namespace)


def _pool_archive(tmp_path: Path, fault: str = '') -> tuple[Any, Any, dict[Path, bytes]]:
    from cipher_lab_plugins.innovation1.four_single.data import encode_panel
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R8_DIFFALIGN

    from cipher_lab.artifacts import _encode

    recipe = _warm()
    tr = replace(recipe.training, epochs=3, batches_per_epoch=9, batch_groups=4,
                 dev_groups=4, test_groups=8, eval_batch_groups=4)
    recipe = replace(recipe, training=tr)
    old = replace(SPECK_R8_DIFFALIGN, training=replace(tr, epochs=10))
    root = tmp_path / 'eight-source'
    base = root / 'data' / old.run_id
    (base / 'dataset').mkdir(parents=True)
    pools: dict[str, Any] = {'SPECK': {}}
    original: dict[Path, bytes] = {}
    train = None
    for split, groups in (('train', 36), ('dev', 4)):
        panel = _batch(groups, split, old.namespace)
        raw = encode_panel(panel, old.tasks[0], old, SOURCE, 'ciphers')
        if split == 'dev' and fault in ('metadata', 'dtype', 'shape', 'digest', 'labels'):
            with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
                meta = json.loads(saved['metadata'].tobytes())
                arrays = {k: saved[k] for k in saved.files if k != 'metadata'}
            if fault == 'metadata':
                meta['recipe']['tasks'][0]['rounds'] = 6
            if fault == 'dtype':
                arrays['ciphertext'] = arrays['ciphertext'].astype(np.int64)
            if fault == 'shape':
                arrays['ciphertext'] = arrays['ciphertext'][:, :, :, :4]
            if fault == 'digest':
                arrays['ciphertext'] = arrays['ciphertext'][::-1].copy()
            if fault == 'labels':
                arrays['labels'] = arrays['labels'][::-1].copy()
            stream = io.BytesIO()
            np.savez(stream, metadata=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)
            raw = stream.getvalue()
        path = base / 'dataset' / f'{split}-SPECK.npz'
        path.write_bytes(raw + b' ' if split == 'dev' and fault == 'array-hash' else raw)
        if split == 'dev' and fault == 'missing':
            path.unlink()
        else:
            original[path] = path.read_bytes()
        pools['SPECK'][split] = _info(split, groups, old.namespace, raw, panel.digest)
        if split == 'train':
            train = panel
    owner = _owner(old, pools, {'artificial-buffer': 'e' * 64})
    if fault == 'owner-recipe':
        owner['recipe']['namespace'] = recipe.namespace
    if fault == 'owner-status':
        owner['status'] = 'FAILED'
    if fault == 'owner-persisted':
        owner['summary']['persisted_reload']['epoch'] = 9
    if fault == 'owner-pool':
        owner['summary']['pools']['SPECK']['dev']['digest'] = 'f' * 64
    raw = _encode(owner)
    path = base / 'run.json'
    path.write_bytes(raw + b' ' if fault == 'owner-hash' else raw)
    original[path] = path.read_bytes()
    source = replace(recipe.pool_source, root=str(root), record=_pin(raw),
        train=_pin(original[base / 'dataset/train-SPECK.npz']),
        dev=_pin(encode_panel(_batch(4, 'dev', old.namespace), old.tasks[0], old,
                              SOURCE, 'ciphers')),
        train_digest=pools['SPECK']['train']['digest'],
        dev_digest=_batch(4, 'dev', old.namespace).digest)
    if fault in ('metadata', 'dtype', 'shape', 'digest', 'labels'):
        source = replace(source, dev=_pin(original[base / 'dataset/dev-SPECK.npz']))
    return replace(recipe, pool_source=source), train, original


def _guard_source_files(monkeypatch: pytest.MonkeyPatch, root: Path,
                        opened: list[str] | None = None) -> None:
    original = Path.open

    def read_only(path: Path, mode: str = 'r', *args: Any, **kwargs: Any) -> Any:
        if path.is_relative_to(root):
            assert mode in ('r', 'rb'), 'source must remain read-only'
            assert path.suffix != '.pt' and not path.name.startswith('test-')
            if opened is not None:
                opened.append(path.name)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', read_only)
    original_member = ZipFile.open

    def no_logits(self: ZipFile, member: Any, *args: Any, **kwargs: Any) -> Any:
        mode = args[0] if args else kwargs.get('mode', 'r')
        assert mode != 'r' or getattr(member, 'filename', member) != 'logits.npy'
        return original_member(self, member, *args, **kwargs)

    monkeypatch.setattr(ZipFile, 'open', no_logits)


def test_pool_reader_replays_original_shuffle_and_never_opens_model_or_test(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Using the new target namespace/seed for epoch shuffle changes these exact batches.
    recipe, train, original = _pool_archive(tmp_path)
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R8_DIFFALIGN
    from cipher_lab_plugins.innovation1.four_single.speck_replay import SpeckReplay
    from cipher_lab_plugins.innovation1.single_train.data import FixedPairReplay, Provider

    monkeypatch.setattr(Provider, '__init__', forbidden)
    opened: list[str] = []
    _guard_source_files(monkeypatch, Path(recipe.pool_source.root), opened)
    reader = SpeckReplay(recipe, lambda: None)
    with pytest.raises(ValueError, match='POOL'):
        reader.train(recipe.tasks[0], 0)
    dev, refs = reader.bind(lambda name: None)
    assert opened == ['run.json', 'train-SPECK.npz', 'dev-SPECK.npz']
    assert not dev['SPECK'].ciphertext.flags.writeable
    assert not dev['SPECK'].labels.flags.writeable
    reader.activate()
    reference = FixedPairReplay(train, recipe.training, SPECK_R8_DIFFALIGN.streams,
        SPECK_R8_DIFFALIGN.tasks[0], SPECK_R8_DIFFALIGN.namespace, lambda: None)
    target_shuffle = FixedPairReplay(train, recipe.training, recipe.streams, recipe.tasks[0],
                                     recipe.namespace, lambda: None)
    actual = [reader.train(recipe.tasks[0], cycle).digest for cycle in range(27)]
    assert actual == [reference.train(cycle).digest for cycle in range(27)]
    assert actual != [target_shuffle.train(cycle).digest for cycle in range(27)]
    for split, groups in (('train', 36), ('dev', 4)):
        ref = refs['SPECK'][split]
        assert ref['origin'] == 'reused' and ref['groups'] == groups
        assert ref['namespace'] == SPECK_R8_DIFFALIGN.namespace
        assert ref['source_record']['record'] == asdict(recipe.pool_source.record)
    reader.release_train()
    with pytest.raises(ValueError, match='POOL'):
        reader.train(recipe.tasks[0], 27)
    assert all(path.read_bytes() == raw for path, raw in original.items())


@pytest.mark.parametrize('fault', ['owner-hash', 'owner-recipe', 'owner-status', 'owner-persisted',
    'owner-pool', 'array-hash', 'missing', 'metadata', 'dtype', 'shape', 'digest', 'labels'])
def test_pool_reader_rejects_unpinned_or_invalid_source(tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    # Raw owner, declared pins, NPZ identity and array digest are independent gates.
    recipe, _, _ = _pool_archive(tmp_path, fault)
    from cipher_lab_plugins.innovation1.four_single.speck_replay import SpeckReplay
    from cipher_lab_plugins.innovation1.layout_probe.reuse import PoolSourceError
    from cipher_lab_plugins.innovation1.single_train.data import Provider

    _guard_source_files(monkeypatch, Path(recipe.pool_source.root))
    monkeypatch.setattr(Provider, '__init__', forbidden)
    reader = SpeckReplay(recipe, lambda: None)
    with pytest.raises(PoolSourceError):
        reader.bind(lambda name: None)
    with pytest.raises(ValueError, match='POOL'):
        reader.activate()


@pytest.mark.parametrize('fault', ['', 'strict-reload', 'source-changed'])
def test_one_original_fit_reuses_pools_then_fresh_test_only_after_target_reload(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    # Catches old-TEST reuse, duplicate pools, source reinitialization at restore, late
    # namespace changes, missing counter charges and tie-latest selection in the real _fit.
    import random

    from cipher_lab_plugins.innovation1.four_single import training
    from cipher_lab_plugins.innovation1.four_single.config import SLOT, make_policy
    from cipher_lab_plugins.innovation1.resources import Resources
    from cipher_lab_plugins.innovation1.single_train import data

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Clocks, Meter

    recipe, _, original = _pool_archive(tmp_path)
    pin, source_model, expected, _ = _weight_archive(tmp_path)
    from cipher_lab_plugins.innovation1.four_single.speck_replay import SpeckPools
    from cipher_lab_plugins.innovation1.four_single.speck_weights import load_initialization

    lineage = load_initialization(source_model, pin, lambda: None)
    recipe = replace(recipe, initialization=pin)
    root = tmp_path / 'target'
    source = {'artificial/target.py': 'b' * 64}
    clocks = Clocks()
    res = Resources(Meter(make_policy(recipe, clocks), clocks, lambda: 0))
    store = RunStore.claim(root, RUN_ID, output_bytes=2**30, needs_models=True,
                           model_slots=(SLOT,), source_supplier=lambda: source)
    store.write_snapshot(dict(recipe=recipe.to_dict()))
    path = root / 'data' / RUN_ID / 'run.json'
    _guard_source_files(monkeypatch, Path(recipe.pool_source.root))
    updates, restored, draws = 0, False, 0
    checkpoints: list[dict[str, Any]] = []
    prepared: list[tuple[str, str]] = []
    samples: list[tuple[str, int, str]] = []
    rates: list[float] = []

    class FakeRandom:
        def __init__(self, seed: int) -> None:
            self.word = seed

        def getrandbits(self, width: int) -> int:
            assert restored and width == 64
            self.word += 1
            return self.word

        def shuffle(self, rows: list[int]) -> None:
            rows[:] = rows[::-1]

    def seed(streams: Any, task: Any, split: str, index: int, purpose: str) -> int:
        assert restored and split == 'test' and streams.namespace == NAMESPACE
        assert task == recipe.tasks[0]
        samples.append((split, index, purpose))
        return 123

    def private(width: int) -> bytes:
        nonlocal draws
        assert restored and width == 16
        assert json.loads(path.read_bytes())['summary']['persisted_reload']['epoch'] == 2
        draws += 1
        return draws.to_bytes(width, 'big')

    def oracle(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> tuple[int, ...]:
        assert restored and rounds == 8 and key == (draws, 0, 0, 0)
        return (draws, points[1])

    monkeypatch.setattr(random, 'Random', FakeRandom)
    from cipher_lab_plugins.innovation1.data import derive_seed

    original_seed = derive_seed
    monkeypatch.setattr(data, 'derive_seed', lambda streams, task, split, index, purpose:
        seed(streams, task, split, index, purpose) if split == 'test' else
        original_seed(streams, task, split, index, purpose))
    monkeypatch.setattr(data.FixedPairPool, 'prepare_pool', forbidden)

    class FakeRuntime:
        initialization = lineage

        def metadata(self) -> dict[str, Any]:
            return {SLOT: dict(parameters=1087509, geometry=expected['geometry'])}

        def prepare(self, panel: Any) -> tuple[Any, Any]:
            assert not panel.ciphertext.flags.writeable and not panel.labels.flags.writeable
            assert (panel.split == 'test') == restored
            prepared.append((panel.split, panel.namespace))
            return panel, panel.labels

        def update(self, slot: str, task: Any, panel: Any, y: Any, lr: float,
                   resources: Resources) -> float:
            nonlocal updates
            assert not restored and draws == 0 and slot == SLOT and panel.index == updates
            assert task == recipe.tasks[0] and panel.namespace != NAMESPACE
            assert json.loads(path.read_bytes())['summary']['pool_status'] == 'READY'
            rates.append(lr)
            resources.reserve('forward_rows', panel.groups)
            resources.complete('forward_rows', panel.groups)
            updates += 1
            return .6

        def predict(self, slot: str, task: Any, panel: Any) -> Any:
            # Epochs 2 and 3 tie exactly: only epoch 2 can replace epoch 1.
            strength = 2. if restored or updates >= 18 else 1.
            return (2 * panel.labels.astype(np.float64) - 1) * strength

        def routes(self) -> dict[str, Any]:
            return {'SPECK': {'word': .5, 'nibble': .5}}

        def read_tables(self) -> dict[str, Any]:
            from cipher_lab_plugins.innovation1.four_single.speck_config import expected_tables
            return expected_tables()

        def checkpoint(self, slot: str, identity: dict[str, Any]) -> bytes:
            assert identity['initialization'] == lineage
            assert identity['recipe']['tasks'][0]['rounds'] == 8
            old_recipe = identity['initialization']['source_metadata']['recipe']
            assert old_recipe['tasks'][0]['rounds'] == 6
            assert identity['pools']['SPECK']['train']['origin'] == 'reused'
            checkpoints.append(deepcopy(identity))
            return json.dumps(identity, sort_keys=True).encode()

        def release(self) -> None:
            assert not restored and updates == 27 and not samples and draws == 0
            if fault == 'source-changed':
                source['artificial/target.py'] = 'c' * 64

        def restore(self, slot: str, raw: bytes, identity: dict[str, Any]) -> None:
            nonlocal restored
            assert json.loads(raw) == identity and identity == checkpoints[-1]
            assert updates == 27 and not samples and draws == 0
            if fault == 'strict-reload':
                raise ValueError('CHECKPOINT_INVALID')
            restored = True

    assembled = 0

    def assemble(current: Any, resources: Resources) -> Any:
        nonlocal assembled
        assembled += 1
        return SpeckPools(current, oracle, private, resources), FakeRuntime()

    monkeypatch.setattr(training, 'assemble', assemble)
    monkeypatch.setattr(training, 'official', lambda rec, _: rec)
    from cipher_lab_plugins.innovation1.four_single import speck_weights
    monkeypatch.setattr(speck_weights, 'load_initialization', forbidden)
    training.execute(recipe, store, res, launch={})
    saved = json.loads(path.read_bytes())
    summary = saved['summary']
    assert assembled == 1 and updates == 27
    assert rates[0] == .001 and rates[-1] == .0001
    assert summary['initialization'] == lineage
    assert [identity['epoch'] for identity in checkpoints] == [1, 2]
    assert all(path.read_bytes() == raw for path, raw in original.items())
    assert not any(ref.startswith(('dataset/train-', 'dataset/dev-')) for ref in saved['artifacts'])
    if fault:
        assert saved['status'] in ('STOPPED', 'FAILED') and not summary['test']
        assert not samples and draws == 0
        assert 'persisted_reload' not in summary
        return
    assert saved['status'] == 'SUCCEEDED' and summary['reason'] == 'COMPLETE'
    assert summary['persisted_reload']['epoch'] == 2
    assert summary['test_protocol'] == dict(source='fresh', sampling_domain='test',
                                           prior_test_reuse=False)
    assert set(saved['artifacts']) == {
        'payload/batches-0000.json', 'payload/batches-0001.json', 'payload/batches-0002.json',
        'model/M-best.pt', 'dataset/test-SPECK.npz'}
    assert samples == [('test', i, purpose) for i in range(2) for purpose in ('sample', 'shuffle')]
    assert draws == 8
    assert prepared[-2:] == [('test', NAMESPACE)] * 2
    for kind in ('attempted', 'completed'):
        assert saved['counts'][f'{kind}_optimizer_updates'] == 27
        assert saved['counts'][f'{kind}_forward_rows'] == 128
        assert saved['counts'][f'{kind}_real_blocks'] == 16
        assert saved['counts'][f'{kind}_null_words'] == 0
    test = summary['test']['SPECK']['panel']
    assert test['namespace'] == NAMESPACE and test['origin'] == 'fresh'
    raw = (path.parent / test['ref']).read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as panel:
        meta = json.loads(panel['metadata'].tobytes())
        assert meta['recipe']['initialization']['source'] == asdict(pin)
        assert meta['best'] == summary['persisted_reload']


def test_full_contract_fake_accounting_registers_exactly_82_artifacts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # This uses the real single _fit/RunStore at official dimensions, but explicit
    # row-count doubles replace arrays, forwards, encryption and optimizer operations.
    from types import SimpleNamespace

    from cipher_lab_plugins.innovation1.four_single import training
    from cipher_lab_plugins.innovation1.four_single.config import SLOT, make_policy
    from cipher_lab_plugins.innovation1.four_single.speck_replay import SpeckPools
    from cipher_lab_plugins.innovation1.resources import Resources

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Clocks, Meter

    recipe = _warm()
    namespace = 'innovation1-speck64-single-pair-v1-20261130-r8-diffalign'
    lineage = dict(status='LOADED_STRICT', source=asdict(recipe.initialization),
        before_optimizer=True, optimizer_state_inherited=False, optimizer='fresh-Adam',
        protocol='strict-pinned-state-only-v1', source_metadata=dict(recipe={'rounds': 6}))
    updates, reloaded = 0, False
    dev_calls: list[int] = []
    tests = 0

    def panel(split: str, index: int, groups: int, ns: str) -> Any:
        return SimpleNamespace(split=split, index=index, groups=groups, namespace=ns,
                               digest=sha256(f'{split}:{index}:{groups}:{ns}'.encode()).hexdigest())

    class CountPools(SpeckPools):
        def __init__(self) -> None:
            pass

        def bind(self, visit: Any) -> Any:
            visit('SPECK')
            return {'SPECK': panel('dev', 0, 1000000, namespace)}, {'SPECK': {
                split: dict(origin='reused', ref=f'dataset/{split}-SPECK.npz',
                    **asdict(getattr(recipe.pool_source, split)),
                    digest=getattr(recipe.pool_source, f'{split}_digest'),
                    groups=groups, namespace=namespace, source_record=asdict(recipe.pool_source))
                for split, groups in (('train', 9000000), ('dev', 1000000))}}

        def activate(self) -> None:
            pass

        def train(self, task: Any, cycle: int) -> Any:
            assert cycle == updates
            return panel('train', cycle, 5000, namespace)

        def release_train(self) -> None:
            assert updates == 18000 and not reloaded

        def test(self, task: Any, progress: Any) -> Any:
            nonlocal tests
            assert reloaded and updates == 18000 and tests == 0
            tests += 1
            res.reserve('real_blocks', 524288)
            res.complete('real_blocks', 524288)
            return panel('test', 0, 262144, NAMESPACE)

    class CountRuntime:
        initialization = lineage

        def metadata(self) -> dict[str, Any]:
            return {SLOT: dict(geometry={'artificial': 'f' * 64})}

        def routes(self) -> Any:
            return {'SPECK': {'word': .5, 'nibble': .5}}

        def read_tables(self) -> Any:
            from cipher_lab_plugins.innovation1.four_single.speck_config import expected_tables
            return expected_tables()

        def prepare(self, batch: Any) -> Any:
            return batch, batch

        def update(self, slot: Any, task: Any, batch: Any, y: Any,
                   lr: float, resources: Resources) -> float:
            nonlocal updates
            assert batch.index == updates and not reloaded
            updates += 1
            resources.reserve('forward_rows', 5000)
            resources.complete('forward_rows', 5000)
            return .7

        def checkpoint(self, slot: Any, meta: Any) -> bytes:
            return json.dumps(meta, sort_keys=True).encode()

        def release(self) -> None:
            assert updates == 18000 and tests == 0

        def restore(self, slot: Any, raw: bytes, meta: Any) -> None:
            nonlocal reloaded
            assert json.loads(raw) == meta and meta['initialization'] == lineage
            reloaded = True

    def fake_score(task: Any, batch: Any, runtime: Any, chunk: Any,
                   resources: Resources, at_row: Any) -> Any:
        assert (batch.split == 'test') == reloaded
        if batch.split == 'dev':
            dev_calls.append(updates)
        resources.reserve('forward_rows', batch.groups)
        resources.complete('forward_rows', batch.groups)
        return dict(groups=batch.groups, bce=.6, accuracy=.5), np.empty((0, 1), np.float64)

    monkeypatch.setattr(training, 'assemble', lambda *_: (CountPools(), CountRuntime()))
    monkeypatch.setattr(training, 'score', fake_score)
    monkeypatch.setattr(training, 'encode_panel',
                        lambda *_, **__: b'explicit artificial TEST bytes')
    clocks = Clocks()
    res = Resources(Meter(make_policy(recipe, clocks), clocks, lambda: 0))
    store = RunStore.claim(tmp_path / 'full-fake', RUN_ID, output_bytes=2**30, needs_models=True,
                           model_slots=(SLOT,), source_supplier=lambda: SOURCE)
    store.write_snapshot(dict(recipe=recipe.to_dict()))
    training.execute(recipe, store, res, launch={})
    saved = json.loads((store._data / 'run.json').read_bytes())
    assert saved['status'] == 'SUCCEEDED'
    assert dev_calls == list(range(1800, 18001, 1800)) and tests == 1
    assert saved['summary']['best']['epoch'] == 1  # all ten exact DEV ties
    assert len(saved['artifacts']) == 82
    assert len(saved['summary']['batch_refs']) == 80
    assert {ref for ref in saved['artifacts'] if not ref.startswith('payload/')} == {
        'model/M-best.pt', 'dataset/test-SPECK.npz'}
    for kind in ('attempted', 'completed'):
        assert saved['counts'][f'{kind}_optimizer_updates'] == 18000
        assert saved['counts'][f'{kind}_forward_rows'] == 100262144
        assert saved['counts'][f'{kind}_real_blocks'] == 524288
        assert saved['counts'][f'{kind}_null_words'] == 0
