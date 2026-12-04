"""Pinned replay and a fresh fit: only artificial panels, cipher, RNG and optimizer."""
from __future__ import annotations

import builtins
import io
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from typing import Any, cast

import numpy as np
import pytest
from plugin_isolation import forbidden

CONFIG = Path('configs/innovation1-speck64-single-pair-r7-40epoch.json')
RUN_ID = 'innovation1-speck64-single-pair-r7-40epoch-20261201-01'
NAMESPACE = 'innovation1-speck64-single-pair-v1-20261201-r7-40epoch'
ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-40epoch-01'
OLD_NAMESPACE = 'innovation1-speck64-single-pair-v1-20261201-r7-diffalign'
OLD_ID = 'innovation1-speck64-single-pair-r7-diffalign-20261201-01'
SOURCE_PIN = dict(
    root=r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01',
    run_id=OLD_ID,
    record=dict(bytes=38948,
                sha256='9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08'),
    train=dict(bytes=153017420,
               sha256='5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee'),
    dev=dict(bytes=17017418,
             sha256='3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533'),
    train_digest='ebd2bc6a2336feac860c3df6a21b54b356afdb69a6fa8e76e2a188ee84b664f7',
    dev_digest='08054f1761aa116ce93229a286b6f0b6622ceaa2fb145f59842244e5ec8c24d8',
)


def test_official_check_uses_only_new_test_budget(capsys: pytest.CaptureFixture[str],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1 import cli
    from cipher_lab_plugins.innovation1.config import load_config

    original_import = builtins.__import__

    def static_import(name: str, *args: Any, **kwargs: Any) -> Any:
        assert not name.startswith(('torch', 'numpy', 'cipher_lab.ciphers', 'secrets'))
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', static_import)
    assert cli.main(['check', '--config', str(CONFIG)]) == 0
    checked = json.loads(capsys.readouterr().out)
    from cipher_lab_plugins.innovation1.four_single.config import make_policy
    from cipher_lab_plugins.innovation1.four_single.speck_config import (
        SPECK_R7_40EPOCH,
        SPECK_R7_DIFFALIGN,
        official,
    )

    from cipher_lab.execution import Clocks

    recipe = load_config(CONFIG)
    assert recipe is SPECK_R7_40EPOCH and official(recipe, RUN_ID) is recipe
    value = checked['recipe']
    assert checked['scope'] == 'STATIC_ONLY_NO_DEVICE_ADMISSION'
    assert value == recipe.to_dict() == json.loads(CONFIG.read_text())
    assert (value['run_id'], value['namespace'], value['output_root']) == (RUN_ID, NAMESPACE, ROOT)
    assert value['tasks'] == [{'cipher': 'SPECK', 'rounds': 7, 'difference': 551903297536}]
    for key in ('model', 'optimizer', 'seeds', 'selection', 'routing', 'gpu_uuid'):
        assert value[key] == SPECK_R7_DIFFALIGN.to_dict()[key]
    assert value['model']['parameters'] == 1_087_509
    assert value['data'] == {'SPECK': dict(
        protocol='reuse-fixed-stratified-90-10-v1', source=SOURCE_PIN,
        namespace=OLD_NAMESPACE, shuffle_namespace=OLD_NAMESPACE, shuffle_seed=26111743,
        test_namespace=NAMESPACE, test_domain='test',
        key_protocol='one-independent-128-bit-key-per-pair')}
    assert recipe.pool_source is not None
    assert asdict(recipe.pool_source) == SOURCE_PIN
    assert recipe.reuse_pool and recipe.fixed_pool
    assert recipe.streams.namespace == NAMESPACE
    assert 'initialization' not in value
    counts = checked['estimate']
    assert [counts[k] for k in (
        'fits', 'retries', 'cycles', 'optimizer_updates', 'fixed_train_rows_each',
        'fixed_dev_rows_each', 'test_rows_each', 'train_rows', 'forward_rows',
        'fresh_pool_real_blocks', 'test_real_blocks', 'real_blocks', 'null_words',
        'panel_bound_bytes', 'batch_ledger_bound_bytes',
    )] == [1, 0, 72000, 72000, 9_000_000, 1_000_000, 262144, 360_000_000,
           400_262_144, 0, 524288, 524288, 0, 7_602_176, 73_728_642]
    assert counts['artifact_peak_bound_bytes'] < 2**30
    assert value['training'] == dict(SPECK_R7_DIFFALIGN.to_dict()['training'], epochs=40)
    assert make_policy(recipe, Clocks()).wall_seconds == 28800


def test_nearby_configs_and_launches_fail_before_claim(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.four_single.speck_config import (
        SPECK_R7_40EPOCH,
        SPECK_R7_DIFFALIGN,
        official,
        validate_launch,
    )

    from cipher_lab.artifacts import RunStore

    recipe = SPECK_R7_40EPOCH
    value = recipe.to_dict()
    validate_launch(PureWindowsPath(ROOT), value['gpu_uuid'], recipe=recipe)
    bad = tmp_path / 'bad.json'
    mutations = []
    for section, key, other in (
        ('training', 'epochs', 41), ('training', 'epochs', 10),
        ('training', 'batches_per_epoch', 180), ('resources', 'wall_seconds', 8400),
        ('seeds', 'shuffle', 26111744), ('optimizer', 'schedule', 'cycle-cosine-then-constant'),
        ('data', 'SPECK', SPECK_R7_DIFFALIGN.to_dict()['data']['SPECK']),
    ):
        modified = deepcopy(value)
        modified[section][key] = other
        mutations.append(modified)
    for key, other in (('namespace', OLD_NAMESPACE), ('run_id', OLD_ID),
                       ('output_root', SOURCE_PIN['root']), ('initialization', {'mode': 'fresh'})):
        mutations.append(dict(value, **{key: other}))
    for key, other in (('test_namespace', OLD_NAMESPACE), ('namespace', NAMESPACE),
                       ('shuffle_namespace', NAMESPACE), ('shuffle_seed', 0)):
        modified = deepcopy(value)
        modified['data']['SPECK'][key] = other
        mutations.append(modified)
    modified = deepcopy(value)
    modified['data']['SPECK']['source']['record']['sha256'] = '0' * 64
    mutations.append(modified)
    for modified in mutations:
        bad.write_text(json.dumps(modified))
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            load_config(bad)
        assert cli.main(['check', '--config', str(bad)]) == 2
        assert capsys.readouterr().err == 'innovation1: invalid settings\n'
    with pytest.raises(ValueError, match='CONFIG_EXACT'):
        official(replace(recipe, pool_source=None), RUN_ID)
    monkeypatch.setattr(RunStore, 'claim', forbidden)
    monkeypatch.setattr(application, 'make_resources', forbidden)
    monkeypatch.setattr(cli, 'validate_speck_launch',
                        lambda root, gpu, *, recipe: validate_launch(
                            PureWindowsPath(root), gpu, recipe=recipe))
    for root, run_id in ((ROOT, OLD_ID), (str(SOURCE_PIN['root']), RUN_ID),
                         (ROOT + r'\child', RUN_ID), (ROOT + r'\..\other', RUN_ID)):
        assert cli.main(['run', '--config', str(CONFIG), '--root', root, '--id', run_id,
                         '--gpu-uuid', value['gpu_uuid']]) == 2
        assert capsys.readouterr().err == 'innovation1: invalid settings\n'


@pytest.mark.parametrize('status', ['SUCCEEDED', 'STOPPED', 'FAILED'])
def test_saved_only_report_discloses_reuse_and_fresh_fit(status: str,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.four_single.report import render
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_40EPOCH

    saved = dict(run_id=RUN_ID, run_ref=f'data/{RUN_ID}/run.json', run_sha256='b' * 64,
                 status=status, recipe=SPECK_R7_40EPOCH.to_dict(),
                 summary=dict(reason='ARTIFICIAL_SAVED_ONLY', best={}, test={}),
                 counts={}, source={'artificial/test.py': 'a' * 64}, artifacts={})
    monkeypatch.setattr(Path, 'open', forbidden)
    files = render(saved)
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        assert '复用历史固定 900 万对 TRAIN 和 100 万对 DEV' in text
        assert '新 M、新 Adam 更新 40 轮' in text
        assert '按最低 DEV BCE 选模（并列取早）' in text
        assert '磁盘严格重载 → 生成并评分独立 TEST' in text
        assert '旧权重、旧 Adam 和旧 TEST 均不读取' in text
        assert 'DEV 选择机会由 10 次增至 40 次' in text
        assert '|SPECK|未保存|未保存|未保存|' in text
        assert status in text


class ArtificialRng:
    """Explicit deterministic row rotations; no real/private RNG invocation."""

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def permutation(self, rows: Any) -> Any:
        return np.roll(rows, self.seed % len(rows))

    def shuffle(self, rows: Any) -> None:
        rows[:] = rows[::-1]


def _archive(tmp_path: Path, case: str = '') -> tuple[Any, dict[Path, bytes], Any]:
    from cipher_lab_plugins.innovation1.four_single.data import encode_panel
    from cipher_lab_plugins.innovation1.four_single.speck_config import (
        SPECK_R7_40EPOCH,
        SPECK_R7_DIFFALIGN,
    )
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin
    from cipher_lab_plugins.innovation1.single_train.data import PairBatch

    from cipher_lab.artifacts import _encode

    assert SPECK_R7_40EPOCH.pool_source is not None
    tr = replace(SPECK_R7_40EPOCH.training, batches_per_epoch=9, batch_groups=4,
                 dev_groups=4, test_groups=8, eval_batch_groups=4)
    old = replace(SPECK_R7_DIFFALIGN, training=replace(tr, epochs=10))
    task = old.tasks[0]
    root = tmp_path / 'old'
    base = root / 'data' / OLD_ID
    (base / 'dataset').mkdir(parents=True)
    source = {'artificial/old.py': 'a' * 64}
    panels, artifacts, original, batches = {}, {}, {}, {}
    for split, groups in (('train', 36), ('dev', 4)):
        x = np.arange(groups * 16, dtype=np.uint16).astype(np.uint8).reshape(-1, 1, 2, 8)
        # Identity bytes distinguish all 36 training rows even after uint8 wraps.
        x[:, 0, 0, 0] = np.arange(groups, dtype=np.uint8)
        y = np.tile(np.array([0, 1], np.uint8), groups // 2).reshape(-1, 1)
        batch = PairBatch(x, y, split, 0, OLD_NAMESPACE)
        batches[split] = batch
        raw = encode_panel(batch, task, old, source, 'ciphers')
        if split == 'dev' and case in (
            'metadata-source', 'metadata-split', 'metadata-namespace', 'metadata-round',
            'metadata-key', 'metadata-extra', 'digest', 'shape', 'dtype', 'labels',
            'dev-order', 'members', 'compressed', 'npy-header',
        ):
            with np.load(io.BytesIO(raw), allow_pickle=False) as packed:
                meta = json.loads(packed['metadata'].tobytes())
                arrays = {key: packed[key] for key in packed.files if key != 'metadata'}
            if case == 'metadata-source':
                meta['source'] = {'artificial/other.py': 'b' * 64}
            if case == 'metadata-split':
                meta['split'] = 'test'
            if case == 'metadata-namespace':
                meta['namespace'] = NAMESPACE
            if case == 'metadata-round':
                meta['recipe']['tasks'][0]['rounds'] = 8
            if case == 'metadata-key':
                meta['recipe']['data']['SPECK']['key_protocol'] = 'one-shared-key'
            if case == 'metadata-extra':
                meta['best'] = {}
            if case == 'digest':
                arrays['ciphertext'] = arrays['ciphertext'][::-1].copy()
            if case == 'shape':
                arrays['ciphertext'] = arrays['ciphertext'].reshape(4, 2, 8)
            if case == 'dtype':
                arrays['ciphertext'] = arrays['ciphertext'].astype(np.int8)
            if case == 'labels':
                arrays['labels'][0, 0] = 2
            if case == 'dev-order':
                arrays['labels'] = arrays['labels'][::-1].copy()
                # A coherent digest still cannot waive alternating DEV quotas.
                batch = PairBatch(x, arrays['labels'], split, 0, OLD_NAMESPACE)
                meta['digest'] = batch.digest
            if case == 'members':
                arrays['logits'] = np.zeros((groups, 1))
            buffer = io.BytesIO()
            writer = np.savez_compressed if case == 'compressed' else np.savez
            writer(buffer, metadata=np.frombuffer(json.dumps(meta, sort_keys=True,
                separators=(',', ':')).encode(), np.uint8), **arrays)
            raw = buffer.getvalue()
            if case == 'npy-header':
                # Change the magic of the first NPY member; raw pin remains coherent.
                raw = raw.replace(b'\x93NUMPY', b'\x92NUMPY', 1)
        ref = f'dataset/{split}-SPECK.npz'
        path = base / ref
        path.write_bytes(raw)
        file = FilePin(len(raw), sha256(raw).hexdigest())
        panels[split] = dict(origin='fresh', ref=ref, **asdict(file), digest=batch.digest,
                             namespace=OLD_NAMESPACE, groups=groups)
        artifacts[ref] = dict(kind='dataset', **asdict(file))
        original[path] = raw
    model = dict(kind='model', bytes=20, sha256='c' * 64)
    artifacts['model/M-best.pt'] = model
    # The paths deliberately do not exist: no old TEST or model may be opened/stat'ed.
    artifacts['dataset/test-SPECK.npz'] = dict(kind='dataset', bytes=20, sha256='d' * 64)
    best = dict(ref='model/M-best.pt', sha256=model['sha256'], epoch=3, macro_dev_bce=.6,
                routes={'SPECK': {'word': .5, 'nibble': .5}},
                read_tables=old.to_dict()['routing']['read_tables'])
    summary: dict[str, Any] = dict(method=old.method, backend_identity='ciphers', synthetic=False,
                   reason='COMPLETE', pool_status='READY', pools={'SPECK': panels},
                   models={'M-best': {'parameters': 1087509}}, best=best,
                   persisted_reload=deepcopy(best), test={})
    record: dict[str, Any] = dict(schema=2, run_id=OLD_ID, source=source,
                  environment=dict(python_implementation='CPython', python_version='3.12.15',
                                   os='Artificial', architecture='x86_64'),
                  recipe=old.to_dict(), status='SUCCEEDED', summary=summary,
                  artifacts=artifacts, policy={}, counts={})
    mutations: list[tuple[str, dict[str, Any], str, Any]] = [
        ('not-ready', summary, 'pool_status', 'PREPARING'),
        ('running', record, 'status', 'RUNNING'), ('failed', record, 'status', 'FAILED'),
        ('method', summary, 'method', 'other'), ('synthetic', summary, 'synthetic', True),
        ('backend', summary, 'backend_identity', 'demo'),
        ('reason', summary, 'reason', 'PARTIAL'), ('models', summary, 'models', {}),
        ('parameters', summary['models']['M-best'], 'parameters', True),
        ('model-empty', model, 'bytes', 0), ('model-bound', model, 'bytes', 10**9),
        ('model-sha', best, 'sha256', '0' * 64), ('model-ref', best, 'ref', 'model/other.pt'),
        ('best-epoch', best, 'epoch', 11), ('best-bce', best, 'macro_dev_bce', -1),
        ('best-routes', best, 'routes', {}), ('best-tables', best, 'read_tables', {}),
        ('persisted', summary['persisted_reload'], 'sha256', '0' * 64),
        ('old-round', record['recipe']['tasks'][0], 'rounds', 8),
        ('old-key', record['recipe']['data']['SPECK'], 'key_protocol', 'shared-key'),
        ('old-namespace', record['recipe'], 'namespace', NAMESPACE),
        ('old-optimizer', record['recipe']['optimizer'], 'eps', .1),
        ('manifest-kind', artifacts['dataset/dev-SPECK.npz'], 'kind', 'payload'),
        ('panel-namespace', panels['dev'], 'namespace', NAMESPACE),
        ('panel-ref', panels['dev'], 'ref', 'dataset/test-SPECK.npz'),
        ('panel-origin', panels['train'], 'origin', 'reused'),
        ('panel-size', panels['dev'], 'bytes', 0),
    ]
    for fault, container, key, value in mutations:
        if case == fault:
            container[key] = value
    if case == 'empty-pools':
        summary['pools'] = {}
    if case == 'empty-record':
        record = {}
    raw = _encode(record)
    if case == 'noncanonical':
        raw = json.dumps(record, indent=2).encode()
    if case == 'duplicate-owner':
        raw = raw.replace(b'"schema":2', b'"schema":2,"schema":2')
    pin = replace(SPECK_R7_40EPOCH.pool_source, root=str(root),
                  record=FilePin(len(raw), sha256(raw).hexdigest()),
                  train=FilePin(**{k: panels['train'][k] for k in ('bytes', 'sha256')}),
                  dev=FilePin(**{k: panels['dev'][k] for k in ('bytes', 'sha256')}),
                  train_digest=panels['train']['digest'], dev_digest=panels['dev']['digest'])
    if case == 'wrong-run':
        pin = replace(pin, run_id='other')
    if case == 'relative-root':
        pin = replace(pin, root='relative')
    if case == 'bad-digest-pin':
        pin = replace(pin, train_digest='0' * 64)
    if case == 'bad-raw-pin':
        pin = replace(pin, dev=FilePin(pin.dev.bytes, '0' * 64))
    path = base / 'run.json'
    path.write_bytes(raw if case != 'owner-sha' else raw[:-1] + b' ')
    original[path] = path.read_bytes()
    for split in ('train', 'dev'):
        path = base / f'dataset/{split}-SPECK.npz'
        if case == f'missing-{split}':
            path.unlink()
            original.pop(path)
        if case == f'corrupt-{split}':
            path.write_bytes(original[path][:-1] + b'!')
            original[path] = path.read_bytes()
    return replace(SPECK_R7_40EPOCH, training=tr, pool_source=pin), original, batches['train']


def test_reader_opens_only_owner_train_dev_and_replays_historical_streams(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.data import derive_seed
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_DIFFALIGN
    from cipher_lab_plugins.innovation1.four_single.speck_replay import SpeckReplay
    from cipher_lab_plugins.innovation1.single_train import data

    recipe, original, train = _archive(tmp_path)
    monkeypatch.setattr(np.random, 'default_rng', ArtificialRng)
    monkeypatch.setattr(data.Provider, '_generate', forbidden)
    reader = SpeckReplay(recipe, lambda: None)
    with pytest.raises(ValueError, match='POOL_NOT_READY'):
        reader.train(recipe.tasks[0], 0)
    opened = []
    original_open = Path.open

    def only_inputs(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path in original
        assert args == ('rb',) and not kwargs
        opened.append(path.name)
        return original_open(path, *args, **kwargs)

    seeds = []
    derive = derive_seed

    def historical_seed(streams: Any, task: Any, split: str, index: int, purpose: str) -> int:
        seeds.append((streams.namespace, streams.seeds.shuffle, split, index, purpose))
        return derive(streams, task, split, index, purpose)

    monkeypatch.setattr(data, 'derive_seed', historical_seed)
    monkeypatch.setattr(Path, 'open', only_inputs)
    visited: list[str] = []
    dev, evidence = reader.bind(visited.append)
    assert opened == ['run.json', 'train-SPECK.npz', 'dev-SPECK.npz'] and visited == ['SPECK']
    assert dev['SPECK'].namespace == OLD_NAMESPACE
    assert evidence['SPECK']['train']['origin'] == 'reused'
    assert evidence['SPECK']['train']['source_record']['record'] == asdict(
        recipe.pool_source.record)
    reader.activate()
    prior = data.FixedPairReplay(train, recipe.training, SPECK_R7_DIFFALIGN.streams,
                                 recipe.tasks[0], OLD_NAMESPACE, lambda: None)
    seen = []
    for cycle in range(360):
        replay = reader.train(recipe.tasks[0], cycle)
        assert replay.digest == prior.train(cycle).digest
        assert not replay.labels.flags.writeable and not replay.ciphertext.flags.writeable
        seen.extend(replay.ciphertext[:, 0, 0, 0].tolist())
    assert len(seeds) == 80
    assert all(ns == OLD_NAMESPACE and seed == 26111743 and split == 'train'
               and purpose == 'shuffle' and 0 <= index < 40
               for ns, seed, split, index, purpose in seeds)
    assert all(sorted(seen[i:i+36]) == list(range(36)) for i in range(0, 1440, 36))
    with pytest.raises(ValueError, match='POOL_ORDER'):
        reader.bind(visited.append)
    reader.release_train()
    with pytest.raises(ValueError, match='POOL_NOT_READY'):
        reader.train(recipe.tasks[0], 360)
    monkeypatch.setattr(Path, 'open', original_open)
    assert all(path.read_bytes() == raw for path, raw in original.items())


@pytest.mark.parametrize('case', [
    'not-ready', 'running', 'failed', 'method', 'synthetic', 'backend', 'reason',
    'models', 'parameters', 'model-empty', 'model-bound', 'model-sha', 'model-ref',
    'best-epoch', 'best-bce', 'best-routes', 'best-tables', 'persisted',
    'old-round', 'old-key', 'old-namespace', 'old-optimizer', 'manifest-kind',
    'panel-namespace', 'panel-ref', 'panel-origin', 'panel-size', 'empty-pools',
    'empty-record', 'noncanonical', 'duplicate-owner', 'owner-sha',
    'metadata-source', 'metadata-split', 'metadata-namespace', 'metadata-round',
    'metadata-key', 'metadata-extra', 'digest', 'shape', 'dtype', 'labels',
    'dev-order', 'members', 'compressed', 'npy-header',
    'wrong-run', 'relative-root', 'bad-digest-pin', 'bad-raw-pin',
    'missing-train', 'missing-dev', 'corrupt-train', 'corrupt-dev',
])
def test_bad_source_fails_closed_without_fallback(case: str, tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.four_single.speck_replay import SpeckReplay
    from cipher_lab_plugins.innovation1.layout_probe.reuse import PoolSourceError
    from cipher_lab_plugins.innovation1.single_train.data import FixedPairPool, Provider

    recipe, _, _ = _archive(tmp_path, case)
    monkeypatch.setattr(Provider, '_generate', forbidden)
    monkeypatch.setattr(FixedPairPool, 'prepare_pool', forbidden)
    monkeypatch.setattr(np.random, 'default_rng', forbidden)
    reader = SpeckReplay(recipe, lambda: None)
    with pytest.raises(PoolSourceError, match='POOL_SOURCE_INVALID'):
        reader.bind(lambda _: None)
    with pytest.raises(ValueError, match='POOL_NOT_READY'):
        reader.activate()


def test_assembly_selects_replay_without_changing_random_model_or_fresh_adam(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.innovation1.four_single import training
    from cipher_lab_plugins.innovation1.four_single.config import make_policy
    from cipher_lab_plugins.innovation1.four_single.data import Pools
    from cipher_lab_plugins.innovation1.four_single.speck_config import (
        SPECK_R7_40EPOCH,
        SPECK_R7_DIFFALIGN,
    )
    from cipher_lab_plugins.innovation1.four_single.speck_replay import SpeckPools
    from cipher_lab_plugins.innovation1.four_single.speck_runtime import SpeckRuntime
    from cipher_lab_plugins.innovation1.resources import Resources

    from cipher_lab.execution import Clocks, Meter

    clock = Clocks()
    res = Resources(Meter(make_policy(SPECK_R7_40EPOCH, clock), clock, lambda: 0))
    tensor = torch.tensor

    def cpu_public(*args: Any, **kwargs: Any) -> Any:
        kwargs['device'] = 'cpu'
        return tensor(*args, **kwargs)

    class FakeAdam:
        def __init__(self, parameters: Any, **kwargs: Any) -> None:
            self.parameters = tuple(parameters)
            assert kwargs == dict(lr=.001, betas=(.9, .999), eps=1e-8,
                                  weight_decay=0., amsgrad=False)
            self.state: dict[str, Any] = {}

        def load_state_dict(self, value: Any) -> None:
            forbidden()

    monkeypatch.setattr(torch, 'tensor', cpu_public)
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_, **__: self)
    monkeypatch.setattr(torch.optim, 'Adam', FakeAdam)
    rng = torch.random.get_rng_state()
    new_pools, new_runtime = training.assemble(SPECK_R7_40EPOCH, res)
    old_pools, old_runtime = training.assemble(SPECK_R7_DIFFALIGN, res)
    assert type(new_pools) is SpeckPools and type(old_pools) is Pools
    assert type(new_runtime) is type(old_runtime) is SpeckRuntime
    assert new_runtime.optimizers['M-best'] is not old_runtime.optimizers['M-best']
    assert new_runtime.optimizers['M-best'].state == {}
    old_state = old_runtime.models['M-best'].state_dict()
    assert all(torch.equal(value, old_state[key])
               for key, value in new_runtime.models['M-best'].state_dict().items())
    assert torch.equal(rng, torch.random.get_rng_state())
    assert all(value == 0 for key, value in res.snapshot().items()
               if key.startswith(('attempted_', 'completed_')))


def test_reader_is_the_only_added_source_module() -> None:
    from cipher_lab_plugins.innovation1.source import source_identity

    source = source_identity()
    assert len(source) == 154  # +2 core expert/representation files and 7 method modules.
    assert source['cipher_lab_plugins/innovation1/four_single/speck_replay.py'] == sha256(
        Path('plugins/cipher_lab_plugins/innovation1/four_single/speck_replay.py').read_bytes()
    ).hexdigest()


@pytest.mark.parametrize('fault', ['', 'bad-source', 'checkpoint', 'disk', 'strict', 'tables'])
def test_forty_epoch_fit_reloads_before_fresh_test(fault: str, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    import random

    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.data import derive_seed
    from cipher_lab_plugins.innovation1.four_single import speck_runtime, training
    from cipher_lab_plugins.innovation1.four_single.config import make_policy
    from cipher_lab_plugins.innovation1.resources import Resources
    from cipher_lab_plugins.innovation1.single_train import data

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Clocks, Meter

    recipe, original, _ = _archive(tmp_path, 'not-ready' if fault == 'bad-source' else '')
    clock = Clocks()
    res = Resources(Meter(make_policy(recipe, clock), clock, lambda: 0))
    root = tmp_path / 'new'
    source = {'artificial/new.py': 'b' * 64}
    store = RunStore.claim(root, RUN_ID, output_bytes=2**30, needs_models=True,
                           model_slots=('M-best',), source_supplier=lambda: source)
    record_path = root / 'data' / RUN_ID / 'run.json'
    model_path = root / 'models' / RUN_ID / 'M-best.pt'
    rates: list[float] = []
    dev_epochs: list[int] = []
    checkpoints: list[int] = []
    domains: list[tuple[str, str]] = []
    restored = False
    private_draws: list[bytes] = []
    oracle_calls: list[tuple[int, ...]] = []
    seeds = derive_seed

    def checked_seed(streams: Any, task: Any, split: str, index: int, purpose: str) -> int:
        if split == 'test':
            assert restored and streams.namespace == NAMESPACE
            persisted = json.loads(record_path.read_bytes())['summary']['persisted_reload']
            assert persisted['epoch'] == 17
            assert persisted['sha256'] == sha256(model_path.read_bytes()).hexdigest()
        else:
            assert split == 'train' and purpose == 'shuffle' and streams.namespace == OLD_NAMESPACE
        domains.append((split, streams.namespace))
        return seeds(streams, task, split, index, purpose)

    class FakePublic:
        def __init__(self, seed: int) -> None:
            self.word = seed % 10000

        def getrandbits(self, bits: int) -> int:
            assert restored and bits == 64
            self.word += 1
            return self.word

        def shuffle(self, rows: Any) -> None:
            rows.reverse()

    def private(width: int) -> bytes:
        assert restored and width == 16
        raw = (len(private_draws) + 1).to_bytes(16, 'big')
        private_draws.append(raw)
        return raw

    def cipher(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> tuple[int, ...]:
        assert restored and rounds == 7 and len(points) == 2
        assert key == (len(private_draws), 0, 0, 0)
        oracle_calls.append(points)
        return points

    class FakeRuntime:
        def __init__(self, contract: Any, check: Callable[[], None]) -> None:
            assert contract is recipe
            check()

        def metadata(self) -> dict[str, Any]:
            return {'M-best': dict(parameters=1087509, geometry={'artificial': 'a' * 64})}

        def prepare(self, batch: Any) -> tuple[Any, Any]:
            if batch.split == 'train':
                assert batch.namespace == OLD_NAMESPACE and not private_draws
            elif batch.split == 'test':
                assert restored and batch.namespace == NAMESPACE
            else:
                assert batch.split == 'dev' and not restored
            return batch, batch.labels

        def update(self, slot: str, task: Any, batch: Any, y: Any, lr: float,
                   resources: Resources) -> float:
            assert slot == 'M-best' and task == recipe.tasks[0]
            assert batch.index == len(rates) and not private_draws
            saved = json.loads(record_path.read_bytes())['summary']
            assert saved['pool_status'] == 'READY'
            assert saved['pools']['SPECK']['train']['origin'] == 'reused'
            rates.append(lr)
            resources.reserve('forward_rows', batch.groups)
            resources.complete('forward_rows', batch.groups)
            return .7

        def predict(self, slot: str, task: Any, batch: Any) -> Any:
            assert slot == 'M-best' and task == recipe.tasks[0]
            if batch.split == 'test':
                assert restored
                margin = 3.
            else:
                epoch = len(rates) // 9
                dev_epochs.append(epoch)
                # Strict minimum at 17, exact tie at 18, worse thereafter.
                margin = 1. if epoch < 17 else 2. if epoch <= 18 else 1.5
            return (2 * batch.labels.astype(np.float64) - 1) * margin

        def routes(self) -> dict[str, Any]:
            return {'SPECK': {'word': .5, 'nibble': .5}}

        def read_tables(self) -> dict[str, Any]:
            if restored and fault == 'tables':
                return {}
            return cast(dict[str, Any], recipe.to_dict()['routing']['read_tables'])

        def checkpoint(self, slot: str, identity: Any) -> bytes:
            if fault == 'checkpoint':
                raise ValueError('artificial save failure')
            assert identity['source'] == source and identity['recipe'] == recipe.to_dict()
            checkpoints.append(identity['epoch'])
            return json.dumps(identity, sort_keys=True).encode()

        def release(self) -> None:
            assert len(rates) == 360 and not private_draws
            if fault == 'disk':
                model_path.write_bytes(b'artificial corruption')

        def restore(self, slot: str, raw: bytes, identity: Any) -> None:
            nonlocal restored
            assert slot == 'M-best' and raw == model_path.read_bytes()
            assert json.loads(raw) == identity and identity['epoch'] == 17 and not private_draws
            if fault == 'strict':
                raise ValueError('CHECKPOINT_INVALID')
            restored = True

    # Keep the real assembler, Pools.test/Provider, reader, _fit and owner lifecycle.
    # Only the numerical runtime and scientific dependencies are explicit fakes.
    import secrets

    from cipher_lab.ciphers import speck64

    monkeypatch.setattr(speck_runtime, 'SpeckRuntime', FakeRuntime)
    monkeypatch.setattr(secrets, 'token_bytes', private)
    monkeypatch.setattr(speck64, 'encrypt_many', cipher)
    monkeypatch.setattr(random, 'Random', FakePublic)
    monkeypatch.setattr(np.random, 'default_rng', ArtificialRng)
    monkeypatch.setattr(data, 'derive_seed', checked_seed)
    monkeypatch.setattr(data.FixedPairPool, 'prepare_pool', forbidden)
    monkeypatch.setattr(training, 'official', lambda rec, _: rec)
    monkeypatch.setattr(application, 'official_four_single', lambda rec, _: rec)
    monkeypatch.setattr(application, 'validate_speck_launch', lambda *_, **__: None)
    monkeypatch.setattr(application, 'prepare_device', lambda *_: None)
    original_open = Path.open
    opened = []

    def allow_three_inputs(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.is_relative_to(tmp_path / 'old'):
            assert path in original and args == ('rb',)
            opened.append(path.name)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', allow_three_inputs)
    application.execute(recipe, store, res, gpu_uuid=recipe.to_dict()['gpu_uuid'], run_id=RUN_ID)
    assert cli._finish(store, root, RUN_ID, resources=res) == (
        6 if fault == 'disk' else 4 if fault else 0)
    finish = json.loads(capsys.readouterr().out)
    assert finish['report_status'] == ('FAILED' if fault == 'disk' else 'SAVED')
    monkeypatch.setattr(Path, 'open', original_open)
    assert all(path.read_bytes() == raw for path, raw in original.items())
    saved = json.loads(record_path.read_bytes())
    summary = saved['summary']
    assert opened == (['run.json'] if fault == 'bad-source' else
                      ['run.json', 'train-SPECK.npz', 'dev-SPECK.npz'])
    assert not any(ref.startswith(('dataset/train-', 'dataset/dev-')) for ref in saved['artifacts'])
    if fault:
        assert saved['status'] == 'FAILED'
        assert not summary.get('test') and 'persisted_reload' not in summary and not private_draws
        assert not any(split == 'test' for split, _ in domains)
        if fault == 'bad-source':
            assert summary['reason'] == 'POOL_SOURCE_INVALID' and not rates
        return
    assert saved['status'] == 'SUCCEEDED' and summary['reason'] == 'COMPLETE'
    assert dev_epochs == list(range(1, 41)) and checkpoints == [1, 17]
    assert summary['best']['epoch'] == summary['persisted_reload']['epoch'] == 17
    assert summary['training_termination'] == dict(reason='EPOCH_CEILING', completed_epochs=40)
    assert rates[0] == .001 and rates[-1] == .0001
    assert rates[89] > .0008 and rates[90] < rates[89]  # not 10-epoch + constant
    assert rates[179] == pytest.approx(.000552, abs=.000002)
    assert len(private_draws) == len(oracle_calls) == 8
    assert summary['test_protocol'] == dict(source='fresh', sampling_domain='test',
                                             prior_test_reuse=False)
    for kind in ('attempted', 'completed'):
        assert saved['counts'][f'{kind}_optimizer_updates'] == 360
        assert saved['counts'][f'{kind}_forward_rows'] == 1608
        assert saved['counts'][f'{kind}_real_blocks'] == 16
        assert saved['counts'][f'{kind}_null_words'] == 0
    panel = summary['test']['SPECK']['panel']
    assert panel['origin'] == 'fresh' and panel['namespace'] == NAMESPACE
    raw = (record_path.parent / panel['ref']).read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as packed:
        meta = json.loads(packed['metadata'].tobytes())
        assert meta['best'] == summary['persisted_reload'] and meta['namespace'] == NAMESPACE
        assert 'reused_input' not in meta
        assert packed['labels'][:, 0].tolist() == [1, 1, 0, 0, 1, 1, 0, 0]
        assert [a ^ b == 551903297536 for a, b in oracle_calls] == [
            True, True, False, False, True, True, False, False]
    assert len(summary['batch_refs']) == 40
    ledger = [row for ref in summary['batch_refs']
              for row in json.loads((record_path.parent / ref).read_bytes())]
    assert len(ledger) == 360 and all(row['completed'] for row in ledger)
