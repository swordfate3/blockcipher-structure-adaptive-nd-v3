"""Real assembler/reader/stage loop/owner/runtime/TEST seams, artificial science only."""
from __future__ import annotations

import io
import json
import random
import secrets
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.innovation1.tests.test_speck64_r7_40epoch import ArtificialRng, _archive
from plugin_isolation import forbidden


@pytest.fixture(autouse=True)
def explicit_speck64_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.innovation1.four_single.models import SinglePairM

    from cipher_lab.ciphers import speck64

    for obj, attr in ((speck64, 'encrypt_many'), (secrets, 'token_bytes'),
                      (random, 'Random'), (np.random, 'default_rng'),
                      (torch, 'manual_seed'), (SinglePairM, 'forward')):
        monkeypatch.setattr(obj, attr, forbidden)
    for obj, names in (
        (random, ('random', 'getrandbits', 'shuffle', 'seed')),
        (np.random, ('seed', 'rand', 'randn', 'permutation', 'shuffle', 'RandomState')),
        (torch, ('rand', 'randn', 'randint', 'randperm', 'seed')),
    ):
        for name in names:
            monkeypatch.setattr(obj, name, forbidden)


@pytest.mark.parametrize('fault', ['', 'cli', 'preflight', 'r7-recheck', 'r5-strict', 'r6-strict',
                                   'r7-strict', 'dev', 'update', 'store', 'source', 'budget',
                                   'r5-disk', 'reload-tables', 'dev-audit',
                                   'best-register-write', 'best-snapshot-write', 'pending-nan',
                                   'pending-nan-snapshot'])
def test_curriculum_fake_chain(fault: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                               capsys: pytest.CaptureFixture[str]) -> None:
    import torch
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1 import source as source_module
    from cipher_lab_plugins.innovation1.data import derive_seed
    from cipher_lab_plugins.innovation1.four_single import speck_curriculum, speck_runtime, training
    from cipher_lab_plugins.innovation1.four_single.config import SLOT, make_policy
    from cipher_lab_plugins.innovation1.four_single.models import SinglePairM
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import (
        CURRICULUM,
        PROGRESS_LIMIT,
        SLOTS,
        estimate,
    )
    from cipher_lab_plugins.innovation1.four_single.speck_runtime import SpeckM, SpeckRuntime
    from cipher_lab_plugins.innovation1.resources import Resources, ResourceStop
    from cipher_lab_plugins.innovation1.single_train import data
    from cipher_lab_plugins.innovation1.single_train.config import learning_rate
    from torch import nn

    from cipher_lab.artifacts import RunStore
    from cipher_lab.ciphers import speck64
    from cipher_lab.execution import Clocks, Meter
    from cipher_lab.models.shared_m.spec import STEM_NAMES
    from cipher_lab.representations.neighborhoods import neighborhood_indices
    from cipher_lab.representations.speck import speck_word_table

    old, original, _ = _archive(tmp_path, 'not-ready' if fault == 'preflight' else '')
    recipe = replace(CURRICULUM, training=replace(old.training, epochs=20),
                     pool_source=old.pool_source)
    root = tmp_path / 'new'
    source = {'artificial/new.py': 'b' * 64}
    changed = False
    clock = Clocks()
    res = Resources(Meter(make_policy(recipe, clock), clock, lambda: 0))
    store: Any = None
    review_fault = fault in ('dev-audit', 'best-register-write', 'best-snapshot-write',
                            'pending-nan', 'pending-nan-snapshot')
    cli_entry = fault == 'cli' or review_fault

    def source_supplier() -> dict[str, str]:
        return {'artificial/new.py': 'c' * 64} if changed else source

    if not cli_entry:
        store = RunStore.claim(root, recipe.run_id, output_bytes=2**30, needs_models=True,
                               model_slots=SLOTS, source_supplier=source_supplier)
    owner = root / 'data' / recipe.run_id / 'run.json'
    events: list[tuple[str, Any]] = []
    rates: dict[int, list[float]] = {r: [] for r in (5, 6, 7)}
    seeds: list[tuple[str, int, str]] = []
    opened: list[str] = []
    real_open = Path.open

    def only_three(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.is_relative_to(tmp_path / 'old'):
            assert path in original and args == ('rb',)
            opened.append(path.name)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', only_three)

    class ManualSpeck(SpeckM):
        def __init__(self) -> None:
            # Format/parameter construction only, no initializer or NN forward.
            nn.Module.__init__(self)
            self.weight = nn.Parameter(torch.tensor([0., 1.]))
            self.unused = nn.Parameter(torch.tensor([2.]))
            self.add_module('shared', nn.Module())
            self.shared.stems = nn.ModuleDict()
            for name in STEM_NAMES:
                s = nn.Module()
                s.register_buffer('indices', neighborhood_indices(name))
                self.shared.stems[name] = s
            self.register_buffer('skinny_column', torch.tensor([[0, 64]], dtype=torch.int64))
            self.register_buffer('speck_word', torch.tensor(speck_word_table(), dtype=torch.int64))

        def route_weights(self, public: Any) -> dict[str, float]:
            return {'word': .5, 'nibble': .5}

    constructed: list[Any] = []
    adam: list[Any] = []

    def manual_build(contract: Any, cls: Any) -> Any:
        assert contract == recipe and cls is SpeckM
        assert opened == ['run.json', 'train-SPECK.npz', 'dev-SPECK.npz']
        events.append(('model', 1))
        model = ManualSpeck()
        constructed.append(model)
        return model

    class ManualAdam:
        def __init__(self, parameters: Any, **kwargs: Any) -> None:
            assert len(constructed) == 1 and not adam
            params = list(parameters)
            self.param_groups = [dict(params=params, **kwargs)]
            self.state = {params[0]: dict(step=torch.tensor(0.),
                exp_avg=torch.tensor([.25, .5]), exp_avg_sq=torch.tensor([.5, .75]))}
            adam.append(self)
            events.append(('adam', 1))

        load_state_dict = forbidden

    tensor = torch.tensor

    def cpu_tensor(*args: Any, **kwargs: Any) -> Any:
        kwargs['device'] = 'cpu'
        return tensor(*args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    monkeypatch.setattr(nn.Module, 'to', lambda self, *args, **kwargs: self)
    monkeypatch.setattr(speck_runtime, 'build', manual_build)
    monkeypatch.setattr(torch.optim, 'Adam', ManualAdam)
    monkeypatch.setattr(SpeckRuntime, 'release', forbidden)
    monkeypatch.setattr(SpeckRuntime, 'restore', forbidden)
    monkeypatch.setattr(SinglePairM, 'forward', forbidden)
    reloaded: list[int] = []
    real_reload = SpeckRuntime.reload_live

    def reload(self: Any, slot: str, raw: bytes, metadata: Any) -> Any:
        stage = metadata['task']['rounds']
        assert metadata['stage']['key'] == f'r{stage}' and metadata['schema'] == 2
        assert metadata['recipe'] == recipe.to_dict() and metadata['source'] == source
        assert self.models[SLOT] is constructed[0] and self.optimizers[SLOT] is adam[0]
        assert float(adam[0].state[constructed[0].weight]['step']) == (stage - 4) * 180
        assert metadata['stage']['checkpoint_slot'] == SLOTS[stage - 5]
        assert metadata['upstream_sha256'] == (None if stage == 5 else
            json.loads(owner.read_bytes())['summary']['progress']['stages'][f'r{stage-1}']['best']['sha256'])
        assert len(rates[stage]) == 180
        if fault == f'r{stage}-strict':
            raise ValueError('CHECKPOINT_INVALID')
        proof = real_reload(self, slot, raw, metadata)
        reloaded.append(stage)
        events.append(('reload', stage))
        if stage == 5 and fault == 'r7-recheck':
            p = next(p for p in original if p.name == 'dev-SPECK.npz')
            with real_open(p, 'wb') as stream:
                stream.write(b'artificial corruption')
        return proof

    monkeypatch.setattr(SpeckRuntime, 'reload_live', reload)
    real_read = RunStore.read_model

    def read_model(self: Any, ref: str, digest: str, limit: int) -> bytes:
        if fault == 'r5-disk':
            (root / 'models' / recipe.run_id / Path(ref).name).write_bytes(b'artificial corruption')
        return real_read(self, ref, digest, limit)

    monkeypatch.setattr(RunStore, 'read_model', read_model)
    read_tables = SpeckRuntime.read_tables

    def tables(self: Any) -> dict[str, Any]:
        if fault == 'reload-tables' and reloaded:
            return {}
        return read_tables(self)

    monkeypatch.setattr(SpeckRuntime, 'read_tables', tables)

    def prepare(self: Any, batch: Any) -> tuple[Any, Any]:
        if batch.split == 'test':
            assert reloaded == [5, 6, 7] and self.current_task.rounds == 7
        return batch, batch.labels

    def update(self: Any, slot: str, task: Any, batch: Any, y: Any, lr: float,
               resources: Resources) -> float:
        nonlocal changed
        r = task.rounds
        assert self.current_task == task and batch.index == len(rates[r])
        assert self.models[SLOT] is constructed[0] and self.optimizers[SLOT] is adam[0]
        if fault == 'budget' and r == 6:
            raise ResourceStop('FAKE_BUDGET')
        if fault == 'update' and r == 6:
            raise ValueError('artificial update failure')
        rates[r].append(lr)
        # Artificial bookkeeping, not an optimizer update.
        adam[0].state[constructed[0].weight]['step'].fill_(sum(map(len, rates.values())))
        resources.reserve('forward_rows', batch.groups)
        resources.complete('forward_rows', batch.groups)
        if fault == 'source' and r == 5:
            changed = True
        return .7

    dev_count_fault = False
    injected = False
    complete = res.complete

    def complete_count(kind: str, amount: int) -> None:
        nonlocal injected
        if fault == 'dev-audit' and dev_count_fault and not injected and kind == 'forward_rows':
            injected = True
            complete(kind, amount - 1)  # artificial completed DEV accounting off by one
        else:
            complete(kind, amount)

    monkeypatch.setattr(res, 'complete', complete_count)
    rate = learning_rate

    def invalid_rate(rec: Any, cycle: int, **kwargs: Any) -> float:
        nonlocal injected
        if fault == 'pending-nan' and cycle == 1:
            injected = True
            return float('nan')
        return rate(rec, cycle, **kwargs)

    monkeypatch.setattr(training, 'learning_rate', invalid_rate)
    stage_loop: Any = training.train_stage

    def invalid_pending(*args: Any, **kwargs: Any) -> Any:
        hooks = args[-1]
        local = args[4]

        def flush() -> None:
            nonlocal injected
            if fault == 'pending-nan-snapshot' and len(local['pending']) > 1 and not injected:
                injected = True
                local['pending'][0]['lr'] = float('nan')  # not progress.last_batch
            hooks.flush()

        return stage_loop(*args[:-1], replace(hooks, flush=flush), **kwargs)

    monkeypatch.setattr(speck_curriculum, 'train_stage', invalid_pending)

    def predict(self: Any, slot: str, task: Any, batch: Any) -> Any:
        nonlocal dev_count_fault
        r = task.rounds
        if fault == 'dev-audit' and batch.split == 'dev':
            dev_count_fault = True
        if batch.split == 'dev' and fault == 'dev' and r == 6:
            raise ValueError('artificial incomplete dev')
        epoch = len(rates[r]) // 9
        margin = 2. if epoch in (2, 3) else 1.
        if batch.split == 'test':
            assert r == 7 and reloaded == [5, 6, 7]
            events.append(('test-score', r))
        return (2 * batch.labels.astype(np.float64) - 1) * margin

    monkeypatch.setattr(SpeckRuntime, 'prepare', prepare)
    monkeypatch.setattr(SpeckRuntime, 'update', update)
    monkeypatch.setattr(SpeckRuntime, 'predict', predict)

    def seed(streams: Any, task: Any, split: str, index: int, purpose: str) -> int:
        seeds.append((streams.namespace, index, purpose))
        if task.rounds == 6:
            assert 5 in reloaded
        if split == 'test':
            assert reloaded == [5, 6, 7] and streams.namespace == recipe.namespace
        return derive_seed(streams, task, split, index, purpose)

    class PublicFake:
        def __init__(self, value: int) -> None:
            self.value = value % 10000

        def getrandbits(self, bits: int) -> int:
            assert bits == 64
            self.value += 1
            return self.value

        def shuffle(self, rows: Any) -> None:
            rows.reverse()

    def private(width: int) -> bytes:
        assert width == 16 and constructed and len(opened) >= 3
        return bytes(16)

    def cipher(points: tuple[int, ...], key: Any, rounds: int) -> tuple[int, ...]:
        assert key == (0, 0, 0, 0)
        if rounds == 6:
            assert reloaded == [5]
        if rounds == 7:
            assert reloaded == [5, 6, 7]  # no lower-round TEST, no r7 pool generation
        events.append(('cipher', rounds))
        return points

    monkeypatch.setattr(data, 'derive_seed', seed)
    monkeypatch.setattr(random, 'Random', PublicFake)
    monkeypatch.setattr(np.random, 'default_rng', ArtificialRng)
    monkeypatch.setattr(secrets, 'token_bytes', private)
    monkeypatch.setattr(speck64, 'encrypt_many', cipher)
    monkeypatch.setattr(speck_curriculum, 'official', lambda rec, run_id: rec)
    monkeypatch.setattr(application, 'official_four_single', lambda rec, run_id: rec)
    monkeypatch.setattr(application, 'validate_curriculum_launch', lambda *args, **kwargs: None)
    monkeypatch.setattr(application, 'prepare_device', lambda *args: None)
    atomic = RunStore._atomic

    model_writes = 0

    def write(self: Any, path: Path, raw: bytes) -> None:
        nonlocal model_writes, injected
        if fault == 'store' and path.name == 'M-r6-best.pt':
            raise OSError('artificial storage failure')
        if path.name == 'run.json' and model_writes == 2 and not injected:
            proposed = json.loads(raw)
            candidate = proposed['summary'].get('progress', {}).get('stages', {}).get('r5', {})
            if (fault == 'best-register-write' or fault == 'best-snapshot-write'
                    and candidate.get('best', {}).get('epoch') == 2):
                injected = True
                raise OSError('one-shot owner write after best replacement')
        atomic(self, path, raw)
        if path.name == 'M-r5-best.pt':
            model_writes += 1

    monkeypatch.setattr(RunStore, '_atomic', write)
    if cli_entry:
        real_claim = RunStore.claim
        captured: dict[str, Any] = {}

        def claim(cls: type[Any], /, launch_root: Path, run_id: str, **kwargs: Any) -> Any:
            nonlocal store
            assert launch_root == root and kwargs['model_slots'] == SLOTS
            captured['slots'] = kwargs['model_slots']
            store = real_claim(launch_root, run_id, **kwargs)
            return store

        def resources(rec: Any, *, started_at: Any = None) -> Any:
            assert rec == recipe and started_at is not None
            captured['started_at'] = started_at
            return res

        fake_config = tmp_path / 'artificial.json'
        fake_config.write_text(json.dumps(recipe.to_dict()))
        monkeypatch.setattr(cli, 'load_config', lambda path: recipe)
        monkeypatch.setattr(cli, 'official_four_single', lambda rec, run_id: rec)
        monkeypatch.setattr(cli, 'validate_curriculum_launch', lambda *args, **kwargs: None)
        monkeypatch.setattr(application, 'make_resources', resources)
        monkeypatch.setattr(source_module, 'source_identity', source_supplier)
        monkeypatch.setattr(RunStore, 'claim', classmethod(claim))
        exit_code = cli.main(['run', '--config', str(fake_config), '--root', str(root),
                              '--id', recipe.run_id, '--gpu-uuid', recipe.to_dict()['gpu_uuid']])
        assert captured['slots'] == SLOTS and captured['started_at'] is not None
    else:
        application.execute(recipe, store, res, gpu_uuid=recipe.to_dict()['gpu_uuid'],
                            run_id=recipe.run_id)
        exit_code = cli._finish(store, root, recipe.run_id, resources=res)
    finish = json.loads(capsys.readouterr().out)
    if review_fault:
        assert injected, 'test must reach the reviewed failure window'
        saved = json.loads(owner.read_bytes())
        assert saved['status'] == 'FAILED', finish
        summary = saved['summary']
        progress = summary['progress']
        stage = progress['stages']['r5']
        assert not rates[6] and not rates[7] and not reloaded
        assert not summary.get('test') and not progress['transitions']
        assert not any(ref.startswith('dataset/test-') for ref in saved['artifacts'])
        if fault == 'dev-audit':
            assert stage['completed_dev_epochs'] == 0 and stage['curves'] == []
            assert stage['best'] == {}
            assert saved['counts']['attempted_forward_rows'] == 40
            assert saved['counts']['completed_forward_rows'] == 39
        elif fault.startswith('best-'):
            assert model_writes == 2
            registered = saved['artifacts']['model/M-r5-best.pt']
            raw = (root / 'models' / recipe.run_id / 'M-r5-best.pt').read_bytes()
            assert registered['sha256'] == sha256(raw).hexdigest()
            assert registered['bytes'] == len(raw)
            best = stage['best']
            assert not best or all(best[k] == registered[k] for k in ('sha256', 'bytes'))
            assert best == {}, 'replacement failure must leave best explicitly unconfirmed'
        else:
            assert summary['progress_scope'] == 'LAST_COMMITTED_BEFORE_BOUND'
            assert summary['reason'] == 'CURRICULUM_PROGRESS_BOUND'
            assert summary['pending'] and summary['pending'][-1]['cycle'] == 0
            assert np.isfinite(summary['pending'][-1]['lr'])
            assert saved['counts']['completed_optimizer_updates'] == (
                9 if fault == 'pending-nan-snapshot' else 2)
        assert finish['report_status'] == 'SAVED' and exit_code == 4, finish
        assert finish['artifact_integrity'] == 'VERIFIED'
        assert not any(point.get('local_updates') is None or point.get('global_updates') is None
                       for point in stage['curves'])
        result = root / 'result' / recipe.run_id
        text = (result / 'report.md').read_text(encoding='utf-8')
        assert '保存状态：FAILED' in text and '未保存' in text
        assert json.loads((result / 'source.json').read_bytes())['run_sha256'] == sha256(
            owner.read_bytes()).hexdigest()
        return
    assert finish['report_status'] == ('FAILED' if fault == 'r5-disk' else 'SAVED')
    failure = fault not in ('', 'cli')
    assert exit_code == (6 if fault == 'r5-disk' else
                         3 if fault in ('budget', 'source') else 4 if failure else 0)
    saved = json.loads(owner.read_bytes())
    summary = saved['summary']
    progress = summary['progress']
    assert len(json.dumps(progress, separators=(',', ':')).encode()) <= PROGRESS_LIMIT
    assert store._failure_evidence_key == 'progress'
    if failure:
        assert saved['status'] != 'SUCCEEDED' and not summary.get('test')
        assert not any(e == 'test-score' for e, _ in events)
        assert not any(ref.startswith('dataset/test-') for ref in saved['artifacts'])
        if fault == 'preflight':
            assert not constructed and not events
        elif fault in ('r5-strict', 'source', 'r5-disk', 'reload-tables'):
            assert not rates[6] and not rates[7]
        elif fault in ('r6-strict', 'dev', 'update', 'store', 'budget'):
            assert not rates[7]
        elif fault == 'r7-recheck':
            assert len(rates[6]) == 180 and not rates[7]
            assert summary['reason'] == 'POOL_SOURCE_INVALID'
        if fault == 'update':
            assert saved['counts']['attempted_optimizer_updates'] == 181
            assert saved['counts']['completed_optimizer_updates'] == 180
        if fault == 'dev':
            assert progress['stages']['r6']['completed_dev_epochs'] == 0
            assert not progress['stages']['r6']['best']
        return
    assert exit_code == 0 and saved['status'] == 'SUCCEEDED'
    assert len(constructed) == len(adam) == 1 and reloaded == [5, 6, 7]
    assert opened == ['run.json', 'train-SPECK.npz', 'dev-SPECK.npz'] * 2
    assert [s['best']['epoch'] for s in progress['stages'].values()] == [2, 2, 2]
    assert len(progress['transitions']) == 2 and progress['final_reload']['optimizer_preserved']
    assert progress['construction_counts'] == dict(models=1, initializations=1, adam=1,
                                                  stage_fits=3)
    for i, (key, stage) in enumerate(progress['stages'].items()):
        assert stage['status'] == 'COMPLETE' and stage['completed_dev_epochs'] == 20
        assert stage['updates'] == dict(attempted=180, completed=180)
        assert stage['stage_end'] == dict(local_updates=180, global_updates=(i + 1) * 180)
        assert stage['best']['slot'] == SLOTS[i] and stage['best']['local_updates'] == 18
        assert stage['best']['global_updates'] == i * 180 + 18
        assert len(stage['curves']) == 20
        assert rates[5 + i][0] == .001 and rates[5 + i][-1] == .0001
        assert stage['pools']['train']['namespace'] == recipe.stages[i].namespace
    totals = estimate(recipe)
    for kind in ('attempted', 'completed'):
        for unit in ('real_blocks', 'forward_rows', 'optimizer_updates', 'null_words'):
            assert saved['counts'][f'{kind}_{unit}'] == totals[unit]
    for s in recipe.stages:
        assert {i for ns, i, p in seeds
                if ns == s.shuffle_namespace and p == 'shuffle'} == set(range(20))
    assert len(summary['batch_refs']) == 60 and len(saved['artifacts']) == 68
    ledger = [row for ref in summary['batch_refs']
              for row in json.loads((owner.parent / ref).read_bytes())]
    assert [row['global_cycle'] for row in ledger] == list(range(540))
    assert all(len(json.dumps(row).encode()) <= 1024 and row['completed'] for row in ledger)
    for ref, art in saved['artifacts'].items():
        if not ref.endswith('.npz'):
            continue
        raw = (owner.parent / ref).read_bytes()
        assert sha256(raw).hexdigest() == art['sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            meta = json.loads(archive['metadata'].tobytes())
            assert meta['schema'] == 2 and meta['recipe'] == recipe.to_dict()
            assert meta['stage']['key'] in ('r5', 'r6', 'r7')
            if meta['split'] == 'test':
                assert meta['best'] == progress['final_reload']
    monkeypatch.setattr(Path, 'open', real_open)
    assert all(path.read_bytes() == raw for path, raw in original.items())


def test_stage_data_facade_forbids_early_test_and_releases_preflight(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import weakref

    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import CURRICULUM
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_data import CurriculumPools
    from cipher_lab_plugins.innovation1.four_single.speck_replay import SpeckReplay

    old, _, _ = _archive(tmp_path)
    recipe = replace(CURRICULUM, training=old.training, pool_source=old.pool_source)

    class CheckOnly:
        def check(self) -> None:
            pass

        def reserve(self, unit: str, amount: int) -> None:
            forbidden()

        def complete(self, unit: str, amount: int) -> None:
            forbidden()

    refs: list[Any] = []
    real_bind = SpeckReplay.bind

    def bind(self: Any, visit: Any) -> Any:
        dev, evidence = real_bind(self, visit)
        refs.extend((weakref.ref(dev['SPECK']), weakref.ref(self._train)))
        return dev, evidence

    monkeypatch.setattr(SpeckReplay, 'bind', bind)
    pools = CurriculumPools(recipe, CheckOnly())
    for stage in recipe.stages:
        with pytest.raises(ValueError, match='TEST_ORDER'):
            pools.test(stage.task, lambda _: None)
    with pytest.raises(ValueError, match='POOL_ORDER'):
        pools.attach_science(forbidden, forbidden)
    with pytest.raises(ValueError, match='STAGE_POOL_ORDER'):
        pools.enter(recipe.stages[0], lambda _: None, lambda _: None)
    pools.preflight(lambda _: None)
    assert len(refs) == 2 and all(ref() is None for ref in refs)
    pools.attach_science(forbidden, forbidden)
    with pytest.raises(ValueError, match='STAGE_POOL_ORDER'):
        pools.enter(recipe.stages[1], lambda _: None, lambda _: None)
    for stage in recipe.stages:
        with pytest.raises(ValueError, match='TEST_ORDER'):
            pools.test(stage.task, lambda _: None)


@pytest.mark.parametrize('status', ['SUCCEEDED', 'STOPPED', 'FAILED'])
def test_saved_only_curriculum_report(status: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import CURRICULUM
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_report import render

    original = builtins.__import__

    def static(name: str, *args: Any, **kwargs: Any) -> Any:
        assert not name.startswith(('torch', 'numpy', 'cipher_lab.ciphers', 'secrets'))
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', static)
    monkeypatch.setattr(Path, 'open', forbidden)
    point = dict(epoch=2, local_updates=3600, global_updates=75600,
                 train_bce={'SPECK': .65}, dev={'SPECK': dict(groups=1000000, bce=.6, accuracy=.7)})
    saved = dict(run_id=CURRICULUM.run_id, run_ref=f'data/{CURRICULUM.run_id}/run.json',
                 run_sha256='b' * 64, status=status, recipe=CURRICULUM.to_dict(),
                 counts={}, source={'fake/source.py': 'a' * 64}, artifacts={},
                 summary=dict(reason='<ARTIFICIAL>', progress=dict(stages={
                     'r7': dict(curves=[point])}), test={}))
    files = render(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for value in ('5→6→7', '20 epoch', 'Adam 状态连续不回滚', '并列取早', '不早停',
                      '0.6854400634765625', '0.6838607788085938', '不能唯一归因于课程',
                      '|r7|2|3600|75600|0.65|0.6|70.0000|', '未保存'):
            assert value in text
    assert '&lt;ARTIFICIAL&gt;' in files['index.html'].decode()
    assert json.loads(files['source.json'])['run_sha256'] == 'b' * 64


def test_report_rejects_best_not_matching_registered_artifact() -> None:
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import CURRICULUM
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_report import render

    ref = 'model/M-r5-best.pt'
    saved: dict[str, Any] = dict(
        run_id=CURRICULUM.run_id, run_ref=f'data/{CURRICULUM.run_id}/run.json',
        run_sha256='b' * 64, status='FAILED', recipe=CURRICULUM.to_dict(),
                 counts={}, source={'fake/source.py': 'a' * 64},
                 artifacts={ref: dict(kind='model', sha256='c' * 64, bytes=10)},
                 summary=dict(progress=dict(stages={'r5': dict(best=dict(
                     slot='M-r5-best', ref=ref, sha256='d' * 64, bytes=9, epoch=1,
                     local_updates=1800, global_updates=1800, dev_bce=.6))})))
    with pytest.raises(ValueError, match='CURRICULUM_BEST_EVIDENCE'):
        render(saved)
    saved['summary']['progress']['stages']['r5']['best'] = {}
    assert '未保存' in render(saved)['report.md'].decode()


def test_progress_bound_is_finite_and_core_failure_wrapper_safe() -> None:
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum import _validate_progress
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import PROGRESS_LIMIT

    from cipher_lab.artifacts import _encode

    small = dict(stages={}, finite=0., padding='x' * (PROGRESS_LIMIT - 256))
    _validate_progress(small)
    assert len(_encode(dict(progress=small))) < 128 * 1024
    for bad in (dict(padding='x' * PROGRESS_LIMIT), dict(value=float('nan')),
                dict(value=float('inf'))):
        with pytest.raises(ValueError, match='CURRICULUM_PROGRESS_BOUND'):
            _validate_progress(bad)
