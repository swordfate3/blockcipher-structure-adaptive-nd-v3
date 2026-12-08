"""Finite curriculum contracts: artificial panels/fake updates only, no science."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_speck_resnet_pairs import artificial_panel, fake_meter, source_fixture
from test_speck_resnet_pairs import recipe as scratch_recipe

METHOD = 'speck-resnet-curriculum-src-v1'


def recipe(**changes: Any) -> dict[str, Any]:
    return dict(scratch_recipe(), method=METHOD, namespace=METHOD) | changes


def test_static_config_and_formal_budget() -> None:
    from cipher_lab_plugins.arx_pairs import config
    assert config.SPECK_CURRICULUM_METHOD == METHOD
    selected = config.parse(recipe())
    assert [t.rounds for t in selected.tasks] == [4, 5, 6, 7, 8]
    assert all(t.cipher == 'SPECK' and t.difference == (128, 2147483648)
               and t.word_bits == 32 for t in selected.tasks)
    assert selected.modes == ('resnet',)
    formal = config.parse(json.loads(
        Path('configs/resnet-speck-r4-r8-curriculum.json').read_bytes()))
    assert (formal.train, formal.dev, formal.test, formal.epochs, formal.batch,
            formal.eval_batch) == (9000000, 1000000, 262144, 10, 5000, 512)
    assert 5*formal.epochs*(formal.train//formal.batch) == 90000
    assert 5*formal.epochs*(formal.train+formal.dev)+formal.test == 500262144
    assert 2*(formal.train+formal.dev) == 20000000
    assert (formal.init_seed, formal.sample_seed, formal.shuffle_seed) == (
        26111741, 26111742, 26111743)
    assert config.parse({}).to_dict() == config.Config().to_dict()


@pytest.mark.parametrize('change', [dict(ciphers=['LEA']), dict(ciphers=['SPECK', 'CHAM']),
    dict(ciphers=[]), dict(lea_rounds=None), dict(led_rounds=None), dict(led_difference=None),
    dict(namespace='other'), dict(source_root=''), dict(source_run_id=None),
    dict(source_run_sha256='F'*64), dict(rounds=4), dict(stages=[4, 8])])
def test_invalid_config(change: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(recipe(**change))


def test_static_check_zero_science(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys
    script = '''
import os, sys
sys.dont_write_bytecode = True
class Block:
    def find_spec(self, name, *args):
        if (name.split('.')[0] in ('torch', 'numpy', 'secrets', 'subprocess', 'multiprocessing')
            or name.startswith(('cipher_lab.ciphers', 'cipher_lab.models', 'cipher_lab.execution',
                'cipher_lab.training.', 'cipher_lab.data', 'cipher_lab_plugins.innovation1',
                'cipher_lab_plugins.arx_pairs.training',
                'cipher_lab_plugins.arx_pairs.curriculum_panels'))):
            raise AssertionError('science import: '+name)
sys.meta_path.insert(0, Block())
def forbidden(*args):
    raise AssertionError('entropy/probe')
os.urandom = forbidden
def audit(event, args):
    if event == 'open' and (isinstance(args[1], str) and any(c in args[1] for c in 'wax+')
        or isinstance(args[2], int) and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT)):
        raise AssertionError('write')
    if event in ('subprocess.Popen', 'os.system', 'os.mkdir', 'socket.connect'):
        raise AssertionError(event)
sys.addaudithook(audit)
from cipher_lab.cli import main
raise SystemExit(main(['check', '--plugin', 'cipher_lab_plugins.arx_pairs.application',
    '--config', 'configs/resnet-speck-r4-r8-curriculum.json']))
'''
    result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True,
        text=True, timeout=30, env=dict(os.environ, TMPDIR=str(tmp_path)))
    assert result.returncode == 0, result.stderr
    assert 'STATIC_CONFIG_OK' in result.stdout


def curriculum_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                       ) -> tuple[Any, dict[tuple[int, str], bytes]]:
    """Own all archive bytes/JSON. No workspace metadata or private outputs required."""
    from cipher_lab_plugins.arx_pairs import curriculum_panels as mod
    from cipher_lab_plugins.arx_pairs.config import parse
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin

    from cipher_lab.artifacts import RunStore, _encode
    r8, r8panels = source_fixture(tmp_path/'r8', monkeypatch)
    panels = {(8, s): b for s, b in r8panels.items()}
    for prefix, rounds in (('R56', (5, 6)), ('R7', (7,))):
        root, run_id = tmp_path/prefix, getattr(mod, prefix+'_ID')
        monkeypatch.setattr(mod, prefix+'_ROOT', str(root))
        method = ('innovation1-speck64-curriculum-v1' if prefix == 'R56' else
                  'innovation1-speck64-single-pair-v1')
        source = {'fake/artificial.py': '0'*64}
        tasks = [dict(cipher='SPECK', rounds=r, difference=551903297536) for r in rounds]
        stages: list[dict[str, Any]] = [dict(key=f'r{r}', task=t, namespace=f'fake-r{r}',
                       checkpoint_slot=f'M-r{r}-best', shuffle_namespace=f'fake-r{r}')
                  for r, t in zip(rounds, tasks, strict=True)]
        rec: dict[str, Any] = dict(method=method, namespace='fake-r7', run_id=run_id,
            backend='ciphers', tasks=tasks[-1:], training=dict(batch_groups=2,
                batches_per_epoch=2, dev_groups=2, test_groups=2, pairs_per_group=1),
            data={f'r{r}' if prefix == 'R56' else 'SPECK': dict(namespace=f'fake-r{r}',
                key_protocol='one-independent-128-bit-key-per-pair',
                protocol='fresh-fixed-stratified-90-10-v1') for r in rounds})
        if prefix == 'R56':
            rec['stages'] = stages
        expected_recipe = copy.deepcopy(rec)
        monkeypatch.setattr(mod, 'CURRICULUM' if prefix == 'R56' else 'SPECK_R7_DIFFALIGN',
                            SimpleNamespace(to_dict=lambda rec=expected_recipe: rec))
        summary: dict[str, Any] = dict(method=method, backend_identity='ciphers',
            synthetic=False, scientific_validation=False, reason='COMPLETE', test={})
        if prefix == 'R56':
            # Actual curriculum archive: progress.stages.rN.pools, no summary.pools.
            summary['progress'] = dict(construction_counts=dict(adam=1, initializations=1,
                models=1, stage_fits=3), stages={})
        else:
            summary.update(pool_status='READY', pools={'SPECK': {}})
        store = RunStore.claim(root, run_id, output_bytes=1000000, source_supplier=lambda: source)
        for index, stage in enumerate(stages, 1):
            r = stage['task']['rounds']
            pools: dict[str, Any] = {}
            if prefix == 'R56':
                summary['progress']['stages'][f'r{r}'] = dict(rounds=r, stage_index=index,
                    status='COMPLETE', completed_dev_epochs=2, pools=pools,
                    updates=dict(attempted=4, completed=4),
                    stage_end=dict(global_updates=4*index, local_updates=4))
            else:
                pools = summary['pools']['SPECK']
            for split, rows in (('train', 4), ('dev', 2)):
                meta = dict(schema=2 if prefix == 'R56' else 1, method=method,
                    run_id=run_id, recipe=rec, backend='ciphers', source=source,
                    cipher='SPECK', split=split, namespace=stage['namespace'], rows=rows,
                    encoding='packed-msb0-single-pair-v1')
                if prefix == 'R56':
                    meta.update(stage=stage, task=stage['task'])
                raw, meta = artificial_panel(rows, split, meta)
                panels[r, split] = raw
                pin = FilePin(len(raw), sha256(raw).hexdigest())
                monkeypatch.setattr(mod, f'R{r}_{split.upper()}', pin)
                name = f'{split}-r{r}-SPECK' if prefix == 'R56' else f'{split}-SPECK'
                store.write_dataset(name, raw)
                pools[split] = dict(ref=f'dataset/{name}.npz', **asdict(pin),
                    groups=rows, digest=meta['digest'], namespace=stage['namespace'],
                    origin='fresh')
        store.finalize(dict(status='SUCCEEDED', recipe=rec, summary=summary, counts={}))
        path = root/'data'/run_id/'run.json'
        # A source model / TEST manifest entry is deliberately absent: not consumed.
        raw = _encode(json.loads(path.read_bytes()))
        path.write_bytes(raw)
        monkeypatch.setattr(mod, prefix+'_PIN', FilePin(len(raw), sha256(raw).hexdigest()))
    return parse(recipe(source_root=r8.source_root, source_run_sha256=r8.source_run_sha256)), panels


def test_json_only_bind_and_lazy_schema_compatibility(tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import curriculum_panels as mod
    from cipher_lab_plugins.arx_pairs import saved_spn
    config, panels = curriculum_fixture(tmp_path, monkeypatch)
    calls: list[str] = []
    original = getattr(mod, '_pinned')

    def pinned(path: Path, *args: Any) -> Any:
        calls.append(path.name)
        return original(path, *args)

    monkeypatch.setattr(mod, '_pinned', pinned)
    monkeypatch.setattr(saved_spn, '_pinned', pinned)
    source = json.loads((Path(mod.R56_ROOT)/'data'/mod.R56_ID/'run.json').read_bytes())
    assert 'pools' not in source['summary']
    assert set(source['summary']['progress']['stages']) == {'r5', 'r6'}
    reader = mod.CurriculumPanels.bind(config, tmp_path/'new', 'fresh')
    assert calls == ['run.json']*3
    assert set(reader.reuse['stages']) == {'r5', 'r6', 'r7', 'r8'}
    provenance = reader.reuse['stages']['r8']
    assert provenance['source_method'] == provenance['source_recipe']['method'] == (
        'innovation1-speck64-single-pair-v1')
    assert provenance['binder_method'] == 'speck-resnet-pairs-src-v1'
    assert provenance['bound_as'] == 'panel-identity-only'
    assert set(provenance) == {'source_run_id', 'source_run_sha256', 'source_records',
        'source_recipe', 'source', 'task', 'panels', 'test_previously_observed', 'comparison',
        'source_method', 'binder_method', 'bound_as'}
    assert 'baseline' not in provenance  # Old M best/curves/TEST scores are not panel provenance.
    original_reuse = reader.r8.reuse
    assert 'baseline' in original_reuse  # Keep original binder intact; filter only the new output.
    for key in ('source_run_id', 'source_run_sha256', 'source_records', 'source_recipe',
                'source', 'task', 'panels', 'test_previously_observed', 'comparison'):
        assert provenance[key] == original_reuse[key]
    detached = reader.reuse
    detached['stages'].clear()
    assert len(reader.reuse['stages']) == 4
    for rounds in range(5, 9):
        for split in ('train', 'dev'):
            raw, x, y, digest = reader.panel(rounds, split)
            assert raw == panels[rounds, split] and digest == sha256(raw).hexdigest()
            assert x.shape == (getattr(config, split), 2, 8)
            assert y.shape == (getattr(config, split), 1)
    for rounds in range(4, 8):
        with pytest.raises(ValueError, match='INVALID_SPLIT'):
            reader.panel(rounds, 'test')
    assert all(not name.endswith(('.pt', 'test-SPECK.npz')) for name in calls)


@pytest.mark.parametrize('bad', ['rounds', 'delta', 'artifact', 'panel_pin', 'groups',
    'namespace', 'protocol', 'status', 'recipe_namespace', 'json_bytes', 'json_sha',
    'pool_rounds', 'pool_status', 'missing_pools', 'wrong_layer'])
@pytest.mark.parametrize('prefix', ['R56', 'R7'])
def test_source_identity_rejects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                 bad: str, prefix: str) -> None:
    from cipher_lab_plugins.arx_pairs import curriculum_panels as mod
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin

    from cipher_lab.artifacts import _encode
    config, _ = curriculum_fixture(tmp_path, monkeypatch)
    path = Path(getattr(mod, prefix+'_ROOT'))/'data'/getattr(mod, prefix+'_ID')/'run.json'
    record = json.loads(path.read_bytes())
    rec, summary = record['recipe'], record['summary']
    stage = rec['stages'][0] if prefix == 'R56' else None
    task = stage['task'] if stage else rec['tasks'][0]
    stage_progress = summary['progress']['stages']['r5'] if stage else None
    pools = stage_progress['pools'] if stage_progress else summary['pools']['SPECK']
    if bad == 'json_bytes':
        path.write_bytes(path.read_bytes()+b' ')
        with pytest.raises(ValueError):
            mod.CurriculumPanels.bind(config, tmp_path/'new', 'fresh')
        return
    if bad == 'json_sha':
        pin = getattr(mod, prefix+'_PIN')
        monkeypatch.setattr(mod, prefix+'_PIN', replace(pin, sha256='f'*64))
        with pytest.raises(ValueError):
            mod.CurriculumPanels.bind(config, tmp_path/'new', 'fresh')
        return
    if bad == 'rounds':
        task['rounds'] += 1
    elif bad == 'delta':
        task['difference'] += 1
    elif bad == 'artifact':
        record['artifacts'][pools['train']['ref']]['bytes'] += 1
    elif bad == 'panel_pin':
        pools['train']['sha256'] = 'f'*64
    elif bad == 'groups':
        pools['dev']['groups'] += 2
    elif bad == 'namespace':
        pools['dev']['namespace'] = 'wrong'
    elif bad == 'protocol':
        rec['data']['r5' if stage else 'SPECK']['key_protocol'] = 'shared'
    elif bad == 'recipe_namespace':
        rec['namespace'] = 'wrong'
    elif bad == 'pool_rounds':
        if stage_progress:
            stage_progress['rounds'] = 6
        else:
            rec['tasks'][0]['rounds'] = 6
    elif bad == 'pool_status':
        if stage_progress:
            stage_progress['status'] = 'RUNNING'
        else:
            summary['pool_status'] = 'UNKNOWN'
    elif bad == 'missing_pools':
        del (stage_progress if stage_progress else summary)['pools']
    elif bad == 'wrong_layer':
        if stage_progress:
            summary['pools'] = dict(stages=summary.pop('progress')['stages'])
        else:
            summary['progress'] = dict(pools=summary.pop('pools'))
    else:
        record['status'] = 'FAILED'
    raw = _encode(record)
    path.write_bytes(raw)
    monkeypatch.setattr(mod, prefix+'_PIN', FilePin(len(raw), sha256(raw).hexdigest()))
    with pytest.raises(ValueError):
        mod.CurriculumPanels.bind(config, tmp_path/'new', 'fresh')


@pytest.mark.parametrize('prefix', ['R56', 'R7'])
@pytest.mark.parametrize('alias', ['equal', 'child', 'parent', 'id', 'physical', 'reparse'])
def test_source_alias_rejected_before_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          prefix: str, alias: str) -> None:
    from cipher_lab_plugins.arx_pairs import curriculum_panels as mod
    from cipher_lab_plugins.arx_pairs import saved_spn
    from test_speck_resnet_pairs import reparse
    config, _ = curriculum_fixture(tmp_path/'sources', monkeypatch)
    root = Path(getattr(mod, prefix+'_ROOT'))
    destination = dict(equal=root, child=root/'new', parent=root.parent).get(alias, tmp_path/'new')
    destination_id = getattr(mod, prefix+'_ID').upper() if alias == 'id' else 'fresh'
    calls: list[str] = []

    def forbidden(*a: Any, **kw: Any) -> Any:
        calls.append('unexpected JSON/claim')
        raise AssertionError('alias must reject before JSON')

    if alias == 'physical':
        original = Path.samefile

        def samefile(left: Path, right: Any) -> bool:
            return True if left == root and right == destination else original(left, right)

        monkeypatch.setattr(Path, 'samefile', samefile)
    if alias == 'reparse':
        reparse(monkeypatch, root)
    monkeypatch.setattr(mod, '_pinned', forbidden)
    monkeypatch.setattr(saved_spn, '_pinned', forbidden)
    with pytest.raises(ValueError, match='UNSAFE_PATH' if alias == 'reparse' else
                       'SOURCE_DESTINATION_ALIAS'):
        mod.CurriculumPanels.bind(config, destination, destination_id)
    assert not calls


@pytest.mark.parametrize('prefix', ['R56', 'R7'])
def test_missing_source_no_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    prefix: str) -> None:
    from cipher_lab_plugins.arx_pairs import curriculum_panels as mod
    config, _ = curriculum_fixture(tmp_path, monkeypatch)
    path = Path(getattr(mod, prefix+'_ROOT'))/'data'/getattr(mod, prefix+'_ID')/'run.json'
    path.unlink()  # Own artificial fixture only.
    with pytest.raises((ValueError, OSError)):
        mod.CurriculumPanels.bind(config, tmp_path/'new', 'fresh')
    assert not (tmp_path/'new').exists()


@pytest.mark.parametrize('rounds', [5, 6, 7])
def test_lazy_metadata_tamper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rounds: int) -> None:
    from cipher_lab_plugins.arx_pairs import curriculum_panels as mod
    config, _ = curriculum_fixture(tmp_path, monkeypatch)
    reader = mod.CurriculumPanels.bind(config, tmp_path/'new', 'fresh')
    path, pin, rows, expected = reader.refs[rounds, 'dev']
    meta = json.loads(expected)
    meta['cipher'] = 'SIMON'
    raw, _ = artificial_panel(rows, 'dev', meta)
    path.write_bytes(raw)
    # Even with a matching outer byte pin, incompatible metadata cannot be accepted.
    refs = dict(reader.refs)
    refs[rounds, 'dev'] = (path, replace(pin, bytes=len(raw), sha256=sha256(raw).hexdigest()),
                         rows, expected)
    reader = replace(reader, refs=refs)
    with pytest.raises(ValueError):
        reader.panel(rounds, 'dev')


@pytest.mark.parametrize('broken', ['', 'tie', 'identity', 'shape', 'dtype', 'nan', 'missing',
                                   'extra', 'stop', 'partial'])
def test_fake_cli_five_stage_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   broken: str) -> None:
    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import curriculum_panels as mod
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    from cipher_lab.execution import Stopped
    config, panels = curriculum_fixture(tmp_path/'sources', monkeypatch)
    events: dict[str, Any] = dict(models=[], optimizers=[], loads=0, steps=0, reads=[],
        seeds=[], rates=[], sample=[], states=[], metadata=[])

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('no real NN/cipher/RNG/entropy/RSS')

    class Fake(torch.nn.Module):
        def __init__(self, *, block_words: int) -> None:
            super().__init__()
            assert block_words == 2
            self.weight = torch.nn.Parameter(torch.zeros(85025))
            for i in range(8):
                self.register_buffer(f'mean{i}', torch.zeros(1))
                self.register_buffer(f'var{i}', torch.ones(1))
                self.register_buffer(f'count{i}', torch.tensor(0, dtype=torch.int64))
            events['models'].append(self)
            events['states'] = [self.weight, *self.buffers()]

        def forward(self, x: Any) -> Any:
            assert x.shape[1:] == (1, 2, 64)
            return torch.zeros((len(x), 1))

        def requires_grad_(self, requires_grad: bool = True) -> Any:
            if not requires_grad:
                assert events['loads'] == 5
            return super().requires_grad_(requires_grad)

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign
            expected = 2*(events['loads']+1)
            assert all(state[f'count{i}'].item() == state[f'mean{i}'].item() == expected
                       and state[f'var{i}'].item() == expected+1 for i in range(8))
            events['loads'] += 1
            result = super().load_state_dict(state, strict=strict, assign=assign)
            assert all(a is b for a, b in zip(events['states'], [self.weight, *self.buffers()],
                                            strict=True))
            return result

    def initialize(factory: Any, seed: int) -> Any:
        assert not events['models'] and seed == config.init_seed
        return factory()

    def optimizer(model: Any, lr: float) -> Any:
        assert model is events['models'][0] and model.weight.requires_grad
        assert model.weight[0].item() == 2*len(events['optimizers'])
        opt = SimpleNamespace(param_groups=[dict(lr=lr)], steps=0)
        events['optimizers'].append(opt)
        return opt

    def step(model: Any, x: Any, y: Any, task: Any, optimizer: Any, meter: Any,
             **kw: Any) -> float:
        assert model is events['models'][0] and model.weight.requires_grad
        assert task.rounds == 4+len(events['optimizers'])-1 and y.shape == (len(x), 1)
        assert not kw.get('forward')
        model.train()
        model(x)
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(x))
        meter.complete('forward_rows', len(x))
        meter.complete('optimizer_updates', 1)
        optimizer.steps += 1
        events['steps'] += 1
        events['rates'].append(optimizer.param_groups[0]['lr'])
        with torch.no_grad():
            model.weight.add_(1)
            for value in model.buffers():
                value.add_(1)
        if broken == 'partial':
            raise ValueError('fake partial completed update, unknown loss')
        if broken == 'stop':
            raise Stopped('WALL_LIMIT')
        return .7

    def sample(rows: int, difference: Any, word_bits: int, rounds: int, **kw: Any) -> Any:
        assert rounds == 4 and difference == (128, 2147483648) and word_bits == 32
        events['sample'].append(rows)
        meter = kw['meter']
        meter.reserve('real_blocks', 2*rows)
        meter.complete('real_blocks', 2*rows)
        return np.zeros((rows, 2, 8), dtype=np.uint8), np.array(
            [0, 1]*(rows//2), dtype=np.uint8).reshape(rows, 1)

    def seed(entropy: list[int]) -> Any:
        events['seeds'].append(entropy)
        return entropy

    def rng(seed: Any) -> Any:
        return SimpleNamespace(permutation=lambda a: a[::-1])

    def scores(logits: Any, labels: Any) -> Any:
        # Artificial complete DEV, worsening epoch 2. Never recompute science metrics.
        return dict(groups=len(labels), accuracy=.5,
                    bce=.6 if broken == 'tie' or events['steps'] % 4 == 2 else .8)

    original_panel, original_encode = mod.CurriculumPanels.panel, getattr(tr, 'encode')

    def panel(reader: Any, rounds: int, split: str) -> Any:
        events['reads'].append((rounds, split))
        if split == 'test':
            assert rounds == 8 and events['loads'] == 5 and events['steps'] == 20
            assert not events['models'][0].training
            assert not events['models'][0].weight.requires_grad
        return original_panel(reader, rounds, split)

    def encode(meta: Any, state: Any) -> bytes:
        events['metadata'].append(copy.deepcopy(meta))
        changed = dict(state)
        if broken == 'identity':
            meta = dict(meta, upstream_selected_sha256='f'*64)
        elif broken == 'shape':
            changed['mean0'] = changed['mean0'].reshape(1, 1)
        elif broken == 'dtype':
            changed['count0'] = changed['count0'].float()
        elif broken == 'nan':
            changed['mean0'] = changed['mean0']*float('nan')
        elif broken == 'missing':
            del changed['count0']
        elif broken == 'extra':
            changed['extra'] = changed['count0']
        result: bytes = original_encode(meta, changed)
        return result

    monkeypatch.setattr(tr, 'WordResNet', Fake)
    monkeypatch.setattr(tr, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'make_optimizer', optimizer)
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'sample_pairs', sample)
    monkeypatch.setattr(tr, 'score_logits', scores)
    monkeypatch.setattr(tr, 'encode_pairs', lambda x, **kw: np.zeros((len(x), 2, 4, 32),
                                                                  dtype=np.uint8))
    monkeypatch.setattr(tr, 'encode', encode)
    for name in ('SharedM', 'ArxNet', 'public_backstep', 'card_layout'):
        monkeypatch.setattr(tr, name, forbidden)
    monkeypatch.setattr(mod.CurriculumPanels, 'panel', panel)
    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    monkeypatch.setattr(np.random, 'default_rng', rng)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: fake_meter(policy))
    monkeypatch.setattr(resources, 'production_rss_bytes', forbidden)
    import secrets
    monkeypatch.setattr(secrets, 'token_bytes', forbidden)
    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                               if k not in ('tasks', 'modes')}))
    root, run_id = tmp_path/'new', METHOD+'-artificial'
    before_source = {str(p): sha256(p.read_bytes()).hexdigest()
                     for p in (tmp_path/'sources').rglob('*') if p.is_file()}
    code = main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 str(path), '--root', str(root), '--id', run_id])
    failure = broken not in ('', 'tie')
    assert code == (3 if broken == 'stop' else 4 if failure else 0)
    assert before_source == {str(p): sha256(p.read_bytes()).hexdigest()
                             for p in (tmp_path/'sources').rglob('*') if p.is_file()}
    saved: Any = read_saved(root, run_id)
    assert len(events['models']) == 1
    assert events['sample'] == [4, 2]
    assert saved['policy']['real_blocks'] == 12
    assert saved['policy']['optimizer_updates'] == 20
    assert saved['policy']['forward_rows'] == 62
    assert saved['policy']['null_words'] == 0
    partial = broken in ('stop', 'partial')
    expected_updates = 1 if partial else 4 if failure else 20
    expected_rows = 2 if partial else 12 if failure else 62
    for phase in ('attempted', 'completed'):
        assert saved['counts'][phase+'_optimizer_updates'] == expected_updates
        assert saved['counts'][phase+'_forward_rows'] == expected_rows
        assert saved['counts'][phase+'_real_blocks'] == 12
        assert saved['counts'][phase+'_null_words'] == 0
    if failure:
        assert len(events['optimizers']) == 1 and events['loads'] == 0 and not events['reads']
        if partial:
            online = saved['summary']['fits'][0]['curves'][0]['train']
            assert online['completed'] == online['unknown_losses'] == 1
        return
    assert len(events['optimizers']) == events['loads'] == 5
    assert len({id(o) for o in events['optimizers']}) == 5
    assert all(o.steps == 4 for o in events['optimizers'])
    assert events['seeds'] == [[config.sample_seed, 4, s] for s in (0, 1)] + [
        [config.shuffle_seed, r, e] for r in range(4, 9) for e in (1, 2)]
    assert events['rates'][::4] == [.001]*5 and events['rates'][3::4] == [.0001]*5
    fits = saved['summary']['fits']
    assert [f['id'] for f in fits] == [f'SPECK-r{r}-resnet-best' for r in range(4, 9)]
    assert all(f['best_epoch'] == 1 and len(f['curves']) == 2 for f in fits)
    for i, meta in enumerate(events['metadata']):
        assert meta['stage'] == f'r{i+4}' and meta['task']['rounds'] == i+4
        assert meta['upstream_selected_sha256'] == (None if i == 0 else fits[i-1]['sha256'])
    assert list(saved['summary']['test']) == ['SPECK']
    assert events['reads'] == [(r, s) for r in range(5, 9) for s in ('train', 'dev')] + [
        (8, 'test')]
    assert set(saved['summary']['models']) == {f['id'] for f in fits}
    for (r, split), raw in panels.items():
        assert (root/'data'/run_id/'dataset'/f'SPECK-r{r}-{split}.npz').read_bytes() == raw
    for split in ('train', 'dev'):
        with np.load(root/'data'/run_id/'dataset'/f'SPECK-r4-{split}.npz', allow_pickle=False) as z:
            assert set(z.files) == {'ciphertext', 'labels', 'method', 'task', 'split',
                                    'word_bits', 'rounds'}
    before, after = app._source(spn_panels=True), app._source(curriculum_panels=True)
    assert set(after) == set(before) | {'cipher_lab_plugins/arx_pairs/curriculum_panels.py'}


@pytest.mark.parametrize('values', [(2.1, 3.0), (0.0, 0.0)])
def test_curriculum_saved_axis_preserves_values(monkeypatch: pytest.MonkeyPatch,
                                                values: tuple[float, float]) -> None:
    import builtins
    import xml.etree.ElementTree as et

    from cipher_lab_plugins.innovation1.report import render_speck_curriculum
    saved: dict[str, Any] = dict(run_id='fake', run_ref='data/fake/run.json', run_sha256='0'*64,
        status='STOPPED', recipe=dict(method=METHOD, train=4, batch=2), counts={},
        summary=dict(fits=[dict(stage='r4', curves=[dict(epoch=e, dev=dict(bce=value),
            train=dict(completed=2, unknown_losses=0, loss_sum=2*value))
            for e, value in enumerate(values, 1)])]))
    before = copy.deepcopy(saved)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('saved-only renderer')

    with monkeypatch.context() as guarded:
        guarded.setattr(builtins, 'open', forbidden)
        guarded.setattr(Path, 'open', forbidden)
        guarded.setattr(builtins, '__import__', forbidden)
        files = render_speck_curriculum(saved)
    assert saved == before
    page = files['index.html'].decode()
    fragment = page[page.index('<svg viewBox="0 0 500 170"'):]
    svg = et.fromstring(fragment[:fragment.index('</svg>')+6])
    left, top, width, height = map(float, svg.attrib['viewBox'].split())
    points: dict[str, list[float]] = {'DEV BCE': [], 'TRAIN online BCE': []}
    for circle in svg.findall('circle'):
        x, y, radius = (float(circle.attrib[name]) for name in ('cx', 'cy', 'r'))
        assert left+radius <= x <= left+width-radius
        assert top+radius <= y <= top+height-radius
        title = circle.findtext('title') or ''
        for label in points:
            if f'{label}=' in title:
                points[label].append(y)
    assert all(len(coordinates) == 2 for coordinates in points.values())
    if values[0] != values[1]:
        assert all(coordinates[0] != coordinates[1] for coordinates in points.values())
    assert 'BCE range 0..' in ''.join(svg.itertext())
    assert all(str(value) in page for value in values)


@pytest.mark.parametrize('partial', [False, True])
def test_saved_only_curriculum_report(monkeypatch: pytest.MonkeyPatch, partial: bool) -> None:
    import builtins

    from cipher_lab_plugins.innovation1.report import render_speck_curriculum
    fits: list[dict[str, Any]] = [dict(id=f'SPECK-r{r}-resnet-best', stage=f'r{r}', best_epoch=1,
        sha256=str(r)*64,
        upstream_selected_sha256=None if r == 4 else str(r-1)*64,
        curves=[dict(epoch=1, train=dict(completed=2, unknown_losses=0, loss_sum=1.4),
                     dev=dict(bce=.6)), dict(epoch=2, train=dict(completed=2, unknown_losses=0,
                     loss_sum=1.6), dev=None if partial and r == 8 else dict(bce=.8))])
            for r in range(4, 9)]
    if partial:
        # A real partial TRAIN epoch: one successful update, loss known, then stop.
        # unknown_losses=0 does NOT establish that both planned updates completed.
        fits[-1]['curves'][-1]['train'] = dict(completed=1, unknown_losses=0, loss_sum=.8)
    saved: dict[str, Any] = dict(run_id='fake', run_ref='data/fake/run.json', run_sha256='0'*64,
        status='STOPPED' if partial else 'SUCCEEDED',
        recipe=dict(method=METHOD, epochs=2, train=4, batch=2),
        summary=dict(fits=fits, models={}, reuse={}, test={} if partial else
                     {'SPECK': dict(accuracy=.5, bce=.69)}),
        counts=dict(completed_optimizer_updates=19 if partial else 20,
                    completed_forward_rows=56 if partial else 62, completed_real_blocks=12),
        policy=dict(optimizer_updates=20, forward_rows=62, real_blocks=12), artifacts={}, source={})
    before = copy.deepcopy(saved)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('saved only: no I/O/import/science')

    with monkeypatch.context() as guarded:
        guarded.setattr(builtins, 'open', forbidden)
        guarded.setattr(Path, 'open', forbidden)
        guarded.setattr(builtins, '__import__', forbidden)
        files = render_speck_curriculum(saved)
    assert saved == before and set(files) == {'report.md', 'index.html', 'source.json'}
    md, page = files['report.md'].decode(), files['index.html'].decode()
    for text in ('4→5→6→7→8', '85025', '24 BN', 'fresh Adam', 'UNKNOWN', 'non-matched-budget',
                 '49.9614715576%', 'previously observed', 'not blind', 'not SOTA'):
        assert text in md
    assert '19' in md if partial else '20' in md
    for r in range(4, 9):
        assert f'r{r} epoch=1 DEV BCE=0.6' in page
        if not (partial and r == 8):
            assert f'r{r} epoch=2' in page
    assert 'r8 epoch=2 DEV BCE=0.8' not in page if partial else 'r8 epoch=2 DEV BCE=0.8' in page
    if partial:
        assert 'r8 epoch=2 TRAIN online BCE=' not in page
        assert page.count('TRAIN online BCE=') == 9
        assert '"completed_optimizer_updates": 19' in md
        assert '"completed_forward_rows": 56' in md
        assert '"completed": 1' in md and '"loss_sum": 0.8' in md
    else:
        assert 'r8 epoch=2 TRAIN online BCE=0.8' in page
        assert page.count('TRAIN online BCE=') == 10
