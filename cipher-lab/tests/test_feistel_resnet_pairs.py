"""Finite Feistel extension: self-contained artificial archives and fake NN only."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import pytest

METHOD = 'feistel-resnet-pairs-src-v1'
CIPHERS = ('SIMON', 'SIMECK')


def recipe(cipher: str = 'SIMON', **changes: Any) -> dict[str, Any]:
    return dict(dict(method=METHOD, namespace=METHOD, ciphers=[cipher], train=4, dev=2,
        test=2, epochs=2, batch=2, eval_batch=2, device='cpu', source_root='M',
        source_run_id='innovation1-four-task-card-10m-20261127-01',
        source_run_sha256='c6dc5c505530a8621cbf7b97dc780d62810d75b0f642309db2bbe4ecdb9f85f7'),
        **changes)


@pytest.mark.parametrize('cipher,rounds', [('SIMON', 13), ('SIMECK', 16)])
def test_config_and_formal_recipe(cipher: str, rounds: int) -> None:
    from cipher_lab_plugins.arx_pairs import config
    assert getattr(config, 'FEISTEL_RESNET_METHOD', None) == METHOD
    selected = config.parse(recipe(cipher))
    assert selected.modes == ('resnet',) and len(selected.tasks) == 1
    task = selected.tasks[0]
    assert (task.cipher, task.variant, task.rounds, task.difference, task.word_bits) == (
        cipher, cipher+'64/128', rounds, (0, 0x40), 32)
    formal = config.parse(json.loads(Path(
        f'configs/resnet-{cipher.lower()}-r{rounds}-matched.json').read_bytes()))
    index = CIPHERS.index(cipher)
    assert (formal.train, formal.dev, formal.test, formal.epochs) == (9000000, 1000000, 262144, 10)
    assert (formal.batch, formal.eval_batch, formal.lr, formal.device) == (
        5000, 4096, .001, 'cuda:0')
    assert (formal.init_seed, formal.sample_seed, formal.shuffle_seed) == (
        26120811+index, 26111742, 26120831+index)
    assert (formal.wall_seconds, formal.cpu_seconds, formal.rss_bytes,
            formal.output_bytes, formal.cuda_bytes) == (28800, 57600, 8*1024**3, 2*1024**3,
                                                       20*1024**3)
    assert formal.source_root == r'G:\lxy\shared-m-cipher-nd-runs\20261127-four-task-card-10m-01'
    assert formal.source_run_id == recipe()['source_run_id']
    assert formal.source_run_sha256 == recipe()['source_run_sha256']
    assert not any(k.startswith('source_') for k in config.Config().to_dict())
    assert config.Config().ciphers == ('SPECK', 'LEA', 'CHAM')


@pytest.mark.parametrize('changes', [dict(ciphers=['SIMON', 'SIMECK']), dict(ciphers=['PRESENT']),
    dict(ciphers=['LEA']), dict(ciphers=[]), dict(lea_rounds=10), dict(led_rounds=13),
    dict(led_difference=[0, 64]), dict(source_root=''), dict(source_run_id=None),
    dict(source_run_sha256='A'*64), dict(source_archive_root='A'), dict(source_skinny_root=None)])
def test_invalid_config(changes: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(recipe(**changes))


def source_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cipher: str = 'SIMON'
                   ) -> tuple[Any, dict[str, bytes]]:
    """Only necessary public A/M fields, both Feistel tasks; K is reserved, never created."""
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.arx_pairs.config import parse
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin
    from test_spn_resnet_pairs import artificial_panel

    from cipher_lab.artifacts import RunStore
    source = {'fake/source.py': '0'*64}
    flags = dict(backend_identity='ciphers', synthetic=False, scientific_validation=False,
                 pool_status='READY')
    roots = {s: tmp_path/s for s in ('A', 'M', 'K')}
    best = dict(epoch=9, ref='model/M-best.pt', sha256='1'*64)
    tasks = [dict(cipher=c, rounds=r, difference=64)
             for c, r in zip(CIPHERS, (13, 16), strict=True)]
    ar = dict(method='innovation1-four-task-single-pair-v1', run_id=mod.A_ID,
              backend='ciphers', namespace='artificial-A', tasks=tasks)
    ass: dict[str, Any] = dict(method=ar['method'], **flags, best=best, persisted_reload=best,
                               pools={}, test={})
    a = RunStore.claim(roots['A'], mod.A_ID, output_bytes=10000000, source_supplier=lambda: source)
    panels: dict[str, bytes] = {}
    for c in CIPHERS:
        ass['pools'][c] = {}
        for split, rows in (('train', 4), ('dev', 2), ('test', 2)):
            meta = dict(schema=1, method=ar['method'], run_id=mod.A_ID, recipe=ar,
                backend='ciphers', source=source, cipher=c, split=split, namespace=ar['namespace'],
                rows=rows, encoding='packed-msb0-single-pair-v1')
            if split == 'test':
                meta['best'] = best
            raw, meta = artificial_panel(rows, split, meta)
            pin = FilePin(len(raw), sha256(raw).hexdigest())
            monkeypatch.setattr(mod, c+'_'+split.upper(), pin)
            a.write_dataset(split+'-'+c, raw)
            if c == cipher:
                panels[split] = raw
            info = dict(ref=f'dataset/{split}-{c}.npz', **asdict(pin), digest=meta['digest'],
                        namespace=ar['namespace'], origin='fresh', groups=rows)
            if split == 'test':
                ass['test'][c] = dict(panel=info, scores=dict(accuracy=.1, bce=9., groups=rows))
            else:
                ass['pools'][c][split] = info
    a.finalize(dict(status='SUCCEEDED', recipe=ar, summary=ass, counts={}))
    araw = (roots['A']/'data'/mod.A_ID/'run.json').read_bytes()
    apin = FilePin(len(araw), sha256(araw).hexdigest())
    monkeypatch.setattr(mod, 'A_PIN', apin)
    archive = dict(root=str(roots['A']), run_id=mod.A_ID, record=asdict(apin))
    pointer = dict(archive, record_ref=f'data/{mod.A_ID}/run.json')
    skinny_source = dict(root=str(roots['K']), run_id=mod.K_ID, record=asdict(mod.K_PIN),
                         train=asdict(mod.K_TRAIN), dev=asdict(mod.K_DEV))
    skinny_pool = dict(pool_source=dict(skinny_source,
        method='innovation1-skinny-layout-fixed-mse-v1',
        namespace='innovation1-skinny-layout-fixed-mse-v1-20261120',
        status='RUNNING', pool_status='READY'))
    mr = dict(method='innovation1-four-task-card-10m-v1', run_id=mod.M_ID, backend='ciphers',
              tasks=tasks, data=dict(archive=archive, skinny_source=skinny_source),
              optimizer=dict(cosine_epochs=30), selection=dict(metric='equal-macro-dev-bce'))
    mbest = dict(best, epoch=10)
    ms: dict[str, Any] = dict(method=mr['method'], **flags, best=mbest, persisted_reload=mbest,
        training_termination=dict(completed_epochs=18), pools={'SKINNY': skinny_pool}, test={})
    artifacts = {}
    for c in CIPHERS:
        ms['pools'][c] = {s: dict(ass['pools'][c][s], origin='reused', source_record=pointer)
                          for s in ('train', 'dev')}
        old = ass['test'][c]['panel']
        rescored = dict(old, origin='rescored', bytes=123, sha256='2'*64,
            reused_input=dict(old, origin='reused', source_record=pointer, source_best=best))
        ms['test'][c] = dict(panel=rescored, scores=dict(accuracy=.56, bce=.678, groups=2))
        artifacts[old['ref']] = dict(kind='dataset', bytes=123, sha256='2'*64)
    m = RunStore.claim(roots['M'], mod.M_ID, output_bytes=10000000, source_supplier=lambda: source)
    m.finalize(dict(status='SUCCEEDED', recipe=mr, summary=ms, counts={}))
    path = roots['M']/'data'/mod.M_ID/'run.json'
    record = json.loads(path.read_bytes())
    record['artifacts'] = artifacts  # Deliberately no M NPZ files: binding must use only JSON.
    raw = json.dumps(record).encode()
    path.write_bytes(raw)
    mpin = FilePin(len(raw), sha256(raw).hexdigest())
    monkeypatch.setattr(mod, 'M_PIN', mpin)
    return parse(recipe(cipher, source_root=str(roots['M']), source_run_sha256=mpin.sha256)), panels


@pytest.mark.parametrize('cipher', CIPHERS)
def test_lazy_source_and_opaque_logits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       cipher: str) -> None:
    from zipfile import ZipFile

    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    config, panels = source_fixture(tmp_path, monkeypatch, cipher)
    calls: list[str] = []
    original = getattr(mod, '_pinned')

    def pinned(path: Path, *args: Any) -> Any:
        calls.append(path.name)
        return original(path, *args)

    monkeypatch.setattr(mod, '_pinned', pinned)
    reader = mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')
    assert calls == ['run.json', 'run.json'] and not (tmp_path/'K').exists()
    assert set(reader.reuse['source_records']) == {'M', 'A'}
    assert reader.reuse['baseline']['test']['accuracy'] == .56  # Not A's .1.
    original_open = ZipFile.open

    def guarded(self: Any, name: Any, *args: Any, **kw: Any) -> Any:
        assert getattr(name, 'filename', name) != 'logits.npy'
        return original_open(self, name, *args, **kw)

    monkeypatch.setattr(ZipFile, 'open', guarded)
    for split in ('train', 'dev', 'test'):
        raw, x, y, digest = reader.panel(split)
        assert raw == panels[split] and digest == sha256(raw).hexdigest()
        assert x.shape == (getattr(config, split), 2, 8) and y.shape == (getattr(config, split), 1)
    assert calls[2:] == [f'{s}-{cipher}.npz' for s in ('train', 'dev', 'test')]


@pytest.mark.parametrize('bad', ['M_pin', 'A_pin', 'task', 'archive', 'pool', 'test', 'K_pin'])
def test_source_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    config, _ = source_fixture(tmp_path, monkeypatch)
    if bad in ('M_pin', 'A_pin'):
        name = bad[0]+'_PIN'
        monkeypatch.setattr(mod, name, replace(getattr(mod, name), sha256='f'*64))
    else:
        original = getattr(mod, '_record')

        def corrupt(root: Path, run_id: str, *args: Any) -> Any:
            value = original(root, run_id, *args)
            if run_id == mod.M_ID:
                if bad == 'task':
                    value['recipe']['tasks'][0]['rounds'] = 12
                elif bad == 'archive':
                    value['recipe']['data']['archive']['record']['bytes'] += 1
                elif bad == 'pool':
                    value['summary']['pools']['SIMON']['train']['sha256'] = 'f'*64
                elif bad == 'test':
                    value['summary']['test']['SIMON']['panel']['reused_input']['bytes'] += 1
                else:
                    value['summary']['pools']['SKINNY']['pool_source']['record']['sha256'] = 'f'*64
            return value

        monkeypatch.setattr(mod, '_record', corrupt)
    with pytest.raises(ValueError):
        mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')


@pytest.mark.parametrize('letter', ['M', 'A', 'K'])
def test_alias_and_reparse_before_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       letter: str) -> None:
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from test_lea_resnet_pairs import mock_reparse_marker

    from cipher_lab.artifacts import RunStore
    config, _ = source_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='SOURCE_DESTINATION_ALIAS'):
        mod.SpnSavedPanels.bind(config, tmp_path/letter, 'new')
    with pytest.raises(ValueError, match='SOURCE_DESTINATION_ALIAS'):
        mod.SpnSavedPanels.bind(config, tmp_path/'new', getattr(mod, letter+'_ID'))
    mock_reparse_marker(monkeypatch, tmp_path/letter)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('must fail before claim')

    monkeypatch.setattr(RunStore, 'claim', forbidden)
    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                                if k not in ('tasks', 'modes')}))
    assert app.main(['run', '--config', str(path), '--root', str(tmp_path/'new'),
                     '--id', METHOD+'-artificial']) == 4
    assert not (tmp_path/'new').exists() and not (tmp_path/'K').exists()


@pytest.mark.parametrize('cipher,index', [('SIMON', 0), ('SIMECK', 1)])
@pytest.mark.parametrize('broken_reload', [False, True])
def test_fake_cli_graph_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                  cipher: str, index: int, broken_reload: bool) -> None:
    import builtins
    from types import SimpleNamespace

    import numpy as np
    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources
    from test_lea_resnet_pairs import fake_meter

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    config, panels = source_fixture(tmp_path, monkeypatch, cipher)
    events: dict[str, Any] = dict(models=[], steps=0, loads=0, reads=[], domains=[])

    class Fake(torch.nn.Module):
        def __init__(self, *, block_words: int) -> None:
            super().__init__()
            assert block_words == 2
            self.weight = torch.nn.Parameter(torch.zeros(85025))
            for i in range(24):
                self.register_buffer(f'bn{i}', torch.zeros(1))
            events['models'].append(self)

        def forward(self, x: Any) -> Any:
            assert x.shape[1:] == (1, 2, 64)
            expected = np.unpackbits(np.arange(64, dtype=np.uint8).reshape(4, 2, 8),
                                     axis=-1, bitorder='big')
            assert all(any(np.array_equal(row.numpy().reshape(2, 64), e) for e in expected)
                       for row in x)
            return torch.zeros((len(x), 1))

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign and all(state[f'bn{i}'].item() == 2 for i in range(24))
            events['loads'] += 1
            return super().load_state_dict(state, strict=strict, assign=assign)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('no sampling, backstep, alternate model or real optimizer')

    def step(model: Any, x: Any, y: Any, task: Any, optimizer: Any, meter: Any,
             **kw: Any) -> float:
        assert not kw.get('forward') and task.cipher == cipher and y.shape == (len(x), 1)
        model(x)  # Artificial logits only, no NN arithmetic.
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(x))
        meter.complete('optimizer_updates', 1)
        meter.complete('forward_rows', len(x))
        for buffer in model.buffers():
            buffer += 1
        events['steps'] += 1
        return .7

    original_panel, original_seed = mod.SpnSavedPanels.panel, np.random.SeedSequence

    def panel(reader: Any, split: str) -> Any:
        events['reads'].append(split)
        if split == 'test':
            assert events['loads'] == 1 and events['steps'] == 4
            assert all(not m.training and not m.weight.requires_grad for m in events['models'])
        return original_panel(reader, split)

    def seed(entropy: list[int]) -> Any:
        events['domains'].append(entropy)
        return original_seed(entropy)

    monkeypatch.setattr(tr, 'WordResNet', Fake)
    for name in ('SharedM', 'card_layout', 'sample_pairs', 'public_backstep', 'ArxNet'):
        monkeypatch.setattr(tr, name, forbidden)
    monkeypatch.setattr(tr, 'initialized_network', lambda factory, seed: factory())
    monkeypatch.setattr(tr, 'make_optimizer', lambda model, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(tr, 'train_step', step)
    if broken_reload:
        original_encode = getattr(tr, 'encode')
        monkeypatch.setattr(tr, 'encode', lambda meta, state: original_encode(
            dict(meta, model='f'*64), state))
    monkeypatch.setattr(mod.SpnSavedPanels, 'panel', panel)
    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: fake_meter(policy))
    monkeypatch.setattr(resources, 'production_rss_bytes', forbidden)
    original_import = builtins.__import__

    def guarded(name: str, *a: Any, **kw: Any) -> Any:
        assert name != 'secrets' and not name.startswith('cipher_lab.ciphers')
        return original_import(name, *a, **kw)

    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                                if k not in ('tasks', 'modes')}))
    root, run_id = tmp_path/'new', METHOD+'-artificial'
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 str(path), '--root', str(root), '--id', run_id]) == (4 if broken_reload else 0)
    saved: Any = read_saved(root, run_id)
    assert events['reads'] == (['train', 'dev'] if broken_reload else ['train', 'dev', 'test'])
    assert events['domains'] == [[config.shuffle_seed, index, e] for e in (1, 2)]
    assert saved['counts']['completed_real_blocks'] == saved['counts']['completed_null_words'] == 0
    assert saved['counts']['completed_optimizer_updates'] == 4
    assert saved['counts']['completed_forward_rows'] == (12 if broken_reload else 14)
    graph = saved['summary']['models'][cipher+'-resnet-best']
    assert (graph['architecture'], graph['block_words'], graph['input_channels'],
            graph['parameter_count']) == ('author-resnet-connected-feistel-v1', 2, 4, 85025)
    assert graph['cipher'] == cipher and graph['variant'] == cipher+'64/128'
    assert graph['input_view'] == 'raw'
    assert not graph['xor'] and not graph['permutation'] and not graph['skinny_backstep']
    assert len(events['models']) == 1 and saved['summary']['fits'][0]['best_epoch'] == 1
    if not broken_reload:
        for split, raw in panels.items():
            assert (root/'data'/run_id/'dataset'/f'{cipher}-{split}.npz').read_bytes() == raw
    old, new = app._source(), app._source(spn_panels=True)
    assert set(new) == set(old) | {'cipher_lab_plugins/arx_pairs/saved_spn.py'}
    assert all(new[k] == v for k, v in old.items())


@pytest.mark.parametrize('bad', ['foreign_cipher', 'digest', 'dev_sequence', 'extra', 'header'])
def test_artificial_panel_rejection(bad: str) -> None:
    import io
    from zipfile import ZipFile

    import numpy as np
    from cipher_lab_plugins.arx_pairs.saved_spn import decode_panel
    from test_spn_resnet_pairs import artificial_panel
    expected = dict(recipe=dict(namespace='fake'), namespace='fake', cipher='SIMON')
    changes = ({'labels': np.array([[1], [0], [1], [0]], dtype=np.uint8)}
               if bad == 'dev_sequence' else {})
    raw, expected = artificial_panel(4, 'dev', expected, **changes)
    if bad == 'foreign_cipher':
        expected['cipher'] = 'SIMECK'
    elif bad == 'digest':
        expected['digest'] = 'f'*64
    elif bad in ('extra', 'header'):
        with ZipFile(io.BytesIO(raw)) as archive:
            parts = {name: archive.read(name) for name in archive.namelist()}
        if bad == 'header':
            stream = io.BytesIO()
            np.lib.format.write_array_header_1_0(stream, dict(
                descr='|u1', fortran_order=False, shape=(2**60, 1, 2, 8)))
            parts['ciphertext.npy'] = stream.getvalue()
        else:
            parts['extra.npy'] = b'forbidden'
        stream = io.BytesIO()
        with ZipFile(stream, 'w') as archive:
            for name, content in parts.items():
                archive.writestr(name, content)
        raw = stream.getvalue()
    with pytest.raises(ValueError):
        decode_panel(raw, 4, 'dev', expected)


def test_exact_production_pins() -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    for cipher, expected in (
        ('SIMON', [(153014423, 'e536ccaec7b8cd6a58967e29b000d1df0a18a9919e6685b2d476278e24452459'),
                   (17014421, '038c08cd6fd0a224f898df9c528ecab770b8a266cb854598e649dd024164bea3'),
                   (6568696, 'c5718a6bfe1bd1f3488d91ad419ab3c8177fc47c8e1eaf162e6b1ca788f4da83')]),
        ('SIMECK', [(153014424, '7aeb70d2a5b3512955e3736e2f02f2cc95676b0f5e0078c2513a2001f5cf0d26'),
                    (17014422, '90997079f8f66cf1f8166a8bf972353df3961b508537fa94a710803be89980f2'),
                    (6568697, 'dace641997120a921e04da97d0afa409b2c7ae1fda8f38619212500a62f8e574')])
    ):
        for split, (size, digest) in zip(('TRAIN', 'DEV', 'TEST'), expected, strict=True):
            pin = getattr(mod, cipher+'_'+split)
            assert (pin.bytes, pin.sha256) == (size, digest)


@pytest.mark.parametrize('cipher', CIPHERS)
def test_static_cli_and_pure_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    cipher: str) -> None:
    import builtins
    import copy

    from cipher_lab_plugins.innovation1.report import render_spn_resnet_pairs
    from test_arx_pairs_plugin import test_static_check_child_blocks_science_processes_and_writes
    rounds = 13 if cipher == 'SIMON' else 16
    test_static_check_child_blocks_science_processes_and_writes(
        tmp_path, f'configs/resnet-{cipher.lower()}-r{rounds}-matched.json')
    saved = dict(run_id='fake', run_ref='data/fake/run.json', run_sha256='0'*64,
        status='FAILED', recipe=dict(method=METHOD, ciphers=[cipher]), counts={}, source={},
        artifacts={}, summary=dict(method=METHOD, reuse=dict(baseline=dict(test=dict(
            accuracy=.56, bce=.678))), models={}, test={}))
    before = copy.deepcopy(saved)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('pure renderer')

    monkeypatch.setattr(builtins, 'open', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    monkeypatch.setattr(builtins, '__import__', forbidden)
    files = render_spn_resnet_pairs(cast(dict[str, Any], saved))
    md = files['report.md'].decode()
    assert saved == before and 'Feistel' in md and METHOD in md
    assert 'author-resnet-connected-feistel-v1' in md and 'spn-resnet-pairs-src-v1' not in md
    assert 'SPN' not in md and 'Feistel' in files['index.html'].decode()
    for text in ('85025', 'UNKNOWN', 'previously observed', 'not blind', '18 epochs',
                 'epoch 10', '30-epoch cosine', 'non-matched-budget', 'different', 'SOTA'):
        assert text in md
