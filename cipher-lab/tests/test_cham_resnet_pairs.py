"""Portable artificial CHAM archives and fake NN only; no historical binary I/O."""
from __future__ import annotations

import io
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

METHOD = 'cham-resnet-pairs-src-v1'
SOURCE_ID = 'arx-pairs-src-v1-20261205-02'
SOURCE_SHA = '7e381571a5a02ff9cd92911634d2e5e51d8242fbd77efe3a2abc2481cb57369a'


def recipe(**changes: Any) -> dict[str, Any]:
    return dict(dict(method=METHOD, namespace=METHOD, ciphers=['CHAM'], train=4, dev=2,
        test=2, epochs=2, batch=2, eval_batch=2, device='cpu', source_root='artificial',
        source_run_id=SOURCE_ID, source_run_sha256=SOURCE_SHA), **changes)


def test_config_and_formal_pins() -> None:
    from cipher_lab_plugins.arx_pairs import config
    assert getattr(config, 'CHAM_RESNET_METHOD', None) == METHOD
    selected = config.parse(recipe())
    assert selected.tasks == (config.TASKS[2],) and selected.modes == ('resnet',)
    value = json.loads(Path('configs/resnet-cham-r25-matched.json').read_bytes())
    formal = config.parse(value)
    assert value == recipe(train=1048576, dev=131072, test=262144, epochs=10, batch=2048,
        eval_batch=4096, lr=.001, init_seed=26120411, sample_seed=26120421,
        shuffle_seed=26120431, device='cuda:0', wall_seconds=28800, cpu_seconds=57600,
        rss_bytes=8589934592, output_bytes=2147483648, cuda_bytes=21474836480,
        source_root=r'G:\lxy\shared-m-cipher-nd-runs\20261205-arx-pairs-src-02')
    assert formal.epochs*(formal.train//formal.batch) == 5120
    assert formal.epochs*(formal.train+formal.dev)+formal.test == 12058624
    assert config.Config().to_dict()['modes'] == ['generic', 'wired']
    assert not any(k.startswith('source_') for k in config.Config().to_dict())


@pytest.mark.parametrize('changes', [dict(ciphers=['LEA']), dict(ciphers=['CHAM', 'LEA']),
    dict(ciphers=[]), dict(lea_rounds=10), dict(led_rounds=25), dict(led_difference=[1, 0, 0, 0]),
    dict(source_root=None), dict(source_root=''), dict(source_run_id=None),
    dict(source_run_sha256='A'*64), dict(namespace='arx-pairs-src-v1'), dict(source_extra=None),
    dict(lea_rounds=None), dict(led_rounds=None), dict(led_difference=None)])
def test_bad_config(changes: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(recipe(**changes))


def artificial_npz(rows: int, split: str, /, **changes: Any) -> bytes:
    values: dict[str, Any] = dict(ciphertext=np.arange(rows*16, dtype=np.uint8).reshape(
        rows, 2, 8), labels=np.array([0, 1]*(rows//2), dtype=np.uint8).reshape(rows, 1),
        method='arx-pairs-src-v1', task='CHAM', split=split, word_bits=16, rounds=25)
    values.update(changes)
    stream = io.BytesIO()
    np.savez(stream, **values)
    return stream.getvalue()


def decode(raw: bytes, rows: int, split: str) -> Any:
    from cipher_lab_plugins.arx_pairs.saved import decode_panel
    return decode_panel(raw, rows, split, method='arx-pairs-src-v1', task='CHAM',
                        word_bits=16, rounds=25, block_bytes=8)


def source_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """Canonical fake JSON with absent unrelated files; bind must not open those files."""
    from cipher_lab_plugins.arx_pairs import saved as mod
    from cipher_lab_plugins.arx_pairs.config import Config, parse

    from cipher_lab.artifacts import RunStore
    root = tmp_path/'source'
    old = Config(train=4, dev=2, test=2, batch=2, eval_batch=2, epochs=2, device='cpu')
    store = RunStore.claim(root, SOURCE_ID, output_bytes=1000000,
                           source_supplier=lambda: {'fake/source.py': '0'*64})
    panels = {s: artificial_npz(getattr(old, s), s) for s in mod.SPLITS}
    for split, raw in panels.items():
        store.write_dataset('CHAM-'+split, raw)
    fits = []
    scores = {}
    for mode, accuracy in (('generic', .5), ('wired', .6660957336425781)):
        curves = [dict(epoch=e, dev=dict(accuracy=accuracy, bce={1: .69, 2: .68}[e]),
            train=dict(completed=2, unknown_losses=0, loss_sum=1.4)) for e in (1, 2)]
        fits.append(dict(id='CHAM-'+mode+'-best', best_epoch=2, best_bce=.68,
            curves=curves, ref='model/CHAM-'+mode+'-best.pt', sha256='1'*64))
        scores[mode] = dict(accuracy=accuracy, bce=.69)
    store.finalize(dict(status='SUCCEEDED', recipe=old.to_dict(), counts={},
        summary=dict(method=old.method, fits=fits, test={'CHAM': scores})))
    path = root/'data'/SOURCE_ID/'run.json'
    record = json.loads(path.read_bytes())
    for fit in fits:
        record['artifacts'][fit['ref']] = dict(kind='model', bytes=99, sha256=fit['sha256'])
    record['artifacts']['dataset/SPECK-train.npz'] = dict(kind='dataset', bytes=99, sha256='2'*64)
    record['artifacts']['payload/ignored.json'] = dict(kind='payload', bytes=99, sha256='3'*64)
    raw = json.dumps(record).encode()
    path.write_bytes(raw)
    pin = (len(raw), sha256(raw).hexdigest())
    monkeypatch.setattr(mod, 'CHAM_RUN_PIN', pin)
    monkeypatch.setattr(mod, 'CHAM_PANEL_PINS', tuple(
        (len(panels[s]), sha256(panels[s]).hexdigest()) for s in mod.SPLITS))
    return parse(recipe(source_root=str(root), source_run_sha256=pin[1])), panels


def test_json_only_binding_detached_and_selected_bytes(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import saved as mod
    config, panels = source_fixture(tmp_path, monkeypatch)
    opened: list[Path] = []
    original = Path.open

    def track(path: Path, *a: Any, **kw: Any) -> Any:
        opened.append(path)
        return original(path, *a, **kw)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('CHAM must never read_saved source binaries')

    monkeypatch.setattr(Path, 'open', track)
    monkeypatch.setattr(mod, 'read_saved', forbidden)
    reader = mod.SavedPanels.bind(config, tmp_path/'new', 'new')
    assert [p.name for p in opened] == ['run.json']
    reuse = reader.reuse
    assert reuse['task']['word_bits'] == 16
    assert reuse['baselines']['generic']['fit']['best_epoch'] == 2
    reuse['baselines']['wired']['test']['accuracy'] = 0
    assert reader.reuse['baselines']['wired']['test']['accuracy'] == .6660957336425781
    assert set(reader.reuse['panels']) == set(mod.SPLITS)
    assert set(reader.reuse['baselines']) == {'generic', 'wired'}
    assert all(v['ref'].startswith('dataset/CHAM-') for v in reader.reuse['panels'].values())
    for split in mod.SPLITS:
        raw, x, y, digest = reader.panel(split)
        assert raw == panels[split] and digest == sha256(raw).hexdigest()
        assert x.shape == (getattr(config, split), 2, 8) and y.shape == (getattr(config, split), 1)
    assert all(p.name == 'run.json' or p.name.startswith('CHAM-') for p in opened)


@pytest.mark.parametrize('bad', ['id', 'sha', 'pin', 'status', 'recipe', 'task', 'panel',
    'fit', 'selected', 'tie', 'score', 'model', 'schema'])
def test_foreign_or_corrupt_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   bad: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved as mod
    config, _ = source_fixture(tmp_path, monkeypatch)
    if bad == 'id':
        config = replace(config, source_run_id='foreign')
    elif bad == 'sha':
        config = replace(config, source_run_sha256='f'*64)
    elif bad == 'pin':
        monkeypatch.setattr(mod, 'CHAM_RUN_PIN', (1, config.source_run_sha256))
    else:
        path = Path(config.source_root)/'data'/SOURCE_ID/'run.json'
        record = json.loads(path.read_bytes())
        fit = record['summary']['fits'][0]
        if bad == 'status':
            record['status'] = 'RUNNING'
        elif bad == 'recipe':
            record['recipe']['batch'] = 4
        elif bad == 'task':
            record['recipe']['tasks'][2]['word_bits'] = 32
        elif bad == 'panel':
            record['artifacts']['dataset/CHAM-test.npz']['bytes'] += 1
        elif bad == 'fit':
            fit['id'] = 'LEA-generic-best'
        elif bad == 'selected':
            fit['best_bce'] = .1
        elif bad == 'tie':
            fit['curves'][0]['dev']['bce'] = .68
        elif bad == 'score':
            record['summary']['test']['CHAM']['generic']['accuracy'] = 2
        elif bad == 'model':
            fit['sha256'] = 'f'*64
        else:
            record['schema'] = 3
        raw = json.dumps(record).encode()
        path.write_bytes(raw)
        digest = sha256(raw).hexdigest()
        monkeypatch.setattr(mod, 'CHAM_RUN_PIN', (len(raw), digest))
        config = replace(config, source_run_sha256=digest)
    with pytest.raises(ValueError):
        mod.SavedPanels.bind(config, tmp_path/'new', 'new')


@pytest.mark.parametrize('marked', ['source_parent', 'source', 'data', 'run', 'run_json',
    'dataset', 'train', 'dev', 'test', 'destination_parent', 'destination'])
def test_reparse_and_alias_before_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        marked: str) -> None:
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved as mod
    from test_lea_resnet_pairs import mock_reparse_marker

    from cipher_lab.artifacts import RunStore
    config, _ = source_fixture(tmp_path/'parent', monkeypatch)
    root = Path(config.source_root)
    destination = tmp_path/'dest-parent'/'dest'
    for alias in (root, root/'nested', root.parent):
        with pytest.raises(ValueError, match='SOURCE_DESTINATION_ALIAS'):
            mod.SavedPanels.bind(config, alias, 'new')
    with pytest.raises(ValueError, match='SOURCE_DESTINATION_ALIAS'):
        mod.SavedPanels.bind(config, destination, SOURCE_ID)
    data = root/'data'/SOURCE_ID
    markers = dict(source_parent=root.parent, source=root, data=root/'data', run=data,
        run_json=data/'run.json', dataset=data/'dataset', destination_parent=destination.parent,
        destination=destination, **{s: data/'dataset'/f'CHAM-{s}.npz' for s in mod.SPLITS})
    mock_reparse_marker(monkeypatch, markers[marked])

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('claim before validation')

    monkeypatch.setattr(RunStore, 'claim', forbidden)
    config_path = tmp_path/'config.json'
    config_path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                                      if k not in ('tasks', 'modes')}))
    assert app.main(['run', '--config', str(config_path), '--root', str(destination),
                     '--id', METHOD+'-fake']) == 4
    assert not destination.exists()


@pytest.mark.parametrize('split', ['train', 'dev', 'test'])
@pytest.mark.parametrize('marked', ['run_json', 'dataset', 'panel'])
def test_reparse_after_bind_before_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          split: str, marked: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved as mod
    from test_lea_resnet_pairs import mock_reparse_marker
    config, _ = source_fixture(tmp_path, monkeypatch)
    reader = mod.SavedPanels.bind(config, tmp_path/'new', 'new')
    data = Path(config.source_root)/'data'/SOURCE_ID
    marker = dict(run_json=data/'run.json', dataset=data/'dataset',
                  panel=data/'dataset'/f'CHAM-{split}.npz')[marked]
    mock_reparse_marker(monkeypatch, marker)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('binary read before reparse check')

    monkeypatch.setattr(mod, 'read_binary', forbidden)
    with pytest.raises(ValueError, match='UNSAFE_PATH'):
        reader.panel(split)


def test_split_hash_recheck_and_invalid_split(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import saved as mod

    from cipher_lab.artifacts import ArtifactError
    config, panels = source_fixture(tmp_path, monkeypatch)
    reader = mod.SavedPanels.bind(config, tmp_path/'new', 'new')
    with pytest.raises(ValueError, match='INVALID_SPLIT'):
        reader.panel('model')
    path = Path(config.source_root)/'data'/SOURCE_ID/'dataset'/'CHAM-train.npz'
    path.write_bytes(panels['train'][:-1]+b'X')
    with pytest.raises(ArtifactError, match='HASH_MISMATCH'):
        reader.panel('train')


@pytest.mark.parametrize('bad', ['missing', 'truncated'])
def test_missing_and_truncated_panel(bad: str) -> None:
    from zipfile import ZIP_STORED, ZipFile
    raw = artificial_npz(4, 'train')
    if bad == 'missing':
        stream = io.BytesIO()
        with ZipFile(io.BytesIO(raw)) as source, ZipFile(stream, 'w', ZIP_STORED) as target:
            for name in source.namelist():
                if name != 'labels.npy':
                    target.writestr(name, source.read(name))
        raw = stream.getvalue()
    else:
        raw = raw[:-100]
    with pytest.raises(ValueError, match='INVALID_PANEL'):
        decode(raw, 4, 'train')


@pytest.mark.parametrize('bad', ['object', 'fortran', 'shape', 'dtype', 'extra', 'duplicate',
    'compressed', 'astronomical', 'payload', 'scalar_shape', 'unicode_size', 'integer_dtype'])
def test_cham_preflight(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    # Reuse the old artificial corruption matrix, not a copied validator or historical archive.
    import test_lea_resnet_pairs as old
    from cipher_lab_plugins.arx_pairs import saved as mod
    original = mod.decode_panel
    monkeypatch.setattr(old, 'artificial_npz', artificial_npz)
    monkeypatch.setattr(mod, 'decode_panel', lambda raw, rows, split: original(raw, rows, split,
        method='arx-pairs-src-v1', task='CHAM', word_bits=16, rounds=25, block_bytes=8))
    old.test_npz_headers_rejected_before_numpy_load(monkeypatch, bad)


@pytest.mark.parametrize('changes', [dict(method='wrong'), dict(task='LEAA'), dict(split='tests'),
    dict(word_bits=32), dict(rounds=26), dict(labels=np.zeros((4, 1), dtype=np.uint8)),
    dict(labels=np.array([[0], [2], [0], [0]], dtype=np.uint8))])
def test_metadata_balance(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match='INVALID_PANEL'):
        decode(artificial_npz(4, 'train', **changes), 4, 'train')


@pytest.mark.parametrize('broken', [None, 'identity', 'shape', 'dtype', 'nan', 'missing', 'extra'])
def test_full_fake_cli_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                 broken: str | None) -> None:
    import builtins
    from types import SimpleNamespace

    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved as mod
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources
    from test_lea_resnet_pairs import fake_meter

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    config, panels = source_fixture(tmp_path, monkeypatch)
    e: dict[str, Any] = dict(steps=0, loads=0, reads=[], domains=[], models=[], metadata=[])
    before = {p: sha256(p.read_bytes()).hexdigest() for p in Path(config.source_root).rglob('*')
              if p.is_file()}

    class Fake(torch.nn.Module):
        def __init__(self, *, block_words: int) -> None:
            super().__init__()
            assert block_words == 2
            self.weight = torch.nn.Parameter(torch.zeros(85025))
            for i in range(24):
                self.register_buffer(f'bn{i}', torch.zeros(1))
            e['models'].append(self)

        def forward(self, x: Any) -> Any:
            assert x.shape[1:] == (1, 2, 64)
            expected = np.unpackbits(np.arange(64, dtype=np.uint8).reshape(4, 2, 8),
                                     axis=-1, bitorder='big')
            assert all(any(np.array_equal(row.numpy().reshape(2, 64), v) for v in expected)
                       for row in x)
            return torch.zeros((len(x), 1))

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign
            e['loads'] += 1
            result = super().load_state_dict(state, strict=strict, assign=assign)
            assert all(v.item() == 2 for v in self.buffers())  # earliest DEV best, not latest
            return result

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('real NN/optimizer/cipher/private/backstep forbidden')

    def step(model: Any, x: Any, y: Any, task: Any, optimizer: Any, meter: Any,
             **kw: Any) -> float:
        assert task == config.tasks[0] and not kw.get('forward')
        assert optimizer.param_groups[0]['lr'] == pytest.approx(
            [.001, .000775, .000325, .0001][e['steps']])
        model(x)
        for v in model.buffers():
            v.add_(1)
        for name, count in (('optimizer_updates', 1), ('forward_rows', len(x))):
            meter.reserve(name, count)
            meter.complete(name, count)
        e['steps'] += 1
        return .7

    original_encode = getattr(tr, 'encode')

    def checkpoint(metadata: Any, state: Any) -> bytes:
        e['metadata'].append(metadata)
        changed = dict(state)
        if broken == 'identity':
            metadata = dict(metadata, model='f'*64)
        elif broken == 'shape':
            changed['bn0'] = changed['bn0'].reshape(1, 1)
        elif broken == 'dtype':
            changed['bn0'] = changed['bn0'].double()
        elif broken == 'nan':
            changed['bn0'] = changed['bn0']*float('nan')
        elif broken == 'missing':
            del changed['bn0']
        elif broken == 'extra':
            changed['extra'] = changed['bn0']
        return cast(bytes, original_encode(metadata, changed))

    original_panel, original_seed = mod.SavedPanels.panel, np.random.SeedSequence

    def panel(reader: Any, split: str) -> Any:
        e['reads'].append(split)
        if split == 'test':
            assert e['loads'] == 1 and e['steps'] == 4
            assert all(not m.training and not m.weight.requires_grad for m in e['models'])
        return original_panel(reader, split)

    def seed(entropy: Any) -> Any:
        e['domains'].append(list(entropy))
        return original_seed(entropy)

    def initialize(factory: Any, seed: int) -> Any:
        assert seed == 26120411
        return factory()

    monkeypatch.setattr(tr, 'WordResNet', Fake)
    for name in ('ArxNet', 'SharedM', 'sample_pairs', 'public_backstep', 'card_layout'):
        monkeypatch.setattr(tr, name, forbidden)
    monkeypatch.setattr(tr, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'make_optimizer', lambda model, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'encode', checkpoint)
    monkeypatch.setattr(mod.SavedPanels, 'panel', panel)
    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: fake_meter(policy))
    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1)
    original_import = builtins.__import__

    def guarded(name: str, *a: Any, **kw: Any) -> Any:
        if name == 'secrets' or name.startswith('cipher_lab.ciphers'):
            raise AssertionError('must not import real cipher/private provider')
        return original_import(name, *a, **kw)

    monkeypatch.setattr(builtins, '__import__', guarded)
    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                               if k not in ('tasks', 'modes')}))
    root, run_id = tmp_path/'new', METHOD+'-fake'
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 str(path), '--root', str(root), '--id', run_id]) == (4 if broken else 0)
    value: Any = read_saved(root, run_id)
    assert e['reads'] == (['train', 'dev'] if broken else ['train', 'dev', 'test'])
    assert e['loads'] == (0 if broken else 1)
    assert e['domains'] == [[26120431, 2, 1], [26120431, 2, 2]]
    assert value['policy']['optimizer_updates'] == 4
    assert value['counts']['completed_optimizer_updates'] == 4
    assert value['counts']['completed_forward_rows'] == (12 if broken else 14)
    assert value['policy']['real_blocks'] == value['counts']['attempted_real_blocks'] == 0
    assert value['counts']['completed_null_words'] == 0
    graph = value['summary']['models']['CHAM-resnet-best']
    assert (graph['architecture'], graph['parameter_count'], graph['block_words'],
            graph['input_channels']) == ('author-resnet-connected-cham-v1', 85025, 2, 4)
    assert graph['source_word_bits'] == 16 and graph['source_words'] == 4
    assert e['metadata'][0]['panels'] == {
        s: sha256(panels[s]).hexdigest() for s in ('train', 'dev')}
    assert e['metadata'][0]['encoding'] == 'uint8-single-pair-raw-MSB0-v1'
    for split in e['reads']:
        assert (root/'data'/run_id/'dataset'/f'CHAM-{split}.npz').read_bytes() == panels[split]
    assert before == {p: sha256(p.read_bytes()).hexdigest() for p in before}
    page = (root/'result'/run_id/'report.md').read_text()
    assert '50.0000000000%' in page and '66.6095733643%' in page
    assert 'not pure wiring ablation' in page and 'not blind' in page
    assert '85025' in page and '306049' in page and '4×16' in page
    assert '9M' in page and 'not SOTA' in page
    assert '|ResNet|UNKNOWN|UNKNOWN|' in page if broken else '|ResNet|50.' in page
    assert set(app._source(saved_panels=True)) == set(app._source()) | {
        'cipher_lab_plugins/arx_pairs/saved.py'}
