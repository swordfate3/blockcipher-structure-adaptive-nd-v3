"""SPECK8 integration: self-contained artificial archives / fake NN, never science."""
from __future__ import annotations

import io
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

import numpy as np
import pytest

from cipher_lab.execution import Meter

METHOD = 'speck-resnet-pairs-src-v1'
SOURCE_ID = 'innovation1-speck64-single-pair-r8-diffalign-20261130-01'
SOURCE_SHA = 'df41369af222589eaa0305fc4a030b0a1823c6c946aab0e19d419f16addd9502'
SOURCE_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-diffalign-01'


def recipe(**changes: Any) -> dict[str, Any]:
    return dict(dict(method=METHOD, namespace=METHOD, ciphers=['SPECK'], train=4, dev=2,
        test=2, epochs=2, batch=2, eval_batch=2, device='cpu', init_seed=26111741,
        sample_seed=26111742, shuffle_seed=26111743, source_root=SOURCE_ROOT,
        source_run_id=SOURCE_ID, source_run_sha256=SOURCE_SHA), **changes)


def test_config_formal_and_old_serialization() -> None:
    from cipher_lab_plugins.arx_pairs import config
    assert getattr(config, 'SPECK_RESNET_METHOD', None) == METHOD
    selected = config.parse(recipe())
    assert selected.modes == ('resnet',)
    assert [asdict(t) for t in selected.tasks] == [dict(cipher='SPECK', variant='SPECK64/128',
        rounds=8, difference=(0x80, 0x80000000), word_bits=32)]
    assert config.TASKS[0].rounds == config.Config().tasks[0].rounds == 7
    assert config.parse({}).to_dict() == config.Config().to_dict()
    assert not any(k.startswith('source_') for k in config.Config().to_dict())
    formal = config.parse(json.loads(Path('configs/resnet-speck-r8-matched.json').read_bytes()))
    assert (formal.train, formal.dev, formal.test, formal.epochs, formal.batch,
            formal.eval_batch) == (9000000, 1000000, 262144, 10, 5000, 512)
    assert (formal.init_seed, formal.sample_seed, formal.shuffle_seed, formal.lr,
            formal.device) == (26111741, 26111742, 26111743, .001, 'cuda:0')
    assert (formal.wall_seconds, formal.cpu_seconds, formal.rss_bytes, formal.output_bytes,
            formal.cuda_bytes) == (28800, 57600, 8589934592, 2147483648, 21474836480)
    assert (formal.source_root, formal.source_run_id, formal.source_run_sha256) == (
        SOURCE_ROOT, SOURCE_ID, SOURCE_SHA)
    assert formal.epochs*(formal.train//formal.batch) == 18000
    assert formal.epochs*(formal.train+formal.dev)+formal.test == 100262144


@pytest.mark.parametrize('changes', [dict(ciphers=['LEA']), dict(ciphers=['SPECK', 'CHAM']),
    dict(ciphers=[]), dict(lea_rounds=10), dict(lea_rounds=None), dict(led_rounds=None),
    dict(led_difference=None), dict(led_rounds=8), dict(source_root=''),
    dict(source_run_id=None), dict(source_run_sha256='A'*64), dict(source_archive_root=None),
    dict(namespace='other'), dict(rounds=8)])
def test_invalid_config(changes: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(recipe(**changes))


def artificial_panel(rows: int, split: str, expected: dict[str, Any],
                     **changes: Any) -> tuple[bytes, dict[str, Any]]:
    from cipher_lab_plugins.innovation1.checkpoint import canonical
    x = np.arange(rows*16, dtype=np.uint8).reshape(rows, 1, 2, 8)
    y = np.array([0, 1]*(rows//2), dtype=np.uint8).reshape(rows, 1)
    digest = sha256(canonical([expected['namespace'], split, 0, rows]).encode('ascii'))
    digest.update(x)
    digest.update(y)
    expected = dict(expected, digest=digest.hexdigest())
    values: dict[str, Any] = dict(ciphertext=x, labels=y,
        metadata=np.frombuffer(canonical(expected).encode('ascii'), dtype=np.uint8))
    values.update(changes)
    stream = io.BytesIO()
    np.savez(stream, **values)
    raw = stream.getvalue()
    if split == 'test':
        # Not even a valid NPY. A reader must retain these bytes without opening them.
        stream = io.BytesIO(raw)
        with ZipFile(stream, 'a') as archive:
            archive.writestr('logits.npy', b'OPAQUE INVALID NPY NEVER OPEN')
        raw = stream.getvalue()
    return raw, expected


def source_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                   ) -> tuple[Any, dict[str, bytes]]:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.arx_pairs.config import parse
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R8_DIFFALIGN
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin

    from cipher_lab.artifacts import RunStore, _encode
    old = replace(SPECK_R8_DIFFALIGN, training=replace(SPECK_R8_DIFFALIGN.training,
        batches_per_epoch=2, batch_groups=2, dev_groups=2, test_groups=2,
        eval_batch_groups=2))
    # Geometry alone is reduced; canonical source recipe is still independently checked.
    monkeypatch.setattr(mod, 'SPECK_R8_DIFFALIGN', old)
    root = tmp_path/'source'
    monkeypatch.setattr(mod, 'SPECK_ROOT', str(root))
    source = {'fake/source.py': '0'*64}
    rec = old.to_dict()
    routes, tables = {'SPECK': {'word': .5, 'nibble': .5}}, rec['routing']['read_tables']
    best = dict(epoch=4, macro_dev_bce=.64, ref='model/M-best.pt', sha256='1'*64,
                routes=routes, read_tables=tables)
    curves = [dict(epoch=e, macro_dev_bce=.64 if e in (4, 5) else .7,
        dev={'SPECK': dict(bce=.64 if e in (4, 5) else .7, accuracy=.5, groups=2)},
        train_bce={'SPECK': .8}, routes=routes, read_tables=tables) for e in range(1, 11)]
    summary: dict[str, Any] = dict(method=rec['method'], backend_identity='ciphers',
        synthetic=False, scientific_validation=False, reason='COMPLETE', pool_status='READY',
        best=best, persisted_reload=best, curves=curves, pools={'SPECK': {}}, test={},
        models={'M-best': dict(parameters=1087509)},
        training_termination=dict(completed_epochs=10, reason='EPOCH_CEILING'))
    store = RunStore.claim(root, SOURCE_ID, output_bytes=10000000, source_supplier=lambda: source)
    panels = {}
    for split, rows in (('train', 4), ('dev', 2), ('test', 2)):
        meta = dict(schema=1, method=rec['method'], run_id=SOURCE_ID, recipe=rec,
            backend='ciphers', source=source, cipher='SPECK', split=split,
            namespace=rec['namespace'], rows=rows, encoding='packed-msb0-single-pair-v1')
        if split == 'test':
            meta['best'] = best
        raw, meta = artificial_panel(rows, split, meta)
        panels[split] = raw
        pin = FilePin(len(raw), sha256(raw).hexdigest())
        monkeypatch.setattr(mod, 'SPECK_'+split.upper(), pin)
        store.write_dataset(split+'-SPECK', raw)
        info = dict(ref=f'dataset/{split}-SPECK.npz', **asdict(pin), groups=rows,
                    digest=meta['digest'], namespace=rec['namespace'], origin='fresh')
        if split == 'test':
            summary['test']['SPECK'] = dict(panel=info, scores=dict(accuracy=.5003128051757812,
                bce=.6931540623011729, groups=rows))
        else:
            summary['pools']['SPECK'][split] = info
    store.finalize(dict(status='SUCCEEDED', recipe=rec, summary=summary, counts={}))
    path = root/'data'/SOURCE_ID/'run.json'
    record = json.loads(path.read_bytes())
    # Register the model but intentionally DO NOT create its file.
    record['artifacts']['model/M-best.pt'] = dict(kind='model', bytes=123, sha256='1'*64)
    raw = _encode(record)
    path.write_bytes(raw)
    pin = FilePin(len(raw), sha256(raw).hexdigest())
    monkeypatch.setattr(mod, 'SPECK_PIN', pin)
    return parse(recipe(source_root=str(root), source_run_sha256=pin.sha256)), panels


def test_lazy_binding_manifest_and_opaque_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                            ) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    config, panels = source_fixture(tmp_path, monkeypatch)
    calls: list[str] = []
    original = getattr(mod, '_pinned')

    def pinned(path: Path, *args: Any) -> Any:
        calls.append(path.name)
        return original(path, *args)

    monkeypatch.setattr(mod, '_pinned', pinned)
    reader = mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')
    assert type(reader) is mod.SpnSavedPanels and calls == ['run.json']
    reuse = reader.reuse
    assert set(reuse['source_records']) == {'M'}
    assert reuse['source_recipe']['model']['parameters'] == 1087509
    assert reuse['baseline']['test']['accuracy'] == .5003128051757812
    assert reuse['baseline']['test']['bce'] == .6931540623011729
    assert len(reuse['baseline']['curves']) == 10 and reuse['baseline']['best']['epoch'] == 4
    reuse['baseline']['test']['accuracy'] = 0
    assert reader.reuse['baseline']['test']['accuracy'] == .5003128051757812
    record = json.loads((Path(config.source_root)/'data'/SOURCE_ID/'run.json').read_bytes())
    assert reuse['source_records'] == {'M': dict(root=config.source_root, run_id=SOURCE_ID,
                                               **asdict(mod.SPECK_PIN))}
    assert reuse['source'] == record['source'] and reuse['source_recipe'] == record['recipe']
    assert reuse['baseline']['curves'] == record['summary']['curves']
    original_open = ZipFile.open

    def guarded(self: Any, name: Any, *a: Any, **kw: Any) -> Any:
        assert getattr(name, 'filename', name) != 'logits.npy'
        return original_open(self, name, *a, **kw)

    monkeypatch.setattr(ZipFile, 'open', guarded)
    for split in ('train', 'dev', 'test'):
        raw, x, y, digest = reader.panel(split)
        assert raw == panels[split] and digest == sha256(raw).hexdigest()
        assert x.shape == (getattr(config, split), 2, 8) and y.shape == (getattr(config, split), 1)
        path, pin, rows, expected = reader.refs[('train', 'dev', 'test').index(split)]
        assert (path.name, asdict(pin), rows) == (f'{split}-SPECK.npz',
            dict(bytes=len(raw), sha256=digest), getattr(config, split))
        info = (record['summary']['test']['SPECK']['panel'] if split == 'test' else
                record['summary']['pools']['SPECK'][split])
        assert record['artifacts'][info['ref']] == dict(kind='dataset', **asdict(pin))
        assert reader.reuse['panels'][split] == dict(root=config.source_root,
                                                    run_id=SOURCE_ID, **info)
        meta = dict(schema=1, method=record['recipe']['method'], run_id=SOURCE_ID,
            recipe=record['recipe'], backend='ciphers', source=record['source'], cipher='SPECK',
            split=split, namespace=info['namespace'], digest=info['digest'], rows=rows,
            encoding='packed-msb0-single-pair-v1')
        if split == 'test':
            meta['best'] = record['summary']['persisted_reload']
        assert json.loads(expected) == meta
    assert calls == ['run.json', 'train-SPECK.npz', 'dev-SPECK.npz', 'test-SPECK.npz']
    with pytest.raises(ValueError, match='INVALID_SPLIT'):
        reader.panel('model')


@pytest.mark.parametrize('bad', ['json_bytes', 'json_sha', 'config_root', 'config_id',
    'config_sha', 'task', 'seed', 'key_protocol', 'selection', 'optimizer', 'rows', 'status',
    'reason', 'pool', 'best', 'model', 'model_sha', 'earliest', 'curve', 'panel_pin',
    'artifact', 'namespace', 'origin', 'groups', 'test_scores', 'schema', 'source',
    'method', 'recipe_namespace'])
def test_binding_rejects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin

    from cipher_lab.artifacts import _encode
    config, _ = source_fixture(tmp_path, monkeypatch)
    path = Path(config.source_root)/'data'/SOURCE_ID/'run.json'
    record = json.loads(path.read_bytes())
    if bad.startswith('config_'):
        field = dict(config_root='source_root', config_id='source_run_id',
                     config_sha='source_run_sha256')[bad]
        config = replace(config, **{field: 'wrong'})
    elif bad == 'json_sha':
        monkeypatch.setattr(mod, 'SPECK_PIN', replace(mod.SPECK_PIN, sha256='f'*64))
        config = replace(config, source_run_sha256='f'*64)
    elif bad == 'json_bytes':
        path.write_bytes(path.read_bytes()+b' ')
    else:
        s, r = record['summary'], record['recipe']
        if bad == 'task':
            r['tasks'][0]['rounds'] = 7
        elif bad == 'seed':
            r['seeds']['sample'] += 1
        elif bad == 'key_protocol':
            r['data']['SPECK']['key_protocol'] = 'shared-key'
        elif bad == 'selection':
            r['selection']['ties'] = 'latest'
        elif bad == 'optimizer':
            r['optimizer']['eps'] = 1e-7
        elif bad == 'rows':
            config = replace(config, train=8)
        elif bad == 'status':
            record['status'] = 'FAILED'
        elif bad in ('reason', 'pool'):
            s['reason' if bad == 'reason' else 'pool_status'] = 'wrong'
        elif bad == 'best':
            s['persisted_reload']['epoch'] = 6
        elif bad == 'model':
            s['models']['M-best']['parameters'] = 85025
        elif bad == 'model_sha':
            record['artifacts']['model/M-best.pt']['sha256'] = 'f'*64
        elif bad == 'earliest':
            for curve in s['curves'][3:5]:
                curve['macro_dev_bce'] = curve['dev']['SPECK']['bce'] = .63
            for selected in (s['best'], s['persisted_reload']):
                selected.update(epoch=5, macro_dev_bce=.63)
            assert s['best'] == s['persisted_reload']
            assert all(c['macro_dev_bce'] == c['dev']['SPECK']['bce'] for c in s['curves'])
            assert min(s['curves'], key=lambda c: (c['macro_dev_bce'], c['epoch']))['epoch'] == 4
        elif bad == 'curve':
            s['curves'][3]['dev']['SPECK']['bce'] = .1
        elif bad == 'panel_pin':
            s['pools']['SPECK']['train']['sha256'] = 'f'*64
        elif bad == 'artifact':
            record['artifacts']['dataset/dev-SPECK.npz']['bytes'] += 1
        elif bad in ('namespace', 'origin', 'groups'):
            s['test']['SPECK']['panel'][bad] = 'wrong'
        elif bad == 'test_scores':
            s['test']['SPECK']['scores']['groups'] = 4
        elif bad == 'schema':
            record['schema'] = 3
        elif bad == 'source':
            record['source'] = {'unsafe.py': 'not-sha'}
        elif bad == 'method':
            r['method'] = 'spn-resnet-pairs-src-v1'
        else:
            r['namespace'] = 'wrong'
        raw = _encode(record)
        path.write_bytes(raw)
        monkeypatch.setattr(mod, 'SPECK_PIN', FilePin(len(raw), sha256(raw).hexdigest()))
        config = replace(config, source_run_sha256=sha256(raw).hexdigest())
    with pytest.raises(ValueError):
        mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')


@pytest.mark.parametrize('alias', ['equal', 'child', 'parent', 'id', 'case_id'])
def test_alias_before_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    config, _ = source_fixture(tmp_path, monkeypatch)
    destinations = dict(equal=tmp_path/'source', child=tmp_path/'source'/'new', parent=tmp_path,
                        id=tmp_path/'new', case_id=tmp_path/'new')

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('alias before opening JSON')

    monkeypatch.setattr(mod, '_pinned', forbidden)
    with pytest.raises(ValueError, match='SOURCE_DESTINATION_ALIAS'):
        run_id = SOURCE_ID if alias == 'id' else SOURCE_ID.upper() if alias == 'case_id' else 'new'
        mod.SpnSavedPanels.bind(config, destinations[alias], run_id)


@pytest.mark.parametrize('alias', ['device_root', 'short_root', 'existing_child',
    'missing_child', 'source_child', 'data', 'models', 'result',
    'data_id', 'models_id', 'result_id'])
def test_physical_alias_before_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     alias: str) -> None:
    """Portable device-prefix / short-name identities, not real Windows fault injection."""
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod

    from cipher_lab.artifacts import RunStore
    config, _ = source_fixture(tmp_path/'sources', monkeypatch)
    root = Path(config.source_root)
    destination, destination_id = tmp_path/alias, METHOD+'-fake'
    aliases: dict[Path, Path] = {}
    if alias in ('device_root', 'short_root'):
        destination.mkdir()
        aliases[destination] = root
    elif alias in ('existing_child', 'missing_child'):
        destination.mkdir()
        aliases[destination] = root
        destination = destination/'child'
        if alias == 'existing_child':
            destination.mkdir()
        else:
            destination = destination/'new'  # Several missing descendants are normal.
    elif alias == 'source_child':
        destination.mkdir()
        aliases[destination] = root.parent
    else:
        kind = alias.removesuffix('_id')
        target = destination/kind
        if alias.endswith('_id'):
            target = target/destination_id
        target.mkdir(parents=True)
        aliases[target] = root
    original = Path.samefile
    comparisons: list[tuple[Path, Path]] = []
    claims: list[str] = []
    reads: list[str] = []

    def samefile(path: Path, other: Any) -> bool:
        other = Path(other)
        comparisons.append((path, other))
        return original(aliases.get(path, path), aliases.get(other, other))

    def forbidden_claim(*a: Any, **kw: Any) -> Any:
        claims.append('claim')
        raise AssertionError('physical aliases must reject before claim')

    def forbidden_read(*a: Any, **kw: Any) -> Any:
        reads.append('JSON')
        raise AssertionError('physical aliases must reject before source JSON')

    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                               if k not in ('tasks', 'modes')}))
    monkeypatch.setattr(Path, 'samefile', samefile)
    monkeypatch.setattr(RunStore, 'claim', forbidden_claim)
    monkeypatch.setattr(mod, '_pinned', forbidden_read)
    with pytest.raises(ValueError, match='SOURCE_DESTINATION_ALIAS'):
        mod.SpnSavedPanels.bind(config, destination, destination_id)
    assert app.main(['run', '--config', str(path), '--root', str(destination),
                     '--id', destination_id]) == 4
    assert comparisons and not claims and not reads


def test_physical_check_accepts_missing_fresh_destination(tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    config, _ = source_fixture(tmp_path/'sources', monkeypatch)
    destination = tmp_path/'fresh'/'missing'/'new'
    original = Path.samefile
    comparisons: list[tuple[Path, Path]] = []
    missing: list[Path] = []

    def samefile(path: Path, other: Any) -> bool:
        other = Path(other)
        comparisons.append((path, other))
        try:
            return original(path, other)
        except FileNotFoundError:
            missing.append(other)
            raise

    monkeypatch.setattr(Path, 'samefile', samefile)
    reader = mod.SpnSavedPanels.bind(config, destination, METHOD+'-fake')
    assert reader.records == ((Path(config.source_root), SOURCE_ID),)
    assert comparisons and missing and not destination.exists()


def reparse(monkeypatch: pytest.MonkeyPatch, marker: Path) -> None:
    import stat
    from types import SimpleNamespace
    original = Path.lstat

    def lstat(path: Path, *a: Any, **kw: Any) -> Any:
        if path == marker:
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o755,
                                   st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, 'lstat', lstat)


@pytest.mark.parametrize('marked', ['parent', 'source', 'record', 'dataset', 'train', 'dev',
    'test', 'destination', 'output_data', 'output_models', 'output_result',
    'output_data_id', 'output_models_id', 'output_result_id'])
def test_reparse_before_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marked: str
                             ) -> None:
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod

    from cipher_lab.artifacts import RunStore
    config, _ = source_fixture(tmp_path/'sources', monkeypatch)
    root = Path(config.source_root)
    base = root/'data'/SOURCE_ID
    destination, destination_id = tmp_path/'new', METHOD+'-fake'
    markers = dict(parent=root.parent, source=root, record=base/'run.json',
        dataset=base/'dataset', destination=destination,
        **{s: base/'dataset'/f'{s}-SPECK.npz' for s in ('train', 'dev', 'test')},
        **{'output_'+kind: destination/kind for kind in ('data', 'models', 'result')},
        **{'output_'+kind+'_id': destination/kind/destination_id
           for kind in ('data', 'models', 'result')})
    reparse(monkeypatch, markers[marked])
    claims: list[str] = []

    def forbidden(*a: Any, **kw: Any) -> Any:
        claims.append('claim')
        raise AssertionError('must reject before claim')

    monkeypatch.setattr(RunStore, 'claim', forbidden)
    with pytest.raises(ValueError, match='UNSAFE_PATH'):
        mod.SpnSavedPanels.bind(config, destination, destination_id)
    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                               if k not in ('tasks', 'modes')}))
    assert app.main(['run', '--config', str(path), '--root', str(destination),
                     '--id', destination_id]) == 4
    assert not claims and not destination.exists()


@pytest.mark.parametrize('marked', ['record', 'parent', 'panel'])
@pytest.mark.parametrize('split', ['train', 'dev', 'test'])
def test_lazy_tamper_and_reparse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marked: str,
                               split: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    config, _ = source_fixture(tmp_path, monkeypatch)
    reader = mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')
    path = reader.refs[('train', 'dev', 'test').index(split)][0]
    raw = path.read_bytes()
    path.write_bytes(raw[:-1]+bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError):
        reader.panel(split)
    path.write_bytes(raw)
    reparse(monkeypatch, dict(record=Path(config.source_root)/'data'/SOURCE_ID/'run.json',
                             parent=tmp_path, panel=path)[marked])
    with pytest.raises(ValueError, match='UNSAFE_PATH'):
        reader.panel(split)


@pytest.mark.parametrize('bad', ['metadata', 'best', 'shape', 'dtype', 'balance', 'labels',
                                  'dev_order', 'digest', 'ciphertext_tamper', 'extra', 'header'])
def test_decoder_rejects(bad: str) -> None:
    from cipher_lab_plugins.arx_pairs.saved_spn import decode_panel
    split = 'test' if bad == 'best' else 'dev'
    meta = dict(recipe=dict(namespace='fake'), namespace='fake', cipher='SPECK', best={'epoch': 4})
    changes: dict[str, Any] = {}
    if bad == 'ciphertext_tamper':
        changes['ciphertext'] = np.zeros((4, 1, 2, 8), dtype=np.uint8)
    elif bad == 'shape':
        changes['ciphertext'] = np.zeros((4, 2, 1, 8), dtype=np.uint8)
    elif bad == 'dtype':
        changes['ciphertext'] = np.zeros((4, 1, 2, 8), dtype=np.float64)
    elif bad in ('balance', 'labels', 'dev_order'):
        changes['labels'] = np.array(dict(balance=[0, 0, 0, 0], labels=[0, 1, 0, 2],
                                         dev_order=[1, 0, 1, 0])[bad], dtype=np.uint8).reshape(4, 1)
    raw, expected = artificial_panel(4, split, meta, **changes)
    if bad == 'metadata':
        expected['cipher'] = 'SIMON'
    elif bad == 'best':
        expected['best'] = {'epoch': 5}
    elif bad == 'digest':
        expected['digest'] = 'f'*64
    elif bad in ('extra', 'header'):
        with ZipFile(io.BytesIO(raw)) as archive:
            parts = {name: archive.read(name) for name in archive.namelist()}
        if bad == 'extra':
            parts['extra.npy'] = b'extra'
        else:
            stream = io.BytesIO()
            np.lib.format.write_array_header_1_0(stream, dict(
                descr='|u1', fortran_order=False, shape=(2**60, 1, 2, 8)))
            parts['ciphertext.npy'] = stream.getvalue()
        stream = io.BytesIO()
        with ZipFile(stream, 'w') as archive:
            for name, content in parts.items():
                archive.writestr(name, content)
        raw = stream.getvalue()
    with pytest.raises(ValueError):
        decode_panel(raw, 4, split, expected)


@pytest.mark.parametrize('field', ['schema', 'method', 'run_id', 'recipe', 'backend', 'source',
    'cipher', 'split', 'namespace', 'rows', 'encoding'])
def test_canonical_metadata_identity_rejected(field: str) -> None:
    from cipher_lab_plugins.arx_pairs.saved_spn import decode_panel
    meta = dict(schema=1, method='fake-method', run_id='fake-id', recipe=dict(namespace='fake'),
        backend='ciphers', source={'fake/source.py': '0'*64}, cipher='SPECK', split='train',
        namespace='fake', rows=4, encoding='packed-msb0-single-pair-v1')
    raw, expected = artificial_panel(4, 'train', meta)
    expected[field] = 'wrong'
    with pytest.raises(ValueError):
        decode_panel(raw, 4, 'train', expected)


def fake_meter(policy: Any) -> Any:
    from datetime import UTC, datetime

    from cipher_lab.execution import Clocks
    return Meter(policy, Clocks(lambda: 0., lambda: 0.,
        lambda: datetime(2026, 1, 1, tzinfo=UTC)), lambda: 1)


@pytest.mark.parametrize('broken', ['', 'identity', 'shape', 'dtype', 'nan', 'missing', 'extra'])
def test_fake_cli_original_model_reload_freeze_late_test(tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    import builtins
    from types import SimpleNamespace

    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    config, panels = source_fixture(tmp_path, monkeypatch)
    events: dict[str, Any] = dict(models=[], loads=0, steps=0, reads=[], domains=[], rates=[])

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

        def forward(self, x: Any) -> Any:
            assert x.shape[1:] == (1, 2, 64) and x.dtype == torch.float32
            expected = np.unpackbits(np.arange(64, dtype=np.uint8).reshape(4, 2, 8),
                                     axis=-1, bitorder='big')
            assert all(any(np.array_equal(row.numpy().reshape(2, 64), e) for e in expected)
                       for row in x)
            return torch.zeros((len(x), 1))  # Fake, no NN arithmetic.

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign and self is events['models'][0]
            assert all(state[f'count{i}'].item() == state[f'mean{i}'].item() == 2
                       and state[f'var{i}'].item() == 3 for i in range(8))
            events['loads'] += 1
            return super().load_state_dict(state, strict=strict, assign=assign)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('no actual NN, sampling, cipher, backstep, optimizer, RSS')

    def initialize(factory: Any, seed: int) -> Any:
        assert seed == config.init_seed
        return factory()

    def optimizer(model: Any, lr: float) -> Any:
        assert model is events['models'][0] and lr == .001
        return SimpleNamespace(param_groups=[dict(lr=lr)])

    def step(model: Any, x: Any, y: Any, task: Any, optimizer: Any, meter: Any,
             **kw: Any) -> float:
        assert not kw.get('forward') and task == config.tasks[0]
        assert y.shape == (len(x), 1) and model is events['models'][0]
        model(x)
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(x))
        meter.complete('optimizer_updates', 1)
        meter.complete('forward_rows', len(x))
        for buffer in model.buffers():
            buffer += 1
        events['steps'] += 1
        events['rates'].append(optimizer.param_groups[0]['lr'])
        return .7

    original_panel, original_seed, original_encode = (
        mod.SpnSavedPanels.panel, np.random.SeedSequence, getattr(tr, 'encode'))

    def panel(reader: Any, split: str) -> Any:
        events['reads'].append(split)
        if split == 'test':
            assert events['loads'] == 1 and events['steps'] == 4
            assert all(not m.training and not m.weight.requires_grad for m in events['models'])
        return original_panel(reader, split)

    def seed(entropy: list[int]) -> Any:
        events['domains'].append(entropy)
        return original_seed(entropy)

    def encode(meta: Any, state: Any) -> bytes:
        changed = dict(state)
        if broken == 'identity':
            meta = dict(meta, model='f'*64)
        elif broken == 'shape':
            changed['mean0'] = changed['mean0'].reshape(1, 1)
        elif broken == 'dtype':
            changed['count0'] = changed['count0'].float()
        elif broken == 'nan':
            changed['mean0'] = changed['mean0'] * float('nan')
        elif broken == 'missing':
            del changed['count0']
        elif broken == 'extra':
            changed['extra'] = changed['count0']
        return cast(bytes, original_encode(meta, changed))

    monkeypatch.setattr(tr, 'WordResNet', Fake)
    for name in ('SharedM', 'card_layout', 'sample_pairs', 'public_backstep', 'ArxNet'):
        monkeypatch.setattr(tr, name, forbidden)
    monkeypatch.setattr(tr, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'make_optimizer', optimizer)
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'encode', encode)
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
    before = {str(p): sha256(p.read_bytes()).hexdigest()
              for p in Path(config.source_root).rglob('*') if p.is_file()}
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 str(path), '--root', str(root), '--id', run_id]) == (4 if broken else 0)
    saved: Any = read_saved(root, run_id)
    assert events['reads'] == (['train', 'dev'] if broken else ['train', 'dev', 'test'])
    assert events['domains'] == [[config.shuffle_seed, 0, e] for e in (1, 2)]
    assert saved['policy']['real_blocks'] == saved['policy']['null_words'] == 0
    for phase in ('attempted', 'completed'):
        assert saved['counts'][phase+'_real_blocks'] == saved['counts'][phase+'_null_words'] == 0
        assert saved['counts'][phase+'_optimizer_updates'] == 4
        assert saved['counts'][phase+'_forward_rows'] == (12 if broken else 14)
    graph = saved['summary']['models']['SPECK-resnet-best']
    assert (graph['architecture'], graph['block_words'], graph['input_channels'],
            graph['parameter_count']) == ('author-resnet-connected-speck-v1', 2, 4, 85025)
    assert graph['cipher'] == 'SPECK' and graph['variant'] == 'SPECK64/128'
    assert graph['input_view'] == 'raw' and graph['pair_count'] == 1
    assert all(graph[k] is False for k in ('xor', 'permutation', 'skinny_backstep',
                                          'column_gather', 'teacher', 'secret_features',
                                          'old_weights', 'backstep'))
    assert len(events['models']) == 1 and saved['summary']['fits'][0]['best_epoch'] == 1
    assert events['loads'] == (0 if broken else 1)
    assert events['rates'][0] == .001 and events['rates'][-1] == .0001
    assert before == {str(p): sha256(p.read_bytes()).hexdigest()
                      for p in Path(config.source_root).rglob('*') if p.is_file()}
    if not broken:
        for split, raw in panels.items():
            assert (root/'data'/run_id/'dataset'/f'SPECK-{split}.npz').read_bytes() == raw
    old, new = app._source(), app._source(spn_panels=True)
    assert set(new) == set(old) | {'cipher_lab_plugins/arx_pairs/saved_spn.py'}
    assert all(new[k] == v for k, v in old.items())


def test_exact_production_pins() -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    assert mod.SPECK_ID == SOURCE_ID and mod.SPECK_ROOT == SOURCE_ROOT
    assert asdict(mod.SPECK_PIN) == dict(bytes=38954, sha256=SOURCE_SHA)
    for name, size, digest in (
        ('TRAIN', 153017420, '7f1384eace44ee3e83e65060f75d1011362142175b6cc6a97595dc33617f0907'),
        ('DEV', 17017418, 'b749d5bede9d52a739cadf5a0c63f882d95296482502451b98f2773b7076d7aa'),
        ('TEST', 6571720, '57564b9179c812b4864384de90a314ceafda7188a1bd7c0e55f9ca5d475d9efe')):
        assert asdict(getattr(mod, 'SPECK_'+name)) == dict(bytes=size, sha256=digest)


@pytest.mark.parametrize('scores', [False, True])
@pytest.mark.parametrize('epochs', [None, 2, 10])
def test_pure_saved_report_speck_only(monkeypatch: pytest.MonkeyPatch, scores: bool,
                                     epochs: int | None) -> None:
    import builtins
    import copy

    from cipher_lab_plugins.innovation1.report import render_spn_resnet_pairs
    saved = dict(run_id='fake', run_ref='data/fake/run.json', run_sha256='0'*64,
        status='SUCCEEDED' if scores else 'FAILED', recipe=dict(method=METHOD, ciphers=['SPECK'],
            **({'epochs': epochs} if epochs is not None else {})),
        counts={}, source={}, artifacts={}, summary=dict(models={}, fits=[dict(curves=[
            dict(epoch=1, dev=dict(bce=.67))])], reuse=dict(baseline=dict(
                curves=[dict(epoch=4, dev={'SPECK': dict(bce=.69)},
                             train_bce={'SPECK': .71})],
                test=dict(accuracy=.5003128051757812, bce=.6931540623011729))),
            test={'SPECK': dict(accuracy=.6, bce=.67)} if scores else {}))
    before = copy.deepcopy(saved)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('pure saved report')

    with monkeypatch.context() as guarded:
        guarded.setattr(builtins, 'open', forbidden)
        guarded.setattr(Path, 'open', forbidden)
        guarded.setattr(builtins, '__import__', forbidden)
        files = render_spn_resnet_pairs(cast(dict[str, Any], saved))
    md, page = files['report.md'].decode(), files['index.html'].decode()
    assert saved == before and set(files) == {'report.md', 'index.html', 'source.json'}
    for text in (METHOD, 'author-resnet-connected-speck-v1', '85025', '1087509', 'UNKNOWN',
                 'previously observed', 'not blind', '10 epochs', 'epoch 4', 'single SPECK',
                 'non-matched-budget', '50.0312805176%', '0.693154062301', 'SOTA'):
        assert text in md
    for text in ('Feistel', 'PRESENT', 'SKINNY', 'four ciphers', '18 epochs', '30-epoch'):
        assert text not in md
    assert f'one initialization and {epochs if epochs is not None else "UNKNOWN"} epochs ' in md
    assert 'M source DEV BCE' in page and 'M source TRAIN BCE' in page
    assert ('|ResNet|UNKNOWN|UNKNOWN|' in md) != scores


def test_static_check_no_science_imports_or_writes(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys
    script = '''
import os, sys
sys.dont_write_bytecode = True
class Block:
    def find_spec(self, name, *args):
        if (name.split('.')[0] in ('torch', 'numpy', 'secrets', 'subprocess', 'multiprocessing')
                or name.startswith(('cipher_lab.ciphers', 'cipher_lab.models',
                    'cipher_lab.execution', 'cipher_lab.training.', 'cipher_lab.data',
                    'cipher_lab_plugins.innovation1', 'cipher_lab_plugins.arx_pairs.training'))
                or name == 'cipher_lab.training'):
            raise AssertionError('scientific import: '+name)
sys.meta_path.insert(0, Block())
def no_entropy(*args, **kwargs):
    raise AssertionError('private entropy')
os.urandom = no_entropy
def audit(event, args):
    if event == 'open' and (isinstance(args[1], str) and any(c in args[1] for c in 'wax+')
                           or isinstance(args[2], int)
                           and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
        raise AssertionError('write')
    if event in ('subprocess.Popen', 'os.system', 'os.mkdir', 'socket.connect'):
        raise AssertionError(event)
sys.addaudithook(audit)
from cipher_lab.cli import main
raise SystemExit(main(['check', '--plugin', 'cipher_lab_plugins.arx_pairs.application',
                      '--config', 'configs/resnet-speck-r8-matched.json']))
'''
    result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True,
                            env=dict(os.environ, TMPDIR=str(tmp_path)), timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'STATIC_CONFIG_OK' in result.stdout
