"""Artificial panels / fake NN only: never a scientific execution gate."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

METHOD = 'spn-resnet-pairs-src-v1'


def recipe(cipher: str = 'PRESENT', **changes: Any) -> dict[str, Any]:
    return dict(dict(method=METHOD, namespace=METHOD, ciphers=[cipher], train=4, dev=2,
        test=2, epochs=2, batch=2, eval_batch=2, device='cpu', source_root='M',
        source_run_id='innovation1-four-task-card-10m-20261127-01',
        source_run_sha256='c6dc5c505530a8621cbf7b97dc780d62810d75b0f642309db2bbe4ecdb9f85f7'),
        **changes)


@pytest.mark.parametrize('cipher,variant,rounds,difference', [
    ('PRESENT', 'PRESENT64/80', 7, 0xD00000), ('SKINNY', 'SKINNY64/64', 8, 0x2000)])
def test_explicit_config(cipher: str, variant: str, rounds: int, difference: int) -> None:
    from cipher_lab_plugins.arx_pairs import config
    assert getattr(config, 'SPN_RESNET_METHOD', None) == METHOD
    selected = config.parse(recipe(cipher))
    assert selected.modes == ('resnet',)
    task = selected.tasks[0]
    assert (task.cipher, task.variant, task.rounds, task.difference, task.word_bits) == (
        cipher, variant, rounds, (0, difference), 32)
    assert not any(k.startswith('source_') for k in config.Config().to_dict())
    assert 'lea_rounds' not in selected.to_dict()


@pytest.mark.parametrize('changes', [dict(ciphers=['PRESENT', 'SKINNY']), dict(ciphers=['LEA']),
    dict(ciphers=[]), dict(lea_rounds=10), dict(led_rounds=7), dict(source_archive_root=None),
    dict(source_skinny_root=1), dict(source_root=''), dict(source_run_sha256='A'*64)])
def test_bad_config(changes: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(recipe(**changes))


@pytest.mark.parametrize('method', ['arx-pairs-src-v1', 'card-m-pairs-src-v1',
                                     'lea-resnet-pairs-src-v1'])
@pytest.mark.parametrize('field', ['source_archive_root', 'source_skinny_root'])
def test_old_optional_compatibility(method: str, field: str) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    from test_lea_resnet_pairs import recipe as lea_recipe
    value: dict[str, Any] = (lea_recipe() if method.startswith('lea-') else
                             dict(method=method, namespace=method))
    value[field] = 'not-permitted'
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(value)
    value[field] = None
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(value)  # Parent ruling: no new dataclass fields, even None.


def test_reader_and_renderer_entrypoints() -> None:
    import importlib.util

    from cipher_lab_plugins.innovation1 import report
    assert importlib.util.find_spec('cipher_lab_plugins.arx_pairs.saved_spn') is not None
    assert callable(getattr(report, 'render_spn_resnet_pairs', None))


@pytest.mark.parametrize('cipher,rounds,seed,shuffle', [
    ('present', 7, 26120711, 26120731), ('skinny', 8, 26120712, 26120732)])
def test_formal_configs(cipher: str, rounds: int, seed: int, shuffle: int) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    path = Path(f'configs/resnet-{cipher}-r{rounds}-matched.json')
    assert path.is_file()
    value = json.loads(path.read_bytes())
    selected = parse(value)
    assert selected.ciphers == (cipher.upper(),) and selected.epochs == 10
    assert (selected.train, selected.dev, selected.test) == (9000000, 1000000, 262144)
    assert (selected.batch, selected.eval_batch, selected.init_seed, selected.sample_seed,
            selected.shuffle_seed) == (5000, 4096, seed, 26111742, shuffle)
    assert selected.train // selected.batch * selected.epochs == 18000
    assert 'lea_rounds' not in value


def artificial_panel(rows: int, split: str, expected: dict[str, Any],
                     **changes: Any) -> tuple[bytes, dict[str, Any]]:
    import io
    from hashlib import sha256

    import numpy as np
    from cipher_lab_plugins.innovation1.checkpoint import canonical
    x = np.arange(rows*16, dtype=np.uint8).reshape(rows, 1, 2, 8)
    y = np.array([0, 1]*(rows//2), dtype=np.uint8).reshape(rows, 1)
    digest = sha256(canonical([expected.get('namespace', expected['recipe']['namespace']),
                               split, 0, rows]).encode('ascii'))
    digest.update(x)
    digest.update(y)
    expected = dict(expected, digest=digest.hexdigest())
    values: dict[str, Any] = dict(ciphertext=x, labels=y,
                  metadata=np.frombuffer(canonical(expected).encode(), dtype=np.uint8))
    if split == 'test':
        values['logits'] = np.array(['OPAQUE OLD LOGITS NEVER OPEN'])
    values.update(changes)
    stream = io.BytesIO()
    np.savez(stream, **values)
    return stream.getvalue(), expected


def source_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                   cipher: str = 'PRESENT') -> tuple[Any, dict[str, bytes]]:
    from dataclasses import asdict
    from hashlib import sha256

    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.arx_pairs.config import parse
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin

    from cipher_lab.artifacts import RunStore
    source = {'fake/source.py': '0'*64}
    best = dict(epoch=9, ref='model/M-best.pt', sha256='1'*64)
    task = dict(cipher=cipher, rounds=7 if cipher == 'PRESENT' else 8,
                difference=0xD00000 if cipher == 'PRESENT' else 0x2000)
    roots = {letter: tmp_path/letter for letter in ('M', 'A', 'K')}
    ids = dict(M=mod.M_ID, A=mod.A_ID, K=mod.K_ID)
    pins: dict[str, Any] = {}
    records: dict[str, Any] = {}
    panels: dict[str, bytes] = {}

    def pointer(letter: str) -> dict[str, Any]:
        return dict(root=str(roots[letter]), run_id=ids[letter], record=asdict(pins[letter]),
                    record_ref=f'data/{ids[letter]}/run.json')

    def save_record(letter: str, rec: dict[str, Any], summary: dict[str, Any],
                    payloads: dict[str, bytes]) -> None:
        store = RunStore.claim(roots[letter], ids[letter], output_bytes=10000000,
                               source_supplier=lambda: source)
        for split, raw in payloads.items():
            store.write_dataset(split+'-'+cipher, raw)
        values = dict(recipe=rec, summary=summary, counts={})
        if letter == 'K':
            store.write_snapshot(values)
        else:
            store.finalize(dict(status='SUCCEEDED', **values))
        path = roots[letter]/'data'/ids[letter]/'run.json'
        raw = path.read_bytes()
        pins[letter] = FilePin(len(raw), sha256(raw).hexdigest())
        monkeypatch.setattr(mod, letter+'_PIN', pins[letter])
        records[letter] = json.loads(raw)

    flags = dict(backend_identity='ciphers', synthetic=False, scientific_validation=False,
                 pool_status='READY')
    if cipher == 'SKINNY':
        kr = dict(method='innovation1-skinny-layout-fixed-mse-v1', run_id=mod.K_ID,
                  backend='ciphers', namespace='innovation1-skinny-layout-fixed-mse-v1-20261120',
                  task=task)
        ks: dict[str, Any] = dict(method=kr['method'], **flags)
        payloads = {}
        for split, rows in (('train', 4), ('dev', 2)):
            meta = dict(schema=3, method=kr['method'], run_id=mod.K_ID, recipe=kr,
                source=source, backend='ciphers', split=split,
                encoding='packed-msb0-single-pair-v1',
                slots=['A-row-best', 'A-prime-column-best'])
            raw, meta = artificial_panel(rows, split, meta)
            pin = FilePin(len(raw), sha256(raw).hexdigest())
            monkeypatch.setattr(mod, 'K_'+split.upper(), pin)
            payloads[split] = raw
            ks[split+'_panel'] = dict(ref=f'dataset/{split}-SKINNY.npz',
                                      sha256=pin.sha256, digest=meta['digest'])
        save_record('K', kr, ks, payloads)
    ar: dict[str, Any] = dict(method='innovation1-four-task-single-pair-v1', run_id=mod.A_ID,
              backend='ciphers', namespace='artificial-A', tasks=[task], data={})
    ass: dict[str, Any] = dict(method=ar['method'], **flags, best=best,
                               persisted_reload=best, pools={cipher: {}}, test={})
    skinny_pool: dict[str, Any] = {}
    if cipher == 'PRESENT':
        pins['K'] = mod.K_PIN  # M still names K, but PRESENT creates/opens no K files.
    skinny_source = {k: v for k, v in pointer('K').items() if k != 'record_ref'}
    skinny_source.update({s: asdict(getattr(mod, 'K_'+s.upper())) for s in ('train', 'dev')})
    ar['data']['SKINNY'] = dict(source=skinny_source)
    skinny_pool['pool_source'] = dict(**pointer('K'),
        method='innovation1-skinny-layout-fixed-mse-v1',
        namespace='innovation1-skinny-layout-fixed-mse-v1-20261120',
        status='RUNNING', pool_status='READY',
        **{s: asdict(getattr(mod, 'K_'+s.upper())) for s in ('train', 'dev')})
    if cipher == 'SKINNY':
        for split, rows in (('train', 4), ('dev', 2)):
            pin = getattr(mod, 'K_'+split.upper())
            skinny_pool[split+'_panel'] = dict(**ks[split+'_panel'], origin='reused',
                bytes=pin.bytes, groups=rows, source_run_id=mod.K_ID)
        ass['pools'][cipher] = skinny_pool
    payloads = {}
    for split, rows in (('train', 4), ('dev', 2), ('test', 2)):
        if cipher == 'SKINNY' and split != 'test':
            panel_path = roots['K']/'data'/mod.K_ID/'dataset'/f'{split}-SKINNY.npz'
            panels[split] = panel_path.read_bytes()
            continue
        meta = dict(schema=1, method=ar['method'], run_id=mod.A_ID, recipe=ar,
            backend='ciphers', source=source, cipher=cipher, split=split,
            namespace=ar['namespace'], rows=rows, encoding='packed-msb0-single-pair-v1')
        if split == 'test':
            meta['best'] = best
        raw, meta = artificial_panel(rows, split, meta)
        pin = FilePin(len(raw), sha256(raw).hexdigest())
        monkeypatch.setattr(mod, ('P_' if cipher == 'PRESENT' else 'K_')+split.upper(), pin)
        payloads[split] = panels[split] = raw
        info = dict(ref=f'dataset/{split}-{cipher}.npz', **asdict(pin), digest=meta['digest'],
                    namespace=ar['namespace'], origin='fresh', groups=rows)
        if split == 'test':
            ass['test'][cipher] = dict(panel=info, scores=dict(accuracy=.1, bce=9., groups=rows))
        else:
            ass['pools'][cipher][split] = info
    save_record('A', ar, ass, payloads)
    archive = {k: v for k, v in pointer('A').items() if k != 'record_ref'}
    mr: dict[str, Any] = dict(method='innovation1-four-task-card-10m-v1', run_id=mod.M_ID,
        backend='ciphers', tasks=[task], data=dict(archive=archive),
        optimizer=dict(cosine_epochs=30), selection=dict(metric='equal-macro-dev-bce'))
    mr['data']['skinny_source'] = skinny_source
    pools = {cipher: skinny_pool if cipher == 'SKINNY' else {
        s: dict(ass['pools'][cipher][s], origin='reused', source_record=pointer('A'))
        for s in ('train', 'dev')}}
    pools['SKINNY'] = skinny_pool
    original = ass['test'][cipher]['panel']
    rescored = dict(original, origin='rescored', bytes=123, sha256='2'*64,
        reused_input=dict(original, origin='reused', source_best=best, source_record=pointer('A')))
    mbest = dict(best, epoch=10)
    ms = dict(method=mr['method'], **flags, pools=pools, best=mbest,
        persisted_reload=mbest,
        training_termination=dict(completed_epochs=18, reason='EARLY_STOPPING'),
        test={cipher: dict(panel=rescored, scores=dict(accuracy=.56, bce=.678, groups=2))})
    save_record('M', mr, ms, {'test': b'OPAQUE M rescored panel MUST NOT open'})
    path = roots['M']/'data'/mod.M_ID/'run.json'
    record = json.loads(path.read_bytes())
    record['artifacts'][f'dataset/test-{cipher}.npz'] = dict(
        kind='dataset', bytes=rescored['bytes'], sha256=rescored['sha256'])
    raw = json.dumps(record).encode()
    path.write_bytes(raw)
    pins['M'] = FilePin(len(raw), sha256(raw).hexdigest())
    monkeypatch.setattr(mod, 'M_PIN', pins['M'])
    return parse(recipe(cipher, source_root=str(roots['M']),
                        source_run_sha256=pins['M'].sha256)), panels


@pytest.mark.parametrize('cipher', ['PRESENT', 'SKINNY'])
def test_bind_lazy_original_inputs_no_old_logits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               cipher: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    config, panels = source_fixture(tmp_path, monkeypatch, cipher)
    calls: list[str] = []
    original = getattr(mod, '_pinned')

    def pinned(path: Path, *args: Any) -> Any:
        calls.append(path.name)
        return original(path, *args)

    monkeypatch.setattr(mod, '_pinned', pinned)
    reader = mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')
    assert calls == ['run.json']*(3 if cipher == 'SKINNY' else 2)
    if cipher == 'PRESENT':
        assert reader.records == ((tmp_path/'M', mod.M_ID), (tmp_path/'A', mod.A_ID))
        assert not (tmp_path/'K').exists()
    detached = reader.reuse
    detached['baseline']['test']['accuracy'] = 0
    assert reader.reuse['baseline']['test']['accuracy'] == .56
    original_open = __import__('zipfile').ZipFile.open

    def safe_open(self: Any, name: Any, *args: Any, **kw: Any) -> Any:
        assert getattr(name, 'filename', name) != 'logits.npy'
        return original_open(self, name, *args, **kw)

    monkeypatch.setattr(__import__('zipfile').ZipFile, 'open', safe_open)
    for split in ('train', 'dev', 'test'):
        raw, x, y, digest = reader.panel(split)
        from hashlib import sha256
        assert raw == panels[split] and digest == sha256(raw).hexdigest()
        assert x.shape == (getattr(config, split), 2, 8) and y.shape[1:] == (1,)
        assert x.dtype == y.dtype == 'uint8'
    assert calls[-3:] == [f'{s}-{cipher}.npz' for s in ('train', 'dev', 'test')]


@pytest.mark.parametrize('bad', ['destination', 'reparse', 'run_id', 'record_sha', 'record_bytes',
    'record_ref', 'root_agreement', 'recipe_id', 'recipe_pin', 'method', 'namespace', 'status',
    'pool_status', 'train_pin', 'dev_pin'])
def test_present_protects_unopened_k_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        bad: str) -> None:
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from test_lea_resnet_pairs import mock_reparse_marker

    from cipher_lab.artifacts import RunStore
    config, _ = source_fixture(tmp_path, monkeypatch)
    original = getattr(mod, '_record')
    reads: list[str] = []

    def record(root: Path, run_id: str, *args: Any) -> Any:
        reads.append(run_id)
        assert run_id in (mod.M_ID, mod.A_ID), 'PRESENT must never open K JSON'
        value = original(root, run_id, *args)
        if run_id == mod.M_ID:
            ks = value['summary']['pools']['SKINNY']['pool_source']
            recipe_source = value['recipe']['data']['skinny_source']
            if bad == 'run_id':
                ks['run_id'] = 'wrong'
            elif bad == 'record_sha':
                ks['record']['sha256'] = 'f'*64
            elif bad == 'record_bytes':
                ks['record']['bytes'] += 1
            elif bad == 'record_ref':
                ks['record_ref'] = 'data/wrong/run.json'
            elif bad == 'root_agreement':
                recipe_source['root'] = str(tmp_path/'other-K')
            elif bad == 'recipe_id':
                recipe_source['run_id'] = 'wrong'
            elif bad == 'recipe_pin':
                recipe_source['record']['sha256'] = 'f'*64
            elif bad in ('method', 'namespace', 'status', 'pool_status'):
                ks[bad] = 'wrong'
            elif bad in ('train_pin', 'dev_pin'):
                ks[bad.removesuffix('_pin')]['sha256'] = 'f'*64
        return value

    monkeypatch.setattr(mod, '_record', record)
    if bad == 'reparse':
        mock_reparse_marker(monkeypatch, tmp_path/'K')
    destination = tmp_path/('K' if bad == 'destination' else 'new')
    expected = ('SOURCE_DESTINATION_ALIAS' if bad == 'destination' else
                'UNSAFE_PATH' if bad == 'reparse' else 'INVALID_SPN_SOURCE')
    with pytest.raises(ValueError, match=expected):
        mod.SpnSavedPanels.bind(config, destination, METHOD+'-fix1')
    assert reads and set(reads) <= {mod.M_ID, mod.A_ID}
    claims: list[str] = []

    def forbidden_claim(*a: Any, **kw: Any) -> Any:
        claims.append('claim')
        raise AssertionError('reject before destination claim')

    monkeypatch.setattr(RunStore, 'claim', forbidden_claim)
    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                                if k not in ('tasks', 'modes')}))
    assert app.main(['run', '--config', str(path), '--root', str(destination),
                     '--id', METHOD+'-fix1']) == 4
    assert not claims and not (tmp_path/'K').exists() and not (destination/'data').exists()


@pytest.mark.parametrize('bad', ['M_sha', 'A_sha', 'K_sha', 'M_status', 'K_status', 'task',
    'A_task', 'K_task',
    'M_A_link', 'M_K_link', 'test_digest', 'test_groups', 'test_artifact', 'reused_input',
    'artifact_bytes', 'best', 'alias'])
def test_source_rejects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    from dataclasses import replace

    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    config, _ = source_fixture(tmp_path, monkeypatch, 'SKINNY')
    if bad.endswith('_sha'):
        letter = bad[0]
        pin = getattr(mod, letter+'_PIN')
        monkeypatch.setattr(mod, letter+'_PIN', replace(pin, sha256='f'*64))
    elif bad == 'alias':
        with pytest.raises(ValueError, match='SOURCE_DESTINATION_ALIAS'):
            mod.SpnSavedPanels.bind(config, tmp_path/'A', 'new')
        return
    elif bad in ('M_status', 'K_status'):
        from hashlib import sha256

        from cipher_lab_plugins.innovation1.layout_probe.config import FilePin
        letter = bad[0]
        path = tmp_path/letter/'data'/getattr(mod, letter+'_ID')/'run.json'
        value = json.loads(path.read_bytes())
        value['status'] = 'FAILED'
        raw = json.dumps(value).encode()
        path.write_bytes(raw)
        monkeypatch.setattr(mod, letter+'_PIN', FilePin(len(raw), sha256(raw).hexdigest()))
        if letter == 'M':
            config = replace(config, source_run_sha256=sha256(raw).hexdigest())
    else:
        original = getattr(mod, '_record')

        def corrupt(root: Any, run_id: str, *args: Any) -> Any:
            value = original(root, run_id, *args)
            if run_id == mod.M_ID:
                s = value['summary']
                if bad == 'task':
                    value['recipe']['tasks'][0]['rounds'] = 9
                elif bad == 'M_A_link':
                    value['recipe']['data']['archive']['record']['sha256'] = 'f'*64
                elif bad == 'M_K_link':
                    s['pools']['SKINNY']['pool_source']['record']['sha256'] = 'f'*64
                elif bad == 'test_digest':
                    s['test']['SKINNY']['panel']['digest'] = 'f'*64
                elif bad == 'test_groups':
                    s['test']['SKINNY']['panel']['groups'] += 2
                elif bad == 'test_artifact':
                    value['artifacts']['dataset/test-SKINNY.npz']['sha256'] = 'f'*64
                elif bad == 'reused_input':
                    s['test']['SKINNY']['panel']['reused_input']['bytes'] += 1
                elif bad == 'best':
                    s['persisted_reload']['epoch'] = 11
            if run_id == mod.A_ID and bad == 'A_task':
                value['recipe']['tasks'][0]['cipher'] = 'PRESENT'
            if run_id == mod.K_ID and bad == 'K_task':
                value['recipe']['task']['difference'] = 0x40
            if run_id == mod.K_ID and bad == 'artifact_bytes':
                value['artifacts']['dataset/train-SKINNY.npz']['bytes'] += 1
            return value

        monkeypatch.setattr(mod, '_record', corrupt)
    with pytest.raises(ValueError):
        mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')


@pytest.mark.parametrize('bad', ['object', 'fortran', 'shape', 'dtype', 'astronomical',
    'payload', 'extra', 'duplicate', 'metadata', 'metadata_dtype', 'labels', 'balance', 'digest'])
def test_npz_rejection(bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    from zipfile import ZipFile

    import numpy as np
    from cipher_lab_plugins.arx_pairs.saved_spn import decode_panel
    expected = dict(recipe=dict(namespace='fake'), namespace='fake', split='train')
    changes: dict[str, Any] = {}
    if bad == 'labels':
        changes['labels'] = np.array([[0], [1], [0], [2]], dtype=np.uint8)
    if bad == 'balance':
        changes['labels'] = np.zeros((4, 1), dtype=np.uint8)
    if bad == 'metadata_dtype':
        changes['metadata'] = np.array([1, 2, 3], dtype=np.float64)
    raw, expected = artificial_panel(4, 'train', expected, **changes)
    if bad == 'digest':
        expected['digest'] = 'f'*64
    if bad == 'metadata':
        expected['split'] = 'dev'
    with ZipFile(io.BytesIO(raw)) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    if bad in ('object', 'fortran', 'shape', 'dtype', 'astronomical'):
        header: dict[str, Any] = dict(descr='|u1', fortran_order=False, shape=(4, 1, 2, 8))
        if bad == 'object':
            header['descr'] = '|O'
        elif bad == 'fortran':
            header['fortran_order'] = True
        elif bad == 'shape':
            header['shape'] = (4, 2, 1, 8)
        elif bad == 'dtype':
            header['descr'] = '<f8'
        else:
            header['shape'] = (2**60, 1, 2, 8)
        stream = io.BytesIO()
        np.lib.format.write_array_header_1_0(stream, header)
        parts['ciphertext.npy'] = stream.getvalue() + bytes(64)
    elif bad == 'payload':
        parts['ciphertext.npy'] = parts['ciphertext.npy'][:-1]
    stream = io.BytesIO()
    with ZipFile(stream, 'w') as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
        if bad == 'extra':
            archive.writestr('extra.npy', b'forbidden')
        if bad == 'duplicate':
            with pytest.warns(UserWarning):
                archive.writestr('labels.npy', parts['labels.npy'])

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('never use np.load or pickle')

    monkeypatch.setattr(np, 'load', forbidden)
    with pytest.raises(ValueError):
        decode_panel(stream.getvalue(), 4, 'train', expected)


@pytest.fixture
def fake_resnet(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from types import SimpleNamespace

    import numpy as np
    import torch
    from cipher_lab_plugins.arx_pairs import training as tr
    events: dict[str, Any] = dict(models=[], loads=0, steps=0, metadata=[], hot=False)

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
            return torch.zeros((len(x), 1))

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign
            events['loads'] += 1
            result = super().load_state_dict(state, strict=strict, assign=assign)
            buffers = dict(self.named_buffers())
            assert buffers['count0'].item() == buffers['mean0'].item() == 2
            return result

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('cipher/private/card/sampling forbidden')

    def step(model: Any, x: Any, y: Any, task: Any, optimizer: Any, meter: Any,
             **kw: Any) -> float:
        assert task.cipher in ('PRESENT', 'SKINNY') and task.word_bits == 32
        assert not kw.get('forward') and y.shape == (len(x), 1)
        events['hot'] = True
        try:
            model(x)  # Fake only: no real NN forward or optimizer update.
            meter.reserve('optimizer_updates', 1)
            meter.reserve('forward_rows', len(x))
            meter.complete('forward_rows', len(x))
            meter.complete('optimizer_updates', 1)
            events['steps'] += 1
            model.count0 += 1
            model.mean0 += 1
            return .7
        finally:
            events['hot'] = False

    original_encode = getattr(tr, 'encode')

    def checkpoint(metadata: Any, state: Any) -> bytes:
        events['metadata'].append(metadata)
        return cast(bytes, original_encode(metadata, state))

    monkeypatch.setattr(tr, 'WordResNet', Fake)
    monkeypatch.setattr(tr, 'SharedM', forbidden)
    monkeypatch.setattr(tr, 'card_layout', forbidden)
    monkeypatch.setattr(tr, 'sample_pairs', forbidden)
    monkeypatch.setattr(tr, 'initialized_network', lambda factory, seed: factory())
    monkeypatch.setattr(tr, 'make_optimizer', lambda model, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'encode', checkpoint)
    return events


@pytest.mark.parametrize('cipher,index', [('PRESENT', 0), ('SKINNY', 1)])
def test_full_cli_real_store_meter_fake_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        fake_resnet: dict[str, Any], cipher: str, index: int) -> None:
    import builtins
    from hashlib import sha256

    import numpy as np
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.innovation1 import resources
    from test_lea_resnet_pairs import fake_meter

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    config, panels = source_fixture(tmp_path, monkeypatch, cipher)
    e = fake_resnet
    reads, domains = [], []
    original_panel = mod.SpnSavedPanels.panel
    original_seed = np.random.SeedSequence
    before = {str(p): sha256(p.read_bytes()).hexdigest() for letter in ('M', 'A', 'K')
              for p in (tmp_path/letter).rglob('*') if p.is_file()}

    def seed(entropy: list[int]) -> Any:
        domains.append(list(entropy))
        return original_seed(entropy)

    def panel(reader: Any, split: str) -> Any:
        assert not e['hot']
        reads.append(split)
        if split == 'test':
            assert e['loads'] == 1 and e['steps'] == 4
            assert all(not m.training and not m.weight.requires_grad for m in e['models'])
        return original_panel(reader, split)

    monkeypatch.setattr(mod.SpnSavedPanels, 'panel', panel)
    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: fake_meter(policy))
    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1)
    original_import = builtins.__import__

    def guarded(name: str, *a: Any, **kw: Any) -> Any:
        if name == 'secrets' or name.startswith('cipher_lab.ciphers'):
            raise AssertionError('no cipher/private imports')
        return original_import(name, *a, **kw)

    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                                if k not in ('tasks', 'modes')}))
    root, run_id = tmp_path/'new', METHOD+'-artificial'
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 str(path), '--root', str(root), '--id', run_id]) == 0
    value: Any = read_saved(root, run_id)
    assert value['status'] == 'SUCCEEDED' and reads == ['train', 'dev', 'test']
    assert domains == [[config.shuffle_seed, index, 1], [config.shuffle_seed, index, 2]]
    assert value['policy']['real_blocks'] == value['counts']['completed_real_blocks'] == 0
    assert value['policy']['null_words'] == value['counts']['completed_null_words'] == 0
    assert value['counts']['attempted_real_blocks'] == 0
    assert value['counts']['completed_optimizer_updates'] == 4
    assert value['counts']['completed_forward_rows'] == 14
    assert value['summary']['fits'][0]['best_epoch'] == 1 and e['loads'] == 1
    graph = value['summary']['models'][cipher+'-resnet-best']
    assert graph['parameter_count'] == 85025 and graph['input_channels'] == 4
    assert graph['architecture'] == 'author-resnet-connected-spn-v1'
    assert graph['input_view'] == 'raw' and graph['cipher'] == cipher
    assert not graph['skinny_backstep'] and not graph['permutation'] and not graph['xor']
    assert value['summary']['reuse']['baseline']['test']['accuracy'] == .56
    assert e['metadata'][0]['panels'] == {s: sha256(panels[s]).hexdigest()
                                        for s in ('train', 'dev')}
    assert e['metadata'][0]['model'] == graph['sha256']
    for split, raw in panels.items():
        assert (root/'data'/run_id/'dataset'/f'{cipher}-{split}.npz').read_bytes() == raw
    assert before == {str(p): sha256(p.read_bytes()).hexdigest() for letter in ('M', 'A', 'K')
                      for p in (tmp_path/letter).rglob('*') if p.is_file()}
    assert set(p.name for p in (root/'result'/run_id).iterdir()) == {
        'report.md', 'index.html', 'source.json'}
    old, new = app._source(), app._source(spn_panels=True)
    assert set(new) == set(old) | {'cipher_lab_plugins/arx_pairs/saved_spn.py'}
    assert all(new[k] == v for k, v in old.items())


@pytest.mark.parametrize('bad', ['identity', 'shape', 'dtype', 'nan', 'missing', 'extra'])
def test_strict_reload_failure_blocks_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        fake_resnet: dict[str, Any], bad: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.arx_pairs import training as tr
    from test_lea_resnet_pairs import fake_meter

    from cipher_lab.artifacts import RunStore
    config, _ = source_fixture(tmp_path, monkeypatch)
    panels = mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')
    store = RunStore.claim(tmp_path/'new', 'new', output_bytes=10000000, needs_models=True,
        model_slots=('PRESENT-resnet-best',), source_supplier=lambda: {'fake/source.py': '0'*64})
    original_encode, original_panel = getattr(tr, 'encode'), mod.SpnSavedPanels.panel
    reads: list[str] = []

    def panel(reader: Any, split: str) -> Any:
        reads.append(split)
        return original_panel(reader, split)

    def corrupt(metadata: Any, state: Any) -> bytes:
        changed = dict(state)
        if bad == 'identity':
            metadata = dict(metadata, model='f'*64)
        elif bad == 'shape':
            changed['mean0'] = changed['mean0'].reshape(1, 1)
        elif bad == 'dtype':
            changed['count0'] = changed['count0'].float()
        elif bad == 'nan':
            changed['mean0'] = changed['mean0'] * float('nan')
        elif bad == 'missing':
            del changed['count0']
        elif bad == 'extra':
            changed['extra'] = changed['count0']
        return cast(bytes, original_encode(metadata, changed))

    monkeypatch.setattr(tr, 'encode', corrupt)
    monkeypatch.setattr(mod.SpnSavedPanels, 'panel', panel)
    result = tr.run(config, store, fake_meter(), device='cpu', saved_panels=panels)
    assert result['status'] == 'FAILED' and not result['summary']['test']
    assert reads == ['train', 'dev'] and fake_resnet['loads'] == 0


@pytest.mark.parametrize('failure', ['stop', 'cancel', 'step'])
def test_abort_blocks_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        fake_resnet: dict[str, Any], failure: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.arx_pairs import training as tr
    from test_lea_resnet_pairs import fake_meter

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Stopped
    config, _ = source_fixture(tmp_path, monkeypatch)
    panels = mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')
    store = RunStore.claim(tmp_path/'new', 'new', output_bytes=10000000, needs_models=True,
        model_slots=('PRESENT-resnet-best',), source_supplier=lambda: {'fake/source.py': '0'*64})
    original = getattr(tr, 'train_step')

    def fail(*a: Any, **kw: Any) -> Any:
        original(*a, **kw)
        if failure == 'stop':
            raise Stopped('WALL_LIMIT')
        if failure == 'cancel':
            raise KeyboardInterrupt
        raise ValueError('PRIVATE')

    reads: list[str] = []
    original_panel = mod.SpnSavedPanels.panel

    def panel(reader: Any, split: str) -> Any:
        reads.append(split)
        return original_panel(reader, split)

    monkeypatch.setattr(tr, 'train_step', fail)
    monkeypatch.setattr(mod.SpnSavedPanels, 'panel', panel)
    result = tr.run(config, store, fake_meter(), device='cpu', saved_panels=panels)
    assert result['status'] == ('FAILED' if failure == 'step' else 'STOPPED')
    assert result['counts']['completed_optimizer_updates'] == 1
    assert result['summary']['fits'][0]['curves'][0]['train']['unknown_losses'] == 1
    assert not result['summary']['test'] and reads == ['train', 'dev']
    assert 'PRIVATE' not in json.dumps(result)


def test_actual_constructor_only_mutable_bn() -> None:
    import torch
    from cipher_lab_plugins.innovation1.checkpoint import encode
    from cipher_lab_plugins.innovation1.single_train.weights import decode_state

    from cipher_lab.models.dedicated.speck_resnet import WordResNet
    model = WordResNet(block_words=2)  # Constructor/state only, NEVER forward/update.
    assert sum(p.numel() for p in model.parameters()) == 85025
    buffers = dict(model.named_buffers())
    assert len(buffers) == 24
    template = {k: torch.empty(v.shape, dtype=v.dtype, device='meta')
                for k, v in model.state_dict().items()}
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for key in buffers:
        state[key] += 2
    restored = decode_state(encode({'fake': True}, state), lambda: {'fake': True}, template, ())
    model.load_state_dict(restored, strict=True)
    assert all(torch.equal(dict(model.named_buffers())[k], state[k]) for k in buffers)


@pytest.mark.parametrize('scores', [False, True])
def test_pure_report_unknown_and_nonmatched_budget(monkeypatch: pytest.MonkeyPatch,
                                                  scores: bool) -> None:
    import builtins
    import copy

    from cipher_lab_plugins.innovation1.report import render_spn_resnet_pairs
    saved = dict(run_id='fake', run_ref='data/fake/run.json', run_sha256='0'*64,
        status='SUCCEEDED' if scores else 'FAILED', recipe=dict(ciphers=['SKINNY']),
        counts={}, source={}, artifacts={}, summary=dict(models={}, fits=[dict(curves=[
            dict(epoch=1, dev=dict(bce=.67))])], reuse=dict(baseline=dict(test=dict(
            accuracy=.56, bce=.678))),
            test={'SKINNY': dict(accuracy=.6, bce=.67)} if scores else {}))
    before = copy.deepcopy(saved)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('pure saved report: no imports or I/O')

    monkeypatch.setattr(builtins, 'open', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    monkeypatch.setattr(builtins, '__import__', forbidden)
    files = render_spn_resnet_pairs(saved)
    assert saved == before and set(files) == {'report.md', 'index.html', 'source.json'}
    md, page = files['report.md'].decode(), files['index.html'].decode()
    assert '56.0000000000%' in md and '85025' in md and 'previously observed' in md
    for text in ('not blind', 'UNKNOWN', '18 epochs', 'epoch 10', '30-epoch cosine',
                 'four ciphers', 'public backstep', 'non-matched-budget'):
        assert text in md
    assert '4×32' in page and 'saved TEST baseline comparison' in page
    assert 'saved DEV and TRAIN online BCE' in page
    assert ('|ResNet|UNKNOWN|UNKNOWN|' in md) != scores


@pytest.mark.parametrize('cipher,filename', [('PRESENT', 'resnet-present-r7-matched.json'),
                                          ('SKINNY', 'resnet-skinny-r8-matched.json')])
def test_static_check_inert_child(tmp_path: Path, cipher: str, filename: str) -> None:
    from test_arx_pairs_plugin import test_static_check_child_blocks_science_processes_and_writes
    assert cipher in ('PRESENT', 'SKINNY')
    test_static_check_child_blocks_science_processes_and_writes(tmp_path, 'configs/'+filename)


@pytest.mark.parametrize('marked', ['M_parent', 'M', 'M_record', 'A', 'A_record',
    'K', 'K_record', 'dataset', 'panel', 'destination'])
def test_reparse_before_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marked: str) -> None:
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from test_lea_resnet_pairs import mock_reparse_marker

    from cipher_lab.artifacts import RunStore
    config, _ = source_fixture(tmp_path/'sources', monkeypatch, 'SKINNY')
    roots = {s: tmp_path/'sources'/s for s in ('M', 'A', 'K')}
    destination = tmp_path/'new'
    markers = dict(M_parent=tmp_path/'sources', **roots,
        **{s+'_record': roots[s]/'data'/getattr(mod, s+'_ID')/'run.json' for s in roots},
        dataset=roots['K']/'data'/mod.K_ID/'dataset',
        panel=roots['K']/'data'/mod.K_ID/'dataset'/'train-SKINNY.npz', destination=destination)
    calls = []

    def forbidden(*a: Any, **kw: Any) -> Any:
        calls.append('claim')
        raise AssertionError('must reject before claim')

    monkeypatch.setattr(RunStore, 'claim', forbidden)
    mock_reparse_marker(monkeypatch, markers[marked])
    with pytest.raises(ValueError, match='UNSAFE_PATH'):
        mod.SpnSavedPanels.bind(config, destination, 'new')
    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                                if k not in ('tasks', 'modes')}))
    assert app.main(['run', '--config', str(path), '--root', str(destination),
                     '--id', METHOD+'-new']) == 4
    assert not calls and not (destination/'data').exists()


@pytest.mark.parametrize('marked', ['record', 'parent', 'panel'])
def test_split_reparse_and_hash_rechecked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         marked: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from test_lea_resnet_pairs import mock_reparse_marker
    config, _ = source_fixture(tmp_path, monkeypatch)
    reader = mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')
    path = tmp_path/'A'/'data'/mod.A_ID/'dataset'/'train-PRESENT.npz'
    raw = path.read_bytes()
    path.write_bytes(raw[:-1]+bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError):
        reader.panel('train')
    path.write_bytes(raw)
    marker = dict(record=tmp_path/'M'/'data'/mod.M_ID/'run.json', parent=tmp_path,
                  panel=path)[marked]
    mock_reparse_marker(monkeypatch, marker)
    calls = []

    def forbidden(*a: Any, **kw: Any) -> Any:
        calls.append('binary')
        raise AssertionError('reparse must precede binary open')

    monkeypatch.setattr(mod, '_pinned', forbidden)
    with pytest.raises(ValueError, match='UNSAFE_PATH'):
        reader.panel('train')
    assert not calls


def test_production_constants_public_record_pins() -> None:
    from dataclasses import asdict

    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    assert asdict(mod.M_PIN) == dict(bytes=135468,
        sha256='c6dc5c505530a8621cbf7b97dc780d62810d75b0f642309db2bbe4ecdb9f85f7')
    assert asdict(mod.A_PIN) == dict(bytes=77847,
        sha256='7a4a441ede8144b462cf15e5975240efd84eba1757a78f040c7eec3a3a665ddf')
    assert asdict(mod.K_PIN) == dict(bytes=48314,
        sha256='5c6c96d95ef39d941b841d051c3d3df22584bda1cc675ef74791c20e5e66c1d7')
    assert [p.bytes for p in (mod.P_TRAIN, mod.P_DEV, mod.P_TEST,
                              mod.K_TRAIN, mod.K_DEV, mod.K_TEST)] == [
        153014425, 17014423, 6568698, 153012425, 17012423, 6568697]
