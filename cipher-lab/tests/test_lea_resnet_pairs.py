"""Task2 artificial panels/fake NN only; no science gate authorization."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from cipher_lab.execution import Meter

METHOD = 'lea-resnet-pairs-src-v1'


def recipe(**changes: Any) -> dict[str, Any]:
    return dict(dict(method=METHOD, namespace=METHOD, ciphers=['LEA'], lea_rounds=10,
        train=4, dev=2, test=2, epochs=2, batch=2, eval_batch=2, device='cpu',
        init_seed=26120611, sample_seed=26120621, shuffle_seed=26120631,
        source_root='artificial', source_run_id='artificial', source_run_sha256='0'*64),
        **changes)


def test_resnet_config_interface_and_old_serialization() -> None:
    from cipher_lab_plugins.arx_pairs import config
    selected = config.parse(recipe())
    assert getattr(config, 'RESNET_METHOD', None) == METHOD
    assert selected.modes == ('resnet',) and selected.tasks == (config.TASKS[1],)
    assert selected.to_dict()['source_run_sha256'] == '0'*64
    assert not any(k.startswith('source_') for k in config.Config().to_dict())


@pytest.mark.parametrize('change', [dict(lea_rounds=11), dict(lea_rounds=True),
    dict(ciphers=['SPECK']), dict(ciphers=['LEA', 'LED']), dict(source_root=''),
    dict(source_root=None), dict(source_run_id='bad/id'), dict(source_run_sha256='A'*64),
    dict(source_run_sha256=0), dict(source_run_id=''), dict(source_root=1)])
def test_resnet_bad_config(change: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(recipe(**change))


@pytest.mark.parametrize('field', ['source_root', 'source_run_id', 'source_run_sha256'])
@pytest.mark.parametrize('method', ['arx-pairs-src-v1', 'card-m-pairs-src-v1'])
def test_old_methods_reject_non_none_sources(field: str, method: str) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    value: dict[str, Any] = dict(method=method, namespace=method, ciphers=['LEA'])
    value[field] = '0'*64
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(value)
    value[field] = None
    assert field not in parse(value).to_dict()


def test_formal_recipe_exact_pins() -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    value = json.loads(Path('configs/lea-resnet-r10-matched.json').read_text())
    selected = parse(value)
    assert selected.modes == ('resnet',)
    assert value == recipe(train=9000000, dev=1000000, test=262144, epochs=10, batch=5000,
        eval_batch=4096, device='cuda:0', lr=.001, wall_seconds=28800, cpu_seconds=57600,
        rss_bytes=8589934592, output_bytes=2147483648, cuda_bytes=21474836480,
        source_root=r'G:\lxy\shared-m-cipher-nd-runs\20261206-card-m-lea-r10-10m-01',
        source_run_id='card-m-pairs-src-v1-lea-r10-10m-20261206-01',
        source_run_sha256='571941c7b09a09801f0d5f9d9a5536b0228ede99bf87e7fc35d79c39aebedfca')


def artificial_npz(rows: int, split: str, /, **changes: Any) -> bytes:
    import io

    import numpy as np
    from cipher_lab_plugins.arx_pairs.config import CARD_METHOD
    ciphertext = np.arange(rows*32, dtype=np.uint8).reshape(rows, 2, 16)
    values: dict[str, Any] = dict(ciphertext=ciphertext, labels=np.array([0, 1]*(rows//2),
        dtype=np.uint8).reshape(rows, 1), method=CARD_METHOD, task='LEA', split=split,
        word_bits=32, rounds=10)
    values.update(changes)
    stream = io.BytesIO()
    np.savez(stream, **values)
    return stream.getvalue()


def source_fixture(tmp_path: Path, **changes: Any) -> tuple[Any, dict[str, bytes]]:
    from cipher_lab_plugins.arx_pairs.config import CARD_METHOD, parse

    from cipher_lab.artifacts import RunStore, read_saved
    root, run_id = tmp_path / 'source', 'artificial-source'
    source_recipe = recipe(**changes)
    source_recipe.update(method=CARD_METHOD, namespace=CARD_METHOD)
    for k in ('source_root', 'source_run_id', 'source_run_sha256'):
        source_recipe.pop(k)
    config = parse(source_recipe)
    store = RunStore.claim(root, run_id, output_bytes=10000000, needs_models=True,
        model_slots=('LEA-card-best',), source_supplier=lambda: {'fake/source.py': '0'*64})
    panels = {s: artificial_npz(getattr(config, s), s) for s in ('train', 'dev', 'test')}
    for split, raw in panels.items():
        store.write_dataset('LEA-'+split, raw)
    model_ref = store.write_model('LEA-card-best', b'OPAQUE fake old model MUST NOT decode')
    from hashlib import sha256
    scores = dict(accuracy=.5912513732910156, bce=.6656335134088269,
                  tpr=.6, tnr=.58, wilson=[.58, .60])
    curves: list[dict[str, Any]] = [dict(epoch=e, dev=dict(accuracy=.592355, bce=.6647614672095626),
                   train=dict(completed=2, unknown_losses=0, loss_sum=1.4))
              for e in range(1, config.epochs+1)]
    summary = dict(method=CARD_METHOD, fits=[dict(id='LEA-card-best', curves=curves,
        best_epoch=1, best_bce=curves[0]['dev']['bce'], ref=model_ref,
        sha256=sha256(b'OPAQUE fake old model MUST NOT decode').hexdigest())],
        test={'LEA': scores})
    store.finalize(dict(status='SUCCEEDED', recipe=config.to_dict(), summary=summary, counts={}))
    saved = read_saved(root, run_id)
    selected = parse(recipe(source_root=str(root), source_run_id=run_id,
                            source_run_sha256=saved['run_sha256'], **changes))
    return selected, panels


def test_saved_binding_streams_once_split_reads_only_registered(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import saved as module
    config, panels = source_fixture(tmp_path)
    original_saved, original_binary = getattr(module, 'read_saved'), getattr(module, 'read_binary')
    calls: list[str] = []

    def read_saved(*a: Any, **kw: Any) -> Any:
        calls.append('saved')
        return original_saved(*a, **kw)

    def read_binary(*a: Any, **kw: Any) -> bytes:
        calls.append(a[2])
        return cast(bytes, original_binary(*a, **kw))

    monkeypatch.setattr(module, 'read_saved', read_saved)
    monkeypatch.setattr(module, 'read_binary', read_binary)
    reader = module.SavedPanels.bind(config, tmp_path/'new', 'new')
    assert calls == ['saved']
    detached = reader.reuse
    detached['baseline']['test']['accuracy'] = 0
    assert reader.reuse['baseline']['test']['accuracy'] == .5912513732910156
    for split in ('train', 'dev', 'test'):
        raw, ciphertext, labels, digest = reader.panel(split)
        from hashlib import sha256
        assert raw == panels[split] and digest == sha256(raw).hexdigest()
        assert ciphertext.shape == (getattr(config, split), 2, 16)
        assert ciphertext.dtype == labels.dtype == 'uint8'
    assert calls == ['saved'] + ['dataset/LEA-'+s+'.npz' for s in ('train', 'dev', 'test')]
    with pytest.raises(ValueError, match='INVALID_SPLIT'):
        reader.panel('MODEL')
    with pytest.raises(ValueError, match='SOURCE_DESTINATION_ALIAS'):
        module.SavedPanels.bind(config, Path(config.source_root), 'new')


def mock_reparse_marker(monkeypatch: pytest.MonkeyPatch, marker: Path) -> None:
    """Artificial Windows junction attributes, never create a real filesystem link."""
    import stat
    from types import SimpleNamespace

    original = Path.lstat

    def lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == marker:
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o755,
                                   st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'lstat', lstat)


@pytest.mark.parametrize('marked', ['source_parent', 'source', 'destination_parent',
    'destination', 'data', 'run', 'run_json', 'dataset', 'train', 'dev', 'test',
    'models', 'model_run', 'model', 'extra_payload_parent', 'extra_payload'])
def test_reparse_startup_rejects_before_source_reader_and_destination_claim(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marked: str) -> None:
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved as module

    from cipher_lab.artifacts import RunStore
    config, _ = source_fixture(tmp_path/'source-parent')
    root = Path(config.source_root)
    data = root/'data'/config.source_run_id
    models = root/'models'/config.source_run_id
    destination = tmp_path/'destination-parent'/'destination'
    destination.mkdir(parents=True)
    # read_saved streams every registered artifact, not just the four expected ones.
    record_path = data/'run.json'
    record = json.loads(record_path.read_bytes())
    extra = data/'payload'/'extra.json'
    extra.parent.mkdir()
    extra.write_bytes(b'{}')
    from hashlib import sha256
    record['artifacts']['payload/extra.json'] = dict(
        kind='payload', sha256=sha256(b'{}').hexdigest(), bytes=2)
    record_path.write_text(json.dumps(record))
    from dataclasses import replace
    config = replace(config, source_run_sha256=sha256(record_path.read_bytes()).hexdigest())
    config_path = tmp_path/'config.json'
    config_path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                                      if k not in ('tasks', 'modes')}))
    markers = dict(source_parent=root.parent, source=root,
        destination_parent=destination.parent, destination=destination,
        data=root/'data', run=data, run_json=record_path, dataset=data/'dataset',
        train=data/'dataset'/'LEA-train.npz', dev=data/'dataset'/'LEA-dev.npz',
        test=data/'dataset'/'LEA-test.npz', models=root/'models', model_run=models,
        model=models/'LEA-card-best.pt', extra_payload_parent=extra.parent, extra_payload=extra)
    calls: list[str] = []

    def forbidden_read(*a: Any, **kw: Any) -> Any:
        calls.append('read_saved')
        raise AssertionError('must reject reparse before source hashing')

    def forbidden_claim(*a: Any, **kw: Any) -> Any:
        calls.append('claim')
        raise AssertionError('must reject reparse before destination claim')

    monkeypatch.setattr(module, 'read_saved', forbidden_read)
    monkeypatch.setattr(RunStore, 'claim', forbidden_claim)
    mock_reparse_marker(monkeypatch, markers[marked])
    with pytest.raises(ValueError, match='UNSAFE_PATH'):
        module.SavedPanels.bind(config, destination, METHOD+'-new')
    assert not calls
    assert app.main(['run', '--config', str(config_path), '--root', str(destination),
                     '--id', METHOD+'-new']) == 4
    assert not calls and not (destination/'data').exists()


@pytest.mark.parametrize('split', ['train', 'dev', 'test'])
@pytest.mark.parametrize('marked', ['source_parent', 'source', 'data', 'run', 'run_json',
                                     'dataset', 'panel'])
def test_reparse_added_after_bind_rejected_before_split_read_binary(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: str, marked: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved as module
    config, _ = source_fixture(tmp_path)
    reader = module.SavedPanels.bind(config, tmp_path/'destination', 'new')
    root = Path(config.source_root)
    data = root/'data'/config.source_run_id
    markers = dict(source_parent=root.parent, source=root, data=root/'data', run=data,
        run_json=data/'run.json', dataset=data/'dataset', panel=data/'dataset'/f'LEA-{split}.npz')
    calls: list[str] = []

    def forbidden(*a: Any, **kw: Any) -> Any:
        calls.append('read_binary')
        raise AssertionError('must reject reparse before split binary read')

    monkeypatch.setattr(module, 'read_binary', forbidden)
    mock_reparse_marker(monkeypatch, markers[marked])
    with pytest.raises(ValueError, match='UNSAFE_PATH'):
        reader.panel(split)
    assert not calls


@pytest.mark.parametrize('bad', ['sha', 'status', 'method', 'rounds', 'difference', 'task',
    'sizes', 'batch', 'epochs', 'init_seed', 'sample_seed', 'shuffle_seed', 'eval_batch', 'lr',
    'modes', 'panel', 'selected', 'model', 'curves', 'baseline', 'best_tie'])
def test_source_bad_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved as module
    config, _ = source_fixture(tmp_path)
    original = getattr(module, 'read_saved')

    def corrupt(*a: Any, **kw: Any) -> Any:
        import copy
        value: Any = copy.deepcopy(original(*a, **kw))
        recipe, summary = value['recipe'], value['summary']
        if bad == 'sha':
            value['run_sha256'] = 'f'*64
        elif bad == 'status':
            value['status'] = 'RUNNING'
        elif bad == 'method':
            recipe['method'] = METHOD
        elif bad in ('rounds', 'difference', 'task'):
            key = {'rounds': 'rounds', 'difference': 'difference', 'task': 'cipher'}[bad]
            recipe['tasks'][0][key] = {'rounds': 11, 'difference': [0]*4, 'task': 'LED'}[bad]
        elif bad in ('batch', 'epochs', 'init_seed', 'sample_seed', 'shuffle_seed',
                     'eval_batch', 'lr', 'sizes'):
            key = 'train' if bad == 'sizes' else bad
            recipe[key] += 2
        elif bad == 'modes':
            recipe['modes'] = ['resnet']
        elif bad == 'panel':
            del value['artifacts']['dataset/LEA-test.npz']
        elif bad == 'selected':
            summary['fits'][0]['best_bce'] = .1
        elif bad == 'model':
            summary['fits'][0]['sha256'] = 'f'*64
        elif bad == 'curves':
            summary['fits'][0]['curves'][1]['epoch'] = 1
        elif bad == 'baseline':
            summary['test']['LEA']['accuracy'] = float('nan')
        elif bad == 'best_tie':
            summary['fits'][0]['best_epoch'] = 2
        return value

    monkeypatch.setattr(module, 'read_saved', corrupt)
    with pytest.raises(ValueError):
        module.SavedPanels.bind(config, tmp_path/'new', 'new')


@pytest.mark.parametrize('bad', ['object', 'fortran', 'shape', 'dtype', 'extra', 'duplicate',
    'compressed', 'astronomical', 'payload', 'scalar_shape', 'unicode_size', 'integer_dtype'])
def test_npz_headers_rejected_before_numpy_load(
        monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    import io
    import zipfile

    import numpy as np
    from cipher_lab_plugins.arx_pairs.saved import decode_panel
    raw = artificial_npz(4, 'train')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    header = None
    target = 'ciphertext.npy'
    if bad in ('object', 'fortran', 'shape', 'dtype', 'astronomical'):
        header = dict(descr='|u1', fortran_order=False, shape=(4, 2, 16))
        if bad == 'object':
            header['descr'] = '|O'
        if bad == 'fortran':
            header['fortran_order'] = True
        if bad == 'shape':
            header['shape'] = (4, 16, 2)
        if bad == 'dtype':
            header['descr'] = '<f8'
        if bad == 'astronomical':
            header['shape'] = (2**60, 2, 16)
    elif bad == 'payload':
        parts[target] = parts[target][:-1]
    elif bad in ('scalar_shape', 'unicode_size', 'integer_dtype'):
        target = 'method.npy' if bad != 'integer_dtype' else 'rounds.npy'
        header = dict(descr='<U19', fortran_order=False, shape=())
        if bad == 'scalar_shape':
            header['shape'] = (1,)
        elif bad == 'unicode_size':
            header['descr'] = '<U1000000000000000000'
        else:
            header['descr'] = '<f8'
    if header is not None:
        stream = io.BytesIO()
        np.lib.format.write_array_header_1_0(stream, header)
        parts[target] = stream.getvalue() + bytes(128)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=(zipfile.ZIP_DEFLATED if bad == 'compressed'
                                                else zipfile.ZIP_STORED)) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
        if bad == 'extra':
            archive.writestr('secret.npy', b'no')
        if bad == 'duplicate':
            with pytest.warns(UserWarning):
                archive.writestr('labels.npy', parts['labels.npy'])

    load_calls: list[bool] = []

    def forbidden(*a: Any, **kw: Any) -> Any:
        load_calls.append(True)
        raise AssertionError('np.load before header rejection')

    monkeypatch.setattr(np, 'load', forbidden)
    with pytest.raises(ValueError, match='INVALID_PANEL'):
        decode_panel(stream.getvalue(), 4, 'train')
    assert not load_calls, 'malformed header must be rejected BEFORE np.load'


@pytest.mark.parametrize('changes', [dict(method='wrong'), dict(task='SPECK'), dict(split='test'),
    dict(word_bits=16), dict(rounds=11), dict(labels=[[0], [0], [0], [0]])])
def test_panel_metadata_and_balance(changes: dict[str, Any]) -> None:
    import numpy as np
    from cipher_lab_plugins.arx_pairs.saved import decode_panel
    if 'labels' in changes:
        changes['labels'] = np.array(changes['labels'], dtype=np.uint8)
    with pytest.raises(ValueError, match='INVALID_PANEL'):
        decode_panel(artificial_npz(4, 'train', **changes), 4, 'train')


@pytest.fixture
def fake_resnet(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from types import SimpleNamespace

    import numpy as np
    import torch
    from cipher_lab_plugins.arx_pairs import training as tr
    events: dict[str, Any] = dict(models=[], loads=0, steps=0, hot=False, metadata=[], shapes=[])

    class Fake(torch.nn.Module):
        def __init__(self, *, block_words: int) -> None:
            super().__init__()
            assert block_words == 4
            self.weight = torch.nn.Parameter(torch.zeros(85153))
            for i in range(8):
                self.register_buffer(f'mean{i}', torch.zeros(1))
                self.register_buffer(f'var{i}', torch.ones(1))
                self.register_buffer(f'count{i}', torch.tensor(0, dtype=torch.int64))
            events['models'].append(self)

        def forward(self, x: Any) -> Any:
            assert x.shape[1:] == (1, 2, 128) and x.dtype == torch.float32
            expected = np.unpackbits(np.arange(128, dtype=np.uint8).reshape(4, 2, 16),
                                     axis=-1, bitorder='big')
            assert all(any(np.array_equal(row.numpy().reshape(2, 128), e) for e in expected)
                       for row in x)
            events['shapes'].append(tuple(x.shape))
            return torch.zeros((len(x), 1))

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign
            events['loads'] += 1
            result = super().load_state_dict(state, strict=strict, assign=assign)
            buffers = dict(self.named_buffers())
            assert buffers['count0'].item() == 2  # Original best epoch1, not latest epoch2.
            assert buffers['mean0'].item() == 2
            return result

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('cipher/private/card/sampling forbidden')

    def step(model: Any, x: Any, y: Any, task: Any, optimizer: Any, meter: Any,
             **kw: Any) -> float:
        assert task.rounds == 10 and task.difference[-1] == 2147483652
        assert not kw.get('forward')
        events['hot'] = True
        try:
            model(x)  # Explicit fake, no real layers/NN numerics.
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
    def initialize(factory: Any, seed: int) -> Any:
        assert seed == 26120611
        return factory()

    monkeypatch.setattr(tr, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'make_optimizer', lambda model, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'encode', checkpoint)
    return events


def fake_meter(policy: Any = None) -> Any:
    from datetime import UTC, datetime

    from cipher_lab.config import Policy
    from cipher_lab.execution import Clocks
    policy = policy or Policy(2, 60., 60., '2099-01-01T00:00:00Z', 0, 0, 10000000,
                              10000000, 1000, 1000)
    return Meter(policy, Clocks(lambda: 0., lambda: 0.,
        lambda: datetime(2026, 1, 1, tzinfo=UTC)), lambda: 1)


def test_full_cli_real_store_meter_zero_cipher_no_entropy_late_test(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_resnet: dict[str, Any]) -> None:
    import builtins
    from hashlib import sha256

    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved as panels_module
    from cipher_lab_plugins.innovation1 import resources

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    config, panels = source_fixture(tmp_path)
    root, run_id = tmp_path/'new', METHOD+'-artificial'
    before = {str(p): sha256(p.read_bytes()).hexdigest()
              for p in Path(config.source_root).rglob('*') if p.is_file()}
    e = fake_resnet
    opened: list[str] = []
    domains: list[list[int]] = []
    import numpy as np
    original_seed = np.random.SeedSequence

    def seed(entropy: list[int]) -> Any:
        domains.append(list(entropy))
        return original_seed(entropy)

    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    original = panels_module.SavedPanels.panel

    def panel(reader: Any, split: str) -> Any:
        assert not e['hot']
        opened.append(split)
        if split == 'test':
            assert e['loads'] == 1 and e['steps'] == 4
            assert all(not m.training and not m.weight.requires_grad for m in e['models'])
        return original(reader, split)

    monkeypatch.setattr(panels_module.SavedPanels, 'panel', panel)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: fake_meter(policy))
    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1)
    original_import = builtins.__import__

    def guarded(name: str, *a: Any, **kw: Any) -> Any:
        if name == 'secrets' or name.startswith('cipher_lab.ciphers'):
            raise AssertionError('resnet must not import cipher/private provider')
        return original_import(name, *a, **kw)

    config_path = tmp_path/'config.json'
    config_path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                                      if k not in ('tasks', 'modes')}))
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 str(config_path), '--root', str(root), '--id', run_id]) == 0
    value: Any = read_saved(root, run_id)
    assert value['status'] == 'SUCCEEDED' and opened == ['train', 'dev', 'test']
    assert domains == [[26120631, 0, 1], [26120631, 0, 2]]  # Card-M LEA0, no sampling.
    assert value['policy']['real_blocks'] == value['counts']['completed_real_blocks'] == 0
    assert value['counts']['attempted_real_blocks'] == 0
    assert value['counts']['completed_optimizer_updates'] == 4
    assert value['counts']['completed_forward_rows'] == 14
    assert value['summary']['fits'][0]['best_epoch'] == 1 and e['loads'] == 1
    graph = value['summary']['models']['LEA-resnet-best']
    assert graph['parameter_count'] == 85153 and graph['input_channels'] == 8
    assert graph['architecture'] == 'author-resnet-connected-lea-v1'
    assert value['summary']['reuse']['baseline']['test']['accuracy'] == .5912513732910156
    assert e['metadata'][0]['panels'] == {s: sha256(panels[s]).hexdigest()
                                        for s in ('train', 'dev')}
    assert e['metadata'][0]['model'] == graph['sha256']
    assert e['metadata'][0]['encoding'] == 'uint8-single-pair-raw-MSB0-v1'
    for split, raw in panels.items():
        assert (root/'data'/run_id/'dataset'/('LEA-'+split+'.npz')).read_bytes() == raw
    assert before == {str(p): sha256(p.read_bytes()).hexdigest()
                      for p in Path(config.source_root).rglob('*') if p.is_file()}
    assert set(p.name for p in (root/'result'/run_id).iterdir()) == {
        'report.md', 'index.html', 'source.json'}
    old = app._source()
    new = app._source(saved_panels=True)
    assert set(new) == set(old) | {'cipher_lab_plugins/arx_pairs/saved.py'}
    assert all(new[k] == v for k, v in old.items())


@pytest.mark.parametrize('bad', ['identity', 'shape', 'dtype', 'nan', 'missing', 'extra'])
def test_resnet_strict_reload_failure_never_reads_test(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_resnet: dict[str, Any],
        bad: str) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.arx_pairs.saved import SavedPanels

    from cipher_lab.artifacts import RunStore
    config, _ = source_fixture(tmp_path)
    panels = SavedPanels.bind(config, tmp_path/'new', 'new')
    store = RunStore.claim(tmp_path/'new', 'new', output_bytes=10000000, needs_models=True,
        model_slots=('LEA-resnet-best',), source_supplier=lambda: {'fake/source.py': '0'*64})
    original_encode = getattr(tr, 'encode')
    original_panel = SavedPanels.panel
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
    monkeypatch.setattr(SavedPanels, 'panel', panel)
    result = tr.run(config, store, fake_meter(), device='cpu', saved_panels=panels)
    assert result['status'] == 'FAILED' and not result['summary']['test']
    assert reads == ['train', 'dev'] and fake_resnet['loads'] == 0


@pytest.mark.parametrize('failure', ['stop', 'cancel', 'step'])
def test_resnet_abort_never_opens_test(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_resnet: dict[str, Any],
        failure: str) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.arx_pairs.saved import SavedPanels

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Stopped
    config, _ = source_fixture(tmp_path)
    panels = SavedPanels.bind(config, tmp_path/'new', 'new')
    store = RunStore.claim(tmp_path/'new', 'new', output_bytes=10000000, needs_models=True,
        model_slots=('LEA-resnet-best',), source_supplier=lambda: {'fake/source.py': '0'*64})
    original = getattr(tr, 'train_step')

    def fail(*a: Any, **kw: Any) -> Any:
        original(*a, **kw)
        if failure == 'stop':
            raise Stopped('WALL_LIMIT')
        if failure == 'cancel':
            raise KeyboardInterrupt
        raise ValueError('PRIVATE')

    reads: list[str] = []
    original_panel = SavedPanels.panel

    def panel(reader: Any, split: str) -> Any:
        reads.append(split)
        return original_panel(reader, split)

    monkeypatch.setattr(tr, 'train_step', fail)
    monkeypatch.setattr(SavedPanels, 'panel', panel)
    result = tr.run(config, store, fake_meter(), device='cpu', saved_panels=panels)
    assert result['status'] == ('FAILED' if failure == 'step' else 'STOPPED')
    assert result['counts']['completed_optimizer_updates'] == 1
    assert result['summary']['fits'][0]['curves'][0]['train']['unknown_losses'] == 1
    assert not result['summary']['test'] and reads == ['train', 'dev']
    assert 'PRIVATE' not in json.dumps(result)


def test_saved_split_rechecks_registered_bytes(tmp_path: Path) -> None:
    from cipher_lab_plugins.arx_pairs.saved import SavedPanels

    from cipher_lab.artifacts import ArtifactError
    config, _ = source_fixture(tmp_path)
    panels = SavedPanels.bind(config, tmp_path/'new', 'new')
    path = Path(config.source_root)/'data'/config.source_run_id/'dataset'/'LEA-train.npz'
    raw = path.read_bytes()
    path.write_bytes(raw[:-1]+bytes([raw[-1] ^ 1]))  # Artificial owned source corruption only.
    with pytest.raises(ArtifactError, match='HASH_MISMATCH'):
        panels.panel('train')


def test_actual_resnet_constructor_state_only_mutable_24_bn_buffers() -> None:
    import torch
    from cipher_lab_plugins.innovation1.checkpoint import encode
    from cipher_lab_plugins.innovation1.single_train.weights import decode_state

    from cipher_lab.models.dedicated.speck_resnet import WordResNet
    model = WordResNet(block_words=4)  # Permitted CPU constructor only, NEVER forward/update.
    assert sum(p.numel() for p in model.parameters()) == 85153
    buffers = dict(model.named_buffers())
    assert len(buffers) == 24
    template = {k: torch.empty(v.shape, dtype=v.dtype, device='meta')
                for k, v in model.state_dict().items()}
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for k in buffers:
        state[k] += 2
    restored = decode_state(encode({'fake': True}, state), lambda: {'fake': True}, template, ())
    model.load_state_dict(restored, strict=True)
    assert all(torch.equal(dict(model.named_buffers())[k], state[k]) for k in buffers)


@pytest.mark.parametrize('scores', [False, True])
def test_pure_report_saved_curves_identity_unknown_not_fake_zero(
        monkeypatch: pytest.MonkeyPatch, scores: bool) -> None:
    import builtins
    import copy

    from cipher_lab_plugins.innovation1.report import render_lea_resnet_pairs
    saved = dict(run_id='fake', run_ref='data/fake/run.json', run_sha256='0'*64,
        status='SUCCEEDED' if scores else 'FAILED', recipe={}, counts={}, source={}, artifacts={},
        summary=dict(models={'LEA-resnet-best': dict(parameter_count=85153, sha256='1'*64)},
            fits=[dict(id='LEA-resnet-best', curves=[dict(epoch=1, dev=dict(bce=.67))])],
            reuse=dict(source_run_id='source', source_run_sha256='2'*64,
                       baseline=dict(test=dict(accuracy=.5912513732910156, bce=.6656))),
            test={'LEA': dict(accuracy=.6, bce=.67)} if scores else {}))
    before = copy.deepcopy(saved)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('pure report: no imports or I/O')

    monkeypatch.setattr(builtins, 'open', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    monkeypatch.setattr(builtins, '__import__', forbidden)
    files = render_lea_resnet_pairs(saved)
    assert saved == before and set(files) == {'report.md', 'index.html', 'source.json'}
    md, page = files['report.md'].decode(), files['index.html'].decode()
    assert '59.1251373291%' in md and '85153' in md and 'previously observed' in md
    assert 'not blind' in md and 'UNKNOWN' in md and '8×32' in page
    assert 'saved DEV and TRAIN online BCE' in page and 'saved TEST comparison' in page
    assert ('|ResNet|UNKNOWN|UNKNOWN|' in md) != scores
