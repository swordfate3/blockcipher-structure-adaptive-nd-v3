"""Task3 engineering only: artificial tensors/oracles, real storage and accounting."""
from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter


def tiny(**changes: Any) -> Any:
    from cipher_lab_plugins.arx_pairs.config import parse
    return parse(dict(dict(train=4, dev=2, test=2, epochs=2, batch=2, eval_batch=2,
                           device='cpu'), **changes))


def meter() -> Meter:
    return Meter(Policy(2, 60., 60., '2099-01-01T00:00:00Z', 1000, 0, 10000000,
                        10000000, 1000, 1000),
                 Clocks(lambda: 0., lambda: 0.,
                        lambda: datetime(2026, 1, 1, tzinfo=UTC)), lambda: 1)


def test_config_and_complete_static_recipe() -> None:
    from cipher_lab_plugins.arx_pairs.config import TASKS, Config, parse
    config = Config()
    assert parse(json.loads(Path('configs/arx-pairs.json').read_text())) == config
    assert (config.train, config.dev, config.test, config.epochs, config.batch,
            config.eval_batch) == (1048576, 131072, 262144, 10, 2048, 4096)
    assert (config.init_seed, config.sample_seed, config.shuffle_seed) == (
        26120411, 26120421, 26120431)
    assert config.method == config.namespace == 'arx-pairs-src-v1'
    assert [t.rounds for t in TASKS] == [7, 10, 25]
    assert TASKS[2].difference == (0x8000, 0x4000, 0, 0)
    assert tiny().device == 'cpu'


@pytest.mark.parametrize('change', [dict(train=3), dict(dev=0), dict(test=True),
    dict(train=6, batch=4), dict(epochs=0), dict(device='mps'), dict(wall_seconds=float('inf')),
    dict(unknown=2), dict(method='old'), dict(cuda_bytes=0), dict(lr=-1), dict(init_seed=-1)])
def test_invalid_config(change: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    with pytest.raises(ValueError):
        parse(change)


@pytest.fixture
def fake_science(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from cipher_lab_plugins.arx_pairs import training as tr
    events: dict[str, Any] = dict(models=[], optimizers=[], samples=[], encodes=[], orders={},
                                 steps=0, fail=None, loads=0, hot=False, sources=0, rates={},
                                 metadata=[])

    class Fake(torch.nn.Module):
        fixed_state_names = frozenset({'fixed'})

        def __init__(self, wiring: Any) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.]))
            self.register_buffer('fixed', torch.tensor([wiring.w], dtype=torch.int64))
            self.wiring = wiring
            self.index = len(events['models'])
            events['models'].append(self)

        def forward(self, x: Any) -> Any:
            assert x.dtype == torch.float32 and x.device.type == 'cpu'
            return torch.zeros((len(x), 1), dtype=torch.float32)

        def load_state_dict(self, state_dict: Any, strict: bool = True,
                            assign: bool = False) -> Any:
            assert strict and not assign
            events['loads'] += 1
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def optimizer(model: Any, lr: float) -> Any:
        from types import SimpleNamespace
        value = SimpleNamespace(param_groups=[{'lr': lr}])
        events['optimizers'].append(value)
        return value

    original_sample, original_encode = getattr(tr, 'sample_pairs'), getattr(tr, 'encode_pairs')
    original_checkpoint = getattr(tr, 'encode')

    def checkpoint(metadata: Any, state: Any) -> bytes:
        events['metadata'].append(copy.deepcopy(metadata))
        return cast(bytes, original_checkpoint(metadata, state))

    def sample(rows: int, *args: Any, **kw: Any) -> Any:
        events['samples'].append((rows, len(events['models']), events['loads']))
        return original_sample(rows, *args, **kw)

    def encode(*args: Any, **kw: Any) -> Any:
        events['encodes'].append(1)
        return original_encode(*args, **kw)

    def step(model: Any, x: Any, y: Any, task: Any, opt: Any, m: Meter, **kw: Any) -> float:
        events['hot'] = True
        try:
            assert x.dtype == y.dtype == torch.float32
            assert kw['device'] == 'cpu'
            events['orders'].setdefault(model.index, []).append(x.numpy().tobytes())
            events['rates'].setdefault(model.index, []).append(opt.param_groups[0]['lr'])
            m.reserve('optimizer_updates', 1)
            m.reserve('forward_rows', len(x))
            m.complete('forward_rows', len(x))
            m.complete('optimizer_updates', 1)
            events['steps'] += 1
            if events['fail'] == events['steps']:
                raise ValueError('PRIVATE failure detail must not escape')
            return .7
        finally:
            events['hot'] = False

    monkeypatch.setattr(tr, 'ArxNet', Fake)
    monkeypatch.setattr(tr, 'initialized_network', lambda factory, seed: factory())
    monkeypatch.setattr(tr, 'make_optimizer', optimizer)
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'sample_pairs', sample)
    monkeypatch.setattr(tr, 'encode_pairs', encode)
    monkeypatch.setattr(tr, 'encode', checkpoint)
    # No cipher execution: copy artificial public plaintext words only.
    events['oracles'] = {name: (lambda state, key, rounds: state.copy())
                         for name in ('SPECK', 'LEA', 'CHAM')}
    events['private'] = lambda n: bytes(n)
    return events


def claim(tmp_path: Path, events: dict[str, Any]) -> RunStore:
    def source() -> dict[str, str]:
        assert not events['hot'], 'source inspection in hot path'
        events['sources'] += 1
        return {'artificial/source.py': '0' * 64}
    return RunStore.claim(tmp_path, 'artificial', output_bytes=10000000, needs_models=True,
                          model_slots=tuple(f'{t}-{m}-best' for t in ('SPECK', 'LEA', 'CHAM')
                                            for m in ('generic', 'wired')),
                          source_supplier=source)


def test_assembly_shared_panels_orders_independence_late_test(
        tmp_path: Path, fake_science: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr
    e = fake_science
    store = claim(tmp_path, e)
    for method in ('write_snapshot', 'write_dataset', 'write_model', 'read_model', 'finalize'):
        original = getattr(store, method)

        def checked(*a: Any, _original: Any = original, **k: Any) -> Any:
            assert not e['hot'], 'store I/O in hot path'
            return _original(*a, **k)
        monkeypatch.setattr(store, method, checked)
    result = tr.run(tiny(), store, meter(), device='cpu', oracles=e['oracles'],
                    private_bytes=e['private'])
    assert result['status'] == 'SUCCEEDED'
    assert len(e['models']) == len(e['optimizers']) == e['loads'] == 6
    assert len({id(v) for v in e['models']}) == len({id(v) for v in e['optimizers']}) == 6
    assert len(e['samples']) == len(e['encodes']) == 9
    assert all(models == loads == 6 for _, models, loads in e['samples'][6:])
    assert all(not model.training and not model.weight.requires_grad for model in e['models'])
    for i in (0, 2, 4):
        assert e['orders'][i] == e['orders'][i + 1]
        assert e['models'][i].wiring.mode != e['models'][i+1].wiring.mode
    assert all(f['best_epoch'] == 1 for f in result['summary']['fits'])
    from dataclasses import asdict

    from cipher_lab_plugins.arx_pairs.config import TASKS
    assert [v['task'] for v in e['metadata']] == [asdict(t) for t in TASKS for _ in range(2)]
    assert all(set(v) == {'method', 'task', 'mode', 'wiring', 'encoding', 'config', 'panels',
                         'source', 'epoch', 'bce'} for v in e['metadata'])
    assert result['counts']['completed_optimizer_updates'] == 24
    saved = read_saved(tmp_path, 'artificial')
    assert len([k for k in cast(dict[str, Any], saved['artifacts'])
                if k.startswith('dataset/')]) == 9
    assert not (tmp_path / 'data/artificial/events.jsonl').exists()


def test_exact_update_cosine_schedule_endpoints(
        tmp_path: Path, fake_science: dict[str, Any]) -> None:
    import math

    from cipher_lab_plugins.arx_pairs import training as tr
    e = fake_science
    result = tr.run(tiny(), claim(tmp_path, e), meter(), device='cpu',
                    oracles=e['oracles'], private_bytes=e['private'])
    assert result['status'] == 'SUCCEEDED'
    expected = [.001 * (.1 + .45 * (1 + math.cos(math.pi * u / 3))) for u in range(4)]
    assert expected[0] == .001 and expected[-1] == .0001
    assert len(e['rates']) == 6
    assert all(values == expected for values in e['rates'].values())


def test_one_update_recipe_rejected() -> None:
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        tiny(epochs=1, batch=4)


def test_post_update_failure_preserves_fact_and_blocks_test(
        tmp_path: Path, fake_science: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr
    e = fake_science
    e['fail'] = 1
    result = tr.run(tiny(), claim(tmp_path, e), meter(), device='cpu',
                    oracles=e['oracles'], private_bytes=e['private'])
    assert result['status'] == 'FAILED'
    assert result['counts']['completed_optimizer_updates'] == 1
    assert result['summary']['fits'][0]['curves'][0]['train']['unknown_losses'] == 1
    assert not result['summary']['test']
    assert len(e['samples']) == 2
    assert 'PRIVATE' not in json.dumps(result)


def test_source_supplier_failure_saves_completed_update_and_blocks_test(
        tmp_path: Path, fake_science: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr

    from cipher_lab.artifacts import ArtifactError

    e = fake_science
    store = claim(tmp_path, e)

    def source() -> dict[str, str]:
        if e['steps'] >= 1:
            raise ArtifactError('SOURCE_UNAVAILABLE')
        return {'artificial/source.py': '0' * 64}

    monkeypatch.setattr(store, '_source_supplier', source)
    result = tr.run(tiny(batch=4), store, meter(), device='cpu',
                    oracles=e['oracles'], private_bytes=e['private'])
    saved = read_saved(tmp_path, 'artificial')
    assert result['status'] == saved['status'] == 'FAILED'
    assert result['counts']['completed_optimizer_updates'] == 1
    assert cast(dict[str, Any], saved['counts'])['completed_optimizer_updates'] == 1
    assert not result['summary']['test']
    assert len(e['samples']) == 2 and e['steps'] == 1


def test_non_fp32_default_rejected_before_sampling_without_global_mutation(
        tmp_path: Path, fake_science: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr

    e = fake_science
    original_dtype = torch.get_default_dtype()

    def forbidden(*args: Any, **kw: Any) -> Any:
        raise AssertionError('must not change global dtype')

    with monkeypatch.context() as patch:
        patch.setattr(torch, 'get_default_dtype', lambda: torch.float64)
        patch.setattr(torch, 'set_default_dtype', forbidden)
        result = tr.run(tiny(), claim(tmp_path, e), meter(), device='cpu',
                        oracles=e['oracles'], private_bytes=e['private'])
    assert result['status'] == 'FAILED'
    assert not e['samples'] and not e['models']
    assert result['counts']['completed_optimizer_updates'] == 0
    assert torch.get_default_dtype() == original_dtype


def test_initialized_factory_has_explicit_cpu_context(
        tmp_path: Path, fake_science: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr

    e = fake_science
    entered: list[str] = []
    active: list[str] = []
    calls: list[int] = []

    class DeviceContext:
        def __init__(self, device: str) -> None:
            assert device == 'cpu'
            self.device = device

        def __enter__(self) -> None:
            entered.append(self.device)
            active.append(self.device)

        def __exit__(self, *args: object) -> None:
            assert active.pop() == self.device

    def initialize(factory: Any, seed: int) -> Any:
        calls.append(seed)
        assert active == ['cpu']
        factory()
        raise ValueError('artificial factory boundary stop')

    def factory(wiring: Any) -> Any:
        assert active == ['cpu']
        e['factory_cpu'] = True
        return object()

    monkeypatch.setattr(torch, 'device', DeviceContext)
    monkeypatch.setattr(tr, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'ArxNet', factory)
    result = tr.run(tiny(), claim(tmp_path, e), meter(), device='cpu',
                    oracles=e['oracles'], private_bytes=e['private'])
    assert result['status'] == 'FAILED'
    assert entered == ['cpu'] and not active and calls == [26120411]
    assert e.get('factory_cpu') is True
    assert len(e['samples']) == 2 and not e['models']


@pytest.mark.parametrize('corruption', ['identity', 'fixed'])
def test_existing_decoder_rejects_artificial_checkpoint(corruption: str) -> None:
    from cipher_lab_plugins.innovation1.checkpoint import encode
    from cipher_lab_plugins.innovation1.single_train.weights import decode_state
    state = {'weight': torch.tensor([0.]), 'fixed': torch.tensor([16])}
    identity = dict(method='arx-pairs-src-v1', task='CHAM', mode='wired')
    bad_state, bad_identity = copy.deepcopy(state), dict(identity)
    if corruption == 'identity':
        bad_identity['mode'] = 'generic'
    else:
        bad_state['fixed'][0] = 32
    with pytest.raises(ValueError, match='CHECKPOINT_INVALID'):
        decode_state(encode(bad_identity, bad_state), lambda: identity, state, {'fixed'})


def test_default_guards_still_closed() -> None:
    from cipher_lab.ciphers import cham
    from cipher_lab.models.arx import ArxNet
    with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
        cham.encrypt_word_rows(cast(Any, None), cast(Any, None), 25)
    with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
        ArxNet(cast(Any, None))
    with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
        torch.optim.Adam([])


def test_report_old_fixture_parity_and_new_disclosure() -> None:
    from hashlib import sha256

    from cipher_lab_plugins.innovation1.report import render_arx
    saved = dict(run_id='artificial', run_ref='data/artificial/run.json', run_sha256='0'*64,
                 status='FAILED', summary={}, recipe={}, counts={}, source={}, artifacts={})
    old = render_arx(saved)
    assert {k: sha256(v).hexdigest() for k, v in old.items()} == OLD_REPORT_SHA
    saved['recipe'] = dict(method='arx-pairs-src-v1')
    new = render_arx(saved)['report.md'].decode()
    assert 'UNKNOWN' in new and 'CHAM64/128-80' in new
    assert 'unflushed' in new and 'src' in new


@pytest.mark.parametrize('config_name', ['configs/arx-pairs.json',
                                         'configs/arx-pairs-speck-10m.json',
                                         'configs/card-m-lea.json',
                                         'configs/card-m-lea-r10-10m.json',
                                         'configs/card-m-lea-r11-10m.json',
                                         'configs/lea-resnet-r10-matched.json'])
def test_static_check_child_blocks_science_processes_and_writes(
        tmp_path: Path, config_name: str) -> None:
    import os
    import subprocess
    import sys

    child = r'''
import importlib.abc, os, pathlib, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in {'torch', 'numpy', 'subprocess', 'multiprocessing', 'secrets'}
            or fullname.startswith(('cipher_lab.ciphers', 'cipher_lab.execution',
                                    'cipher_lab.models', 'cipher_lab.data', 'cipher_lab.training.',
                                    'cipher_lab_plugins.innovation1'))
            or fullname in {'cipher_lab.training', 'cipher_lab_plugins.arx_pairs.training'}):
            raise AssertionError('FORBIDDEN_IMPORT')
sys.meta_path.insert(0, Guard())
def no_private(*args, **kwargs):
    raise AssertionError('FORBIDDEN_PRIVATE_ENTROPY')
os.urandom = no_private
def audit(event, args):
    if event == 'open':
        mode, flags = args[1:3]
        if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
            raise AssertionError('FORBIDDEN_WRITE')
    if event.startswith(('subprocess.', 'os.system', 'os.fork', 'os.exec', 'socket.')):
        raise AssertionError('FORBIDDEN_PROCESS')
sys.addaudithook(audit)
from cipher_lab.cli import main
raise SystemExit(main(['check', '--plugin', 'cipher_lab_plugins.arx_pairs.application',
                      '--config', sys.argv[1]]))
'''
    config_path = str(Path(config_name).absolute())
    result = subprocess.run([sys.executable, '-c', child, config_path],
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert 'STATIC_CONFIG_OK' in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('exit_code', [0, 3, 4])
def test_full_cli_real_store_meter_and_fake_dependencies(
        tmp_path: Path, fake_science: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
        exit_code: int) -> None:
    import secrets

    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.innovation1 import resources

    import cipher_lab.execution as execution
    from cipher_lab.ciphers import cham, lea, speck64
    from cipher_lab.cli import main

    e = fake_science
    if exit_code == 4:
        e['fail'] = 1
    if exit_code == 3:
        from cipher_lab_plugins.arx_pairs import training as tr

        from cipher_lab.execution import Stopped

        def stop(*args: Any, **kw: Any) -> Any:
            raise Stopped('WALL_LIMIT')
        monkeypatch.setattr(tr, 'train_step', stop)
    for name, module in (('SPECK', speck64), ('LEA', lea), ('CHAM', cham)):
        monkeypatch.setattr(module, 'encrypt_word_rows', e['oracles'][name])
    monkeypatch.setattr(secrets, 'token_bytes', e['private'])
    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1)
    monkeypatch.setattr(execution, 'Clocks', lambda: meter()._clocks)
    monkeypatch.setattr(app, '_source', lambda: {'artificial/source.py': '0'*64})
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(dict(train=4, dev=2, test=2, batch=2, eval_batch=2,
                                           epochs=2, device='cpu')))
    root = tmp_path / 'output'
    run_id = 'arx-pairs-src-v1-artificial'
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application',
                 '--config', str(config_path), '--root', str(root), '--id', run_id]) == exit_code
    saved = read_saved(root, run_id)
    assert saved['status'] == {0: 'SUCCEEDED', 3: 'STOPPED', 4: 'FAILED'}[exit_code]
    assert set(p.name for p in (root / 'result' / run_id).iterdir()) == {
        'report.md', 'index.html', 'source.json'}
    if exit_code == 0:
        assert len(e['samples']) == 9 and len(e['models']) == 6
    else:
        assert len(e['samples']) == 2


def test_batch_regions_have_no_store_source_or_hash_calls() -> None:
    import ast
    import inspect

    from cipher_lab_plugins.arx_pairs import training
    tree = ast.parse(inspect.getsource(training))
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'start']
    assert len(loops) == 2  # train and read-only evaluation
    for loop in loops:
        text = ast.unparse(loop)
        assert not any(word in text for word in (
            'store.', 'guard(', 'sha256', 'canonical', 'source_identity'))


@pytest.mark.parametrize('cancel', [False, True])
def test_stop_and_cancel_block_test(tmp_path: Path, fake_science: dict[str, Any],
                                    monkeypatch: pytest.MonkeyPatch, cancel: bool) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr

    from cipher_lab.execution import Stopped
    e = fake_science
    original = getattr(tr, 'train_step')

    def stop(*args: Any, **kw: Any) -> Any:
        original(*args, **kw)
        if cancel:
            raise KeyboardInterrupt
        raise Stopped('WALL_LIMIT')
    monkeypatch.setattr(tr, 'train_step', stop)
    result = tr.run(tiny(), claim(tmp_path, e), meter(), device='cpu',
                    oracles=e['oracles'], private_bytes=e['private'])
    assert result['status'] == 'STOPPED'
    assert result['summary']['reason'] == ('CANCELLED' if cancel else 'WALL_LIMIT')
    assert result['counts']['completed_optimizer_updates'] == 1
    assert len(e['samples']) == 2 and not result['summary']['test']


@pytest.mark.parametrize('ciphers', [None, ['SPECK']])
@pytest.mark.parametrize('corruption', ['identity', 'fixed'])
def test_assembly_registered_reload_rejects_before_test(
        tmp_path: Path, fake_science: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
        corruption: str, ciphers: list[str] | None) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1.checkpoint import encode

    e = fake_science
    original = getattr(tr, 'encode')

    def corrupt(metadata: Any, state: Any) -> bytes:
        if corruption == 'identity':
            return cast(bytes, original(dict(metadata, encoding='wrong'), state))
        changed = dict(state)
        changed['fixed'] = state['fixed'] + 1
        return encode(metadata, changed)
    monkeypatch.setattr(tr, 'encode', corrupt)
    config = tiny() if ciphers is None else tiny(ciphers=ciphers)
    result = tr.run(config, claim(tmp_path, e), meter(), device='cpu',
                    oracles=e['oracles'], private_bytes=e['private'])
    assert result['status'] == 'FAILED'
    assert len(e['samples']) == 2 and e['loads'] == 0 and not result['summary']['test']


def test_cli_parser_sanitizes_and_rejects_old_id(tmp_path: Path,
        capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import application as app

    def forbidden(*args: Any, **kw: Any) -> Any:
        raise AssertionError('run must not start')
    monkeypatch.setattr(app, '_run', forbidden)
    assert app.main(['run', '--config', 'PRIVATE_ARGUMENT']) == 4
    assert 'PRIVATE_ARGUMENT' not in capsys.readouterr().err
    config = tmp_path / 'config.json'
    config.write_text('{}')
    assert app.main(['run', '--config', str(config), '--root', str(tmp_path),
                     '--id', 'innovation1-arx-public-adapter-20261204-01']) == 4
    assert capsys.readouterr().err == 'arx-pairs: REQUEST_FAILED\n'


def test_source_closure_adds_only_three_plugin_modules() -> None:
    from cipher_lab_plugins.arx_pairs.application import _source
    from cipher_lab_plugins.innovation1.source import source_identity
    original = source_identity()
    extended = _source()
    assert {k: extended[k] for k in original} == original
    assert set(extended) - set(original) == {
        f'cipher_lab_plugins/arx_pairs/{name}.py'
        for name in ('config', 'application', 'training')}


def test_selected_config_and_complete_10m_recipe() -> None:
    from dataclasses import asdict

    from cipher_lab_plugins.arx_pairs.config import TASKS, Config, parse
    default = Config()
    old = asdict(default)
    old.pop('ciphers', None)
    old.pop('led_rounds', None)
    old.pop('led_difference', None)
    old.pop('lea_rounds', None)
    for name in ('source_root', 'source_run_id', 'source_run_sha256'):
        assert old.pop(name) is None
    old.update(tasks=[asdict(t) for t in TASKS], modes=['generic', 'wired'])
    assert default.to_dict() == old == parse({'ciphers': ['SPECK', 'LEA', 'CHAM']}).to_dict()
    assert default.tasks == TASKS
    value = json.loads(Path('configs/arx-pairs.json').read_text())
    value.update(train=9000000, dev=1000000, batch=5000, ciphers=['SPECK'])
    assert json.loads(Path('configs/arx-pairs-speck-10m.json').read_text()) == value
    config = parse(value)
    assert config.ciphers == ('SPECK',) and config.tasks == (TASKS[0],)
    assert config.to_dict()['tasks'] == [asdict(TASKS[0])]
    assert config.to_dict()['ciphers'] == ('SPECK',)
    # Static compact-bit estimate only: never allocate a 9M-row panel here.
    assert config.train * 2 * 4 * 32 == 2304000000


@pytest.mark.parametrize('ciphers', [[], ['SPECK', 'SPECK'], ['UNKNOWN'], ['speck'],
    'SPECK', None, [1], [['SPECK']], ['CHAM', 'LEA']])
def test_invalid_cipher_selection(ciphers: Any) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse({'ciphers': ciphers})


@pytest.mark.parametrize('cipher, stable_index', [('SPECK', 0), ('LEA', 1), ('CHAM', 2)])
def test_selected_two_fits_stable_domains_and_late_test(
        tmp_path: Path, fake_science: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
        cipher: str, stable_index: int) -> None:
    import numpy as np
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.arx_pairs.config import TASKS

    e = fake_science
    config = tiny(ciphers=[cipher])
    store = claim(tmp_path, e)
    domains: list[list[int]] = []
    original_seed = np.random.SeedSequence

    def seed(entropy: list[int]) -> Any:
        domains.append(list(entropy))
        return original_seed(entropy)

    def forbidden(*args: Any, **kw: Any) -> Any:
        raise AssertionError('unselected oracle')

    oracles = {name: e['oracles'][name] if name == cipher else forbidden
               for name in ('SPECK', 'LEA', 'CHAM')}
    for method in ('write_snapshot', 'write_dataset', 'write_model', 'read_model', 'finalize'):
        original = getattr(store, method)

        def checked(*a: Any, _original: Any = original, **k: Any) -> Any:
            assert not e['hot'], 'store I/O in hot path'
            return _original(*a, **k)
        monkeypatch.setattr(store, method, checked)
    original_sample = getattr(tr, 'sample_pairs')

    def sample(rows: int, *args: Any, **kw: Any) -> Any:
        if len(e['samples']) == 2:
            assert len(e['models']) == e['loads'] == 2
            assert all(not m.training and not m.weight.requires_grad for m in e['models'])
        return original_sample(rows, *args, **kw)

    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    monkeypatch.setattr(tr, 'sample_pairs', sample)
    result = tr.run(config, store, meter(), device='cpu', oracles=oracles,
                    private_bytes=e['private'])
    assert result['status'] == 'SUCCEEDED'
    assert len(e['models']) == len(e['optimizers']) == e['loads'] == 2
    assert len({id(m) for m in e['models']}) == len({id(o) for o in e['optimizers']}) == 2
    assert len(e['samples']) == len(e['encodes']) == 3
    assert e['orders'][0] == e['orders'][1]
    assert e['rates'][0] == e['rates'][1] and len(e['rates'][0]) == 4
    assert set(result['summary']['test']) == {cipher}
    assert [m['task']['cipher'] for m in e['metadata']] == [cipher, cipher]
    assert all(m['task']['difference'] == TASKS[stable_index].difference for m in e['metadata'])
    assert domains == [[26120421, stable_index, 0], [26120421, stable_index, 1],
                       [26120431, stable_index, 1], [26120431, stable_index, 2],
                       [26120431, stable_index, 1], [26120431, stable_index, 2],
                       [26120421, stable_index, 2]]
    assert result['counts']['completed_optimizer_updates'] == 8
    saved = read_saved(tmp_path, 'artificial')
    assert cast(dict[str, Any], saved['recipe'])['tasks'][0]['cipher'] == cipher
    assert len([k for k in cast(dict[str, Any], saved['artifacts'])
                if k.startswith('dataset/')]) == 3


def test_selected_failed_fit_never_opens_test(
        tmp_path: Path, fake_science: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr
    e = fake_science
    e['fail'] = 5  # First update of the second fit, after first best reload/freeze.
    result = tr.run(tiny(ciphers=['SPECK']), claim(tmp_path, e), meter(), device='cpu',
                    oracles=e['oracles'], private_bytes=e['private'])
    assert result['status'] == 'FAILED' and not result['summary']['test']
    assert e['loads'] == 1 and len(e['samples']) == 2
    assert result['counts']['completed_optimizer_updates'] == 5


@pytest.mark.parametrize('large', [False, True])
def test_cli_selected_policy_slots_and_fake_assembly(
        tmp_path: Path, fake_science: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
        large: bool) -> None:
    import secrets

    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources

    import cipher_lab.execution as execution
    from cipher_lab.ciphers import cham, lea, speck64
    from cipher_lab.cli import main

    e = fake_science
    captured: list[Policy] = []
    slots: list[tuple[str, ...]] = []
    original_claim = RunStore.claim

    def capture_claim(*args: Any, **kw: Any) -> RunStore:
        slots.append(kw['model_slots'])
        return original_claim(*args, **kw)

    monkeypatch.setattr(RunStore, 'claim', capture_claim)

    def fake_meter(policy: Policy, clocks: Any, rss: Any) -> Meter:
        captured.append(policy)
        return meter()

    def forbidden(*args: Any, **kw: Any) -> Any:
        raise AssertionError('unselected oracle')

    monkeypatch.setattr(execution, 'Meter', fake_meter)
    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1)
    monkeypatch.setattr(speck64, 'encrypt_word_rows', e['oracles']['SPECK'])
    monkeypatch.setattr(lea, 'encrypt_word_rows', forbidden)
    monkeypatch.setattr(cham, 'encrypt_word_rows', forbidden)
    monkeypatch.setattr(secrets, 'token_bytes', e['private'])
    monkeypatch.setattr(app, '_source', lambda: {'artificial/source.py': '0'*64})
    if large:
        # Exercise actual CLI policy/store assembly, but never allocate the full science panels.
        def stop(config: Any, store: Any, m: Any, **kw: Any) -> dict[str, Any]:
            result = dict(status='STOPPED', recipe=config.to_dict(), summary={}, counts={})
            store.finalize(result)
            return result
        monkeypatch.setattr(tr, 'run', stop)
        value = json.loads(Path('configs/arx-pairs-speck-10m.json').read_text())
        value['device'] = 'cpu'
    else:
        value = dict(train=4, dev=2, test=2, batch=2, eval_batch=2, epochs=2,
                     device='cpu', ciphers=['SPECK'])
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(value))
    root, run_id = tmp_path / 'output', 'arx-pairs-src-v1-selected-artificial'
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application',
                 '--config', str(config_path), '--root', str(root), '--id', run_id]) == (
                     3 if large else 0)
    assert len(captured) == 1
    policy = captured[0]
    assert (policy.real_blocks, policy.optimizer_updates, policy.forward_rows) == (
        (20524288, 36000, 200524288) if large else (16, 8, 28))
    saved = read_saved(root, run_id)
    assert cast(dict[str, Any], saved['recipe'])['tasks'][0]['cipher'] == 'SPECK'
    assert slots == [('SPECK-generic-best', 'SPECK-wired-best')]
    assert len(e['models']) == (0 if large else 2)
    assert len(e['samples']) == (0 if large else 3)


@pytest.mark.parametrize('status, scores', [('SUCCEEDED', True), ('FAILED', False)])
def test_saved_selected_report_has_only_selected_identity_and_no_three_task_gate(
        status: str, scores: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    from dataclasses import asdict

    from cipher_lab_plugins.arx_pairs.config import TASKS
    from cipher_lab_plugins.innovation1.report import render_arx
    pair = dict(generic=dict(accuracy=.51, bce=.69), wired=dict(accuracy=.65, bce=.61),
                accuracy_gain=.14)
    saved = dict(run_id='artificial', run_ref='data/artificial/run.json', run_sha256='0'*64,
                 status=status, summary=dict(test={'SPECK': pair} if scores else {}),
                 recipe=dict(method='arx-pairs-src-v1', tasks=[asdict(TASKS[0])]),
                 counts={}, source={}, artifacts={})
    before = copy.deepcopy(saved)

    def forbidden(*args: Any, **kw: Any) -> Any:
        raise AssertionError('saved report must not read files or recompute science')

    monkeypatch.setattr(builtins, 'open', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    original_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kw: Any) -> Any:
        if name.split('.')[0] in ('numpy', 'torch') or 'cipher' in name:
            return forbidden()
        return original_import(name, *args, **kw)

    monkeypatch.setattr(builtins, '__import__', guarded_import)
    rendered = render_arx(saved)
    assert saved == before
    md, page = rendered['report.md'].decode(), rendered['index.html'].decode()
    for text in (md, page):
        assert 'LEA' not in text and 'CHAM' not in text
        assert 'six fits' not in text and '6best' not in text and '六项' not in text
        assert '三wired' not in text and 'promoted' not in text
        assert 'task ACC/BCE comparison' in text
    assert 'two fits' in md and '2best' in page
    if scores:
        assert '|SPECK|0.510000|0.650000|0.690000|0.610000|' in md
    else:
        assert '|SPECK|UNKNOWN|UNKNOWN|UNKNOWN|UNKNOWN|' in md
        assert 'FAILED/STOPPED/UNKNOWN不是科学阴性' in md


def test_src_legacy_report_sha_and_all_three_gate_preserved() -> None:
    from dataclasses import asdict
    from hashlib import sha256

    from cipher_lab_plugins.arx_pairs.config import TASKS
    from cipher_lab_plugins.innovation1.report import render_arx
    saved: dict[str, Any] = dict(
                 run_id='artificial', run_ref='data/artificial/run.json', run_sha256='0'*64,
                 status='FAILED', summary={}, recipe=dict(method='arx-pairs-src-v1'),
                 counts={}, source={}, artifacts={})
    assert {k: sha256(v).hexdigest() for k, v in render_arx(saved).items()} == {
        'report.md': 'e383844af93f74b72d57765fec1ad85d6fdc8b229c387a0cdf0fbb8793989387',
        'index.html': 'c4d8d61bebb85cc683f5ba90ca48dae05bc6ec4e66b575e48fa8aff17102678b',
        'source.json': OLD_REPORT_SHA['source.json']}
    saved['recipe']['tasks'] = [asdict(t) for t in TASKS]
    saved['status'] = 'SUCCEEDED'
    saved['summary'] = dict(test={t.cipher: dict(generic=dict(accuracy=.5, bce=.7),
        wired=dict(accuracy=.6, bce=.6), accuracy_gain=.1) for t in TASKS})
    md = render_arx(saved)['report.md'].decode()
    assert 'worth independent followup' in md and '三wired ACC≥.55' in md
    assert 'six fits' in md and 'CHAM64/128-80' in md


CARD_METHOD = 'card-m-pairs-src-v1'


def card_config(**changes: Any) -> Any:
    return tiny(**dict(dict(method=CARD_METHOD, namespace=CARD_METHOD, ciphers=['LEA']),
                       **changes))


def test_card_config_static_and_old_identity() -> None:
    from cipher_lab_plugins.arx_pairs.config import CARD_METHOD as method
    from cipher_lab_plugins.arx_pairs.config import TASKS, Config, parse
    assert method == CARD_METHOD
    old = Config().to_dict()
    assert 'led_rounds' not in old and 'led_difference' not in old
    assert old['modes'] == ['generic', 'wired']
    config = card_config()
    assert config.tasks == (TASKS[1],) and config.modes == ('card',)
    assert 'led_rounds' not in config.to_dict() and 'led_difference' not in config.to_dict()
    both = card_config(ciphers=['LEA', 'LED'], led_rounds=4, led_difference=[0, 0, 0, 1])
    assert both.tasks[1].cipher == 'LED' and both.tasks[1].variant == 'LED64/128'
    assert (both.tasks[1].rounds, both.tasks[1].difference, both.tasks[1].word_bits) == (
        4, (0, 0, 0, 1), 16)
    assert both.led_difference == (0, 0, 0, 1)
    assert parse({
        'method': CARD_METHOD, 'namespace': CARD_METHOD, 'ciphers': ['LED'],
        'led_rounds': 4, 'led_difference': [0, 0, 0, 1]}).tasks[0].rounds == 4
    future = parse(json.loads(Path('configs/card-m-lea.json').read_text()))
    assert future.ciphers == ('LEA',) and future.tasks == (TASKS[1],)
    assert (future.train, future.dev, future.test, future.epochs, future.batch,
            future.eval_batch) == (1048576, 131072, 262144, 10, 2048, 4096)
    assert (future.init_seed, future.sample_seed, future.shuffle_seed) == (
        26120611, 26120621, 26120631)
    assert (future.device, future.lr, future.wall_seconds, future.cpu_seconds,
            future.rss_bytes, future.output_bytes, future.cuda_bytes) == (
        'cuda:0', .001, 28800, 57600, 8*1024**3, 2*1024**3, 20*1024**3)


@pytest.mark.parametrize('change', [dict(ciphers=[]), dict(ciphers=['LED', 'LEA']),
    dict(ciphers=['LEA', 'LEA']), dict(ciphers=['SPECK']), dict(ciphers=None),
    dict(ciphers=['LED']), dict(ciphers=['LED'], led_rounds=4),
    dict(ciphers=['LED'], led_difference=[0, 0, 0, 1]), dict(led_rounds=4),
    dict(led_difference=[0, 0, 0, 1]), dict(unknown=1), dict(namespace='arx-pairs-src-v1')])
def test_card_config_rejects_implicit_or_wrong_fields(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        card_config(**change)


@pytest.mark.parametrize('rounds,difference', [(True, [0, 0, 0, 1]), (0, [0, 0, 0, 1]),
    (49, [0, 0, 0, 1]), (4., [0, 0, 0, 1]), (4, [0, 0, 0, 0]),
    (4, [0, 0, 1]), (4, [0, 0, 0, True]), (4, [0, 0, 0, 65536]),
    (4, [0, 0, 0, -1]), (4, '0001'), (4, None)])
def test_card_led_native_fields(rounds: Any, difference: Any) -> None:
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        card_config(ciphers=['LED'], led_rounds=rounds, led_difference=difference)


def test_card_explicit_selection_and_old_led_rejection() -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    for value in ({'method': CARD_METHOD, 'namespace': CARD_METHOD},
                  {'led_rounds': 4}, {'led_difference': [0, 0, 0, 1]}):
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            parse(value)


@pytest.fixture
def fake_card(fake_science: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from cipher_lab_plugins.arx_pairs import training as tr

    from cipher_lab.ciphers import led
    from cipher_lab.models import SharedM
    e = fake_science
    e.update(publics={}, forwards={}, shapes=[], constructors=[])

    def forbidden(*args: Any, **kw: Any) -> Any:
        raise AssertionError('UNAUTHORIZED_SCIENCE: use RecordingCard only')

    monkeypatch.setattr(SharedM, '__init__', forbidden)
    monkeypatch.setattr(led, 'encrypt_word_rows', forbidden)

    class RecordingCard(torch.nn.Module):
        # No fixed_state_names: the real SharedM has no such property either.
        def __init__(self, spec: Any, **kw: Any) -> None:
            super().__init__()
            e['constructors'].append((spec.to_dict(), kw))
            self.weight = torch.nn.Parameter(torch.tensor([0., 0., 0.]))
            self.stems = torch.nn.ModuleDict()
            for name, table in kw['tables']:
                stem = torch.nn.Module()
                stem.register_buffer('indices', torch.tensor(table, dtype=torch.int64))
                self.stems[name] = stem
            self.width = kw['block_bits']
            self.index = len(e['models'])
            e['models'].append(self)

        def forward(self, x: Any, public: Any, *, rounds: int) -> Any:
            assert x.shape[1:] == (1, 2, self.width) and x.dtype == torch.float32
            assert public.shape == (13,)
            assert rounds == (e.get('lea_rounds', 10) if self.width == 128 else 4)
            e.setdefault('rounds', []).append(rounds)
            assert bool(((x == 0) | (x == 1)).all())
            if 'expected_raw' in e:
                assert all(row.numpy().astype('uint8').tobytes() in e['expected_raw']
                           for row in x)
            e['publics'].setdefault(self.index, []).append(public)
            e['shapes'].append(tuple(x.shape))
            return torch.zeros((len(x), 1), dtype=torch.float32)

        def load_state_dict(self, state_dict: Any, strict: bool = True,
                            assign: bool = False) -> Any:
            assert strict and not assign
            e['loads'] += 1
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

    original_step = getattr(tr, 'train_step')

    def step(model: Any, x: Any, *args: Any, **kw: Any) -> float:
        forward = kw['forward']
        e['forwards'].setdefault(model.index, []).append(forward)
        forward(x)  # Explicit fake only, not a real NN forward.
        return cast(float, original_step(model, x, *args, **kw))

    monkeypatch.setattr(tr, 'SharedM', RecordingCard, raising=False)
    monkeypatch.setattr(tr, 'train_step', step)
    e['oracles']['LED'] = lambda state, key, rounds: state.copy()
    return e


@pytest.mark.parametrize('ciphers', [['LEA'], ['LED'], ['LEA', 'LED']])
def test_card_single_fit_raw_identity_bound_forward_and_late_test(
        tmp_path: Path, fake_card: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
        ciphers: list[str]) -> None:
    import numpy as np
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1.checkpoint import canonical

    from cipher_lab.representations.card_m import card_layout
    e = fake_card
    fields = dict(led_rounds=4, led_difference=[0, 0, 0, 1]) if 'LED' in ciphers else {}
    config = card_config(ciphers=ciphers, batch=1, **fields)  # No four-pair divisibility.
    store = RunStore.claim(tmp_path, 'artificial', output_bytes=10000000, needs_models=True,
        model_slots=tuple(f'{c}-card-best' for c in ciphers),
        source_supplier=lambda: {'artificial/fake.py': '0'*64})
    domains: list[list[int]] = []
    original_seed, original_encode = np.random.SeedSequence, getattr(tr, 'encode_pairs')
    e['expected_raw'] = set()

    def seed(entropy: list[int]) -> Any:
        domains.append(entropy)
        return original_seed(entropy)

    def encode(*args: Any, **kw: Any) -> Any:
        bits = original_encode(*args, **kw)
        # Independent full-width reference from fake public ciphertext, including LEA word4.
        expected = np.unpackbits(args[0], axis=-1, bitorder='big')
        e['expected_raw'].update(row.tobytes() for row in expected)
        assert bits.dtype == np.uint8
        # Poison padding so a naive flatten cannot accidentally pass.
        bits[:, :, :, kw['word_bits']:] = 9
        return bits

    original_sample = getattr(tr, 'sample_pairs')

    def sample(*args: Any, **kw: Any) -> Any:
        if len(e['samples']) >= 2*len(ciphers):
            assert e['loads'] == len(e['models']) == len(ciphers)
            assert all(not m.training and not m.weight.requires_grad for m in e['models'])
        return original_sample(*args, **kw)

    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    monkeypatch.setattr(tr, 'encode_pairs', encode)
    monkeypatch.setattr(tr, 'sample_pairs', sample)
    result = tr.run(config, store, meter(), device='cpu', oracles=e['oracles'],
                    private_bytes=e['private'])
    assert result['status'] == 'SUCCEEDED', result['summary']
    assert len(e['models']) == len(e['optimizers']) == e['loads'] == len(ciphers)
    assert len({id(m) for m in e['models']}) == len(ciphers)
    assert len({id(o) for o in e['optimizers']}) == len(ciphers)
    assert len(e['samples']) == len(e['encodes']) == 3*len(ciphers)
    assert result['counts']['completed_real_blocks'] == 16*len(ciphers)
    assert result['counts']['completed_optimizer_updates'] == 8*len(ciphers)
    assert result['counts']['completed_forward_rows'] == 14*len(ciphers)
    assert set(result['summary']['test']) == set(ciphers)
    from hashlib import sha256
    for i, cipher in enumerate(ciphers):
        layout = card_layout(cipher)
        identity = result['summary']['models'][f'{cipher}-card-best']
        digest = identity['sha256']
        assert digest == sha256(canonical({k: v for k, v in identity.items()
                                          if k != 'sha256'}).encode()).hexdigest()
        assert identity['architecture'] == 'structure-card-M-v1'
        assert identity['parameter_count'] == 3 and identity['public13'] == layout.card
        assert identity['block_bits'] == layout.block_bits and identity['pair_count'] == 1
        assert identity['input_view'] == 'raw' and identity['tables'] == layout.tables
        assert identity['index_sha256'] == sha256(canonical(layout.tables).encode()).hexdigest()
        spec, kw = e['constructors'][i]
        assert identity['spec'] == spec
        assert tuple(spec.values()) == (96, 96, 8, [3, 5, 7, 9, 11], 64, 16)
        assert kw == dict(block_bits=layout.block_bits, pair_count=1, input_view='raw',
                          tables=layout.tables)
        assert all(v is e['publics'][i][0] for v in e['publics'][i])
        assert len(e['publics'][i]) == 11  # Eight TRAIN + two DEV + one late TEST.
        assert len({id(f) for f in e['forwards'][i]}) == 1
        assert all(np.max(np.frombuffer(batch, dtype=np.float32)) <= 1
                   for batch in e['orders'][i])
        assert 'generic' not in result['summary']['test'][cipher]
        metadata = e['metadata'][i]
        assert metadata['model'] == digest and 'wiring' not in metadata
        stable = ('LEA', 'LED').index(cipher)
        assert [config.sample_seed, stable, 0] in domains
        assert [config.shuffle_seed, stable, 1] in domains
    saved = read_saved(tmp_path, 'artificial')
    assert cast(dict[str, Any], saved['summary'])['models']


@pytest.mark.parametrize('has_scores', [False, True])
def test_card_saved_report_pure_honest_and_distinct(
        monkeypatch: pytest.MonkeyPatch, has_scores: bool) -> None:
    import builtins

    from cipher_lab_plugins.innovation1.report import render_card_m_pairs
    saved = dict(run_id='artificial', run_ref='data/artificial/run.json', run_sha256='0'*64,
        status='FAILED', recipe=card_config().to_dict(), counts={}, source={}, artifacts={},
        summary=dict(test={'LEA': dict(accuracy=.625, bce=.675)} if has_scores else {},
                     models={'LEA-card-best': dict(parameter_count=3, public13=[1.]*13,
                         tables=[['local', [[128, 128, 128, 128, 0, 1, 2, 3, 4]]]],
                         sha256='1'*64)},
                     fits=[dict(id='LEA-card-best', curves=[dict(epoch=1,
                         dev=dict(bce=.68), train=dict(completed=2, unknown_losses=0,
                                                     loss_sum=1.4))])]))
    before = copy.deepcopy(saved)

    def forbidden(*args: Any, **kw: Any) -> Any:
        raise AssertionError('saved-only, no science or files')

    monkeypatch.setattr(builtins, 'open', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    original_import = builtins.__import__

    def guarded(name: str, *args: Any, **kw: Any) -> Any:
        if name.split('.')[0] in ('numpy', 'torch') or 'cipher' in name:
            return forbidden()
        return original_import(name, *args, **kw)

    monkeypatch.setattr(builtins, '__import__', guarded)
    files = render_card_m_pairs(saved)
    assert saved == before and set(files) == {'report.md', 'index.html', 'source.json'}
    md, page = files['report.md'].decode(), files['index.html'].decode()
    assert CARD_METHOD in md and 'structure-card-M-v1' in md
    assert '9-slot' in page and 'illustrative' in page and 'not real state' in page
    assert 'UNKNOWN' in md and 'FAILED' in md and 'single initialization' in md
    assert 'key per pair' in md and 'reduced-round' in md and 'local adaptation' in md
    assert 'DEV BCE' in page and 'TRAIN online BCE' in page
    assert 'slot8: 4' in page and 'actual parameter count: 3' in page
    assert ('|LEA|0.625000|0.675000|' in md) == has_scores
    assert ('aria-label="saved TEST ACC"' in page) == has_scores
    assert not any(s in md+page for s in ('ArxNet', '7-slot', '306049', 'promoted'))
    assert json.loads(files['source.json'])['run_sha256'] == '0'*64


@pytest.mark.parametrize('ciphers', [['LEA'], ['LEA', 'LED']])
def test_card_cli_policy_slots_real_store_meter_fake_only(
        tmp_path: Path, fake_card: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
        ciphers: list[str]) -> None:
    import secrets

    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.innovation1 import resources

    import cipher_lab.execution as execution
    from cipher_lab.ciphers import lea, led
    e = fake_card
    policies: list[Policy] = []
    slots: list[tuple[str, ...]] = []
    original_claim = RunStore.claim

    def claim_card(*args: Any, **kw: Any) -> RunStore:
        slots.append(kw['model_slots'])
        return original_claim(*args, **kw)

    def make_meter(policy: Policy, clocks: Any, rss: Any) -> Meter:
        policies.append(policy)
        return Meter(policy, meter()._clocks, lambda: 1)

    monkeypatch.setattr(RunStore, 'claim', claim_card)
    monkeypatch.setattr(execution, 'Meter', make_meter)
    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1)
    monkeypatch.setattr(lea, 'encrypt_word_rows', e['oracles']['LEA'])
    monkeypatch.setattr(led, 'encrypt_word_rows', e['oracles']['LED'])
    monkeypatch.setattr(secrets, 'token_bytes', e['private'])
    # Keep the real source supplier: includes every core module, including card_m/led.
    source = app._source()
    assert {'cipher_lab/representations/card_m.py', 'cipher_lab/ciphers/led.py'} <= set(source)
    value = dict(method=CARD_METHOD, namespace=CARD_METHOD, ciphers=ciphers,
                 train=4, dev=2, test=2, batch=2, eval_batch=2, epochs=2, device='cpu')
    if 'LED' in ciphers:
        value.update(led_rounds=4, led_difference=[0, 0, 0, 1])
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(value))
    root, run_id = tmp_path / 'output', CARD_METHOD+'-artificial'
    assert app.main(['run', '--config', str(config), '--root', str(root),
                     '--id', 'arx-pairs-src-v1-wrong']) == 4
    assert not policies and not root.exists()
    assert app.main(['run', '--config', str(config), '--root', str(root), '--id', run_id]) == 0
    assert slots == [tuple(f'{c}-card-best' for c in ciphers)]
    assert len(policies) == 1
    assert (policies[0].real_blocks, policies[0].optimizer_updates,
            policies[0].forward_rows) == tuple(n*len(ciphers) for n in (16, 4, 14))
    saved = read_saved(root, run_id)
    assert saved['status'] == 'SUCCEEDED'
    assert len(e['models']) == len(e['optimizers']) == len(ciphers)
    assert len(e['samples']) == 3*len(ciphers)
    assert e['loads'] == len(ciphers)
    assert set(p.name for p in (root / 'result' / run_id).iterdir()) == {
        'report.md', 'index.html', 'source.json'}


@pytest.mark.parametrize('corruption', ['identity', 'fixed'])
def test_card_strict_reload_rejects_before_test(
        tmp_path: Path, fake_card: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
        corruption: str) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr
    e = fake_card
    store = RunStore.claim(tmp_path, 'artificial', output_bytes=10000000, needs_models=True,
        model_slots=('LEA-card-best',), source_supplier=lambda: {'artificial/fake.py': '0'*64})
    original = getattr(tr, 'encode')

    def corrupt(metadata: Any, state: Any) -> bytes:
        changed = dict(state)
        if corruption == 'identity':
            metadata = dict(metadata, model='0'*64)
        else:
            name = 'stems.word.indices'
            changed[name] = changed[name].clone()
            changed[name][0, 0] += 1
        return cast(bytes, original(metadata, changed))

    monkeypatch.setattr(tr, 'encode', corrupt)
    result = tr.run(card_config(), store, meter(), device='cpu',
                    oracles=e['oracles'], private_bytes=e['private'])
    assert result['status'] == 'FAILED' and not result['summary']['test']
    assert len(e['samples']) == 2 and e['loads'] == 0


@pytest.mark.parametrize('rounds', [10, 11])
def test_card_lea_explicit_rounds_propagate_fake_only(
        tmp_path: Path, fake_card: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
        rounds: int) -> None:
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.arx_pairs.config import TASKS

    e = fake_card
    e['lea_rounds'] = rounds
    oracle_rounds: list[int] = []
    panel_rounds: list[int] = []
    import numpy as np
    original_savez = np.savez

    def oracle(state: Any, key: Any, selected_rounds: int) -> Any:
        oracle_rounds.append(selected_rounds)
        return state.copy()  # Public artificial words, never cipher arithmetic.

    def savez(*args: Any, **kw: Any) -> Any:
        panel_rounds.append(kw['rounds'])
        return original_savez(*args, **kw)

    monkeypatch.setattr(np, 'savez', savez)
    config = card_config(lea_rounds=rounds)
    assert config.tasks[0].rounds == rounds and TASKS[1].rounds == 10
    store = RunStore.claim(tmp_path, 'artificial', output_bytes=10000000, needs_models=True,
        model_slots=('LEA-card-best',), source_supplier=lambda: {'artificial/fake.py': '0'*64})
    result = tr.run(config, store, meter(), device='cpu', oracles={'LEA': oracle},
                    private_bytes=e['private'])
    assert result['status'] == 'SUCCEEDED', result['summary']
    assert oracle_rounds and set(oracle_rounds) == {rounds}
    assert panel_rounds == [rounds] * 3 and set(e['rounds']) == {rounds}
    assert len(e['models']) == len(e['optimizers']) == e['loads'] == 1
    assert all(v['task']['rounds'] == v['config']['lea_rounds'] == rounds for v in e['metadata'])
    saved = read_saved(tmp_path, 'artificial')
    assert cast(dict[str, Any], saved['recipe'])['tasks'][0]['rounds'] == rounds
    assert result['recipe'] == config.to_dict()
    from cipher_lab_plugins.innovation1.report import render_card_m_pairs
    report = render_card_m_pairs(saved)['report.md'].decode()
    assert f'"rounds": {rounds}' in report and f'"lea_rounds": {rounds}' in report


@pytest.mark.parametrize('rounds', [None, 10, 11])
def test_card_lea_optional_rounds_and_legacy_bytes(rounds: int | None) -> None:
    from cipher_lab_plugins.arx_pairs.config import TASKS, Config
    config = card_config(lea_rounds=rounds)
    assert config.lea_rounds == rounds and Config().lea_rounds is None
    assert config.tasks[0].rounds == (10 if rounds is None else rounds)
    assert config.tasks[0].difference == TASKS[1].difference
    assert config.tasks[0].variant == 'LEA128/128' and config.tasks[0].word_bits == 32
    assert ('lea_rounds' in config.to_dict()) == (rounds is not None)
    assert 'lea_rounds' not in Config().to_dict() and TASKS[1].rounds == 10
    # Golden serialization captured before adding the optional field.
    from hashlib import sha256
    assert sha256(json.dumps(Config().to_dict(), sort_keys=True).encode()).hexdigest() == (
        '175917de0d69f26701e37eb0477d4c5cb8c75c2510b0f544cc11dd64f9fec28d')


@pytest.mark.parametrize('rounds', [True, False, 10., 11., '11', 0, 9, 12, [], {}])
def test_card_lea_round_type_and_bounds(rounds: Any) -> None:
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        card_config(lea_rounds=rounds)


@pytest.mark.parametrize('value', [dict(lea_rounds=10), dict(lea_rounds=11, ciphers=['LEA']),
    dict(method=CARD_METHOD, namespace=CARD_METHOD, ciphers=['LED'], lea_rounds=11,
         led_rounds=4, led_difference=[0, 0, 0, 1])])
def test_lea_rounds_rejected_outside_selected_card_lea(value: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(value)


@pytest.mark.parametrize('rounds, seeds', [(10, (26120611, 26120621, 26120631)),
                                         (11, (26120612, 26120622, 26120632))])
def test_card_lea_full_10m_recipes(rounds: int, seeds: tuple[int, int, int]) -> None:
    from dataclasses import asdict

    from cipher_lab_plugins.arx_pairs.config import parse
    value = json.loads(Path(f'configs/card-m-lea-r{rounds}-10m.json').read_text())
    config = parse(value)
    fields = asdict(config)
    for name in ('source_root', 'source_run_id', 'source_run_sha256'):
        assert fields.pop(name) is None
    assert value == {k: v for k, v in fields.items()
                     if k not in ('led_rounds', 'led_difference', 'ciphers')} | {'ciphers': ['LEA']}
    assert (config.method, config.namespace, config.ciphers, config.lea_rounds) == (
        CARD_METHOD, CARD_METHOD, ('LEA',), rounds)
    assert (config.train, config.dev, config.test, config.epochs, config.batch,
            config.eval_batch) == (9000000, 1000000, 262144, 10, 5000, 4096)
    assert (config.init_seed, config.sample_seed, config.shuffle_seed) == seeds
    assert (config.lr, config.device, config.wall_seconds, config.cpu_seconds,
            config.rss_bytes, config.output_bytes, config.cuda_bytes) == (
        .001, 'cuda:0', 28800, 57600, 8*1024**3, 2*1024**3, 20*1024**3)
    assert (2 * len(config.tasks) * (config.train + config.dev + config.test),
            len(config.tasks) * len(config.modes) * config.epochs * (config.train // config.batch),
            len(config.tasks) * len(config.modes) * (
                config.epochs * (config.train + config.dev) + config.test)) == (
                    20524288, 18000, 100262144)


def test_card_lea_gate_static_authorization_and_call_graph() -> None:
    import ast
    tree = ast.parse(Path('tests/test_card_m_lea_gate.py').read_text())
    tests = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert [n.name for n in tests] == ['test_card_m_lea_numeric_gate']
    gate = tests[0]
    assert [ast.unparse(n) for n in gate.decorator_list] == ['pytest.mark.science']
    assert [a.arg for a in gate.args.args] == ['monkeypatch']
    loops = [n for n in ast.walk(gate) if isinstance(n, ast.For)
             and ast.unparse(n.target) == '(rounds, seed)']
    assert len(loops) == 1
    assert ast.literal_eval(loops[0].iter) == ((10, 26120611), (11, 26120612))
    calls = [ast.unparse(n.func) for n in ast.walk(gate) if isinstance(n, ast.Call)]
    for name in ('initialized_network', 'SharedM', 'make_optimizer', 'train_step',
                 'encode', 'decode_state', 'model.load_state_dict'):
        assert calls.count(name) == 1
    assert calls.count('forward') == 2 and calls.count('model') == 1
    text = ast.unparse(gate)
    assert 'counts == dict(models=2, calls=6, rows=12, updates=2)' in text
    assert 'calls < 3' in text and 'strict=True' in text
    assert 'torch.equal(actual, expected)' in text
    assert 'type(module) is torch.nn.Sequential' in text
    assert 'module.parameters(recurse=False)' in text and 'module.buffers(recurse=False)' in text
    assert 'all((id(m) in allowed for m in list(module.modules())[1:]))' in text
    assert not any(name in calls for name in ('eval', 'exec', 'compile', 'torch.rand',
        'torch.randn', 'sample_pairs', 'torch.cuda.is_available', 'production_rss_bytes'))


@pytest.mark.parametrize('rounds', [10, 11])
def test_card_lea_large_cli_policy_without_science(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rounds: int) -> None:
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources

    import cipher_lab.execution as execution
    policies: list[Policy] = []

    def make_meter(policy: Policy, clocks: Any, rss: Any) -> Meter:
        policies.append(policy)
        return Meter(policy, meter()._clocks, lambda: 0)

    def stop(config: Any, store: Any, m: Any, **kw: Any) -> dict[str, Any]:
        assert config.tasks[0].rounds == rounds
        result = dict(status='STOPPED', recipe=config.to_dict(), summary={}, counts=m.snapshot())
        store.finalize(result)
        return result

    monkeypatch.setattr(execution, 'Meter', make_meter)
    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 0)
    monkeypatch.setattr(tr, 'run', stop)
    root, run_id = tmp_path / 'output', CARD_METHOD+'-artificial'
    value = json.loads(Path(f'configs/card-m-lea-r{rounds}-10m.json').read_text())
    value['device'] = 'cpu'  # No GPU probes: only real CLI policy/store assembly.
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(value))
    assert app.main(['run', '--config', str(config_path),
                     '--root', str(root), '--id', run_id]) == 3
    assert len(policies) == 1
    p = policies[0]
    assert (p.real_blocks, p.null_words, p.optimizer_updates, p.forward_rows) == (
        20524288, 0, 18000, 100262144)
    assert set(p.name for p in (root / 'models' / run_id).iterdir()) == set()


OLD_REPORT_SHA = {
    'report.md': '2aefcea95c78c2f5080a704c757271f34fec502318227d96e7261092e60226a9',
    'index.html': '60001b49841ca6cf11b31c4e2aed41bde3b0eed0921b046bdda90c9bd7b7d988',
    'source.json': 'a2804cacc5c163c00d1989cf5ad5397cdb4f76d952910f98cac1c0609788169f',
}
