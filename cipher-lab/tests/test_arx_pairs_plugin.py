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
                                         'configs/arx-pairs-speck-10m.json'])
def test_static_check_child_blocks_science_processes_and_writes(
        tmp_path: Path, config_name: str) -> None:
    import os
    import subprocess
    import sys

    child = r'''
import importlib.abc, os, pathlib, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in {'torch', 'numpy', 'subprocess', 'multiprocessing'}
            or fullname.startswith(('cipher_lab.ciphers', 'cipher_lab.execution',
                                    'cipher_lab_plugins.innovation1'))
            or fullname == 'cipher_lab_plugins.arx_pairs.training'):
            raise AssertionError('FORBIDDEN_IMPORT')
sys.meta_path.insert(0, Guard())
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


OLD_REPORT_SHA = {
    'report.md': '2aefcea95c78c2f5080a704c757271f34fec502318227d96e7261092e60226a9',
    'index.html': '60001b49841ca6cf11b31c4e2aed41bde3b0eed0921b046bdda90c9bd7b7d988',
    'source.json': 'a2804cacc5c163c00d1989cf5ad5397cdb4f76d952910f98cac1c0609788169f',
}
