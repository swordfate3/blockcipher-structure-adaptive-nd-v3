"""Native entry, saved-only reports and failure status without scientific execution."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cipher_lab_plugins.innovation1 import application, cli, source
from cipher_lab_plugins.innovation1 import resources as resource_module
from cipher_lab_plugins.innovation1.config import load_config
from cipher_lab_plugins.innovation1.present_neighborhood.config import GPU_UUID
from cipher_lab_plugins.innovation1.resources import Resources
from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE, SLOTS
from cipher_lab_plugins.innovation1.tests.test_speck_compare import NOW, RECIPE, Harness

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Clocks

CONFIG = 'configs/innovation1-speck64-r7-matched-resnet.json'
_RUN, _POPEN = subprocess.run, subprocess.Popen


def args(root: Path) -> list[str]:
    return ['run', '--config', CONFIG, '--root', str(root), '--id', COMPARE.run_id,
            '--gpu-uuid', GPU_UUID]


class NativeClock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.wall = self.utc = 0.

        def delayed_load(path: Path) -> Any:
            self.wall = self.utc = 2.
            return load_config(path)

        monkeypatch.setattr(cli, 'load_config', delayed_load)
        monkeypatch.setattr(cli, 'datetime', SimpleNamespace(now=lambda tz: self.now()))
        monkeypatch.setattr(cli, 'monotonic', lambda: self.wall)
        monkeypatch.setattr(application, 'Clocks',
                            lambda: Clocks(lambda: self.wall, lambda: 0., self.now))
        monkeypatch.setattr(resource_module, 'production_rss_bytes', lambda: 32)

    def now(self) -> datetime:
        return NOW + timedelta(seconds=self.utc)


def test_native_cli_two_slots_single_method_dispatch_and_reports(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    h = Harness(monkeypatch, tmp_path / 'fixture')
    clock = NativeClock(monkeypatch)
    original_claim, original_resources = RunStore.claim, application.make_resources
    root, calls, admissions = tmp_path / 'native', [], []

    def make_resources(recipe: Any, **entry: Any) -> Resources:
        assert recipe is RECIPE and entry == {'started_at': NOW, 'started_wall': 0.}
        assert clock.wall == 2.
        calls.append('resources')
        h.res = original_resources(recipe, **entry)
        return h.res

    def launch(path: Path, gpu: str, *, recipe: Any) -> None:
        assert path == root and gpu == GPU_UUID and recipe is RECIPE
        admissions.append(path)

    def claim(path: Path, run_id: str, **kw: Any) -> RunStore:
        assert calls == ['resources'] and kw['model_slots'] == SLOTS
        assert kw['needs_models'] and path == root
        calls.append('claim')
        h.store = original_claim(path, run_id, **kw)
        h.install(monkeypatch)
        return h.store

    def device(recipe: Any, gpu: str) -> None:
        assert recipe is RECIPE and gpu == GPU_UUID
        calls.append('device')

    monkeypatch.setattr(cli, 'official_four_single', lambda *a: RECIPE)
    monkeypatch.setattr(application, 'official_four_single', lambda *a: RECIPE)
    monkeypatch.setattr(cli, 'validate_compare_launch', launch)
    monkeypatch.setattr(application, 'validate_compare_launch', launch)
    monkeypatch.setattr(application, 'prepare_device', device)
    monkeypatch.setattr(application, 'make_resources', make_resources)
    monkeypatch.setattr(source, 'source_identity', lambda: h.source)
    monkeypatch.setattr(RunStore, 'claim', claim)
    assert cli.main(args(root)) == 0
    status = json.loads(capsys.readouterr().out)
    assert calls == ['resources', 'claim', 'device'] and admissions == [root, root]
    assert (status['scientific_status'], status['command_status'], status['report_status']) == (
        'SUCCEEDED', 'SUCCEEDED', 'SAVED')
    assert h.providers == 1
    saved = h.saved()
    assert saved['policy']['deadline_utc'] == (NOW + timedelta(seconds=28800)).isoformat()
    assert saved['policy']['request']['gpu_uuid'] == GPU_UUID
    files = root / 'result' / COMPARE.run_id
    assert (files / 'index.html').read_bytes().count(b'<polyline') == 4  # BCE and ACC × two arms
    assert set(path.name for path in files.iterdir()) == {'index.html', 'report.md', 'source.json'}


def test_native_elapsed_includes_config_and_preclaim_even_after_utc_backstep(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    clock = NativeClock(monkeypatch)
    root = tmp_path / 'not-claimed'

    def path_check(path: Path) -> Path:
        if path == root:
            assert clock.wall == 2.
            clock.wall, clock.utc = 28800., 28797.
        return path

    def forbid(*a: Any, **kw: Any) -> Any:
        pytest.fail('expired command claimed output')

    monkeypatch.setattr(cli, 'validate_compare_launch', lambda *a, **kw: None)
    monkeypatch.setattr(source, 'no_reparse', path_check)
    monkeypatch.setattr(RunStore, 'claim', forbid)
    assert cli.main(args(root)) == 3
    saved = json.loads(capsys.readouterr().out)
    assert saved['reason'] == 'WALL_LIMIT' and saved['scientific_status'] == 'UNKNOWN'
    assert not root.exists()


def test_explicit_source_closure_includes_all_compare_modules() -> None:
    identity = source.source_identity()
    assert {key.split('/')[-1] for key in identity if '/speck_compare/' in key} == {
        '__init__.py', 'config.py', 'runtime.py', 'data.py', 'training.py', 'report.py'}


@pytest.mark.parametrize('fault', ['', 'update', 'reload-ResNet'])
def test_saved_report_uses_actual_points_and_no_scientific_or_file_access(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str) -> None:
    from cipher_lab_plugins.innovation1.speck_compare.report import render

    h = Harness(monkeypatch, tmp_path, fault)
    saved = h.run()
    saved.update(run_ref=f'data/{COMPARE.run_id}/run.json', run_sha256='c' * 64)
    before = deepcopy(saved)

    def forbid(*a: Any, **kw: Any) -> Any:
        pytest.fail('renderer accessed a file or runtime')

    monkeypatch.setattr(Path, 'open', forbid)
    monkeypatch.setattr(application, 'make_resources', forbid)
    files = render(saved)
    assert saved == before
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    html = files['index.html'].decode()
    assert saved['status'] in html and '非论文复现' in html and '单初始化' in html
    assert 'TRAIN 在线 BCE' in html and '容量/计算不匹配' in html
    assert '复用探索 DEV' in html and 'PyTorch/Keras' in html
    assert '单个连通 Dense(1024,64)' in html
    if fault == '':
        assert html.count('<circle ') == 40  # twenty actual DEV BCE and twenty ACC points
        assert 'B−A' in html and '0.1269280110429725' in html
    else:
        assert 'TEST 未保存' in html and 'B−A 未保存' in html
        assert '0.00%' not in html
    assert json.loads(files['source.json'])['run_sha256'] == 'c' * 64
    invalid = deepcopy(saved)
    invalid['status'] = 'SUCCEEDED'
    invalid['summary']['test'] = None
    with pytest.raises(ValueError):
        render(invalid)


def test_report_failure_is_nonzero_not_command_complete(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1.speck_compare import report

    h = Harness(monkeypatch, tmp_path)
    h.run()

    def broken(saved: Any) -> Any:
        raise ValueError('artificial rendering failure')

    monkeypatch.setattr(report, 'render', broken)
    assert cli._finish(h.store, tmp_path, COMPARE.run_id, resources=h.res) == 6
    value = json.loads(capsys.readouterr().out)
    assert value['scientific_status'] == 'SUCCEEDED'
    assert (value['command_status'], value['report_status'], value['reason']) == (
        'FAILED', 'FAILED', 'REPORT_FAILED')


@pytest.mark.parametrize('summary', [
    {'reason': 'WRITE_FAILED'},
    {'reason': 'WRITE_FAILED', 'fits': []},
    {'reason': 'WRITE_FAILED', 'progress': {'fits': []}},
])
def test_failed_report_without_fit_evidence_does_not_claim_not_started(
        summary: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.speck_compare.report import render

    saved = dict(run_id=COMPARE.run_id, run_ref=f'data/{COMPARE.run_id}/run.json',
        run_sha256='c' * 64, recipe=RECIPE.to_dict(), status='FAILED', summary=summary)

    def forbid(*args: Any, **kwargs: Any) -> Any:
        pytest.fail('failure renderer attempted file IO')

    monkeypatch.setattr(Path, 'open', forbid)
    files = render(saved)
    for name in ('index.html', 'report.md'):
        text = files[name].decode()
        assert 'fit 证据未保留/未保存' in text
        assert 'fit 未启动' not in text


def test_fresh_process_static_check_blocks_science_entropy_machine_and_writes(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # No numerical import bootstrap is needed: this child's import guard is
    # stricter than layer/optimizer poison, rejecting even importing that stack.
    script = r'''
import importlib.abc, json, os, random, secrets, socket, subprocess, sys

def forbidden(*args, **kwargs):
    raise AssertionError('UNAUTHORIZED_SCIENCE_OR_OUTPUT')

class StaticOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        denied = {'torch', 'numpy', 'tensorflow', 'keras', 'h5py', 'psutil', 'pynvml'}
        if fullname.split('.')[0] in denied or fullname.startswith('cipher_lab.ciphers'):
            forbidden()
sys.meta_path.insert(0, StaticOnly())
for owner, names in ((os, ('urandom',)), (random, ('SystemRandom', '_urandom')),
                     (secrets, ('token_bytes', 'token_hex', 'token_urlsafe', 'randbits',
                                'randbelow', 'choice')),
                     (socket, ('socket', 'create_connection')),
                     (subprocess, ('Popen', 'run', 'check_output'))):
    for name in names:
        setattr(owner, name, forbidden)

def audit(event, args):
    if event == 'open':
        mode, flags = args[1:3]
        if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
            forbidden()
    if event in ('os.mkdir', 'os.remove', 'os.rename', 'os.system', 'subprocess.Popen',
                 'ctypes.dlopen', 'socket.__new__'):
        forbidden()
sys.addaudithook(audit)
from cipher_lab_plugins.innovation1.cli import main
raise SystemExit(main(['check', '--config', 'configs/innovation1-speck64-r7-matched-resnet.json']))
'''
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    base = Path.cwd().resolve()
    environment['PYTHONPATH'] = os.pathsep.join((str(base / 'src'), str(base / 'plugins'),
        str(base / 'tests'), *[p for p in sys.path if p.endswith('site-packages')]))
    with monkeypatch.context() as process:
        # Parent owner guard disables process spawning. Restore only this call;
        # the disposable child above installs its own stricter deny-by-import guard.
        process.setattr(subprocess, 'Popen', _POPEN)
        process.setattr(subprocess, 'run', _RUN)
        result = subprocess.run([sys.executable, '-B', '-c', script], cwd=base,
            env=environment, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['estimate']['forward_rows'] == 200524288
