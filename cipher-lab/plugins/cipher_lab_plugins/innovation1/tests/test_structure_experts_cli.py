"""Static deny-by-import child; native fake dispatch and saved-only reports."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from cipher_lab_plugins.innovation1 import application, cli, source
from cipher_lab_plugins.innovation1.structure_experts.config import EXPERIMENT, GPU_UUID, SLOTS
from cipher_lab_plugins.innovation1.tests.test_speck_compare_cli import NativeClock
from cipher_lab_plugins.innovation1.tests.test_structure_experts import RECIPE, Harness

from cipher_lab.artifacts import ArtifactError, RunStore

CONFIG = 'configs/innovation1-three-structure-experts.json'
_RUN, _POPEN = subprocess.run, subprocess.Popen


def test_newmethod_native_four_slots_entry_wall_policy_single_dispatch_and_reports(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    _native_loop(monkeypatch, tmp_path, capsys)


def _native_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                 capsys: pytest.CaptureFixture[str], *, corrupt_ledger: bool = False,
                 corrupt_best: bool = False) -> None:
    h = Harness(monkeypatch, tmp_path / 'fixture')
    clock = NativeClock(monkeypatch)
    claim, resources = RunStore.claim, application.make_resources
    root, calls = tmp_path / 'native', []
    artifact_reads: list[Path] = []
    bad_checkpoint_reads: list[Path] = []
    bad_checkpoint: Path | None = None

    def load(path: Path) -> Any:
        clock.wall = clock.utc = 2.
        return RECIPE

    def make(recipe: Any, **entry: Any) -> Any:
        assert recipe is RECIPE and entry['started_wall'] == 0.
        calls.append('resources')
        h.res = resources(recipe, **entry)
        return h.res

    def owner(path: Path, run_id: str, **kwargs: Any) -> Any:
        assert calls == ['resources'] and kwargs['model_slots'] == SLOTS
        calls.append('claim')
        h.store = claim(path, run_id, **kwargs)
        h.install(monkeypatch)
        if corrupt_ledger:
            payload = h.store.write_payload

            def corrupt(name: str, value: Any) -> str:
                ref = payload(name, value)
                path = h.store._data / ref
                raw = path.read_bytes()
                path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
                return ref

            monkeypatch.setattr(h.store, 'write_payload', corrupt)
        if corrupt_best:
            snapshot, path_open = h.store.write_snapshot, Path.open

            def corrupt_before_reload(value: Any) -> None:
                nonlocal bad_checkpoint
                snapshot(value)
                if (value['summary']['location'] == dict(phase='best-live-reload', expert='W')
                        and bad_checkpoint is None):
                    target = root / 'models' / run_id / 'W-best.pt'
                    raw = target.read_bytes()
                    target.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
                    assert target.stat().st_size == len(raw)
                    bad_checkpoint = target

            def track_bad_checkpoint(path: Path, *a: Any, **kw: Any) -> Any:
                if path == bad_checkpoint:
                    bad_checkpoint_reads.append(path)
                return path_open(path, *a, **kw)

            monkeypatch.setattr(h.store, 'write_snapshot', corrupt_before_reload)
            monkeypatch.setattr(Path, 'open', track_bad_checkpoint)
        return h.store

    def device(recipe: Any, gpu: str) -> None:
        assert recipe is RECIPE and gpu == GPU_UUID
        calls.append('device')

    monkeypatch.setattr(cli, 'load_config', load)
    monkeypatch.setattr(cli, 'official_experts', lambda *a: RECIPE)
    monkeypatch.setattr(application, 'official_experts', lambda *a: RECIPE)
    monkeypatch.setattr(cli, 'validate_experts_launch', lambda *a, **kw: None)
    monkeypatch.setattr(application, 'validate_experts_launch', lambda *a, **kw: None)
    monkeypatch.setattr(application, 'make_resources', make)
    monkeypatch.setattr(application, 'prepare_device', device)
    monkeypatch.setattr(source, 'source_identity', lambda: h.source)
    monkeypatch.setattr(RunStore, 'claim', owner)
    finish = cli._finish

    def finish_without_artifact_reads(*args: Any, **kwargs: Any) -> int:
        path_open = Path.open

        def guard(path: Path, *a: Any, **kw: Any) -> Any:
            if path.parent.name in ('payload', 'dataset') or path.suffix in ('.pt', '.npz'):
                artifact_reads.append(path)
                raise AssertionError('failed prefix must not read artifact bytes')
            return path_open(path, *a, **kw)

        if corrupt_ledger or corrupt_best:
            monkeypatch.setattr(Path, 'open', guard)
        return finish(*args, **kwargs)

    monkeypatch.setattr(cli, '_finish', finish_without_artifact_reads)
    code = cli.main(['run', '--config', CONFIG, '--root', str(root), '--id', RECIPE.run_id,
                     '--gpu-uuid', GPU_UUID])
    output = json.loads(capsys.readouterr().out)
    assert calls == ['resources', 'claim', 'device']
    saved = json.loads((h.store._data / 'run.json').read_bytes())
    if corrupt_best:
        assert bad_checkpoint is not None and bad_checkpoint_reads == [bad_checkpoint]
        assert saved['status'] == 'FAILED' and saved['summary']['reason'] == 'HASH_MISMATCH'
        progress = saved['summary']['progress']
        assert progress['location'] == dict(phase='best-live-reload', expert='W')
        assert [f['completed_dev_epochs'] for f in progress['fits']] == [10, 10, 10]
        assert saved['counts']['completed_optimizer_updates'] == 144000
        assert saved['counts']['completed_forward_rows'] == 648000
        assert h.gates == 0
    expected = 'FAILED' if corrupt_ledger or corrupt_best else 'SUCCEEDED'
    assert (output['scientific_status'], output['command_status'], output['report_status']) == (
        expected, expected, 'SAVED')
    assert code == (4 if corrupt_ledger or corrupt_best else 0)
    if corrupt_ledger or corrupt_best:
        assert artifact_reads == []
        assert output['artifact_integrity'] == 'FAILED'
        owner_reason = 'HASH_MISMATCH' if corrupt_best else 'SAVED_ARTIFACT_INTEGRITY_FAILED'
        assert output['scientific_reason'] == owner_reason
        for name in ('index.html', 'report.md'):
            text = (root / 'result' / RECIPE.run_id / name).read_text()
            assert text.count('10 个完整 DEV 点') == 3 and 'TRAIN 在线 BCE' in text
            # All 3×10×9 expert points; router is unreached for a first best-read failure.
            assert text.count('<circle ') == (270 if corrupt_best else 470)
            assert 'SEALED_FAILURE_JSON_PREFIX_ONLY' in text
            assert owner_reason in text and 'TEST 未保存' in text
            assert 'data-matrix="TEST"' not in text
    assert h.res.meter._policy.optimizer_updates == 144200
    assert h.res.meter._policy.forward_rows == 655875
    if corrupt_ledger or corrupt_best:
        assert saved['summary'].get('test') is None
        assert (saved['summary'].get('criteria') or {}).get('test_trend') is None
        assert json.loads((root / 'result' / RECIPE.run_id / 'source.json').read_bytes())[
            'run_sha256'] == h.store._frozen_sha
    # NativeClock uses the previous compare test date; entry anchoring must still be exact.
    assert saved['policy']['deadline_utc'] == (clock.now() - timedelta(seconds=2)
        + timedelta(seconds=28800)).isoformat()
    assert h.providers == ([] if corrupt_ledger or corrupt_best else ['SPECK', 'SIMON', 'PRESENT'])
    assert set(p.name for p in (root / 'result' / RECIPE.run_id).iterdir()) == {
        'index.html', 'report.md', 'source.json'}


def test_fix4_native_corrupt_ledger_saves_curve_prefix_without_reading_bad_artifact(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    _native_loop(monkeypatch, tmp_path, capsys, corrupt_ledger=True)


def test_round2_native_corrupt_best_before_first_reload_preserves_failed_json_prefix(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    _native_loop(monkeypatch, tmp_path, capsys, corrupt_best=True)


@pytest.mark.parametrize('reason', ['HASH_MISMATCH', 'READ_FAILED', 'SIZE_LIMIT'])
@pytest.mark.parametrize('phase,slot', [('best-live-reload', 'W-best'),
                                       ('router-final-save', 'router-final')])
def test_round2_checkpoint_read_fault_seal_reports_only_json_without_artifact_reads(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str], reason: str, phase: str, slot: str) -> None:
    from hashlib import sha256

    h = Harness(monkeypatch, tmp_path)
    raw = b'artificial-checkpoint'
    ref = h.store.write_model(slot, raw)
    checkpoint = tmp_path / 'models' / RECIPE.run_id / f'{slot}.pt'
    h.store._failure_evidence_key = 'progress'
    h.store.write_snapshot(dict(summary=dict(progress=dict(location=dict(phase=phase)))))
    if reason == 'HASH_MISMATCH':
        checkpoint.write_bytes(b'X' + raw[1:])
    path_open = Path.open

    def unreadable(path: Path, *a: Any, **kw: Any) -> Any:
        if path == checkpoint:
            raise PermissionError('artificial unreadable checkpoint')
        return path_open(path, *a, **kw)

    with monkeypatch.context() as fault:
        if reason == 'READ_FAILED':
            fault.setattr(Path, 'open', unreadable)
        with pytest.raises(ArtifactError, match=f'^{reason}$'):
            h.store.read_model(ref, sha256(raw).hexdigest(), 1 if reason == 'SIZE_LIMIT' else 128)
    sealed = (h.store._data / 'run.json').read_bytes()
    saved = json.loads(sealed)
    assert saved['status'] == 'FAILED' and saved['summary']['reason'] == reason
    artifact_reads: list[Path] = []

    def json_only(path: Path, *a: Any, **kw: Any) -> Any:
        if path.suffix in ('.pt', '.npz') or path.parent.name == 'payload':
            artifact_reads.append(path)
            raise AssertionError('sealed read failure must not reread artifact bytes')
        return path_open(path, *a, **kw)

    monkeypatch.setattr(Path, 'open', json_only)
    assert cli._finish(h.store, tmp_path, RECIPE.run_id, resources=h.res) == 4
    result = json.loads(capsys.readouterr().out)
    assert result['scientific_status'] == result['command_status'] == 'FAILED'
    assert result['artifact_integrity'] == 'FAILED' and result['scientific_reason'] == reason
    assert result['report_status'] == 'SAVED' and artifact_reads == []
    assert (h.store._data / 'run.json').read_bytes() == sealed
    assert set(p.name for p in h.store._result.iterdir()) == {
        'index.html', 'report.md', 'source.json'}
    text = (h.store._result / 'index.html').read_text()
    assert 'SEALED_FAILURE_JSON_PREFIX_ONLY' in text and reason in text
    assert 'TEST 未保存' in text and 'data-matrix="TEST"' not in text


@pytest.mark.parametrize('reason,phase,old_method', [
    ('HASH_MISMATCH', 'construction', False), ('READ_FAILED', 'pool-source-verify', False),
    ('SIZE_LIMIT', 'best-save', False), ('HASH_MISMATCH', None, False),
    *[(reason, 'best-live-reload', False) for reason in (
        'INVALID_REFERENCE', 'INVALID_SHA256', 'INVALID_BUDGET', 'INVALID_JSON', 'INVALID_SCHEMA',
        'UNSAFE_PATH', 'OWNERSHIP_LOST', 'WRITE_FAILED', 'UNKNOWN_READ_FAILURE')],
    *[(reason, 'best-live-reload', True) for reason in (
        'HASH_MISMATCH', 'READ_FAILED', 'SIZE_LIMIT')],
])
def test_round2_read_prefix_rejects_other_phases_reasons_and_old_methods(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str], reason: str, phase: str | None,
        old_method: bool) -> None:
    from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE

    h = Harness(monkeypatch, tmp_path)
    ref = h.store.write_payload('bad-ledger', dict(value=1))
    target = h.store._data / ref
    raw = target.read_bytes()
    target.write_bytes(b'X' + raw[1:])
    h.store.finalize(dict(status='FAILED', recipe=COMPARE.to_dict() if old_method
        else RECIPE.to_dict(), summary=dict(reason=reason,
            progress=dict(location=dict(phase=phase)))))
    artifact_reads: list[Path] = []
    path_open = Path.open

    def guard(path: Path, *a: Any, **kw: Any) -> Any:
        if path.parent.name == 'payload':
            artifact_reads.append(path)
            raise AssertionError('unapproved prefix must retain byte verification')
        return path_open(path, *a, **kw)

    monkeypatch.setattr(Path, 'open', guard)
    assert cli._finish(h.store, tmp_path, RECIPE.run_id, resources=h.res) == 6
    result = json.loads(capsys.readouterr().out)
    assert result['scientific_reason'] == reason and result['artifact_integrity'] == 'FAILED'
    assert result['report_status'] == 'FAILED' and not result['report_files_written']
    assert artifact_reads == [target]
    assert not list(h.store._result.iterdir())


@pytest.mark.parametrize('reason', ['SAVED_ARTIFACT_INTEGRITY_FAILED', 'HASH_MISMATCH',
                                    'READ_FAILED', 'SIZE_LIMIT'])
@pytest.mark.parametrize('case', ['success', 'other-failure', 'stopped', 'unsealed',
                                  'tampered-seal', 'expired', 'render-failure'])
def test_fix4_prefix_exception_requires_verified_failed_owner_reason_and_budget(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str], case: str, reason: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import report

    h = Harness(monkeypatch, tmp_path)
    if case == 'other-failure':
        h.fault = 'update'
        h.run()
    elif case != 'unsealed':
        status = {'success': 'SUCCEEDED', 'stopped': 'STOPPED'}.get(case, 'FAILED')
        h.store.finalize(dict(status=status, recipe=RECIPE.to_dict(), summary=dict(reason=reason,
                progress=dict(location=dict(phase='best-live-reload', expert='W')))))
    if case == 'tampered-seal':
        path = h.store._data / 'run.json'
        path.write_bytes(path.read_bytes().replace(b'"status":"FAILED"', b'"status":"STOPPED"'))
    if case == 'expired':
        h.wall += 28800
    verified: list[str] = []
    rendered: list[str] = []

    def verify(*args: Any) -> Any:
        verified.append('bytes')
        raise ValueError('fake corrupt artifact')

    def broken(saved: Any) -> Any:
        rendered.append('json')
        raise ValueError('fake report failure')

    monkeypatch.setattr(cli, '_verified_artifacts', verify)
    monkeypatch.setattr(report, 'render', broken)
    assert cli._finish(h.store, tmp_path, RECIPE.run_id, resources=h.res) != 0
    result = json.loads(capsys.readouterr().out)
    assert result['report_status'] != 'SAVED'
    assert not list((tmp_path / 'result' / RECIPE.run_id).iterdir())
    assert verified == (['bytes'] if case in ('success', 'other-failure', 'stopped') else [])
    assert rendered == (['json'] if case == 'render-failure' else [])
    if case == 'render-failure':
        assert (result['scientific_reason'], result['artifact_integrity'], result['reason']) == (
            reason, 'FAILED', 'REPORT_FAILED')
    elif case in ('unsealed', 'tampered-seal'):
        assert result['scientific_status'] == 'UNKNOWN'
    elif case == 'expired':
        assert result['command_status'] == 'STOPPED'


def test_experts_independent_resource_policy_and_entry_origin(
        monkeypatch: pytest.MonkeyPatch) -> None:
    clock = NativeClock(monkeypatch)
    clock.wall = clock.utc = 2.
    res = application.make_resources(EXPERIMENT, started_at=clock.now() - timedelta(seconds=2),
                                     started_wall=0.)
    res.check()
    assert res.meter._policy.optimizer_updates == 144200
    assert res.meter._policy.forward_rows == 821359899
    assert res.meter._policy.real_blocks == 1572864
    assert res.snapshot()['wall_elapsed_seconds'] == 2.


def test_experts_closure_obligatory_all_seven_modules() -> None:
    identity = source.source_identity()
    assert {k.rsplit('/', 1)[-1] for k in identity if '/structure_experts/' in k} == {
        '__init__.py', 'config.py', 'data.py', 'runtime.py', 'routing.py',
        'training.py', 'report.py'}


@pytest.mark.parametrize('fault', ['', 'partial', 'router-update'])
def test_savedonly_report_actual_matrix_curves_equivalence_thresholds_and_escape(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.report import render

    h = Harness(monkeypatch, tmp_path, fault)
    saved = h.run()
    saved.update(run_ref=f'data/{RECIPE.run_id}/run.json', run_sha256='c' * 64)
    saved['summary']['launch']['note'] = '<script>alert(1)</script>'
    before = deepcopy(saved)

    def forbid(*a: Any, **kw: Any) -> Any:
        pytest.fail('saved renderer performed file/science access')

    monkeypatch.setattr(Path, 'open', forbid)
    monkeypatch.setattr(application, 'make_resources', forbid)
    files = render(saved)
    assert saved == before and set(files) == {'report.md', 'index.html', 'source.json'}
    text = files['index.html'].decode()
    assert '<script>' not in text and '&lt;script&gt;' in text
    assert '方法流程' in text and '3×3' in text and 'TRAIN 在线 BCE' in text
    assert '.001' in text and '.0005' in text and '显著性' in text
    assert '同映射' in text and '预测完全相同' in text
    assert text.count('<circle ') == (sum(len(f['curves'])
        for f in saved['summary']['fits']) * 9 + len(saved['summary']['router']['curve']))
    if fault:
        assert 'TEST 未保存' in text and '0.00%' not in text
    else:
        assert text.count('data-matrix=') == 2
        assert 'remember' not in text  # no unsupported generalization claim
    assert json.loads(files['source.json']) == dict(schema=1, run_id=RECIPE.run_id,
        run_ref=f'data/{RECIPE.run_id}/run.json', run_sha256='c' * 64)
    invalid = deepcopy(saved)
    invalid['status'] = 'SUCCEEDED'
    invalid['summary']['test'] = None
    with pytest.raises(ValueError, match='EXPERTS_REPORT_INCOMPLETE'):
        render(invalid)


@pytest.mark.parametrize('status', ['RUNNING', 'STOPPED', 'FAILED'])
def test_fix1_non_success_renderer_never_exposes_test_matrix_or_trend(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.report import render

    h = Harness(monkeypatch, tmp_path)
    saved = h.run()
    saved.update(status=status, run_ref=f'data/{RECIPE.run_id}/run.json', run_sha256='c' * 64)
    saved['summary']['test']['sentinel'] = 'UNPUBLISHED_TEST_SENTINEL'
    saved['summary']['criteria']['test_trend']['sentinel'] = 'UNPUBLISHED_TREND_SENTINEL'
    before = deepcopy(saved)
    files = render(saved)
    for name in ('index.html', 'report.md'):
        text = files[name].decode()
        assert 'UNPUBLISHED_TEST_SENTINEL' not in text
        assert 'UNPUBLISHED_TREND_SENTINEL' not in text
        assert 'TEST 未保存' in text and 'data-matrix="TEST"' not in text
    assert saved == before


def test_report_storage_prefix_not_claimed_notstarted(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.report import render

    saved = dict(run_id=RECIPE.run_id, run_ref=f'data/{RECIPE.run_id}/run.json',
        run_sha256='d' * 64, recipe=RECIPE.to_dict(), status='FAILED',
        summary=dict(reason='WRITE_FAILED', progress={}))
    text = render(saved)['index.html'].decode()
    assert '证据未保留/未保存' in text and '未启动' not in text


def test_fix3_saved_history_report_lists_scope_unknown_and_namespace_without_io(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.report import render

    saved = dict(run_id=RECIPE.run_id, run_ref=f'data/{RECIPE.run_id}/run.json',
        run_sha256='d' * 64, recipe=RECIPE.to_dict(), status='FAILED',
        summary=dict(reason='PARTIAL', historical_costs=dict(sources=[dict(
            source_namespace='HISTORY_NAMESPACE_SENTINEL', reused_tasks=['SIMON', 'PRESENT'],
            data=dict(status='RECORDED', completed_real_blocks=96048),
            training=dict(status='UNKNOWN', completed_optimizer_updates=None))])))

    def forbid(*a: Any, **kw: Any) -> Any:
        pytest.fail('history report performed IO')

    monkeypatch.setattr(Path, 'open', forbid)
    text = render(saved)['index.html'].decode()
    assert '历史数据/训练成本' in text and 'HISTORY_NAMESPACE_SENTINEL' in text
    assert '96048' in text and 'UNKNOWN' in text
    assert '不分摊' in text and '重叠' in text
    assert RECIPE.namespace in text


def test_experts_native_report_failure_nonzero_preserves_scientific_terminal(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1.structure_experts import report

    h = Harness(monkeypatch, tmp_path)
    assert h.run()['status'] == 'SUCCEEDED'

    def fail(saved: Any) -> Any:
        raise ValueError('fake report failure')

    monkeypatch.setattr(report, 'render', fail)
    assert cli._finish(h.store, tmp_path, RECIPE.run_id, resources=h.res) == 6
    result = json.loads(capsys.readouterr().out)
    assert result['scientific_status'] == 'SUCCEEDED'
    assert (result['command_status'], result['report_status'], result['reason']) == (
        'FAILED', 'FAILED', 'REPORT_FAILED')


def test_experts_native_config_elapsed_before_claim_even_if_utc_backsteps(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    clock = NativeClock(monkeypatch)
    root = tmp_path / 'unclaimed'

    def path_check(path: Path) -> Path:
        if path == root:
            clock.wall, clock.utc = 28800., 28797.
        return path

    def forbid(*a: Any, **kw: Any) -> Any:
        pytest.fail('expired native entry claimed output')

    monkeypatch.setattr(cli, 'validate_experts_launch', lambda *a, **kw: None)
    monkeypatch.setattr(source, 'no_reparse', path_check)
    monkeypatch.setattr(RunStore, 'claim', forbid)
    assert cli.main(['run', '--config', CONFIG, '--root', str(root), '--id', RECIPE.run_id,
                     '--gpu-uuid', GPU_UUID]) == 3
    result = json.loads(capsys.readouterr().out)
    assert result['reason'] == 'WALL_LIMIT' and result['scientific_status'] == 'UNKNOWN'
    assert not root.exists()


def test_static_check_child_fails_closed_science_entropy_probe_network_and_writes(
        monkeypatch: pytest.MonkeyPatch) -> None:
    script = r'''
import importlib.abc, json, os, random, secrets, socket, subprocess, sys

def forbid(*a, **kw):
    raise AssertionError('UNAUTHORIZED_SCIENCE_OR_OUTPUT')
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        denied = {'torch','numpy','tensorflow','keras','psutil','pynvml','h5py'}
        if (fullname.split('.')[0] in denied
                or fullname.startswith('cipher_lab.ciphers')):
            forbid()
sys.meta_path.insert(0, Guard())
for owner, names in ((os, ('urandom',)), (random, ('SystemRandom','_urandom')),
    (secrets, ('token_bytes','token_hex','token_urlsafe','randbits','randbelow','choice')),
    (socket, ('socket','create_connection')), (subprocess, ('Popen','run','check_output'))):
    for name in names:
        setattr(owner, name, forbid)
def audit(event, args):
    if event == 'open':
        mode, flags = args[1:3]
        if ((isinstance(mode, str) and any(c in mode for c in 'wax+'))
                or isinstance(flags, int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT)):
            forbid()
    if event in ('os.mkdir','os.remove','os.rename','os.system','subprocess.Popen',
                 'ctypes.dlopen','socket.__new__'):
        forbid()
sys.addaudithook(audit)
from cipher_lab_plugins.innovation1.cli import main
raise SystemExit(main(['check','--config','configs/innovation1-three-structure-experts.json']))
'''
    base = Path.cwd().resolve()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH'] = os.pathsep.join((str(base / 'src'), str(base / 'plugins'),
        *[p for p in sys.path if p.endswith('site-packages')]))
    with monkeypatch.context() as process:
        process.setattr(subprocess, 'Popen', _POPEN)
        process.setattr(subprocess, 'run', _RUN)
        result = subprocess.run([sys.executable, '-B', '-c', script], cwd=base, env=env,
                                text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    estimate = json.loads(result.stdout)['estimate']
    assert (estimate['optimizer_updates'], estimate['forward_rows'], estimate['real_blocks']) == (
        144200, 821359899, 1572864)
