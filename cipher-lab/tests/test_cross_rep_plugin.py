"""Artificial protocol, subprocess isolation, CLI delivery and tamper tests for cross_rep."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
CONFIG_DIR = ROOT / 'configs' / 'cross-rep'
EXPECTED_CONFIGS = (
    'skinny-r7-screen.json',
    'skinny-r8-screen.json',
    'present-r7.json',
    'skinny-r7.json',
    'simon-r13.json',
    'simeck-r16.json',
    'speck-r7.json',
    'cham-r25.json',
)


@pytest.mark.parametrize('filename', EXPECTED_CONFIGS)
def test_static_configs_parse_and_reject_mutations(filename: str) -> None:
    from cipher_lab_plugins.cross_rep import config

    raw = json.loads((CONFIG_DIR / filename).read_text(encoding='utf-8'))
    cfg = config.parse(raw)
    assert cfg.method == cfg.namespace == config.METHOD
    assert cfg.modes == ('R0', 'R0+', 'R1', 'R2', 'R3')
    assert cfg.device == 'cuda:0'
    assert cfg.train % cfg.batch == 0 and cfg.train % 2 == 0
    assert cfg.dev % 2 == 0 and cfg.test % 2 == 0

    for key in raw:
        with pytest.raises(ValueError):
            config.parse({k: v for k, v in raw.items() if k != key})
    for bad in (
        {'extra': 1},
        {'device': 'cpu'},
        {'modes': ['R0', 'R1']},
        {'train': raw['train'] + 1},
        {'batch': raw['train'] + 2},
        {'epochs': 100},
        {'lr': 0.1},
        {'weight_decay': 0.0},
        {'init_seed': (1 << 63) - 1},
        {'init_seed': True},
        {'rounds': 999},
    ):
        with pytest.raises(ValueError):
            config.parse(raw | bad)
    if filename == 'skinny-r7-screen.json':
        with pytest.raises(ValueError, match='INVALID_CROSS_REP_OFFICIAL_BUDGET'):
            config.parse(raw | {'cipher': 'PRESENT', 'rounds': 7})


@pytest.mark.parametrize('filename', EXPECTED_CONFIGS)
def test_subprocess_check_blocks_science_imports_writes_and_processes(filename: str) -> None:
    child = r'''
import importlib.abc, os, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        head = fullname.split('.')[0]
        if (head in {'torch', 'numpy', 'subprocess', 'multiprocessing', 'secrets'}
                or fullname.startswith(('cipher_lab.ciphers', 'cipher_lab.execution',
                                        'cipher_lab.models', 'cipher_lab.data',
                                        'cipher_lab.training.', 'cipher_lab_plugins.innovation1',
                                        'cipher_lab_plugins.arx_pairs'))
                or fullname in {'cipher_lab.training',
                                'cipher_lab_plugins.cross_rep.training',
                                'cipher_lab_plugins.cross_rep.model',
                                'cipher_lab_plugins.cross_rep.representations',
                                'cipher_lab_plugins.cross_rep.oracles',
                                'cipher_lab_plugins.cross_rep.report',
                                'cipher_lab_plugins.cross_rep.device_gate'}):
            raise AssertionError('FORBIDDEN_IMPORT:' + fullname)
sys.meta_path.insert(0, Guard())
def no_entropy(*args, **kwargs):
    raise AssertionError('FORBIDDEN_ENTROPY')
os.urandom = no_entropy
def audit(event, args):
    if event == 'open':
        mode, flags = args[1:3]
        if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
            raise AssertionError('FORBIDDEN_WRITE')
    if event.startswith(('subprocess.', 'os.system', 'os.fork', 'os.exec', 'socket.')):
        raise AssertionError('FORBIDDEN_PROCESS:' + event)
sys.addaudithook(audit)
from cipher_lab.cli import main
raise SystemExit(main(['--plugin', 'cipher_lab_plugins.cross_rep.application',
                       'check', '--config', sys.argv[1]]))
'''
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'plugins'}",
    )
    result = subprocess.run(
        [sys.executable, '-c', child, str(CONFIG_DIR / filename)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert 'cross-rep check ok:' in result.stdout


def test_remote_root_boundary_and_device_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from cipher_lab_plugins.cross_rep import application, device_gate

    assert application.validate_output_root(
        Path(r'G:\lxy\cross-rep-01'),
        enforce_windows_boundary=True,
        check_filesystem=False,
    ) == Path(r'G:\lxy\cross-rep-01')
    for bad in (Path(r'G:\lxy'), Path(r'G:\other\run'), Path(r'C:\lxy\run'), Path('rel/path')):
        with pytest.raises(ValueError, match='CROSS_REP_ROOT_OUTSIDE_BOUNDARY'):
            application.validate_output_root(
                bad, enforce_windows_boundary=True, check_filesystem=False
            )
    with pytest.raises(ValueError, match='CROSS_REP_UNSAFE_ROOT'):
        application.validate_output_root(
            Path(r'G:\lxy\..\other'),
            enforce_windows_boundary=True,
            check_filesystem=False,
        )

    # Reject existing root when fresh root is required.
    with pytest.raises(ValueError, match='CROSS_REP_ROOT_ALREADY_EXISTS'):
        application.validate_output_root(
            tmp_path, enforce_windows_boundary=False, require_fresh_root=True
        )

    # Reject real symlink directory.
    target = tmp_path / 'outside'
    target.mkdir()
    link = tmp_path / 'linked'
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match='CROSS_REP_UNSAFE_ROOT'):
        application.validate_output_root(
            link, enforce_windows_boundary=False, require_fresh_root=False
        )

    # Reject simulated Windows NTFS junction (FILE_ATTRIBUTE_REPARSE_POINT = 0x400).
    junction = tmp_path / 'junction'
    junction.mkdir()
    orig_lstat = Path.lstat

    def fake_lstat(self: Path) -> Any:
        info = orig_lstat(self)
        if self == junction:
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
        return info

    monkeypatch.setattr(Path, 'lstat', fake_lstat)
    with pytest.raises(ValueError, match='CROSS_REP_UNSAFE_ROOT'):
        application.validate_output_root(
            junction, enforce_windows_boundary=False, require_fresh_root=False
        )
    monkeypatch.setattr(Path, 'lstat', orig_lstat)

    gate = Mock(side_effect=RuntimeError('CROSS_REP_DEVICE_DENIED'))
    monkeypatch.setattr(device_gate, 'check_device', gate)
    args = ['--config', str(CONFIG_DIR / 'present-r7.json')]
    assert application.main(['check', *args]) == 0
    gate.assert_not_called()
    assert application.main(['run', *args, '--root', '.', '--id', 'cross-rep-denied']) == 4
    gate.assert_called_once_with()


def test_device_gate_allows_verified_desktop_and_rejects_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from cipher_lab_plugins.cross_rep import device_gate

    uuid = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', uuid)

    def make_runner(free_mib: int, util: int, apps: list[str]) -> Any:
        def fake_run(cmd: list[str], **_kw: Any) -> Any:
            if '--query-gpu=' in cmd[3]:
                stdout = f'0, {uuid}, {free_mib}, {util}\n'
            else:
                stdout = '\n'.join(apps) + ('\n' if apps else '')
            return SimpleNamespace(returncode=0, stdout=stdout, stderr='')

        return fake_run

    verified_apps = [
        f'{uuid}, 27060, C:\\Windows\\explorer.exe',
        f'{uuid}, 25020, '
        r'C:\Windows\SystemApps\ShellExperienceHost_cw5n1h2txyewy\ShellExperienceHost.exe',
        f'{uuid}, 51340, '
        r'C:\Program Files\WindowsApps\Microsoft.YourPhone_1.25072.81.0_x64__8wekyb3d8bbwe'
        r'\PhoneExperienceHost.exe',
        f'{uuid}, 19704, F:\\uuRemote\\GameViewer\\bin\\GameViewerServer.exe',
        f'{uuid}, 55480, '
        r'C:\Users\1304Lijinlin\AppData\Local\Kingsoft\WPS Office\12.1.0.30321'
        r'\office6\promecefpluginhost.exe',
    ]
    monkeypatch.setattr(subprocess, 'run', make_runner(41840, 12, verified_apps))
    rec = device_gate.check_device()
    assert rec == {
        'physical_index': 0,
        'uuid': uuid,
        'free_mib': 41840,
        'utilization_pct': 12,
    }

    with_python = verified_apps + [f'{uuid}, 1828, C:\\Python313\\python.exe']
    for free_mib, util, apps in (
        (41840, 12, with_python),
        (41840, 32, verified_apps),
        (23999, 5, verified_apps),
    ):
        monkeypatch.setattr(subprocess, 'run', make_runner(free_mib, util, apps))
        with pytest.raises(RuntimeError, match='CROSS_REP_DEVICE_DENIED'):
            device_gate.check_device()


def test_device_gate_allows_gpu1_and_windows_pid4_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from cipher_lab_plugins.cross_rep import device_gate

    gpu1_uuid = 'GPU-f80e8056-5b1a-a0c7-9b34-fb86b20206d5'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', gpu1_uuid)

    def make_runner(idx: int, uuid: str, free_mib: int, util: int, apps: list[str]) -> Any:
        def fake_run(cmd: list[str], **_kw: Any) -> Any:
            assert cmd[1:3] == ['-i', str(idx)]
            if '--query-gpu=' in cmd[3]:
                stdout = f'{idx}, {uuid}, {free_mib}, {util}\n'
            else:
                stdout = '\n'.join(apps) + ('\n' if apps else '')
            return SimpleNamespace(returncode=0, stdout=stdout, stderr='')

        return fake_run

    gpu1_apps = [
        f'{gpu1_uuid}, 4, [Insufficient Permissions]',
        f'{gpu1_uuid}, 12748, C:\\Windows\\explorer.exe',
        f'{gpu1_uuid}, 5296, '
        r'C:\Windows\SystemApps\Microsoft.LockApp_cw5n1h2txyewy\LockApp.exe',
        f'{gpu1_uuid}, 26968, '
        r'C:\Windows\SystemApps\MicrosoftWindows.Client.CBS_cw5n1h2txyewy\TextInputHost.exe',
        f'{gpu1_uuid}, 28496, C:\\Windows\\System32\\LogonUI.exe',
    ]
    monkeypatch.setattr(subprocess, 'run', make_runner(1, gpu1_uuid, 48370, 0, gpu1_apps))
    rec = device_gate.check_device()
    assert rec == {
        'physical_index': 1,
        'uuid': gpu1_uuid,
        'free_mib': 48370,
        'utilization_pct': 0,
    }

    # Non-PID-4 [Insufficient Permissions] and unknown compute processes must be rejected.
    bad_pid = gpu1_apps + [f'{gpu1_uuid}, 9999, [Insufficient Permissions]']
    bad_python = gpu1_apps + [f'{gpu1_uuid}, 59376, C:\\Python313\\python.exe']
    for apps in (bad_pid, bad_python):
        monkeypatch.setattr(subprocess, 'run', make_runner(1, gpu1_uuid, 48370, 0, apps))
        with pytest.raises(RuntimeError, match='CROSS_REP_DEVICE_DENIED'):
            device_gate.check_device()

    # Mismatched physical_index / uuid pair must be rejected by validate_record.
    with pytest.raises(ValueError, match='INVALID_CROSS_REP_DEVICE_RECORD'):
        device_gate.validate_record({
            'physical_index': 0,
            'uuid': gpu1_uuid,
            'free_mib': 48370,
            'utilization_pct': 0,
        })

    # Unknown GPU UUID in CUDA_VISIBLE_DEVICES must be rejected.
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-00000000-0000-0000-0000-000000000000')
    with pytest.raises(RuntimeError, match='CROSS_REP_DEVICE_DENIED'):
        device_gate.check_device()


def test_scalar_oracle_adapter_word_packing_and_key_masks() -> None:
    from cipher_lab_plugins.cross_rep.oracles import _scalar_word_adapter

    seen: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []

    def fake_encrypt(
        points: tuple[int, ...], key_words: tuple[int, ...], rounds: int
    ) -> tuple[int, ...]:
        seen.append((points, key_words, rounds))
        return (points[0] ^ key_words[0] ^ rounds,)

    adapter = _scalar_word_adapter(fake_encrypt, key_words=3, last_word_mask=0xFFFF)
    state = np.array([[0x11223344, 0x55667788]], dtype=np.uint32)
    keys = np.array([[0x01020304, 0x05060708, 0xAABBCCDD, 0xEEFF0011]], dtype=np.uint32)
    out = adapter(state, keys, 7)
    assert out.dtype == np.uint32 and out.shape == (1, 2)
    assert seen == [((0x1122334455667788,), (0x01020304, 0x05060708, 0x0000CCDD), 7)]
    expected_block = 0x1122334455667788 ^ 0x01020304 ^ 7
    assert int(out[0, 0]) == (expected_block >> 32)
    assert int(out[0, 1]) == (expected_block & 0xFFFFFFFF)


def test_paired_statistics_mcnemar_and_intervals() -> None:
    from cipher_lab_plugins.cross_rep.training import paired_summary

    labels = np.array([[1], [1], [1], [1], [0], [0], [0], [0]], dtype=np.uint8)
    base_logits = np.array([[1.], [1.], [-1.], [-1.], [-1.], [-1.], [1.], [1.]], dtype=np.float64)
    treat_logits = np.array([[2.], [2.], [2.], [-1.], [-2.], [-2.], [-2.], [-2.]], dtype=np.float64)

    result = paired_summary(base_logits, treat_logits, labels)
    assert result['accuracy_pp'] == pytest.approx(37.5)
    assert result['correctness']['treatment_only'] == 3
    assert result['correctness']['baseline_only'] == 0
    assert result['mcnemar_chi2_cc'] == pytest.approx((abs(3 - 0) - 1) ** 2 / 3)
    assert result['bce_paired_mean_se'] is not None and result['bce_m2'] >= 0.0
    lo, hi = result['accuracy_pp_ci95']
    assert lo < result['accuracy_pp'] < hi
    assert result['bce'] < 0.0


def _install_fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    device_fail_on: int | None = None,
    late_source_drift: bool = False,
) -> dict[str, int]:
    import torch
    from cipher_lab_plugins.cross_rep import application, device_gate, oracles, training

    counters = {'device_calls': 0, 'test_predicts': 0}

    def fake_oracle(state: Any, keys: Any, rounds: int) -> Any:
        return np.bitwise_xor(state, keys[:, : state.shape[1]] ^ state.dtype.type(rounds))

    def fake_device_check() -> dict[str, object]:
        counters['device_calls'] += 1
        if device_fail_on is not None and counters['device_calls'] == device_fail_on:
            raise RuntimeError('CROSS_REP_DEVICE_DENIED')
        return {
            'physical_index': 0,
            'uuid': 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7',
            'free_mib': 40000,
            'utilization_pct': 5,
        }

    def fake_train_batch(
        model: Any,
        optimizer: Any,
        x: Any,
        y: Any,
        meter: Any,
        *,
        lr: float,
        **_kw: Any,
    ) -> float:
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', int(y.shape[0]))
        with torch.no_grad():
            for param in model.parameters():
                param.add_(1e-4)
                break
        meter.complete('forward_rows', int(y.shape[0]))
        meter.complete('optimizer_updates', 1)
        meter.check()
        return 0.65 - 0.01 * lr

    def fake_predict(model: Any, bits: Any, encode_fn: Any, meter: Any, eval_batch: int) -> Any:
        counters['test_predicts'] += 1
        out = []
        for start in range(0, len(bits), eval_batch):
            section = bits[start : start + eval_batch]
            meter.reserve('forward_rows', len(section))
            encoded = encode_fn(torch.tensor(section, dtype=torch.float32))
            assert encoded.shape == (len(section), model.channels_in, model.length)
            score = encoded.mean(dim=(1, 2), keepdim=False).reshape(-1, 1).double().numpy()
            meter.complete('forward_rows', len(section))
            out.append(score)
            meter.check()
        return np.concatenate(out)

    monkeypatch.setattr(training, '_INTER_ARM_COOLDOWN_SECONDS', 0.0)
    monkeypatch.setattr(device_gate, 'check_device', fake_device_check)
    monkeypatch.setattr(oracles, 'build_oracle', lambda _cipher: fake_oracle)
    monkeypatch.setattr(training, '_make_optimizer', lambda _model, _cfg: object())
    monkeypatch.setattr(training, '_train_batch', fake_train_batch)
    monkeypatch.setattr(training, '_predict_panel', fake_predict)

    if late_source_drift:
        orig_source = application._source

        def drifting_source() -> dict[str, str]:
            snap = orig_source()
            # Trigger drift during the final post-TEST guard (after 10 DEV + 5 TEST predicts).
            if counters['test_predicts'] >= 15:
                snap = dict(snap)
                snap['cipher_lab_plugins/cross_rep/training.py'] = '0' * 64
            return snap

        monkeypatch.setattr(application, '_source', drifting_source)
    return counters


def test_cli_full_success_writes_three_report_files_and_preserves_rng(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import secrets

    import torch
    from cipher_lab_plugins.cross_rep import application, config, report
    from cipher_lab_plugins.innovation1 import resources

    from cipher_lab.artifacts import read_saved

    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1024)

    base = json.loads((CONFIG_DIR / 'simon-r13.json').read_text(encoding='utf-8'))
    cfg = replace(
        config.parse(base),
        device='cuda:0',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=2,
    )
    monkeypatch.setattr(application, 'load_config', lambda _p: cfg)
    monkeypatch.setattr(secrets, 'token_bytes', lambda n: bytes(range(n)))
    # Redirect CUDA hooks on CPU-only test host while keeping real cuda:0 admission path.
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda _d: Mock(total_memory=48 * 1024**3)
    )
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda _f, _d: None)
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_a, **_kw: self)
    orig_tensor = torch.tensor

    def cpu_tensor(data: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs['device'] = 'cpu'
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    _install_fake_runtime(monkeypatch)

    rng_before = torch.random.get_rng_state().clone()
    rc = application.main([
        'run',
        '--config',
        str(CONFIG_DIR / 'simon-r13.json'),
        '--root',
        str(tmp_path),
        '--id',
        'cross-rep-cli-ok',
    ])
    rng_after = torch.random.get_rng_state()
    assert rc == 0
    assert 'CROSS_REP_FINAL_BUDGET_OK' in capsys.readouterr().out
    assert torch.equal(rng_before, rng_after)

    res_dir = tmp_path / 'result' / 'cross-rep-cli-ok'
    assert {p.name for p in res_dir.iterdir()} == {'report.md', 'index.html', 'source.json'}
    saved = read_saved(tmp_path, 'cross-rep-cli-ok')
    assert saved['status'] == 'SUCCEEDED'
    report.verify_saved(saved, cfg)

    # Tamper audit checks: every critical mutation must be rejected by verify_saved.
    tamper_cases: list[Any] = [
        lambda s: s['summary'].pop('frozen_before_test'),
        lambda s: s['summary'].pop('panels'),
        lambda s: [f.pop('trunk_readout_sha256') for f in s['summary']['fits']],
        lambda s: s['summary']['fits'][0].__setitem__('best_epoch', 99),
        lambda s: s['summary']['test']['SIMON']['pairwise']['R1_minus_R0'].__setitem__(
            'accuracy_pp', 99.0
        ),
        lambda s: s['counts'].__setitem__('completed_forward_rows', 0),
        lambda s: (
            s['summary']['test']['SIMON'].__setitem__(
                'correctness_ref', 'dataset/SIMON-train.npz'
            ),
            s['summary']['test']['SIMON'].__setitem__(
                'correctness_sha256', s['artifacts']['dataset/SIMON-train.npz']['sha256']
            ),
        ),
        lambda s: s['summary']['test']['SIMON']['modes']['R0'].__setitem__('accuracy', 1.1),
        lambda s: s['summary']['test']['SIMON']['pairwise']['R1_minus_R0'].__setitem__(
            'bce_ci95', [10.0, -10.0]
        ),
        lambda s: s['summary']['test']['SIMON']['pairwise']['R1_minus_R0'].__setitem__(
            'bce_m2', -1.0
        ),
        lambda s: s['summary']['test']['SIMON']['pairwise']['R1_minus_R0'].pop('bce_sum'),
        lambda s: s['summary']['test']['SIMON']['pairwise']['R1_minus_R0'].pop(
            'bce_paired_mean_se'
        ),
        lambda s: s['summary']['task'].__setitem__('rounds', 99),
        lambda s: s['summary']['task'].__setitem__('difference', [0, 1]),
        lambda s: s['summary']['test']['SIMON'].__setitem__(
            'no_signal_flag', not s['summary']['test']['SIMON']['no_signal_flag']
        ),
        lambda s: s['summary'].__setitem__('run_id', 'other-run'),
        lambda s: s['summary'].__setitem__('recipe_sha256', '0' * 64),
        lambda s: s['summary'].__setitem__('backend', 'unknown'),
        lambda s: s['summary']['test']['SIMON']['modes']['R0'].__setitem__('tpr', 2.0),
        lambda s: s['summary']['test']['SIMON']['modes']['R0'].pop('tnr'),
        lambda s: s['summary']['test']['SIMON']['modes']['R0'].__setitem__('wilson95', [0.0, 1.0]),
        lambda s: s['summary']['fits'][0]['curves'][0].__setitem__('train_bce', -0.1),
        lambda s: s['summary']['fits'][0].__setitem__(
            'loss_locked_ln2', not s['summary']['fits'][0]['loss_locked_ln2']
        ),
    ]
    for mutate in tamper_cases:
        corrupted = copy.deepcopy(saved)
        mutate(corrupted)
        with pytest.raises(ValueError):
            report.verify_saved(corrupted, cfg)


@pytest.mark.parametrize(
    'fault', ['device_denied', 'trunk_mismatch', 'shuffle_drift', 'late_source_drift']
)
def test_fault_injection_persists_failed_terminal_and_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from datetime import UTC, datetime, timedelta

    import torch
    from cipher_lab_plugins.cross_rep import application, config, device_gate, training

    from cipher_lab.artifacts import RunStore, read_saved
    from cipher_lab.config import Policy
    from cipher_lab.execution import Clocks, Meter

    base = json.loads((CONFIG_DIR / 'simon-r13.json').read_text(encoding='utf-8'))
    cfg = replace(
        config.parse(base),
        device='cpu',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=2,
    )
    _install_fake_runtime(
        monkeypatch,
        device_fail_on=2 if fault == 'device_denied' else None,
        late_source_drift=(fault == 'late_source_drift'),
    )
    if fault == 'trunk_mismatch':
        orig_init = training._initialize_arm

        def broken_init(mode: Any, task: Any, cfg_: Any, idx: int) -> Any:
            model, enc, graph = orig_init(mode, task, cfg_, idx)
            if idx == 1:
                with torch.no_grad():
                    next(model.trunk.parameters()).add_(1.0)
            return model, enc, graph

        monkeypatch.setattr(training, '_initialize_arm', broken_init)

    if fault == 'shuffle_drift':
        orig_order = training._epoch_order

        def broken_order(cfg_: Any, domain: int, epoch: int, arm_index: int) -> Any:
            order = orig_order(cfg_, domain, epoch, arm_index)
            if arm_index == 2 and epoch == 1:
                return order[::-1].copy()
            return order

        monkeypatch.setattr(training, '_epoch_order', broken_order)

    policy = Policy(
        schema=2,
        real_blocks=2 * (cfg.train + cfg.dev + cfg.test),
        null_words=0,
        optimizer_updates=len(cfg.modes) * cfg.epochs * (cfg.train // cfg.batch),
        forward_rows=len(cfg.modes) * (cfg.epochs * (cfg.train + cfg.dev) + cfg.test),
        wall_seconds=cfg.wall_seconds,
        cpu_seconds=cfg.cpu_seconds,
        deadline_utc=(datetime.now(UTC) + timedelta(seconds=cfg.wall_seconds)).isoformat(),
        rss_stop_bytes=cfg.rss_bytes,
        output_bytes=cfg.output_bytes,
    )
    slots = tuple(config.model_slot(cfg.cipher, mode) for mode in cfg.modes)
    store = RunStore.claim(
        tmp_path,
        f'cross-rep-fault-{fault}',
        output_bytes=cfg.output_bytes,
        needs_models=True,
        model_slots=slots,
        source_supplier=application._source,
    )
    store.write_snapshot({'policy': policy.to_dict()})
    meter = Meter(policy, Clocks(wall=lambda: 1.0, cpu=lambda: 0.5), lambda: 1024)

    def fake_oracle(state: Any, keys: Any, rounds: int) -> Any:
        return np.bitwise_xor(state, keys[:, : state.shape[1]] ^ np.uint32(rounds))

    with pytest.raises((ValueError, RuntimeError)):
        training.run(
            cfg,
            store,
            meter,
            device='cpu',
            oracles={'SIMON': fake_oracle},
            private_bytes=lambda size: bytes(range(size)),
            admission=device_gate.check_device(),
            run_id=f'cross-rep-fault-{fault}',
            backend='artificial',
        )
    saved = read_saved(tmp_path, f'cross-rep-fault-{fault}')
    assert saved['status'] == 'FAILED'
    assert isinstance(saved.get('counts'), dict)


@pytest.mark.parametrize(
    ('case', 'expected_status', 'expected_reason'),
    [
        ('stopped_wall', 'STOPPED', 'WALL_LIMIT'),
        ('missing_oracle', 'FAILED', 'MISSING_CROSS_REP_ORACLE'),
        ('bad_admission', 'FAILED', 'INVALID_CROSS_REP_DEVICE_RECORD'),
        ('path_leak', 'FAILED', 'CROSS_REP_INTERNAL_ERROR'),
    ],
)
def test_entry_and_stopped_terminal_persistence_sanitizes_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected_status: str,
    expected_reason: str,
) -> None:
    from datetime import UTC, datetime, timedelta

    from cipher_lab_plugins.cross_rep import application, config, training

    from cipher_lab.artifacts import RunStore, read_saved
    from cipher_lab.config import Policy
    from cipher_lab.execution import Clocks, Meter, Stopped

    base = json.loads((CONFIG_DIR / 'simon-r13.json').read_text(encoding='utf-8'))
    cfg = replace(
        config.parse(base),
        device='cpu',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=2,
    )
    policy = Policy(
        schema=2,
        real_blocks=2 * (cfg.train + cfg.dev + cfg.test),
        null_words=0,
        optimizer_updates=len(cfg.modes) * cfg.epochs * (cfg.train // cfg.batch),
        forward_rows=len(cfg.modes) * (cfg.epochs * (cfg.train + cfg.dev) + cfg.test),
        wall_seconds=cfg.wall_seconds,
        cpu_seconds=cfg.cpu_seconds,
        deadline_utc=(datetime.now(UTC) + timedelta(seconds=cfg.wall_seconds)).isoformat(),
        rss_stop_bytes=cfg.rss_bytes,
        output_bytes=cfg.output_bytes,
    )
    run_id = f'cross-rep-term-{case}'
    slots = tuple(config.model_slot(cfg.cipher, mode) for mode in cfg.modes)
    store = RunStore.claim(
        tmp_path,
        run_id,
        output_bytes=cfg.output_bytes,
        needs_models=True,
        model_slots=slots,
        source_supplier=application._source,
    )
    store.write_snapshot({'policy': policy.to_dict()})
    meter = Meter(policy, Clocks(wall=lambda: 1.0, cpu=lambda: 0.5), lambda: 1024)

    def fake_oracle(state: Any, keys: Any, rounds: int) -> Any:
        return np.bitwise_xor(state, keys[:, : state.shape[1]] ^ np.uint32(rounds))

    if case == 'stopped_wall':
        def stop_now(*_a: Any, **_kw: Any) -> Any:
            raise Stopped('WALL_LIMIT')

        monkeypatch.setattr(training, '_order_plan', stop_now)
    elif case == 'path_leak':
        def leak_now(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError('/secret/path/file.py boom')

        monkeypatch.setattr(training, '_order_plan', leak_now)

    oracles_map: dict[str, Any] = {} if case == 'missing_oracle' else {'SIMON': fake_oracle}
    admission_rec: dict[str, object] = (
        {'physical_index': 99}
        if case == 'bad_admission'
        else {
            'physical_index': 0,
            'uuid': 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7',
            'free_mib': 40000,
            'utilization_pct': 5,
        }
    )

    with pytest.raises((ValueError, RuntimeError, Stopped)):
        training.run(
            cfg,
            store,
            meter,
            device='cpu',
            oracles=oracles_map,
            private_bytes=lambda size: bytes(range(size)),
            admission=admission_rec,
            run_id=run_id,
            backend='artificial',
        )
    saved = read_saved(tmp_path, run_id)
    assert saved['status'] == expected_status
    summary = saved['summary']
    assert isinstance(summary, dict) and summary['reason'] == expected_reason
    assert isinstance(saved.get('counts'), dict)


def test_inter_arm_cuda_cooldown_runs_only_after_first_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from datetime import UTC, datetime, timedelta

    import torch
    from cipher_lab_plugins.cross_rep import application, config, device_gate, training

    from cipher_lab.artifacts import RunStore
    from cipher_lab.config import Policy
    from cipher_lab.execution import Clocks, Meter

    helper_events: list[tuple[str, object]] = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(
        torch.cuda, 'synchronize', lambda dev: helper_events.append(('sync', dev))
    )
    monkeypatch.setattr(time, 'sleep', lambda secs: helper_events.append(('sleep', secs)))

    training._settle_cuda_before_device_check('cpu')
    assert helper_events == []

    training._settle_cuda_before_device_check('cuda:0')
    assert helper_events == [('sync', 'cuda:0'), ('sleep', 3.0)]

    base = json.loads((CONFIG_DIR / 'simon-r13.json').read_text(encoding='utf-8'))
    cfg = replace(
        config.parse(base),
        device='cuda:0',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=1,
    )
    run_id = 'cross-rep-cooldown-order'
    policy = Policy(
        schema=2,
        real_blocks=2 * (cfg.train + cfg.dev + cfg.test),
        null_words=0,
        optimizer_updates=len(cfg.modes) * cfg.epochs * (cfg.train // cfg.batch),
        forward_rows=len(cfg.modes) * (cfg.epochs * (cfg.train + cfg.dev) + cfg.test),
        wall_seconds=cfg.wall_seconds,
        cpu_seconds=cfg.cpu_seconds,
        deadline_utc=(datetime.now(UTC) + timedelta(seconds=cfg.wall_seconds)).isoformat(),
        rss_stop_bytes=cfg.rss_bytes,
        output_bytes=cfg.output_bytes,
    )
    slots = tuple(config.model_slot(cfg.cipher, mode) for mode in cfg.modes)
    store = RunStore.claim(
        tmp_path,
        run_id,
        output_bytes=cfg.output_bytes,
        needs_models=True,
        model_slots=slots,
        source_supplier=application._source,
    )
    store.write_snapshot({'policy': policy.to_dict()})
    meter = Meter(policy, Clocks(wall=lambda: 1.0, cpu=lambda: 0.5), lambda: 1024)

    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_a, **_kw: self)
    orig_tensor = torch.tensor

    def cpu_tensor(data: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs['device'] = 'cpu'
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    _install_fake_runtime(monkeypatch)

    order_events: list[str] = []

    def record_settle(dev: str) -> None:
        order_events.append(f'settle:{dev}')

    def record_check() -> dict[str, object]:
        order_events.append('check')
        return {
            'physical_index': 0,
            'uuid': 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7',
            'free_mib': 40000,
            'utilization_pct': 5,
        }

    monkeypatch.setattr(training, '_settle_cuda_before_device_check', record_settle)
    monkeypatch.setattr(device_gate, 'check_device', record_check)

    def fake_oracle(state: Any, keys: Any, rounds: int) -> Any:
        return np.bitwise_xor(state, keys[:, : state.shape[1]] ^ np.uint32(rounds))

    res = training.run(
        cfg,
        store,
        meter,
        device='cuda:0',
        oracles={'SIMON': fake_oracle},
        private_bytes=lambda size: bytes(range(size)),
        admission=record_check(),
        run_id=run_id,
        backend='artificial',
    )
    assert res['status'] == 'SUCCEEDED'
    # First entry is admission check, followed by arm 0 check, then settle+check for arms 1..4.
    assert order_events == [
        'check',
        'check',
        'settle:cuda:0',
        'check',
        'settle:cuda:0',
        'check',
        'settle:cuda:0',
        'check',
        'settle:cuda:0',
        'check',
    ]


MLP_CONFIG_DIR = ROOT / 'configs' / 'cross-rep-mlp'
EXPECTED_MLP_CONFIGS = (
    'speck-r7.json',
    'cham-r25.json',
    'simeck-r16.json',
    'present-r7.json',
)


@pytest.mark.parametrize('filename', EXPECTED_MLP_CONFIGS)
def test_mlp_static_configs_parse_and_check_isolated(filename: str) -> None:
    from cipher_lab_plugins.cross_rep import config

    raw = json.loads((MLP_CONFIG_DIR / filename).read_text(encoding='utf-8'))
    cfg = config.parse(raw)
    assert cfg.method == cfg.namespace == config.MLP_METHOD
    assert cfg.modes == ('R0', 'R0+', 'R1', 'R2', 'R3')
    with pytest.raises(ValueError, match='INVALID_CROSS_REP_METHOD'):
        config.parse(raw | {'namespace': config.METHOD})
    with pytest.raises(ValueError, match='INVALID_CROSS_REP_OFFICIAL_BUDGET'):
        config.parse(raw | {'train': 1_000_000, 'dev': 200_000, 'epochs': 5, 'wall_seconds': 3600})

    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'plugins'}",
    )
    result = subprocess.run(
        [
            sys.executable,
            '-B',
            '-m',
            'cipher_lab',
            '--plugin',
            'cipher_lab_plugins.cross_rep.application',
            'check',
            '--config',
            str(MLP_CONFIG_DIR / filename),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert f'cross-rep check ok: {config.MLP_METHOD}' in result.stdout


def test_mlp_cli_full_success_and_verify_saved_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import secrets

    import torch
    from cipher_lab_plugins.cross_rep import application, config, report
    from cipher_lab_plugins.innovation1 import resources

    from cipher_lab.artifacts import read_saved

    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1024)
    base = json.loads((MLP_CONFIG_DIR / 'speck-r7.json').read_text(encoding='utf-8'))
    cfg = replace(
        config.parse(base),
        device='cuda:0',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=2,
    )
    monkeypatch.setattr(application, 'load_config', lambda _p: cfg)
    monkeypatch.setattr(secrets, 'token_bytes', lambda n: bytes(range(n)))
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda _d: Mock(total_memory=48 * 1024**3)
    )
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda _f, _d: None)
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_a, **_kw: self)
    orig_tensor = torch.tensor

    def cpu_tensor(data: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs['device'] = 'cpu'
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    _install_fake_runtime(monkeypatch)

    rc = application.main([
        'run',
        '--config',
        str(MLP_CONFIG_DIR / 'speck-r7.json'),
        '--root',
        str(tmp_path),
        '--id',
        'cross-rep-mlp-ok',
    ])
    assert rc == 0
    assert 'CROSS_REP_FINAL_BUDGET_OK' in capsys.readouterr().out
    saved = read_saved(tmp_path, 'cross-rep-mlp-ok')
    assert saved['status'] == 'SUCCEEDED'
    report.verify_saved(saved, cfg)

    summary = saved['summary']
    assert isinstance(summary, dict)
    models = summary['models']
    assert models['SPECK-R0-best']['architecture'] == 'unified-rep-mlp-v1'
    assert models['SPECK-R0-best']['parameter_count'] == 100_641
    assert models['SPECK-R0plus-best']['parameter_count'] == 106_785
    assert models['SPECK-R1-best']['parameter_count'] == 106_785
    assert models['SPECK-R2-best']['parameter_count'] == 106_785
    assert models['SPECK-R3-best']['parameter_count'] == 109_857

    from hashlib import sha256

    from cipher_lab_plugins.innovation1.checkpoint import canonical

    # Recompute graph/fit SHA after each semantic mutation so verify_saved's MLP checks
    # (not merely graph SHA mismatch) must reject every mutated architecture field.
    for field, bad_value in (
        ('architecture', 'unified-rep-resnet-v1'),
        ('input_dim', 127),
        ('stem_dim', 64),
        ('trunk_width', 64),
        ('trunk_blocks', 3),
        ('norm', 'GroupNorm(8)'),
        ('parameter_count', 108_633),
    ):
        corrupted: dict[str, Any] = copy.deepcopy(saved)
        graph = corrupted['summary']['models']['SPECK-R0-best']
        graph[field] = bad_value
        body = {k: v for k, v in graph.items() if k != 'sha256'}
        recomputed = sha256(canonical(body).encode('ascii')).hexdigest()
        graph['sha256'] = recomputed
        corrupted['summary']['fits'][0]['graph_sha256'] = recomputed
        with pytest.raises(ValueError, match='CROSS_REP_GRAPH_MISMATCH'):
            report.verify_saved(corrupted, cfg)

    # Cross-method checkpoint reload must reject mismatched method metadata or model shape.
    from cipher_lab_plugins.cross_rep import model as cross_model
    from cipher_lab_plugins.cross_rep import training as cross_training

    mlp_model = cross_model.UnifiedRepMLP(channels_in=2, length=64)
    mlp_model.initialize_paired(shared_seed=1, adapter_seed=2)
    meta = {'method': config.MLP_METHOD, 'slot': 'SPECK-R0-best'}
    raw_ckpt = cross_training._save_state_bytes(mlp_model, meta)
    with pytest.raises(ValueError):
        cross_training._load_state_bytes(
            cross_model.UnifiedRepMLP(channels_in=2, length=64),
            raw_ckpt,
            {'method': config.METHOD, 'slot': 'SPECK-R0-best'},
            'cpu',
        )
    with pytest.raises(ValueError):
        cross_training._load_state_bytes(
            cross_model.UnifiedRepResNet(channels_in=2, length=64),
            raw_ckpt,
            meta,
            'cpu',
        )


PROSPECTIVE_4X16_CONFIG_DIR = ROOT / 'configs' / 'cross-rep-4x16'


def test_r2_4x16_encoding_and_identity() -> None:
    import torch
    from cipher_lab_plugins.cross_rep import representations

    rng = np.random.default_rng(261224)
    raw = rng.integers(0, 2, size=(5, 1, 2, 64), dtype=np.int64).astype(np.float32)
    bits = torch.from_numpy(raw)
    r0p = representations.encode_representation(bits, 'R0+')
    r4x16 = representations.encode_representation(bits, 'R2_4x16')

    assert tuple(r4x16.shape) == (5, 12, 16)
    assert r4x16.dtype == torch.float32
    # Exact channel layout: 4x16 words of C, 4x16 words of C', 4x16 words of C^C'.
    c_np = raw[:, 0, 0]
    cp_np = raw[:, 0, 1]
    d_np = (c_np != cp_np).astype(np.float32)
    for w in range(4):
        sl = slice(16 * w, 16 * (w + 1))
        np.testing.assert_array_equal(r4x16[:, w, :].numpy(), c_np[:, sl])
        np.testing.assert_array_equal(r4x16[:, 4 + w, :].numpy(), cp_np[:, sl])
        np.testing.assert_array_equal(r4x16[:, 8 + w, :].numpy(), d_np[:, sl])
    # Flattened 192-bit vector matches R0+ exactly (pure coordinate equivalence for MLP).
    np.testing.assert_array_equal(
        r4x16.reshape(5, 192).numpy(), r0p.reshape(5, 192).numpy()
    )

    ident = representations.representation_identity('R2_4x16')
    assert ident['kind'] == 'R2_4x16'
    assert ident['shape'] == [12, 16]
    assert ident['explicit_xor'] is True
    assert len(ident['sha256']) == 64

    with pytest.raises(ValueError, match='UNEXPECTED_REPRESENTATION_PARAMETERS'):
        representations.encode_representation(
            bits, 'R2_4x16', permutation=representations.column_scan_permutation()
        )
    with pytest.raises(ValueError, match='UNEXPECTED_REPRESENTATION_PARAMETERS'):
        representations.encode_representation(bits, 'R2_4x16', rotations=(1, 8, 2))


def test_prospective_4x16_configs_and_whitelists() -> None:
    from cipher_lab_plugins.cross_rep import config

    expected = (
        ('skinny-r7.json', config.PROSPECTIVE_4X16_METHOD, 'SKINNY', 7),
        ('cham-r25.json', config.PROSPECTIVE_4X16_METHOD, 'CHAM', 25),
        ('skinny-r7-mlp.json', config.PROSPECTIVE_4X16_MLP_METHOD, 'SKINNY', 7),
        ('cham-r25-mlp.json', config.PROSPECTIVE_4X16_MLP_METHOD, 'CHAM', 25),
    )
    for filename, method, cipher, rounds in expected:
        cfg = config.load_config(PROSPECTIVE_4X16_CONFIG_DIR / filename)
        assert cfg.method == cfg.namespace == method
        assert cfg.cipher == cipher
        assert cfg.rounds == rounds
        assert cfg.modes == ('R0+', 'R2', 'R2_4x16')
        assert cfg.train == 9_000_000
        assert cfg.dev == 1_000_000
        assert cfg.test == 262_144
        assert cfg.epochs == 10

    # Reject wrong cipher or wrong mode tuple under official 4x16 methods.
    base = json.loads((PROSPECTIVE_4X16_CONFIG_DIR / 'cham-r25.json').read_text(encoding='utf-8'))
    bad_cipher = dict(base, cipher='SPECK', rounds=7)
    with pytest.raises(ValueError, match='INVALID_CROSS_REP_OFFICIAL_BUDGET'):
        config.parse(bad_cipher)
    bad_modes = dict(base, modes=['R0', 'R0+', 'R1', 'R2', 'R3'])
    with pytest.raises(ValueError, match='INVALID_CROSS_REP_MODES'):
        config.parse(bad_modes)


def test_prospective_4x16_parameter_counts_and_shared_trunk() -> None:
    from cipher_lab_plugins.cross_rep import config, model, training

    shapes = ((3, 64), (6, 32), (12, 16))
    modes_4x16: tuple[config.RepMode, ...] = ('R0+', 'R2', 'R2_4x16')
    res_models = [model.UnifiedRepResNet(channels_in=ch, length=ln) for ch, ln in shapes]
    for idx, (m_inst, mode, exp_params) in enumerate(
        zip(res_models, modes_4x16, (108_697, 109_425, 110_881), strict=True)
    ):
        m_inst.initialize_paired(shared_seed=26122461, adapter_seed=26122461 + 1000 + idx)
        assert m_inst.parameter_count() == exp_params
        assert (
            training.expected_parameter_count(mode, config.PROSPECTIVE_4X16_METHOD)
            == exp_params
        )
    assert len({m.trunk_readout_sha256() for m in res_models}) == 1

    mlp_models = [model.UnifiedRepMLP(channels_in=ch, length=ln) for ch, ln in shapes]
    for idx, (mlp_inst, mode) in enumerate(zip(mlp_models, modes_4x16, strict=True)):
        mlp_inst.initialize_paired(shared_seed=26122461, adapter_seed=26122461 + 1000 + idx)
        assert mlp_inst.parameter_count() == 106_785
        assert (
            training.expected_parameter_count(mode, config.PROSPECTIVE_4X16_MLP_METHOD)
            == 106_785
        )
    assert len({m.trunk_readout_sha256() for m in mlp_models}) == 1


@pytest.mark.parametrize(
    ('filename', 'run_id', 'exp_arch', 'exp_4x16_params'),
    [
        ('skinny-r7.json', 'cross-rep-4x16-resnet-ok', 'unified-rep-resnet-v1', 110_881),
        ('cham-r25-mlp.json', 'cross-rep-4x16-mlp-ok', 'unified-rep-mlp-v1', 106_785),
    ],
)
def test_prospective_4x16_end_to_end_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    run_id: str,
    exp_arch: str,
    exp_4x16_params: int,
) -> None:
    import secrets

    import torch
    from cipher_lab_plugins.cross_rep import application, config, report
    from cipher_lab_plugins.innovation1 import resources

    from cipher_lab.artifacts import read_saved

    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1024)
    raw = json.loads((PROSPECTIVE_4X16_CONFIG_DIR / filename).read_text(encoding='utf-8'))
    cfg = replace(
        config.parse(raw),
        device='cuda:0',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=2,
    )

    monkeypatch.setattr(application, 'load_config', lambda _p: cfg)
    monkeypatch.setattr(secrets, 'token_bytes', lambda n: bytes(range(n)))
    monkeypatch.setattr(application, 'validate_output_root', lambda p, **_kw: p)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda _d: Mock(total_memory=48 * 1024**3)
    )
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda _f, _d: None)
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_a, **_kw: self)
    orig_tensor = torch.tensor

    def cpu_tensor(data: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs['device'] = 'cpu'
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    _install_fake_runtime(monkeypatch)

    rc = application.main([
        'run',
        '--config',
        str(PROSPECTIVE_4X16_CONFIG_DIR / filename),
        '--root',
        str(tmp_path),
        '--id',
        run_id,
    ])
    assert rc == 0
    assert 'CROSS_REP_FINAL_BUDGET_OK' in capsys.readouterr().out

    saved = read_saved(tmp_path, run_id)
    assert saved['status'] == 'SUCCEEDED'
    report.verify_saved(saved, cfg)

    summary = saved['summary']
    assert isinstance(summary, dict)
    slot_4x16 = config.model_slot(cfg.cipher, 'R2_4x16')
    assert summary['models'][slot_4x16]['architecture'] == exp_arch
    assert summary['models'][slot_4x16]['parameter_count'] == exp_4x16_params
    assert summary['models'][slot_4x16]['input_shape'] == [12, 16]
    assert set(summary['test'][cfg.cipher]['pairwise'].keys()) == {
        'R2_minus_R0+',
        'R2_4x16_minus_R0+',
        'R2_4x16_minus_R2',
    }
    md_text = (tmp_path / 'result' / run_id / 'report.md').read_text(encoding='utf-8')
    assert '相对 R0+ (pp)' in md_text
    assert 'R2_4x16_minus_R2' in md_text


PROSPECTIVE_LEA128_CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs' / 'cross-rep-lea128'


def test_lea128_representations_inverse_rotation_and_params() -> None:
    import numpy as np
    import torch
    from cipher_lab_plugins.cross_rep import config, model, representations, training

    from cipher_lab.representations.arx_input import encode_pairs

    def rol32(v: Any, k: int) -> Any:
        k %= 32
        return ((v << np.uint32(k)) | (v >> np.uint32((32 - k) % 32))).astype(np.uint32)

    rng = np.random.default_rng(7)
    x = rng.integers(0, 1 << 32, size=(6, 4), dtype=np.uint32)
    s0 = (x[:, 0] + x[:, 1]).astype(np.uint32)
    s1 = (x[:, 1] + x[:, 2]).astype(np.uint32)
    s2 = (x[:, 2] + x[:, 3]).astype(np.uint32)
    y = np.stack([rol32(s0, 9), rol32(s1, -5), rol32(s2, -3), x[:, 0]], axis=1).astype(
        np.uint32
    )
    unrot = np.stack([s0, s1, s2, x[:, 0]], axis=1).astype(np.uint32)
    big_u4 = np.dtype('uint32').newbyteorder('>')
    y_bytes = np.stack([y.astype(big_u4, order='C').view(np.uint8).reshape(6, 16)] * 2, axis=1)
    u_bytes = np.stack(
        [unrot.astype(big_u4, order='C').view(np.uint8).reshape(6, 16)] * 2, axis=1
    )
    y_bits = torch.from_numpy(
        encode_pairs(y_bytes, words=4, word_bits=32).reshape(6, 1, 2, 128).astype(np.float32)
    )
    u_bits = torch.from_numpy(
        encode_pairs(u_bytes, words=4, word_bits=32).reshape(6, 1, 2, 128).astype(np.float32)
    )

    r0p = representations.encode_representation(y_bits, 'R0+_128')
    r4 = representations.encode_representation(y_bits, 'R2_4x32')
    rrot = representations.encode_representation(y_bits, 'R2_rot4x32')
    u4 = representations.encode_representation(u_bits, 'R2_4x32')
    assert r0p.shape == (6, 3, 128)
    assert r4.shape == (6, 12, 32)
    assert rrot.shape == (6, 12, 32)
    assert torch.equal(r4.reshape(6, 384), r0p.reshape(6, 384))
    assert torch.equal(rrot, u4)

    # Check parameter counts and shared trunk across all 3 arms for ResNet & MLP.
    for method, exp_params in (
        (
            config.PROSPECTIVE_LEA128_METHOD,
            {'R0+_128': 141_465, 'R2_4x32': 143_649, 'R2_rot4x32': 143_649},
        ),
        (
            config.PROSPECTIVE_LEA128_MLP_METHOD,
            {'R0+_128': 125_217, 'R2_4x32': 125_217, 'R2_rot4x32': 125_217},
        ),
    ):
        trunks: set[str] = set()
        for idx, mode in enumerate(config.PROSPECTIVE_LEA128_MODES):
            ch, length = representations.REPRESENTATION_SHAPES[mode]
            inst: model.UnifiedRepModel = training._construct_model(ch, length, method)
            inst.initialize_paired(shared_seed=26122471, adapter_seed=26122471 + 1000 + idx)
            assert inst.parameter_count() == exp_params[mode]
            assert inst.parameter_count() == training.expected_parameter_count(mode, method)
            trunks.add(inst.trunk_readout_sha256())
        assert len(trunks) == 1


@pytest.mark.parametrize(
    ('filename', 'run_id', 'exp_arch', 'exp_rot_params'),
    [
        ('lea-r10.json', 'lea128-resnet-e2e', 'unified-rep-resnet-v1', 143_649),
        ('lea-r10-mlp.json', 'lea128-mlp-e2e', 'unified-rep-mlp-v1', 125_217),
    ],
)
def test_prospective_lea128_end_to_end_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    run_id: str,
    exp_arch: str,
    exp_rot_params: int,
) -> None:
    import secrets

    import torch
    from cipher_lab_plugins.cross_rep import application, config, report
    from cipher_lab_plugins.innovation1 import resources

    from cipher_lab.artifacts import read_saved

    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1024)
    raw = json.loads((PROSPECTIVE_LEA128_CONFIG_DIR / filename).read_text(encoding='utf-8'))
    cfg = replace(
        config.parse(raw),
        device='cuda:0',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=2,
    )

    monkeypatch.setattr(application, 'load_config', lambda _p: cfg)
    monkeypatch.setattr(secrets, 'token_bytes', lambda n: bytes(range(n)))
    monkeypatch.setattr(application, 'validate_output_root', lambda p, **_kw: p)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda _d: Mock(total_memory=48 * 1024**3)
    )
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda _f, _d: None)
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_a, **_kw: self)
    orig_tensor = torch.tensor

    def cpu_tensor(data: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs['device'] = 'cpu'
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    _install_fake_runtime(monkeypatch)

    rc = application.main([
        'run',
        '--config',
        str(PROSPECTIVE_LEA128_CONFIG_DIR / filename),
        '--root',
        str(tmp_path),
        '--id',
        run_id,
    ])
    assert rc == 0
    assert 'CROSS_REP_FINAL_BUDGET_OK' in capsys.readouterr().out

    saved = read_saved(tmp_path, run_id)
    assert saved['status'] == 'SUCCEEDED'
    report.verify_saved(saved, cfg)

    summary = saved['summary']
    assert isinstance(summary, dict)
    slot_rot = config.model_slot('LEA', 'R2_rot4x32')
    assert summary['models'][slot_rot]['architecture'] == exp_arch
    assert summary['models'][slot_rot]['parameter_count'] == exp_rot_params
    assert summary['models'][slot_rot]['input_shape'] == [12, 32]
    assert set(summary['test']['LEA']['pairwise'].keys()) == {
        'R2_4x32_minus_R0+_128',
        'R2_rot4x32_minus_R0+_128',
        'R2_rot4x32_minus_R2_4x32',
    }


PROSPECTIVE_GPD_CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs' / 'cross-rep-gpd'


def test_gpd_representations_bijection_and_params() -> None:
    import numpy as np
    import torch
    from cipher_lab_plugins.cross_rep import config, model, representations, training

    from cipher_lab.representations.input import public_backstep

    rng = np.random.default_rng(11)
    bits_np = rng.integers(0, 2, size=(6, 1, 2, 64), dtype=np.int64).astype(np.float32)
    bits = torch.from_numpy(bits_np)

    # SPECK GPD: exact ROR(x ^ y, 3) recovery and same shape [6, 32] as R2
    r2 = representations.encode_representation(bits, 'R2')
    speck_gpd = representations.encode_representation(bits, 'R3_speck_gpd')
    assert speck_gpd.shape == (6, 6, 32)
    assert r2.shape == speck_gpd.shape
    x0, y0 = bits[:, 0, 0, :32].bool(), bits[:, 0, 0, 32:].bool()
    x1, y1 = bits[:, 0, 1, :32].bool(), bits[:, 0, 1, 32:].bool()
    y0_prev = torch.roll(x0 ^ y0, shifts=3, dims=-1)
    y1_prev = torch.roll(x1 ^ y1, shifts=3, dims=-1)
    expected_speck = torch.stack(
        (x0, y0_prev, x1, y1_prev, x0 ^ x1, y0_prev ^ y1_prev), dim=1
    ).float()
    assert torch.equal(speck_gpd, expected_speck)
    # Lossless bijection check: recover original y0 from (x0, y0_prev)
    assert torch.equal(torch.roll(speck_gpd[:, 1].bool(), shifts=-3, dims=-1) ^ x0, y0)

    # SKINNY GPD: public_backstep(rounds=7, pair_count=1) folded to [12, 16]
    r2_4x16 = representations.encode_representation(bits, 'R2_4x16')
    skinny_gpd = representations.encode_representation(bits, 'R3_skinny_gpd', backstep_rounds=7)
    assert skinny_gpd.shape == (6, 12, 16)
    assert r2_4x16.shape == skinny_gpd.shape
    back = public_backstep(bits, 7, pair_count=1)
    expected_skinny = representations.encode_representation(back, 'R2_4x16')
    assert torch.equal(skinny_gpd, expected_skinny)

    with pytest.raises(ValueError, match='R3_SKINNY_GPD_REQUIRES_BACKSTEP_ROUNDS'):
        representations.encode_representation(bits, 'R3_skinny_gpd')
    with pytest.raises(ValueError, match='UNEXPECTED_REPRESENTATION_PARAMETERS'):
        representations.encode_representation(bits, 'R3_speck_gpd', backstep_rounds=7)

    # Check exact parameter counts and shared trunk across all 3 arms for all 4 GPD methods
    for method, exp_params in (
        (
            config.PROSPECTIVE_GPD_SPECK_METHOD,
            {'R0+': 108_697, 'R2': 109_425, 'R3_speck_gpd': 109_425},
        ),
        (
            config.PROSPECTIVE_GPD_SPECK_MLP_METHOD,
            {'R0+': 106_785, 'R2': 106_785, 'R3_speck_gpd': 106_785},
        ),
        (
            config.PROSPECTIVE_GPD_SKINNY_METHOD,
            {'R0+': 108_697, 'R2_4x16': 110_881, 'R3_skinny_gpd': 110_881},
        ),
        (
            config.PROSPECTIVE_GPD_SKINNY_MLP_METHOD,
            {'R0+': 106_785, 'R2_4x16': 106_785, 'R3_skinny_gpd': 106_785},
        ),
    ):
        trunks: set[str] = set()
        for idx, mode in enumerate(config.expected_modes_for_method(method)):
            ch, length = representations.REPRESENTATION_SHAPES[mode]
            inst: model.UnifiedRepModel = training._construct_model(ch, length, method)
            inst.initialize_paired(shared_seed=26122571, adapter_seed=26122571 + 1000 + idx)
            assert inst.parameter_count() == exp_params[mode]
            assert inst.parameter_count() == training.expected_parameter_count(mode, method)
            trunks.add(inst.trunk_readout_sha256())
        assert len(trunks) == 1


@pytest.mark.parametrize(
    ('filename', 'run_id', 'gpd_mode', 'exp_arch', 'exp_shape', 'exp_params', 'exp_backstep'),
    [
        (
            'speck-r7.json', 'gpd-speck-res', 'R3_speck_gpd',
            'unified-rep-resnet-v1', [6, 32], 109_425, False,
        ),
        (
            'speck-r7-mlp.json', 'gpd-speck-mlp', 'R3_speck_gpd',
            'unified-rep-mlp-v1', [6, 32], 106_785, False,
        ),
        (
            'skinny-r7.json', 'gpd-skinny-res', 'R3_skinny_gpd',
            'unified-rep-resnet-v1', [12, 16], 110_881, True,
        ),
        (
            'skinny-r7-mlp.json', 'gpd-skinny-mlp', 'R3_skinny_gpd',
            'unified-rep-mlp-v1', [12, 16], 106_785, True,
        ),
    ],
)
def test_prospective_gpd_end_to_end_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    run_id: str,
    gpd_mode: Any,
    exp_arch: str,
    exp_shape: list[int],
    exp_params: int,
    exp_backstep: bool,
) -> None:
    import secrets

    import torch
    from cipher_lab_plugins.cross_rep import application, config, report
    from cipher_lab_plugins.innovation1 import resources

    from cipher_lab.artifacts import read_saved

    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1024)
    raw = json.loads((PROSPECTIVE_GPD_CONFIG_DIR / filename).read_text(encoding='utf-8'))
    cfg = replace(
        config.parse(raw),
        device='cuda:0',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=2,
    )

    monkeypatch.setattr(application, 'load_config', lambda _p: cfg)
    monkeypatch.setattr(secrets, 'token_bytes', lambda n: bytes(range(n)))
    monkeypatch.setattr(application, 'validate_output_root', lambda p, **_kw: p)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda _d: Mock(total_memory=48 * 1024**3)
    )
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda _f, _d: None)
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_a, **_kw: self)
    orig_tensor = torch.tensor

    def cpu_tensor(data: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs['device'] = 'cpu'
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    _install_fake_runtime(monkeypatch)

    rc = application.main([
        'run',
        '--config',
        str(PROSPECTIVE_GPD_CONFIG_DIR / filename),
        '--root',
        str(tmp_path),
        '--id',
        run_id,
    ])
    assert rc == 0
    assert 'CROSS_REP_FINAL_BUDGET_OK' in capsys.readouterr().out

    saved = read_saved(tmp_path, run_id)
    assert saved['status'] == 'SUCCEEDED'
    report.verify_saved(saved, cfg)

    summary = saved['summary']
    assert isinstance(summary, dict)
    assert summary['matched_policy']['skinny_backstep'] is exp_backstep
    slot_gpd = config.model_slot(cfg.cipher, gpd_mode)
    assert summary['models'][slot_gpd]['architecture'] == exp_arch
    assert summary['models'][slot_gpd]['parameter_count'] == exp_params
    assert summary['models'][slot_gpd]['input_shape'] == exp_shape


PROSPECTIVE_CHAM_ROT_CONFIG_DIR = (
    Path(__file__).resolve().parents[1] / 'configs' / 'cross-rep-cham-rot'
)


def test_cham_rot_representation_inverse_rotation_and_params() -> None:
    import numpy as np
    import torch
    from cipher_lab_plugins.cross_rep import config, model, representations, training

    from cipher_lab.representations.arx_input import encode_pairs

    def rol16(v: Any, k: int) -> Any:
        k %= 16
        return ((v << np.uint16(k)) | (v >> np.uint16((16 - k) % 16))).astype(np.uint16)

    rng = np.random.default_rng(25)
    x0 = rng.integers(0, 1 << 16, size=(6, 4), dtype=np.uint16)
    x1 = rng.integers(0, 1 << 16, size=(6, 4), dtype=np.uint16)
    rk = rng.integers(0, 1 << 16, size=(6,), dtype=np.uint16)
    # Odd-round CHAM (r25 -> index=24, alpha=1, beta=8):
    # X'_0 = X_1, X'_1 = X_2, X'_2 = X_3, X'_3 = ROL8((X_0 ^ 24) + (ROL1(X_1) ^ rk))
    add_sum0 = ((x0[:, 0] ^ np.uint16(24)) + (rol16(x0[:, 1], 1) ^ rk)).astype(np.uint16)
    add_sum1 = ((x1[:, 0] ^ np.uint16(24)) + (rol16(x1[:, 1], 1) ^ rk)).astype(np.uint16)
    y0 = np.stack([x0[:, 1], x0[:, 2], x0[:, 3], rol16(add_sum0, 8)], axis=1).astype(np.uint16)
    y1 = np.stack([x1[:, 1], x1[:, 2], x1[:, 3], rol16(add_sum1, 8)], axis=1).astype(np.uint16)
    # Expected aligned words after (ROL1, 0, 0, ROR8):
    a0 = np.stack([rol16(x0[:, 1], 1), x0[:, 2], x0[:, 3], add_sum0], axis=1).astype(np.uint16)
    a1 = np.stack([rol16(x1[:, 1], 1), x1[:, 2], x1[:, 3], add_sum1], axis=1).astype(np.uint16)

    big_u2 = np.dtype('uint16').newbyteorder('>')
    y_bytes = np.stack(
        [
            y0.astype(big_u2, order='C').view(np.uint8).reshape(6, 8),
            y1.astype(big_u2, order='C').view(np.uint8).reshape(6, 8),
        ],
        axis=1,
    )
    a_bytes = np.stack(
        [
            a0.astype(big_u2, order='C').view(np.uint8).reshape(6, 8),
            a1.astype(big_u2, order='C').view(np.uint8).reshape(6, 8),
        ],
        axis=1,
    )
    y_bits = torch.from_numpy(
        encode_pairs(y_bytes, words=4, word_bits=16)[:, :, :4, :16]
        .reshape(6, 1, 2, 64)
        .astype(np.float32)
    )
    a_bits = torch.from_numpy(
        encode_pairs(a_bytes, words=4, word_bits=16)[:, :, :4, :16]
        .reshape(6, 1, 2, 64)
        .astype(np.float32)
    )

    r4 = representations.encode_representation(y_bits, 'R2_4x16')
    rrot = representations.encode_representation(y_bits, 'R2_rot4x16')
    expected = representations.encode_representation(a_bits, 'R2_4x16')
    assert r4.shape == (6, 12, 16)
    assert rrot.shape == (6, 12, 16)
    assert torch.equal(rrot, expected)

    ident = representations.representation_identity('R2_rot4x16')
    assert ident['shape'] == [12, 16]
    assert ident['word_rotations'] == [-1, 0, 0, 8]

    exp_params = {'R0+': 108_697, 'R2_4x16': 110_881, 'R2_rot4x16': 110_881}
    trunks: set[str] = set()
    for idx, mode in enumerate(config.PROSPECTIVE_CHAM_ROT_MODES):
        ch, length = representations.REPRESENTATION_SHAPES[mode]
        inst: model.UnifiedRepModel = training._construct_model(
            ch, length, config.PROSPECTIVE_CHAM_ROT_METHOD
        )
        inst.initialize_paired(shared_seed=26122873, adapter_seed=26122873 + 1000 + idx)
        assert inst.parameter_count() == exp_params[mode]
        assert inst.parameter_count() == training.expected_parameter_count(
            mode, config.PROSPECTIVE_CHAM_ROT_METHOD
        )
        trunks.add(inst.trunk_readout_sha256())
    assert len(trunks) == 1


def test_prospective_cham_rot_end_to_end_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import secrets

    import torch
    from cipher_lab_plugins.cross_rep import application, config, report
    from cipher_lab_plugins.innovation1 import resources

    from cipher_lab.artifacts import read_saved

    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1024)
    raw = json.loads(
        (PROSPECTIVE_CHAM_ROT_CONFIG_DIR / 'cham-r25.json').read_text(encoding='utf-8')
    )
    parsed = config.parse(raw)
    assert parsed.method == config.PROSPECTIVE_CHAM_ROT_METHOD
    assert parsed.modes == ('R0+', 'R2_4x16', 'R2_rot4x16')
    with pytest.raises(ValueError, match='INVALID_CROSS_REP_OFFICIAL_BUDGET'):
        config.parse(raw | {'cipher': 'SKINNY', 'rounds': 7})

    cfg = replace(
        parsed,
        device='cuda:0',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=2,
    )

    monkeypatch.setattr(application, 'load_config', lambda _p: cfg)
    monkeypatch.setattr(secrets, 'token_bytes', lambda n: bytes(range(n)))
    monkeypatch.setattr(application, 'validate_output_root', lambda p, **_kw: p)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda _d: Mock(total_memory=48 * 1024**3)
    )
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda _f, _d: None)
    monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_a, **_kw: self)
    orig_tensor = torch.tensor

    def cpu_tensor(data: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs['device'] = 'cpu'
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    _install_fake_runtime(monkeypatch)

    rc = application.main([
        'run',
        '--config',
        str(PROSPECTIVE_CHAM_ROT_CONFIG_DIR / 'cham-r25.json'),
        '--root',
        str(tmp_path),
        '--id',
        'cham-rot-e2e',
    ])
    assert rc == 0
    assert 'CROSS_REP_FINAL_BUDGET_OK' in capsys.readouterr().out

    saved = read_saved(tmp_path, 'cham-rot-e2e')
    assert saved['status'] == 'SUCCEEDED'
    report.verify_saved(saved, cfg)

    summary = saved['summary']
    assert isinstance(summary, dict)
    slot_rot = config.model_slot('CHAM', 'R2_rot4x16')
    assert summary['models'][slot_rot]['architecture'] == 'unified-rep-resnet-v1'
    assert summary['models'][slot_rot]['parameter_count'] == 110_881
    assert summary['models'][slot_rot]['input_shape'] == [12, 16]
    assert set(summary['test']['CHAM']['pairwise'].keys()) == {
        'R2_4x16_minus_R0+',
        'R2_rot4x16_minus_R0+',
        'R2_rot4x16_minus_R2_4x16',
    }


PROSPECTIVE_DBITNET_CONFIG_DIR = ROOT / 'configs' / 'cross-rep-dbitnet'


def test_prospective_dbitnet_models_and_configs() -> None:
    from cipher_lab_plugins.cross_rep import config, model, representations, training

    specs: tuple[
        tuple[
            str,
            str,
            str,
            int,
            tuple[config.RepMode, ...],
            dict[config.RepMode, int],
            dict[config.RepMode, tuple[int, ...]],
        ],
        ...,
    ] = (
        (
            'skinny-r7.json',
            config.PROSPECTIVE_DBITNET_SKINNY_METHOD,
            'SKINNY',
            7,
            ('R0', 'R0+', 'R2_4x16', 'R3_skinny_gpd'),
            {'R0': 387_777, 'R0+': 296_193, 'R2_4x16': 168_417, 'R3_skinny_gpd': 168_417},
            {
                'R0': (63, 31, 15, 7, 3),
                'R0+': (31, 15, 7, 3),
                'R2_4x16': (7, 3),
                'R3_skinny_gpd': (7, 3),
            },
        ),
        (
            'speck-r7.json',
            config.PROSPECTIVE_DBITNET_SPECK_METHOD,
            'SPECK',
            7,
            ('R0', 'R0+', 'R2', 'R3_speck_gpd'),
            {'R0': 387_777, 'R0+': 296_193, 'R2': 223_713, 'R3_speck_gpd': 223_713},
            {
                'R0': (63, 31, 15, 7, 3),
                'R0+': (31, 15, 7, 3),
                'R2': (15, 7, 3),
                'R3_speck_gpd': (15, 7, 3),
            },
        ),
    )
    for fname, method, cipher, rounds, modes, exp_params, exp_rates in specs:
        raw = json.loads((PROSPECTIVE_DBITNET_CONFIG_DIR / fname).read_text(encoding='utf-8'))
        parsed = config.parse(raw)
        assert parsed.method == method
        assert parsed.cipher == cipher
        assert parsed.rounds == rounds
        assert parsed.modes == modes
        with pytest.raises(ValueError, match='INVALID_CROSS_REP_OFFICIAL_BUDGET'):
            config.parse(raw | {'cipher': 'CHAM', 'rounds': 25})

        readout_hashes: set[str] = set()
        for idx, mode in enumerate(modes):
            ch, length = representations.REPRESENTATION_SHAPES[mode]
            inst = training._construct_model(ch, length, method)
            assert isinstance(inst, model.UnifiedRepDBitNet)
            inst.initialize_paired(shared_seed=26123161, adapter_seed=26123161 + 1000 + idx)
            assert inst.dilation_rates == exp_rates[mode]
            assert inst.parameter_count() == exp_params[mode]
            assert inst.parameter_count() == training.expected_parameter_count(mode, method)
            readout_hashes.add(inst.trunk_readout_sha256())
        assert len(readout_hashes) == 1


def test_device_gate_standing_pid_coexistence_on_gpu0_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cipher_lab_plugins.cross_rep import device_gate

    gpu0_uuid = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
    gpu1_uuid = 'GPU-f80e8056-5b1a-a0c7-9b34-fb86b20206d5'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', gpu0_uuid)
    monkeypatch.setenv('CROSS_REP_ALLOW_STANDING_PID', '10924')

    def fake_run(cmd: list[str], **_kw: Any) -> Any:
        if '--query-gpu=' in cmd[3]:
            return Mock(returncode=0, stderr='', stdout=f'0, {gpu0_uuid}, 30071, 4\n')
        return Mock(
            returncode=0,
            stderr='',
            stdout=(
                f'{gpu0_uuid}, 3384, C:\\Windows\\System32\\dwm.exe\n'
                f'{gpu0_uuid}, 10924, C:\\Python313\\python.exe\n'
            ),
        )

    monkeypatch.setattr(device_gate.subprocess, 'run', fake_run)
    rec = device_gate.check_device()
    assert rec == {'physical_index': 0, 'uuid': gpu0_uuid, 'free_mib': 30071, 'utilization_pct': 4}

    # Unrelated python PID must still be rejected even when 10924 is allowed.
    def fake_run_other_pid(cmd: list[str], **_kw: Any) -> Any:
        if '--query-gpu=' in cmd[3]:
            return Mock(returncode=0, stderr='', stdout=f'0, {gpu0_uuid}, 30071, 4\n')
        return Mock(
            returncode=0,
            stderr='',
            stdout=f'{gpu0_uuid}, 99999, C:\\Python313\\python.exe\n',
        )

    monkeypatch.setattr(device_gate.subprocess, 'run', fake_run_other_pid)
    with pytest.raises(RuntimeError, match='CROSS_REP_DEVICE_DENIED'):
        device_gate.check_device()

    # Standing PID allowance must NOT apply to physical GPU 1.
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', gpu1_uuid)

    def fake_run_gpu1(cmd: list[str], **_kw: Any) -> Any:
        if '--query-gpu=' in cmd[3]:
            return Mock(returncode=0, stderr='', stdout=f'1, {gpu1_uuid}, 30071, 0\n')
        return Mock(
            returncode=0,
            stderr='',
            stdout=f'{gpu1_uuid}, 10924, C:\\Python313\\python.exe\n',
        )

    monkeypatch.setattr(device_gate.subprocess, 'run', fake_run_gpu1)
    with pytest.raises(RuntimeError, match='CROSS_REP_DEVICE_DENIED'):
        device_gate.check_device()


def test_prospective_dbitnet_end_to_end_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import secrets

    import torch
    from cipher_lab_plugins.cross_rep import application, config, report
    from cipher_lab_plugins.innovation1 import resources

    from cipher_lab.artifacts import read_saved

    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1024)
    e2e_cases: tuple[tuple[str, str, str, config.RepMode, int], ...] = (
        ('skinny-r7.json', 'dbitnet-skinny-e2e', 'SKINNY', 'R3_skinny_gpd', 168_417),
        ('speck-r7.json', 'dbitnet-speck-e2e', 'SPECK', 'R3_speck_gpd', 223_713),
    )
    for fname, run_id, cipher, stage2_mode, exp_s2_params in e2e_cases:
        raw = json.loads((PROSPECTIVE_DBITNET_CONFIG_DIR / fname).read_text(encoding='utf-8'))
        parsed = config.parse(raw)
        cfg = replace(
            parsed,
            device='cuda:0',
            train=4,
            dev=4,
            test=4,
            batch=2,
            eval_batch=2,
            epochs=2,
        )
        monkeypatch.setattr(application, 'load_config', lambda _p, _cfg=cfg: _cfg)
        monkeypatch.setattr(secrets, 'token_bytes', lambda n: bytes(range(n)))
        monkeypatch.setattr(application, 'validate_output_root', lambda p, **_kw: p)
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        monkeypatch.setattr(
            torch.cuda, 'get_device_properties', lambda _d: Mock(total_memory=48 * 1024**3)
        )
        monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda _f, _d: None)
        monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_a, **_kw: self)
        orig_tensor = torch.tensor

        def cpu_tensor(
            data: Any, *args: Any, _orig: Any = orig_tensor, **kwargs: Any
        ) -> Any:
            kwargs['device'] = 'cpu'
            return _orig(data, *args, **kwargs)

        monkeypatch.setattr(torch, 'tensor', cpu_tensor)
        _install_fake_runtime(monkeypatch)

        rc = application.main([
            'run',
            '--config',
            str(PROSPECTIVE_DBITNET_CONFIG_DIR / fname),
            '--root',
            str(tmp_path),
            '--id',
            run_id,
        ])
        assert rc == 0
        assert 'CROSS_REP_FINAL_BUDGET_OK' in capsys.readouterr().out
        saved = read_saved(tmp_path, run_id)
        assert saved['status'] == 'SUCCEEDED'
        report.verify_saved(saved, cfg)

        summary = saved['summary']
        assert isinstance(summary, dict)
        slot_r0 = config.model_slot(cipher, 'R0')
        slot_s2 = config.model_slot(cipher, stage2_mode)
        assert summary['models'][slot_r0]['architecture'] == 'unified-rep-dbitnet-v1'
        assert summary['models'][slot_r0]['effective_input_shape'] == [1, 128]
        assert summary['models'][slot_r0]['dilation_rates'] == [63, 31, 15, 7, 3]
        assert summary['models'][slot_r0]['parameter_count'] == 387_777
        assert summary['models'][slot_s2]['parameter_count'] == exp_s2_params


def test_prospective_dbitnet_full40_end_to_end_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import secrets

    import torch
    from cipher_lab_plugins.cross_rep import application, config, report, representations
    from cipher_lab_plugins.innovation1 import resources

    from cipher_lab.artifacts import read_saved

    # Verify R3_skinny_gpd_flat128 matches public_backstep raw [B, 2, 64] bits exactly.
    rng = np.random.default_rng(26123199)
    raw_bits = torch.from_numpy(rng.integers(0, 2, size=(4, 1, 2, 64)).astype(np.float32))
    flat128 = representations.encode_representation(
        raw_bits, 'R3_skinny_gpd_flat128', backstep_rounds=7
    )
    folded = representations.encode_representation(
        raw_bits, 'R3_skinny_gpd', backstep_rounds=7
    )
    assert tuple(flat128.shape) == (4, 2, 64)
    np.testing.assert_array_equal(
        flat128.reshape(4, 128).numpy(), folded[:, :8, :].reshape(4, 128).numpy()
    )

    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1024)
    cases: tuple[tuple[str, str, str, tuple[config.RepMode, ...]], ...] = (
        (
            'skinny-r7-full40.json',
            'dbitnet-full40-skinny-e2e',
            'SKINNY',
            ('R0', 'R3_skinny_gpd_flat128'),
        ),
        (
            'speck-r7-full40.json',
            'dbitnet-full40-speck-e2e',
            'SPECK',
            ('R0',),
        ),
    )
    for fname, run_id, cipher, exp_modes in cases:
        raw = json.loads((PROSPECTIVE_DBITNET_CONFIG_DIR / fname).read_text(encoding='utf-8'))
        parsed = config.parse(raw)
        assert parsed.epochs == 40
        assert parsed.lr == 0.002
        assert parsed.modes == exp_modes
        cfg = replace(
            parsed,
            device='cuda:0',
            train=4,
            dev=4,
            test=4,
            batch=2,
            eval_batch=2,
            epochs=3,
        )
        monkeypatch.setattr(application, 'load_config', lambda _p, _cfg=cfg: _cfg)
        monkeypatch.setattr(secrets, 'token_bytes', lambda n: bytes(range(n)))
        monkeypatch.setattr(application, 'validate_output_root', lambda p, **_kw: p)
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
        monkeypatch.setattr(
            torch.cuda, 'get_device_properties', lambda _d: Mock(total_memory=48 * 1024**3)
        )
        monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda _f, _d: None)
        monkeypatch.setattr(torch.nn.Module, 'to', lambda self, *_a, **_kw: self)
        orig_tensor = torch.tensor

        def cpu_tensor(
            data: Any, *args: Any, _orig: Any = orig_tensor, **kwargs: Any
        ) -> Any:
            kwargs['device'] = 'cpu'
            return _orig(data, *args, **kwargs)

        monkeypatch.setattr(torch, 'tensor', cpu_tensor)
        _install_fake_runtime(monkeypatch)

        rc = application.main([
            'run',
            '--config',
            str(PROSPECTIVE_DBITNET_CONFIG_DIR / fname),
            '--root',
            str(tmp_path),
            '--id',
            run_id,
        ])
        assert rc == 0
        assert 'CROSS_REP_FINAL_BUDGET_OK' in capsys.readouterr().out
        saved = read_saved(tmp_path, run_id)
        assert saved['status'] == 'SUCCEEDED'
        report.verify_saved(saved, cfg)

        summary = saved['summary']
        assert isinstance(summary, dict)
        assert summary['matched_policy']['optimizer'] == 'Adam'
        assert summary['matched_policy']['loss'] == 'mse_sigmoid'
        assert summary['matched_policy']['schedule'] == 'cyclic_10ep_bellini'
        assert summary['matched_policy']['gradient_clip_norm'] is None
        for mode in exp_modes:
            slot = config.model_slot(cipher, mode)
            assert summary['models'][slot]['effective_input_shape'] == [1, 128]
            assert summary['models'][slot]['dilation_rates'] == [63, 31, 15, 7, 3]
            assert summary['models'][slot]['parameter_count'] == 387_777

    # Also verify R3_speck_gpd_flat128 and 40-epoch BCE SPECK config E2E.
    flat_speck = representations.encode_representation(raw_bits, 'R3_speck_gpd_flat128')
    fold_speck = representations.encode_representation(raw_bits, 'R3_speck_gpd')
    assert tuple(flat_speck.shape) == (4, 2, 64)
    np.testing.assert_array_equal(
        flat_speck.reshape(4, 128).numpy(), fold_speck[:, :4, :].reshape(4, 128).numpy()
    )
    raw_bce = json.loads(
        (PROSPECTIVE_DBITNET_CONFIG_DIR / 'speck-r7-full40-bce.json').read_text(encoding='utf-8')
    )
    parsed_bce = config.parse(raw_bce)
    assert parsed_bce.epochs == 40
    assert parsed_bce.lr == 0.001
    assert parsed_bce.modes == ('R0', 'R3_speck_gpd_flat128')
    cfg_bce = replace(
        parsed_bce,
        device='cuda:0',
        train=4,
        dev=4,
        test=4,
        batch=2,
        eval_batch=2,
        epochs=3,
    )
    monkeypatch.setattr(application, 'load_config', lambda _p, _cfg=cfg_bce: _cfg)
    rc_bce = application.main([
        'run',
        '--config',
        str(PROSPECTIVE_DBITNET_CONFIG_DIR / 'speck-r7-full40-bce.json'),
        '--root',
        str(tmp_path),
        '--id',
        'dbitnet-full40-speck-bce-e2e',
    ])
    assert rc_bce == 0
    assert 'CROSS_REP_FINAL_BUDGET_OK' in capsys.readouterr().out
    saved_bce = read_saved(tmp_path, 'dbitnet-full40-speck-bce-e2e')
    assert saved_bce['status'] == 'SUCCEEDED'
    report.verify_saved(saved_bce, cfg_bce)
    assert saved_bce['summary']['matched_policy']['optimizer'] == 'AdamW'
    assert saved_bce['summary']['matched_policy']['schedule'] == 'update cosine'


def test_prospective_gpd_speck_r8_config_and_gpu1_strata_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cipher_lab_plugins.cross_rep import config, device_gate

    cfg_path = (
        Path(__file__).resolve().parents[1] / 'configs' / 'cross-rep-gpd' / 'speck-r8.json'
    )
    parsed = config.load_config(cfg_path)
    assert parsed.cipher == 'SPECK'
    assert parsed.rounds == 8
    assert parsed.modes == ('R0+', 'R2', 'R3_speck_gpd')
    assert parsed.task.difference == (0x80, 0x80000000)

    gpu1_uuid = 'GPU-f80e8056-5b1a-a0c7-9b34-fb86b20206d5'
    strata_exe = (
        r'C:\Users\1304Lijinlin\AppData\Local\Strata\components\shapes\q4_lite'
        r'\engine\0.1.79-windows-x86_64-cuda-cuda13\strata-q4-lite.exe'
    )
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', gpu1_uuid)
    monkeypatch.setenv('CROSS_REP_ALLOW_GPU1_STRATA_PID', '11792')

    def fake_run(cmd: list[str], **_kw: Any) -> Any:
        if '--query-gpu=' in cmd[3]:
            return Mock(returncode=0, stderr='', stdout=f'1, {gpu1_uuid}, 14209, 0\n')
        return Mock(
            returncode=0,
            stderr='',
            stdout=(
                f'{gpu1_uuid}, 4, [Insufficient Permissions]\n'
                f'{gpu1_uuid}, 11792, {strata_exe}\n'
            ),
        )

    monkeypatch.setattr(subprocess, 'run', fake_run)
    rec = device_gate.check_device()
    assert rec == {'physical_index': 1, 'uuid': gpu1_uuid, 'free_mib': 14209, 'utilization_pct': 0}

    def fake_run_low_mem(cmd: list[str], **_kw: Any) -> Any:
        if '--query-gpu=' in cmd[3]:
            return Mock(returncode=0, stderr='', stdout=f'1, {gpu1_uuid}, 9999, 0\n')
        return Mock(returncode=0, stderr='', stdout=f'{gpu1_uuid}, 11792, {strata_exe}\n')

    monkeypatch.setattr(subprocess, 'run', fake_run_low_mem)
    with pytest.raises(RuntimeError, match='CROSS_REP_DEVICE_DENIED'):
        device_gate.check_device()



