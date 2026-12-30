from __future__ import annotations

import importlib.util
import os
import sqlite3
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
from fastapi.testclient import TestClient

from cipher_agent.extraction.sandbox import (
    _RUNNER_SCRIPT,
    _build_sandbox_env,
    _resolve_numpy_site_dir,
)
from cipher_agent.web import app as web_app
from cipher_agent.web import manager as web_manager
from cipher_agent.web.reader import _sqlite_readonly_uris

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_build_sandbox_env_windows_and_posix(tmp_path: Path) -> None:
    fake_env = {
        "PATH": r"C:\Windows\System32;C:\Python312",
        "SYSTEMROOT": r"C:\Windows",
        "WINDIR": r"C:\Windows",
        "COMSPEC": r"C:\Windows\System32\cmd.exe",
        "PATHEXT": ".COM;.EXE;.BAT;.CMD",
        "CIPHER_AGENT_API_KEY": "sk-secret-must-never-leak",
    }

    win_env = _build_sandbox_env(tmp_path, is_windows=True, base_env=fake_env)
    assert win_env["SYSTEMROOT"] == r"C:\Windows"
    assert win_env["WINDIR"] == r"C:\Windows"
    assert win_env["COMSPEC"] == r"C:\Windows\System32\cmd.exe"
    assert win_env["PATHEXT"] == ".COM;.EXE;.BAT;.CMD"
    assert win_env["TEMP"] == str(tmp_path)
    assert win_env["TMP"] == str(tmp_path)
    assert win_env["USERPROFILE"] == str(tmp_path)
    assert "CIPHER_AGENT_API_KEY" not in win_env

    posix_env = _build_sandbox_env(tmp_path, is_windows=False, base_env=fake_env)
    assert "SYSTEMROOT" not in posix_env
    assert "TEMP" not in posix_env
    assert posix_env["HOME"] == str(tmp_path)
    assert "CIPHER_AGENT_API_KEY" not in posix_env


def test_sandbox_runner_handles_missing_resource_module(tmp_path: Path) -> None:
    """Simulate Windows where stdlib ``resource`` does not exist."""
    runner_path = tmp_path / "sandbox_runner.py"
    runner_path.write_text(_RUNNER_SCRIPT, encoding="utf-8")

    shim = (
        "import sys\n"
        "sys.modules['resource'] = None\n"
        "import importlib.util\n"
        f"sys.argv = ['sandbox_runner.py', '', '', '', '5', '256', {_resolve_numpy_site_dir()!r}]\n"
        f"spec = importlib.util.spec_from_file_location('runner', {str(runner_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert mod._resource is None\n"
        "mod._apply_limits(5.0, 256, memory=True)\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", shim],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_sqlite_readonly_uris_posix_and_windows(tmp_path: Path) -> None:
    win_db = PureWindowsPath(r"C:\Users\Alice Bob\runs\run#1\checkpoints.sqlite")
    ro_uri, imm_uri = _sqlite_readonly_uris(win_db)
    assert ro_uri == "file:///C:/Users/Alice%20Bob/runs/run%231/checkpoints.sqlite?mode=ro"
    assert (
        imm_uri
        == "file:///C:/Users/Alice%20Bob/runs/run%231/checkpoints.sqlite?mode=ro&immutable=1"
    )

    posix_db = PurePosixPath("/tmp/alice bob/run#1/checkpoints.sqlite")
    p_ro, p_imm = _sqlite_readonly_uris(posix_db)
    assert p_ro == "file:///tmp/alice%20bob/run%231/checkpoints.sqlite?mode=ro"
    assert p_imm == "file:///tmp/alice%20bob/run%231/checkpoints.sqlite?mode=ro&immutable=1"

    spaced_dir = tmp_path / "dir with space#1"
    spaced_dir.mkdir()
    real_db = spaced_dir / "checkpoints.sqlite"
    with sqlite3.connect(real_db) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.execute("INSERT INTO t VALUES (42)")
        conn.commit()
    real_ro, real_imm = _sqlite_readonly_uris(real_db.resolve())
    for uri in (real_ro, real_imm):
        with sqlite3.connect(uri, uri=True) as conn:
            row = conn.execute("SELECT x FROM t").fetchone()
            assert row == (42,)


def test_pid_alive_dispatches_to_windows_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    assert web_manager._pid_alive(os.getpid()) is True
    assert web_manager._pid_alive(-1) is False
    assert web_manager._pid_alive(0) is False

    seen: list[int] = []

    def fake_win_alive(pid: int) -> bool:
        seen.append(pid)
        return pid == 4242

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(web_manager, "_pid_alive_windows", fake_win_alive)
    assert web_manager._pid_alive(4242) is True
    assert web_manager._pid_alive(9999) is False
    assert seen == [4242, 9999]


def test_health_reports_cpu_gpu_and_torch_cuda_combinations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    app = web_app.create_app(
        runs_root,
        configs_dir=PROJECT_ROOT / "configs",
        pi_models_path=tmp_path / "missing-models.json",
    )

    with TestClient(app) as client:
        # Case 1: GPU hardware + CUDA PyTorch -> cuda_available=True, recommended_device="cuda:0"
        monkeypatch.setattr(web_app, "_hw_cache", None)
        monkeypatch.setattr(web_app, "_detect_cpu", lambda: (16, "TestCPU 9950X"))
        monkeypatch.setattr(
            web_app, "_detect_gpu_hardware", lambda: (True, "RTX 5080", 16384)
        )
        monkeypatch.setattr(web_app, "_detect_torch_runtime", lambda: (True, "12.8"))
        r1 = client.get("/api/v1/health").json()
        assert r1["cpu_count"] == 16
        assert r1["cpu_name"] == "TestCPU 9950X"
        assert r1["gpu_hardware_detected"] is True
        assert r1["gpu_name"] == "RTX 5080"
        assert r1["gpu_memory_mib"] == 16384
        assert r1["torch_installed"] is True
        assert r1["torch_cuda_version"] == "12.8"
        assert r1["cuda_available"] is True
        assert r1["recommended_device"] == "cuda:0"

        # Case 2: GPU hardware present, but user installed CPU-only PyTorch -> cpu recommended
        monkeypatch.setattr(web_app, "_hw_cache", None)
        monkeypatch.setattr(web_app, "_detect_torch_runtime", lambda: (True, None))
        r2 = client.get("/api/v1/health").json()
        assert r2["gpu_hardware_detected"] is True
        assert r2["gpu_name"] == "RTX 5080"
        assert r2["torch_installed"] is True
        assert r2["torch_cuda_version"] is None
        assert r2["cuda_available"] is False
        assert r2["recommended_device"] == "cpu"

        # Case 3: CPU-only machine -> cpu recommended
        monkeypatch.setattr(web_app, "_hw_cache", None)
        monkeypatch.setattr(web_app, "_detect_gpu_hardware", lambda: (False, None, None))
        r3 = client.get("/api/v1/health").json()
        assert r3["gpu_hardware_detected"] is False
        assert r3["gpu_name"] is None
        assert r3["cuda_available"] is False
        assert r3["recommended_device"] == "cpu"


def test_build_release_produces_clean_windows_and_linux_packages(tmp_path: Path) -> None:
    script_path = PROJECT_ROOT / "scripts" / "build_release.py"
    spec = importlib.util.spec_from_file_location("build_release_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    artifacts = mod.build_releases(PROJECT_ROOT, tmp_path, version="0.1.0-test")
    win_zip = artifacts["windows_zip"]
    linux_tar = artifacts["linux_tar_gz"]
    checksums = artifacts["checksums"]
    assert win_zip.is_file()
    assert linux_tar.is_file()
    assert checksums.is_file()
    checksum_text = checksums.read_text(encoding="utf-8")
    assert win_zip.name in checksum_text
    assert linux_tar.name in checksum_text

    with zipfile.ZipFile(win_zip, "r") as zf:
        names = set(zf.namelist())
        assert "cipher-agent-windows/start-web.bat" in names
        assert "cipher-agent-windows/start-web.ps1" in names
        assert "cipher-agent-windows/switch-gpu-cpu.bat" in names
        assert "cipher-agent-windows/QUICKSTART-WINDOWS.txt" in names
        assert "cipher-agent-windows/src/cipher_agent/web/static/index.html" in names
        assert "cipher-agent-windows/configs/budget-smoke.json" in names
        assert "cipher-agent-windows/examples/speck64/speck64_128.py" in names
        assert "cipher-agent-windows/start-web.sh" not in names
        for name in names:
            assert "/.venv/" not in name
            assert "/runs/" not in name
            assert "__pycache__" not in name
            assert "node_modules" not in name
        ps1_raw = zf.read("cipher-agent-windows/start-web.ps1")
        assert ps1_raw.startswith(b"\xef\xbb\xbf")
        assert b"\r\n" in ps1_raw

    with tarfile.open(linux_tar, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        assert "cipher-agent-linux/start-web.sh" in members
        assert (members["cipher-agent-linux/start-web.sh"].mode & 0o111) != 0
        assert "cipher-agent-linux/QUICKSTART-LINUX.txt" in members
        assert "cipher-agent-linux/src/cipher_agent/web/static/index.html" in members
        assert "cipher-agent-linux/configs/budget-smoke.json" in members
        assert "cipher-agent-linux/examples/speck64/speck64_128.py" in members
        assert "cipher-agent-linux/start-web.bat" not in members
        for name in members:
            assert "/.venv/" not in name
            assert "/runs/" not in name
            assert "__pycache__" not in name
            assert "node_modules" not in name
