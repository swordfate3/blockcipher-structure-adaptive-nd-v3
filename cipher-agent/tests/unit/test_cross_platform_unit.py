from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from cipher_agent.extraction.sandbox import (
    _RUNNER_SCRIPT,
    _build_sandbox_env,
    _resolve_numpy_site_dir,
)
from cipher_agent.web import manager as web_manager
from cipher_agent.web.reader import _sqlite_readonly_uris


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

    # Real SQLite open check with spaces and '#' in path on current OS.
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
