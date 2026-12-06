"""Exercise the private archive using only deterministic artificial key draws."""
from __future__ import annotations

import importlib
import os
import secrets
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import pytest

_MODULE = 'cipher_lab_plugins.direct_block.routed64_frontier.key_archive'
_RAW = bytes(range(80))
_SHA = sha256(_RAW).hexdigest()


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    tmp_path.chmod(0o700)
    return tmp_path / 'keys.bin'


@pytest.fixture
def subject() -> ModuleType:
    return importlib.import_module(_MODULE)


def _child(script: str, path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, '-B', '-S', '-c', script, str(path), *args],
                          check=False, capture_output=True, text=True, timeout=15)


def test_prepare_cli_then_read_in_another_process(archive: Path) -> None:
    prepared = _child(f'''
import runpy, secrets
sizes = iter((16, 16, 8, 8, 16, 16))
start = 0
def draw(size):
    global start
    assert size == next(sizes)
    raw = bytes(range(start, start + size))
    start += size
    return raw
secrets.token_bytes = draw
runpy.run_module({_MODULE!r}, run_name='__main__')
''', archive)
    assert (prepared.returncode, prepared.stdout, prepared.stderr) == (0, _SHA + '\n', '')
    read = _child(f'''
import secrets, sys
from pathlib import Path
from {_MODULE} import read
def forbidden(size):
    raise AssertionError('unexpected entropy')
secrets.token_bytes = forbidden
assert read(Path(sys.argv[1]), sys.argv[2]) == bytes(range(80))
''', archive, prepared.stdout.strip())
    assert (read.returncode, read.stdout, read.stderr) == (0, '', '')
    if os.name == 'posix':
        assert archive.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize('fault', ['relative', 'extra', 'existing'])
def test_cli_failure_is_sanitized(archive: Path, fault: str) -> None:
    archive.write_bytes(_RAW)
    archive.chmod(0o600)
    result = _child(f'''
import runpy, secrets
def forbidden(size):
    raise AssertionError('unexpected entropy')
secrets.token_bytes = forbidden
runpy.run_module({_MODULE!r}, run_name='__main__')
''', Path('keys.bin') if fault == 'relative' else archive, *(['extra'] if fault == 'extra' else []))
    assert (result.returncode, result.stdout, result.stderr) == (1, '', 'invalid key archive\n')
    assert archive.read_bytes() == _RAW


@pytest.mark.parametrize('fault', ['existing', 'missing_parent', 'leaf_link', 'parent_link',
                                   'ancestor_link', 'directory_mode'])
def test_prepare_rejects_unsafe_destination_before_entropy(
    subject: ModuleType, archive: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    if fault == 'existing':
        archive.write_bytes(_RAW)
        archive.chmod(0o600)
    elif fault == 'missing_parent':
        archive = archive.parent / 'missing' / archive.name
    elif fault == 'directory_mode':
        if os.name != 'posix':
            pytest.skip('POSIX permissions')
        archive.parent.chmod(0o750)
    else:
        archive = _link(archive, fault)
    draws: list[int] = []
    monkeypatch.setattr(secrets, 'token_bytes', draws.append)
    with pytest.raises(ValueError, match='^invalid key archive$'):
        subject.prepare(archive)
    assert draws == []
    if fault == 'existing':
        assert archive.read_bytes() == _RAW


def _link(archive: Path, kind: str) -> Path:
    try:
        if kind == 'leaf_link':
            target = archive.with_name('target.bin')
            target.write_bytes(_RAW)
            target.chmod(0o600)
            archive.symlink_to(target)
            return archive
        private = archive.parent / 'private'
        private.mkdir(mode=0o700)
        linked = archive.parent / 'linked'
        linked.symlink_to(private, target_is_directory=True)
        if kind == 'ancestor_link':
            (private / 'labels').mkdir(mode=0o700)
            return linked / 'labels' / archive.name
        return linked / archive.name
    except (OSError, NotImplementedError):
        pytest.skip('symlinks unavailable')


@pytest.mark.parametrize('fault', ['missing', 'short', 'long', 'sha', 'uppercase', 'newline',
                                   'duplicate', 'leaf_link', 'parent_link', 'ancestor_link',
                                   'file_mode', 'directory_mode'])
def test_read_rejects_invalid_archive(
    subject: ModuleType, archive: Path, fault: str,
) -> None:
    raw = _RAW
    if fault == 'short':
        raw = raw[:-1]
    elif fault == 'long':
        raw += b'\x00'
    elif fault == 'duplicate':
        raw = raw[:16] + raw[:16] + raw[32:]
    if fault in {'leaf_link', 'parent_link', 'ancestor_link'}:
        archive = _link(archive, fault)
    if fault not in {'missing', 'leaf_link'}:
        archive.write_bytes(raw)
        archive.chmod(0o600)
    if fault in {'file_mode', 'directory_mode'}:
        if os.name != 'posix':
            pytest.skip('POSIX permissions')
        if fault == 'file_mode':
            archive.chmod(0o640)
        else:
            archive.parent.chmod(0o750)
    pin = {'sha': '0' * 64, 'uppercase': _SHA.upper(), 'newline': _SHA + '\n'}.get(
        fault, sha256(raw).hexdigest(),
    )
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        subject.read(archive, pin)
    assert error.value.__context__ is None and error.value.__cause__ is None


def test_exclusive_create_refuses_a_destination_created_during_draws(
    subject: ModuleType, archive: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = iter((_RAW[:16], _RAW[16:32], _RAW[32:40], _RAW[40:48], _RAW[48:64], _RAW[64:]))
    existing = b'existing archive contents'
    archive_created = False

    def draw(size: int) -> bytes:
        nonlocal archive_created
        if not archive_created:
            archive.write_bytes(existing)
            archive.chmod(0o600)
            archive_created = True
        key = next(keys)
        assert len(key) == size
        return key

    monkeypatch.setattr(secrets, 'token_bytes', draw)
    with pytest.raises(ValueError, match='^invalid key archive$'):
        subject.prepare(archive)
    assert archive.read_bytes() == existing


@pytest.mark.parametrize('fault', ['sync_error', 'readback_mismatch'])
def test_prepare_rejects_failed_sync_or_changed_readback(
    subject: ModuleType, archive: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    keys = iter((_RAW[:16], _RAW[16:32], _RAW[32:40], _RAW[40:48], _RAW[48:64], _RAW[64:]))
    sync_sizes: list[int] = []

    def sync(fd: int) -> None:
        sync_sizes.append(os.fstat(fd).st_size)
        if fault == 'sync_error':
            raise OSError('private sync details')
        os.lseek(fd, 0, os.SEEK_SET)
        assert os.write(fd, b'\xff') == 1

    monkeypatch.setattr(secrets, 'token_bytes', lambda size: next(keys))
    monkeypatch.setattr(os, 'fsync', sync)
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        subject.prepare(archive)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert sync_sizes == [80]


@pytest.mark.parametrize('fault', ['duplicate', 'short', 'mutable', 'provider'])
def test_invalid_draw_fails_sanitized_without_retry_or_archive(
    subject: ModuleType, archive: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    draws: list[int] = []

    def draw(size: int) -> object:
        draws.append(size)
        if len(draws) == 1 or fault == 'duplicate':
            return _RAW[:16]
        if fault == 'provider':
            raise RuntimeError('private provider details')
        return b'short' if fault == 'short' else bytearray(16)

    monkeypatch.setattr(secrets, 'token_bytes', draw)
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        subject.prepare(archive)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert draws == [16, 16]
    assert not archive.exists()
