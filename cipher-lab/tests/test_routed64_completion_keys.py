"""Private-file engineering with public literal bytes and injected entropy only."""
from __future__ import annotations

import os
import secrets
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from cipher_lab_plugins.direct_block.routed64_completion import key_archive as subject

RAW = bytes(range(64))
PIN = sha256(RAW).hexdigest()


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    tmp_path.chmod(0o700)
    return tmp_path / 'keys.bin'


def prepare(path: Path) -> str:
    draws = iter((RAW[:16], RAW[16:32], RAW[32:48], RAW[48:]))

    def draw(size: int) -> bytes:
        assert size == 16
        return next(draws)

    return subject._prepare(path, draw=draw)


def test_public_prepare_uses_only_explicit_fake_entropy(
    archive: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    draws: list[int] = []

    def fake(size: int) -> bytes:
        draws.append(size)
        start = 16 * (len(draws) - 1)
        return RAW[start:start + size]

    # The existing isolation guard forbids entropy unless this public literal
    # provider is explicitly installed. No production entropy is requested.
    monkeypatch.setattr(secrets, 'token_bytes', fake)
    assert subject.prepare(archive) == PIN
    assert draws == [16] * 4
    assert subject.read(archive, PIN) == RAW


def test_exclusive_prepare_and_subprocess_reopen(archive: Path) -> None:
    assert subject.KEY_LAYOUT == (('simeck', 16), ('cham', 16))
    assert prepare(archive) == PIN
    assert archive.read_bytes() == RAW and subject.read(archive, PIN) == RAW
    assert archive.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match='^invalid key archive$'):
        prepare(archive)
    assert archive.read_bytes() == RAW
    script = '''
import os, secrets, sys
from pathlib import Path
from cipher_lab_plugins.direct_block.routed64_completion.key_archive import read
def forbidden(*args, **kwargs):
    raise AssertionError('entropy is forbidden')
os.urandom = secrets.token_bytes = forbidden
assert read(Path(sys.argv[1]), sys.argv[2]) == bytes(range(64))
'''
    child = subprocess.run([sys.executable, '-B', '-S', '-c', script, str(archive), PIN],
                           check=False, capture_output=True, text=True, timeout=15)
    assert (child.returncode, child.stdout, child.stderr) == (0, '', '')


def test_cli_prepare_and_read_in_separate_processes(archive: Path) -> None:
    script = '''
import os, runpy, secrets
start = 0
def forbidden(*args, **kwargs):
    raise AssertionError('private entropy forbidden')
def draw(size):
    global start
    assert size == 16
    raw = bytes(range(start, start + size))
    start += size
    return raw
os.urandom = forbidden
secrets.token_bytes = draw
runpy.run_module('cipher_lab_plugins.direct_block.routed64_completion.key_archive',
                 run_name='__main__')
'''
    child = subprocess.run([sys.executable, '-B', '-S', '-c', script, str(archive)],
                           check=False, capture_output=True, text=True, timeout=15)
    assert (child.returncode, child.stdout, child.stderr) == (0, PIN + '\n', '')
    assert subject.read(archive, child.stdout.strip()) == RAW


@pytest.mark.parametrize('fault', ['missing', 'short', 'long', 'digest', 'uppercase', 'newline',
                                   'duplicate0', 'duplicate1', 'file_mode', 'directory_mode',
                                   'hardlink', 'symlink', 'parent_link', 'ancestor_link',
                                   'relative', 'name', 'fifo', 'uid'])
def test_strict_read(archive: Path, fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = RAW
    if fault == 'short':
        raw = raw[:-1]
    elif fault == 'long':
        raw += b'x'
    elif fault == 'duplicate0':
        raw = RAW[:16] * 2 + RAW[32:]
    elif fault == 'duplicate1':
        raw = RAW[:32] + RAW[32:48] * 2
    archive.write_bytes(raw)
    archive.chmod(0o600)
    pin = sha256(raw).hexdigest()
    if fault == 'missing':
        archive.unlink()
    elif fault == 'digest':
        pin = '0' * 64
    elif fault == 'uppercase':
        pin = pin.upper()
    elif fault == 'newline':
        pin += '\n'
    elif fault == 'file_mode':
        archive.chmod(0o640)
    elif fault == 'directory_mode':
        archive.parent.chmod(0o750)
    elif fault == 'hardlink':
        os.link(archive, archive.with_name('other'))
    elif fault == 'symlink':
        linked = archive.with_name('linked')
        linked.mkdir(mode=0o700)
        (linked / 'keys.bin').symlink_to(archive)
        archive = linked / 'keys.bin'
    elif fault in ('parent_link', 'ancestor_link'):
        linked = archive.parent / 'linked'
        linked.symlink_to(archive.parent, target_is_directory=True)
        archive = linked / 'keys.bin'
        if fault == 'ancestor_link':
            (archive.parent / 'labels').mkdir(mode=0o700)
            archive = archive.parent / 'labels/keys.bin'
            archive.write_bytes(raw)
            archive.chmod(0o600)
    elif fault == 'relative':
        archive = Path('keys.bin')
    elif fault == 'name':
        archive = archive.with_name('other.bin')
    elif fault == 'fifo':
        archive.unlink()
        os.mkfifo(archive, 0o600)
    elif fault == 'uid':
        monkeypatch.setattr(os, 'geteuid', lambda: archive.stat().st_uid + 1)
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        subject.read(archive, pin)
    assert error.value.__context__ is None and error.value.__cause__ is None


@pytest.mark.parametrize('fault', ['existing', 'missing_parent', 'mode', 'link'])
def test_prepare_rejects_before_draw(archive: Path, fault: str) -> None:
    if fault == 'existing':
        archive.write_bytes(RAW)
        archive.chmod(0o600)
    elif fault == 'missing_parent':
        archive = archive.parent / 'missing/keys.bin'
    elif fault == 'mode':
        archive.parent.chmod(0o750)
    elif fault == 'link':
        archive.symlink_to(archive.with_name('target'))
    draws: list[int] = []

    def forbidden(size: int) -> bytes:
        draws.append(size)
        raise AssertionError('must reject before entropy')

    with pytest.raises(ValueError, match='^invalid key archive$'):
        subject._prepare(archive, draw=forbidden)
    assert draws == []


@pytest.mark.parametrize('fault', ['provider', 'short', 'mutable', 'duplicate'])
def test_bad_entropy_is_generic_without_retry(archive: Path, fault: str) -> None:
    draws: list[int] = []

    def draw(size: int) -> bytes:
        draws.append(size)
        if len(draws) == 1 or fault == 'duplicate':
            return RAW[:16]
        if fault == 'provider':
            raise RuntimeError('private entropy arguments')
        if fault == 'mutable':
            return bytearray(16)  # type: ignore[return-value]
        return b'short'

    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        subject._prepare(archive, draw=draw)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert draws == [16, 16] and not archive.exists()


def test_create_race_never_overwrites(archive: Path) -> None:
    calls = 0

    def draw(size: int) -> bytes:
        nonlocal calls
        if calls == 0:
            archive.write_bytes(b'public existing fixture')
            archive.chmod(0o600)
        calls += 1
        return bytes([calls]) * size

    with pytest.raises(ValueError, match='^invalid key archive$'):
        subject._prepare(archive, draw=draw)
    assert archive.read_bytes() == b'public existing fixture'


@pytest.mark.parametrize('replacement', ['file', 'parent'])
def test_prepare_rejects_same_content_identity_replacement_during_readback(
    archive: Path, monkeypatch: pytest.MonkeyPatch, replacement: str,
) -> None:
    retained: list[Path] = []
    synced: list[os.stat_result] = []

    def sync(fd: int) -> None:
        synced.append(os.fstat(fd))
        assert synced[-1].st_size == 64
        if replacement == 'file':
            saved = archive.with_name('original-retained.bin')
            archive.rename(saved)
        else:
            saved_parent = archive.parent.with_name(archive.parent.name + '-retained')
            archive.parent.rename(saved_parent)
            archive.parent.mkdir(mode=0o700)
            saved = saved_parent / archive.name
        retained.append(saved)
        archive.write_bytes(RAW)
        archive.chmod(0o600)

    # Fault occurs while the created descriptor is open, before any readback.
    monkeypatch.setattr(os, 'fsync', sync)
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        prepare(archive)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert len(synced) == 1
    assert archive.read_bytes() == RAW and archive.stat().st_mode & 0o777 == 0o600
    assert archive.parent.stat().st_mode & 0o777 == 0o700
    assert len(retained) == 1 and retained[0].read_bytes() == RAW
    assert os.path.samestat(synced[0], retained[0].stat())
    assert not os.path.samestat(archive.stat(), retained[0].stat())
    # Neither the failed original creation nor the replacement may be cleaned up.
    with pytest.raises(ValueError, match='^invalid key archive$'):
        prepare(archive)
    assert len(synced) == 1
    assert retained[0].read_bytes() == archive.read_bytes() == RAW


def test_prepare_rejects_corrupt_original_despite_transient_matching_path_read(
    archive: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_read = subject.read
    originals: list[os.stat_result] = []
    reads: list[tuple[Path, str]] = []
    corrupt = b'!' + RAW[1:]

    def sync(fd: int) -> None:
        originals.append(os.fstat(fd))
        os.lseek(fd, 0, os.SEEK_SET)
        assert os.write(fd, b'!') == 1
        assert archive.read_bytes() == corrupt
        assert os.path.samestat(originals[0], archive.stat())

    def transient_read(path: Path, pin: str) -> bytes:
        reads.append((path, pin))
        saved = archive.with_name('original-retained.bin')
        archive.rename(saved)  # A: original descriptor's corrupted file.
        archive.write_bytes(RAW)  # B: matching bytes only during the path read.
        archive.chmod(0o600)
        try:
            raw = original_read(path, pin)
            assert raw == RAW
        finally:
            archive.rename(archive.with_name('matching-retained.bin'))
            saved.rename(archive)  # Restore A before prepare's final _location.
        assert os.path.samestat(originals[0], archive.stat())
        assert sha256(archive.read_bytes()).hexdigest() != pin
        return raw

    monkeypatch.setattr(os, 'fsync', sync)
    monkeypatch.setattr(subject, 'read', transient_read)
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        prepare(archive)
    assert error.value.__context__ is None and error.value.__cause__ is None
    # The corruption hook really ran. New prepare reads the same fd and never
    # consults path read; the old implementation invokes it and wrongly succeeds.
    assert len(originals) == 1 and reads == []
    assert os.path.samestat(originals[0], archive.stat())
    assert archive.read_bytes() == corrupt
    with pytest.raises(ValueError, match='^invalid key archive$'):
        prepare(archive)
    assert len(originals) == 1 and archive.read_bytes() == corrupt


def test_prepare_readback_does_not_invoke_independent_path_reader(
    archive: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[tuple[Path, str]] = []

    def forbidden_read(path: Path, pin: str) -> bytes:
        reads.append((path, pin))
        raise AssertionError('prepare must read its still-open created descriptor')

    monkeypatch.setattr(subject, 'read', forbidden_read)
    assert prepare(archive) == PIN
    assert reads == [] and archive.read_bytes() == RAW


@pytest.mark.parametrize('fault', ['fsync', 'changed'])
def test_failed_write_retained_never_retried(
    archive: Path, fault: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def sync(fd: int) -> None:
        assert os.fstat(fd).st_size == 64
        if fault == 'fsync':
            raise OSError('private fsync path')
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, b'!')

    monkeypatch.setattr(os, 'fsync', sync)
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        prepare(archive)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert archive.exists()
    with pytest.raises(ValueError, match='^invalid key archive$'):
        prepare(archive)
