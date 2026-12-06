"""Prepare and verify the private Routed64 synthetic key archive."""
from __future__ import annotations

import os
import re
import secrets
import stat
import sys
from hashlib import sha256
from pathlib import Path

from ...innovation1.source import no_reparse

KEY_LAYOUT = (('simon', 16), ('skinny', 8), ('speck', 16))
_SIZE = sum(2 * size for _, size in KEY_LAYOUT)
_INVALID = 'invalid key archive'


def _private(info: os.stat_result, allowed: int) -> None:
    # On Windows the launcher supplies and verifies the owner + SYSTEM ACL.
    if os.name == 'posix' and (info.st_uid != os.geteuid()
                              or stat.S_IMODE(info.st_mode) & ~allowed):
        raise ValueError(_INVALID)


def _directory(path: Path) -> os.stat_result:
    if not path.is_absolute() or path.name != 'keys.bin':
        raise ValueError(_INVALID)
    info = no_reparse(path.parent).lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(_INVALID)
    _private(info, 0o700)
    return info


def _file(info: os.stat_result, size: int) -> None:
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size
            or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(_INVALID)
    _private(info, 0o600)


def _open(path: str, flags: int) -> int:
    # O_NONBLOCK keeps a raced FIFO from blocking before the descriptor check.
    return os.open(path, flags | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0),
                   0o600)


def _check_location(path: Path, parent: os.stat_result, opened: os.stat_result, size: int) -> None:
    current = no_reparse(path).lstat()
    _file(current, size)
    if (not os.path.samestat(opened, current)
            or not os.path.samestat(parent, _directory(path))):
        raise ValueError(_INVALID)


def _check_pairs(raw: bytes) -> None:
    offset = 0
    for _, size in KEY_LAYOUT:
        if raw[offset:offset + size] == raw[offset + size:offset + 2 * size]:
            raise ValueError(_INVALID)
        offset += 2 * size


def read(path: Path, expected_sha: str) -> bytes:
    """Read the six packed keys under a lowercase SHA-256 pin."""
    try:
        if type(expected_sha) is not str or not re.fullmatch('[0-9a-f]{64}', expected_sha):
            raise ValueError(_INVALID)
        parent = _directory(path)
        before = no_reparse(path).lstat()
        _file(before, _SIZE)
        with open(path, 'rb', opener=_open) as stream:
            opened = os.fstat(stream.fileno())
            _file(opened, _SIZE)
            if not os.path.samestat(before, opened):
                raise ValueError(_INVALID)
            raw = stream.read(_SIZE + 1)
            _file(os.fstat(stream.fileno()), _SIZE)
            _check_location(path, parent, opened, _SIZE)
        if len(raw) != _SIZE or sha256(raw).hexdigest() != expected_sha:
            raise ValueError(_INVALID)
        _check_pairs(raw)
        return raw
    except (OSError, ValueError, OverflowError):
        pass
    raise ValueError(_INVALID)


def _draw(size: int) -> bytes:
    try:
        raw = secrets.token_bytes(size)
    except Exception:
        # Entropy provider exceptions can contain private details.
        pass
    else:
        if type(raw) is bytes and len(raw) == size:
            return raw
    raise ValueError(_INVALID)


def prepare(path: Path) -> str:
    """Exclusively create an archive in the launcher's private directory."""
    try:
        parent = _directory(path)
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError(_INVALID)

        pairs: list[bytes] = []
        for _, size in KEY_LAYOUT:
            first, second = _draw(size), _draw(size)
            if first == second:
                raise ValueError(_INVALID)
            pairs.extend((first, second))
        raw = b''.join(pairs)
        digest = sha256(raw).hexdigest()

        # Keep any failed exclusive creation in place so a rerun cannot reuse it.
        with open(path, 'xb', opener=_open) as stream:
            opened = os.fstat(stream.fileno())
            _file(opened, 0)
            _check_location(path, parent, opened, 0)
            if stream.write(raw) != _SIZE:
                raise ValueError(_INVALID)
            stream.flush()
            os.fsync(stream.fileno())
            _check_location(path, parent, opened, _SIZE)
        if read(path, digest) == raw:
            return digest
    except (OSError, ValueError, OverflowError):
        pass
    raise ValueError(_INVALID)


def _main() -> int:
    try:
        if len(sys.argv) != 2:
            raise ValueError(_INVALID)
        digest = prepare(Path(sys.argv[1]))
    except ValueError:
        print(_INVALID, file=sys.stderr)
        return 1
    print(digest)
    return 0


if __name__ == '__main__':
    raise SystemExit(_main())
