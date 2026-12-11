"""Persistent new SIMECK/CHAM keys only; never rewrite or copy the legacy archive."""
from __future__ import annotations

import os
import re
import secrets
import stat
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from ...innovation1.source import no_reparse

KEY_LAYOUT = (('simeck', 16), ('cham', 16))
_SIZE = 64
_INVALID = 'invalid key archive'


def _private(info: os.stat_result, allowed: int) -> None:
    # Windows launcher verifies a protected owner+SYSTEM parent DACL. Files inherit
    # that private parent ACL; they must NOT acquire a contradictory protected DACL.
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
    return os.open(path, flags | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0),
                   0o600)


def _location(path: Path, parent: os.stat_result, opened: os.stat_result, size: int) -> None:
    current = no_reparse(path).lstat()
    _file(current, size)
    if (not os.path.samestat(opened, current)
            or not os.path.samestat(parent, _directory(path))):
        raise ValueError(_INVALID)


def _pairs(raw: bytes) -> None:
    if raw[:16] == raw[16:32] or raw[32:48] == raw[48:64]:
        raise ValueError(_INVALID)


def read(path: Path, expected_sha: str) -> bytes:
    """Strictly reopen exactly 64B in simeck K01/K02, cham K01/K02 order."""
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
            _location(path, parent, opened, _SIZE)
        if len(raw) != _SIZE or sha256(raw).hexdigest() != expected_sha:
            raise ValueError(_INVALID)
        _pairs(raw)
        return raw
    except Exception:
        # Filesystem/provider faults can include the private location or bytes.
        pass
    raise ValueError(_INVALID)


def _prepare(path: Path, *, draw: Callable[[int], bytes]) -> str:
    """One attempt, with a typed entropy seam for public-fixture tests."""
    try:
        parent = _directory(path)
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError(_INVALID)
        keys: list[bytes] = []
        for _cipher, size in KEY_LAYOUT:
            for _index in (1, 2):
                key = draw(size)
                if type(key) is not bytes or len(key) != size:
                    raise ValueError(_INVALID)
                keys.append(key)
            if keys[-1] == keys[-2]:
                raise ValueError(_INVALID)
        raw = b''.join(keys)
        digest = sha256(raw).hexdigest()
        # Failed creations are retained, not cleaned up or retried.
        with open(path, 'x+b', opener=_open) as stream:
            opened = os.fstat(stream.fileno())
            _file(opened, 0)
            _location(path, parent, opened, 0)
            if stream.write(raw) != _SIZE:
                raise ValueError(_INVALID)
            stream.flush()
            os.fsync(stream.fileno())
            _file(os.fstat(stream.fileno()), _SIZE)
            _location(path, parent, opened, _SIZE)
            # Read the created descriptor, never a separately admitted path snapshot.
            # A matching replacement cannot mask changes to the original file.
            stream.seek(0)
            readback = stream.read(_SIZE + 1)
            if (len(readback) != _SIZE or readback != raw
                    or sha256(readback).hexdigest() != digest):
                raise ValueError(_INVALID)
            _file(os.fstat(stream.fileno()), _SIZE)
            _location(path, parent, opened, _SIZE)
        return digest
    except Exception:
        pass
    raise ValueError(_INVALID)


def prepare(path: Path) -> str:
    """Exclusively create new64 in an already private directory; return only its SHA."""
    return _prepare(path, draw=secrets.token_bytes)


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
