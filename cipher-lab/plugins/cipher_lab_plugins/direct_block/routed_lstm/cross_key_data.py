"""Validate a packed synthetic PRESENT-80 key batch and label one key's panel."""
from __future__ import annotations

import os
import re
import stat
from hashlib import sha256
from pathlib import Path

import numpy as np

from cipher_lab.execution import Meter

from ...innovation1.source import no_reparse
from ..fit import Labels
from ..present64_frontier.data import Encrypt, Words, _binary

_KEY_BYTES = 10
_MAX_ROWS = 65_536


def _open_batch(path: str, flags: int) -> int:
    # On POSIX, refuse a raced leaf symlink and avoid waiting on a raced FIFO.
    return os.open(path, flags | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))


def read_batch(path: Path, expected_sha256: str, count: int) -> bytes:
    """Read count unique 10-byte keys in file order under a lowercase SHA-256 pin."""
    if (type(count) is not int or count <= 0 or type(expected_sha256) is not str
            or not re.fullmatch('[0-9a-f]{64}', expected_sha256)):
        raise ValueError('invalid key batch')
    size = _KEY_BYTES * count
    try:
        path = no_reparse(path)
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_size != size:
            raise ValueError
        with open(path, 'rb', buffering=0, opener=_open_batch) as stream:
            opened = os.fstat(stream.fileno())
            if (not stat.S_ISREG(opened.st_mode) or not os.path.samestat(before, opened)
                    or opened.st_size != size):
                raise ValueError
            raw = stream.read(size + 1)
        if (os.path.samestat(opened, no_reparse(path).lstat()) and raw is not None
                and len(raw) == size and sha256(raw).hexdigest() == expected_sha256
                and len({raw[i:i + _KEY_BYTES] for i in range(0, size, _KEY_BYTES)}) == count):
            return raw
    except (OSError, ValueError, OverflowError):
        pass
    raise ValueError('invalid key batch')


def labels(raw: bytes, *, ordinal: int, points: Words, meter: Meter, encrypt: Encrypt) -> Labels:
    """Label the fixed points for one 1-based key using a whitened r3 prefix oracle."""
    if (type(raw) is not bytes or len(raw) % _KEY_BYTES or type(ordinal) is not int
            or not 1 <= ordinal <= len(raw) // _KEY_BYTES):
        raise ValueError('invalid packed key batch or ordinal')
    if (type(points) is not np.ndarray or points.dtype != np.uint64 or points.ndim != 1
            or not points.flags.c_contiguous or not 1 <= len(points) <= _MAX_ROWS):
        raise ValueError('invalid plaintext panel')

    offset = (ordinal - 1) * _KEY_BYTES
    value = int.from_bytes(raw[offset:offset + _KEY_BYTES], 'big')
    key = (value & 0xffffffff, (value >> 32) & 0xffffffff, value >> 64)
    rows = len(points)
    supplied = np.frombuffer(points.tobytes(), dtype=np.uint64)
    meter.reserve('real_blocks', rows)
    try:
        result: Words | None = encrypt(supplied, key, (3,))
    except Exception:
        result = None
    if (type(result) is not np.ndarray or result.dtype != np.uint64 or result.shape != (rows, 1)
            or not result.flags.c_contiguous or supplied.shape != (rows,)
            or supplied.dtype != np.uint64 or np.shares_memory(result, supplied)
            or np.shares_memory(result, points)):
        raise ValueError('invalid label block response')
    meter.complete('real_blocks', rows)
    # encrypt_prefixes supplies the final whitening. _binary emits MSB0 bits.
    target = _binary(result[:, 0])
    meter.check()
    return target
