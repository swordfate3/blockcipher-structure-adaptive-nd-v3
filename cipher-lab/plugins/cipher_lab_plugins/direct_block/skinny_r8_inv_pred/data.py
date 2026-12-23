"""Pinned shared plaintexts and fail-closed, two-block-per-row S_7 labels.

The public audit carries only the keyless plaintext pins and SHA-256 of each
key. It never carries a hash of any keyed label panel (S_7 or C_8), a raw key,
or an archive path.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from os import environ
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np

from cipher_lab.execution import Meter, Stopped

from ..present64_frontier.data import Bytes, Words, _binary
from ..present_r45_transfer import data as r45
from ..routed64_frontier import key_archive as archive
from . import config

_PUB_KEY = 'f5269826fc681238'
_PUB_POINTS = (0x06034F957724D19D, 0, 2**64 - 1)
# routed64-v1 layout: simon 2x16, skinny 2x8, speck 2x16 bytes.
_SKINNY_OFFSET = 32
_SKINNY_KEY_BYTES = 8


class Panel(r45.Panel):
    """Model input C_8 with S_7 labels; the public identity is the keyless P pin.

    ``r45.Panel.plaintext_sha256`` hashes ``_points``, which here is the keyed C_8
    panel. The retained runner reads and republishes that property, so this
    subclass overrides it with the public TRAIN/TEST plaintext SHA-256. No hash
    of C_8 or S_7 may ever leave the data layer.
    """

    __slots__ = ('_public_sha',)
    _public_sha: str

    def __init__(self, points: Words, labels: Bytes, public_sha: str) -> None:
        super().__init__(points, labels)
        object.__setattr__(self, '_public_sha', public_sha)

    @property
    def plaintext_sha256(self) -> str:
        return self._public_sha


@dataclass(frozen=True, slots=True)
class Panels:
    audit: dict[str, object]
    panel: Callable[[str, str], Panel] = field(repr=False, compare=False)


class _Sample(Protocol):
    def __call__(self, meter: Meter, *, exclude: tuple[Words, ...], domain: str,
                 seed: int, rows: int) -> Words: ...


@dataclass(frozen=True, slots=True)
class _API:
    read: Callable[[Path, str], bytes]
    sample: _Sample
    prefix: Callable[[str, Words, bytes, int], Words]
    suffix: Callable[[str, Words, bytes, int, int], Words]
    verify: Callable[[str], int]


@dataclass(frozen=True, slots=True)
class _Settings:
    """Private explicit fixture seam; production always constructs fixed defaults."""

    train_rows: int = config.TRAIN_ROWS
    test_rows: int = config.TEST_ROWS
    train_sha: str = config.TRAIN_PLAINTEXT_SHA256
    test_sha: str = config.TEST_PLAINTEXT_SHA256
    archive_sha: str = config.KEY_ARCHIVE_SHA256
    chunk_rows: int = 65536


def _api() -> _API:
    from cipher_lab.ciphers import prefix64, suffix64

    return _API(archive.read, r45._sample_test, prefix64.encrypt, suffix64._fixed,
                prefix64.verify_public)


def _sha(value: object) -> bool:
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _archive(meter: Meter, settings: _Settings, api: _API) -> tuple[bytes, bytes, str]:
    """The single 80-byte routed64-v1 binding must be valid before the reader runs."""
    try:
        path = Path(environ.get('ROUTED64_KEY_ARCHIVE', ''))
        pin = environ.get('ROUTED64_KEY_ARCHIVE_SHA256', '')
        if (pin != settings.archive_sha or not _sha(pin) or not path.is_absolute()
                or path.name != 'keys.bin'):
            raise ValueError('invalid key archive')
        meter.check()
        raw = api.read(path, pin)
        meter.check()
        if (type(raw) is not bytes or len(raw) != config.KEY_ARCHIVE_BYTES
                or sha256(raw).hexdigest() != pin):
            raise ValueError('invalid key archive')
        first = raw[_SKINNY_OFFSET:_SKINNY_OFFSET + _SKINNY_KEY_BYTES]
        second = raw[_SKINNY_OFFSET + _SKINNY_KEY_BYTES:_SKINNY_OFFSET + 2 * _SKINNY_KEY_BYTES]
        if len(first) != _SKINNY_KEY_BYTES or len(second) != _SKINNY_KEY_BYTES:
            raise ValueError('invalid key archive')
        if first == second:
            raise ValueError('invalid key archive')
        return first, second, sha256(raw).hexdigest()
    except Stopped:
        raise
    except Exception:
        pass
    raise ValueError('invalid key archive')


def _plaintext(meter: Meter, api: _API, *, exclude: tuple[Words, ...], domain: str,
               rows: int, pin: str) -> Words:
    try:
        meter.check()
        sampled = api.sample(meter, exclude=exclude, domain=domain, seed=config.SPLIT_SEED,
                             rows=rows)
        if (type(sampled) is not np.ndarray or sampled.dtype != np.uint64
                or sampled.shape != (rows,) or not sampled.flags.c_contiguous):
            raise ValueError('invalid plaintext panel')
        owned = np.frombuffer(sampled.tobytes(), dtype=np.uint64)
        if sha256(owned.astype('<u8', copy=False).tobytes()).hexdigest() != pin:
            raise ValueError('invalid plaintext panel')
        if len(np.unique(owned)) != rows or any(np.intersect1d(owned, prior).size
                                                for prior in exclude):
            raise ValueError('invalid plaintext panel')
        meter.check()
        return owned
    except Stopped:
        raise
    except Exception:
        pass
    raise ValueError('invalid plaintext panel')


def _response(result: object, chunk: Words, rows: int) -> bool:
    return (type(result) is np.ndarray and result.dtype == np.uint64
            and result.shape == (rows,) and result.flags.c_contiguous
            and result.flags.writeable and not np.shares_memory(result, chunk))


def _label(meter: Meter, api: _API, points: Words, key: bytes, chunk_rows: int,
           check_open: Callable[[], None]) -> tuple[Words, Words]:
    """Derive S_7 and C_8 for every row, each through its own reserved block."""
    rows_total = len(points)
    s7_all = np.empty(rows_total, dtype=np.uint64)
    c8_all = np.empty(rows_total, dtype=np.uint64)
    # Strong references prevent freed-address reuse from looking like aliasing.
    responses: list[Words] = []
    for start in range(0, rows_total, chunk_rows):
        # Never expose other rows, internal panel storage or the other split.
        chunk = points[start:start + chunk_rows].copy()
        snapshot = chunk.tobytes()
        layout = chunk.shape, chunk.dtype, chunk.strides
        rows = len(chunk)
        meter.check()
        check_open()
        meter.reserve('real_blocks', rows)
        check_open()
        try:
            s7 = api.prefix(config.CIPHER, chunk, key, config.TARGET_ROUND)
        except Exception:
            # No provider traceback/arguments may cross the secret boundary.
            pass
        else:
            check_open()
            if (not _response(s7, chunk, rows) or chunk.tobytes() != snapshot
                    or (chunk.shape, chunk.dtype, chunk.strides) != layout
                    or np.shares_memory(s7, points)
                    or any(np.shares_memory(s7, prior) for prior in responses)):
                raise ValueError('invalid label block response')
            responses.append(s7)
            s7_all[start:start + rows] = s7
            s7_snapshot = s7.tobytes()
            s7_layout = (s7.shape, s7.dtype, s7.strides)
            meter.complete('real_blocks', rows)
            check_open()
            meter.check()
            check_open()
            meter.reserve('real_blocks', rows)
            check_open()
            try:
                c8 = api.suffix(config.CIPHER, s7, key, config.TARGET_ROUND,
                                config.SOURCE_ROUND)
            except Exception:
                pass
            else:
                check_open()
                if (not _response(c8, chunk, rows) or s7.tobytes() != s7_snapshot
                        or (s7.shape, s7.dtype, s7.strides) != s7_layout
                        or chunk.tobytes() != snapshot
                        or (chunk.shape, chunk.dtype, chunk.strides) != layout
                        or np.shares_memory(c8, s7)
                        or np.shares_memory(c8, points)
                        or any(np.shares_memory(c8, prior) for prior in responses)):
                    raise ValueError('invalid label block response')
                responses.append(c8)
                c8_all[start:start + rows] = c8
                meter.complete('real_blocks', rows)
                check_open()
                meter.check()
                check_open()
                continue
        raise ValueError('label oracle failed')
    if len(np.unique(s7_all)) != rows_total or len(np.unique(c8_all)) != rows_total:
        raise ValueError('invalid label panel')
    return s7_all, c8_all


def _production(meter: Meter, *, settings: _Settings, api: _API) -> Panels:
    meter.check()
    if (any(type(n) is not int or n <= 0 for n in (settings.train_rows, settings.test_rows))
            or type(settings.chunk_rows) is not int or not 1 <= settings.chunk_rows <= 65536
            or any(not _sha(pin) for pin in (settings.archive_sha, settings.train_sha,
                                             settings.test_sha))):
        raise ValueError('invalid panel configuration')
    first, second, archive_sha = _archive(meter, settings, api)
    keys = {1: first, 2: second}
    train = _plaintext(meter, api, exclude=(), domain=config.TRAIN_DOMAIN,
                       rows=settings.train_rows, pin=settings.train_sha)
    test = _plaintext(meter, api, exclude=(train,), domain=config.TEST_DOMAIN,
                      rows=settings.test_rows, pin=settings.test_sha)
    parts = {'train': train, 'test': test}
    audit: dict[str, object] = {
        'train_rows': settings.train_rows, 'test_rows': settings.test_rows,
        'train_plaintext_sha256': settings.train_sha,
        'test_plaintext_sha256': settings.test_sha,
        'key_archive_sha256': archive_sha,
        'key_archives': {config.KEY_ARCHIVE_ID: {'sha256': archive_sha,
                                                 'bytes': config.KEY_ARCHIVE_BYTES}},
        'key_sha256': {config.CIPHER: {f'k{index:02d}': sha256(value).hexdigest()
                                       for index, value in keys.items()}},
        'key_archive_ids': {config.CIPHER: config.KEY_ARCHIVE_ID},
    }
    cells = dict(config.CELLS)
    attempted: set[tuple[str, str]] = set()
    trained: set[str] = set()
    active = Lock()
    closed = False
    meter.check()

    def check_open() -> None:
        if closed:
            raise ValueError('label panel provider closed')

    def panel(slot: str, split: str) -> Panel:
        nonlocal closed
        if not active.acquire(blocking=False):
            closed = True
            raise ValueError('label panel provider closed: reentrant request')
        try:
            check_open()
            # Poison is monotonic: never clear it after any external callback.
            if (type(slot) is not str or slot not in cells
                    or type(split) is not str or split not in parts):
                raise ValueError('invalid label panel')
            if (slot, split) in attempted:
                raise ValueError('label panel already requested')
            if split == 'test' and slot not in trained:
                raise ValueError('TEST requires completed TRAIN')
            attempted.add((slot, split))
            meter.check()
            check_open()
            _, _, index = cells[slot]
            s7, c8 = _label(meter, api, parts[split], keys[index], settings.chunk_rows,
                            check_open)
            meter.check()
            check_open()
            if split == 'train':
                trained.add(slot)
            public_sha = settings.train_sha if split == 'train' else settings.test_sha
            return Panel(c8, _binary(s7), public_sha)
        except BaseException:
            # Invalid requests, failed checks and caught reentry all close forever.
            closed = True
            raise
        finally:
            active.release()

    return Panels(audit, panel)


def production(meter: Meter) -> Panels:
    """Fixed defaults only; never draw keys, regenerate TRAIN labels or release TEST early.

    The runner calls gate first and alone controls checkpoint/TEST timing. This
    provider additionally requires the requested slot's TRAIN to have returned.
    """
    meter.check()
    return _production(meter, settings=_Settings(), api=_api())


def _gate(meter: Meter, api: _API) -> None:
    """Spend 34 public prefix blocks, then 9 split/direct consistency blocks."""
    meter.check()
    meter.reserve('real_blocks', 34)
    try:
        verified = api.verify(config.CIPHER)
    except Exception:
        pass
    else:
        if type(verified) is int and verified == 34:
            meter.complete('real_blocks', 34)
            meter.check()
            meter.reserve('real_blocks', 9)
            key = bytes.fromhex(_PUB_KEY)
            points = np.array(_PUB_POINTS, dtype=np.uint64)
            points_bytes = points.tobytes()
            points_layout = (points.shape, points.dtype, points.strides)
            try:
                s7 = api.prefix(config.CIPHER, points, key, config.TARGET_ROUND)
            except Exception:
                pass
            else:
                if (not _response(s7, points, 3) or points.tobytes() != points_bytes
                        or (points.shape, points.dtype, points.strides) != points_layout
                        or len(np.unique(s7)) != 3):
                    raise ValueError('public gate failed')
                s7_bytes = s7.tobytes()
                s7_layout = (s7.shape, s7.dtype, s7.strides)
                try:
                    split = api.suffix(config.CIPHER, s7, key, config.TARGET_ROUND,
                                       config.SOURCE_ROUND)
                except Exception:
                    pass
                else:
                    if (not _response(split, s7, 3) or np.shares_memory(split, points)
                            or s7.tobytes() != s7_bytes
                            or (s7.shape, s7.dtype, s7.strides) != s7_layout
                            or points.tobytes() != points_bytes
                            or (points.shape, points.dtype, points.strides) != points_layout
                            or len(np.unique(split)) != 3):
                        raise ValueError('public gate failed')
                    split_copy = split.copy()
                    split_bytes = split.tobytes()
                    split_layout = (split.shape, split.dtype, split.strides)
                    try:
                        direct = api.prefix(config.CIPHER, points, key, config.SOURCE_ROUND)
                    except Exception:
                        pass
                    else:
                        if (not _response(direct, points, 3) or np.shares_memory(direct, s7)
                                or np.shares_memory(direct, split)
                                or points.tobytes() != points_bytes
                                or (points.shape, points.dtype, points.strides) != points_layout
                                or s7.tobytes() != s7_bytes
                                or split.tobytes() != split_bytes
                                or (split.shape, split.dtype, split.strides) != split_layout
                                or not np.array_equal(split_copy, direct)):
                            raise ValueError('public gate failed')
                        meter.complete('real_blocks', 9)
                        meter.check()
                        return
    raise ValueError('public gate failed')


def gate(meter: Meter) -> None:
    """Reserve 34 public blocks, credit T1, then 9 split/direct blocks (43 total)."""
    meter.check()
    _gate(meter, _api())
