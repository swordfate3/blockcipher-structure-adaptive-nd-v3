"""Pinned shared plaintexts and fail-closed one-block-per-row PRESENT peel labels.

The public audit carries only the keyless plaintext pins and SHA-256 of each
key. It never carries a hash of any keyed label panel (S_target or C_10), a raw
key, or an archive path.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from os import environ
from pathlib import Path
from threading import Lock
from typing import Protocol, cast

import numpy as np

from cipher_lab.execution import Meter, Stopped

from ..present64_frontier.data import Bytes, Words, _binary
from ..present_r45_transfer import data as r45
from ..routed64_frontier import key_archive as archive
from . import config

KeyWords = tuple[int, int, int]
_PRESENT_KEY_BYTES = 10
_FIRST_OFFSET = 0
_SECOND_OFFSET = 16
# routed64-v1 layout: simon 2x16, skinny 2x8, speck 2x16 bytes. The two
# disjoint 10-byte PRESENT-80 slices are raw[0:10] and raw[16:26].
_PUB_KEY: KeyWords = (0x11223344, 0x55667788, 0x99AA)
_PUB_POINTS = (0, 0x0123456789ABCDEF, 2**64 - 1)
_PUB_ROUNDS = (7, 10)
_OFFICIAL: tuple[tuple[KeyWords, int, int], ...] = (
    ((0, 0, 0), 0, 0x5579C1387B228445),
    ((0, 0, 0), 2**64 - 1, 0xA112FFC72F68417B),
    ((0xFFFFFFFF, 0xFFFFFFFF, 0xFFFF), 0, 0xE72C46C0F5945049),
    ((0xFFFFFFFF, 0xFFFFFFFF, 0xFFFF), 2**64 - 1, 0x3333DCD3213210D2),
)


class Panel(r45.Panel):
    """Model input C_10 with S_target labels; public identity is the keyless P pin.

    ``r45.Panel.plaintext_sha256`` hashes ``_points``, which here is the keyed
    C_10 panel. The retained runner reads and republishes that property, so this
    subclass overrides it with the public TRAIN/TEST plaintext SHA-256. No hash
    of C_10 or S_target may ever leave the data layer.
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
    prefixes: Callable[[Words, KeyWords, tuple[int, ...]], Words]
    scalar: Callable[[tuple[int, ...], KeyWords, int], tuple[int, ...]]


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
    from cipher_lab.ciphers import present, present_prefix

    return _API(archive.read, r45._sample_test, present_prefix.encrypt_prefixes,
                present.encrypt_many)


def _sha(value: object) -> bool:
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _key_words(raw: bytes) -> KeyWords:
    return (
        int.from_bytes(raw[0:4], 'little'),
        int.from_bytes(raw[4:8], 'little'),
        int.from_bytes(raw[8:10], 'little'),
    )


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
        first = raw[_FIRST_OFFSET:_FIRST_OFFSET + _PRESENT_KEY_BYTES]
        second = raw[_SECOND_OFFSET:_SECOND_OFFSET + _PRESENT_KEY_BYTES]
        if (len(first) != _PRESENT_KEY_BYTES or len(second) != _PRESENT_KEY_BYTES
                or first == second):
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
            and result.shape == (rows, 2) and result.flags.c_contiguous
            and result.flags.writeable and not np.shares_memory(result, chunk))


def _label(meter: Meter, api: _API, points: Words, key_words: KeyWords, target_round: int,
           chunk_rows: int, check_open: Callable[[], None]) -> tuple[Words, Words]:
    """Derive S_target and C_10 for every row through one reserved block per row."""
    rows_total = len(points)
    target_all = np.empty(rows_total, dtype=np.uint64)
    c10_all = np.empty(rows_total, dtype=np.uint64)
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
            result = api.prefixes(chunk, key_words, (target_round, config.SOURCE_ROUND))
        except Exception:
            # No provider traceback/arguments may cross the secret boundary.
            pass
        else:
            check_open()
            if (not _response(result, chunk, rows) or chunk.tobytes() != snapshot
                    or (chunk.shape, chunk.dtype, chunk.strides) != layout
                    or np.shares_memory(result, points)
                    or any(np.shares_memory(result, prior) for prior in responses)
                    or len(np.unique(result[:, 0])) != rows
                    or len(np.unique(result[:, 1])) != rows):
                raise ValueError('invalid label block response')
            responses.append(result)
            target_all[start:start + rows] = result[:, 0]
            c10_all[start:start + rows] = result[:, 1]
            meter.complete('real_blocks', rows)
            check_open()
            meter.check()
            check_open()
            continue
        raise ValueError('label oracle failed')
    if len(np.unique(target_all)) != rows_total or len(np.unique(c10_all)) != rows_total:
        raise ValueError('invalid label panel')
    return target_all, c10_all


def _production(meter: Meter, *, settings: _Settings, api: _API) -> Panels:
    meter.check()
    if (any(type(n) is not int or n <= 0 for n in (settings.train_rows, settings.test_rows))
            or type(settings.chunk_rows) is not int or not 1 <= settings.chunk_rows <= 65536
            or any(not _sha(pin) for pin in (settings.archive_sha, settings.train_sha,
                                             settings.test_sha))):
        raise ValueError('invalid panel configuration')
    first, second, archive_sha = _archive(meter, settings, api)
    raw_keys = {1: first, 2: second}
    keys = {index: _key_words(value) for index, value in raw_keys.items()}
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
                                       for index, value in raw_keys.items()}},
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
            _, target_round, index = cells[slot]
            target, c10 = _label(meter, api, parts[split], keys[index], target_round,
                                 settings.chunk_rows, check_open)
            meter.check()
            check_open()
            if split == 'train':
                trained.add(slot)
            public_sha = settings.train_sha if split == 'train' else settings.test_sha
            return Panel(c10, _binary(target), public_sha)
        except BaseException:
            # Invalid requests, failed checks and caught reentry all close forever.
            closed = True
            raise
        finally:
            active.release()

    return Panels(audit, panel)


def production(meter: Meter) -> Panels:
    """Fixed defaults only; never draw keys, regenerate TRAIN labels or release TEST early."""
    meter.check()
    return _production(meter, settings=_Settings(), api=_api())


def _valid_scalar(result: object, points: tuple[int, ...]) -> bool:
    return (type(result) is tuple and len(result) == len(points)
            and all(type(value) is int and 0 <= value < 2**64
                    for value in cast(tuple[object, ...], result)))


def _valid_prefix(result: object, chunk: Words, rows: int, columns: int,
                  prior: list[Words]) -> bool:
    return (type(result) is np.ndarray and result.dtype == np.uint64
            and result.shape == (rows, columns) and result.flags.c_contiguous
            and result.flags.writeable and not np.shares_memory(result, chunk)
            and not any(np.shares_memory(result, previous) for previous in prior))


def _verify_public(meter: Meter, api: _API) -> None:
    """Per-call metered 17-block public PRESENT-80 KAT and consistency gate."""
    meter.check()
    prefix_outputs: list[Words] = []
    for key_words, point, expected in _OFFICIAL:
        meter.check()
        meter.reserve('real_blocks', 1)
        try:
            scalar = api.scalar((point,), key_words, 31)
        except Exception:
            scalar = None
        if not _valid_scalar(scalar, (point,)) or cast(tuple[int, ...], scalar)[0] != expected:
            raise ValueError('public PRESENT gate')
        meter.complete('real_blocks', 1)
        meter.check()
        supplied = np.array([point], dtype=np.uint64)
        supplied_bytes = supplied.tobytes()
        supplied_layout = supplied.shape, supplied.dtype, supplied.strides
        meter.reserve('real_blocks', 1)
        try:
            result = api.prefixes(supplied, key_words, (31,))
        except Exception:
            result = None
        if (not _valid_prefix(result, supplied, 1, 1, prefix_outputs)
                or supplied.tobytes() != supplied_bytes
                or (supplied.shape, supplied.dtype, supplied.strides) != supplied_layout
                or int(cast(Words, result)[0, 0]) != expected):
            raise ValueError('public PRESENT gate')
        prefix_outputs.append(cast(Words, result))
        meter.complete('real_blocks', 1)
    points = np.array(_PUB_POINTS, dtype=np.uint64)
    points_bytes = points.tobytes()
    points_layout = points.shape, points.dtype, points.strides
    meter.check()
    meter.reserve('real_blocks', len(_PUB_POINTS))
    try:
        prefixes = api.prefixes(points, _PUB_KEY, _PUB_ROUNDS)
    except Exception:
        prefixes = None
    if (not _valid_prefix(prefixes, points, len(_PUB_POINTS), len(_PUB_ROUNDS), prefix_outputs)
            or points.tobytes() != points_bytes
            or (points.shape, points.dtype, points.strides) != points_layout):
        raise ValueError('public PRESENT gate')
    prefix_outputs.append(cast(Words, prefixes))
    meter.complete('real_blocks', len(_PUB_POINTS))
    for column, rounds in enumerate(_PUB_ROUNDS):
        meter.check()
        meter.reserve('real_blocks', len(_PUB_POINTS))
        try:
            scalar = api.scalar(_PUB_POINTS, _PUB_KEY, rounds)
        except Exception:
            scalar = None
        expected_values = tuple(int(value) for value in cast(Words, prefixes)[:, column])
        if not _valid_scalar(scalar, _PUB_POINTS) or scalar != expected_values:
            raise ValueError('public PRESENT gate')
        meter.complete('real_blocks', len(_PUB_POINTS))
    meter.check()


def verify_public(meter: Meter) -> None:
    """Spend exactly 17 metered public PRESENT-80 KAT/consistency blocks."""
    meter.check()
    _verify_public(meter, _api())
