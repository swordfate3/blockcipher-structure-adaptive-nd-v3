"""Pinned shared plaintexts and fail-closed, one-request labels; no public label audit."""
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

from ..present64_frontier.data import Words, _binary
from ..present_r45_transfer import data as r45
from ..routed64_frontier import key_archive as old_archive
from . import config, key_archive


@dataclass(frozen=True, slots=True)
class Panels:
    audit: dict[str, object]
    panel: Callable[[str, str], r45.Panel] = field(repr=False, compare=False)


class _Sample(Protocol):
    def __call__(self, meter: Meter, *, exclude: tuple[Words, ...], domain: str,
                 seed: int, rows: int) -> Words: ...


@dataclass(frozen=True, slots=True)
class _API:
    read_old: Callable[[Path, str], bytes]
    read_new: Callable[[Path, str], bytes]
    sample: _Sample
    encrypt: Callable[[str, Words, bytes, int], Words]
    verify: Callable[[str], int]


@dataclass(frozen=True, slots=True)
class _Settings:
    """Private explicit fixture seam; production always constructs fixed defaults."""
    train_rows: int = config.TRAIN_ROWS
    test_rows: int = config.TEST_ROWS
    train_sha: str = config.TRAIN_PLAINTEXT_SHA256
    test_sha: str = config.TEST_PLAINTEXT_SHA256
    old_sha: str = config.KEY_ARCHIVE_SHA256
    chunk_rows: int = 65536


def _api() -> _API:
    from cipher_lab.ciphers import prefix64

    return _API(old_archive.read, key_archive.read, r45._sample_test,
                prefix64.encrypt, prefix64.verify_public)


def _sha(value: str) -> bool:
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _archives(meter: Meter, settings: _Settings, api: _API) -> tuple[bytes, bytes, str]:
    """Both explicit env bindings must be valid before either reader is invoked."""
    try:
        old_path = Path(environ.get('ROUTED64_KEY_ARCHIVE', ''))
        new_path = Path(environ.get('ROUTED64_COMPLETION_KEY_ARCHIVE', ''))
        old_sha = environ.get('ROUTED64_KEY_ARCHIVE_SHA256', '')
        new_sha = environ.get('ROUTED64_COMPLETION_KEY_ARCHIVE_SHA256', '')
        if (old_sha != settings.old_sha or not _sha(old_sha) or not _sha(new_sha)
                or any(not p.is_absolute() or p.name != 'keys.bin' for p in (old_path, new_path))):
            raise ValueError('invalid key archive')
        meter.check()
        old = api.read_old(old_path, old_sha)
        meter.check()
        new = api.read_new(new_path, new_sha)
        meter.check()
        for raw, size, pin, layout in ((old, 80, old_sha, old_archive.KEY_LAYOUT),
                                        (new, 64, new_sha, key_archive.KEY_LAYOUT)):
            if type(raw) is not bytes or len(raw) != size or sha256(raw).hexdigest() != pin:
                raise ValueError('invalid key archive')
            offset = 0
            for _, width in layout:
                if raw[offset:offset + width] == raw[offset + width:offset + 2 * width]:
                    raise ValueError('invalid key archive')
                offset += 2 * width
        return old, new, new_sha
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


def _label(meter: Meter, encrypt: Callable[[str, Words, bytes, int], Words],
           points: Words, key: bytes, cipher: str, rounds: int, chunk_rows: int,
           check_open: Callable[[], None]) -> r45.Panel:
    labels = np.empty((len(points), config.WIDTH), dtype=np.uint8)
    # Hold only this request's responses (production TRAIN has eight chunks).
    # Strong references prevent freed-address reuse from looking like aliasing.
    responses: list[Words] = []
    for start in range(0, len(points), chunk_rows):
        # Never expose other rows, internal panel storage, or the other split.
        chunk = points[start:start + chunk_rows].copy()
        snapshot = chunk.tobytes()
        layout = chunk.shape, chunk.dtype, chunk.strides
        rows = len(chunk)
        meter.check()
        check_open()
        meter.reserve('real_blocks', rows)
        check_open()
        try:
            result = encrypt(cipher, chunk, key, rounds)
        except Exception:
            # No provider traceback/arguments may cross the secret boundary.
            pass
        else:
            check_open()
            if (type(result) is not np.ndarray or result.dtype != np.uint64
                    or result.shape != (rows,) or not result.flags.c_contiguous
                    or not result.flags.writeable
                    or (chunk.shape, chunk.dtype, chunk.strides) != layout
                    or chunk.tobytes() != snapshot or np.shares_memory(result, chunk)
                    or np.shares_memory(result, points)
                    or any(np.shares_memory(result, prior) for prior in responses)):
                raise ValueError('invalid label block response')
            responses.append(result)
            labels[start:start + rows] = _binary(result)
            meter.complete('real_blocks', rows)
            check_open()
            meter.check()
            check_open()
            continue
        raise ValueError('label oracle failed')
    return r45.Panel(points, labels)


def _production(meter: Meter, *, settings: _Settings, api: _API) -> Panels:
    meter.check()
    if (any(type(n) is not int or n <= 0 for n in (settings.train_rows, settings.test_rows))
            or type(settings.chunk_rows) is not int or not 1 <= settings.chunk_rows <= 65536
            or any(not _sha(pin) for pin in (settings.old_sha, settings.train_sha,
                                             settings.test_sha))):
        raise ValueError('invalid panel configuration')
    old, new, new_sha = _archives(meter, settings, api)
    keys: dict[tuple[str, int], bytes] = {}
    hashes: dict[str, dict[str, str]] = {}
    for raw, layout in ((old, old_archive.KEY_LAYOUT), (new, key_archive.KEY_LAYOUT)):
        offset = 0
        for cipher, width in layout:
            for index in config.KEYS:
                key = raw[offset:offset + width]
                offset += width
                keys[cipher, index] = key
                hashes.setdefault(cipher, {})[f'k{index:02d}'] = sha256(key).hexdigest()
    train = _plaintext(meter, api, exclude=(), domain=config.TRAIN_DOMAIN,
                       rows=settings.train_rows, pin=settings.train_sha)
    test = _plaintext(meter, api, exclude=(train,), domain=config.TEST_DOMAIN,
                      rows=settings.test_rows, pin=settings.test_sha)
    parts = {'train': train, 'test': test}
    audit: dict[str, object] = {
        'train_rows': settings.train_rows, 'test_rows': settings.test_rows,
        'train_plaintext_sha256': settings.train_sha,
        'test_plaintext_sha256': settings.test_sha,
        'key_archive_sha256': settings.old_sha,
        'key_archives': {'routed64-v1': {'sha256': settings.old_sha, 'bytes': 80},
                         'simeck-cham-v1': {'sha256': new_sha, 'bytes': 64}},
        'key_sha256': hashes,
        'key_archive_ids': {c: 'routed64-v1' if c in config.CIPHERS[:3] else 'simeck-cham-v1'
                            for c in config.CIPHERS},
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

    def panel(slot: str, split: str) -> r45.Panel:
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
            cipher, rounds, index = cells[slot]
            result = _label(meter, api.encrypt, parts[split], keys[cipher, index],
                            cipher, rounds, settings.chunk_rows, check_open)
            meter.check()
            check_open()
            if split == 'train':
                trained.add(slot)
            return result
        except BaseException:
            # Invalid requests, failed checks and caught reentry all close forever.
            closed = True
            raise
        finally:
            active.release()

    return Panels(audit, panel)


def production(meter: Meter) -> Panels:
    """Fixed defaults only; never draw keys, regenerate TRAIN labels, or release TEST early.

    The runner calls gate first and alone controls checkpoint/TEST timing. This
    provider additionally requires the requested slot's TRAIN to have returned.
    """
    meter.check()
    return _production(meter, settings=_Settings(), api=_api())


def _gate(meter: Meter, verify: Callable[[str], int]) -> None:
    meter.check()
    for cipher in config.CIPHERS:
        meter.reserve('real_blocks', 34)
        try:
            verified = verify(cipher)
        except Exception:
            pass
        else:
            if type(verified) is int and verified == 34:
                meter.complete('real_blocks', 34)
                meter.check()
                continue
        raise ValueError('public gate failed')
    meter.check()


def gate(meter: Meter) -> None:
    """Reserve 34 public blocks per algorithm, then credit T1 verification (170 total)."""
    meter.check()
    _gate(meter, _api().verify)
