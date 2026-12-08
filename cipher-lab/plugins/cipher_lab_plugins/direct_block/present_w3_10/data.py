"""Deterministic W(3,10) pair panels with deferred, one-shot cipher labels."""
from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256, shake_256
from pathlib import Path
from struct import iter_unpack, pack
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import DIFFERENCE
from ..present64_frontier import data as frontier
from ..present64_frontier.data import _binary
from ..present_r3_key_control import config as historical_config
from ..present_r3_key_control import data as historical
from ..routed_lstm.cross_key_data import read_batch
from . import config

_SPLIT_ORDER = ('source_train', 'train', 'dev', 'test')
_MAX_REJECTIONS = 1024  # Per class, per split.
_LABEL_CHUNK_ROWS = 65_536
_SHA256 = '[0-9a-f]{64}'


def _binary_rows(words: NDArray[np.uint64], width: int) -> NDArray[np.uint8]:
    return _binary(words)[:, :width]


@dataclass(frozen=True, slots=True, init=False, repr=False)
class PairRows:
    """Immutable ordered endpoint pairs and their optional downstream labels.

    ``points`` is uint64 [N,2]; ``labels`` is binary uint8 [N,1]. ``diff10`` is
    binary uint8 [N,64] on downstream splits and ``diff3_true`` is binary uint8
    [N,16] only on TEST. ``endpoints_sha256`` hashes the ordered LE64 endpoint
    stream, so endpoint swaps and row reordering produce a different identity.
    """

    _points: bytes
    _labels: bytes
    _diff10: bytes | None
    _diff3_true: bytes | None
    _endpoints_sha256: str

    def __init__(self, points: NDArray[np.uint64], labels: NDArray[np.uint8],
                 diff10: NDArray[np.uint8] | None = None,
                 diff3_true: NDArray[np.uint8] | None = None) -> None:
        if (type(points) is not np.ndarray or points.dtype != np.uint64
                or points.ndim != 2 or points.shape[1] != 2 or not len(points)
                or np.unique(points).size != points.size):
            raise ValueError('points must be distinct uint64 [N,2] endpoints')
        rows = len(points)
        if (type(labels) is not np.ndarray or labels.dtype != np.uint8
                or labels.shape != (rows, 1) or np.any(labels > 1)):
            raise ValueError('labels must be binary uint8 [N,1]')
        if diff10 is not None and (type(diff10) is not np.ndarray
                                   or diff10.dtype != np.uint8
                                   or diff10.shape != (rows, config.WIDTH)
                                   or np.any(diff10 > 1)):
            raise ValueError('diff10 must be binary uint8 [N,64]')
        if diff3_true is not None and (type(diff3_true) is not np.ndarray
                                       or diff3_true.dtype != np.uint8
                                       or diff3_true.shape != (rows, config.WINDOW_BITS)
                                       or np.any(diff3_true > 1)):
            raise ValueError('diff3_true must be binary uint8 [N,16]')
        digest = sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()
        object.__setattr__(self, '_points', points.tobytes(order='C'))
        object.__setattr__(self, '_labels', labels.tobytes(order='C'))
        object.__setattr__(self, '_diff10', None if diff10 is None else diff10.tobytes(order='C'))
        object.__setattr__(self, '_diff3_true',
                           None if diff3_true is None else diff3_true.tobytes(order='C'))
        object.__setattr__(self, '_endpoints_sha256', digest)

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def points(self) -> NDArray[np.uint64]:
        return np.frombuffer(self._points, dtype=np.uint64).reshape(-1, 2)

    @property
    def labels(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 1)

    @property
    def diff10(self) -> NDArray[np.uint8] | None:
        if self._diff10 is None:
            return None
        return np.frombuffer(self._diff10, dtype=np.uint8).reshape(len(self), config.WIDTH)

    @property
    def diff3_true(self) -> NDArray[np.uint8] | None:
        if self._diff3_true is None:
            return None
        return np.frombuffer(self._diff3_true, dtype=np.uint8).reshape(
            len(self), config.WINDOW_BITS)

    @property
    def endpoints_sha256(self) -> str:
        return self._endpoints_sha256


@dataclass(frozen=True, slots=True)
class Panels:
    """Public audit metadata and a one-shot ``panel(split) -> PairRows`` loader."""

    audit: dict[str, object]
    panel: Callable[[str], PairRows]


def _draw(split: str, purpose: str, seed: int, words: int) -> bytes:
    frame = f'{config.DOMAIN}/{split}/{purpose}'.encode('ascii') + b'\x00' + pack('<Q', seed)
    return shake_256(frame).digest(8 * words)


def _candidates(split: str, seed: int, rows: int, *,
                positive: bool) -> Iterator[tuple[int, int]]:
    limit = rows + _MAX_REJECTIONS
    if positive:
        for (left,) in iter_unpack('<Q', _draw(split, 'positive', seed, limit)):
            yield left, left ^ DIFFERENCE
    else:
        yield from iter_unpack('<QQ', _draw(split, 'negative', seed, 2 * limit))


def _sample(split: str, seed: int, rows: int, seen: set[int],
            meter: Meter) -> NDArray[np.uint64]:
    """Accept disjoint pairs, then stably sort rows by independent SHAKE ranks."""
    half = rows // 2
    points = np.empty((rows, 2), dtype=np.uint64)
    offset = 0
    for positive in (True, False):
        target = offset + half
        for attempt, (left, right) in enumerate(
                _candidates(split, seed, half, positive=positive)):
            if attempt % 4096 == 0:
                meter.check()
            if (left in seen or right in seen or left == right
                    or (not positive and (left ^ right) == DIFFERENCE)):
                continue
            seen.update((left, right))
            points[offset] = left, right
            offset += 1
            if offset == target:
                break
        else:
            raise ValueError('plaintext pair draw ceiling')
    ranks = np.frombuffer(_draw(split, 'shuffle', seed, rows), dtype='<u8')
    return points[np.argsort(ranks, kind='stable')]


def _sizes() -> dict[str, int]:
    sizes = dict(config.SPLIT_ROWS)
    if (set(sizes) != set(_SPLIT_ORDER)
            or any(type(rows) is not int or rows <= 0 or rows % 2 for rows in sizes.values())
            or type(config.SPLIT_SEED) is not int
            or not 0 <= config.SPLIT_SEED < 1 << 64):
        raise ValueError('invalid pair split recipe')
    return sizes


def production(meter: Meter) -> Panels:
    """Admit K01 and historical exclusions, deferring each split's labels."""
    meter.check()
    location = os.environ.get('PRESENT_R3_KEY_BATCH')
    if not location:
        raise ValueError('key batch unavailable')
    path = Path(location).absolute()
    pin, count = historical_config.KEY_BATCH_SHA256, historical_config.KEY_COUNT
    read_batch(path, pin, count)
    meter.check()
    history_audit, history = historical._plaintext(meter)
    sizes, seed = _sizes(), config.SPLIT_SEED
    seen = {int(point) for part in ('train', 'test') for point in history[part]}
    parts = {split: _sample(split, seed, sizes[split], seen, meter)
             for split in _SPLIT_ORDER}
    meter.check()
    digests = {split: sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()
               for split, points in parts.items()}
    audit: dict[str, object] = {
        'key_id': 'K01', 'key_batch_sha256': pin, 'history': history_audit,
        'split_rows': sizes, 'split_seed': seed, 'split_domain': config.DOMAIN,
        'split_endpoints_sha256': digests, 'difference': DIFFERENCE,
        'window_bits': config.WINDOW_BITS, 'width': config.WIDTH,
        'downstream_slots': list(config.DOWNSTREAM_SLOTS), 'kat_blocks': config.KAT_BLOCKS,
    }
    attempted: set[str] = set()
    active = Lock()

    def panel(split: str) -> PairRows:
        if not active.acquire(blocking=False):
            raise ValueError('pair panel request is not reentrant')
        try:
            if type(split) is not str or split not in parts:
                raise ValueError('invalid pair panel split')
            if split in attempted:
                raise ValueError('pair panel already requested')
            attempted.add(split)
            meter.check()
            points = parts[split]
            labels = ((points[:, :1] ^ points[:, 1:]) == DIFFERENCE).astype(np.uint8)
            if split == 'source_train':
                meter.check()
                return PairRows(points, labels)

            from cipher_lab.ciphers.present_prefix import encrypt_prefixes

            # Reverify one archive snapshot for every cipher-bearing request.
            raw = read_batch(path, pin, count)
            value = int.from_bytes(raw[:10], 'big')
            key = (value & 0xffffffff, (value >> 32) & 0xffffffff, value >> 64)
            rounds = (3, 10) if split == 'test' else (10,)
            flat = points.reshape(-1)
            outputs = np.empty((len(flat), len(rounds)), dtype=np.uint64)
            for start in range(0, len(flat), _LABEL_CHUNK_ROWS):
                end = min(start + _LABEL_CHUNK_ROWS, len(flat))
                snapshot = flat[start:end].tobytes()
                chunk = np.frombuffer(snapshot, dtype=np.uint64)
                rows = len(chunk)
                layout = chunk.shape, chunk.dtype, chunk.strides
                meter.reserve('real_blocks', rows * len(rounds))
                result = encrypt_prefixes(chunk, key, rounds)
                if (type(result) is not np.ndarray or result.dtype != np.uint64
                        or result.shape != (rows, len(rounds))
                        or not result.flags.c_contiguous
                        or (chunk.shape, chunk.dtype, chunk.strides) != layout
                        or np.shares_memory(result, flat) or np.shares_memory(result, chunk)):
                    raise ValueError('invalid label block response')
                meter.complete('real_blocks', rows * len(rounds))
                outputs[start:end] = result
            del raw
            cipher10 = outputs[:, -1]
            diff10 = _binary_rows(cipher10[0::2] ^ cipher10[1::2], config.WIDTH)
            diff3 = None
            if split == 'test':
                cipher3 = outputs[:, 0]
                diff3 = _binary_rows(cipher3[0::2] ^ cipher3[1::2], config.WINDOW_BITS)
            pair = PairRows(points, labels, diff10, diff3)
            meter.check()
            return pair
        finally:
            active.release()

    return Panels(audit, panel)


def gate(meter: Meter) -> None:
    """Run the 16-block public base gate and two independent 10-round comparisons."""
    from cipher_lab.ciphers import present, present_prefix

    frontier.gate(meter)
    point = 0x0123456789ABCDEF
    key = (0x06070809, 0x02030405, 0x0001)
    meter.reserve('real_blocks', 1)
    expected, = present.encrypt_many((point,), key, 10)
    if type(expected) is not int or not 0 <= expected < 1 << 64:
        raise ValueError('public ten-round scalar PRESENT gate')
    meter.complete('real_blocks', 1)

    supplied = np.array([point], dtype=np.uint64)
    meter.reserve('real_blocks', 1)
    result = present_prefix.encrypt_prefixes(supplied, key, (10,))
    if (type(result) is not np.ndarray or result.dtype != np.uint64
            or result.shape != (1, 1) or not result.flags.c_contiguous
            or np.shares_memory(supplied, result)
            or supplied.shape != (1,) or supplied.dtype != np.uint64
            or int(supplied[0]) != point or int(result[0, 0]) != expected):
        raise ValueError('public ten-round batch PRESENT gate')
    meter.complete('real_blocks', 1)
    meter.check()
