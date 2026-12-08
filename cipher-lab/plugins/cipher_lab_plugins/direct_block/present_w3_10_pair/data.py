"""Bound W(3,10) pair panels with frozen historical replay and deferred labels."""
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
from ..present64_frontier.data import _binary
from ..present_r3_key_control import config as historical_config
from ..present_r3_key_control import data as historical
from ..present_r3_predicted_window import config as old_b_config
from ..present_r3_predicted_window import data as old_b_data
from ..routed_lstm.cross_key_data import read_batch
from . import config  # type: ignore[attr-defined, unused-ignore]

_SPLIT_ORDER = ('train', 'dev', 'test')
_MAX_REJECTIONS = 1024  # Per class, per split.
_LABEL_CHUNK_ROWS = 65_536


def _binary_rows(words: NDArray[np.uint64], width: int) -> NDArray[np.uint8]:
    return _binary(words)[:, :width]


@dataclass(frozen=True, slots=True, init=False, repr=False)
class PairRows:
    """Immutable ordered endpoint pairs and their cumulative ten-round outputs.

    ``points`` is uint64 [N,2]; ``labels`` is balanced binary uint8 [N,1];
    ``cipher10`` is binary uint8 [N,128] with the left 64-bit ciphertext in
    columns 0..63 and the right ciphertext in columns 64..127 (both MSB0).
    ``endpoints_sha256`` hashes the ordered LE64 endpoint stream, so endpoint
    swaps and row reordering produce a different identity.
    """

    _points: bytes
    _labels: bytes
    _cipher10: bytes
    _endpoints_sha256: str

    def __init__(self, points: NDArray[np.uint64], labels: NDArray[np.uint8],
                 cipher10: NDArray[np.uint8]) -> None:
        if (type(points) is not np.ndarray or points.dtype != np.uint64
                or points.ndim != 2 or points.shape[1] != 2 or not len(points)
                or np.unique(points).size != points.size):
            raise ValueError('points must be distinct uint64 [N,2] endpoints')
        rows = len(points)
        if (type(labels) is not np.ndarray or labels.dtype != np.uint8
                or labels.shape != (rows, 1) or np.any(labels > 1)):
            raise ValueError('labels must be binary uint8 [N,1]')
        if (type(cipher10) is not np.ndarray or cipher10.dtype != np.uint8
                or cipher10.shape != (rows, 2 * config.WIDTH)
                or np.any(cipher10 > 1)):
            raise ValueError('cipher10 must be binary uint8 [N,128]')
        digest = sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()
        object.__setattr__(self, '_points', points.tobytes(order='C'))
        object.__setattr__(self, '_labels', labels.tobytes(order='C'))
        object.__setattr__(self, '_cipher10', cipher10.tobytes(order='C'))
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
    def cipher10(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._cipher10, dtype=np.uint8).reshape(
            len(self), 2 * config.WIDTH)

    @property
    def endpoints_sha256(self) -> str:
        return self._endpoints_sha256


@dataclass(frozen=True, slots=True)
class Panels:
    """Public audit metadata and a one-shot ``panel(split) -> PairRows`` loader."""

    audit: dict[str, object]
    panel: Callable[[str], PairRows]


def _digest(points: NDArray[np.uint64]) -> str:
    return sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()


def _recipe() -> tuple[dict[str, int], int, str]:
    sizes = dict(config.SPLIT_ROWS)
    seed, domain = config.SPLIT_SEED, config.DOMAIN
    if (set(sizes) != set(_SPLIT_ORDER)
            or any(type(rows) is not int or rows <= 0 or rows % 2
                   for rows in sizes.values())
            or type(seed) is not int or not 0 <= seed < (1 << 64)
            or type(domain) is not str or not domain):
        raise ValueError('invalid pair split recipe')
    return sizes, seed, domain


def _replay_historical(meter: Meter, seen: set[int]) -> dict[str, NDArray[np.uint64]]:
    """Rebuild the old B split with its original seed, exclusions and sampler."""
    expected: object = config.HISTORICAL_PANEL_SHA256
    if not isinstance(expected, dict) or set(expected) != set(_SPLIT_ORDER):
        raise ValueError('invalid historical panel digest recipe')
    parts: dict[str, NDArray[np.uint64]] = {}
    for split in _SPLIT_ORDER:
        points = old_b_data._sample(
            split, old_b_config.SPLIT_SEED, old_b_config.SPLIT_ROWS[split], seen, meter)
        digest = _digest(points)
        want = expected[split]
        if not isinstance(want, str) or digest != want:
            raise ValueError('historical B split digest mismatch')
        parts[split] = points
    historical_seen = {int(point) for points in parts.values()
                       for point in points.reshape(-1)}
    if len(historical_seen) != sum(points.size for points in parts.values()):
        raise ValueError('historical B split endpoints overlap')
    return parts


def _draw(split: str, purpose: str, seed: int, words: int,
          domain: str) -> bytes:
    frame = f'{domain}/{split}/{purpose}'.encode('ascii') + b'\x00' + pack('<Q', seed)
    return shake_256(frame).digest(8 * words)


def _candidates(split: str, seed: int, rows: int, *, positive: bool,
                domain: str) -> Iterator[tuple[int, int]]:
    limit = rows + _MAX_REJECTIONS
    if positive:
        for (left,) in iter_unpack('<Q', _draw(split, 'positive', seed, limit, domain)):
            yield left, left ^ DIFFERENCE
    else:
        yield from iter_unpack('<QQ', _draw(split, 'negative', seed, 2 * limit, domain))


def _sample(split: str, seed: int, rows: int, seen: set[int], meter: Meter,
            domain: str) -> NDArray[np.uint64]:
    """Accept disjoint pairs in a new domain, then sort by independent SHAKE ranks."""
    half = rows // 2
    points = np.empty((rows, 2), dtype=np.uint64)
    offset = 0
    for positive in (True, False):
        target = offset + half
        for attempt, (left, right) in enumerate(
                _candidates(split, seed, half, positive=positive, domain=domain)):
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
    ranks = np.frombuffer(_draw(split, 'shuffle', seed, rows, domain), dtype='<u8')
    return points[np.argsort(ranks, kind='stable')]


def _key(raw: bytes) -> tuple[int, int, int]:
    if len(raw) < 10:
        raise ValueError('invalid key batch')
    value = int.from_bytes(raw[:10], 'big')
    return value & 0xffffffff, (value >> 32) & 0xffffffff, value >> 64


def production(meter: Meter) -> Panels:
    """Verify old B, admit both source histories and defer all ten-round labels."""
    meter.check()
    location = os.environ.get('PRESENT_R3_KEY_BATCH')
    if not location:
        raise ValueError('key batch unavailable')
    path = Path(location).absolute()
    pin, count = historical_config.KEY_BATCH_SHA256, historical_config.KEY_COUNT
    read_batch(path, pin, count)
    meter.check()
    history_audit, history = historical._plaintext(meter)
    seen = {int(point) for part in ('train', 'test') for point in history[part]}
    old_parts = _replay_historical(meter, seen)
    sizes, seed, domain = _recipe()
    meter.check()
    parts = {split: _sample(split, seed, sizes[split], seen, meter, domain)
             for split in _SPLIT_ORDER}
    meter.check()
    digests = {split: _digest(points) for split, points in parts.items()}
    historical_digests = {split: _digest(points) for split, points in old_parts.items()}
    audit: dict[str, object] = {
        'key_id': 'K01', 'key_batch_sha256': pin, 'history': history_audit,
        'split_rows': sizes, 'split_seed': seed, 'split_domain': domain,
        'split_endpoints_sha256': digests,
        'historical_split_endpoints_sha256': historical_digests,
        'difference': DIFFERENCE, 'window_bits': config.WINDOW_BITS,
        'width': config.WIDTH, 'cipher_bits': 2 * config.WIDTH,
        'slots': list(config.SLOTS), 'kat_blocks': config.KAT_BLOCKS,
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

            from cipher_lab.ciphers.present_prefix import encrypt_prefixes

            # Reverify one archive snapshot for every cipher-bearing request.
            raw = read_batch(path, pin, count)
            key = _key(raw)
            points = parts[split]
            flat = points.reshape(-1)
            outputs = np.empty((len(flat), 1), dtype=np.uint64)
            for start in range(0, len(flat), _LABEL_CHUNK_ROWS):
                end = min(start + _LABEL_CHUNK_ROWS, len(flat))
                snapshot = flat[start:end].tobytes()
                chunk = np.frombuffer(snapshot, dtype=np.uint64)
                rows = len(chunk)
                layout = chunk.shape, chunk.dtype, chunk.strides
                meter.reserve('real_blocks', rows)
                result = encrypt_prefixes(chunk, key, (10,))
                if (type(result) is not np.ndarray or result.dtype != np.uint64
                        or result.shape != (rows, 1) or not result.flags.c_contiguous
                        or (chunk.shape, chunk.dtype, chunk.strides) != layout
                        or np.shares_memory(result, flat) or np.shares_memory(result, chunk)):
                    raise ValueError('invalid label block response')
                meter.complete('real_blocks', rows)
                outputs[start:end] = result
            del raw
            cipher10 = outputs[:, 0]
            cipher_bits = np.concatenate(
                (_binary_rows(cipher10[0::2], config.WIDTH),
                 _binary_rows(cipher10[1::2], config.WIDTH)), axis=1)
            labels = ((points[:, :1] ^ points[:, 1:]) == DIFFERENCE).astype(np.uint8)
            pairs = PairRows(points, labels, cipher_bits)
            meter.check()
            return pairs
        finally:
            active.release()

    return Panels(audit, panel)


def gate(meter: Meter) -> None:
    """Reuse the existing W(3,10) public eighteen-block PRESENT gate."""
    from ..present_w3_10 import data as w3_data

    w3_data.gate(meter)
