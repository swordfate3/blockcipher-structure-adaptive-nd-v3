"""Prepare the deterministic pair splits and generate only the requested R3 windows."""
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
from ..present_r3_key_control import config as historical_config
from ..present_r3_key_control import data as historical
from ..present_r3_key_control.data import _LABEL_CHUNK_ROWS as _LABEL_CHUNK_ROWS
from ..routed_lstm.cross_key_data import labels as _r3_labels
from ..routed_lstm.cross_key_data import read_batch
from . import config

_SPLIT_ORDER = ('train', 'dev', 'test')
_DOMAIN = 'cipher-lab/present80/r3-predicted-window/v1'
_MAX_REJECTIONS = 1024  # Per class, per split.


@dataclass(frozen=True, slots=True, init=False, repr=False)
class EndpointPairs:
    """Immutable uint64 points [N,2], uint8 labels [N,1], uint8 true bits [N,32].

    Every endpoint is unique. True bits contain the left MSB0 window followed
    by the right MSB0 window. No full ciphertexts are exposed.
    """

    _points: bytes
    _labels: bytes
    _true: bytes

    def __init__(self, points: NDArray[np.uint64], labels: NDArray[np.uint8],
                 true: NDArray[np.uint8]) -> None:
        if (points.dtype != np.uint64 or points.ndim != 2 or points.shape[1] != 2
                or not len(points) or np.unique(points).size != points.size):
            raise ValueError('expected distinct uint64 pair endpoints')
        if labels.dtype != np.uint8 or labels.shape != (len(points), 1) or np.any(labels > 1):
            raise ValueError('expected binary uint8 labels')
        if (true.dtype != np.uint8 or true.shape != (len(points), 2 * config.WINDOW_BITS)
                or np.any(true > 1)):
            raise ValueError('expected binary uint8 true windows')
        object.__setattr__(self, '_points', points.tobytes())
        object.__setattr__(self, '_labels', labels.tobytes())
        object.__setattr__(self, '_true', true.tobytes())

    @property
    def points(self) -> NDArray[np.uint64]:
        return np.frombuffer(self._points, dtype=np.uint64).reshape(-1, 2)

    @property
    def labels(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 1)

    @property
    def true(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._true, dtype=np.uint8).reshape(len(self._labels), -1)


@dataclass(frozen=True, slots=True)
class Panels:
    """Public JSON-ready audit and one-shot ``panel('train' | 'dev' | 'test')``.

    Audit keys are ``key_id``, ``key_batch_sha256``, ``history`` (the historic
    plaintext audit), ``split_rows``, ``split_seed``, ``split_domain``,
    ``split_endpoints_sha256``, ``difference`` and ``window_bits``.
    Each split digest hashes its ordered rows as consecutive left/right LE64
    endpoint words. The caller controls label timing.
    """

    audit: dict[str, object]
    panel: Callable[[str], EndpointPairs]


def _draw(split: str, purpose: str, seed: int, words: int) -> bytes:
    frame = f'{_DOMAIN}/{split}/{purpose}'.encode('ascii') + b'\x00' + pack('<Q', seed)
    return shake_256(frame).digest(8 * words)


def _candidates(split: str, seed: int, rows: int, *, positive: bool) -> Iterator[tuple[int, int]]:
    limit = rows + _MAX_REJECTIONS
    if positive:
        for (left,) in iter_unpack('<Q', _draw(split, 'positive', seed, limit)):
            yield left, left ^ DIFFERENCE
    else:
        yield from iter_unpack('<QQ', _draw(split, 'negative', seed, 2 * limit))


def _sample(split: str, seed: int, rows: int, seen: set[int],
            meter: Meter) -> NDArray[np.uint64]:
    """Accept disjoint pairs, then stably sort by independent SHAKE256 uint64 ranks.

    Each hash input is the ASCII domain/split/purpose, a NUL, then the LE64 seed.
    Decode candidate words and shuffle ranks as LE64. Accept pairs atomically.
    """
    half = rows // 2
    points = np.empty((rows, 2), dtype=np.uint64)
    offset = 0
    for positive in (True, False):
        target = offset + half
        for attempt, (left, right) in enumerate(_candidates(split, seed, half, positive=positive)):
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


def production(meter: Meter) -> Panels:
    """Bind K01 and the historical exclusions, deferring all labels to panel requests."""
    meter.check()
    location = os.environ.get('PRESENT_R3_KEY_BATCH')
    if not location:
        raise ValueError('key batch unavailable')
    path = Path(location).absolute()
    pin, count = historical_config.KEY_BATCH_SHA256, historical_config.KEY_COUNT
    read_batch(path, pin, count)
    meter.check()
    history_audit, history = historical._plaintext(meter)
    sizes, seed = dict(config.SPLIT_ROWS), config.SPLIT_SEED
    if (sizes.keys() != set(_SPLIT_ORDER)
            or any(type(rows) is not int or rows <= 0 or rows % 2 for rows in sizes.values())
            or type(seed) is not int or not 0 <= seed < (1 << 64)):
        raise ValueError('invalid pair split recipe')
    seen = {int(point) for part in ('train', 'test') for point in history[part]}
    # Fix endpoint assignments in canonical order, independent of label request order.
    parts = {split: _sample(split, seed, sizes[split], seen, meter) for split in _SPLIT_ORDER}
    meter.check()
    split_digests = {split: sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()
                     for split, points in parts.items()}
    audit = {'key_id': 'K01', 'key_batch_sha256': pin, 'history': history_audit,
             'split_rows': sizes, 'split_seed': seed, 'split_domain': _DOMAIN,
             'split_endpoints_sha256': split_digests,
             'difference': DIFFERENCE, 'window_bits': config.WINDOW_BITS}
    attempted: set[str] = set()
    active = Lock()

    def panel(split: str) -> EndpointPairs:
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

            # Reverify once per request. Keep key material local to label generation.
            raw = read_batch(path, pin, count)
            points = parts[split]
            flat = points.reshape(-1)
            width = config.WINDOW_BITS
            windows = np.empty((len(flat), width), dtype=np.uint8)
            for start in range(0, len(flat), _LABEL_CHUNK_ROWS):
                end = min(start + _LABEL_CHUNK_ROWS, len(flat))
                windows[start:end] = _r3_labels(raw, ordinal=1, points=flat[start:end],
                                                meter=meter, encrypt=encrypt_prefixes)[:, :width]
            del raw
            labels = ((points[:, :1] ^ points[:, 1:]) == DIFFERENCE).astype(np.uint8)
            pairs = EndpointPairs(points, labels, windows.reshape(len(points), 2 * width))
            meter.check()
            return pairs
        finally:
            active.release()

    return Panels(audit, panel)


def gate(meter: Meter) -> None:
    """Run the shared 16-block public PRESENT KAT on the caller's meter."""
    frontier.gate(meter)
