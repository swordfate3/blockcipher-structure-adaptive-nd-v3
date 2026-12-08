"""New distilled W(3,10) panels, replaying both earlier endpoint histories."""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import DIFFERENCE
from ..present_r3_key_control import config as historical_config
from ..present_r3_key_control import data as historical
from ..present_w3_10_pair import config as previous_config
from ..present_w3_10_pair import data as previous
from ..routed_lstm.cross_key_data import read_batch
from . import config  # type: ignore[attr-defined, unused-ignore]

_SPLIT_ORDER = ('train', 'dev', 'test')
_LABEL_CHUNK_ROWS = 65_536
_SHA256_HEX = set('0123456789abcdef')
PairRows = previous.PairRows


@dataclass(frozen=True, slots=True, init=False, repr=False)
class StudentPanel:
    """Immutable FP32 features [N,128] and aligned hard uint8 labels [N,1]."""

    _features: bytes
    _labels: bytes

    def __init__(self, features: NDArray[np.float32],
                 labels: NDArray[np.uint8]) -> None:
        if (type(features) is not np.ndarray or features.dtype != np.float32
                or features.ndim != 2 or features.shape[1] != config.INPUT_BITS
                or not len(features) or not np.isfinite(features).all()):
            raise ValueError('features must be finite FP32 [N,128]')
        if not np.all((features == 0) | (features == 1)):
            raise ValueError('student features must be binary')
        if (type(labels) is not np.ndarray or labels.dtype != np.uint8
                or labels.shape != (len(features), 1) or np.any(labels > 1)):
            raise ValueError('labels must be binary uint8 [N,1]')
        object.__setattr__(self, '_features', features.tobytes(order='C'))
        object.__setattr__(self, '_labels', labels.tobytes(order='C'))

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def features(self) -> NDArray[np.float32]:
        return np.frombuffer(self._features, dtype=np.float32).reshape(
            len(self), config.INPUT_BITS)

    @property
    def labels(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 1)

    def batch(self, indices: NDArray[np.intp]) -> tuple[
            NDArray[np.float32], NDArray[np.uint8]]:
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in 'iu':
            raise ValueError('expected a vector of row indices')
        return self.features[indices], self.labels[indices]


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


def _previous_recipe() -> tuple[dict[str, int], int, str]:
    sizes = dict(previous_config.SPLIT_ROWS)
    seed, domain = previous_config.SPLIT_SEED, previous_config.DOMAIN
    if (set(sizes) != set(_SPLIT_ORDER)
            or any(type(rows) is not int or rows <= 0 or rows % 2
                   for rows in sizes.values())
            or type(seed) is not int or not 0 <= seed < (1 << 64)
            or type(domain) is not str or not domain):
        raise ValueError('invalid previous pair split recipe')
    return sizes, seed, domain


def _historical_recipe() -> dict[str, str]:
    expected: object = config.HISTORICAL_PANEL_SHA256
    if not isinstance(expected, dict) or set(expected) != set(_SPLIT_ORDER):
        raise ValueError('invalid previous pair panel digest recipe')
    if any(type(digest) is not str or len(digest) != 64
           or not set(digest) <= _SHA256_HEX for digest in expected.values()):
        raise ValueError('invalid previous pair panel digest recipe')
    return {split: expected[split] for split in _SPLIT_ORDER}


def _replay_previous(meter: Meter, seen: set[int]) -> dict[str, NDArray[np.uint64]]:
    """Replay the previous 129-wide panel and verify its three ordered digests."""
    expected = _historical_recipe()
    sizes, seed, domain = _previous_recipe()
    before = set(seen)
    previous_seen: set[int] = set()
    parts: dict[str, NDArray[np.uint64]] = {}
    for split in _SPLIT_ORDER:
        points = previous._sample(split, seed, sizes[split], seen, meter, domain)
        flat = {int(point) for point in points.reshape(-1)}
        if len(flat) != points.size:
            raise ValueError('previous pair split endpoints overlap')
        if flat & before or flat & previous_seen:
            raise ValueError('previous pair split endpoints overlap')
        previous_seen.update(flat)
        digest = _digest(points)
        if digest != expected[split]:
            raise ValueError('previous pair split digest mismatch')
        parts[split] = points
    seen.update(previous_seen)
    return parts


def _check_new(parts: dict[str, NDArray[np.uint64]], excluded: set[int]) -> None:
    """Fail closed if a sampler returned an endpoint already claimed anywhere."""
    claimed: set[int] = set()
    for split in _SPLIT_ORDER:
        flat = {int(point) for point in parts[split].reshape(-1)}
        if len(flat) != parts[split].size:
            raise ValueError('new split endpoints overlap')
        if flat & excluded or flat & claimed:
            raise ValueError('new split endpoints overlap')
        claimed.update(flat)


def _key(raw: bytes) -> tuple[int, int, int]:
    if len(raw) < 10:
        raise ValueError('invalid key batch')
    value = int.from_bytes(raw[:10], 'big')
    return value & 0xffffffff, (value >> 32) & 0xffffffff, value >> 64


def production(meter: Meter) -> Panels:
    """Verify both histories, sample a fresh panel and defer ten-round labels."""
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
    history_seen = set(seen)
    old_parts = previous._replay_historical(meter, seen)
    old_seen: set[int] = set()
    for split in _SPLIT_ORDER:
        flat = {int(point) for point in old_parts[split].reshape(-1)}
        if len(flat) != old_parts[split].size or flat & old_seen or flat & history_seen:
            raise ValueError('historical B split endpoints overlap')
        old_seen.update(flat)
    seen.update(old_seen)
    previous_parts = _replay_previous(meter, seen)
    sizes, seed, domain = _recipe()
    excluded = set(seen)
    meter.check()
    parts = {split: previous._sample(split, seed, sizes[split], seen, meter, domain)
             for split in _SPLIT_ORDER}
    _check_new(parts, excluded)
    seen.update(int(point) for points in parts.values() for point in points.reshape(-1))
    meter.check()
    digests = {split: _digest(points) for split, points in parts.items()}
    old_digests = {split: _digest(points) for split, points in old_parts.items()}
    previous_digests = {split: _digest(points) for split, points in previous_parts.items()}
    audit: dict[str, object] = {
        'key_id': 'K01', 'key_batch_sha256': pin, 'history': history_audit,
        'split_rows': sizes, 'split_seed': seed, 'split_domain': domain,
        'split_endpoints_sha256': digests,
        'historical_panel_sha256': dict(config.HISTORICAL_PANEL_SHA256),
        'previous_panel_sha256': dict(config.HISTORICAL_PANEL_SHA256),
        'historical_split_endpoints_sha256': previous_digests,
        'previous_pair_split_endpoints_sha256': previous_digests,
        'old_b_split_endpoints_sha256': old_digests,
        'difference': DIFFERENCE, 'window_bits': config.WINDOW_BITS,
        'width': config.WIDTH, 'cipher_bits': config.INPUT_BITS,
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
                (previous._binary_rows(cipher10[0::2], config.WIDTH),
                 previous._binary_rows(cipher10[1::2], config.WIDTH)), axis=1)
            labels = ((points[:, :1] ^ points[:, 1:]) == DIFFERENCE).astype(np.uint8)
            pairs = PairRows(points, labels, cipher_bits)
            meter.check()
            return pairs
        finally:
            active.release()

    return Panels(audit, panel)


def student_panel(pairs: PairRows) -> StudentPanel:
    """Expose only the shared 128 hard ciphertext bits and the original hard label."""
    if not isinstance(pairs, previous.PairRows):
        raise ValueError('student_panel requires prior PairRows')
    features = pairs.cipher10.astype(np.float32, copy=True)
    labels = pairs.labels.copy()
    return StudentPanel(features, labels)


def gate(meter: Meter) -> None:
    """Reuse the existing W(3,10) public eighteen-block PRESENT gate."""
    from ..present_w3_10 import data as w3_data

    w3_data.gate(meter)
