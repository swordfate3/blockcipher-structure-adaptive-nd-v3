"""Lazy plaintext and absolute AES-128 prefix labels for each prediction slot."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256, shake_256
from os import environ
from pathlib import Path
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter, Stopped

from . import config, key_archive

Bytes = NDArray[np.uint8]
Floats = NDArray[np.float32]
Indices = NDArray[np.intp]


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Panel:
    """Same-index plaintext and label bits, stored in immutable byte buffers."""

    _plaintexts: bytes = field(repr=False)
    _labels: bytes = field(repr=False)
    plaintext_sha256: str

    def __init__(self, plaintexts: Bytes, labels: Bytes) -> None:
        if (type(plaintexts) is not np.ndarray or plaintexts.dtype != np.uint8
                or plaintexts.ndim != 2 or plaintexts.shape[1] != config.BLOCK_BYTES
                or len(plaintexts) == 0):
            raise ValueError('expected nonempty plaintext blocks in uint8 [N,16]')
        if (type(labels) is not np.ndarray or labels.dtype != np.uint8
                or labels.shape != (len(plaintexts), config.INPUT_BITS) or np.any(labels > 1)):
            raise ValueError('expected aligned binary uint8 labels in [N,128]')
        raw = plaintexts.tobytes()
        object.__setattr__(self, '_plaintexts', raw)
        object.__setattr__(self, '_labels', labels.tobytes())
        object.__setattr__(self, 'plaintext_sha256', sha256(raw).hexdigest())

    def __len__(self) -> int:
        return len(self._plaintexts) // config.BLOCK_BYTES

    @property
    def labels(self) -> Bytes:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, config.INPUT_BITS)

    @property
    def positive_counts(self) -> NDArray[np.int64]:
        return self.labels.sum(axis=0, dtype=np.int64)

    def batch(self, indices: Indices) -> tuple[Floats, Bytes]:
        """Return aligned FP32 MSB0 inputs and uint8 labels in the requested order."""
        if (type(indices) is not np.ndarray or indices.ndim != 1
                or indices.dtype.kind not in 'iu'):
            raise ValueError('expected one-dimensional integer indices')
        points = np.frombuffer(self._plaintexts, dtype=np.uint8).reshape(-1, config.BLOCK_BYTES)
        bits = np.unpackbits(points[indices], axis=1, bitorder='big')
        return bits.astype(np.float32), self.labels[indices]


@dataclass(frozen=True, slots=True)
class Panels:
    _panel: Callable[[int, int, str], Panel] = field(repr=False)
    _key_batch_sha256: str = field(repr=False)

    @property
    def key_audit(self) -> dict[str, object]:
        """Return a fresh public identity record, never key material or its path."""
        return {'key_ids': ['K01', 'K02'], 'key_batch_sha256': self._key_batch_sha256}

    def panel(self, key_slot: int, rounds: int, split: str) -> Panel:
        return self._panel(key_slot, rounds, split)


def _sample_plaintexts(key_slot: int, split: str, rows: int, seed: int, domain: str) -> Bytes:
    message = f'{domain}\0{seed}\0k{key_slot:02d}\0{split}'.encode('ascii')
    raw = shake_256(message).digest(rows * config.BLOCK_BYTES)
    return np.frombuffer(raw, dtype=np.uint8).reshape(rows, config.BLOCK_BYTES)


def _labeler(
    meter: Meter, key_slots: tuple[int, ...], chunk_rows: int,
) -> tuple[Callable[[Bytes, int, int], Bytes], str]:
    meter.check()
    raw = key_archive.read(Path(environ.get('AES128_KEY_ARCHIVE', '')),
                           environ.get('AES128_KEY_ARCHIVE_SHA256', ''))
    if key_slots != (1, 2):
        raise ValueError('invalid key slots')
    keys = {key_slot: raw[(key_slot - 1) * config.KEY_BYTES:key_slot * config.KEY_BYTES]
            for key_slot in key_slots}
    digest = sha256(raw).hexdigest()
    meter.check()

    def label(plaintexts: Bytes, key_slot: int, rounds: int) -> Bytes:
        try:
            from cipher_lab.ciphers.aes128 import encrypt_prefixes
        except ImportError:
            raise Stopped('ORACLE_FAILED') from None

        labels = np.empty((len(plaintexts), config.INPUT_BITS), dtype=np.uint8)
        for start in range(0, len(plaintexts), chunk_rows):
            stop = min(start + chunk_rows, len(plaintexts))
            # Give the provider its own view so its array metadata cannot alter the panel.
            chunk = plaintexts[start:stop]
            meter.reserve('real_blocks', stop - start)
            try:
                outputs = encrypt_prefixes(chunk, keys[key_slot], (rounds,))
            except Exception:
                # A provider exception may embed a key; discard its exception chain.
                pass
            else:
                if (type(outputs) is not dict or len(outputs) != 1
                        or any(type(r) is not int or r != rounds for r in outputs)):
                    raise Stopped('ORACLE_RESPONSE')
                blocks = outputs[rounds]
                if (type(blocks) is not np.ndarray or blocks.dtype != np.uint8
                        or blocks.shape != (stop - start, config.BLOCK_BYTES)
                        or np.shares_memory(blocks, plaintexts)):
                    raise Stopped('ORACLE_RESPONSE')
                labels[start:stop] = np.unpackbits(blocks, axis=1, bitorder='big')
                meter.complete('real_blocks', stop - start)
                continue
            raise Stopped('ORACLE_FAILED')
        return labels

    return label, digest


def production(meter: Meter) -> Panels:
    """Admit private archived keys and defer each plaintext split and label array to its request.

    Each (key, round, split) can be requested once. The fit caller controls TEST
    admission after the durable checkpoint and DEV checks.
    """
    sizes = dict(config.SPLIT_ROWS)
    seed, domain, chunk_rows = config.SPLIT_SEED, config.DOMAIN, config.CHUNK_ROWS
    rounds_set, key_slots = config.ROUNDS, config.KEYS
    if (set(sizes) != {'train', 'dev', 'test'}
            or any(type(n) is not int or n <= 0 for n in sizes.values())
            or type(chunk_rows) is not int or not 1 <= chunk_rows <= 65_536):
        raise ValueError('invalid panel sizes')
    label, digest = _labeler(meter, key_slots, chunk_rows)
    plaintext_splits: dict[tuple[int, str], Bytes] = {}
    attempted: set[tuple[int, int, str]] = set()
    failed = False
    active = Lock()

    def plaintext(key_slot: int, split: str) -> Bytes:
        identity = key_slot, split
        if identity not in plaintext_splits:
            rows = sizes[split]
            points = _sample_plaintexts(key_slot, split, rows, seed, domain)
            if (type(points) is not np.ndarray or points.dtype != np.uint8
                    or points.shape != (rows, config.BLOCK_BYTES)):
                raise ValueError('invalid plaintext blocks')
            # Keep the original order in memory. Treat each row as one opaque block
            # when checking uniqueness and overlap with already sampled splits.
            points = np.frombuffer(points.tobytes(), dtype=np.uint8).reshape(points.shape)
            word_type = f'V{config.BLOCK_BYTES}'
            words = points.view(word_type).ravel()
            if len(np.unique(words)) != rows:
                raise ValueError('plaintext collision within split')
            for prior in plaintext_splits.values():
                meter.check()
                if np.intersect1d(words, prior.view(word_type).ravel(), assume_unique=True).size:
                    raise ValueError('plaintext collision across splits')
            plaintext_splits[identity] = points
        return plaintext_splits[identity]

    def panel(key_slot: int, rounds: int, split: str) -> Panel:
        nonlocal failed
        if (type(key_slot) is not int or key_slot not in key_slots
                or type(rounds) is not int or rounds not in rounds_set
                or type(split) is not str or split not in sizes):
            raise ValueError('invalid panel request')
        if not active.acquire(blocking=False):
            raise ValueError('panel request already active')
        try:
            identity = key_slot, rounds, split
            if identity in attempted:
                raise ValueError('label panel already requested')
            if failed:
                raise ValueError('panel admission failed on an earlier request')
            attempted.add(identity)
            failed = True
            meter.check()
            points = plaintext(key_slot, split)
            meter.check()
            result = Panel(points, label(points, key_slot, rounds))
            meter.check()
            failed = False
            return result
        finally:
            active.release()

    return Panels(panel, digest)
