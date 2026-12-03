"""Bind the frozen R4/R5 plaintext splits to deferred K01 labels."""
from __future__ import annotations

import os
from collections.abc import Callable
from hashlib import sha256, shake_256
from pathlib import Path
from struct import iter_unpack, pack
from threading import Lock

import numpy as np

from cipher_lab.execution import Meter

from ..present64_frontier.data import Panel as _Panel
from ..present64_frontier.data import Words, _binary
from ..present_r3_key_control import config as historical_config
from ..present_r3_key_control import data as historical
from ..present_r3_key_control.data import _LABEL_CHUNK_ROWS as _LABEL_CHUNK_ROWS
from ..routed_lstm.cross_key_data import read_batch
from . import config

_MAX_REJECTIONS = 1024


class Panel(_Panel):
    """Immutable shared panel with public, byte-stable split identities."""

    __slots__ = ()

    @property
    def plaintext_sha256(self) -> str:
        """Hash the little-endian uint64 stream used for historical split pins."""
        words = np.frombuffer(self._points, dtype='>u8')
        return sha256(words.astype('<u8', copy=False).tobytes()).hexdigest()

    @property
    def panel_sha256(self) -> str:
        """Hash big-endian plaintext words followed by the unpacked labels."""
        return self.digest()

    @property
    def label_sha256(self) -> str:
        """Hash the row-major MSB0 uint8 label matrix."""
        return sha256(self._labels).hexdigest()


def _sample_test(meter: Meter, *, exclude: tuple[Words, ...], domain: str,
                 seed: int, rows: int) -> Words:
    """Read LE64 words from SHAKE256(ASCII domain || NUL || LE64(seed)).

    Keep the first requested words in stream order after discarding history
    and earlier draws. One bounded XOF read allows up to 1024 rejections.
    """
    meter.check()
    seen = {int(word) for panel in exclude for word in panel}
    frame = domain.encode('ascii') + b'\x00' + pack('<Q', seed)
    raw = shake_256(frame).digest(8 * (rows + _MAX_REJECTIONS))
    accepted: list[int] = []
    for index, (word,) in enumerate(iter_unpack('<Q', raw)):
        if index % 4096 == 0:
            meter.check()
        if word in seen:
            continue
        seen.add(word)
        accepted.append(word)
        if len(accepted) == rows:
            return np.asarray(accepted, dtype=np.uint64)
    raise ValueError('plaintext draw ceiling')


def _new_test(train: Words, old_test: Words, meter: Meter) -> Words:
    return _sample_test(meter, exclude=(train, old_test), domain=config.TEST_DOMAIN,
                        seed=config.TEST_SEED, rows=config.TEST_ROWS)


def production(meter: Meter) -> Callable[[int, str], Panel]:
    """Admit the frozen inputs. The runner owns KAT, TEST timing and panel sharing."""
    return _production(meter, rounds=config.ROUNDS, train_rows=historical_config.TRAIN_ROWS,
                       test_rows=config.TEST_ROWS, draw_test=_new_test)


def _production(meter: Meter, *, rounds: tuple[int, ...], train_rows: int, test_rows: int,
                draw_test: Callable[[Words, Words, Meter], Words]) -> Callable[[int, str], Panel]:
    """Share archive admission and deferred labels across the fixed transfer recipes."""
    meter.check()
    if train_rows <= 0 or test_rows <= 0:
        raise ValueError('invalid plaintext split sizes')
    location = os.environ.get('PRESENT_R3_KEY_BATCH')
    if not location:
        raise ValueError('key batch unavailable')
    path = Path(location).absolute()
    pin, count = historical_config.KEY_BATCH_SHA256, historical_config.KEY_COUNT
    read_batch(path, pin, count)
    meter.check()

    _, history = historical._plaintext(meter)
    train = history['train']
    if train.shape != (train_rows,) or train.dtype != np.uint64:
        raise ValueError('invalid plaintext TRAIN split')
    test = draw_test(train, history['test'], meter)
    if test.shape != (test_rows,) or test.dtype != np.uint64:
        raise ValueError('invalid plaintext TEST split')
    # Keep the internal splits in immutable native-order storage.
    owned = np.frombuffer(train.tobytes() + test.tobytes(), dtype=np.uint64)
    parts = {'train': owned[:len(train)], 'test': owned[len(train):]}
    meter.check()
    attempted: set[tuple[int, str]] = set()
    active = Lock()

    def load(depth: int, split: str) -> Panel:
        if not active.acquire(blocking=False):
            raise ValueError('label panel request is not reentrant')
        try:
            if (type(depth) is not int or depth not in rounds
                    or type(split) is not str or split not in parts):
                raise ValueError('invalid label panel')
            identity = depth, split
            if identity in attempted:
                raise ValueError('label panel already requested')
            attempted.add(identity)
            meter.check()

            from cipher_lab.ciphers.present_prefix import encrypt_prefixes

            # K01 is the batch's first packed BE80 key. Bind all chunks of this
            # request to one reverified snapshot. The loader retains no key material.
            value = int.from_bytes(read_batch(path, pin, count)[:10], 'big')
            key = (value & 0xffffffff, (value >> 32) & 0xffffffff, value >> 64)
            points = parts[split]
            labels = np.empty((len(points), config.WIDTH), dtype=np.uint8)
            for start in range(0, len(points), _LABEL_CHUNK_ROWS):
                # The oracle can inspect the backing buffer, so expose only this chunk.
                snapshot = points[start:start + _LABEL_CHUNK_ROWS].tobytes()
                chunk = np.frombuffer(snapshot, dtype=np.uint64)
                rows = len(chunk)
                layout = chunk.shape, chunk.dtype, chunk.strides
                meter.reserve('real_blocks', rows)
                try:
                    result: Words | None = encrypt_prefixes(chunk, key, (depth,))
                except Exception:
                    result = None
                if (type(result) is not np.ndarray or result.dtype != np.uint64
                        or result.shape != (rows, 1) or not result.flags.c_contiguous
                        or (chunk.shape, chunk.dtype, chunk.strides) != layout
                        or np.shares_memory(result, chunk) or np.shares_memory(result, owned)):
                    raise ValueError('invalid label block response')
                meter.complete('real_blocks', rows)
                labels[start:start + rows] = _binary(result[:, 0])
            panel = Panel(points, labels)
            meter.check()
            return panel
        finally:
            active.release()

    return load
