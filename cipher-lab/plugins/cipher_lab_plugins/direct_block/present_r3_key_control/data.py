"""Verify the frozen plaintext stream and expose deferred, archive-bound labels."""
from __future__ import annotations

import os
import struct
from collections.abc import Callable
from hashlib import sha256, shake_256
from pathlib import Path

import numpy as np

from cipher_lab.execution import Meter

from ..present64_frontier.data import Panel, Words
from ..routed_lstm.cross_key_data import labels, read_batch
from . import config

_KEY_ORDINALS = {'K01': 1, 'K02': 2}
_LABEL_CHUNK_ROWS = 65_536  # Maximum accepted by the shared label adapter.


def _plaintext(meter: Meter) -> tuple[dict[str, object], dict[str, Words]]:
    train_rows, test_rows = config.TRAIN_ROWS, config.TEST_ROWS
    rows = train_rows + test_rows
    meter.check()
    seed = config.PANEL_DOMAIN.encode('ascii') + bytes(1) + struct.pack('<Q', config.PANEL_SEED)
    raw = shake_256(seed).digest(8 * rows)
    view = memoryview(raw)
    digest = sha256(view).hexdigest()
    train_digest = sha256(view[:8 * train_rows]).hexdigest()
    test_digest = sha256(view[8 * train_rows:]).hexdigest()
    if (digest, train_digest, test_digest) != (config.PANEL_SHA256, config.TRAIN_PANEL_SHA256,
                                               config.TEST_PANEL_SHA256):
        raise ValueError('invalid plaintext panel digest')
    points = np.frombuffer(raw, dtype='<u8').astype(np.uint64, copy=False)
    if len(np.unique(points)) != rows:
        raise ValueError('expected distinct plaintext words across TRAIN and TEST')
    points.setflags(write=False)
    meter.check()
    return ({'sha256': digest, 'train_sha256': train_digest, 'test_sha256': test_digest,
             'train_rows': train_rows, 'test_rows': test_rows, 'encoding': config.PANEL_ENCODING,
             'unique': True}, {'train': points[:train_rows], 'test': points[train_rows:]})


def production(meter: Meter) -> tuple[dict[str, object], Callable[[str, str], Panel],
                                     Callable[[str], None]]:
    """Admit the retained archive and fixed panel before making any labels.

    The caller owns public KAT, TEST admission and sharing each returned Panel
    across the two fits or predictions for its key. No closure retains key bytes.
    """
    meter.check()
    location = os.environ.get('PRESENT_R3_KEY_BATCH')
    if not location:
        raise ValueError('key batch unavailable')
    path, pin, count = Path(location), config.KEY_BATCH_SHA256, config.KEY_COUNT

    def checked_ordinal(key_id: str) -> int:
        if type(key_id) is not str or key_id not in _KEY_ORDINALS:
            raise ValueError('invalid key id')
        ordinal = _KEY_ORDINALS[key_id]
        if ordinal > count:
            raise ValueError('invalid key batch')
        return ordinal

    def verify_key(key_id: str) -> None:
        checked_ordinal(key_id)
        meter.check()
        read_batch(path, pin, count)
        meter.check()

    verify_key('K02')  # Its ordinal bounds both selected keys in the packed batch.
    metadata, parts = _plaintext(meter)
    attempted: set[tuple[str, str]] = set()

    def load(key_id: str, split: str) -> Panel:
        ordinal = checked_ordinal(key_id)
        if type(split) is not str or split not in parts:
            raise ValueError('invalid panel split')
        identity = key_id, split
        if identity in attempted:
            raise ValueError('label panel already requested')
        attempted.add(identity)
        meter.check()

        from cipher_lab.ciphers.present_prefix import encrypt_prefixes

        # A single verified snapshot binds every chunk to the same original key.
        raw = read_batch(path, pin, count)
        points = parts[split]
        target = np.empty((len(points), config.WIDTH), dtype=np.uint8)
        for start in range(0, len(points), _LABEL_CHUNK_ROWS):
            end = min(start + _LABEL_CHUNK_ROWS, len(points))
            target[start:end] = labels(raw, ordinal=ordinal, points=points[start:end], meter=meter,
                                       encrypt=encrypt_prefixes)
        del raw
        panel = Panel(points, target)
        meter.check()
        return panel

    return metadata, load, verify_key
