"""Build the frozen nested plaintext panel and expose deferred K01 labels."""
from __future__ import annotations

import os
import struct
from hashlib import sha256, shake_256
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from cipher_lab.execution import Meter

from ..present64_frontier.data import Panel, Words
from ..routed_lstm.cross_key_data import labels, read_batch

if TYPE_CHECKING:
    from ..present_r3_key_control.training import PanelSource

_TRAIN_ROWS, _PREFIX_ROWS, _TEST_ROWS = 5_000_000, 524_288, 65_536
_PANEL_DOMAIN = 'cipher-lab/present80/r3/fixed-plaintext-key-control/v1'
_PANEL_SEED = 20261202
_PANEL_ENCODING = 'little-endian uint64'
_STREAM_SHA256 = 'a804c748828cc293dd84b31da99f791ca4cdb16d80684f53c7a0c7f1ad229cb3'
_PANEL_SHA256 = 'e05fe6ca865ceeb009449412d9e6c689bb3c86c2ffef9464765430061e6f5143'
_TRAIN_SHA256 = '0484ab78aea71e4cdef720288b81cb72a8e3e56dfa08ad4dd4f9ad9131395ae0'
_PREFIX_SHA256 = 'ed8c4808a05dcd933510cf41c2208a87aa28b0d5e8f92d0601f77a0f6db92446'
_TEST_SHA256 = '08c3445fb6b322c431b3164bede68d5b046d2df57539476a40387b3c205c7b29'

# Reuse the archive identity and the prior group diagnostic receipt pins.
_KEY_BATCH_SHA256 = 'a37bf7ad88a0d34bbf27609724a65bcf846ea61eac24ab920c8034f6f4fc49bc'
_KEY_COUNT = 64
_PREFIX_LABEL_SHA256 = 'fd41881a7089ce651b4d328dc6bbac377ca5dc513ba352691f7402cbb6086827'
_TEST_LABEL_SHA256 = '59375ea03bac8f6842e97ccf02234b95d4b71e1765caf369ec211e59262bf785'
_TEST_PANEL_SHA256 = '811182c638d3c4c34a06e3804db6ac6638181fd0c0ff0faf3b52067ec79309e2'
_LABEL_CHUNK_ROWS = 65_536


def _plaintext(meter: Meter) -> tuple[dict[str, object], dict[str, Words]]:
    meter.check()
    rows = _TRAIN_ROWS + _TEST_ROWS
    seed = _PANEL_DOMAIN.encode('ascii') + b'\0' + struct.pack('<Q', _PANEL_SEED)
    stream = memoryview(shake_256(seed).digest(8 * rows))
    if len(stream) != 8 * rows or sha256(stream).hexdigest() != _STREAM_SHA256:
        raise ValueError('invalid plaintext panel digest')
    test_end = _PREFIX_ROWS + _TEST_ROWS
    prefix = stream[:8 * _PREFIX_ROWS]
    test = stream[8 * _PREFIX_ROWS:8 * test_end]
    suffix = stream[8 * test_end:]

    # Hash the slices in panel order without building another full bytes object.
    reordered = sha256()
    reordered.update(prefix)
    reordered.update(suffix)
    train_digest = reordered.hexdigest()
    reordered.update(test)
    digest = reordered.hexdigest()
    prefix_digest = sha256(prefix).hexdigest()
    test_digest = sha256(test).hexdigest()
    if (digest, train_digest, prefix_digest, test_digest) != (
        _PANEL_SHA256, _TRAIN_SHA256, _PREFIX_SHA256, _TEST_SHA256,
    ):
        raise ValueError('invalid plaintext panel digest')

    points = np.frombuffer(stream, dtype='<u8').astype(np.uint64, copy=False)
    if np.unique(points).size != rows:
        raise ValueError('expected distinct plaintext words across TRAIN and TEST')
    train_points = np.concatenate((points[:_PREFIX_ROWS], points[test_end:]))
    test_points = points[_PREFIX_ROWS:test_end].copy()
    train_points.setflags(write=False)
    test_points.setflags(write=False)
    meter.check()
    metadata: dict[str, object] = {
        'sha256': digest, 'train_sha256': train_digest, 'test_sha256': test_digest,
        'train_rows': _TRAIN_ROWS, 'test_rows': _TEST_ROWS, 'encoding': _PANEL_ENCODING,
        'unique': True, 'prefix_rows': _PREFIX_ROWS, 'prefix_sha256': prefix_digest,
    }
    return metadata, {'train': train_points, 'test': test_points}


def _require_k01(key_id: str) -> None:
    if type(key_id) is not str or key_id != 'K01':
        raise ValueError('invalid key id')


def production(meter: Meter) -> PanelSource:
    """Verify the archive and plaintexts, then return one-shot label loaders."""
    meter.check()
    location = os.environ.get('PRESENT_R3_KEY_BATCH')
    if not location:
        raise ValueError('key batch unavailable')
    path = Path(location)

    def verify_key(key_id: str) -> None:
        _require_k01(key_id)
        meter.check()
        read_batch(path, _KEY_BATCH_SHA256, _KEY_COUNT)
        meter.check()

    verify_key('K01')
    metadata, parts = _plaintext(meter)
    attempted: set[str] = set()

    def load(key_id: str, split: str) -> Panel:
        _require_k01(key_id)
        if type(split) is not str or split not in parts:
            raise ValueError('invalid panel split')
        if split in attempted:
            raise ValueError('label panel already requested')
        attempted.add(split)
        meter.check()

        from cipher_lab.ciphers.present_prefix import encrypt_prefixes

        # All chunks in this split use one verified snapshot, local to this load.
        raw = read_batch(path, _KEY_BATCH_SHA256, _KEY_COUNT)
        points = parts[split]
        target = np.empty((len(points), 64), dtype=np.uint8)
        for start in range(0, len(points), _LABEL_CHUNK_ROWS):
            end = min(start + _LABEL_CHUNK_ROWS, len(points))
            target[start:end] = labels(raw, ordinal=1, points=points[start:end], meter=meter,
                                       encrypt=encrypt_prefixes)
            if split == 'train' and start < _PREFIX_ROWS <= end:
                if sha256(target[:_PREFIX_ROWS].data).hexdigest() != _PREFIX_LABEL_SHA256:
                    raise ValueError('invalid K01 TRAIN prefix label digest')
        del raw

        result = Panel(points, target)
        if split == 'test':
            if sha256(result.labels.data).hexdigest() != _TEST_LABEL_SHA256:
                raise ValueError('invalid K01 TEST label digest')
            if result.digest() != _TEST_PANEL_SHA256:
                raise ValueError('invalid K01 TEST panel digest')
        meter.check()
        return result

    return metadata, load, verify_key
