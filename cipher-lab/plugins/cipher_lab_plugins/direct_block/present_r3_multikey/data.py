"""Build the mixed TRAIN panel and open one deferred, per-key TEST stream."""
from __future__ import annotations

import secrets
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from threading import Lock

import numpy as np

from cipher_lab.execution import Meter, Stopped

from ..present64_frontier.data import Bytes as Labels
from ..present64_frontier.data import Encrypt, Words, _binary
from ..present_r45_transfer import data as r45
from ..present_r45_transfer.data import _LABEL_CHUNK_ROWS as _LABEL_CHUNK_ROWS
from . import config

_TRAIN_DOMAIN = 'cipher-lab/present80/r3-multikey/train/v1'
_TEST_DOMAIN = 'cipher-lab/present80/r3-multikey/test/v1'
_KEY_BATCH_FRAME = b'cipher-lab/present80/r3-multikey/key-batch/v1\x00'
_SPLIT_SEED = 20261203


@dataclass(frozen=True, slots=True)
class Panels:
    train: r45.Panel
    _test_words: bytes = field(repr=False)
    audit: dict[str, object]
    _open_test: Callable[[], Iterator[tuple[str, Labels]]] = field(repr=False, compare=False)

    @property
    def test_points(self) -> Words:
        return np.frombuffer(self._test_words, dtype=np.uint64)

    def test(self) -> Iterator[tuple[str, Labels]]:
        """Claim TEST once. Iteration generates one key's labels at a time."""
        return self._open_test()


def _draw_key() -> bytes:
    try:
        raw = secrets.token_bytes(10)
    except Exception:
        pass
    else:
        if type(raw) is not bytes or len(raw) != 10:
            del raw
            raise ValueError('invalid synthetic key draw')
        return raw
    raise Stopped('RANDOM_UNAVAILABLE')


def _key_batch_sha256(keys: dict[str, bytes]) -> str:
    digest = sha256(_KEY_BATCH_FRAME)
    for raw in keys.values():  # TRAIN IDs, then HOLDOUT IDs; each key is exactly 10 bytes.
        digest.update(raw)
    return digest.hexdigest()


def _write_labels(points: Words, raw: bytes, labels: Labels, meter: Meter,
                  encrypt: Encrypt) -> None:
    value = int.from_bytes(raw, 'big')
    key = (value & 0xffffffff, (value >> 32) & 0xffffffff, value >> 64)
    del raw, value
    try:
        for start in range(0, len(points), _LABEL_CHUNK_ROWS):
            # Bytes-backed storage also limits what the oracle can inspect via .base.
            chunk = np.frombuffer(points[start:start + _LABEL_CHUNK_ROWS].tobytes(),
                                  dtype=np.uint64)
            rows = len(chunk)
            layout = chunk.shape, chunk.dtype, chunk.strides
            meter.reserve('real_blocks', rows)
            try:
                result: Words | None = encrypt(chunk, key, (config.ROUNDS,))
            except Exception:
                result = None
            if (type(result) is not np.ndarray or result.dtype != np.uint64
                    or result.shape != (rows, 1) or not result.flags.c_contiguous
                    or (chunk.shape, chunk.dtype, chunk.strides) != layout
                    or np.shares_memory(result, chunk) or np.shares_memory(result, points)):
                raise ValueError('invalid label block response')
            meter.complete('real_blocks', rows)
            labels[start:start + rows] = _binary(result[:, 0])
    finally:
        del key


def _test_labels(points: Words, keys: dict[str, bytes], meter: Meter,
                 encrypt: Encrypt) -> Iterator[tuple[str, Labels]]:
    try:
        # dict order is the draw order: TRAIN IDs followed by HOLDOUT IDs.
        for key_id in tuple(keys):
            labels = np.empty((len(points), config.WIDTH), dtype=np.uint8)
            _write_labels(points, keys.pop(key_id), labels, meter, encrypt)
            snapshot = labels.tobytes()
            del labels
            meter.check()
            yield key_id, np.frombuffer(snapshot, dtype=np.uint8).reshape(len(points), config.WIDTH)
            del snapshot
    finally:
        keys.clear()


def production(meter: Meter) -> Panels:
    """Prepare TRAIN and shared TEST points. The caller owns TEST admission timing."""
    from cipher_lab.ciphers.present_prefix import encrypt_prefixes

    meter.check()
    train_ids, holdout_ids = config.TRAIN_IDS, config.HOLDOUT_IDS
    train_rows, test_rows = config.TRAIN_ROWS, config.TEST_ROWS
    if not train_ids or train_rows <= 0 or test_rows <= 0 or train_rows % len(train_ids):
        raise ValueError('invalid plaintext split sizes')
    rows_per_key = train_rows // len(train_ids)
    train_points = r45._sample_test(meter, exclude=(), domain=_TRAIN_DOMAIN,
                                    seed=_SPLIT_SEED, rows=train_rows)
    test_words = r45._sample_test(meter, exclude=(train_points,), domain=_TEST_DOMAIN,
                                  seed=_SPLIT_SEED, rows=test_rows).tobytes()
    test_points = np.frombuffer(test_words, dtype=np.uint64)

    keys: dict[str, bytes] = {}
    try:
        for key_id in train_ids + holdout_ids:
            meter.check()
            raw = _draw_key()
            try:
                if raw in keys.values():
                    raise ValueError('synthetic key collision')
                keys[key_id] = raw
            finally:
                del raw

        # Contiguous equal slices fix each row's key. The fitter permutes the full panel.
        labels = np.empty((train_rows, config.WIDTH), dtype=np.uint8)
        for index, key_id in enumerate(train_ids):
            start = index * rows_per_key
            part = slice(start, start + rows_per_key)
            _write_labels(train_points[part], keys[key_id], labels[part], meter, encrypt_prefixes)
        train = r45.Panel(train_points, labels)
        del labels
        audit: dict[str, object] = {
            'train_rows': train_rows,
            'train_rows_per_key': rows_per_key,
            'test_rows': test_rows,
            'train_key_count': len(train_ids),
            'holdout_key_count': len(holdout_ids),
            'train_holdout_intersection_count': 0,  # Admission rejects any repeated key.
            'key_batch_sha256': _key_batch_sha256(keys),
            'train_plaintext_sha256': train.plaintext_sha256,
            'test_plaintext_sha256': sha256(test_points.astype('<u8', copy=False)).hexdigest(),
            'train_label_sha256': train.label_sha256,
            'train_panel_sha256': train.panel_sha256,
        }
        meter.check()
    except BaseException:
        keys.clear()
        raise

    pending_keys: dict[str, bytes] | None = keys
    lock = Lock()

    def open_test() -> Iterator[tuple[str, Labels]]:
        nonlocal pending_keys
        with lock:
            if pending_keys is None:
                raise ValueError('TEST labels already requested')
            pending, pending_keys = pending_keys, None
        return _test_labels(test_points, pending, meter, encrypt_prefixes)

    return Panels(train, test_words, audit, open_test)
