"""Bind shared plaintext splits to two independent, deferred label sources."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from threading import Lock

import numpy as np

from cipher_lab.execution import Meter

from ..present_r3_multikey import config as multikey_config
from ..present_r3_multikey import data as multikey
from ..present_r45_transfer import data as r45
from . import config

_KEY_BATCH_FRAME = b'cipher-lab/present80/r3-per-key/key-batch/v1\x00'


@dataclass(frozen=True, slots=True)
class Panels:
    audit: dict[str, object]
    _load: Callable[[str, str], r45.Panel] = field(repr=False, compare=False)

    def panel(self, slot: str, split: str) -> r45.Panel:
        """Open one label panel. The caller controls final TEST admission."""
        return self._load(slot, split)


def production(meter: Meter) -> Panels:
    """Prepare common splits and keys without generating any labels."""
    from cipher_lab.ciphers.present_prefix import encrypt_prefixes

    meter.check()
    slots = config.SLOTS
    train_rows, test_rows = config.TRAIN_ROWS, config.TEST_ROWS
    if train_rows <= 0 or test_rows <= 0:
        raise ValueError('invalid plaintext split sizes')
    if config.ROUNDS != multikey_config.ROUNDS:
        raise ValueError('incompatible label rounds')
    train = r45._sample_test(meter, exclude=(), domain=config.TRAIN_DOMAIN,
                             seed=config.SPLIT_SEED, rows=train_rows)
    test = r45._sample_test(meter, exclude=(train,), domain=config.TEST_DOMAIN,
                            seed=config.SPLIT_SEED, rows=test_rows)
    parts = {split: np.frombuffer(words.tobytes(), dtype=np.uint64)
             for split, words in (('train', train), ('test', test))}

    keys: dict[str, bytes] = {}
    key_batch = sha256(_KEY_BATCH_FRAME)
    try:
        for slot in slots:
            meter.check()
            raw = multikey._draw_key()
            try:
                if raw in keys.values():
                    raise ValueError('synthetic key collision')
                keys[slot] = raw
                # Draw order: ASCII slot ID, NUL, then exactly ten key bytes.
                key_batch.update(slot.encode('ascii') + b'\x00')
                key_batch.update(raw)
            finally:
                del raw
        identities: dict[str, dict[str, dict[str, str]]] = {slot: {} for slot in slots}
        audit: dict[str, object] = {
            'key_batch_sha256': key_batch.hexdigest(),
            'train_plaintext_sha256': sha256(parts['train'].astype('<u8', copy=False)).hexdigest(),
            'test_plaintext_sha256': sha256(parts['test'].astype('<u8', copy=False)).hexdigest(),
            'panels': identities,
        }
        meter.check()
    except BaseException:
        keys.clear()
        raise

    attempted: set[tuple[str, str]] = set()
    train_ready: set[str] = set()
    active = Lock()

    def load(slot: str, split: str) -> r45.Panel:
        if not active.acquire(blocking=False):
            raise ValueError('label panel request is not reentrant')
        try:
            if (type(slot) is not str or slot not in slots
                    or type(split) is not str or split not in parts):
                raise ValueError('invalid label panel')
            identity = slot, split
            if identity in attempted:
                raise ValueError('label panel already requested')
            if split == 'test' and slot not in train_ready:
                raise ValueError('TEST requires the corresponding TRAIN panel')
            attempted.add(identity)

            delivered = False
            try:
                meter.check()
                points = parts[split]
                labels = np.empty((len(points), config.WIDTH), dtype=np.uint8)
                multikey._write_labels(points, keys[slot], labels, meter, encrypt_prefixes)
                panel = r45.Panel(points, labels)
                del labels
                fingerprints = {'label_sha256': panel.label_sha256,
                                'panel_sha256': panel.panel_sha256}
                meter.check()
                identities[slot][split] = fingerprints
                if split == 'train':
                    train_ready.add(slot)
                delivered = True
                return panel
            finally:
                # No further labels for this slot after TEST or a failed TRAIN.
                if split == 'test' or not delivered:
                    del keys[slot]
        finally:
            active.release()

    return Panels(audit, load)
