"""K01-only, exact-once initial-layer panels with secrets confined to the label closure."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from os import environ
from pathlib import Path
from threading import Lock

import numpy as np

from cipher_lab.execution import Meter, Stopped

from ..aes128_prediction_frontier import key_archive
from ..aes128_prediction_frontier.data import Bytes
from ..aes128_prediction_frontier.data import Panel as Panel
from ..aes128_prediction_frontier.data import _sample_plaintexts as _sample_plaintexts
from . import config


@dataclass(frozen=True, slots=True)
class Panels:
    _panel: Callable[[str, str], Panel] = field(repr=False)
    _key_batch_sha256: str = field(repr=False)

    @property
    def key_audit(self) -> dict[str, object]:
        """Only the selected key ID and original archive digest; always a detached copy."""
        return {'key_ids': ['K01'], 'key_batch_sha256': self._key_batch_sha256}

    def panel(self, target: str, split: str) -> Panel:
        return self._panel(target, split)


def _archived_key() -> tuple[bytes, str]:
    """Reject caller-selected replacement archives, and discard all private fault chains."""
    pin = environ.get('AES128_KEY_ARCHIVE_SHA256', '')
    if pin == config.KEY_BATCH_SHA256:
        try:
            raw = key_archive.read(Path(environ.get('AES128_KEY_ARCHIVE', '')), pin)
        except Exception:
            pass
        else:
            if (type(raw) is bytes and len(raw) == 2 * config.KEY_BYTES
                    and raw[:config.KEY_BYTES] != raw[config.KEY_BYTES:]
                    and sha256(raw).hexdigest() == pin):
                return raw[:config.KEY_BYTES], pin
    raise ValueError('invalid key archive')


def _labeler(meter: Meter, chunk_rows: int) -> tuple[Callable[[Bytes, str], Bytes], str]:
    meter.check()
    key, digest = _archived_key()
    meter.check()

    def label(plaintexts: Bytes, target: str) -> Bytes:
        labels = np.empty((len(plaintexts), config.INPUT_BITS), dtype=np.uint8)
        for start in range(0, len(plaintexts), chunk_rows):
            stop = min(start + chunk_rows, len(plaintexts))
            chunk = plaintexts[start:stop]
            meter.reserve('real_blocks', stop - start)
            try:
                from cipher_lab.ciphers.aes128 import initial_layers

                outputs = initial_layers(chunk, key)
            except Exception:
                # Provider/import faults may embed actual key bytes; no chained exception.
                pass
            else:
                if type(outputs) is not dict or outputs.keys() != {'initial_ark', 'subbytes'}:
                    raise Stopped('ORACLE_RESPONSE')
                if any(type(blocks) is not np.ndarray or blocks.dtype != np.uint8
                       or blocks.shape != (stop - start, config.BLOCK_BYTES)
                       or np.shares_memory(blocks, plaintexts) for blocks in outputs.values()):
                    raise Stopped('ORACLE_RESPONSE')
                if np.shares_memory(outputs['initial_ark'], outputs['subbytes']):
                    raise Stopped('ORACLE_RESPONSE')
                # Both public API outputs are computed; only the requested target is retained
                # and charged. Do not cache unrequested labels or pre-admit another target.
                labels[start:stop] = np.unpackbits(outputs[target], axis=1, bitorder='big')
                meter.complete('real_blocks', stop - start)
                continue
            raise Stopped('ORACLE_FAILED')
        return labels

    return label, digest


def production(meter: Meter) -> Panels:
    """Pin historical archive and ordered panels, deferring every target/split until requested.

    Successful panels are returned once, not cached here. The caller retains TRAIN
    for its e20 evaluation. Any failed admission permanently closes this provider.
    The caller alone controls DEV/TEST timing; KAT accounting is separate.
    """
    sizes = dict(config.SPLIT_ROWS)
    audits = dict(config.PLAINTEXT_SHA256)
    seed, domain, chunk_rows = config.SPLIT_SEED, config.DOMAIN, config.CHUNK_ROWS
    targets = config.TARGETS
    if (set(sizes) != {'train', 'dev', 'test'} or audits.keys() != sizes.keys()
            or any(type(n) is not int or n <= 0 for n in sizes.values())
            or type(chunk_rows) is not int or not 1 <= chunk_rows <= 65_536
            or targets != ('initial_ark', 'subbytes') or config.KEYS != (1,)):
        raise ValueError('invalid panel configuration')
    label, digest = _labeler(meter, chunk_rows)
    plaintexts: dict[str, Bytes] = {}
    attempted: set[tuple[str, str]] = set()
    failed = False
    active = Lock()

    def plaintext(split: str) -> Bytes:
        if split not in plaintexts:
            rows = sizes[split]
            points = _sample_plaintexts(1, split, rows, seed, domain)
            if (type(points) is not np.ndarray or points.dtype != np.uint8
                    or points.shape != (rows, config.BLOCK_BYTES)):
                raise ValueError('invalid plaintext blocks')
            raw = points.tobytes()
            if sha256(raw).hexdigest() != audits[split]:
                raise ValueError('historical plaintext audit mismatch')
            points = np.frombuffer(raw, dtype=np.uint8).reshape(rows, config.BLOCK_BYTES)
            word_type = f'V{config.BLOCK_BYTES}'
            words = points.view(word_type).ravel()
            if len(np.unique(words)) != rows:
                raise ValueError('plaintext collision within split')
            for prior in plaintexts.values():
                meter.check()
                if np.intersect1d(words, prior.view(word_type).ravel(), assume_unique=True).size:
                    raise ValueError('plaintext collision across splits')
            plaintexts[split] = points
        return plaintexts[split]

    def panel(target: str, split: str) -> Panel:
        nonlocal failed
        if (type(target) is not str or target not in targets
                or type(split) is not str or split not in sizes):
            raise ValueError('invalid panel request')
        if not active.acquire(blocking=False):
            raise ValueError('panel request already active')
        try:
            identity = target, split
            if identity in attempted:
                raise ValueError('label panel already requested')
            if failed:
                raise ValueError('panel admission failed on an earlier request')
            attempted.add(identity)
            failed = True
            meter.check()
            points = plaintext(split)
            meter.check()
            result = Panel(points, label(points, target))
            meter.check()
            failed = False
            return result
        finally:
            active.release()

    return Panels(panel, digest)
