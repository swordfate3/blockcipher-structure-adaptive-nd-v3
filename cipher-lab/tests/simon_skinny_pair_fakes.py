"""Artificial-only fixtures for the SIMON/SKINNY predicted-pair plugin.

No real key archive, predictor weight, cipher, KAT or GPU device is touched.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.simon_skinny_pair import config
from cipher_lab_plugins.direct_block.simon_skinny_pair import data as base
from plugin_isolation import forbidden

from cipher_lab.ciphers import prefix64, simon, skinny, suffix64
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

NOW = datetime(2026, 12, 19, tzinfo=UTC)
DEADLINE = NOW + timedelta(hours=1)
ROWS = {'train': 10, 'dev': 6, 'test': 8}
MISSED = {
    'simon-r12-k01': (0, 5, 8),
    'simon-r12-k02': (0, 1, 2, 5, 6, 8, 9),
    'skinny-r7-k01': (0, 3, 8),
    'skinny-r7-k02': (0, 1, 2, 5, 8, 9),
}
KEPT = {cell: ROWS['train'] - len(indices) for cell, indices in MISSED.items()}


def tiny_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict(ROWS))
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 4)
    monkeypatch.setattr(config, 'CHUNK_ROWS', 7)
    monkeypatch.setattr(config, 'CAPS', config.count_caps())


def clocks() -> Clocks:
    return Clocks(lambda: 0., lambda: 0., lambda: NOW)


def policy() -> Policy:
    return Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, DEADLINE.isoformat(),
                  rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES,
                  **config.count_caps())


def meter() -> Meter:
    return Meter(policy(), clocks(), lambda: 1)


def artificial_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / 'fixture-archive'
    directory.mkdir(mode=0o700)
    archive = directory / 'keys.bin'
    raw = bytes(range(80))
    archive.write_bytes(raw)
    archive.chmod(0o600)
    digest = sha256(raw).hexdigest()
    monkeypatch.setattr(config, 'KEY_ARCHIVE_SHA256', digest)
    monkeypatch.setenv(config.KEY_ARCHIVE_ENV, str(archive))
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, digest)
    monkeypatch.delenv(config.SIMON_MODEL_ARCHIVE_ENV, raising=False)
    monkeypatch.delenv(config.SKINNY_MODEL_ARCHIVE_ENV, raising=False)
    for name in ('_anchor', '_prefix', '_resume', '_batch'):
        monkeypatch.setattr(base, name, forbidden)
    monkeypatch.setattr(prefix64, 'encrypt', forbidden)
    monkeypatch.setattr(simon, '_crypt_batch', forbidden)
    monkeypatch.setattr(skinny, '_crypt_batch', forbidden)
    monkeypatch.setattr(suffix64, 'continue_blocks', forbidden)


def resume(cipher: str, states: base.Words, key: bytes, endpoint: int) -> base.Words:
    spec = config.CIPHER_SPECS[cipher]
    assert len(key) == spec['key_bytes'] and endpoint == spec['endpoint_round']
    return states ^ np.uint64(endpoint)


def seams() -> base._Seams:
    return base._Seams(
        read_key=base.read_key,
        anchor=lambda cipher, points, key: points.copy(),
        prefix=forbidden,
        resume=resume,
    )


def sample(cipher: str, split: str) -> tuple[base.Words, base.Words, base.Labels]:
    return base._sample(cipher, split, config.SPLIT_ROWS[split], config.SPLIT_SEED,
                        f'{config.DOMAIN}/{cipher}')


def predictor(cell: str) -> base.Predict:
    cipher = config.CELL_SPECS[cell]['cipher']
    train = sample(cipher, 'train')[0]
    all_train = sample(cipher, 'train')[0]
    missed = train[list(MISSED[cell])]
    half = len(missed) // 2 + len(missed) % 2
    bad_msb, bad_lsb = missed[:half], missed[half:]

    def predict(inputs: base.Floats) -> base.Floats:
        points = base._unpack(inputs)
        logits = (inputs - 1.).astype(np.float32)  # positive bits deliberately tie at zero
        for bad_words, bit in ((bad_msb, 0), (bad_lsb, 63)):
            rows = np.isin(points, bad_words)
            logits[rows, bit] = -1. - logits[rows, bit]
        other = np.flatnonzero(~np.isin(points, all_train))
        for row, bit in zip(other[:2], (0, 63), strict=False):
            logits[row, bit] = -1. - logits[row, bit]
        return logits

    return predict
