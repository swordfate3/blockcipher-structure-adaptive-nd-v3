"""Synthetic-only inputs for the filtered-arm tests."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.speck_r1_pair import config
from cipher_lab_plugins.direct_block.speck_r1_pair import data as base
from plugin_isolation import forbidden
from simeck_r3_predicted_pair_fakes import DEADLINE, NOW

from cipher_lab.ciphers import prefix64, speck64, suffix64
from cipher_lab.execution import Clocks, Meter

ROWS = {'train': 10, 'dev': 6, 'test': 8}
MISSED = {'k01': (0, 5, 8), 'k02': (0, 1, 2, 5, 6, 8, 9)}
KEPT = {key: ROWS['train'] - len(indices) for key, indices in MISSED.items()}


def tiny_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict(ROWS))
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 4)
    monkeypatch.setattr(config, 'CHUNK_ROWS', 7)
    monkeypatch.setattr(config, 'CAPS', config.count_caps())


def clocks() -> Clocks:
    return Clocks(lambda: 0., lambda: 0., lambda: NOW)


def meter() -> Meter:
    from cipher_lab.config import Policy

    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, DEADLINE.isoformat(),
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES,
                    **config.count_caps())
    return Meter(policy, clocks(), lambda: 1)


def artificial_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / 'fixture-archive'
    directory.mkdir(mode=0o700)
    archive = directory / 'keys.bin'
    raw = bytes(range(80))
    archive.write_bytes(raw)
    archive.chmod(0o600)
    monkeypatch.setattr(config, 'KEY_ARCHIVE_SHA256', sha256(raw).hexdigest())
    monkeypatch.setenv(config.KEY_ARCHIVE_ENV, str(archive))
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, sha256(raw).hexdigest())
    monkeypatch.delenv(config.MODEL_ARCHIVE_ENV, raising=False)
    for name in ('_anchor', '_prefix', '_resume'):
        monkeypatch.setattr(base, name, forbidden)
    monkeypatch.setattr(suffix64, 'verify_public', forbidden)
    monkeypatch.setattr(suffix64, 'continue_blocks', forbidden)
    monkeypatch.setattr(speck64, '_crypt_batch', forbidden)
    monkeypatch.setattr(prefix64, 'encrypt', forbidden)


def resume(points: base.Words, key: bytes, end_round: int) -> base.Words:
    assert len(key) == 16 and end_round in (8,)
    return points ^ np.uint64(end_round)


def seams() -> base._Seams:
    return base._Seams(base.read_key, lambda points, key: points.copy(), forbidden, resume)


def sample(split: str) -> tuple[base.Words, base.Words, base.Labels]:
    return base._sample(split, config.SPLIT_ROWS[split], config.SPLIT_SEED, config.DOMAIN)


def predictor(key_id: str) -> base.Predict:
    # Positions and flipped bit indices are fixed independently of the labels.
    train = sample('train')[0][list(MISSED[key_id])]
    all_train = sample('train')[0]
    bad_msb, bad_lsb = train[::2], train[1::2]

    def predict(inputs: base.Floats) -> base.Floats:
        points = base._unpack(inputs)
        logits = (inputs - 1.).astype(np.float32)  # positive bits deliberately tie at zero
        for bad_words, bit in ((bad_msb, 0), (bad_lsb, 63)):
            rows = np.isin(points, bad_words)
            logits[rows, bit] = -1. - logits[rows, bit]
        # Never request future split samples, even in the fake predictor.
        other = np.flatnonzero(~np.isin(points, all_train))
        for row, bit in zip(other[:2], (0, 63), strict=False):
            logits[row, bit] = -1. - logits[row, bit]
        return logits

    return predict
