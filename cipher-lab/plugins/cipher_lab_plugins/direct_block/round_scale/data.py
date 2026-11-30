"""One immutable plaintext panel with on-demand round-specific labels."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np

from cipher_lab.execution import Meter, Stopped

from ..bit_structure.data import BatchOracle, Bytes, Key, Words, _words
from . import config

_CHUNK = 65_536  # simon32.encrypt_batch admission limit


@dataclass(frozen=True, slots=True)
class RoundPanel:
    points: Callable[[str], Words]
    label: Callable[[int, str], Bytes]


def sample_points(n: int, meter: Meter, *, seed: int = config.DATA_SEED) -> Words:
    meter.check()
    points = np.random.default_rng(seed).choice(
        2**32, size=n, replace=False, shuffle=True).astype(np.uint32)
    meter.check()
    return points


def make_panel(meter: Meter, draw: Callable[[int], int], encrypt: BatchOracle, *,
               sizes: tuple[int, int, int] | None = None,
               sample: Callable[[int, Meter], Words] = sample_points) -> RoundPanel:
    if sizes is None:
        sizes = config.TRAIN, config.DEV, config.TEST
    if len(sizes) != 3 or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError('invalid split sizes')
    total = sum(sizes)
    meter.check()
    sampled = sample(total, meter)
    if not _words(sampled, total) or np.unique(sampled).size != total:
        raise ValueError('invalid or repeated plaintext')
    shared = np.frombuffer(sampled.tobytes(), dtype=np.uint32)
    train, dev, _ = sizes
    parts = {'train': shared[:train], 'dev': shared[train:train + dev],
             'test': shared[train + dev:]}
    meter.check()
    try:
        word = draw(64)
    except Stopped:
        raise
    except Exception:
        raise Stopped('RANDOM_UNAVAILABLE') from None
    if type(word) is not int or not 0 <= word < 2**64:
        raise Stopped('RANDOM_UNAVAILABLE')
    key: Key = (word & 0xffff, (word >> 16) & 0xffff, (word >> 32) & 0xffff, word >> 48)
    attempted: set[tuple[int, str]] = set()

    def points(split: str) -> Words:
        if type(split) is not str or split not in parts:
            raise ValueError('invalid split')
        return parts[split]

    def label(rounds: int, split: str) -> Bytes:
        if type(rounds) is not int or rounds not in config.ROUNDS:
            raise ValueError('invalid round')
        rows = points(split)
        identity = rounds, split
        if identity in attempted:
            raise Stopped('DOMAIN_REUSED')
        attempted.add(identity)
        bits = np.empty(len(rows), dtype=np.uint8)
        for start in range(0, len(rows), _CHUNK):
            chunk = rows[start:start + _CHUNK]
            meter.reserve('real_blocks', len(chunk))
            try:
                result = encrypt(chunk, key, rounds)
            except Stopped:
                raise
            except Exception:
                raise Stopped('ORACLE_FAILED') from None
            if not _words(result, len(chunk)) or np.shares_memory(shared, result):
                raise Stopped('ORACLE_RESPONSE')
            meter.complete('real_blocks', len(chunk))
            meter.check()
            bits[start:start + len(chunk)] = result >> np.uint32(31)
        return np.frombuffer(bits.tobytes(), dtype=np.uint8).reshape(-1, 1)

    return RoundPanel(points, label)


def production_panel(meter: Meter, *, seed: int = config.DATA_SEED) -> RoundPanel:
    import secrets

    from cipher_lab.ciphers import simon32

    return make_panel(meter, secrets.randbits, simon32.encrypt_batch,
                      sample=partial(sample_points, seed=seed))
