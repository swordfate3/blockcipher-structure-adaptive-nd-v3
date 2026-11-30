"""Shared plaintext splits, single-use private labels and virtual training rows."""
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter, Stopped

from ..bit_structure.data import (
    BatchOracle,
    Bytes,
    Floats,
    Panel,
    Panels,
    Words,
    _draw_keys,
    _words,
)
from . import config

# Maximum accepted by simon32.encrypt_batch.
_CHUNK = 65_536


def sample_points(total: int, meter: Meter) -> Words:
    meter.check()
    points = np.random.default_rng(config.DATA_SEED).choice(
        2**32, size=total, replace=False, shuffle=True).astype(np.uint32)
    meter.check()
    return points


def make_panels(meter: Meter, draw: Callable[[int], int], encrypt: BatchOracle, *,
                sizes: tuple[int, int, int] = (config.TRAIN_LARGE, config.DEV, config.TEST),
                sample: Callable[[int, Meter], Words] = sample_points) -> Panels:
    if len(sizes) != 3 or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError('invalid split sizes')
    total = 2 * sum(sizes)
    meter.check()
    sampled = sample(total, meter)
    if not _words(sampled, total) or np.unique(sampled).size != total:
        raise ValueError('invalid or repeated plaintext')
    shared = np.frombuffer(sampled.tobytes(), dtype=np.uint32)
    parts: dict[tuple[int, str], Words] = {}
    offset = 0
    for repeat in range(2):
        for split, n in zip(('train', 'dev', 'test'), sizes, strict=True):
            part = shared[offset:offset+n]
            if not _words(part, n) or part.flags.writeable:
                raise ValueError('invalid point split')
            parts[repeat, split] = part
            offset += n
    meter.check()
    keys = _draw_keys(draw)
    attempted: set[tuple[int, str]] = set()

    def points(repeat: int, split: str) -> Words:
        if type(repeat) is not int or (repeat, split) not in parts:
            raise ValueError('invalid panel identity')
        return parts[repeat, split]

    def label(repeat: int, split: str) -> Bytes:
        rows = points(repeat, split)
        if (repeat, split) in attempted:
            raise Stopped('DOMAIN_REUSED')
        attempted.add((repeat, split))
        bits = np.empty(len(rows), dtype=np.uint8)
        for start in range(0, len(rows), _CHUNK):
            chunk = rows[start:start+_CHUNK]
            n = len(chunk)
            meter.reserve('real_blocks', n)
            try:
                result = encrypt(chunk, keys[repeat], config.ROUNDS)
            except Stopped:
                raise
            except Exception:
                raise Stopped('ORACLE_FAILED') from None
            if not _words(result, n) or np.shares_memory(shared, result):
                raise Stopped('ORACLE_RESPONSE')
            meter.complete('real_blocks', n)
            meter.check()
            bits[start:start+n] = result >> np.uint32(31)
        return np.frombuffer(bits.tobytes(), dtype=np.uint8).reshape(-1, 1)

    return Panels(points, label)


def production_panels(meter: Meter) -> Panels:
    import secrets

    from cipher_lab.ciphers import simon32

    return make_panels(meter, secrets.randbits, simon32.encrypt_batch)


class RepeatedPanel:
    def __init__(self, small: Panel, virtual_rows: int, seed: int) -> None:
        if virtual_rows <= 0:
            raise ValueError('invalid virtual length')
        self._small, self._rows, self._seed = small, virtual_rows, seed
        self._cycle = -1
        self._order: NDArray[np.intp] = np.empty(0, dtype=np.intp)

    def __len__(self) -> int:
        return self._rows

    def batch(self, at: NDArray[np.intp]) -> tuple[Floats, Bytes]:
        if at.ndim != 1 or at.dtype.kind not in 'iu' or (at < 0).any() or (at >= self._rows).any():
            raise ValueError('invalid virtual indices')
        cycles, mapped = np.divmod(at, len(self._small))
        for c in np.unique(cycles):
            cycle = int(c)
            if cycle == 0:
                continue
            if cycle != self._cycle:
                rng = np.random.default_rng([self._seed, cycle])
                self._order = rng.permutation(len(self._small)).astype(np.intp, copy=False)
                self._cycle = cycle
            mask = cycles == cycle
            mapped[mask] = self._order[mapped[mask]]
        return self._small.batch(mapped)
