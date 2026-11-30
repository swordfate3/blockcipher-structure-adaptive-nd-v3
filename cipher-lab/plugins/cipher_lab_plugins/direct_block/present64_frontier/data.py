"""Immutable representation of supplied plaintext words and supplied bit labels."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from random import SystemRandom

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter

Bytes = NDArray[np.uint8]
Words = NDArray[np.uint64]
Key = tuple[int, int, int]
Encrypt = Callable[[Words, Key, tuple[int, ...]], Words]


def _binary(words: Words) -> Bytes:
    octets = words.astype('>u8', copy=False).tobytes()
    return np.unpackbits(np.frombuffer(octets, dtype=np.uint8).reshape(-1, 8), axis=1)


@dataclass(frozen=True, slots=True, init=False)
class Panel:
    _points: bytes
    _labels: bytes

    def __init__(self, points: NDArray[np.uint64], labels: NDArray[np.uint8]) -> None:
        if points.dtype != np.uint64 or points.ndim != 1:
            raise ValueError('expected one-dimensional uint64 words')
        if labels.dtype != np.uint8 or labels.shape != (points.size, 64) or np.any(labels > 1):
            raise ValueError('expected 64 binary uint8 columns')
        object.__setattr__(self, '_points', points.astype('>u8', copy=False).tobytes())
        object.__setattr__(self, '_labels', labels.tobytes())

    def __len__(self) -> int:
        return len(self._points) // 8

    @property
    def labels(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 64)

    def batch(self, indices: NDArray[np.intp]) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in 'iu':
            raise ValueError('expected a vector of row indices')
        octets = np.frombuffer(self._points, dtype=np.uint8).reshape(-1, 8)[indices]
        bits = np.unpackbits(octets, axis=1, bitorder='big')
        return bits.astype(np.float32), self.labels[indices]

    def digest(self) -> str:
        digest = hashlib.sha256(self._points)
        digest.update(self._labels)
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class Panels:
    panel: Callable[[int, int, str], Panel]


def _sample(count: int, meter: Meter) -> Words:
    draw = SystemRandom().getrandbits
    points = np.empty(count, dtype=np.uint64)
    seen: set[int] = set()
    i = 0
    # All accepted words are uniform without replacement. Finite cap on attempts.
    for _ in range(count + 1024):
        if i % 4096 == 0:
            meter.check()
        word = draw(64)
        if word in seen:
            continue
        seen.add(word)
        points[i] = word
        i += 1
        if i == count:
            meter.check()
            return points
    raise ValueError('plaintext draw ceiling')


def make_panels(meter: Meter, *, draw: Callable[[int], int], encrypt: Encrypt,
                sample: Callable[[int, Meter], Words], sizes: tuple[int, int, int],
                rounds: tuple[int, ...]) -> Panels:
    train, dev, test = sizes
    roles = [('train', 0, train), ('dev', 0, dev)]
    roles.extend(('test', depth, test) for depth in rounds)
    count = 2 * sum(rows for _, _, rows in roles)
    meter.check()
    sampled = sample(count, meter)
    if sampled.dtype != np.uint64 or sampled.shape != (count,) or len(np.unique(sampled)) != count:
        raise ValueError('plaintext splits require distinct uint64 words')
    owned = np.frombuffer(sampled.tobytes(), dtype=np.uint64)
    parts: dict[tuple[int, str, int], Words] = {}
    offset = 0
    for repeat in range(2):
        for split, depth, rows in roles:
            parts[repeat, split, depth] = owned[offset:offset + rows]
            offset += rows
    keys: list[Key] = []
    for _ in range(2):
        value = draw(80)
        if type(value) is not int or not 0 <= value < 2**80:
            raise ValueError('invalid synthetic key draw')
        keys.append((value & 0xffffffff, (value >> 32) & 0xffffffff, value >> 64))
    if keys[0] == keys[1]:
        raise ValueError('synthetic key collision')
    meter.check()
    attempted: set[tuple[int, int, str]] = set()

    def label(depth: int, repeat: int, split: str) -> Panel:
        if (type(depth) is not int or depth not in rounds or type(repeat) is not int
                or repeat not in (0, 1) or split not in ('train', 'dev', 'test')):
            raise ValueError('invalid label panel')
        identity = depth, repeat, split
        if identity in attempted:
            raise ValueError('label panel already requested')
        attempted.add(identity)
        points = parts[repeat, split, depth if split == 'test' else 0]
        meter.reserve('real_blocks', len(points))
        result = encrypt(points, keys[repeat], (depth,))
        if (type(result) is not np.ndarray or result.dtype != np.uint64
                or result.shape != (len(points), 1) or not result.flags.c_contiguous
                or np.shares_memory(result, points)):
            raise ValueError('invalid label block response')
        meter.complete('real_blocks', len(points))
        panel = Panel(points, _binary(result[:, 0]))
        meter.check()
        return panel

    return Panels(label)


def production_panels(meter: Meter) -> Panels:
    from cipher_lab.ciphers.present_prefix import encrypt_prefixes

    from . import config

    return make_panels(meter, draw=SystemRandom().getrandbits, encrypt=encrypt_prefixes,
                       sample=_sample, sizes=(config.TRAIN, config.DEV, config.TEST),
                       rounds=config.ROUNDS)


def gate(meter: Meter) -> None:
    from cipher_lab.ciphers import present, present_prefix

    from ...innovation1.prefix_bridge import kat

    # The shared gate covers the official vector and the existing 2–7 comparisons.
    kat.production(meter)
    point = 0x0123456789ABCDEF
    key = (0x06070809, 0x02030405, 0x0001)
    supplied = np.array([point], dtype=np.uint64)
    meter.reserve('real_blocks', 1)
    expected, = present.encrypt_many((point,), key, 1)
    meter.complete('real_blocks', 1)
    meter.reserve('real_blocks', 1)
    result = present_prefix.encrypt_prefixes(supplied, key, (1,))
    if (not 0 <= expected < 2**64 or result.shape != (1, 1) or result.dtype != np.uint64
            or np.shares_memory(supplied, result) or int(supplied[0]) != point
            or int(result[0, 0]) != expected):
        raise ValueError('public one-round PRESENT gate')
    meter.complete('real_blocks', 1)
    meter.check()
