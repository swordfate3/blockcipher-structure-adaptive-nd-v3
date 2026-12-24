"""SPECK64/128 block arithmetic from Implementation Guide 1.1, §§5 and 15."""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

_MASK = (1 << 32) - 1


def _round(x: int, y: int, key: int) -> tuple[int, int]:
    x = (((x >> 8 | x << 24) + y) & _MASK) ^ key
    return x, ((y << 3 | y >> 29) & _MASK) ^ x


def _schedule(key_words: tuple[int, ...], rounds: int) -> list[int]:
    schedule = [key_words[0]]
    left = list(key_words[1:])
    for index in range(rounds - 1):
        word, key = _round(left[index % 3], schedule[-1], index)
        left[index % 3] = word
        schedule.append(key)
    return schedule


def encrypt_many(points: tuple[int, ...], key_words: tuple[int, ...],
                 rounds: int) -> tuple[int, ...]:
    """Encrypt 1..65536 high-X/low-Y uint64 blocks with four low-first uint32s."""
    if type(rounds) is not int or not 1 <= rounds <= 27:
        raise ValueError('rounds must be in 1..27')
    if (type(key_words) is not tuple or len(key_words) != 4
            or any(type(word) is not int or not 0 <= word <= _MASK for word in key_words)):
        raise ValueError('key_words must be four uint32 words')
    if (type(points) is not tuple or not 1 <= len(points) <= 65536
            or any(type(point) is not int or not 0 <= point < 1 << 64 for point in points)):
        raise ValueError('points must contain 1..65536 uint64 blocks')
    schedule = _schedule(key_words, rounds)
    result = []
    for point in points:
        x, y = point >> 32, point & _MASK
        for key in schedule:
            x, y = _round(x, y, key)
        result.append(x << 32 | y)
    return tuple(result)


def _crypt_batch(points: NDArray[np.uint64], key_words: tuple[int, ...],
                 start: int, stop: int) -> NDArray[np.uint64]:
    """Apply [start, stop) to high-X/low-Y words under a fixed key."""
    x = (points >> np.uint64(32)).astype(np.uint32)
    y = points.astype(np.uint32)
    for key in _schedule(key_words, stop)[start:stop]:
        x = (((x >> np.uint32(8)) | (x << np.uint32(24))) + y) ^ np.uint32(key)
        y = ((y << np.uint32(3)) | (y >> np.uint32(29))) ^ x
    return (x.astype(np.uint64) << np.uint64(32)) | y.astype(np.uint64)


def _rol(value: NDArray[Any], count: int) -> NDArray[Any]:
    count %= 32
    return (value << count) | (value >> ((32 - count) % 32))


def _ror(value: NDArray[Any], count: int) -> NDArray[Any]:
    return _rol(value, -count)


def encrypt_word_rows(state: NDArray[Any], keys: NDArray[Any],
                      rounds: int) -> NDArray[Any]:
    """Independent uint32 rows (X,Y), each with four low-first key words.

    Implementation Guide 1.1 §§5/15, as for encrypt_many above. Only arithmetic;
    no packing, sampling, labels, traces or key/schedule output. Fresh output.
    """
    if type(rounds) is not int or not 1 <= rounds <= 27:
        raise ValueError('rounds must be in 1..27')
    if (not isinstance(state, np.ndarray) or not isinstance(keys, np.ndarray)
            or state.dtype != np.dtype('uint32') or keys.dtype != np.dtype('uint32')
            or not state.dtype.isnative or not keys.dtype.isnative
            or not state.flags.c_contiguous or not keys.flags.c_contiguous
            or state.ndim != 2 or keys.ndim != 2
            or not 1 <= state.shape[0] <= 65536
            or state.shape[1] != 2 or keys.shape != (state.shape[0], 4)):
        raise ValueError('state and keys must be native unsigned C-contiguous word rows')
    output = state.copy()
    key = keys[:, 0].copy()
    left = keys[:, 1:].copy()
    for index in range(rounds):
        x = (_ror(output[:, 0], 8) + output[:, 1]) ^ key
        y = _rol(output[:, 1], 3) ^ x
        output[:, 0], output[:, 1] = x, y
        if index + 1 < rounds:
            slot = index % 3
            word = (_ror(left[:, slot], 8) + key) ^ np.uint32(index)
            key = _rol(key, 3) ^ word
            left[:, slot] = word
    return output
