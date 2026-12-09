"""SPECK64/128 block arithmetic from Implementation Guide 1.1, §§5 and 15."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
    import numpy as np

    x = (points >> np.uint64(32)).astype(np.uint32)
    y = points.astype(np.uint32)
    for key in _schedule(key_words, stop)[start:stop]:
        x = (((x >> np.uint32(8)) | (x << np.uint32(24))) + y) ^ np.uint32(key)
        y = ((y << np.uint32(3)) | (y >> np.uint32(29))) ^ x
    return (x.astype(np.uint64) << np.uint64(32)) | y.astype(np.uint64)
