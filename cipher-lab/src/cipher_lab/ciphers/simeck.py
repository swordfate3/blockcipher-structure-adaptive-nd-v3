"""SIMECK64/128 with high-left/low-right uint32 state words.

Four key words are uint32, least-significant first. See docs/provenance.json.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_MASK = 0xFFFFFFFF
_Z1 = "111111000001000011000101001111010001110010010110111011001101010"


def _rol(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (32 - shift))) & _MASK


def _schedule(key_words: tuple[int, ...], rounds: int) -> list[int]:
    words = list(key_words)
    schedule = [words[0]]
    for index in range(rounds - 1):
        feedback = (_rol(words[1], 5) & words[1]) ^ _rol(words[1], 1)
        next_word = words[0] ^ feedback ^ (_MASK ^ 3) ^ int(_Z1[index % 63])
        words = [words[1], words[2], words[3], next_word & _MASK]
        schedule.append(words[0])
    return schedule


def encrypt_many(points: tuple[int, ...], key_words: tuple[int, ...],
                 rounds: int) -> tuple[int, ...]:
    """1..65536 blocks, 1..44 rounds. Production execution requires authorization."""
    if type(rounds) is not int or not 1 <= rounds <= 44:
        raise ValueError("rounds must be in 1..44")
    if (type(key_words) is not tuple or len(key_words) != 4
            or any(type(word) is not int or not 0 <= word <= _MASK for word in key_words)):
        raise ValueError("key_words must be four uint32 words")
    if (type(points) is not tuple or not 1 <= len(points) <= 65536
            or any(type(point) is not int or not 0 <= point < (1 << 64) for point in points)):
        raise ValueError("points must contain 1..65536 uint64 blocks")
    schedule = _schedule(key_words, rounds)
    result: list[int] = []
    for point in points:
        left, right = point >> 32, point & _MASK
        for key in schedule:
            feedback = (_rol(left, 5) & left) ^ _rol(left, 1)
            left, right = (right ^ feedback ^ key) & _MASK, left
        result.append((left << 32) | right)
    return tuple(result)


def _crypt_batch(points: NDArray[np.uint64], key_words: tuple[int, ...],
                 start: int, stop: int) -> NDArray[np.uint64]:
    """Apply [start, stop) to packed state words with a shared schedule."""
    import numpy as np

    left = (points >> np.uint64(32)).astype(np.uint32)
    right = points.astype(np.uint32)
    for key in _schedule(key_words, stop)[start:stop]:
        rotated1 = (left << np.uint32(1)) | (left >> np.uint32(31))
        rotated5 = (left << np.uint32(5)) | (left >> np.uint32(27))
        left, right = right ^ (rotated5 & left) ^ rotated1 ^ np.uint32(key), left
    return (left.astype(np.uint64) << np.uint64(32)) | right.astype(np.uint64)
