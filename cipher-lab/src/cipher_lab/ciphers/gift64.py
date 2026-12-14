"""GIFT-64/128, NumPy implementation of the public 28-round design.

Specification: https://eprint.iacr.org/2017/622.pdf
Project and official vector links: https://giftcipher.github.io/gift/
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

# PBOX[source] = destination, bit zero is the LSB of the last word.
PBOX = (
     0, 17, 34, 51, 48,  1, 18, 35, 32, 49,  2, 19, 16, 33, 50,  3,
     4, 21, 38, 55, 52,  5, 22, 39, 36, 53,  6, 23, 20, 37, 54,  7,
     8, 25, 42, 59, 56,  9, 26, 43, 40, 57, 10, 27, 24, 41, 58, 11,
    12, 29, 46, 63, 60, 13, 30, 47, 44, 61, 14, 31, 28, 45, 62, 15,
)
_SBOX = (1, 10, 4, 12, 6, 15, 3, 9, 2, 13, 11, 7, 5, 0, 8, 14)


def _validate(state: NDArray[Any], keys: NDArray[Any], rounds: int) -> None:
    if type(rounds) is not int or not 1 <= rounds <= 28:
        raise ValueError('rounds must be an int in 1..28')
    if (not isinstance(state, np.ndarray) or not isinstance(keys, np.ndarray)
            or state.dtype != np.dtype('uint16') or keys.dtype != np.dtype('uint16')
            or state.ndim != 2 or keys.ndim != 2
            or not state.flags.c_contiguous or not keys.flags.c_contiguous
            or not 1 <= state.shape[0] <= 65536
            or state.shape[1] != 4 or keys.shape != (state.shape[0], 8)):
        raise ValueError('state and keys must be native uint16 C-contiguous word rows')


def encrypt_word_rows(state: NDArray[Any], keys: NDArray[Any],
                      rounds: int) -> NDArray[Any]:
    """Return fresh native uint16[N,4] after the first 1..28 complete rounds.

    Inputs are C-contiguous native uint16[N,4] and uint16[N,8], MSB word
    first, 1 <= N <= 65536. One key per row, no broadcasting or mutation.
    """
    _validate(state, keys, rounds)
    cells = np.empty((16, len(state)), dtype=np.uint8)
    for i in range(16):
        cells[i] = (state[:, 3 - i // 4] >> (4 * (i % 4))) & 15

    # Each bit keeps its lane within a nibble. Gather the 16 source cells
    # for each lane in destination order, with the batch axis contiguous.
    sources = np.argsort(np.asarray(PBOX)).reshape(16, 4).T // 4
    sbox = np.asarray(_SBOX, dtype=np.uint8)
    shifts = np.arange(16, dtype=np.uint16)[:, None]
    words = list(keys.T.copy())  # k7, ..., k0
    rc = 0
    for _ in range(rounds):
        substituted = sbox[cells]
        cells.fill(0)
        for lane, indices in enumerate(sources):
            cells |= substituted[indices] & (1 << lane)

        u, v = words[-2:]
        cells ^= ((v >> shifts) & 1).astype(np.uint8)
        cells ^= (((u >> shifts) & 1) << 1).astype(np.uint8)
        rc = ((rc << 1) & 63) | ((1 ^ (rc >> 5) ^ (rc >> 4)) & 1)
        for bit in range(6):
            cells[bit] ^= ((rc >> bit) & 1) << 3
        cells[15] ^= 8
        words = [(u >> 2) | (u << 14), (v >> 12) | (v << 4), *words[:-2]]

    output = np.zeros_like(state)
    for i, cell in enumerate(cells):
        output[:, 3 - i // 4] |= cell.astype(np.uint16) << (4 * (i % 4))
    return output
