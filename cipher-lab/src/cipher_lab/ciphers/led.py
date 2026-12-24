"""Independent NumPy LED-128, from the public algorithm, not copied C source.

Paper: https://eprint.iacr.org/2012/600
Read-only algorithm/vector reference (2014-06-27):
https://raw.githubusercontent.com/inwpu/LED-Block-Cipher/225ab5ac85d91627f7ebcec426939edbecbc48af/Reference-LED-ePrint/led-bytes.c
Reference header: Copyright 2014, All rights reserved; AS IS, no license found.
No reference code is copied or vendored; attribution is not a license grant.
Source/verification limits: docs/provenance.json. NOT_NUMERICALLY_VERIFIED.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

_SBOX = (12, 5, 6, 11, 9, 0, 10, 13, 3, 14, 15, 8, 4, 7, 1, 2)
_MATRIX = ((4, 1, 2, 2), (8, 6, 5, 6), (11, 14, 10, 9), (2, 2, 15, 11))
_SHIFTS = (12, 8, 4, 0)
_ROW_CONSTANTS = (8, 9, 2, 3)


def _split(words: NDArray[Any]) -> NDArray[Any]:
    """Fresh MSB-first nibbles, without changing the caller's word storage."""
    cells = np.empty((words.shape[0], words.shape[1], 4), dtype=np.uint8)
    for index, shift in enumerate(_SHIFTS):
        cells[:, :, index] = (words >> shift) & 15
    return cells.reshape(words.shape[0], -1)


def _multiply(values: NDArray[Any], factor: int) -> NDArray[Any]:
    """GF(16) products with polynomial x^4+x+1 (0x13), four bit steps."""
    result = np.zeros_like(values)
    term = values.copy()
    for bit in range(4):
        if (factor >> bit) & 1:
            result ^= term
        term = ((term << 1) & 15) ^ ((term >> 3) * 3)
    return result


def _round(cells: NDArray[Any], constant: int) -> NDArray[Any]:
    """AddConstants, SubCells, left ShiftRows, then column-oriented MDS."""
    for row, value in enumerate(_ROW_CONSTANTS):
        cells[:, row, 0] ^= value
        cells[:, row, 1] ^= ((constant >> 3) & 7) if row % 2 == 0 else (constant & 7)
    substituted = np.asarray(_SBOX, dtype=np.uint8)[cells]
    shifted = np.empty_like(cells)
    for row in range(4):
        shifted[:, row, :] = np.roll(substituted[:, row, :], -row, axis=1)
    mixed = np.zeros_like(cells)
    for row, coefficients in enumerate(_MATRIX):
        for column, coefficient in enumerate(coefficients):
            mixed[:, row, :] ^= _multiply(shifted[:, column, :], coefficient)
    return mixed


def encrypt_word_rows(state: NDArray[Any], keys: NDArray[Any],
                      rounds: int) -> NDArray[Any]:
    """Fresh native uint16[N,4] from native C-contiguous state/key [N,4]/[N,8].

    N is 1..65536; independent per-row 128-bit keys, never broadcast. Word 0 is
    MSB16, split at shifts 12/8/4/0 into row-major 4x4 nibbles. The first 16 key
    nibbles are K1, the last 16 K2. No mutation or output alias of either input.

    48 rounds is standard LED-128. Index-zero prefixes 1..47 are a local convention:
    initial K1, then actual rounds 1..r; key XOR only at completed four-round
    steps, alternately K2/K1. No extra end key at a partial step. RC starts at
    zero, advances before each round (first RC=1), and is local to this call.
    """
    if type(rounds) is not int or not 1 <= rounds <= 48:
        raise ValueError('rounds must be an int in 1..48')
    if (not isinstance(state, np.ndarray) or not isinstance(keys, np.ndarray)
            or state.dtype != np.dtype('uint16') or keys.dtype != np.dtype('uint16')
            or not state.dtype.isnative or not keys.dtype.isnative
            or state.ndim != 2 or keys.ndim != 2
            or not state.flags.c_contiguous or not keys.flags.c_contiguous
            or not 1 <= state.shape[0] <= 65536
            or state.shape[1] != 4 or keys.shape != (state.shape[0], 8)):
        raise ValueError('state and keys must be native uint16 C-contiguous word rows')
    count = state.shape[0]
    cells = _split(state).reshape(count, 4, 4)
    key_cells = _split(keys).reshape(count, 2, 4, 4)
    cells ^= key_cells[:, 0]
    constant = 0
    for actual_round in range(1, rounds + 1):
        constant = ((constant << 1) & 63) | (((constant >> 5) ^ (constant >> 4) ^ 1) & 1)
        cells = _round(cells, constant)
        if actual_round % 4 == 0:
            cells ^= key_cells[:, (actual_round // 4) % 2]
    output = np.zeros((count, 4), dtype=np.uint16)
    for column, shift in enumerate(_SHIFTS):
        output |= cells[:, :, column].astype(np.uint16) << shift
    return output
