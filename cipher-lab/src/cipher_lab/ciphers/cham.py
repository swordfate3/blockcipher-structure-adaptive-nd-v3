"""Original CHAM-64/128 (80 rounds): independent NumPy, no C++ import/copy.

Reference: Crypto++ cham.cpp, public domain, by Jeffrey Walton.
https://raw.githubusercontent.com/weidai11/cryptopp/CRYPTOPP_8_9_0/cham.cpp
The Crypto++ distribution compilation is Boost Software License 1.0:
https://raw.githubusercontent.com/weidai11/cryptopp/CRYPTOPP_8_9_0/License.txt
Ported from d1b9a3a1907302814aefe6430bc4a2ea861d2616,
path cipher-lab/src/cipher_lab/ciphers/cham.py (blob d0c28dbc3ba9d04e4e2f86963d35a92e50d1af24).
See cipher-lab/docs/provenance.json at that commit for pinned reference bytes.
The original 80-round variant and per-row API use the same schedule and rounds
as the packed fixed-key path.
"""
from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray


def _rol(value: NDArray[np.uint16], count: int) -> NDArray[np.uint16]:
    count %= 16
    return cast(NDArray[np.uint16], (value << count) | (value >> ((16 - count) % 16)))


def encrypt_word_rows(state: NDArray[Any], keys: NDArray[Any],
                      rounds: int) -> NDArray[Any]:
    """Independent native uint16 four-word rows and eight-word keys; fresh output.

    Original 80-round variant, prefix starts at index zero (alpha1/beta8).
    Numeric word order only; no data serialization, sampling or key output.
    """
    if type(rounds) is not int or not 1 <= rounds <= 80:
        raise ValueError('rounds must be in 1..80')
    if (not isinstance(state, np.ndarray) or not isinstance(keys, np.ndarray)
            or state.dtype != np.dtype('uint16') or keys.dtype != np.dtype('uint16')
            or not state.dtype.isnative or not keys.dtype.isnative
            or not state.flags.c_contiguous or not keys.flags.c_contiguous
            or state.ndim != 2 or keys.ndim != 2
            or not 1 <= state.shape[0] <= 65536
            or state.shape[1] != 4 or keys.shape != (state.shape[0], 8)):
        raise ValueError('state and keys must be native unsigned C-contiguous word rows')
    return _crypt_word_rows(state, _schedule(keys), 0, rounds)


def _schedule(keys: NDArray[np.uint16]) -> NDArray[np.uint16]:
    rk = np.empty((keys.shape[0], 16), dtype=np.uint16)
    for j in range(8):
        value = keys[:, j]
        common = value ^ _rol(value, 1)
        rk[:, j] = common ^ _rol(value, 8)
        rk[:, (j + 8) ^ 1] = common ^ _rol(value, 11)
    return rk


def _crypt_word_rows(state: NDArray[np.uint16], rk: NDArray[np.uint16],
                     start: int, stop: int) -> NDArray[np.uint16]:
    output = state.copy()
    for index in range(start, stop):
        alpha, beta = (1, 8) if index % 2 == 0 else (8, 1)
        tail = _rol((output[:, 0] ^ np.uint16(index))
                    + (_rol(output[:, 1], alpha) ^ rk[:, index % 16]), beta)
        output[:, :3] = output[:, 1:].copy()
        output[:, 3] = tail
    return output


def _crypt_batch(points: NDArray[np.uint64], key_words: tuple[int, ...],
                 start: int, stop: int) -> NDArray[np.uint64]:
    """Apply [start, stop), broadcasting one schedule across the word rows."""
    shifts = np.array([48, 32, 16, 0], dtype=np.uint64)
    state = (points[:, None] >> shifts).astype(np.uint16)
    keys = np.array([key_words], dtype=np.uint16)
    output = _crypt_word_rows(state, _schedule(keys), start, stop)
    packed = np.zeros_like(points)
    for index in range(4):
        packed = (packed << np.uint64(16)) | output[:, index].astype(np.uint64)
    return packed
