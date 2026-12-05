"""Original CHAM-64/128 (80 rounds): independent NumPy, no C++ import/copy.

Reference: Crypto++ cham.cpp, public domain, by Jeffrey Walton.
https://raw.githubusercontent.com/weidai11/cryptopp/CRYPTOPP_8_9_0/cham.cpp
The Crypto++ distribution compilation is Boost Software License 1.0:
https://raw.githubusercontent.com/weidai11/cryptopp/CRYPTOPP_8_9_0/License.txt
Pinned reference bytes/license and unexecuted validation: docs/provenance.json.
This is NOT revised CHAM-64/128 with 88 full rounds.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def _rol(value: NDArray[Any], count: int) -> NDArray[Any]:
    count %= 16
    return (value << count) | (value >> ((16 - count) % 16))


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
    rk = np.empty((state.shape[0], 16), dtype=np.uint16)
    for j in range(8):
        value = keys[:, j]
        common = value ^ _rol(value, 1)
        rk[:, j] = common ^ _rol(value, 8)
        rk[:, (j + 8) ^ 1] = common ^ _rol(value, 11)
    output = state.copy()
    for index in range(rounds):
        alpha, beta = (1, 8) if index % 2 == 0 else (8, 1)
        tail = _rol((output[:, 0] ^ np.uint16(index))
                    + (_rol(output[:, 1], alpha) ^ rk[:, index % 16]), beta)
        output[:, :3] = output[:, 1:].copy()
        output[:, 3] = tail
    return output
