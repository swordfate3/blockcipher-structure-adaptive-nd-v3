"""LEA-128/128: independent NumPy arithmetic, not imported/copied C++ code.

Reference: Crypto++ lea.cpp, public domain, by Jeffrey Walton;
additional upstream contributor credits remain with the pinned reference.
https://raw.githubusercontent.com/weidai11/cryptopp/CRYPTOPP_8_9_0/lea.cpp
The Crypto++ distribution compilation is Boost Software License 1.0:
https://raw.githubusercontent.com/weidai11/cryptopp/CRYPTOPP_8_9_0/License.txt
Pinned reference bytes/license and unexecuted validation: docs/provenance.json.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

_DELTA = (0xc3efe9db, 0x44626b02, 0x79e27c8a, 0x78df30ec)


def _rol(value: NDArray[Any], count: int) -> NDArray[Any]:
    count %= 32
    return (value << count) | (value >> ((32 - count) % 32))


def _ror(value: NDArray[Any], count: int) -> NDArray[Any]:
    return _rol(value, -count)


def encrypt_word_rows(state: NDArray[Any], keys: NDArray[Any],
                      rounds: int) -> NDArray[Any]:
    """Encrypt 1..65536 native uint32 four-word rows with independent row keys.

    Prefix rounds start at index zero; 24 is full LEA-128. Arithmetic word order
    only: the public Crypto++ byte KAT uses little-endian words, not the future
    data owner's canonical big-endian byte encoding. Never mutate/alias inputs.
    """
    if type(rounds) is not int or not 1 <= rounds <= 24:
        raise ValueError('rounds must be in 1..24')
    if (not isinstance(state, np.ndarray) or not isinstance(keys, np.ndarray)
            or state.dtype != np.dtype('uint32') or keys.dtype != np.dtype('uint32')
            or not state.dtype.isnative or not keys.dtype.isnative
            or not state.flags.c_contiguous or not keys.flags.c_contiguous
            or state.ndim != 2 or keys.ndim != 2
            or not 1 <= state.shape[0] <= 65536
            or state.shape[1] != 4 or keys.shape != (state.shape[0], 4)):
        raise ValueError('state and keys must be native unsigned C-contiguous word rows')
    output = state.copy()
    t = keys.copy()
    for index in range(rounds):
        delta = _DELTA[index % 4]
        for j, shift in enumerate((1, 3, 6, 11)):
            count = (index + j) % 32
            constant = ((delta << count) | (delta >> ((32 - count) % 32))) & 0xffffffff
            t[:, j] = _rol(t[:, j] + np.uint32(constant), shift)
        x0, x1, x2, x3 = (output[:, j].copy() for j in range(4))
        output[:, 0] = _rol((x0 ^ t[:, 0]) + (x1 ^ t[:, 1]), 9)
        output[:, 1] = _ror((x1 ^ t[:, 2]) + (x2 ^ t[:, 1]), 5)
        output[:, 2] = _ror((x2 ^ t[:, 3]) + (x3 ^ t[:, 1]), 3)
        output[:, 3] = x0
    return output
