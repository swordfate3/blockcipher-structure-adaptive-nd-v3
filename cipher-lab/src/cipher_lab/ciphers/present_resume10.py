"""Continue K4-whitened PRESENT-80 states to K11-whitened round ten."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cipher_lab.ciphers.present_prefix import _p_layer_table, _round_keys


def resume_r3_to_r10(states: NDArray[np.uint64],
                     key_words: tuple[int, int, int]) -> NDArray[np.uint64]:
    """Apply rounds four through ten to a bounded vector of whitened R3 states."""
    if (type(states) is not np.ndarray or states.dtype != np.dtype(np.uint64)
            or states.ndim != 1 or not states.flags.c_contiguous
            or not 1 <= len(states) <= 65_536):
        raise ValueError('states must be 1..65536 native contiguous uint64 blocks')
    if (type(key_words) is not tuple or len(key_words) != 3
            or any(type(word) is not int or not 0 <= word < 1 << 32 for word in key_words)
            or key_words[2] >= 1 << 16):
        raise ValueError('key_words must be low-first uint32/uint32/uint16')

    keys = _round_keys(key_words, 10)
    table = _p_layer_table()
    state = states.copy()
    byte = np.empty_like(state)
    permuted = np.empty_like(state)
    # The input already includes K4. Add each next key after S/P so the
    # last addition is K11 and each loop starts with its round key applied.
    for round_number in range(4, 11):
        permuted.fill(0)
        for j in range(8):
            np.right_shift(state, np.uint64(8 * j), out=byte)
            byte &= np.uint64(255)
            permuted |= table[byte] << np.uint64(2 * j)
        permuted ^= keys[round_number]
        state, permuted = permuted, state
    return state
