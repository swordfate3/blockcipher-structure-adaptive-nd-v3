"""Continue whitened PRESENT-80 three-round batches through whitened round seven."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cipher_lab.ciphers.present_prefix import _p_layer_table, _round_keys


def resume_r3_to_r7(states: NDArray[np.uint64],
                    key_words: tuple[int, int, int]) -> NDArray[np.uint64]:
    """Return fresh whitened seven-round outputs for whitened three-round states.

    ``states`` holds the K4-whitened result of three rounds. The input is not
    modified; rounds four through seven continue in the original order and the
    result includes the K8 final whitening.
    """
    if (type(states) is not np.ndarray or states.dtype != np.dtype(np.uint64)
            or states.ndim != 1 or not states.flags.c_contiguous
            or not 1 <= len(states) <= 65536):
        raise ValueError('states must be 1..65536 native contiguous uint64 blocks')
    if (type(key_words) is not tuple or len(key_words) != 3
            or any(type(word) is not int or not 0 <= word < 1 << 32 for word in key_words)
            or key_words[2] >= 1 << 16):
        raise ValueError('key_words must be low-first uint32/uint32/uint16')

    keys = _round_keys(key_words, 7)
    table = _p_layer_table()
    state = states.copy()
    # Cancel the K4 whitening already present in the supplied three-round output.
    state ^= keys[3]
    byte = np.empty_like(state)
    permuted = np.empty_like(state)
    for r in range(4, 8):
        state ^= keys[r - 1]
        permuted.fill(0)
        for j in range(8):
            np.right_shift(state, np.uint64(8 * j), out=byte)
            byte &= np.uint64(255)
            permuted |= table[byte] << np.uint64(2 * j)
        state, permuted = permuted, state
    state ^= keys[7]
    return state
