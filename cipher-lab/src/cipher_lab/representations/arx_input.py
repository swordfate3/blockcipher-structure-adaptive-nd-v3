"""Compact ARX input bits: big-endian bytes to true-width MSB0 with zero padding."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def encode_pairs(ciphertext: NDArray[np.uint8], *, words: int,
                 word_bits: int) -> NDArray[np.uint8]:
    """Encode [N,2,words*word_bits/8] as uint8 [N,2,4,32].

    Active words occupy slots 0..words-1. Within each word the first word_bits
    positions are MSB0 bits; unused word slots and trailing bit positions are 0.
    In particular CHAM uses positions 0..15, not a padded 32-bit interpretation,
    and all four LEA words (128 bits per ciphertext) are retained.
    """
    if (type(words) is not int or not 1 <= words <= 4
            or type(word_bits) is not int or word_bits not in (16, 32)):
        raise ValueError('invalid word dimensions')
    if (not isinstance(ciphertext, np.ndarray) or ciphertext.dtype != np.uint8
            or ciphertext.ndim != 3 or ciphertext.shape[1:] != (2, words * word_bits // 8)):
        raise ValueError('ciphertext must be uint8 [N,2,words*word_bits/8]')
    rows = ciphertext.shape[0]
    result = np.zeros((rows, 2, 4, 32), dtype=np.uint8)
    result[:, :, :words, :word_bits] = np.unpackbits(
        ciphertext, axis=-1, bitorder='big').reshape(rows, 2, words, word_bits)
    return result
