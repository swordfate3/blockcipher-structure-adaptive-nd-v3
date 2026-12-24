"""Adapters binding existing core cipher implementations to sample_pairs."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import CipherName

WordOracle = Callable[[NDArray[Any], NDArray[Any], int], NDArray[Any]]
_ScalarCipher = Callable[[tuple[int, ...], tuple[int, ...], int], tuple[int, ...]]


def _scalar_word_adapter(
    encrypt_many: _ScalarCipher,
    *,
    key_words: int,
    last_word_mask: int | None = None,
) -> WordOracle:
    """Wrap an existing core encrypt_many(points, key_words, rounds) for sample_pairs."""

    def oracle(state: NDArray[Any], keys: NDArray[Any], rounds: int) -> NDArray[Any]:
        if (state.dtype != np.dtype('uint32') or state.ndim != 2 or state.shape[1] != 2
                or keys.dtype != np.dtype('uint32') or keys.ndim != 2
                or keys.shape[0] != state.shape[0] or keys.shape[1] < key_words):
            raise ValueError('INVALID_SCALAR_ORACLE_INPUT')
        count = int(state.shape[0])
        output = np.empty((count, 2), dtype=np.uint32)
        for row in range(count):
            point = (int(state[row, 0]) << 32) | int(state[row, 1])
            key_list = [int(keys[row, idx]) for idx in range(key_words)]
            if last_word_mask is not None:
                key_list[-1] &= last_word_mask
            (cipher_block,) = encrypt_many((point,), tuple(key_list), rounds)
            output[row, 0] = np.uint32((cipher_block >> 32) & 0xFFFFFFFF)
            output[row, 1] = np.uint32(cipher_block & 0xFFFFFFFF)
        return output

    return oracle


def build_oracle(cipher: CipherName) -> WordOracle:
    """Return the existing reviewed cipher adapter without introducing new cipher math."""
    if cipher == 'SPECK':
        from cipher_lab.ciphers import speck64
        return speck64.encrypt_word_rows
    if cipher == 'CHAM':
        from cipher_lab.ciphers import cham
        return cham.encrypt_word_rows
    if cipher == 'LEA':
        from cipher_lab.ciphers import lea
        return lea.encrypt_word_rows
    if cipher == 'PRESENT':
        from cipher_lab.ciphers import present
        return _scalar_word_adapter(present.encrypt_many, key_words=3, last_word_mask=0xFFFF)
    if cipher == 'SKINNY':
        from cipher_lab.ciphers import skinny
        return _scalar_word_adapter(skinny.encrypt_many, key_words=2)
    if cipher == 'SIMON':
        from cipher_lab.ciphers import simon
        return _scalar_word_adapter(simon.encrypt_many, key_words=4)
    if cipher == 'SIMECK':
        from cipher_lab.ciphers import simeck
        return _scalar_word_adapter(simeck.encrypt_many, key_words=4)
    raise ValueError('UNSUPPORTED_CROSS_REP_CIPHER')
