"""Single-pair sampling with injected public RNG, private bytes and word oracle."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter, Stopped


def sample_pairs(
    rows: int, difference: tuple[int, ...], word_bits: int, rounds: int, *,
    oracle: Callable[[NDArray[Any], NDArray[Any], int], NDArray[Any]],
    private_bytes: Callable[[int], bytes], rng: np.random.Generator, meter: Meter,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Return big-endian word bytes [N,2,block_bytes] and binary labels [N,1].

    Each chunk reserves both sides before private/oracle calls. Each row requests
    exactly 16 private bytes (no collision scan); both sides use that row's key.
    Private bytes decode into numeric words in big-endian order. Public draws
    are vectorized: one global shuffle of exactly half zeros/half ones, then
    chunked first plaintexts and independent negative partners.
    No seed construction, key output, storage, model or plugin dependencies.
    """
    if (type(rows) is not int or rows <= 0 or rows % 2 != 0
            or type(word_bits) is not int or word_bits not in (16, 32)
            or type(rounds) is not int or rounds < 1
            or type(difference) is not tuple or not 1 <= len(difference) <= 4
            or any(type(word) is not int or not 0 <= word < 1 << word_bits
                   for word in difference) or not any(difference)):
        raise ValueError('invalid pair dimensions, difference or rounds')
    words = len(difference)
    dtype = np.dtype(f'uint{word_bits}')
    big_endian = dtype.newbyteorder('>')
    delta = np.array(difference, dtype=dtype)
    ciphertext = np.empty((rows, 2, words * word_bits // 8), dtype=np.uint8)
    labels = np.zeros((rows, 1), dtype=np.uint8)
    labels[rows // 2:] = 1
    rng.shuffle(labels, axis=0)
    for start in range(0, rows, 32768):
        count = min(32768, rows - start)
        end = start + count
        meter.reserve('real_blocks', 2 * count)
        first = rng.integers(0, 1 << word_bits, size=(count, words), dtype=dtype)
        second = rng.integers(0, 1 << word_bits, size=(count, words), dtype=dtype)
        np.copyto(second, first ^ delta, where=labels[start:end].astype(bool))
        keys = np.empty((count, 128 // word_bits), dtype=dtype)
        try:
            for row in range(count):
                try:
                    raw = private_bytes(16)
                    if type(raw) is not bytes or len(raw) != 16:
                        raise ValueError
                    keys[row] = np.frombuffer(raw, dtype=big_endian)
                    del raw
                except Exception:
                    raise Stopped('RANDOM_UNAVAILABLE') from None
            for side, state in enumerate((first, second)):
                try:
                    response = oracle(state, keys, rounds)
                except Exception:
                    raise Stopped('ORACLE_FAILED') from None
                if (not isinstance(response, np.ndarray) or response.dtype != dtype
                        or response.shape != (count, words)):
                    raise Stopped('ORACLE_RESPONSE') from None
                meter.complete('real_blocks', count)
                ciphertext[start:end, side] = (
                    response.astype(big_endian, order='C').view(np.uint8)
                    .reshape(count, words * word_bits // 8))
                del response
        finally:
            del keys
        meter.check()
    return ciphertext, labels
