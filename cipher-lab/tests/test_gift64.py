"""GIFT-64/128 contracts and separately gated numerical checks."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

# Official plaintext, master key, ciphertext (GIFT64_test_vector_{1,2,3}.txt):
# https://github.com/giftcipher/gift/tree/f43c6b3e214e39c22dc0ae5efcc39297809d9b68/implementations/test%20vectors
_KATS = (
    ('0000000000000000', '00000000000000000000000000000000', 'f62bc3ef34f775ac'),
    ('fedcba9876543210', 'fedcba9876543210fedcba9876543210', 'c1b71f66160ff587'),
    ('c450c7727a9b8a7d', 'bd91731eb6bc2713a1f9f6ffc75044e7', 'e3272885fa94ba8b'),
)


def test_public_forward_permutation() -> None:
    from cipher_lab.ciphers import gift64

    assert isinstance(gift64.PBOX, tuple)
    assert sorted(gift64.PBOX) == list(range(64))
    for source, destination in enumerate(gift64.PBOX):
        cell, lane = divmod(source, 4)
        assert destination == 16 * ((lane - cell) % 4) + 4 * (cell // 4) + lane


def test_word_contract_without_rounds() -> None:
    from cipher_lab.ciphers import gift64

    state = np.zeros((2, 4), dtype=np.uint16)
    keys = np.zeros((2, 8), dtype=np.uint16)
    for rounds in (1, 28):
        gift64._validate(state, keys, rounds)
    for rounds in (True, 0, 29):
        with pytest.raises(ValueError, match='rounds'):
            gift64._validate(state, keys, rounds)
    for bad_state, bad_keys in (
        (state[:0], keys[:0]), (state, keys[:1]), (state.ravel(), keys),
        (state, keys[:, ::-1]), (state.astype(np.int16), keys),
        (state, keys.view(keys.dtype.newbyteorder())), (keys, state),
        (np.empty((65537, 4), np.uint16), np.empty((65537, 8), np.uint16)),
    ):
        with pytest.raises(ValueError, match='word rows'):
            gift64._validate(bad_state, bad_keys, 5)


def _words(column: int) -> NDArray[np.uint16]:
    raw = bytes.fromhex(''.join(row[column] for row in _KATS))
    return np.frombuffer(raw, dtype='>u2').astype(np.uint16).reshape(3, -1)


def _prefixes(plaintext: str, master: str) -> Iterator[int]:
    """Scalar specification: route bits algebraically, rotate a single key integer."""
    state, key = int(plaintext, 16), int(master, 16)
    substitution = bytes.fromhex('01 0a 04 0c 06 0f 03 09 02 0d 0b 07 05 00 08 0e')
    constants = bytes.fromhex('01 03 07 0f 1f 3e 3d 3b 37 2f 1e 3c 39 33 '
                              '27 0e 1d 3a 35 2b 16 2c 18 30 21 02 05 0b')
    for rc in constants:
        result = 1 << 63
        for cell in range(16):
            value = substitution[(state >> (4 * cell)) & 15]
            for lane in range(4):
                dst = 16 * ((lane - cell) % 4) + 4 * (cell // 4) + lane
                result ^= ((value >> lane) & 1) << dst
            result ^= ((key >> cell) & 1) << (4 * cell)
            result ^= ((key >> (16 + cell)) & 1) << (4 * cell + 1)
            result ^= ((rc >> cell) & 1) << (4 * cell + 3)
        state = result
        yield state
        u, v = (key >> 16) & 0xffff, key & 0xffff
        key = (key >> 32) | ((u & 3) << 126) | ((u >> 2) << 112)
        key |= ((v & 0xfff) << 100) | ((v >> 12) << 96)


@pytest.mark.science
def test_science_three_pinned_kats() -> None:
    from cipher_lab.ciphers import gift64

    state, keys = _words(0), _words(1)
    state.flags.writeable = keys.flags.writeable = False
    output = gift64.encrypt_word_rows(state, keys, 28)
    assert output.dtype == np.uint16 and output.flags.c_contiguous
    assert not np.shares_memory(output, state) and not np.shares_memory(output, keys)
    np.testing.assert_array_equal(output, _words(2))


@pytest.mark.science
def test_science_all_prefixes_independent_scalar() -> None:
    from cipher_lab.ciphers import gift64

    state, keys = _words(0), _words(1)
    references = [_prefixes(p, k) for p, k, _ in _KATS]
    for rounds in range(1, 29):
        actual: NDArray[Any] = gift64.encrypt_word_rows(state, keys, rounds)
        expected = [next(stream) for stream in references]
        assert [int.from_bytes(row.astype('>u2').tobytes(), 'big') for row in actual] == expected
