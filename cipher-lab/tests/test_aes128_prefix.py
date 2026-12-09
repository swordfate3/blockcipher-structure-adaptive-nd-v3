from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from cipher_lab.ciphers.aes128 import encrypt_prefixes

_ROUNDS = (0, 1, 2, 3, 4, 10)

# NIST AES_Core128, ECB encryption example. Prefix states are KeyAddition values.
# https://csrc.nist.gov/CSRC/media/Projects/Cryptographic-Standards-and-Guidelines/documents/examples/AES_Core128.pdf
_CORE_KEY = bytes.fromhex('2b7e1516 28aed2a6 abf71588 09cf4f3c')
_CORE_PLAINTEXTS = (
    '6bc1bee2 2e409f96 e93d7e11 7393172a',
    'ae2d8a57 1e03ac9c 9eb76fac 45af8e51',
    '30c81c46 a35ce411 e5fbc119 1a0a52ef',
    'f69f2445 df4f9b17 ad2b417b e66c3710',
)
_CORE_CIPHERTEXTS = (
    '3ad77bb4 0d7a3660 a89ecaf3 2466ef97',
    'f5d3d585 03b9699d e785895a 96fdbaaf',
    '43b1cd7f 598ece23 881b00e3 ed030688',
    '7b0c785e 27e8ad3f 82232071 04725dd4',
)
_CORE_EXITS = (
    '40bfabf4 06ee4d30 42ca6b99 7a5c5816',
    'f265e8d5 1fd2397b c3b9976d 9076505c',
    'fdf37cdb 4b0c8c1b f7fcd8e9 4aa9bbf8',
    'acd1ec9c a242e2c3 1f690f7a b704b90f',
    'a2616e5f 44a54d39 c029e200 92b764e9',
    _CORE_CIPHERTEXTS[0],
)

# Original FIPS 197 Appendix C.1, round[1..5].start and round[10].output.
# https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.197.pdf
_FIPS_KEY = bytes.fromhex('000102030405060708090a0b0c0d0e0f')
_FIPS_PLAINTEXT = '00112233445566778899aabbccddeeff'
_FIPS_EXITS = (
    '00102030405060708090a0b0c0d0e0f0',
    '89d810e8855ace682d1843d8cb128fe4',
    '4915598f55e5d7a0daca94fa1f0a63f7',
    'fa636a2825b339c940668a3157244d17',
    '247240236966b3fa6ed2753288425b6c',
    '69c4e0d86a7b0430d8cdb78070b4c55a',
)


def _blocks(*hex_rows: str) -> NDArray[np.uint8]:
    return np.frombuffer(bytes.fromhex(' '.join(hex_rows)), dtype=np.uint8).reshape(-1, 16)


@pytest.mark.parametrize(('key', 'plaintext', 'expected'), [
    pytest.param(_CORE_KEY, _CORE_PLAINTEXTS[0], _CORE_EXITS, id='nist-aes-core128'),
    pytest.param(_FIPS_KEY, _FIPS_PLAINTEXT, _FIPS_EXITS, id='fips-197-c.1'),
])
def test_published_states_at_all_exits(
    key: bytes, plaintext: str, expected: tuple[str, ...],
) -> None:
    states = encrypt_prefixes(_blocks(plaintext), key, _ROUNDS)
    assert tuple(states) == _ROUNDS
    for r, known in zip(_ROUNDS, expected, strict=True):
        np.testing.assert_array_equal(states[r], _blocks(known), strict=True)


@pytest.mark.parametrize(('r', 'expected'), list(zip(_ROUNDS, _CORE_EXITS, strict=True)))
def test_stopping_at_a_single_exit_preserves_the_standard_state(r: int, expected: str) -> None:
    states = encrypt_prefixes(_blocks(_CORE_PLAINTEXTS[0]), _CORE_KEY, (r,))
    assert tuple(states) == (r,)
    np.testing.assert_array_equal(states[r], _blocks(expected), strict=True)


def test_strided_batch_matches_single_blocks_and_published_ciphertexts() -> None:
    storage = np.full((8, 32), 0xA5, dtype=np.uint8)
    plaintexts = storage[::2, ::2]
    plaintexts[:] = _blocks(*_CORE_PLAINTEXTS)
    original = storage.copy()
    rounds = (0, 2, 4, 10)

    states = encrypt_prefixes(plaintexts, _CORE_KEY, rounds)

    assert tuple(states) == rounds
    np.testing.assert_array_equal(states[10], _blocks(*_CORE_CIPHERTEXTS), strict=True)
    np.testing.assert_array_equal(storage, original, strict=True)
    for i, hex_row in enumerate(_CORE_PLAINTEXTS):
        single = encrypt_prefixes(_blocks(hex_row), _CORE_KEY, rounds)
        for r in rounds:
            np.testing.assert_array_equal(states[r][i:i + 1], single[r], strict=True)
    for i, r in enumerate(rounds):
        assert not np.shares_memory(states[r], plaintexts)
        assert all(not np.shares_memory(states[r], states[s]) for s in rounds[:i])


def test_inclusive_batch_limit() -> None:
    shape = (65_536, 16)
    plaintexts = np.broadcast_to(_blocks(_CORE_PLAINTEXTS[0]), shape)
    states = encrypt_prefixes(plaintexts, _CORE_KEY, (0,))
    np.testing.assert_array_equal(
        states[0], np.broadcast_to(_blocks(_CORE_EXITS[0]), shape), strict=True,
    )


@pytest.mark.parametrize('plaintexts', [
    pytest.param([[0] * 16], id='list'),
    pytest.param(np.zeros((1, 16), dtype=np.int8), id='wrong-dtype'),
    pytest.param(np.zeros(16, dtype=np.uint8), id='rank-one'),
    pytest.param(np.zeros((1, 4, 4), dtype=np.uint8), id='rank-three'),
    pytest.param(np.zeros((1, 15), dtype=np.uint8), id='wrong-width'),
    pytest.param(np.zeros((0, 16), dtype=np.uint8), id='empty'),
    pytest.param(np.broadcast_to(np.uint8(0), (65_537, 16)), id='over-limit'),
])
def test_rejects_invalid_plaintext_batches(plaintexts: object) -> None:
    with pytest.raises(ValueError):
        encrypt_prefixes(cast(NDArray[np.uint8], plaintexts), _CORE_KEY, (0,))


class _BytesSubclass(bytes):
    pass


@pytest.mark.parametrize('key', [
    pytest.param(_CORE_KEY[:-1], id='short'),
    pytest.param(_CORE_KEY + b'\x00', id='long'),
    pytest.param(bytearray(_CORE_KEY), id='bytearray'),
    pytest.param(memoryview(_CORE_KEY), id='memoryview'),
    pytest.param(_BytesSubclass(_CORE_KEY), id='bytes-subclass'),
])
def test_rejects_invalid_keys(key: object) -> None:
    with pytest.raises(ValueError):
        encrypt_prefixes(_blocks(_CORE_PLAINTEXTS[0]), cast(bytes, key), (0,))


@pytest.mark.parametrize('rounds', [
    pytest.param((), id='empty'),
    pytest.param([0, 1], id='list'),
    pytest.param((0, 0), id='duplicate'),
    pytest.param((4, 0), id='unsorted'),
    pytest.param((-1, 0), id='negative'),
    pytest.param((4, 5, 10), id='unsupported-interior-exit'),
    pytest.param((9,), id='round-nine'),
    pytest.param((11,), id='after-final'),
    pytest.param((False,), id='bool'),
    pytest.param((1.0,), id='float'),
])
def test_rejects_invalid_rounds(rounds: object) -> None:
    with pytest.raises(ValueError):
        encrypt_prefixes(_blocks(_CORE_PLAINTEXTS[0]), _CORE_KEY, cast(tuple[int, ...], rounds))
