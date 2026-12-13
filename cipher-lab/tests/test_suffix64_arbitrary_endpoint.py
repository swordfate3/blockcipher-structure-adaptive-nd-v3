"""Arbitrary cumulative endpoints for the R3 continuation oracle.

Public KAT vectors and explicit fixed points only: no sampling, no labels, no
training. The rounds 7/10 digests were captured from the implementation before
the endpoint range was widened, so widening cannot silently shift them.
"""
from __future__ import annotations

import hashlib
from struct import pack, unpack
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from cipher_lab.ciphers import cham, simeck, simon, skinny, speck64, suffix64

_Words = NDArray[np.uint64]
_CIPHERS = ('simon', 'skinny', 'simeck', 'speck', 'cham')
_KEY128 = '1b1a1918131211100b0a090803020100'
# Same public vectors as tests/test_cross_structure_suffix64.py.
_VECTORS = {
    'simon': (_KEY128, 0x656B696C20646E75, 44, 0x44C8FC20B9DFA07A),
    'skinny': ('f5269826fc681238', 0x06034F957724D19D, 32, 0xBB39DFB2429B8AC7),
    'simeck': (_KEY128, 0x656B696C20646E75, 44, 0x45CE69025F7AB7ED),
    'speck': (_KEY128, 0x3B7265747475432D, 27, 0x8C6FA548454E028B),
    'cham': ('010003020504070609080b0a0d0c0f0e', 0x1100332255447766, 80, 0x453C63BCDCFABF4E),
}
_MODULES = {'simon': simon, 'skinny': skinny, 'simeck': simeck, 'speck': speck64}
# The isolation plugin poisons these entry points per test; these import-time
# aliases are the explicit public-vector reference for this file only.
_LEGACY = {cipher: module.encrypt_many for cipher, module in _MODULES.items()}
_ZERO_GOLDEN = 0x9E3779B97F4A7C15
_MASK = 2**64 - 1
_FIXED_POINTS = (0, 1, _MASK, 0x0123456789ABCDEF, 0xF0010000ABCD7890)
# sha256 of the little-endian uint64 payload for the 22-row batch below,
# produced by the pre-widening implementation at detached HEAD 571bedb.
_FROZEN = {
    ('simon', 7): 'efda78f8c46b3603cd254036727061f2c55b566dc25f08c23573b48487b317c4',
    ('simon', 10): '2203fa76027c92b8001d3dd659b5a2cc66090f024ab0a5fd483e2078b22ba188',
    ('skinny', 7): '49f3c31b2060459bf58a39955aab805cb20621a1af1dc4ed74a93bc1c45a1864',
    ('skinny', 10): '8234e850c40c37f6e6baf702a0f8dd4da993d7daaa318a3f87a20a2a51355519',
    ('simeck', 7): 'e5696f079b1c7c4a06559e2961d62825f22652eba5213a0ca5938f7abf5b563b',
    ('simeck', 10): 'db6e43e47ffc79a8669052901b61b9a27f53ee5fe01336cf1c8c7e0732b52b4d',
    ('speck', 7): 'f3276ed1b6c484193e69a8b54654b0a6a19a830424e5a603edd63e63b490f6cd',
    ('speck', 10): 'b1afa99eb24394af0e23928168319f88bcd0b07adbbcfae3b2bf22ee0ca28798',
    ('cham', 7): '8f36c1a5fcbd2ebddf48cd1cf43c15ebaed7c0a3cc6d9a6f131f1b763f3c51b7',
    ('cham', 10): '592fa50774d5b866ee2e53b9249f12084216c00f7230bbfff90ef2f7fe6e36c5',
}


def _batch(point: int) -> _Words:
    """22 rows: public KAT point, five fixed points, then golden-ratio multiples."""
    rows = [point, *_FIXED_POINTS]
    rows += [((index + 1) * _ZERO_GOLDEN) & _MASK for index in range(22 - len(rows))]
    return np.array(rows, dtype=np.uint64)


def _direct(cipher: str, points: _Words, key: bytes, rounds: int) -> _Words:
    if cipher == 'cham':
        state = np.array([unpack('>4H', pack('>Q', int(p))) for p in points], dtype=np.uint16)
        keys = np.array([unpack('>8H', key)] * len(points), dtype=np.uint16)
        out = cham.encrypt_word_rows(state, keys, rounds)
        return np.array([unpack('>Q', pack('>4H', *row))[0] for row in out], dtype=np.uint64)
    words = unpack(f'>{len(key) // 4}I', key)[::-1]
    return np.array(_LEGACY[cipher](tuple(map(int, points)), words, rounds), dtype=np.uint64)


def _digest(values: _Words) -> str:
    return hashlib.sha256(values.astype('<u8', copy=False).tobytes()).hexdigest()


@pytest.mark.parametrize('cipher', _CIPHERS)
@pytest.mark.parametrize('rounds', (7, 10))
def test_seven_and_ten_unchanged_by_widening(cipher: str, rounds: int) -> None:
    key_hex, point, _full_rounds, _answer = _VECTORS[cipher]
    key = bytes.fromhex(key_hex)
    r3 = _direct(cipher, _batch(point), key, 3)
    snapshot = r3.copy()
    r3.flags.writeable = False
    result = suffix64.continue_blocks(cipher, r3, key, rounds)
    assert result.dtype == np.dtype(np.uint64) and result.flags.c_contiguous
    assert result.flags.writeable and not np.shares_memory(result, r3)
    np.testing.assert_array_equal(r3, snapshot)
    assert _digest(result) == _FROZEN[cipher, rounds]
    np.testing.assert_array_equal(result, _direct(cipher, _batch(point), key, rounds))


@pytest.mark.parametrize('rounds', tuple(r for r in range(4, 20) if r not in (7, 10)))
def test_simeck_any_endpoint_equals_direct_encryption(rounds: int) -> None:
    key_hex, point, _full_rounds, _answer = _VECTORS['simeck']
    key = bytes.fromhex(key_hex)
    points = _batch(point)
    expected = _direct('simeck', points, key, rounds)
    actual = suffix64.continue_blocks('simeck', _direct('simeck', points, key, 3), key, rounds)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('cipher', _CIPHERS)
def test_shortest_and_longest_allowed_endpoints(cipher: str) -> None:
    key_hex, point, full_rounds, answer = _VECTORS[cipher]
    key = bytes.fromhex(key_hex)
    points = _batch(point)
    r3 = _direct(cipher, points, key, 3)
    # Four is a single extra round; full_rounds is the public ciphertext endpoint.
    for rounds in (4, full_rounds):
        expected = _direct(cipher, points, key, rounds)
        np.testing.assert_array_equal(suffix64.continue_blocks(cipher, r3, key, rounds), expected)
    assert int(_direct(cipher, points, key, full_rounds)[0]) == answer


@pytest.mark.parametrize('rounds', (3, 7.0, True, None, np.int64(10)))
def test_rejects_non_cumulative_endpoints(rounds: object) -> None:
    with pytest.raises(ValueError, match='rounds'):
        suffix64.continue_blocks(
            'simeck', np.zeros(1, np.uint64), bytes.fromhex(_VECTORS['simeck'][0]),
            cast(int, rounds))


@pytest.mark.parametrize('cipher', _CIPHERS)
def test_rejects_endpoint_past_full_rounds(cipher: str) -> None:
    key_hex, _point, full_rounds, _answer = _VECTORS[cipher]
    with pytest.raises(ValueError, match='rounds'):
        suffix64.continue_blocks(
            cipher, np.zeros(1, np.uint64), bytes.fromhex(key_hex), full_rounds + 1)


@pytest.mark.parametrize('cipher', _CIPHERS)
def test_public_gate_unchanged(cipher: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if cipher in _MODULES:
        monkeypatch.setattr(_MODULES[cipher], 'encrypt_many', _LEGACY[cipher])
    assert suffix64.verify_public(cipher) == suffix64.KAT_BLOCKS[cipher] == 22
