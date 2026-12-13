"""Bounded fixed-key continuations from the state after round three."""
from __future__ import annotations

from struct import pack, unpack
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from cipher_lab.ciphers import cham, simeck, simon, skinny, speck64

_KEY128 = bytes.fromhex('1b1a1918131211100b0a090803020100')
# SIMON/SPECK Implementation Guide v1.1, SKINNY/SIMECK papers, and the
# original CHAM vector in d1b9a3a:cipher-lab/tests/test_arx_ciphers.py.
_PUBLIC = MappingProxyType({
    'simon': (_KEY128, 0x656B696C20646E75, 44, 0x44C8FC20B9DFA07A),
    'skinny': (bytes.fromhex('f5269826fc681238'), 0x06034F957724D19D, 32, 0xBB39DFB2429B8AC7),
    'simeck': (_KEY128, 0x656B696C20646E75, 44, 0x45CE69025F7AB7ED),
    'speck': (_KEY128, 0x3B7265747475432D, 27, 0x8C6FA548454E028B),
    'cham': (bytes.fromhex('010003020504070609080b0a0d0c0f0e'),
             0x1100332255447766, 80, 0x453C63BCDCFABF4E),
})
_PARITY_TAIL = (0, 2**64 - 1, 0xF0010000ABCD7890)
_BLOCK_LIMIT = 65_536
KEY_BYTES: Final[MappingProxyType[str, int]] = MappingProxyType({
    name: len(vector[0]) for name, vector in _PUBLIC.items()
})
# Two full-round checks and five calls over four parity rows (R3, two direct
# endpoints and two continuations). The caller reserves this whole budget first.
KAT_BLOCKS: Final[MappingProxyType[str, int]] = MappingProxyType(dict.fromkeys(
    KEY_BYTES, 2 + 5 * (1 + len(_PARITY_TAIL)),
))

_MODULES = {'simon': simon, 'skinny': skinny, 'simeck': simeck, 'speck': speck64}
_BATCHES = MappingProxyType({
    'simon': simon._crypt_batch, 'skinny': skinny._crypt_batch,
    'simeck': simeck._crypt_batch, 'speck': speck64._crypt_batch, 'cham': cham._crypt_batch,
})


def _check_cipher(cipher: str) -> None:
    if type(cipher) is not str or cipher not in KEY_BYTES:
        raise ValueError('unsupported cipher')


def _key_words(cipher: str, key: bytes) -> tuple[int, ...]:
    if cipher == 'cham':
        return unpack('>8H', key)
    return unpack(f'>{len(key) // 4}I', key)[::-1]


def _fixed(cipher: str, states: NDArray[np.uint64], key: bytes,
           start: int, stop: int) -> NDArray[np.uint64]:
    return _BATCHES[cipher](states, _key_words(cipher, key), start, stop)


def continue_blocks(cipher: str, states: NDArray[np.uint64], key: bytes,
                    rounds: int) -> NDArray[np.uint64]:
    """Return fresh blocks at any cumulative round from 1..65536 native uint64 R3s.

    ``rounds`` is the cumulative total round count, so the applied interval is
    ``[3, rounds)`` and the accepted range is 4..the cipher's full rounds.
    MSB0 places the first state word in the high bits: 32-bit (left, right)
    for SIMON/SIMECK/SPECK, row-major nibbles for SKINNY, and 16-bit
    (x0, x1, x2, x3) for CHAM. Key bytes use printed big-endian order.
    For CHAM this means eight big-endian numeric uint16 words in schedule
    order. The other ciphers use big-endian bytes of the whole printed key.
    """
    _check_cipher(cipher)
    if type(rounds) is not int or not 3 < rounds <= _PUBLIC[cipher][2]:
        raise ValueError('rounds must be an int in 4..full_rounds')
    if type(key) is not bytes or len(key) != KEY_BYTES[cipher]:
        raise ValueError('key must be bytes of the exact cipher key length')
    if (type(states) is not np.ndarray or states.dtype != np.dtype(np.uint64)
            or states.ndim != 1 or not states.flags.c_contiguous
            or not 1 <= states.size <= _BLOCK_LIMIT):
        raise ValueError('states must be 1..65536 native contiguous uint64 blocks')
    return _fixed(cipher, states, key, 3, rounds)


def _direct(cipher: str, points: NDArray[np.uint64], key: bytes,
            rounds: int) -> NDArray[np.uint64]:
    key_words = _key_words(cipher, key)
    if cipher != 'cham':
        blocks = _MODULES[cipher].encrypt_many(tuple(map(int, points)), key_words, rounds)
        return np.array(blocks, dtype=np.uint64)
    state = np.array([unpack('>4H', pack('>Q', int(point))) for point in points], dtype=np.uint16)
    keys = np.array([key_words] * len(points), dtype=np.uint16)
    output = cham.encrypt_word_rows(state, keys, rounds)
    return np.array([unpack('>Q', pack('>4H', *row))[0] for row in output], dtype=np.uint64)


def verify_public(cipher: str) -> int:
    """Fail on a public KAT or endpoint mismatch, otherwise return completed blocks.

    The caller reserves KAT_BLOCKS[cipher] before entry and completes that
    count only on success. A failed check may stop before using its budget.
    """
    _check_cipher(cipher)
    key, point, full_rounds, answer = _PUBLIC[cipher]
    one = np.array([point], dtype=np.uint64)
    if (_direct(cipher, one, key, full_rounds).tolist() != [answer]
            or _fixed(cipher, one, key, 0, full_rounds).tolist() != [answer]):
        raise RuntimeError('public cipher known-answer mismatch')

    points = np.array((point, *_PARITY_TAIL), dtype=np.uint64)
    r3 = _direct(cipher, points, key, 3)
    for rounds in (7, 10):
        expected = _direct(cipher, points, key, rounds)
        actual = continue_blocks(cipher, r3, key, rounds)
        if not np.array_equal(actual, expected):
            raise RuntimeError('public cipher continuation mismatch')
    return KAT_BLOCKS[cipher]
