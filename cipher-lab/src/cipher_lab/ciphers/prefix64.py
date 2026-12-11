"""Bounded complete prefixes for five public 64-bit ciphers, with public-vector gates.

The prefix uses encrypt_many (CHAM: encrypt_word_rows); comparisons use packed
_crypt_batch(0, rounds). CHAM wrappers share _crypt_word_rows: its gate is public
full-round KAT plus dual-wrapper consistency, NOT independent round implementations.
"""
from __future__ import annotations

from struct import pack, unpack
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from cipher_lab.ciphers import cham, simeck, simon, skinny, speck64

_KEY128 = bytes.fromhex('1b1a1918131211100b0a090803020100')
# SIMON/SPECK Implementation Guide v1.1; SKINNY/SIMECK papers; original CHAM
# 80-round public vector pinned in ciphers/suffix64.py and test_cross_structure_suffix64.py.
_PUBLIC = MappingProxyType({
    'simon': (_KEY128, 0x656B696C20646E75, 44, 0x44C8FC20B9DFA07A),
    'skinny': (bytes.fromhex('f5269826fc681238'), 0x06034F957724D19D, 32, 0xBB39DFB2429B8AC7),
    'speck': (_KEY128, 0x3B7265747475432D, 27, 0x8C6FA548454E028B),
    'simeck': (_KEY128, 0x656B696C20646E75, 44, 0x45CE69025F7AB7ED),
    'cham': (bytes.fromhex('010003020504070609080b0a0d0c0f0e'),
             0x1100332255447766, 80, 0x453C63BCDCFABF4E),
})
_MODULES = {'simon': simon, 'skinny': skinny, 'speck': speck64, 'simeck': simeck, 'cham': cham}
KAT_BLOCKS_PER_CIPHER: Final = 34


def _check_cipher(cipher: str) -> None:
    if type(cipher) is not str or cipher not in _PUBLIC:
        raise ValueError('unsupported prefix64 cipher')


def _key_words(cipher: str, key: bytes) -> tuple[int, ...]:
    return unpack('>8H', key) if cipher == 'cham' else unpack(f'>{len(key) // 4}I', key)[::-1]


def encrypt(cipher: str, points: NDArray[np.uint64], key: bytes,
            rounds: int) -> NDArray[np.uint64]:
    """Encrypt 1..65536 native contiguous uint64s, returning fresh writable blocks.

    External bits are MSB0, first word high: 32-bit X/Y (SIMON/SIMECK/SPECK),
    row-major nibbles (SKINNY), or 16-bit x0/x1/x2/x3 (CHAM). Printed key bytes
    become least-word-first uint32s except SKINNY's original 8 bytes and CHAM's
    eight big-endian numeric uint16 schedule words. Read-only inputs are accepted.
    Rounds start at index zero and may reach each algorithm's public full length.
    """
    _check_cipher(cipher)
    if type(rounds) is not int or not 1 <= rounds <= _PUBLIC[cipher][2]:
        raise ValueError('rounds outside cipher prefix bounds')
    if type(key) is not bytes or len(key) != len(_PUBLIC[cipher][0]):
        raise ValueError('key must be bytes of the exact cipher key length')
    if (type(points) is not np.ndarray or points.dtype != np.dtype(np.uint64)
            or not points.dtype.isnative or points.ndim != 1 or not points.flags.c_contiguous
            or not 1 <= points.size <= 65536):
        raise ValueError('points must be 1..65536 native contiguous uint64 blocks')
    words = _key_words(cipher, key)
    if cipher != 'cham':
        module = {'simon': simon, 'skinny': skinny, 'speck': speck64, 'simeck': simeck}[cipher]
        blocks = module.encrypt_many(tuple(map(int, points)), words, rounds)
        return np.array(blocks, dtype=np.uint64)
    state = np.array([unpack('>4H', pack('>Q', int(point))) for point in points], dtype=np.uint16)
    keys = np.array([words] * len(points), dtype=np.uint16)
    output = cham.encrypt_word_rows(state, keys, rounds)
    return np.array([unpack('>Q', pack('>4H', *row))[0] for row in output], dtype=np.uint64)


def verify_public(cipher: str) -> int:
    """Check two full KAT paths plus four public points x R1..4 x two paths.

    Callers must reserve 34 public blocks before entry, and count them completed
    only on success; failure may spend part of that budget. No scientific panel,
    sampling or private key is accessed here.
    """
    _check_cipher(cipher)
    key, point, full_rounds, answer = _PUBLIC[cipher]
    words = _key_words(cipher, key)
    module = _MODULES[cipher]
    one = np.array([point], dtype=np.uint64)
    direct = encrypt(cipher, one, key, full_rounds)
    packed = module._crypt_batch(one, words, 0, full_rounds)
    if direct.tolist() != [answer] or packed.tolist() != [answer]:
        raise RuntimeError('public cipher known-answer mismatch')
    points = np.array([point, 0, 2**64 - 1, 0xF0010000ABCD7890], dtype=np.uint64)
    for rounds in range(1, 5):
        direct = encrypt(cipher, points, key, rounds)
        packed = module._crypt_batch(points, words, 0, rounds)
        if not np.array_equal(direct, packed):
            raise RuntimeError('public cipher prefix mismatch')
    return KAT_BLOCKS_PER_CIPHER
