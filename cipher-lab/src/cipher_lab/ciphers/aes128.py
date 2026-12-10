"""Public AES-128 intermediate states for fixed synthetic engineering fixtures.

FIPS 197-upd1, Sections 3.4 and 5.1–5.2:
https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.197-upd1.pdf
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# FIPS 197 Table 4 in input-byte order, backed by immutable bytes.
_SBOX = np.frombuffer(bytes.fromhex('''
    63 7c 77 7b f2 6b 6f c5 30 01 67 2b fe d7 ab 76
    ca 82 c9 7d fa 59 47 f0 ad d4 a2 af 9c a4 72 c0
    b7 fd 93 26 36 3f f7 cc 34 a5 e5 f1 71 d8 31 15
    04 c7 23 c3 18 96 05 9a 07 12 80 e2 eb 27 b2 75
    09 83 2c 1a 1b 6e 5a a0 52 3b d6 b3 29 e3 2f 84
    53 d1 00 ed 20 fc b1 5b 6a cb be 39 4a 4c 58 cf
    d0 ef aa fb 43 4d 33 85 45 f9 02 7f 50 3c 9f a8
    51 a3 40 8f 92 9d 38 f5 bc b6 da 21 10 ff f3 d2
    cd 0c 13 ec 5f 97 44 17 c4 a7 7e 3d 64 5d 19 73
    60 81 4f dc 22 2a 90 88 46 ee b8 14 de 5e 0b db
    e0 32 3a 0a 49 06 24 5c c2 d3 ac 62 91 95 e4 79
    e7 c8 37 6d 8d d5 4e a9 6c 56 f4 ea 65 7a ae 08
    ba 78 25 2e 1c a6 b4 c6 e8 dd 74 1f 4b bd 8b 8a
    70 3e b5 66 48 03 f6 0e 61 35 57 b9 86 c1 1d 9e
    e1 f8 98 11 69 d9 8e 94 9b 1e 87 e9 ce 55 28 df
    8c a1 89 0d bf e6 42 68 41 99 2d 0f b0 54 bb 16
'''), dtype=np.uint8)
_RCON = (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36)
_SUPPORTED_EXITS = (0, 1, 2, 3, 4, 10)

# Output byte 4*c + r comes from row r of column (c + r) mod 4.
_SHIFT_ROWS = tuple(4 * ((c + r) % 4) + r for c in range(4) for r in range(4))


def _round_keys(key: bytes, last_round: int) -> NDArray[np.uint8]:
    keys = np.empty((last_round + 1, 4, 4), dtype=np.uint8)
    keys[0] = np.frombuffer(key, dtype=np.uint8).reshape(4, 4)
    for r in range(1, last_round + 1):
        previous = keys[r - 1]
        current = keys[r]
        # RotWord, SubWord, and the round constant in the first byte.
        temp = _SBOX[np.roll(previous[3], -1)]
        temp[0] ^= _RCON[r - 1]
        current[0] = previous[0] ^ temp
        for word in range(1, 4):
            current[word] = previous[word] ^ current[word - 1]
    return keys.reshape(last_round + 1, 16)


def _mix_columns(state: NDArray[np.uint8]) -> NDArray[np.uint8]:
    columns = state.reshape(-1, 4, 4)  # [block, column, row]
    column_xor = np.bitwise_xor.reduce(columns, axis=2, keepdims=True)
    adjacent_xor = columns ^ np.roll(columns, -1, axis=2)
    # Multiply by {02} in GF(2^8), with uint8 truncating the left shift.
    doubled = (adjacent_xor << np.uint8(1)) ^ ((adjacent_xor >> np.uint8(7)) * np.uint8(0x1B))
    # Each output is s[r] ^ XOR(all four rows) ^ {02} * (s[r] ^ s[r+1]).
    return (columns ^ column_xor ^ doubled).reshape(-1, 16)


def initial_layers(
    plaintexts: NDArray[np.uint8], key: bytes,
) -> dict[str, NDArray[np.uint8]]:
    """Return fresh initial AddRoundKey and SubBytes states in original byte order.

    The latter is strictly before ShiftRows, MixColumns and K1. Neither output
    aliases the input or the other output. Accept the same bounded plaintext
    and key formats as encrypt_prefixes, without changing that API's exits.
    """
    if (not isinstance(plaintexts, np.ndarray) or plaintexts.dtype != np.uint8
            or plaintexts.ndim != 2 or plaintexts.shape[1] != 16
            or not 1 <= plaintexts.shape[0] <= 65_536):
        raise ValueError('plaintexts must be a uint8 array of shape [N, 16], 1 <= N <= 65536')
    if type(key) is not bytes or len(key) != 16:
        raise ValueError('key must be exactly 16 bytes')
    ark = np.asarray(plaintexts) ^ np.frombuffer(key, dtype=np.uint8)
    return {'initial_ark': ark, 'subbytes': _SBOX[ark]}


def encrypt_prefixes(
    plaintexts: NDArray[np.uint8], key: bytes, rounds: tuple[int, ...],
) -> dict[int, NDArray[np.uint8]]:
    """Return fresh [N, 16] uint8 states after the requested AddRoundKey steps.

    Plaintexts have 1..65,536 rows in NIST byte order (column-major within a
    block) and are read-only to this function. The key is exactly 16 bytes.
    Rounds must be a nonempty, strictly increasing tuple drawn from
    (0, 1, 2, 3, 4, 10). Round 0 is the initial key addition. Rounds 1–4
    retain MixColumns, and round 10 is the standard AES-128 ciphertext.
    Invalid inputs raise ValueError.
    """
    if (not isinstance(plaintexts, np.ndarray) or plaintexts.dtype != np.uint8
            or plaintexts.ndim != 2 or plaintexts.shape[1] != 16
            or not 1 <= plaintexts.shape[0] <= 65_536):
        raise ValueError('plaintexts must be a uint8 array of shape [N, 16], 1 <= N <= 65536')
    if type(key) is not bytes or len(key) != 16:
        raise ValueError('key must be exactly 16 bytes')
    if (type(rounds) is not tuple or not rounds
            or any(type(r) is not int or r not in _SUPPORTED_EXITS for r in rounds)
            or any(a >= b for a, b in zip(rounds, rounds[1:]))):
        raise ValueError('rounds must be a strictly increasing tuple from (0, 1, 2, 3, 4, 10)')

    keys = _round_keys(key, rounds[-1])
    state = np.asarray(plaintexts) ^ keys[0]
    snapshots = {0: state} if 0 in rounds else {}
    for r in range(1, rounds[-1] + 1):
        state = _SBOX[state[:, _SHIFT_ROWS]]
        if r != 10:
            state = _mix_columns(state)
        state ^= keys[r]
        if r in rounds:
            snapshots[r] = state
    return snapshots
