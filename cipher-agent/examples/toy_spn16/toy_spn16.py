"""TOY-SPN16: lightweight 16-bit 4-round SPN block cipher for fast CPU end-to-end demos.

- Family: SPN (Substitution-Permutation Network)
- Block size: 16 bits (two 8-bit words, MSB0)
- Key size: 16 bits
- Total rounds: 4
- Round function: XOR round key -> bytewise 8-bit S-box -> 16-bit permutation
  P[i] = (5*i + 3) mod 16
- Recommended input differential: input_diff_hex = 8000
"""

from __future__ import annotations

_SBOX = [((((x << 1) | (x >> 7)) & 0xFF) ^ 0x5A) for x in range(256)]
_INV_SBOX = [0] * 256
for _idx, _val in enumerate(_SBOX):
    _INV_SBOX[_val] = _idx

_PERM = [(i * 5 + 3) % 16 for i in range(16)]
_INV_PERM = [0] * 16
for _pos, _src in enumerate(_PERM):
    _INV_PERM[_src] = _pos


def expand_key(master_key: bytes, total_rounds: int = 4) -> list[int]:
    """Derive 16-bit round keys from a 2-byte master key."""
    if len(master_key) != 2:
        raise ValueError("TOY-SPN16 requires a 2-byte (16-bit) key")
    state = (master_key[0] << 8) | master_key[1]
    keys: list[int] = []
    for round_idx in range(total_rounds):
        state = ((state << 3) | (state >> 13)) & 0xFFFF
        state = (state + 0x9E37 + round_idx) & 0xFFFF
        keys.append(state)
    return keys


def _permute_u16(val: int, perm: list[int]) -> int:
    # MSB0 bit i corresponds to bit (15 - i) of the 16-bit integer.
    bits = [(val >> (15 - i)) & 1 for i in range(16)]
    out_bits = [bits[idx] for idx in perm]
    out = 0
    for b in out_bits:
        out = (out << 1) | b
    return out


def encrypt_u16(plaintext: int, master_key: bytes, rounds: int = 4) -> int:
    """Encrypt one 16-bit integer block for `rounds` rounds."""
    state = plaintext & 0xFFFF
    for rk in expand_key(master_key, rounds):
        x = state ^ rk
        hi = _SBOX[(x >> 8) & 0xFF]
        lo = _SBOX[x & 0xFF]
        state = _permute_u16((hi << 8) | lo, _PERM)
    return state


def decrypt_u16(ciphertext: int, master_key: bytes, rounds: int = 4) -> int:
    """Decrypt one 16-bit integer block for `rounds` rounds."""
    state = ciphertext & 0xFFFF
    for rk in reversed(expand_key(master_key, rounds)):
        y = _permute_u16(state, _INV_PERM)
        hi = _INV_SBOX[(y >> 8) & 0xFF]
        lo = _INV_SBOX[y & 0xFF]
        state = ((hi << 8) | lo) ^ rk
    return state
