"""SPECK64/128 public block cipher reference (NSA Simon/Speck Implementation Guide 1.1).

- Family: ARX (Add-Rotate-XOR)
- Block size: 64 bits (two 32-bit words X || Y, MSB0)
- Key size: 128 bits (four 32-bit words k0, k1, k2, k3 in low-first order)
- Total rounds: 27
- Rotation constants: alpha = 8 (ROR 8 on X), beta = 3 (ROL 3 on Y)
- Classic 7-round differential: input_diff_hex = 0000008080000000
"""

from __future__ import annotations

_MASK32 = 0xFFFFFFFF


def _ror32(x: int, r: int) -> int:
    return ((x >> r) | (x << (32 - r))) & _MASK32


def _rol32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & _MASK32


def speck64_round(x: int, y: int, rk: int) -> tuple[int, int]:
    """One forward SPECK64 round."""
    x = ((_ror32(x, 8) + y) & _MASK32) ^ rk
    y = _rol32(y, 3) ^ x
    return x, y


def speck64_inv_round(x: int, y: int, rk: int) -> tuple[int, int]:
    """One inverse SPECK64 round."""
    y = _ror32(y ^ x, 3)
    x = _rol32(((x ^ rk) - y) & _MASK32, 8)
    return x, y


def expand_key_words(key_bytes: bytes, rounds: int = 27) -> list[int]:
    """Expand 16-byte key (four big-endian uint32 words: k0, l0, l1, l2) into round keys."""
    if len(key_bytes) != 16:
        raise ValueError("SPECK64/128 requires a 16-byte (128-bit) key")
    words = [int.from_bytes(key_bytes[4 * i : 4 * (i + 1)], "big") for i in range(4)]
    schedule = [words[0]]
    left = words[1:]
    for idx in range(rounds - 1):
        new_left, next_k = speck64_round(left[idx % 3], schedule[-1], idx)
        left[idx % 3] = new_left
        schedule.append(next_k)
    return schedule


def encrypt_u64(plaintext: int, key_bytes: bytes, rounds: int = 27) -> int:
    """Encrypt one 64-bit integer block (high 32 bits = X, low 32 bits = Y)."""
    x = (plaintext >> 32) & _MASK32
    y = plaintext & _MASK32
    for rk in expand_key_words(key_bytes, rounds):
        x, y = speck64_round(x, y, rk)
    return (x << 32) | y


def decrypt_u64(ciphertext: int, key_bytes: bytes, rounds: int = 27) -> int:
    """Decrypt one 64-bit integer block."""
    x = (ciphertext >> 32) & _MASK32
    y = ciphertext & _MASK32
    for rk in reversed(expand_key_words(key_bytes, rounds)):
        x, y = speck64_inv_round(x, y, rk)
    return (x << 32) | y
