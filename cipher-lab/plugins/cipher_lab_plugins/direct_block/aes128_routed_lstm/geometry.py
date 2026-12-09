"""Secret-free ShiftRows then MixColumns dependencies in NIST byte order and MSB0.

Byte index is 4*column + row; bit index is 8*byte + bit (bit zero is MSB).
Each returned row lists source positions for one destination position. GF(2)
only defines this binary table; the model routes floating hidden features, not
cipher states. No cipher, label or configuration implementation is imported.
"""
from __future__ import annotations

from hashlib import sha256

_COEFFICIENTS = ((2, 3, 1, 1), (1, 2, 3, 1), (1, 1, 2, 3), (3, 1, 1, 2))


def _xtime(bits: tuple[frozenset[int], ...]) -> tuple[frozenset[int], ...]:
    # MSB0: shift toward the MSB, then XOR the dropped MSB at 0x1B positions.
    return tuple((bits[bit + 1] if bit < 7 else frozenset())
                 ^ (bits[0] if (0x1B >> (7 - bit)) & 1 else frozenset())
                 for bit in range(8))


def dependency_rows() -> tuple[tuple[int, ...], ...]:
    """Return all 128 destination-to-source rows with duplicate XOR terms cancelled."""
    rows: list[tuple[int, ...]] = []
    for column in range(4):
        # ShiftRows gather: destination (column,row) reads source (column+row,row).
        shifted = [tuple(frozenset((8 * (4 * ((column + row) % 4) + row) + bit,))
                         for bit in range(8)) for row in range(4)]
        doubled = [_xtime(bits) for bits in shifted]
        for coefficients in _COEFFICIENTS:
            output = [frozenset[int]() for _ in range(8)]
            for source_row, coefficient in enumerate(coefficients):
                for bit in range(8):
                    if coefficient in (2, 3):
                        output[bit] ^= doubled[source_row][bit]
                    if coefficient in (1, 3):
                        output[bit] ^= shifted[source_row][bit]
            rows.extend(tuple(sorted(sources)) for sources in output)
    return tuple(rows)


def wiring_sha256() -> str:
    """Hash versioned coordinates and length-prefixed, sorted dependency rows."""
    encoded = b'aes128-shiftrows-mixcolumns-msb0-v1\n' + b''.join(
        bytes((len(row), *row)) for row in dependency_rows())
    return sha256(encoded).hexdigest()
