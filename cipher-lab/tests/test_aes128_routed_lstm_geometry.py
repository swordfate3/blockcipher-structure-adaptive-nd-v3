"""Public linear-dependency fixtures only: no encryption, key or scientific labels."""
from __future__ import annotations

import importlib.abc
import sys
from hashlib import sha256

from cipher_lab_plugins.direct_block.aes128_routed_lstm.geometry import (
    dependency_rows,
    wiring_sha256,
)


def install_artificial_child_guard() -> None:
    """Block cipher/private data, machine APIs and network imports before child Torch import."""
    class ArtificialOnly(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: object = None,
                      target: object = None) -> None:
            if (fullname.startswith(('cipher_lab.ciphers',
                                     'cipher_lab_plugins.direct_block.aes128_prediction_frontier.data',
                                     'cipher_lab_plugins.direct_block.aes128_prediction_frontier.key_'))
                    or fullname.split('.')[0] in {'requests', 'urllib3', 'paramiko',
                                                  'psutil', 'pynvml'}):
                raise ModuleNotFoundError('artificial-only child forbids ' + fullname,
                                          name=fullname)

    sys.meta_path.insert(0, ArtificialOnly())


def _multiply(value: int, coefficient: int) -> int:
    # Independent carryless polynomial product, then reduce modulo x^8+x^4+x^3+x+1.
    product = 0
    for power in range(2):
        if coefficient & (1 << power):
            product ^= value << power
    for power in range(product.bit_length() - 1, 7, -1):
        if product & (1 << power):
            product ^= 0x11B << (power - 8)
    return product


def reference_rows() -> tuple[tuple[int, ...], ...]:
    """Send each MSB0 basis bit forward, independently of the production table builder."""
    coefficients = ((2, 3, 1, 1), (1, 2, 3, 1), (1, 1, 2, 3), (3, 1, 1, 2))
    rows: list[list[int]] = [[] for _ in range(128)]
    for source in range(128):
        byte, bit = divmod(source, 8)
        column, row = divmod(byte, 4)  # NIST column-major byte order
        dest_column = (column - row) % 4  # ShiftRows sends source left by row
        for dest_row in range(4):
            value = _multiply(1 << (7 - bit), coefficients[dest_row][row])
            for dest_bit in range(8):
                if value & (1 << (7 - dest_bit)):
                    rows[8 * (4 * dest_column + dest_row) + dest_bit].append(source)
    return tuple(tuple(row) for row in rows)


def test_every_public_basis_bit_and_shiftrows_direction() -> None:
    rows = dependency_rows()
    assert type(rows) is tuple and len(rows) == 128
    assert rows == reference_rows()
    assert all(type(row) is tuple and tuple(sorted(set(row))) == row for row in rows)
    assert all(type(source) is int and 0 <= source < 128 for row in rows for source in row)
    assert {len(row) for row in rows} == {5, 7}
    assert sum(len(row) == 5 for row in rows) == 80
    assert sum(len(row) == 7 for row in rows) == 48
    # Dest byte 0, MSB: 2*a0 + 3*a5 + a10 + a15 (all source positions MSB0).
    assert rows[0] == (1, 40, 41, 80, 120)
    # Top input bit of byte 5 shifts to column 0, not column 2 (inverse direction).
    assert {dest // 32 for dest, row in enumerate(rows) if 40 in row} == {0}


def test_full_128_by_128_gf2_rank() -> None:
    packed = [sum(1 << source for source in row) for row in dependency_rows()]
    pivots: dict[int, int] = {}
    for value in packed:
        while value:
            pivot = value.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = value
                break
            value ^= pivots[pivot]
    assert len(pivots) == 128


def test_digest_binds_direction_bit_order_and_row_boundaries() -> None:
    # Length-prefixed source rows, preceded by the versioned coordinate-domain string.
    encoded = b'aes128-shiftrows-mixcolumns-msb0-v1\n' + b''.join(
        bytes((len(row), *row)) for row in reference_rows())
    assert wiring_sha256() == sha256(encoded).hexdigest()
    assert wiring_sha256() == wiring_sha256()
