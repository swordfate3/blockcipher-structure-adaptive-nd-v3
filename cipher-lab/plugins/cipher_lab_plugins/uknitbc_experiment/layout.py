"""Pure-stdlib uKNIT-BC public column-scan 9-slot layout."""
from __future__ import annotations

from hashlib import sha256
from struct import pack

BLOCK_BITS = 64
NIBBLES = 16
SENTINEL = 64
LAYOUT_SHA256 = '227afc280e23f090ee6cb1e4a95a83af527bc49f09d852ed783bb8536def2418'
COLUMN_ORDER = (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)


def column_scan_table() -> tuple[tuple[int, ...], ...]:
    """MSB0 bit order, continuous column scan, 3x3 nibbles, sentinel 64."""
    rows: list[tuple[int, ...]] = []
    positions = {cell: index for index, cell in enumerate(COLUMN_ORDER)}
    for bit in range(BLOCK_BITS):
        cell, within = divmod(bit, 4)
        pos = positions[cell]
        row = []
        for source_pos in (pos - 1, pos, pos + 1):
            for delta in (within - 1, within, within + 1):
                if 0 <= source_pos < NIBBLES and 0 <= delta < 4:
                    row.append(4 * COLUMN_ORDER[source_pos] + delta)
                else:
                    row.append(SENTINEL)
        rows.append(tuple(row))
    return tuple(rows)


def table_sha256(table: tuple[tuple[int, ...], ...]) -> str:
    if len(table) != BLOCK_BITS or any(len(row) != 9 for row in table):
        raise ValueError('expected a 64x9 table')
    return sha256(pack('<576q', *(value for row in table for value in row))).hexdigest()


def paper_to_internal(value: int) -> int:
    if type(value) is not int or not 0 <= value < (1 << BLOCK_BITS):
        raise ValueError('expected a 64-bit integer')
    out = 0
    for nibble in range(NIBBLES):
        out |= ((value >> (4 * (NIBBLES - 1 - nibble))) & 0xF) << (4 * nibble)
    return out


def internal_to_paper(value: int) -> int:
    return paper_to_internal(value)
