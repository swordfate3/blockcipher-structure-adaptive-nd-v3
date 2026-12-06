"""Immutable public Card-M layouts (MSB0), with no scientific dependencies.

Pass ``layout.tables`` directly to ``SharedM(..., block_bits=layout.block_bits,
pair_count=1, input_view='raw', tables=layout.tables)``. Tables are integer
hints, not round simulation or complete modular-add/MDS bit dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass

IndexTable = tuple[tuple[int, ...], ...]
NamedTables = tuple[tuple[str, IndexTable], ...]

LEA_CARD = (1., 0., 0., 1., 1., 1., .25, 0., 9 / 32, 5 / 32, 3 / 32, 0., 0.)
LED_CARD = (0., 0., 1., .5, 1., .125, 1., .5, 0., 0., 0., 1., 1.)


@dataclass(frozen=True)
class CardLayout:
    cipher: str
    block_bits: int
    card: tuple[float, ...]
    tables: NamedTables


def generic_table(kind: str, block_bits: int = 64) -> IndexTable:
    """Old nine-slot pattern, generalized to L bits and cyclic 32-bit words."""
    if type(block_bits) is not int or block_bits < 32 or block_bits % 32:
        raise ValueError('expected a positive whole number of 32-bit words')
    rows = []
    for i in range(block_bits):
        if kind == 'local':
            row = tuple(j if 0 <= j < block_bits else block_bits for j in range(i - 4, i + 5))
        elif kind == 'word':
            base, b = (i // 32) * 32, i % 32
            row = tuple(base + (b + d) % 32 for d in (-8, -5, -2, -1, 0, 1, 2, 5)) + (
                (base + 32) % block_bits + b,)
        elif kind == 'nibble':
            n, b = divmod(i, 4)
            row = tuple((n + dn) * 4 + b + db
                        if 0 <= n + dn < block_bits // 4 and 0 <= b + db < 4 else block_bits
                        for dn in (-1, 0, 1) for db in (-1, 0, 1))
        else:
            raise ValueError('unknown neighborhood')
        rows.append(row)
    return tuple(rows)


def _lea_word() -> IndexTable:
    def at(word: int, bit: int) -> int:
        return word * 32 + bit if 0 <= bit < 32 else 128

    rows = []
    for j in range(4):
        for b in range(32):
            own = (at(j, b), at(j, b + 1), at(j, b - 1))
            if j == 3:
                # Public word0 copy hint; missing second operand stays padding.
                rest = (at(0, b), at(0, b + 1), 128, 128, at(0, b + 2), 128)
            else:
                t = (b + (9, -5, -3)[j]) % 32
                rest = (at(j, t), at(j, t + 1), at(j + 1, t), at(j + 1, t + 1),
                        at(j, t + 2), at(j + 1, t + 2))
            rows.append(own + rest)
    return tuple(rows)


def _led_nibble() -> IndexTable:
    # Same continuous column scan as the old layout_probe, returned in original bit order.
    order = (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
    rows = []
    for bit in range(64):
        cell, b = divmod(bit, 4)
        position = order.index(cell)
        rows.append(tuple(4 * order[p] + q if 0 <= p < 16 and 0 <= q < 4 else 64
                          for p in (position - 1, position, position + 1)
                          for q in (b - 1, b, b + 1)))
    return tuple(rows)


def card_layout(cipher: str) -> CardLayout:
    """Return exactly LEA128 or LED64/128-key public layout; no registry or aliases."""
    if cipher == 'LEA':
        return CardLayout(cipher, 128, LEA_CARD, (
            ('local', generic_table('local', 128)), ('word', _lea_word()),
            ('nibble', generic_table('nibble', 128))))
    if cipher == 'LED':
        return CardLayout(cipher, 64, LED_CARD, (
            ('local', generic_table('local')), ('word', generic_table('word')),
            ('nibble', _led_nibble())))
    raise ValueError('expected LEA or LED')
