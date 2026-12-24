"""Immutable public view descriptions and ordered MSB0 neighborhood tables."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from json import dumps
from struct import pack

from cipher_lab.present_public import PRESENT_P_LAYER
from cipher_lab.representations.card_m import IndexTable, generic_table

_CELLS = tuple(range(16))


@dataclass(frozen=True, slots=True)
class PublicView:
    mix_sources: tuple[tuple[int, ...], ...]
    permutation: tuple[int, ...]
    constants: tuple[int, ...]
    substitution_mask: tuple[bool, ...]
    sbox: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StructuralLayout:
    view: PublicView
    word: IndexTable
    structure: IndexTable
    miswired: bool


def _integers(value: object, size: int, maximum: int) -> bool:
    return (type(value) is tuple and len(value) == size
            and all(type(x) is int and 0 <= x <= maximum for x in value))


def validate_view(view: PublicView) -> None:
    if type(view) is not PublicView:
        raise ValueError('expected PublicView')
    if (type(view.mix_sources) is not tuple or len(view.mix_sources) != 16
            or any(type(row) is not tuple or not 1 <= len(row) <= 3
                   or not _integers(row, len(row), 15) for row in view.mix_sources)):
        raise ValueError('invalid mix sources')
    for permutation in (view.permutation, view.sbox):
        if not _integers(permutation, 16, 15) or len(set(permutation)) != 16:
            raise ValueError('invalid view permutation')
    if not _integers(view.constants, 16, 15):
        raise ValueError('invalid view constants')
    mask = view.substitution_mask
    if type(mask) is not tuple or len(mask) != 16 or any(type(x) is not bool for x in mask):
        raise ValueError('invalid view substitution mask')


def validate_layout(layout: StructuralLayout) -> None:
    if type(layout) is not StructuralLayout or type(layout.miswired) is not bool:
        raise ValueError('expected StructuralLayout with boolean miswired flag')
    validate_view(layout.view)
    for table, maximum in ((layout.word, 63), (layout.structure, 64)):
        if (type(table) is not tuple or len(table) != 64
                or any(not _integers(row, 9, maximum) for row in table)):
            raise ValueError('invalid structural layout table')


def identity_view() -> PublicView:
    return PublicView(tuple((i,) for i in _CELLS), _CELLS, (0,) * 16, (False,) * 16, _CELLS)


def skinny_view(rounds: int) -> PublicView:
    if type(rounds) is not int or not 1 <= rounds <= 32:
        raise ValueError('SKINNY public rounds must be in 1..32')
    # Old inverse MC equations expanded into ordered XOR sources, column by column.
    # a=c[4], third=c[12]^a, b=c[8]^third, d=c[0]^c[12] (plus column offset).
    mix = tuple(tuple(base + col for base in row)
                for row in ((4,), (8, 12, 4), (12, 4), (0, 12)) for col in range(4))
    permutation = (0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14)
    constant = 1
    for _ in range(rounds - 1):
        constant = ((constant << 1) & 63) ^ ((constant >> 5) & 1) ^ ((constant >> 4) & 1) ^ 1
    constants = (constant & 15, 0, 0, 0, constant >> 4, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0)
    inverse = (3, 4, 6, 8, 12, 10, 1, 14, 9, 2, 5, 7, 0, 11, 13, 15)
    return PublicView(mix, permutation, constants, (False,) * 8 + (True,) * 8, inverse)


def _compile_structure(coordinates: tuple[int, ...]) -> IndexTable:
    # coordinates[scan bit] maps to original MSB0 bit, for anchors and sources.
    rows: list[tuple[int, ...]] = [()] * 64
    for anchor, row in zip(coordinates, generic_table('nibble'), strict=True):
        rows[anchor] = tuple(coordinates[j] if j != 64 else 64 for j in row)
    return tuple(rows)


def _layout(view: PublicView, coordinates: tuple[int, ...], miswired: bool) -> StructuralLayout:
    structure = _compile_structure(coordinates)
    if miswired is True:
        structure = tuple(tuple(j if j in (i, 64) else (i + 1 + ((j - i) % 64 + 30) % 63) % 64
                                for j in row) for i, row in enumerate(structure))
    layout = StructuralLayout(view, generic_table('word'), structure, miswired)
    validate_layout(layout)
    return layout


def present_layout(*, miswired: bool = False) -> StructuralLayout:
    permutation = PRESENT_P_LAYER.source_to_destination
    return _layout(identity_view(), tuple(63 - permutation[63 - i] for i in range(64)), miswired)


def skinny_layout(rounds: int = 8, *, miswired: bool = False) -> StructuralLayout:
    scan = tuple(4 * row + col for col in range(4) for row in range(4))
    return _layout(skinny_view(rounds), tuple(4 * cell + bit for cell in scan for bit in range(4)),
                   miswired)


def _table_sha256(table: IndexTable) -> str:
    return sha256(pack('<576q', *(x for row in table for x in row))).hexdigest()


def layout_identity(layout: StructuralLayout) -> dict[str, object]:
    """JSON identity with signed little-endian table hashes and canonical view hash."""
    validate_layout(layout)
    view = dumps(asdict(layout.view), sort_keys=True, separators=(',', ':'))
    return {'word_sha256': _table_sha256(layout.word),
            'structure_sha256': _table_sha256(layout.structure),
            'view_sha256': sha256(view.encode('ascii')).hexdigest(), 'miswired': layout.miswired}
