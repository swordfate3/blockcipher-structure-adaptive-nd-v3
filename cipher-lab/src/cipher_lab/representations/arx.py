"""Immutable, public MSB0 seven-slot coordinates; standard library only.

These local operation-position hints are not hidden states or a cipher emulator.
CHAM uses the original 80-round variant's public phase convention.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

Cipher = Literal['SPECK', 'LEA', 'CHAM']
Mode = Literal['generic', 'wired']
Valid = tuple[tuple[bool, ...], ...]
Indices = tuple[tuple[tuple[int, ...], ...], ...]
Edges = tuple[tuple[tuple[bool, ...], ...], ...]
_SCHEMA = 'arx-seven-slot-v1'
_LAYOUTS: dict[Cipher, tuple[int, int, int]] = {
    'SPECK': (2, 32, 27), 'LEA': (4, 32, 24), 'CHAM': (4, 16, 80),
}


def _tables(s: int, w: int, rounds: int, mode: Mode) -> tuple[Valid, Indices, Edges]:
    valid = tuple(tuple(j < s and b < w for b in range(32)) for j in range(4))
    layers: list[tuple[tuple[int, ...], ...]] = []

    def node(j: int, b: int) -> int:
        return 32 * j + b if 0 <= j < s and 0 <= b < w else 128

    for layer in range(6):
        rows: list[tuple[int, ...]] = []
        for j in range(4):
            for b in range(32):
                if not valid[j][b]:
                    rows.append((128,) * 7)
                    continue
                a = a_less = other = other_less = 128
                if mode == 'generic':
                    a, a_less = node((j + 1) % s, b), node((j + 1) % s, b + 1)
                    other, other_less = node(j, b), node(j, b + 1)
                elif s == 2:  # SPECK
                    if j == 0:
                        a, other = node(0, (b - 8) % w), node(1, b)
                        if b + 1 < w:
                            a_less, other_less = node(0, (b + 1 - 8) % w), node(1, b + 1)
                    else:
                        a, other = node(0, b), node(1, (b + 3) % w)
                elif w == 32:  # LEA
                    if j < 3:
                        t = (b + (9, -5, -3)[j]) % w
                        a, other = node(j, t), node(j + 1, t)
                        a_less, other_less = node(j, t + 1), node(j + 1, t + 1)
                    else:
                        a = node(0, b)
                elif j < 3:  # CHAM copies
                    a = node(j + 1, b)
                else:
                    alpha, beta = (1, 8) if (rounds - 1 - layer) % 2 == 0 else (8, 1)
                    t = (b + beta) % w
                    a, other = node(0, t), node(1, (t + alpha) % w)
                    if t + 1 < w:
                        a_less = node(0, t + 1)
                        other_less = node(1, (t + 1 + alpha) % w)
                rows.append((node(j, b), node(j, b + 1), node(j, b - 1),
                             a, a_less, other, other_less))
        layers.append(tuple(rows))
    indices = tuple(layers)
    edges = tuple(tuple(tuple(i != 128 for i in row) for row in layer) for layer in indices)
    return valid, indices, edges


@dataclass(frozen=True)
class ArxWiring:
    schema: str
    s: int
    w: int
    rounds: int
    mode: Mode
    valid: Valid
    indices: Indices
    edge_valid: Edges

    def __post_init__(self) -> None:
        validate_wiring(self)


def _tuple_shape(value: object, dimensions: tuple[int, ...], leaf: type) -> bool:
    if not dimensions:
        return type(value) is leaf
    return (type(value) is tuple and len(value) == dimensions[0]
            and all(_tuple_shape(item, dimensions[1:], leaf) for item in value))


def validate_wiring(wiring: ArxWiring) -> None:
    """Reject malformed or forged tables, including bool-as-int and mutable rows."""
    if type(wiring) is not ArxWiring:
        raise ValueError('expected ArxWiring')
    if type(wiring.schema) is not str or wiring.schema != _SCHEMA:
        raise ValueError('unsupported ARX schema')
    if any(type(x) is not int for x in (wiring.s, wiring.w, wiring.rounds)):
        raise ValueError('layout and rounds must be integers')
    limits = {(s, w): limit for s, w, limit in _LAYOUTS.values()}
    if ((wiring.s, wiring.w) not in limits
            or not 1 <= wiring.rounds <= limits[wiring.s, wiring.w]):
        raise ValueError('unsupported layout or round range')
    if type(wiring.mode) is not str or wiring.mode not in ('generic', 'wired'):
        raise ValueError('unsupported wiring mode')
    if not (_tuple_shape(wiring.valid, (4, 32), bool)
            and _tuple_shape(wiring.indices, (6, 128, 7), int)
            and _tuple_shape(wiring.edge_valid, (6, 128, 7), bool)):
        raise ValueError('expected immutable, exactly typed graph shapes')
    expected = _tables(wiring.s, wiring.w, wiring.rounds, wiring.mode)
    if (wiring.valid, wiring.indices, wiring.edge_valid) != expected:
        raise ValueError('graph must exactly match the public canonical wiring')


def build_wiring(cipher: Cipher, rounds: int, mode: Mode) -> ArxWiring:
    """Build only public integer coordinates; no data, keys or runtime artifacts."""
    if type(cipher) is not str or cipher not in _LAYOUTS:
        raise ValueError('expected SPECK, LEA or CHAM')
    s, w, limit = _LAYOUTS[cipher]
    if type(rounds) is not int or not 1 <= rounds <= limit:
        raise ValueError('rounds outside the original variant range')
    if type(mode) is not str or mode not in ('generic', 'wired'):
        raise ValueError('expected generic or wired')
    return ArxWiring(_SCHEMA, s, w, rounds, mode, *_tables(s, w, rounds, mode))


def wiring_identity(wiring: ArxWiring) -> dict[str, object]:
    """SHA256 of UTF-8, sorted-key, compact, ASCII canonical graph JSON."""
    validate_wiring(wiring)
    payload = asdict(wiring)
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=True, allow_nan=False)
    return {**payload, 'sha256': hashlib.sha256(canonical.encode('utf-8')).hexdigest()}
