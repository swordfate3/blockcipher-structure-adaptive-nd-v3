"""Compile immutable public bit-coordinate programs into typed relation records."""
from __future__ import annotations

import hashlib
import json
from typing import NamedTuple

OPCODES = ('COPY', 'ROT', 'XOR', 'ADD', 'SBOX4', 'PERM')
SCHEMA = 'public-relations-v2'
BLOCK_BITS = 64
_MISSING = BLOCK_BITS
_ZERO = (0,) * 16
_ONE = (1,) + (0,) * 15


class TypedInstruction(NamedTuple):
    opcode: str
    targets: tuple[int, ...]
    sources: tuple[tuple[int, ...], ...] = ()
    direction: str | None = None
    distance: int | None = None
    xor_kind: tuple[str, ...] = ()
    sbox: tuple[int, ...] = ()


class PublicProgramV2(NamedTuple):
    block_bits: int
    stages: tuple[tuple[TypedInstruction, ...], ...]


# Opcode is its index in OPCODES. Payload and mask entries are binary integers.
RelationRecord = tuple[int, int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]


class CompiledRelationsV2(NamedTuple):
    block_bits: int
    opcode_order: tuple[str, ...]
    records: tuple[RelationRecord, ...]
    schema: str
    miswired: bool
    program_sha256: str


def _sha(value: object) -> str:
    canonical = json.dumps(value, separators=(',', ':'), allow_nan=False).encode('ascii')
    return hashlib.sha256(canonical).hexdigest()


def _integer(value: object, limit: int) -> bool:
    return type(value) is int and 0 <= value < limit


def _coordinates(row: tuple[int, ...], limit: int) -> bool:
    return (type(row) is tuple and all(_integer(v, limit) for v in row)
            and len(set(row)) == len(row))


def _continuous(row: tuple[int, ...]) -> bool:
    return row == tuple(range(row[0], row[0] + len(row)))


def _rows(instruction: TypedInstruction) -> tuple[tuple[tuple[int, ...], ...],
                                                   tuple[tuple[int, ...], ...]]:
    """Validate per-op fields and bind each source row and payload to its output."""
    op, targets, sources, direction, distance, kinds, box = instruction
    if (type(op) is not str or op not in OPCODES or not _coordinates(targets, BLOCK_BITS)
            or not targets or type(sources) is not tuple or type(kinds) is not tuple
            or type(box) is not tuple or (op != 'SBOX4' and box)
            or (op != 'XOR' and kinds)
            or (op != 'ROT' and (direction is not None or distance is not None))):
        raise ValueError('invalid typed instruction fields')
    width = len(targets)
    payloads: tuple[tuple[int, ...], ...] = (_ZERO,) * width
    if op == 'ROT':
        if (sources or not _continuous(targets) or type(direction) is not str
                or direction not in ('ROR', 'ROL') or type(distance) is not int
                or not 0 <= distance < width):
            raise ValueError('invalid contiguous rotation')
        shift = -distance if direction == 'ROR' else distance
        return tuple((targets[(b + shift) % width],) for b in range(width)), payloads

    if len(sources) != width or not all(_coordinates(row, BLOCK_BITS) for row in sources):
        raise ValueError('invalid source rows')
    if op in ('COPY', 'PERM'):
        if any(len(row) != 1 for row in sources):
            raise ValueError('COPY/PERM requires one source per target')
        if op == 'PERM' and (width != BLOCK_BITS or len(set(sources)) != BLOCK_BITS):
            raise ValueError('PERM requires a full-block bijection')
    elif op == 'ADD':
        if any(len(row) != 2 for row in sources) or not all(
                _continuous(col) for col in (targets, *zip(*sources, strict=True))):
            raise ValueError('ADD requires ordered contiguous word domains')
    elif op == 'XOR':
        if len(kinds) != width:
            raise ValueError('XOR requires a kind per target')
        for kind, row in zip(kinds, sources, strict=True):
            if (type(kind) is not str or kind not in ('state', 'opaque', 'public0', 'public1')
                    or len(row) not in ((2, 3) if kind == 'state' else (1,))):
                raise ValueError('invalid XOR kind or arity')
        payloads = tuple(_ONE if kind == 'public1' else _ZERO for kind in kinds)
    elif op == 'SBOX4':
        if (width != 4 or len(sources[0]) != 4 or any(row != sources[0] for row in sources)
                or len(box) != 16 or not _coordinates(box, 16)):
            raise ValueError('invalid SBOX4 rows or public permutation table')
        payloads = tuple(tuple((value >> (3 - bit)) & 1 for value in box) for bit in range(4))
    return sources, payloads


def compile_relations(program: PublicProgramV2, *, miswired: bool = False) -> CompiledRelationsV2:
    """Read each stage from one snapshot, then commit its static view updates."""
    if (type(program) is not PublicProgramV2 or not _integer(program.block_bits, BLOCK_BITS + 1)
            or program.block_bits != BLOCK_BITS or type(program.stages) is not tuple
            or type(miswired) is not bool):
        raise ValueError('expected a 64-bit typed program and a boolean miswired flag')
    views = list(range(BLOCK_BITS))
    records: list[RelationRecord] = []
    for stage in program.stages:
        if type(stage) is not tuple or not stage:
            raise ValueError('expected a nonempty tuple of parallel instructions')
        next_views = views.copy()
        stage_records: dict[int, RelationRecord] = {}
        for instruction in stage:
            if type(instruction) is not TypedInstruction:
                raise ValueError('expected TypedInstruction')
            sources, payloads = _rows(instruction)
            opcode = OPCODES.index(instruction.opcode)
            for target, row, payload in zip(instruction.targets, sources, payloads, strict=True):
                if target in stage_records:
                    raise ValueError('duplicate target within parallel stage')
                gathered = tuple(views[source] for source in row)
                missing = 4 - len(row)
                ports = gathered + (_MISSING,) * missing
                masks = (1,) * len(row) + (0,) * missing
                stage_records[target] = opcode, target, ports, masks, payload
                next_views[target] = (gathered[0] if instruction.opcode in ('COPY', 'ROT', 'PERM')
                                      else target)
        records.extend(stage_records[t] for t in sorted(stage_records))
        views = next_views
    if miswired:
        records = [(op, t, tuple(BLOCK_BITS - 1 - p if mask else _MISSING
                                for p, mask in zip(ports, masks, strict=True)), masks, payload)
                   for op, t, ports, masks, payload in records]
    return CompiledRelationsV2(BLOCK_BITS, OPCODES, tuple(records), SCHEMA, miswired, _sha(program))


def validate_relations(relations: CompiledRelationsV2) -> None:
    """Validate compiled tensor inputs before model construction or identity use."""
    if (type(relations) is not CompiledRelationsV2 or type(relations.block_bits) is not int
            or relations.block_bits != BLOCK_BITS or type(relations.schema) is not str
            or relations.schema != SCHEMA or type(relations.miswired) is not bool
            or type(relations.opcode_order) is not tuple
            or any(type(op) is not str for op in relations.opcode_order)
            or relations.opcode_order != OPCODES or type(relations.records) is not tuple
            or type(relations.program_sha256) is not str or len(relations.program_sha256) != 64
            or any(d not in '0123456789abcdef' for d in relations.program_sha256)):
        raise ValueError('invalid compiled relation header')
    arities = ((1,), (1,), (1, 2, 3), (2,), (4,), (1,))
    for record in relations.records:
        if type(record) is not tuple or len(record) != 5:
            raise ValueError('invalid compiled relation record')
        op, t, ports, masks, payload = record
        if (not _integer(op, len(OPCODES)) or not _integer(t, BLOCK_BITS)
                or type(ports) is not tuple or len(ports) != 4
                or type(masks) is not tuple or len(masks) != 4
                or any(not _integer(m, 2) for m in masks)
                or any(not _integer(p, BLOCK_BITS + 1) for p in ports)
                or any((p == _MISSING) == bool(m) for p, m in zip(ports, masks, strict=True))
                or (arity := sum(masks)) not in arities[op]
                or masks != (1,) * arity + (0,) * (4 - arity)
                or type(payload) is not tuple or len(payload) != 16
                or any(not _integer(v, 2) for v in payload)):
            raise ValueError('invalid compiled relation geometry')
        if op == 4 and sum(payload) != 8:
            raise ValueError('invalid compiled SBOX4 payload')
        if op != 4 and payload != _ZERO and (op != 2 or arity != 1 or payload != _ONE):
            raise ValueError('invalid compiled relation payload')


def relation_identity(relations: CompiledRelationsV2) -> dict[str, object]:
    validate_relations(relations)
    return dict(schema=relations.schema, block_bits=relations.block_bits, coordinates='MSB0',
                opcode_order=list(relations.opcode_order), missing_port=_MISSING,
                record_count=len(relations.records), miswired=relations.miswired,
                miswired_policy='reverse_valid_sources_64' if relations.miswired else 'none',
                program_sha256=relations.program_sha256, records_sha256=_sha(relations.records))


# Public substitution tables and coordinate maps from the single-round definitions
# in the approved design, section 4. These tables are feature data.
_PRESENT_SBOX = (12, 5, 6, 11, 9, 0, 10, 13, 3, 14, 15, 8, 4, 7, 1, 2)
_SKINNY_SBOX = (12, 6, 9, 0, 1, 10, 2, 11, 3, 8, 5, 13, 4, 14, 7, 15)


def _unary(opcode: str, targets: tuple[int, ...], sources: tuple[int, ...], *,
           xor_kind: tuple[str, ...] = ()) -> TypedInstruction:
    return TypedInstruction(opcode, targets, tuple((s,) for s in sources), xor_kind=xor_kind)


def _sbox_stage(box: tuple[int, ...]) -> tuple[TypedInstruction, ...]:
    nibbles = (tuple(range(start, start + 4)) for start in range(0, BLOCK_BITS, 4))
    return tuple(TypedInstruction('SBOX4', nibble, (nibble,) * 4, sbox=box) for nibble in nibbles)


def speck_program() -> PublicProgramV2:
    left, right = tuple(range(32)), tuple(range(32, 64))
    return PublicProgramV2(BLOCK_BITS, (
        (TypedInstruction('ROT', left, direction='ROR', distance=8),),
        (TypedInstruction('ADD', left, tuple(zip(left, right, strict=True))),),
        (_unary('XOR', left, left, xor_kind=('opaque',) * 32),),
        (TypedInstruction('ROT', right, direction='ROL', distance=3),),
        (TypedInstruction('XOR', right, tuple(zip(right, left, strict=True)),
                          xor_kind=('state',) * 32),),
    ))


def present_program() -> PublicProgramV2:
    bits = tuple(range(BLOCK_BITS))
    return PublicProgramV2(BLOCK_BITS, (
        (_unary('XOR', bits, bits, xor_kind=('opaque',) * 64),),
        _sbox_stage(_PRESENT_SBOX),
        (_unary('PERM', bits, tuple(4 * target % 63 for target in range(63)) + (63,)),),
    ))


def skinny_program() -> PublicProgramV2:
    bits = tuple(range(BLOCK_BITS))
    tweak = tuple(range(32)) + (34,)
    shifted = tuple(4 * (4 * r + (c - r) % 4) + b
                    for r in range(4) for c in range(4) for b in range(4))
    a, b_row, c_row, d = (tuple(range(start, start + 16)) for start in (0, 16, 32, 48))
    return PublicProgramV2(BLOCK_BITS, (
        _sbox_stage(_SKINNY_SBOX),
        (_unary('XOR', tweak, tweak, xor_kind=('opaque',) * 32 + ('public1',)),),
        (_unary('PERM', bits, shifted),),
        (TypedInstruction('XOR', a, tuple(zip(a, c_row, d, strict=True)), xor_kind=('state',) * 16),
         _unary('COPY', b_row, a),
         TypedInstruction('XOR', c_row, tuple(zip(b_row, c_row, strict=True)),
                          xor_kind=('state',) * 16),
         TypedInstruction('XOR', d, tuple(zip(a, c_row, strict=True)), xor_kind=('state',) * 16)),
    ))
