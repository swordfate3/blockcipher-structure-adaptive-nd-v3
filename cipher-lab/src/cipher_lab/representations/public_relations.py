"""Finite public word topology, not encryption, inverse rounds or carry expansion.

Coordinates are MSB0. Registers are state-word names, updated in program order;
ROT/COPY compose coordinate views, ADD/XOR reset the destination's anchor view.
None is an opaque key *port*, allowed only in XOR, never a key value or node.
Records are instruction-major then ascending destination bit. Missing ports use
L = word_bits * state_words with mask zero. All published structures are tuples.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, NamedTuple

OPCODES = ('COPY', 'ROT', 'XOR', 'ADD')
RELATION_SCHEMA = 'public-word-relations-v1'


class WordInstruction(NamedTuple):
    opcode: str
    target: str
    sources: tuple[str | None, ...]
    direction: str | None = None
    distance: int = 0


class PublicProgram(NamedTuple):
    word_bits: int
    state_words: tuple[str, ...]
    output_words: tuple[str, ...]
    instructions: tuple[WordInstruction, ...]


class CompiledRelations(NamedTuple):
    word_bits: int
    state_words: int
    opcodes: tuple[int, ...]
    targets: tuple[int, ...]
    ports: tuple[tuple[int, int], ...]
    masks: tuple[tuple[int, int], ...]
    schema: str = RELATION_SCHEMA
    miswired: bool = False


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_program(program: PublicProgram) -> None:
    _require(type(program) is PublicProgram, 'expected PublicProgram')
    _require(type(program.word_bits) is int and program.word_bits > 0,
             'word_bits must be a positive actual int')
    words = program.state_words
    _require(type(words) is tuple and bool(words), 'state_words must be a nonempty tuple')
    _require(all(type(word) is str and bool(word) for word in words), 'invalid register name')
    _require(len(set(words)) == len(words), 'duplicate register')
    _require(type(program.output_words) is tuple and len(program.output_words) == len(words)
             and all(type(word) is str for word in program.output_words)
             and set(program.output_words) == set(words), 'output_words must permute registers')
    _require(type(program.instructions) is tuple, 'instructions must be a tuple')
    for ins in program.instructions:
        _require(type(ins) is WordInstruction, 'expected WordInstruction')
        _require(type(ins.opcode) is str and ins.opcode in OPCODES, 'unknown opcode')
        _require(type(ins.target) is str and ins.target in words, 'unknown target register')
        _require(type(ins.sources) is tuple, 'sources must be a tuple')
        _require(all(src is None or type(src) is str and src in words for src in ins.sources),
                 'unknown source register')
        arity = 1 if ins.opcode in ('COPY', 'ROT') else 2
        _require(len(ins.sources) == arity, 'incorrect source arity')
        if ins.opcode == 'XOR':
            _require(sum(src is None for src in ins.sources) <= 1, 'XOR needs a state port')
        else:
            _require(all(src is not None for src in ins.sources), 'opaque key only allowed in XOR')
        _require(type(ins.distance) is int, 'distance must be an actual int')
        if ins.opcode == 'ROT':
            _require(type(ins.direction) is str and ins.direction in ('ROR', 'ROL'),
                     'ROT direction must be ROR or ROL')
            _require(0 <= ins.distance < program.word_bits, 'ROT distance outside word')
        else:
            _require(ins.direction is None and ins.distance == 0, 'rotation fields on non-ROT')


def compile_relations(program: PublicProgram, *, miswired: bool = False) -> CompiledRelations:
    """Compile public anchored coordinates without evaluating any word values."""
    _validate_program(program)
    _require(type(miswired) is bool, 'miswired must be an actual bool')
    w, count = program.word_bits, len(program.state_words)
    missing = w * count
    anchors = {word: tuple(range(slot * w, (slot + 1) * w))
               for slot, word in enumerate(program.output_words)}
    views = dict(anchors)
    opcodes: list[int] = []
    targets: list[int] = []
    ports: list[tuple[int, int]] = []
    masks: list[tuple[int, int]] = []
    for ins in program.instructions:
        unary_view: tuple[int, ...] = ()
        if ins.opcode in ('ROT', 'COPY'):
            source = ins.sources[0]
            assert source is not None  # Validated above; None is not a coordinate view.
            shift = (-ins.distance if ins.direction == 'ROR' else ins.distance)
            unary_view = tuple(views[source][(b + shift) % w] for b in range(w))
        for b in range(w):
            pair = [missing, missing]
            mask = [0, 0]
            if unary_view:
                pair[0], mask[0] = unary_view[b], 1
            else:
                for k, source in enumerate(ins.sources):
                    if source is not None:
                        pair[k], mask[k] = views[source][b], 1
            if miswired:
                pair = [(p // w) * w + w - 1 - p % w if mask[k] else missing
                        for k, p in enumerate(pair)]
            opcodes.append(OPCODES.index(ins.opcode))
            targets.append(anchors[ins.target][b])
            ports.append((pair[0], pair[1]))
            masks.append((mask[0], mask[1]))
        views[ins.target] = unary_view if unary_view else anchors[ins.target]
    return CompiledRelations(w, count, tuple(opcodes), tuple(targets), tuple(ports),
                             tuple(masks), miswired=miswired)


def validate_relations(relations: CompiledRelations) -> None:
    """Reject forged tuple/schema/port contracts before model allocation or identity."""
    _require(type(relations) is CompiledRelations, 'expected CompiledRelations')
    _require(type(relations.schema) is str and relations.schema == RELATION_SCHEMA,
             'unsupported relation schema')
    _require(type(relations.word_bits) is int and relations.word_bits > 0,
             'invalid relation word_bits')
    _require(type(relations.state_words) is int and relations.state_words > 0,
             'invalid relation state_words')
    _require(type(relations.miswired) is bool, 'invalid miswired flag')
    columns = (relations.opcodes, relations.targets, relations.ports, relations.masks)
    _require(all(type(column) is tuple for column in columns), 'relation columns must be tuples')
    _require(len({len(column) for column in columns}) == 1, 'relation column length mismatch')
    length = relations.word_bits * relations.state_words
    for opcode, target, ports, masks in zip(*columns, strict=True):
        _require(type(opcode) is int and 0 <= opcode < len(OPCODES), 'invalid opcode index')
        _require(type(target) is int and 0 <= target < length, 'invalid target index')
        _require(type(ports) is tuple and len(ports) == 2, 'invalid ports')
        _require(type(masks) is tuple and len(masks) == 2, 'invalid masks')
        _require(all(type(mask) is int and mask in (0, 1) for mask in masks), 'invalid mask')
        _require(all(type(port) is int and (0 <= port < length if mask else port == length)
                     for port, mask in zip(ports, masks, strict=True)), 'invalid port or sentinel')
        _require(masks in (((1, 0),) if opcode in (0, 1) else
                          ((1, 0), (0, 1), (1, 1)) if opcode == 2 else ((1, 1),)),
                 'mask incompatible with opcode')


def relation_identity(relations: CompiledRelations) -> dict[str, Any]:
    """Fresh JSON-compatible metadata; digest binds every ordered record, no file I/O."""
    validate_relations(relations)
    canonical = json.dumps(relations._asdict(), sort_keys=True, separators=(',', ':'),
                           ensure_ascii=True).encode('ascii')
    return dict(schema=relations.schema, word_bits=relations.word_bits,
                state_words=relations.state_words, records=len(relations.targets),
                opcode_order=list(OPCODES), coordinates='MSB0',
                missing_port=relations.word_bits * relations.state_words,
                carry_hint='none', miswired=relations.miswired,
                sha256=hashlib.sha256(canonical).hexdigest())


def speck_program() -> PublicProgram:
    """Only public program data instance: the SPECK64 word-operation template."""
    return PublicProgram(32, ('x', 'y'), ('x', 'y'), (
        WordInstruction('ROT', 'x', ('x',), 'ROR', 8),
        WordInstruction('ADD', 'x', ('x', 'y')),
        WordInstruction('XOR', 'x', ('x', None)),
        WordInstruction('ROT', 'y', ('y',), 'ROL', 3),
        WordInstruction('XOR', 'y', ('y', 'x')),
    ))
