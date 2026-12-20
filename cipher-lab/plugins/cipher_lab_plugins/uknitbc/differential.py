"""uKNIT-BC differential characteristic and pair-classification datasets."""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from cipher_lab_plugins.uknitbc.structure import (
    BITS,
    KEY_MASK,
    NIBBLES,
    ROUNDS,
    UknitStructure,
    _linear_layer,
    encrypt_block,
    key_schedule,
)
from cipher_lab_plugins.uknitbc.tables import LLFSR_TABLE

InputBits = NDArray[np.uint8]
Labels = NDArray[np.float32]
Words = NDArray[np.uint64]


def paper_to_internal(value: int) -> int:
    if type(value) is not int or not 0 <= value < (1 << BITS):
        raise ValueError('value must be a 64-bit integer')
    out = 0
    for nibble in range(NIBBLES):
        out |= ((value >> (4 * (NIBBLES - 1 - nibble))) & 0xF) << (4 * nibble)
    return out


def internal_to_paper(value: int) -> int:
    return paper_to_internal(value)


def _paper_round(
    round_index: int, x_paper: int, y_paper: int
) -> DifferentialRound:
    return DifferentialRound(round_index, x_paper, y_paper)


@dataclass(frozen=True)
class DifferentialRound:
    round_index: int
    x_paper: int
    y_paper: int


@dataclass(frozen=True)
class DifferentialCheck:
    active_sboxes: int
    total_log2: int
    round_active: tuple[int, ...]
    round_log2: tuple[int, ...]
    linear_propagation_ok: bool


@dataclass(frozen=True, slots=True)
class PairDataset:
    inputs: InputBits
    labels: Labels
    rounds: int
    difference: int
    key: int


@dataclass(frozen=True, slots=True)
class CiphertextPairDataset:
    inputs: NDArray[np.uint8]
    labels: NDArray[np.float32]
    rounds: int
    difference: int


# Optimal W(0, 3) characteristic found with the local SAT search (cost 14,
# matching Table 2 of ePrint 2024/1962). Values use paper nibble order.
DIFF_INPUT_PAPER = 0x000000000F5A0000
DIFF_INPUT_INTERNAL = paper_to_internal(DIFF_INPUT_PAPER)

W0_3_TRAIL: tuple[DifferentialRound, ...] = (
    _paper_round(0, 0x000000000F5A0000, 0x000000000FFF0000),
    _paper_round(1, 0x00000000000000F0, 0x00000000000000F0),
    _paper_round(2, 0x00000F00F000000F, 0x00000C00F0000003),
)

DIFF_INPUT_W0_4_PAPER = 0x0000000000002042
DIFF_INPUT_W0_4_INTERNAL = paper_to_internal(DIFF_INPUT_W0_4_PAPER)

W0_4_TRAIL: tuple[DifferentialRound, ...] = (
    _paper_round(0, 0x0000000000002042, 0x0000000000002028),
    _paper_round(1, 0x0010000000000000, 0x0010000000000000),
    _paper_round(2, 0x0004000002004000, 0x0008000002008000),
    _paper_round(3, 0x0000509000098090, 0x0000A0B000048080),
)


def _ddt_count(table: tuple[int, ...], input_diff: int, output_diff: int) -> int:
    return sum(
        1 for value in range(16)
        if (table[value] ^ table[value ^ input_diff]) == output_diff
    )


def verify_characteristic(
    spec: UknitStructure, rounds: tuple[DifferentialRound, ...]
) -> DifferentialCheck:
    if not rounds:
        raise ValueError('characteristic must contain at least one round')
    previous_round: int | None = None
    internal_x: list[int] = []
    internal_y: list[int] = []
    round_active: list[int] = []
    round_log2: list[int] = []
    for item in rounds:
        if not 0 <= item.round_index < ROUNDS:
            raise ValueError('round index out of range')
        if previous_round is not None and item.round_index != previous_round + 1:
            raise ValueError('round indices must be consecutive')
        if previous_round is not None and previous_round < ROUNDS - 1:
            expected_next = _linear_layer(spec, internal_y[-1], previous_round + 1)
            if expected_next != paper_to_internal(item.x_paper):
                raise ValueError('linear layer propagation mismatch')
        x_internal = paper_to_internal(item.x_paper)
        y_internal = paper_to_internal(item.y_paper)
        active = 0
        cost = 0
        for nibble in range(NIBBLES):
            dx = (x_internal >> (4 * nibble)) & 0xF
            dy = (y_internal >> (4 * nibble)) & 0xF
            if dx == 0 and dy == 0:
                continue
            if dx == 0 or dy == 0:
                raise ValueError('invalid zero input or output difference')
            count = _ddt_count(spec.sboxes[item.round_index][nibble], dx, dy)
            if count == 0:
                raise ValueError('DDT transition has zero probability')
            if 16 % count:
                raise ValueError('DDT count is not a power-of-two fraction of 16')
            ratio = 16 // count
            if ratio & (ratio - 1):
                raise ValueError('DDT count does not give an integer log2 cost')
            active += 1
            cost += ratio.bit_length() - 1
        round_active.append(active)
        round_log2.append(cost)
        internal_x.append(x_internal)
        internal_y.append(y_internal)
        previous_round = item.round_index
    return DifferentialCheck(
        active_sboxes=sum(round_active),
        total_log2=sum(round_log2),
        round_active=tuple(round_active),
        round_log2=tuple(round_log2),
        linear_propagation_ok=True,
    )


def _encrypt_states(
    spec: UknitStructure,
    plaintexts: Words,
    round_keys: tuple[int | Words, ...],
    whitening: int | Words,
    rounds: int,
) -> Words:
    states = plaintexts.astype(np.uint64, copy=True)
    sbox_arrays = [
        [np.asarray(table, dtype=np.uint64) for table in spec.sboxes[round_index]]
        for round_index in range(rounds)
    ]
    linear_luts: list[list[Words]] = []
    for round_index in range(min(rounds, ROUNDS - 1)):
        col_masks = [0] * BITS
        for output_bit, row in enumerate(spec.linear_rows[round_index]):
            for column in row:
                col_masks[column] |= 1 << output_bit
        luts: list[Words] = []
        for nibble in range(NIBBLES):
            values = np.zeros((16,), dtype=np.uint64)
            for value in range(16):
                contribution = 0
                for bit in range(4):
                    if (value >> bit) & 1:
                        contribution ^= col_masks[4 * nibble + bit]
                values[value] = np.uint64(contribution)
            luts.append(values)
        linear_luts.append(luts)
    for round_index in range(rounds):
        round_key = round_keys[round_index]
        if isinstance(round_key, np.ndarray):
            states = states ^ round_key
        else:
            states = states ^ np.uint64(round_key)
        out = np.zeros_like(states)
        for nibble in range(NIBBLES):
            indices = (
                (states >> np.uint64(4 * nibble)) & np.uint64(0xF)
            ).astype(np.intp)
            out |= sbox_arrays[round_index][nibble][indices] << np.uint64(4 * nibble)
        states = out
        if round_index < ROUNDS - 1:
            out = np.zeros_like(states)
            luts = linear_luts[round_index]
            for nibble in range(NIBBLES):
                indices = (
                    (states >> np.uint64(4 * nibble)) & np.uint64(0xF)
                ).astype(np.intp)
                out ^= luts[nibble][indices]
            states = out
    if rounds == ROUNDS:
        if isinstance(whitening, np.ndarray):
            states = states ^ whitening
        else:
            states = states ^ np.uint64(whitening)
    return states


def encrypt_array(
    spec: UknitStructure, plaintexts: Words, key: int, rounds: int = ROUNDS
) -> Words:
    if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError('rounds must be in [1, 12]')
    if (not isinstance(plaintexts, np.ndarray) or plaintexts.ndim != 1
            or plaintexts.dtype != np.uint64):
        raise ValueError('plaintexts must be a 1-D uint64 array')
    round_keys, whitening = key_schedule(spec, key)
    return _encrypt_states(spec, plaintexts, round_keys, whitening, rounds)


_KEY_BIT_MASKS = tuple(
    np.uint64(sum(1 << (4 * nibble + bit) for nibble in range(NIBBLES)))
    for bit in range(4)
)
_KEY_DIFF_MASK = np.uint64(sum(0xF << (4 * base) for base in (0, 4, 8, 12)))


def _key_diffusion_array(values: Words) -> Words:
    return values ^ ((values >> np.uint64(12)) & _KEY_DIFF_MASK)


def _lfsr_array(values: Words, table: tuple[int, ...]) -> Words:
    if table == LLFSR_TABLE:
        x0 = values & _KEY_BIT_MASKS[0]
        x1 = values & _KEY_BIT_MASKS[1]
        x2 = values & _KEY_BIT_MASKS[2]
        x3 = values & _KEY_BIT_MASKS[3]
        return cast(Words, (
            ((x3 >> np.uint64(3)) ^ (x2 >> np.uint64(2)))
            | (x0 << np.uint64(1))
            | (x1 << np.uint64(1))
            | (x2 << np.uint64(1))
        ))
    lut = np.asarray(table, dtype=np.uint64)
    out = np.zeros_like(values)
    for nibble in range(NIBBLES):
        indices = (
            (values >> np.uint64(4 * nibble)) & np.uint64(0xF)
        ).astype(np.intp)
        out |= lut[indices] << np.uint64(4 * nibble)
    return out


def _permute_nibbles_array(values: Words, perm: tuple[int, ...]) -> Words:
    out = np.zeros_like(values)
    for dest, source in enumerate(perm):
        out |= ((values >> np.uint64(4 * source)) & np.uint64(0xF)) << np.uint64(4 * dest)
    return out


def key_schedule_arrays(
    spec: UknitStructure, k0: Words, k1: Words
) -> tuple[tuple[Words, ...], Words]:
    if (not isinstance(k0, np.ndarray) or not isinstance(k1, np.ndarray)
            or k0.ndim != 1 or k1.ndim != 1 or k0.shape != k1.shape
            or k0.dtype != np.uint64 or k1.dtype != np.uint64):
        raise ValueError('k0 and k1 must be same-shape 1-D uint64 arrays')
    first = k0.astype(np.uint64, copy=True)
    second = k1.astype(np.uint64, copy=True)
    values = [first, second]
    for _ in range(2, 13):
        first = _permute_nibbles_array(_key_diffusion_array(first), spec.nibble_perm)
        second = _permute_nibbles_array(
            _key_diffusion_array(_lfsr_array(second, spec.lfsr_table)), spec.nibble_perm
        )
        values.append(first ^ second)
    return tuple(values[:12]), values[12]


def encrypt_array_with_keys(
    spec: UknitStructure,
    plaintexts: Words,
    round_keys: tuple[Words, ...],
    whitening: Words,
    rounds: int = ROUNDS,
) -> Words:
    if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError('rounds must be in [1, 12]')
    if (not isinstance(plaintexts, np.ndarray) or plaintexts.ndim != 1
            or plaintexts.dtype != np.uint64):
        raise ValueError('plaintexts must be a 1-D uint64 array')
    if len(round_keys) < rounds:
        raise ValueError('round_keys length must cover rounds')
    for key in (*round_keys, whitening):
        if (not isinstance(key, np.ndarray) or key.shape != plaintexts.shape
                or key.dtype != np.uint64):
            raise ValueError('per-row keys must match plaintext shape')
    return _encrypt_states(spec, plaintexts, round_keys, whitening, rounds)


def _random_words(rng: np.random.Generator, size: int) -> Words:
    return np.asarray(
        rng.integers(0, 2**64, size=size, dtype=np.uint64), dtype=np.uint64
    )


def make_pair_dataset_bulk(
    spec: UknitStructure,
    *,
    rounds: int,
    difference: int,
    size: int,
    seed: int,
    key: int,
) -> PairDataset:
    if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError('rounds must be in [1, 12]')
    if type(difference) is not int or not 0 < difference < (1 << BITS):
        raise ValueError('difference must be a nonzero 64-bit integer')
    if type(size) is not int or size <= 0:
        raise ValueError('size must be a positive integer')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    if type(key) is not int or not 0 <= key <= KEY_MASK:
        raise ValueError('key must be a 128-bit integer')
    rng = np.random.Generator(np.random.PCG64(seed))
    p1 = _random_words(rng, size)
    p2 = p1 ^ np.uint64(difference)
    n1 = _random_words(rng, size)
    n2 = _random_words(rng, size)
    pos = encrypt_array(spec, p1, key, rounds) ^ encrypt_array(spec, p2, key, rounds)
    neg = encrypt_array(spec, n1, key, rounds) ^ encrypt_array(spec, n2, key, rounds)
    values = np.concatenate((pos, neg)).astype(np.uint64, copy=False)
    labels = np.concatenate((
        np.ones(size, dtype=np.float32), np.zeros(size, dtype=np.float32)
    ))
    order = rng.permutation(2 * size)
    values = values[order]
    labels = labels[order]
    values = values.astype(np.uint64, copy=False)
    labels = labels.astype(np.float32, copy=False)
    bit_positions = np.arange(BITS, dtype=np.uint64)
    inputs = (
        (values[:, None] >> bit_positions[None, :]) & np.uint64(1)
    ).astype(np.uint8)
    return PairDataset(
        inputs=inputs,
        labels=labels,
        rounds=rounds,
        difference=difference,
        key=key,
    )


def make_c0c1_dataset_bulk(
    spec: UknitStructure,
    *,
    rounds: int,
    difference: int,
    size: int,
    seed: int,
    key_seed: int,
    check: Callable[[], None] | None = None,
    on_blocks: Callable[[int], None] | None = None,
    chunk_size: int = 131_072,
) -> CiphertextPairDataset:
    if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError('rounds must be in [1, 12]')
    if type(difference) is not int or not 0 < difference < (1 << BITS):
        raise ValueError('difference must be a nonzero 64-bit integer')
    if type(size) is not int or size <= 0:
        raise ValueError('size must be a positive integer')
    if type(seed) is not int or type(key_seed) is not int:
        raise ValueError('seed and key_seed must be integers')
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    if check is not None:
        check()
    sample_rng = np.random.Generator(np.random.PCG64(seed))
    key_rng = np.random.Generator(np.random.PCG64(key_seed))
    total = 2 * size
    labels = np.zeros((total, 1), dtype=np.float32)
    labels[:size, 0] = 1.0
    sample_rng.shuffle(labels)
    p1 = _random_words(sample_rng, total)
    p2 = _random_words(sample_rng, total)
    positive = labels[:, 0] > 0.5
    p2 = np.asarray(
        np.where(positive, p1 ^ np.uint64(difference), p2), dtype=np.uint64
    )
    if check is not None:
        check()
    k0 = _random_words(key_rng, total)
    k1 = _random_words(key_rng, total)
    if check is not None:
        check()
    round_keys, whitening = key_schedule_arrays(spec, k0, k1)
    if check is not None:
        check()
    c1 = np.empty(total, dtype=np.uint64)
    c2 = np.empty(total, dtype=np.uint64)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        if check is not None:
            check()
        key_chunk = tuple(key[start:end] for key in round_keys)
        c1[start:end] = encrypt_array_with_keys(
            spec, p1[start:end], key_chunk, whitening[start:end], rounds
        )
        if on_blocks is not None:
            on_blocks(end - start)
        if check is not None:
            check()
        c2[start:end] = encrypt_array_with_keys(
            spec, p2[start:end], key_chunk, whitening[start:end], rounds
        )
        if on_blocks is not None:
            on_blocks(end - start)
    positions = np.arange(BITS - 1, -1, -1, dtype=np.uint64)
    inputs = np.empty((total, 1, 2, BITS), dtype=np.uint8)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        if check is not None:
            check()
        inputs[start:end, 0, 0, :] = (
            (c1[start:end, None] >> positions[None, :]) & np.uint64(1)
        ).astype(np.uint8)
        inputs[start:end, 0, 1, :] = (
            (c2[start:end, None] >> positions[None, :]) & np.uint64(1)
        ).astype(np.uint8)
    return CiphertextPairDataset(
        inputs=inputs,
        labels=labels.astype(np.float32, copy=False),
        rounds=rounds,
        difference=difference,
    )


def linear_backstep_inputs(
    spec: UknitStructure, inputs: InputBits, rounds: int
) -> InputBits:
    """Apply the public inverse of the last linear layer to diff-bit inputs."""
    if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError('rounds must be in [1, 12]')
    if (not isinstance(inputs, np.ndarray) or inputs.ndim != 2
            or inputs.shape[1] != BITS or inputs.dtype != np.uint8
            or not bool(np.isin(inputs, (0, 1)).all())):
        raise ValueError('inputs must be a binary [N,64] uint8 array')
    if rounds == ROUNDS:
        return inputs.copy()
    backed = np.zeros_like(inputs)
    for output_bit, row in enumerate(spec.inverse_rows[rounds - 1]):
        backed[:, output_bit] = (
            inputs[:, row[0]] ^ inputs[:, row[1]] ^ inputs[:, row[2]]
        )
    return backed


def make_pair_dataset(
    spec: UknitStructure,
    *,
    rounds: int,
    difference: int,
    size: int,
    seed: int,
    key: int,
) -> PairDataset:
    if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError('rounds must be in [1, 12]')
    if type(difference) is not int or not 0 < difference < (1 << BITS):
        raise ValueError('difference must be a nonzero 64-bit integer')
    if type(size) is not int or size <= 0:
        raise ValueError('size must be a positive integer')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    if type(key) is not int or not 0 <= key <= KEY_MASK:
        raise ValueError('key must be a 128-bit integer')
    rng = random.Random(seed)
    positives: list[int] = []
    negatives: list[int] = []
    for _ in range(size):
        p1 = rng.getrandbits(BITS)
        p2 = p1 ^ difference
        c1 = encrypt_block(spec, p1, key, rounds=rounds)
        c2 = encrypt_block(spec, p2, key, rounds=rounds)
        positives.append(c1 ^ c2)
        n1 = rng.getrandbits(BITS)
        n2 = rng.getrandbits(BITS)
        nc1 = encrypt_block(spec, n1, key, rounds=rounds)
        nc2 = encrypt_block(spec, n2, key, rounds=rounds)
        negatives.append(nc1 ^ nc2)
    values = positives + negatives
    labels_list = [1.0] * size + [0.0] * size
    order = list(range(2 * size))
    rng.shuffle(order)
    shuffled_values = [values[index] for index in order]
    shuffled_labels = [labels_list[index] for index in order]
    array = np.asarray(shuffled_values, dtype=np.uint64)
    bit_positions = np.arange(BITS, dtype=np.uint64)
    inputs = ((array[:, None] >> bit_positions[None, :]) & 1).astype(np.uint8)
    labels = np.asarray(shuffled_labels, dtype=np.float32)
    return PairDataset(
        inputs=inputs,
        labels=labels,
        rounds=rounds,
        difference=difference,
        key=key,
    )
