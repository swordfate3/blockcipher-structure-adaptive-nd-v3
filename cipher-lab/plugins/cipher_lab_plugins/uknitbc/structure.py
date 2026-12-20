"""uKNIT-BC reference implementation and structure validation.

The cipher is the public uKNIT-BC algorithm from Hu, Khairallah, Peyrin and
Tan, IACR ePrint 2024/1962. Parameter tables come from the official repository
at https://github.com/syllab-ntu/UKNIT.git (commit f6493014...), converted to
internal LSB-first bit and nibble indices.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from cipher_lab_plugins.uknitbc.tables import (
    INVERSE_ROWS,
    LINEAR_ROWS,
    LLFSR_TABLE,
    NIBBLE_PERM,
    SBOXES,
    SOURCE_COMMIT,
    SOURCE_REPOSITORY,
)

BITS = 64
NIBBLES = 16
ROUNDS = 12
LINEAR_ROUNDS = 11
KEY_BITS = 128
WORD_MASK = (1 << BITS) - 1
KEY_MASK = (1 << KEY_BITS) - 1

LRow = tuple[int, int, int]
LRowTuple = tuple[LRow, ...]
MatrixRows = tuple[int, ...]


@dataclass(frozen=True)
class UknitStructure:
    sboxes: tuple[tuple[tuple[int, ...], ...], ...]
    inv_sboxes: tuple[tuple[tuple[int, ...], ...], ...]
    linear_rows: tuple[LRowTuple, ...]
    inverse_rows: tuple[LRowTuple, ...]
    nibble_perm: tuple[int, ...]
    lfsr_table: tuple[int, ...]
    source_repository: str = SOURCE_REPOSITORY
    source_commit: str = SOURCE_COMMIT


@dataclass(frozen=True)
class UknitValidation:
    sbox_permutation: bool
    inverse_sbox_consistent: bool
    distinct_sboxes: int
    linear_row_weights_ok: bool
    linear_col_weights_ok: bool
    inverse_row_weights_ok: bool
    linear_ranks: tuple[int, ...]
    inverse_ranks: tuple[int, ...]
    inverse_matches_forward: tuple[bool, ...]
    nibble_permutation: bool
    lfsr_permutation: bool


@dataclass(frozen=True)
class DiffusionReport:
    per_round_min: tuple[int, ...]
    per_round_max: tuple[int, ...]
    target_support_sizes: tuple[int, ...]
    full_diffusion_round: int | None


def _is_permutation(values: tuple[int, ...], size: int) -> bool:
    return len(values) == size and sorted(values) == list(range(size))


def _validate_rows(rows: MatrixRows, width: int) -> None:
    if width <= 0:
        raise ValueError('width must be positive')
    limit = 1 << width
    if any(type(row) is not int or not 0 <= row < limit for row in rows):
        raise ValueError('matrix rows must fit the width')


def apply_matrix(value: int, rows: MatrixRows, width: int = BITS) -> int:
    if type(value) is not int or value < 0 or value >= (1 << width):
        raise ValueError('value does not fit matrix width')
    if not rows:
        raise ValueError('matrix rows must be nonempty')
    _validate_rows(rows, width)
    out = 0
    for index, row in enumerate(rows):
        if (row & value).bit_count() & 1:
            out |= 1 << index
    return out


def gf2_rank(rows: MatrixRows, width: int) -> int:
    _validate_rows(rows, width)
    basis = [0] * width
    rank = 0
    for raw in rows:
        value = raw
        while value:
            pivot = value.bit_length() - 1
            if basis[pivot]:
                value ^= basis[pivot]
            else:
                basis[pivot] = value
                rank += 1
                break
    return rank


def gf2_inverse(rows: MatrixRows, width: int = BITS) -> MatrixRows:
    if len(rows) != width:
        raise ValueError('matrix must be square')
    _validate_rows(rows, width)
    mask = (1 << width) - 1
    augmented = [
        (rows[i] & mask) | (1 << (width + i))
        for i in range(width)
    ]
    for col in range(width):
        pivot = next((r for r in range(col, width) if (augmented[r] >> col) & 1), None)
        if pivot is None:
            raise ValueError('matrix is singular over GF(2)')
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        pivot_row = augmented[col]
        for r in range(width):
            if r != col and ((augmented[r] >> col) & 1):
                augmented[r] ^= pivot_row
    if any(((augmented[i] & mask) != (1 << i)) for i in range(width)):
        raise ValueError('Gauss-Jordan residual is not identity')
    return tuple((augmented[i] >> width) & mask for i in range(width))


def _matrix_product(a: MatrixRows, b: MatrixRows) -> MatrixRows:
    result: list[int] = []
    for row in a:
        value = 0
        bits = row
        while bits:
            lowest = bits & -bits
            index = lowest.bit_length() - 1
            value ^= b[index]
            bits &= bits - 1
        result.append(value)
    return tuple(result)


def _is_identity(rows: MatrixRows) -> bool:
    return all(row == (1 << index) for index, row in enumerate(rows))


def _row_masks(rows: LRowTuple) -> MatrixRows:
    return tuple((1 << row[0]) | (1 << row[1]) | (1 << row[2]) for row in rows)


def build_structure(
    *,
    sboxes: tuple[tuple[tuple[int, ...], ...], ...] = SBOXES,
    linear_rows: tuple[LRowTuple, ...] = LINEAR_ROWS,
    inverse_rows: tuple[LRowTuple, ...] = INVERSE_ROWS,
    nibble_perm: tuple[int, ...] = NIBBLE_PERM,
    lfsr_table: tuple[int, ...] = LLFSR_TABLE,
) -> UknitStructure:
    if len(sboxes) != ROUNDS:
        raise ValueError('structure must have 12 S-box rounds')
    if len(linear_rows) != LINEAR_ROUNDS or len(inverse_rows) != LINEAR_ROUNDS:
        raise ValueError('structure must have 11 linear layers')
    if not _is_permutation(nibble_perm, NIBBLES):
        raise ValueError('nibble permutation must permute 0..15')
    if not _is_permutation(lfsr_table, NIBBLES):
        raise ValueError('LFSR table must permute 0..15')
    inv_sboxes: list[tuple[tuple[int, ...], ...]] = []
    for round_tables in sboxes:
        if len(round_tables) != NIBBLES:
            raise ValueError('each round must have 16 S-boxes')
        round_inverse: list[tuple[int, ...]] = []
        for table in round_tables:
            if not _is_permutation(table, NIBBLES):
                raise ValueError('each S-box must be a permutation of 0..15')
            inverse = [0] * NIBBLES
            for value, mapped in enumerate(table):
                inverse[mapped] = value
            round_inverse.append(tuple(inverse))
        inv_sboxes.append(tuple(round_inverse))
    for rows in (*linear_rows, *inverse_rows):
        if len(rows) != BITS:
            raise ValueError('each linear layer must have 64 rows')
        for row in rows:
            if (len(row) != 3 or len(set(row)) != 3
                    or any(type(col) is not int or not 0 <= col < BITS for col in row)):
                raise ValueError('each linear row must contain 3 distinct bit indices')
    return UknitStructure(
        sboxes=sboxes,
        inv_sboxes=tuple(inv_sboxes),
        linear_rows=linear_rows,
        inverse_rows=inverse_rows,
        nibble_perm=nibble_perm,
        lfsr_table=lfsr_table,
    )


@lru_cache(maxsize=1)
def default_structure() -> UknitStructure:
    return build_structure()


def validate_structure(spec: UknitStructure) -> UknitValidation:
    row_weights_ok = all(
        len(row) == 3 and len(set(row)) == 3
        and all(0 <= col < BITS for col in row)
        for rows in spec.linear_rows
        for row in rows
    )
    inverse_weights_ok = all(
        len(row) == 3 and len(set(row)) == 3
        and all(0 <= col < BITS for col in row)
        for rows in spec.inverse_rows
        for row in rows
    )
    col_weights_ok = True
    for rows in spec.linear_rows:
        counts = [0] * BITS
        for row in rows:
            for col in row:
                if 0 <= col < BITS:
                    counts[col] += 1
        if any(count != 3 for count in counts):
            col_weights_ok = False
    ranks = tuple(gf2_rank(_row_masks(rows), BITS) for rows in spec.linear_rows)
    inverse_ranks = tuple(gf2_rank(_row_masks(rows), BITS) for rows in spec.inverse_rows)
    inverse_matches = tuple(
        _is_identity(_matrix_product(_row_masks(fwd), _row_masks(inv)))
        and _is_identity(_matrix_product(_row_masks(inv), _row_masks(fwd)))
        for fwd, inv in zip(spec.linear_rows, spec.inverse_rows, strict=True)
    )
    sbox_permutation = all(
        _is_permutation(table, NIBBLES) for round_tables in spec.sboxes for table in round_tables
    )
    inverse_sbox_consistent = all(
        len(inverse) == NIBBLES
        and all(inverse[table[value]] == value for value in range(NIBBLES))
        for round_tables, inverse_rounds in zip(
            spec.sboxes, spec.inv_sboxes, strict=True
        )
        for table, inverse in zip(round_tables, inverse_rounds, strict=True)
    )
    distinct = len({
        table for round_tables in spec.sboxes for table in round_tables
    })
    return UknitValidation(
        sbox_permutation=sbox_permutation,
        inverse_sbox_consistent=inverse_sbox_consistent,
        distinct_sboxes=distinct,
        linear_row_weights_ok=row_weights_ok,
        linear_col_weights_ok=col_weights_ok,
        inverse_row_weights_ok=inverse_weights_ok,
        linear_ranks=ranks,
        inverse_ranks=inverse_ranks,
        inverse_matches_forward=inverse_matches,
        nibble_permutation=_is_permutation(spec.nibble_perm, NIBBLES),
        lfsr_permutation=_is_permutation(spec.lfsr_table, NIBBLES),
    )


def llfsr_nibble(nibble: int) -> int:
    if type(nibble) is not int or not 0 <= nibble < 16:
        raise ValueError('nibble must be in [0, 15]')
    x0 = nibble & 1
    x1 = (nibble >> 1) & 1
    x2 = (nibble >> 2) & 1
    x3 = (nibble >> 3) & 1
    # (x3 || x2 || x1 || x0) -> (x2 || x1 || x0 || x3 XOR x2)
    return (x2 << 3) | (x1 << 2) | (x0 << 1) | (x3 ^ x2)


def _llfsr_word(word: int, table: tuple[int, ...]) -> int:
    out = 0
    for nibble in range(NIBBLES):
        out |= table[(word >> (4 * nibble)) & 0xF] << (4 * nibble)
    return out


def _key_diffusion(word: int) -> int:
    out = word
    for base in (0, 4, 8, 12):
        low = (word >> (4 * base)) & 0xF
        high = (word >> (4 * (base + 3))) & 0xF
        out = (out & ~(0xF << (4 * base))) | ((low ^ high) << (4 * base))
    return out


def _permute_nibbles(word: int, perm: tuple[int, ...]) -> int:
    out = 0
    for nibble, source in enumerate(perm):
        out |= ((word >> (4 * source)) & 0xF) << (4 * nibble)
    return out


def key_schedule(spec: UknitStructure, key: int) -> tuple[tuple[int, ...], int]:
    if type(key) is not int or not 0 <= key <= KEY_MASK:
        raise ValueError('key must be a 128-bit integer')
    k0 = key >> BITS
    k1 = key & WORD_MASK
    values = [k0, k1]
    tmp0, tmp1 = k0, k1
    for _ in range(2, 13):
        tmp0 = _permute_nibbles(_key_diffusion(tmp0), spec.nibble_perm)
        tmp1 = _permute_nibbles(
            _key_diffusion(_llfsr_word(tmp1, spec.lfsr_table)), spec.nibble_perm
        )
        values.append(tmp0 ^ tmp1)
    return tuple(values[r - 1] for r in range(1, 13)), values[12]


def _sub_layer(spec: UknitStructure, state: int, round_number: int) -> int:
    out = 0
    tables = spec.sboxes[round_number - 1]
    for nibble in range(NIBBLES):
        value = (state >> (4 * nibble)) & 0xF
        out |= tables[nibble][value] << (4 * nibble)
    return out


def _inv_sub_layer(spec: UknitStructure, state: int, round_number: int) -> int:
    out = 0
    tables = spec.inv_sboxes[round_number - 1]
    for nibble in range(NIBBLES):
        value = (state >> (4 * nibble)) & 0xF
        out |= tables[nibble][value] << (4 * nibble)
    return out


def _linear_layer(spec: UknitStructure, state: int, round_number: int) -> int:
    out = 0
    for output_bit, row in enumerate(spec.linear_rows[round_number - 1]):
        bit = ((state >> row[0]) ^ (state >> row[1]) ^ (state >> row[2])) & 1
        out |= bit << output_bit
    return out


def _inv_linear_layer(spec: UknitStructure, state: int, round_number: int) -> int:
    out = 0
    for output_bit, row in enumerate(spec.inverse_rows[round_number - 1]):
        bit = ((state >> row[0]) ^ (state >> row[1]) ^ (state >> row[2])) & 1
        out |= bit << output_bit
    return out


def encrypt_block(
    spec: UknitStructure, plaintext: int, key: int, rounds: int = ROUNDS
) -> int:
    if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError('rounds must be in [1, 12]')
    if type(plaintext) is not int or not 0 <= plaintext <= WORD_MASK:
        raise ValueError('plaintext must be a 64-bit integer')
    round_keys, whitening = key_schedule(spec, key)
    state = plaintext
    for round_number in range(1, rounds + 1):
        state ^= round_keys[round_number - 1]
        state = _sub_layer(spec, state, round_number)
        if round_number < ROUNDS:
            state = _linear_layer(spec, state, round_number)
    if rounds == ROUNDS:
        state ^= whitening
    return state


def decrypt_block(spec: UknitStructure, ciphertext: int, key: int) -> int:
    if type(ciphertext) is not int or not 0 <= ciphertext <= WORD_MASK:
        raise ValueError('ciphertext must be a 64-bit integer')
    round_keys, whitening = key_schedule(spec, key)
    state = ciphertext ^ whitening
    state = _inv_sub_layer(spec, state, ROUNDS)
    state ^= round_keys[ROUNDS - 1]
    for round_number in range(ROUNDS - 1, 0, -1):
        state = _inv_linear_layer(spec, state, round_number)
        state = _inv_sub_layer(spec, state, round_number)
        state ^= round_keys[round_number - 1]
    return state


def _sbox_dependencies(table: tuple[int, ...]) -> tuple[int, ...]:
    deps = [0] * 4
    for value in range(16):
        for input_bit in range(4):
            diff = table[value] ^ table[value ^ (1 << input_bit)]
            if diff:
                for output_bit in range(4):
                    if (diff >> output_bit) & 1:
                        deps[output_bit] |= 1 << input_bit
    return tuple(deps)


def diffusion_report(spec: UknitStructure, target_bit: int = 0) -> DiffusionReport:
    if type(target_bit) is not int or not 0 <= target_bit < BITS:
        raise ValueError('target_bit must be in [0, 63]')
    supports = [1 << bit for bit in range(BITS)]
    per_round_min: list[int] = []
    per_round_max: list[int] = []
    target_sizes: list[int] = []
    full_round: int | None = None
    for round_number in range(1, ROUNDS + 1):
        after_s = [0] * BITS
        for nibble in range(NIBBLES):
            table = spec.sboxes[round_number - 1][nibble]
            deps = _sbox_dependencies(table)
            for output_bit in range(4):
                support = 0
                for input_bit in range(4):
                    if (deps[output_bit] >> input_bit) & 1:
                        support |= supports[4 * nibble + input_bit]
                after_s[4 * nibble + output_bit] = support
        if round_number < ROUNDS:
            supports = [
                after_s[row[0]] | after_s[row[1]] | after_s[row[2]]
                for row in spec.linear_rows[round_number - 1]
            ]
        else:
            supports = after_s
        sizes = [support.bit_count() for support in supports]
        per_round_min.append(min(sizes))
        per_round_max.append(max(sizes))
        target_sizes.append(sizes[target_bit])
        if full_round is None and min(sizes) == BITS:
            full_round = round_number
    return DiffusionReport(
        per_round_min=tuple(per_round_min),
        per_round_max=tuple(per_round_max),
        target_support_sizes=tuple(target_sizes),
        full_diffusion_round=full_round,
    )
