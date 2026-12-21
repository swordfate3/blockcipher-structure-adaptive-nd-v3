"""Artificial-bit checks for cross-family unified input representations."""
from __future__ import annotations

from random import Random

import pytest
import torch


def _bits_from_int(value: int, width: int) -> list[int]:
    return [int(bit) for bit in f'{value:0{width}b}']


def test_permutations_are_bijections_and_match_existing_coordinates() -> None:
    from cipher_lab_plugins.cross_rep.representations import (
        column_scan_permutation,
        present_bit_permutation,
        validate_permutation,
    )

    from cipher_lab.present_public import PRESENT_P_LAYER

    present_perm = present_bit_permutation()
    col_perm = column_scan_permutation()
    assert len(present_perm) == 64 and sorted(present_perm) == list(range(64))
    assert len(col_perm) == 64 and sorted(col_perm) == list(range(64))

    p = PRESENT_P_LAYER.source_to_destination
    assert present_perm == tuple(63 - p[63 - i] for i in range(64))
    expected_col = tuple(
        4 * (4 * row + col) + bit
        for col in range(4) for row in range(4) for bit in range(4)
    )
    assert col_perm == expected_col
    assert validate_permutation(present_perm) == present_perm

    for bad in (
        present_perm[:-1],
        (0, 0) + tuple(range(2, 64)),
        (False,) + tuple(range(1, 64)),
        (-1,) + tuple(range(1, 64)),
        tuple(range(63)) + (64,),
        list(range(64)),
    ):
        with pytest.raises(ValueError, match='INVALID_REPRESENTATION_PERMUTATION'):
            validate_permutation(bad)


def test_r0_r0plus_r1_r2_r3_exact_mappings_on_artificial_words() -> None:
    from cipher_lab_plugins.cross_rep.representations import (
        column_scan_permutation,
        encode_representation,
        present_bit_permutation,
    )

    from cipher_lab.representations.feistel_pair import features as feistel_features

    rng = Random(20261221)
    rows = [1 << i for i in range(128)] + [rng.getrandbits(128) for _ in range(16)]
    bits = torch.tensor(
        [_bits_from_int(x, 128) for x in rows], dtype=torch.float32
    ).reshape(-1, 1, 2, 64)
    snapshot = bits.clone()

    # R0: raw [B, 2, 64]
    r0 = encode_representation(bits, 'R0')
    assert r0.shape == (len(rows), 2, 64) and r0.dtype == torch.float32
    assert torch.equal(r0, bits[:, 0])

    # R0+: raw + XOR [B, 3, 64]
    r0p = encode_representation(bits, 'R0+')
    assert r0p.shape == (len(rows), 3, 64) and r0p.dtype == torch.float32
    expected_xor = (bits[:, 0, 0] != bits[:, 0, 1]).float().unsqueeze(1)
    assert torch.equal(r0p, torch.cat((bits[:, 0], expected_xor), dim=1))

    # R1: PRESENT bit permutation and column scan
    for perm in (present_bit_permutation(), column_scan_permutation()):
        r1 = encode_representation(bits, 'R1', permutation=perm)
        assert r1.shape == (len(rows), 3, 64) and r1.dtype == torch.float32
        idx = torch.tensor(perm, dtype=torch.long)
        assert torch.equal(r1, r0p.index_select(-1, idx))

    # R2: word-aligned [B, 6, 32]
    r2 = encode_representation(bits, 'R2')
    assert r2.shape == (len(rows), 6, 32) and r2.dtype == torch.float32
    feistel_zero = feistel_features(bits, (1, 8, 2), 'A')
    assert torch.equal(r2, feistel_zero[:, :6, :])

    # R3 without rotations: zero 7th channel [B, 7, 32]
    r3_zero = encode_representation(bits, 'R3')
    assert r3_zero.shape == (len(rows), 7, 32) and r3_zero.dtype == torch.float32
    assert torch.equal(r3_zero, feistel_zero)

    # R3 with Feistel rotations: exact match to feistel_pair.features mode B
    for rotations in ((1, 8, 2), (0, 5, 1)):
        r3_feistel = encode_representation(bits, 'R3', rotations=rotations)
        assert r3_feistel.shape == (len(rows), 7, 32) and r3_feistel.dtype == torch.float32
        assert torch.equal(r3_feistel, feistel_features(bits, rotations, 'B'))

    # Input bits must remain untouched.
    assert torch.equal(bits, snapshot)


def test_invalid_representation_calls_rejected() -> None:
    from cipher_lab_plugins.cross_rep.representations import (
        column_scan_permutation,
        encode_representation,
        representation_identity,
    )

    bits = torch.zeros(2, 1, 2, 64, dtype=torch.float32)
    perm = column_scan_permutation()

    with pytest.raises(ValueError):
        encode_representation(bits, 'R0', permutation=perm)
    with pytest.raises(ValueError):
        encode_representation(bits, 'R0+', rotations=(1, 8, 2))
    with pytest.raises(ValueError):
        encode_representation(bits, 'R1')
    with pytest.raises(ValueError):
        encode_representation(bits, 'R1', permutation=perm, rotations=(1, 8, 2))
    with pytest.raises(ValueError):
        encode_representation(bits, 'R2', permutation=perm)
    with pytest.raises(ValueError):
        encode_representation(bits, 'R3', permutation=perm)
    with pytest.raises(ValueError):
        encode_representation(bits.double(), 'R0')
    with pytest.raises(ValueError):
        encode_representation(bits[:, :, :, :-1], 'R0')

    id_r0 = representation_identity('R0')
    id_r1 = representation_identity('R1', permutation=perm)
    id_r3_zero = representation_identity('R3')
    id_r3_simon = representation_identity('R3', rotations=(1, 8, 2))
    assert len({id_r0['sha256'], id_r1['sha256'], id_r3_zero['sha256'], id_r3_simon['sha256']}) == 4
    assert id_r0['shape'] == [2, 64]
    assert id_r3_zero['seventh_channel'] == 'zero'
    assert id_r3_simon['seventh_channel'] == 'feistel-branch-diff'
