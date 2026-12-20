from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from cipher_lab_plugins.uknitbc.data import (
    BalancedDataset,
    key_from_seed,
    make_balanced_dataset,
)
from cipher_lab_plugins.uknitbc.model import BitHypergraphNet, BitMLP, NibbleMLP
from cipher_lab_plugins.uknitbc.structure import (
    BITS,
    NIBBLES,
    ROUNDS,
    UknitStructure,
    apply_matrix,
    build_structure,
    decrypt_block,
    default_structure,
    diffusion_report,
    encrypt_block,
    gf2_inverse,
    gf2_rank,
    key_schedule,
    llfsr_nibble,
    validate_structure,
)
from torch.nn import functional as F

VECTORS = (
    (0x0000000000000000, 0x00000000000000000000000000000000, 0x034AF0B3C687E424),
    (0x0123456789ABCDEF, 0x0123456789ABCDEF0123456789ABCDEF, 0x7D4EF882C1F42DBA),
    (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF, 0xDB058583DF8F186F),
    (0x1111111111111111, 0xFEDCBA98765432100123456789ABCDEF, 0x7C8DDAF0FEAD3409),
)


def test_official_tables_contract() -> None:
    spec = default_structure()
    assert isinstance(spec, UknitStructure)
    assert spec.source_commit == 'f6493014fb7326cf3fffa2bb642b26cd59650e4f'
    assert len(spec.sboxes) == ROUNDS
    assert all(len(row) == NIBBLES for row in spec.sboxes)
    assert len(spec.linear_rows) == 11
    assert len(spec.inverse_rows) == 11
    checks = validate_structure(spec)
    assert checks.sbox_permutation is True
    assert checks.inverse_sbox_consistent is True
    assert checks.distinct_sboxes == 164
    assert checks.linear_row_weights_ok is True
    assert checks.linear_col_weights_ok is True
    assert checks.inverse_row_weights_ok is True
    assert checks.linear_ranks == (64,) * 11
    assert checks.inverse_ranks == (64,) * 11
    assert checks.inverse_matches_forward == (True,) * 11
    assert checks.nibble_permutation is True
    assert checks.lfsr_permutation is True
    assert all(llfsr_nibble(v) == spec.lfsr_table[v] for v in range(16))
    assert all(
        len(table) == 16 and sorted(table) == list(range(16))
        for round_tables in spec.sboxes
        for table in round_tables
    )


def test_official_test_vectors_and_roundtrip() -> None:
    spec = default_structure()
    for plaintext, key, expected in VECTORS:
        assert encrypt_block(spec, plaintext, key) == expected
        assert decrypt_block(spec, expected, key) == plaintext
        reduced = encrypt_block(spec, plaintext, key, rounds=4)
        assert 0 <= reduced < (1 << BITS)
        assert decrypt_block(spec, encrypt_block(spec, plaintext, key), key) == plaintext

    round_keys, whitening = key_schedule(spec, 0x0123456789ABCDEF0123456789ABCDEF)
    assert round_keys[0] == 0x0123456789ABCDEF
    assert round_keys[1] == 0x0123456789ABCDEF
    assert round_keys[2] == 0x59765A5E0B2F54D3
    assert round_keys[11] == 0x273A442F4CAF5884
    assert whitening == 0xDBDFA62B55D821B4
    round_keys4, whitening4 = key_schedule(
        spec, 0xFEDCBA98765432100123456789ABCDEF
    )
    assert round_keys4[2] == 0x56895551F4D05B2C
    assert round_keys4[11] == 0xD8C54BD043A05884
    assert whitening4 == 0xDBD0A9D4AAD8D1BB

    with pytest.raises(ValueError):
        encrypt_block(spec, 0, 0, rounds=0)
    with pytest.raises(ValueError):
        encrypt_block(spec, 1 << BITS, 0)
    with pytest.raises(ValueError):
        decrypt_block(spec, -1, 0)


def test_gf2_helpers_and_row_validation() -> None:
    rows = (0b101, 0b011)
    assert gf2_rank(rows, 3) == 2
    assert apply_matrix(0b101, rows, 3) == 0b010
    assert gf2_rank((0b101, 0b101), 3) == 1
    square = (0b111, 0b011, 0b001)
    assert gf2_rank(square, 3) == 3
    inverse_rows = gf2_inverse(square, 3)
    for value in range(8):
        assert apply_matrix(apply_matrix(value, square, 3), inverse_rows, 3) == value
    with pytest.raises(ValueError):
        gf2_rank((-1,), 4)
    with pytest.raises(ValueError):
        gf2_inverse((-1, 0, 0, 0), 4)
    with pytest.raises(ValueError):
        apply_matrix(0, (-1,), 4)


def test_validate_structure_detects_corrupted_inverse_and_invalid_inputs() -> None:
    spec = default_structure()
    bad_inverse = list(spec.inverse_rows[0])
    bad_inverse[0], bad_inverse[1] = bad_inverse[1], bad_inverse[0]
    corrupted = replace(
        spec, inverse_rows=(tuple(bad_inverse), *spec.inverse_rows[1:])
    )
    assert validate_structure(corrupted).inverse_matches_forward[0] is False

    bad_sboxes = tuple(tuple((0,) * 16 for _ in range(NIBBLES)) for _ in range(ROUNDS))
    first_rows = list(spec.linear_rows[0])
    first_rows[0] = (0, 0, 1)
    bad_linear = (tuple(first_rows), *spec.linear_rows[1:])
    with pytest.raises(ValueError):
        build_structure(sboxes=bad_sboxes)
    with pytest.raises(ValueError):
        build_structure(linear_rows=bad_linear)
    with pytest.raises(ValueError):
        build_structure(nibble_perm=(0,) * NIBBLES)
    with pytest.raises(ValueError):
        build_structure(lfsr_table=(0,) * NIBBLES)


def test_diffusion_report_is_monotone_and_complete() -> None:
    spec = default_structure()
    report = diffusion_report(spec, target_bit=0)
    assert len(report.per_round_min) == ROUNDS
    assert len(report.per_round_max) == ROUNDS
    assert len(report.target_support_sizes) == ROUNDS
    assert all(0 < size <= BITS for size in report.per_round_min)
    assert all(report.per_round_min[i] <= report.per_round_max[i] for i in range(ROUNDS))
    assert all(
        report.per_round_max[i] <= report.per_round_max[i + 1]
        for i in range(ROUNDS - 1)
    )
    assert all(
        report.target_support_sizes[i] <= report.target_support_sizes[i + 1]
        for i in range(ROUNDS - 1)
    )
    assert report.full_diffusion_round == 3


def test_balanced_dataset_is_deterministic_and_balanced() -> None:
    spec = default_structure()
    key = key_from_seed(20261219)
    assert 0 <= key < (1 << 128)
    dataset = make_balanced_dataset(
        spec, rounds=2, target_bit=3, size=64, seed=101, key=key
    )
    assert isinstance(dataset, BalancedDataset)
    assert dataset.inputs.shape == (64, 64)
    assert dataset.inputs.dtype == np.uint8
    assert set(np.unique(dataset.inputs).tolist()) <= {0, 1}
    assert dataset.labels.shape == (64,)
    assert dataset.labels.dtype == np.float32
    assert float(dataset.labels.sum()) == 32.0
    assert dataset.rounds == 2 and dataset.target_bit == 3 and dataset.key == key

    again = make_balanced_dataset(
        spec, rounds=2, target_bit=3, size=64, seed=101, key=key
    )
    assert np.array_equal(dataset.inputs, again.inputs)
    assert np.array_equal(dataset.labels, again.labels)

    validation = make_balanced_dataset(
        spec, rounds=2, target_bit=3, size=64, seed=101, key=key_from_seed(20261220)
    )
    assert validation.key != key
    assert not np.array_equal(dataset.inputs, validation.inputs)
    with pytest.raises(ValueError):
        make_balanced_dataset(spec, rounds=2, target_bit=3, size=63, seed=1, key=key)


def test_models_construct_and_validate_arguments() -> None:
    spec = default_structure()
    models = [
        BitMLP(input_width=64, hidden=16),
        NibbleMLP(d_model=8, hidden=16),
        BitHypergraphNet(spec, rounds=2, target_bit=0, d_model=8, hidden=16),
    ]
    assert all(sum(p.numel() for p in model.parameters()) > 0 for model in models)
    with pytest.raises(ValueError):
        BitHypergraphNet(spec, rounds=2, target_bit=64, d_model=8, hidden=16)
    with pytest.raises(ValueError):
        BitHypergraphNet(spec, rounds=0, target_bit=0, d_model=8, hidden=16)
    with pytest.raises(ValueError):
        BitHypergraphNet(spec, rounds=2, target_bit=0, d_model=0, hidden=16)


@pytest.mark.science
def test_models_numeric_gate() -> None:
    spec = default_structure()
    dataset = make_balanced_dataset(
        spec, rounds=2, target_bit=0, size=16, seed=5, key=key_from_seed(7)
    )
    x = torch.from_numpy(dataset.inputs.astype(np.float32))
    y = torch.from_numpy(dataset.labels)

    models = [
        BitMLP(input_width=64, hidden=16),
        NibbleMLP(d_model=8, hidden=16),
        BitHypergraphNet(spec, rounds=2, target_bit=0, d_model=8, hidden=16),
    ]
    for model in models:
        model.train()
        logits = model(x)
        assert logits.shape == (16,)
        assert bool(logits.isfinite().all())
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()  # type: ignore[no-untyped-call]  # PyTorch stub
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads
        assert any(bool(g.abs().sum() > 0) for g in grads)
        model.zero_grad(set_to_none=True)

    with pytest.raises(ValueError):
        BitHypergraphNet(spec, rounds=2, target_bit=0, d_model=8, hidden=16)(x[:, :63])
    with pytest.raises(ValueError):
        BitMLP(input_width=64, hidden=16)(torch.zeros((2, 63)))
