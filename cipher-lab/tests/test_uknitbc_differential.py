from __future__ import annotations

import numpy as np
import pytest
from cipher_lab_plugins.uknitbc.differential import (
    DIFF_INPUT_INTERNAL,
    DIFF_INPUT_PAPER,
    W0_3_TRAIL,
    CiphertextPairDataset,
    PairDataset,
    encrypt_array,
    encrypt_array_with_keys,
    key_schedule_arrays,
    linear_backstep_inputs,
    make_c0c1_dataset_bulk,
    make_pair_dataset,
    make_pair_dataset_bulk,
    paper_to_internal,
    verify_characteristic,
)
from cipher_lab_plugins.uknitbc.structure import (
    build_structure,
    default_structure,
    encrypt_block,
    key_schedule,
)


def test_w0_3_characteristic_verifies_probability() -> None:
    spec = default_structure()
    check = verify_characteristic(spec, W0_3_TRAIL)
    assert check.active_sboxes == 7
    assert check.total_log2 == 14
    assert check.round_active == (3, 1, 3)
    assert check.round_log2 == (6, 2, 6)
    assert check.linear_propagation_ok is True
    assert DIFF_INPUT_PAPER == 0x000000000F5A0000
    assert DIFF_INPUT_INTERNAL == paper_to_internal(DIFF_INPUT_PAPER)
    assert DIFF_INPUT_INTERNAL == 0x0000A5F000000000


def test_pair_dataset_is_balanced_and_deterministic() -> None:
    spec = default_structure()
    key = 0x0123456789ABCDEF0123456789ABCDEF
    dataset = make_pair_dataset(
        spec, rounds=3, difference=DIFF_INPUT_INTERNAL, size=16, seed=11, key=key
    )
    assert isinstance(dataset, PairDataset)
    assert dataset.inputs.shape == (32, 64)
    assert dataset.inputs.dtype == np.uint8
    assert set(np.unique(dataset.inputs).tolist()) <= {0, 1}
    assert dataset.labels.shape == (32,)
    assert dataset.labels.dtype == np.float32
    assert float(dataset.labels.sum()) == 16.0
    assert dataset.rounds == 3
    assert dataset.difference == DIFF_INPUT_INTERNAL
    again = make_pair_dataset(
        spec, rounds=3, difference=DIFF_INPUT_INTERNAL, size=16, seed=11, key=key
    )
    assert np.array_equal(dataset.inputs, again.inputs)
    assert np.array_equal(dataset.labels, again.labels)
    with pytest.raises(ValueError):
        make_pair_dataset(
            spec, rounds=3, difference=0, size=16, seed=11, key=key
        )
    with pytest.raises(ValueError):
        make_pair_dataset(
            spec, rounds=3, difference=DIFF_INPUT_INTERNAL, size=0, seed=11, key=key
        )


def test_key_schedule_arrays_honours_custom_lfsr_table() -> None:
    spec = build_structure(lfsr_table=tuple(range(16)))
    k0 = np.asarray([0, 1], dtype=np.uint64)
    k1 = np.asarray([0, 1], dtype=np.uint64)
    round_keys, whitening = key_schedule_arrays(spec, k0, k1)
    for i in range(2):
        scalar_keys, scalar_white = key_schedule(spec, (int(k0[i]) << 64) | int(k1[i]))
        assert all(int(round_keys[r][i]) == scalar_keys[r] for r in range(12))
        assert int(whitening[i]) == scalar_white


def test_c0c1_dataset_bulk_matches_scalar_encoding() -> None:
    spec = default_structure()
    size = 4
    total = 2 * size
    seed, key_seed = 31, 43
    dataset = make_c0c1_dataset_bulk(
        spec, rounds=4, difference=DIFF_INPUT_INTERNAL,
        size=size, seed=seed, key_seed=key_seed,
    )
    sample_rng = np.random.Generator(np.random.PCG64(seed))
    key_rng = np.random.Generator(np.random.PCG64(key_seed))
    labels = np.zeros((total, 1), dtype=np.float32)
    labels[:size, 0] = 1.0
    sample_rng.shuffle(labels)
    p1 = sample_rng.integers(0, 2**64, size=total, dtype=np.uint64)
    p2 = sample_rng.integers(0, 2**64, size=total, dtype=np.uint64)
    p2 = np.where(labels[:, 0] > 0.5, p1 ^ np.uint64(DIFF_INPUT_INTERNAL), p2)
    k0 = key_rng.integers(0, 2**64, size=total, dtype=np.uint64)
    k1 = key_rng.integers(0, 2**64, size=total, dtype=np.uint64)
    positions = np.arange(63, -1, -1, dtype=np.uint64)
    for i in range(total):
        key = (int(k0[i]) << 64) | int(k1[i])
        c1 = encrypt_block(spec, int(p1[i]), key, rounds=4)
        c2 = encrypt_block(spec, int(p2[i]), key, rounds=4)
        expected1 = ((np.uint64(c1) >> positions) & np.uint64(1)).astype(np.uint8)
        expected2 = ((np.uint64(c2) >> positions) & np.uint64(1)).astype(np.uint8)
        assert np.array_equal(dataset.inputs[i, 0, 0], expected1)
        assert np.array_equal(dataset.inputs[i, 0, 1], expected2)
    assert np.array_equal(dataset.labels, labels)


def test_linear_backstep_inverts_last_linear_layer() -> None:
    spec = default_structure()
    dataset = make_pair_dataset(
        spec,
        rounds=3,
        difference=DIFF_INPUT_INTERNAL,
        size=8,
        seed=17,
        key=0x0123456789ABCDEF0123456789ABCDEF,
    )
    backed = linear_backstep_inputs(spec, dataset.inputs, rounds=3)
    assert backed.shape == dataset.inputs.shape
    assert backed.dtype == dataset.inputs.dtype
    restored = np.zeros_like(backed)
    rows = spec.linear_rows[2]
    for bit, row in enumerate(rows):
        restored[:, bit] = backed[:, row[0]] ^ backed[:, row[1]] ^ backed[:, row[2]]
    assert np.array_equal(restored, dataset.inputs)
    identity = linear_backstep_inputs(spec, dataset.inputs, rounds=12)
    assert np.array_equal(identity, dataset.inputs)
    with pytest.raises(ValueError):
        linear_backstep_inputs(spec, dataset.inputs[:, :63], rounds=3)


def test_encrypt_array_matches_scalar_reference() -> None:
    spec = default_structure()
    rng = np.random.default_rng(123)
    plaintexts = rng.integers(0, 2**64, size=32, dtype=np.uint64)
    key = 0x0123456789ABCDEF0123456789ABCDEF
    for rounds in (1, 3, 4, 12):
        got = encrypt_array(spec, plaintexts, key, rounds=rounds)
        expected = np.asarray(
            [encrypt_block(spec, int(p), key, rounds=rounds) for p in plaintexts],
            dtype=np.uint64,
        )
        assert np.array_equal(got, expected)
    with pytest.raises(ValueError):
        encrypt_array(spec, plaintexts.astype(np.uint32), key)


def test_per_key_schedule_and_array_encryption_match_scalar() -> None:
    spec = default_structure()
    keys = [
        0x0123456789ABCDEF0123456789ABCDEF,
        0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF,
        0xFEDCBA98765432100123456789ABCDEF,
        0x00000000000000000000000000000001,
    ]
    k0 = np.asarray([key >> 64 for key in keys], dtype=np.uint64)
    k1 = np.asarray([key & ((1 << 64) - 1) for key in keys], dtype=np.uint64)
    round_keys, whitening = key_schedule_arrays(spec, k0, k1)
    for i, key in enumerate(keys):
        scalar_keys, scalar_white = key_schedule(spec, key)
        assert all(int(round_keys[r][i]) == scalar_keys[r] for r in range(12))
        assert int(whitening[i]) == scalar_white
    plaintexts = np.asarray(
        [0, 1, 0xFFFFFFFFFFFFFFFF, 0x0123456789ABCDEF], dtype=np.uint64
    )
    for rounds in (1, 3, 4, 12):
        got = encrypt_array_with_keys(spec, plaintexts, round_keys, whitening, rounds)
        expected = np.asarray(
            [encrypt_block(spec, int(p), keys[i], rounds=rounds)
             for i, p in enumerate(plaintexts)],
            dtype=np.uint64,
        )
        assert np.array_equal(got, expected)


def test_c0c1_dataset_bulk_shape_balance_and_determinism() -> None:
    spec = default_structure()
    first = make_c0c1_dataset_bulk(
        spec, rounds=4, difference=DIFF_INPUT_INTERNAL, size=8, seed=31, key_seed=41
    )
    second = make_c0c1_dataset_bulk(
        spec, rounds=4, difference=DIFF_INPUT_INTERNAL, size=8, seed=31, key_seed=41
    )
    assert isinstance(first, CiphertextPairDataset)
    assert first.inputs.shape == (16, 1, 2, 64)
    assert first.inputs.dtype == np.uint8
    assert first.labels.shape == (16, 1)
    assert first.labels.dtype == np.float32
    assert float(first.labels.sum()) == 8.0
    assert np.array_equal(first.inputs, second.inputs)
    assert np.array_equal(first.labels, second.labels)
    assert set(np.unique(first.inputs).tolist()) <= {0, 1}


def test_bulk_pair_dataset_is_balanced_and_deterministic() -> None:
    spec = default_structure()
    key = 0x0123456789ABCDEF0123456789ABCDEF
    first = make_pair_dataset_bulk(
        spec, rounds=4, difference=DIFF_INPUT_INTERNAL, size=32, seed=23, key=key
    )
    second = make_pair_dataset_bulk(
        spec, rounds=4, difference=DIFF_INPUT_INTERNAL, size=32, seed=23, key=key
    )
    assert isinstance(first, PairDataset)
    assert first.inputs.shape == (64, 64)
    assert first.inputs.dtype == np.uint8
    assert first.labels.dtype == np.float32
    assert float(first.labels.sum()) == 32.0
    assert np.array_equal(first.inputs, second.inputs)
    assert np.array_equal(first.labels, second.labels)
    third = make_pair_dataset_bulk(
        spec, rounds=4, difference=DIFF_INPUT_INTERNAL, size=32, seed=24, key=key
    )
    assert not np.array_equal(first.inputs, third.inputs)
