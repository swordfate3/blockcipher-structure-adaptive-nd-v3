from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cipher_agent.schemas.cipher_spec import (
    CipherFamily,
    CipherSpecIR,
    FinalRoundSpec,
    SandboxVerificationReport,
    VerifiedCipherArtifact,
    WordLayout,
)
from cipher_agent.schemas.representation import RepresentationSpec, TopologyDiagnosis
from cipher_agent.topology import (
    bit_positions_for_representation,
    compute_cov_score,
    diagnose_and_plan_representations,
    load_cipher_module,
    trace_final_round_topology,
    verify_key_cancelling_derived_channel,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_ARX_MODULE_SOURCE = '''\
from __future__ import annotations

import numpy as np

BLOCK_BITS = 64
KEY_BYTES = 8
ROTS = (0, 3, 5, 0)


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    if len(master_key) != KEY_BYTES:
        raise ValueError("master_key must be 8 bytes")
    state = int.from_bytes(master_key, "big")
    keys: list[int] = []
    for round_idx in range(total_rounds):
        state = ((state << 7) | (state >> 57)) & ((1 << 64) - 1)
        state = (state + 0x9E3779B97F4A7C15 + round_idx) & ((1 << 64) - 1)
        keys.append(state)
    return keys


def _to_int(word_bits: np.ndarray) -> np.ndarray:
    shifts = np.arange(15, -1, -1, dtype=np.int64)
    return (word_bits.astype(np.int64) << shifts).sum(axis=1)


def _to_bits(values: np.ndarray) -> np.ndarray:
    shifts = np.arange(15, -1, -1, dtype=np.int64)
    return ((values[:, None] >> shifts) & 1).astype(np.uint8)


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != BLOCK_BITS:
        raise ValueError("state must have shape (N, 64)")
    words = [_to_int(arr[:, 16 * idx : 16 * (idx + 1)]) for idx in range(4)]
    mask = 0xFFFF
    key = int(round_key) & mask
    sums = [
        (words[0] + words[1]) & mask,
        (words[1] + words[2] + key) & mask,
        (words[2] + words[3]) & mask,
        words[0],
    ]
    rotated = [
        np.roll(_to_bits(value), -ROTS[idx], axis=1)
        for idx, value in enumerate(sums)
    ]
    return np.concatenate(rotated, axis=1).astype(np.uint8)
'''

_FEISTEL_MODULE_SOURCE = '''\
from __future__ import annotations

import numpy as np

BLOCK_BITS = 32
KEY_BYTES = 4
HALF = 16


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    if len(master_key) != KEY_BYTES:
        raise ValueError("master_key must be 4 bytes")
    state = int.from_bytes(master_key, "big")
    keys: list[int] = []
    for round_idx in range(total_rounds):
        state = ((state << 5) | (state >> 27)) & 0xFFFFFFFF
        state = (state + 0x9E3779B9 + round_idx) & 0xFFFFFFFF
        keys.append(state & 0xFFFF)
    return keys


def _to_int(word_bits: np.ndarray) -> np.ndarray:
    shifts = np.arange(HALF - 1, -1, -1, dtype=np.int64)
    return (word_bits.astype(np.int64) << shifts).sum(axis=1)


def _to_bits(values: np.ndarray) -> np.ndarray:
    shifts = np.arange(HALF - 1, -1, -1, dtype=np.int64)
    return ((values[:, None] >> shifts) & 1).astype(np.uint8)


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != BLOCK_BITS:
        raise ValueError("state must have shape (N, 32)")
    left = arr[:, :HALF]
    right = arr[:, HALF:]
    rotated = np.roll(right, -1, axis=1)
    mask = 0xFFFF
    f_value = (_to_int(rotated) + (int(round_key) & mask)) & mask
    f_bits = _to_bits(f_value)
    return np.concatenate((right, left ^ f_bits), axis=1).astype(np.uint8)
'''

_PRESENT_PBOX = tuple((16 * index) % 63 for index in range(63)) + (63,)
_PRESENT_PERM = [63 - _PRESENT_PBOX[63 - index] for index in range(64)]

_PRESENT_MODULE_SOURCE = '''\
from __future__ import annotations

import numpy as np

BLOCK_BITS = 64
KEY_BYTES = 10
_SBOX = np.array(
    [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2],
    dtype=np.uint8,
)
_PBOX = np.array([(16 * i) % 63 for i in range(63)] + [63], dtype=np.int64)


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    if len(master_key) != KEY_BYTES:
        raise ValueError("master_key must be 10 bytes")
    state = int.from_bytes(master_key, "big")
    keys: list[int] = []
    for round_idx in range(total_rounds):
        state = ((state << 7) | (state >> 73)) & ((1 << 80) - 1)
        state = (state + 0x9E3779B97F + round_idx) & ((1 << 80) - 1)
        keys.append(state)
    return keys


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != BLOCK_BITS:
        raise ValueError("state must have shape (N, 64)")
    rows = arr.shape[0]
    values = np.zeros(rows, dtype=np.uint64)
    for bit in range(64):
        values = (values << np.uint64(1)) | arr[:, bit].astype(np.uint64)
    values = values ^ np.uint64(int(round_key) & ((1 << 64) - 1))
    substituted = np.zeros_like(values)
    for sbox_index in range(16):
        nibble = ((values >> np.uint64(4 * sbox_index)) & np.uint64(15)).astype(
            np.int64
        )
        substituted |= _SBOX[nibble].astype(np.uint64) << np.uint64(4 * sbox_index)
    permuted = np.zeros_like(substituted)
    for bit in range(64):
        bit_value = (substituted >> np.uint64(bit)) & np.uint64(1)
        permuted |= bit_value << np.uint64(int(_PBOX[bit]))
    out = np.zeros((rows, BLOCK_BITS), dtype=np.uint8)
    for bit in range(64):
        out[:, bit] = (
            (permuted >> np.uint64(63 - bit)) & np.uint64(1)
        ).astype(np.uint8)
    return out
'''


def _make_spec(
    *,
    name: str,
    family: CipherFamily,
    block_bits: int,
    key_bits: int,
    total_rounds: int,
    num_words: int,
    word_bits: int,
    feistel_like: bool = False,
    has_word_rotations: bool = False,
    word_rotations: list[int] | None = None,
) -> CipherSpecIR:
    return CipherSpecIR(
        name=name,
        family=family,
        block_bits=block_bits,
        key_bits=key_bits,
        total_rounds=total_rounds,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=num_words, word_bits=word_bits),
        final_round=FinalRoundSpec(
            operations=["xor", "add", "rotate"] if not feistel_like else ["xor", "branch"],
            has_bit_permutation=False,
            has_word_rotations=has_word_rotations,
            word_rotations=word_rotations if word_rotations is not None else [],
            has_modular_addition=not feistel_like,
            has_linear_mix=feistel_like,
            feistel_like=feistel_like,
            notes="synthetic unit-test spec",
        ),
    )


def _artifact(spec: CipherSpecIR, module_path: Path) -> VerifiedCipherArtifact:
    verification = SandboxVerificationReport(
        passed=True,
        ast_safe=True,
        roundtrip_ok=True,
        kat_status="UNVERIFIED_NO_KAT",
        avalanche_ok=True,
        code_sha256="a" * 64,
        errors=[],
    )
    return VerifiedCipherArtifact(
        spec=spec,
        module_path=str(module_path),
        code_sha256="a" * 64,
        verification=verification,
    )


def _speck_pairs() -> list[tuple[int, int]]:
    return [(bit, bit + 32) for bit in range(32)]


def _skinny_pairs() -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for column in range(4):
        for bit in range(4):
            row_bits = [4 * (4 * row + column) + bit for row in range(4)]
            for first_row, second_row in ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3)):
                pairs.append((row_bits[first_row], row_bits[second_row]))
    return pairs


def _lea128_pairs() -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for shared_bit in range(32):
        word0_bit = (shared_bit - 9) % 32
        word1_bit = (shared_bit + 5) % 32
        word2_bit = (shared_bit + 3) % 32
        word3_bit = shared_bit
        for first, second in (
            (word0_bit, 32 + word1_bit),
            (32 + word1_bit, 64 + word2_bit),
            (word0_bit, 96 + word3_bit),
        ):
            pairs.append((min(first, second), max(first, second)))
    return pairs


def _present_pairs() -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for sbox_index in range(16):
        bits = [63 - _PRESENT_PBOX[4 * sbox_index + bit] for bit in range(4)]
        for first_index in range(4):
            for second_index in range(first_index + 1, 4):
                pairs.append((bits[first_index], bits[second_index]))
    return pairs


def test_cov_score_matches_thesis_ground_truth_for_speck_skinny_lea_present() -> None:
    r0_64 = RepresentationSpec(
        name="R0+", kind="R0+", block_bits=64, channels=3, length=64
    )

    speck_r2 = RepresentationSpec(
        name="R2",
        kind="R2_fold",
        block_bits=64,
        channels=6,
        length=32,
        word_grid=(2, 32),
    )
    speck_baseline = compute_cov_score(_speck_pairs(), r0_64)
    speck_folded = compute_cov_score(_speck_pairs(), speck_r2)
    assert speck_baseline.cov_k1 == 0.0
    assert speck_baseline.cov_k3 == 0.0
    assert speck_folded.cov_k1 == 1.0
    assert speck_folded.cov_k3 == 1.0

    skinny_r2 = RepresentationSpec(
        name="R2_4x16",
        kind="R2_fold",
        block_bits=64,
        channels=12,
        length=16,
        word_grid=(4, 16),
    )
    skinny_baseline = compute_cov_score(_skinny_pairs(), r0_64)
    skinny_folded = compute_cov_score(_skinny_pairs(), skinny_r2)
    assert skinny_baseline.cov_k1 == 0.0
    assert skinny_baseline.cov_k3 == 0.0
    assert skinny_folded.cov_k1 == 1.0
    assert skinny_folded.cov_k3 == 1.0

    r0_128 = RepresentationSpec(
        name="R0+_128", kind="R0+", block_bits=128, channels=3, length=128
    )
    lea_r2 = RepresentationSpec(
        name="R2_4x32",
        kind="R2_fold",
        block_bits=128,
        channels=12,
        length=32,
        word_grid=(4, 32),
    )
    lea_r2_rot = RepresentationSpec(
        name="R2_rot4x32",
        kind="R2_rot_fold",
        block_bits=128,
        channels=12,
        length=32,
        word_grid=(4, 32),
        inverse_word_rotations=[9, -5, -3, 0],
    )
    lea_baseline = compute_cov_score(_lea128_pairs(), r0_128)
    lea_folded = compute_cov_score(_lea128_pairs(), lea_r2)
    lea_rotated = compute_cov_score(_lea128_pairs(), lea_r2_rot)
    assert lea_baseline.cov_k1 == 0.0
    assert lea_folded.cov_k1 == 0.0
    assert lea_folded.cov_k3 == 0.0
    assert lea_rotated.cov_k1 == 1.0
    assert lea_rotated.cov_k3 == 1.0

    present_r1 = RepresentationSpec(
        name="R1",
        kind="R1_perm",
        block_bits=64,
        channels=3,
        length=64,
        bit_permutation=list(_PRESENT_PERM),
    )
    present_baseline = compute_cov_score(_present_pairs(), r0_64)
    present_permuted = compute_cov_score(_present_pairs(), present_r1)
    assert present_baseline.cov_k3 == 0.0
    assert present_permuted.cov_k3 == pytest.approx(0.5)
    assert present_permuted.cov_k7 == pytest.approx(1.0)
    assert present_permuted.mean_distance == pytest.approx(5.0 / 3.0)
    assert present_permuted.cov_k3 > present_baseline.cov_k3


def test_bit_positions_for_representation_and_empty_cov_score() -> None:
    r0 = RepresentationSpec(
        name="R0+", kind="R0+", block_bits=64, channels=3, length=64
    )
    assert bit_positions_for_representation(r0) == list(range(64))
    empty = compute_cov_score([], r0)
    assert empty.pair_count == 0
    assert empty.cov_k1 == 0.0
    assert empty.cov_k3 == 0.0
    assert empty.cov_k7 == 0.0
    assert empty.mean_distance == 0.0

    permutation = list(reversed(range(64)))
    r1 = RepresentationSpec(
        name="R1_perm",
        kind="R1_perm",
        block_bits=64,
        channels=3,
        length=64,
        bit_permutation=permutation,
    )
    positions = bit_positions_for_representation(r1)
    for pos, raw_bit in enumerate(permutation):
        assert positions[raw_bit] == pos

    r2 = RepresentationSpec(
        name="R2_fold",
        kind="R2_fold",
        block_bits=64,
        channels=12,
        length=16,
        word_grid=(4, 16),
    )
    assert bit_positions_for_representation(r2) == [bit % 16 for bit in range(64)]

    r2_rot = RepresentationSpec(
        name="R2_rot4x32",
        kind="R2_rot_fold",
        block_bits=128,
        channels=12,
        length=32,
        word_grid=(4, 32),
        inverse_word_rotations=[9, -5, -3, 0],
    )
    rotated_positions = bit_positions_for_representation(r2_rot)
    assert rotated_positions[0] == 9
    assert rotated_positions[32] == 27
    assert rotated_positions[64] == 29
    assert rotated_positions[96] == 0


def test_tracer_recovers_word_grid_and_inverse_rotation_on_synthetic_arx(
    tmp_path: Path,
) -> None:
    module_path = tmp_path / "arx_cipher.py"
    module_path.write_text(_ARX_MODULE_SOURCE, encoding="utf-8")
    module = load_cipher_module(module_path)
    spec = _make_spec(
        name="SYNTH_ARX_4x16",
        family="ARX",
        block_bits=64,
        key_bits=64,
        total_rounds=8,
        num_words=4,
        word_bits=16,
        has_word_rotations=True,
        word_rotations=[0, 3, 5, 0],
    )
    pairs, word_grid, rotations, permutation = trace_final_round_topology(
        module, spec, probe_samples=32, seed=17
    )
    assert pairs
    assert word_grid == (4, 16)
    assert rotations == [0, 3, 5, 0]
    assert permutation is None


def test_derived_check_accepts_feistel_diff_and_rejects_key_dependent_fn(
    tmp_path: Path,
) -> None:
    module_path = tmp_path / "feistel_cipher.py"
    module_path.write_text(_FEISTEL_MODULE_SOURCE, encoding="utf-8")
    module = load_cipher_module(module_path)
    spec = _make_spec(
        name="SYNTH_FEISTEL_2x16",
        family="Feistel",
        block_bits=32,
        key_bits=32,
        total_rounds=6,
        num_words=2,
        word_bits=16,
        feistel_like=True,
    )

    def left_branch_diff(cipher: np.ndarray, cipher_alt: np.ndarray) -> np.ndarray:
        return np.asarray(cipher[:, :16] ^ cipher_alt[:, :16], dtype=np.uint8)

    def right_branch_diff(cipher: np.ndarray, cipher_alt: np.ndarray) -> np.ndarray:
        return np.asarray(cipher[:, 16:] ^ cipher_alt[:, 16:], dtype=np.uint8)

    assert verify_key_cancelling_derived_channel(module, spec, left_branch_diff) is True
    assert verify_key_cancelling_derived_channel(module, spec, right_branch_diff) is False


def test_tracer_detects_present_like_pbox_and_planner_selects_r1(
    tmp_path: Path,
) -> None:
    module_path = tmp_path / "present_like.py"
    module_path.write_text(_PRESENT_MODULE_SOURCE, encoding="utf-8")
    module = load_cipher_module(module_path)
    spec = _make_spec(
        name="SYNTH_PRESENT",
        family="SPN",
        block_bits=64,
        key_bits=80,
        total_rounds=7,
        num_words=2,
        word_bits=32,
    )
    pairs, word_grid, _rotations, permutation = trace_final_round_topology(module, spec)
    assert pairs
    assert word_grid == (2, 32)
    assert permutation is not None
    assert sorted(permutation) == list(range(64))
    r0 = RepresentationSpec(
        name="R0+", kind="R0+", block_bits=64, channels=3, length=64
    )
    r1 = RepresentationSpec(
        name="R1_perm",
        kind="R1_perm",
        block_bits=64,
        channels=3,
        length=64,
        bit_permutation=list(permutation),
    )
    assert compute_cov_score(pairs, r1).cov_k3 > compute_cov_score(pairs, r0).cov_k3
    diagnosis = diagnose_and_plan_representations(_artifact(spec, module_path))
    assert "R1_perm" in {candidate.kind for candidate in diagnosis.candidates}
    assert diagnosis.selected_representation in {
        candidate.name for candidate in diagnosis.candidates
    }


def test_diagnose_and_plan_representations_end_to_end(tmp_path: Path) -> None:
    module_path = tmp_path / "arx_cipher.py"
    module_path.write_text(_ARX_MODULE_SOURCE, encoding="utf-8")
    spec = _make_spec(
        name="SYNTH_ARX_4x16",
        family="ARX",
        block_bits=64,
        key_bits=64,
        total_rounds=8,
        num_words=4,
        word_bits=16,
        has_word_rotations=True,
        word_rotations=[0, 3, 5, 0],
    )
    diagnosis = diagnose_and_plan_representations(_artifact(spec, module_path))
    validated = TopologyDiagnosis.model_validate(diagnosis.model_dump())
    assert validated == diagnosis
    assert diagnosis.block_bits == 64
    assert diagnosis.detected_word_grid == (4, 16)
    assert diagnosis.detected_word_rotations == [0, 3, 5, 0]
    assert diagnosis.detected_permutation is None
    assert diagnosis.feistel_derived_verified is False
    assert diagnosis.coupling_pairs
    kinds = {candidate.kind for candidate in diagnosis.candidates}
    assert "R0+" in kinds
    assert "R2_fold" in kinds
    assert "R2_rot_fold" in kinds
    assert all(candidate.cov_score is not None for candidate in diagnosis.candidates)
    assert diagnosis.selected_representation == "R2_rot_fold"


def test_diagnose_and_plan_feistel_adds_verified_r3(tmp_path: Path) -> None:
    module_path = tmp_path / "feistel_cipher.py"
    module_path.write_text(_FEISTEL_MODULE_SOURCE, encoding="utf-8")
    spec = _make_spec(
        name="SYNTH_FEISTEL_2x16",
        family="Feistel",
        block_bits=32,
        key_bits=32,
        total_rounds=6,
        num_words=2,
        word_bits=16,
        feistel_like=True,
    )
    diagnosis = diagnose_and_plan_representations(_artifact(spec, module_path))
    assert diagnosis.feistel_derived_verified is True
    r3_candidates = [
        candidate for candidate in diagnosis.candidates if candidate.kind == "R3_derived"
    ]
    assert len(r3_candidates) == 1
    assert r3_candidates[0].derived_key_invariant is True
    assert r3_candidates[0].word_grid == (2, 16)
    assert diagnosis.selected_representation in {
        candidate.name for candidate in diagnosis.candidates
    }


def test_topology_imports_without_torch() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    code = "import sys; import cipher_agent.topology; print('torch' in sys.modules)"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"


_RECTANGLE_MODULE_SOURCE = '''\
from __future__ import annotations
import numpy as np

_SBOX = np.array([6, 5, 12, 10, 1, 14, 7, 9, 11, 0, 3, 13, 8, 15, 4, 2], dtype=np.uint8)
_ROW_SHIFTS = (0, 1, 12, 13)


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    val = int.from_bytes(master_key, "big")
    out: list[int] = []
    for r in range(total_rounds):
        val = ((val << 11) | (val >> 53)) & ((1 << 64) - 1)
        val = (val + 0x9E3779B97F4A7C15 + r) & ((1 << 64) - 1)
        out.append(val)
    return out


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    n = arr.shape[0]
    rk = int(round_key) & ((1 << 64) - 1)
    rk_bits = np.array([(rk >> (63 - i)) & 1 for i in range(64)], dtype=np.uint8)
    x = (arr ^ rk_bits).reshape(n, 4, 16)
    col = (x[:, 0, :] << 3) | (x[:, 1, :] << 2) | (x[:, 2, :] << 1) | x[:, 3, :]
    sub = _SBOX[col]
    y = np.stack([(sub >> 3) & 1, (sub >> 2) & 1, (sub >> 1) & 1, sub & 1], axis=1)
    out = np.stack([np.roll(y[:, row, :], -_ROW_SHIFTS[row], axis=1) for row in range(4)], axis=1)
    return out.reshape(n, 64).astype(np.uint8)
'''

_SIMON32_MODULE_SOURCE = '''\
from __future__ import annotations
import numpy as np


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    val = int.from_bytes(master_key, "big")
    out: list[int] = []
    for r in range(total_rounds):
        val = ((val << 5) | (val >> 59)) & ((1 << 64) - 1)
        out.append((val ^ (r * 0x9E37)) & 0xFFFF)
    return out


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    left = arr[:, :16]
    right = arr[:, 16:]
    rk = int(round_key) & 0xFFFF
    rk_bits = np.array([(rk >> (15 - i)) & 1 for i in range(16)], dtype=np.uint8)
    f = (np.roll(left, -1, axis=1) & np.roll(left, -8, axis=1)) ^ np.roll(left, -2, axis=1)
    new_left = right ^ f ^ rk_bits
    return np.concatenate((new_left, left), axis=1).astype(np.uint8)
'''

_SPECK64_MODULE_SOURCE = '''\
from __future__ import annotations
import numpy as np


def _bits_to_u32(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(bits, axis=1, bitorder="big")
    return packed.view(">u4").reshape(-1).astype(np.uint64)


def _u32_to_bits(vals: np.ndarray) -> np.ndarray:
    be = vals.astype(">u4").view(np.uint8).reshape(-1, 4)
    return np.unpackbits(be, axis=1, bitorder="big").astype(np.uint8)


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    val = int.from_bytes(master_key, "big")
    out: list[int] = []
    for r in range(total_rounds):
        val = ((val << 9) | (val >> 119)) & ((1 << 128) - 1)
        out.append((val + r * 0x9E3779B9) & 0xFFFFFFFF)
    return out


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    x = _bits_to_u32(arr[:, :32])
    y = _bits_to_u32(arr[:, 32:])
    rk = np.uint64(int(round_key) & 0xFFFFFFFF)
    x_ror8 = ((x >> 8) | (x << 24)) & 0xFFFFFFFF
    x_new = ((x_ror8 + y) & 0xFFFFFFFF) ^ rk
    y_rol3 = ((y << 3) | (y >> 29)) & 0xFFFFFFFF
    y_new = y_rol3 ^ x_new
    return np.concatenate((_u32_to_bits(x_new), _u32_to_bits(y_new)), axis=1)
'''

_CHAM64_MODULE_SOURCE = '''\
from __future__ import annotations
import numpy as np


def _bits_to_words(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(np.asarray(bits, dtype=np.uint8), axis=1, bitorder="big")
    return packed.view(">u2").astype(np.uint32)


def _words_to_bits(words: np.ndarray) -> np.ndarray:
    be = np.asarray(words, dtype=">u2").view(np.uint8)
    return np.unpackbits(be, axis=1, bitorder="big").astype(np.uint8)


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    val = int.from_bytes(master_key, "big")
    return [((val >> ((r % 8) * 16)) ^ (r * 0x1337)) & 0xFFFF for r in range(total_rounds)]


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    w = _bits_to_words(state)
    rk = np.uint32(int(round_key) & 0xFFFF)
    alpha, beta = (1, 8) if (round_idx % 2 == 0) else (8, 1)
    x0 = w[:, 0] ^ np.uint32(round_idx & 0xFFFF)
    x1_rot = ((w[:, 1] << alpha) | (w[:, 1] >> (16 - alpha))) & 0xFFFF
    s = (x0 + (x1_rot ^ rk)) & 0xFFFF
    tail = ((s << beta) | (s >> (16 - beta))) & 0xFFFF
    out = np.empty_like(w)
    out[:, :3] = w[:, 1:]
    out[:, 3] = tail
    return _words_to_bits(out.astype(np.uint16))
'''


def test_seven_topology_categories_stage2_gpd_and_stop_boundaries(
    tmp_path: Path,
) -> None:
    # Category 3: RECTANGLE-64 (4x16 row-shifted bit-slice SPN -> R2_rot_fold, Cov_k1=1.0)
    rect_path = tmp_path / "rectangle64.py"
    rect_path.write_text(_RECTANGLE_MODULE_SOURCE, encoding="utf-8")
    rect_spec = _make_spec(
        name="RECTANGLE-64",
        family="SPN",
        block_bits=64,
        key_bits=64,
        total_rounds=25,
        num_words=4,
        word_bits=16,
        has_word_rotations=True,
        word_rotations=[0, 1, 12, 13],
    )
    rect_diag = diagnose_and_plan_representations(_artifact(rect_spec, rect_path))
    assert rect_diag.detected_word_grid == (4, 16)
    assert rect_diag.detected_word_rotations == [0, 1, -4, -3]
    assert rect_diag.final_round_update_density == 1.0
    assert rect_diag.selected_representation == "R2_rot_fold"
    assert rect_diag.stop_boundary == "keyed_stage1_only"
    rect_sel = next(c for c in rect_diag.candidates if c.name == "R2_rot_fold")
    assert rect_sel.cov_score is not None and rect_sel.cov_score.cov_k1 == 1.0

    # Category 4: SIMON-32/64 (external-XOR Feistel -> Stage-2 feistel_round_diff)
    simon_path = tmp_path / "simon32.py"
    simon_path.write_text(_SIMON32_MODULE_SOURCE, encoding="utf-8")
    simon_spec = _make_spec(
        name="SIMON-32/64",
        family="Feistel",
        block_bits=32,
        key_bits=64,
        total_rounds=32,
        num_words=2,
        word_bits=16,
        feistel_like=True,
    )
    simon_diag = diagnose_and_plan_representations(_artifact(simon_spec, simon_path))
    assert simon_diag.feistel_derived_verified is True
    assert simon_diag.stage1_representation in {"R2_fold", "R2_rot_fold"}
    assert simon_diag.stage2_representation == "R3_derived"
    assert simon_diag.selected_representation == "R3_derived"
    assert simon_diag.stop_boundary == "none"
    simon_r3 = next(c for c in simon_diag.candidates if c.name == "R3_derived")
    assert simon_r3.gpd_mode == "feistel_round_diff"
    assert simon_r3.channels == 7 and simon_r3.length == 16

    # Category 5: SPECK-64/128 (keyless ARX word unmix -> iso-shape R3_derived)
    speck_path = tmp_path / "speck64.py"
    speck_path.write_text(_SPECK64_MODULE_SOURCE, encoding="utf-8")
    speck_spec = _make_spec(
        name="SPECK-64/128",
        family="ARX",
        block_bits=64,
        key_bits=128,
        total_rounds=27,
        num_words=2,
        word_bits=32,
        has_word_rotations=True,
        word_rotations=[8, 3],
    )
    speck_diag = diagnose_and_plan_representations(_artifact(speck_spec, speck_path))
    assert speck_diag.final_round_update_density == 1.0
    assert speck_diag.stage1_representation == "R2_fold"
    assert speck_diag.stage2_representation == "R3_derived"
    assert speck_diag.selected_representation == "R3_derived"
    assert speck_diag.stop_boundary == "none"
    speck_r3 = next(c for c in speck_diag.candidates if c.name == "R3_derived")
    assert speck_r3.gpd_mode == "arx_keyless_word_unmix"
    assert speck_r3.channels == 6 and speck_r3.length == 32
    assert speck_r3.gpd_params is not None and speck_r3.gpd_params["roll_shift"] == 3

    # Category 7: CHAM-64/128 (1/4 low update density -> stop at flat R0+)
    cham_path = tmp_path / "cham64.py"
    cham_path.write_text(_CHAM64_MODULE_SOURCE, encoding="utf-8")
    cham_spec = _make_spec(
        name="CHAM-64/128",
        family="ARX",
        block_bits=64,
        key_bits=128,
        total_rounds=80,
        num_words=4,
        word_bits=16,
        has_word_rotations=True,
        word_rotations=[1, 8],
    )
    cham_diag = diagnose_and_plan_representations(
        _artifact(cham_spec, cham_path), target_rounds=25
    )
    assert cham_diag.detected_word_grid == (4, 16)
    assert cham_diag.detected_word_rotations == [0, 0, 0, -7]
    assert cham_diag.final_round_update_density == 0.25
    assert cham_diag.stop_boundary == "low_update_density"
    assert cham_diag.selected_representation == "R0+"
    assert any(c.name == "R2_rot_fold" for c in cham_diag.candidates)
