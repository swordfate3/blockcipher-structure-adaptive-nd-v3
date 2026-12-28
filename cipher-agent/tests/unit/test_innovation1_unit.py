from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cipher_agent.innovation1.data import (
    generate_random_key_pair_split,
    load_cipher_module_from_path,
    probe_best_input_diff,
)
from cipher_agent.innovation1.encoder import encode_bits
from cipher_agent.innovation1.models import (
    FlexibleUnifiedRepMLP,
    FlexibleUnifiedRepResNet,
    ResidualBlock1D,
)
from cipher_agent.innovation1.runner import (
    mcnemar_exact_or_cc,
    run_innovation1_experiment,
    wilson_interval,
)
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    FinalRoundSpec,
    SandboxVerificationReport,
    VerifiedCipherArtifact,
    WordLayout,
)
from cipher_agent.schemas.experiment import BudgetPolicy, Innovation1Result
from cipher_agent.schemas.representation import RepresentationSpec, TopologyDiagnosis
from cipher_agent.storage import RunStore, assert_no_runtime_secrets

_TOY_CIPHER_SOURCE = '''\
from __future__ import annotations

import numpy as np

BLOCK_BITS = 16
KEY_BYTES = 2


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    if len(master_key) != KEY_BYTES:
        raise ValueError("master_key must be 2 bytes")
    state = (master_key[0] << 8) | master_key[1]
    keys: list[int] = []
    for round_idx in range(total_rounds):
        state = ((state << 1) | (state >> 15)) & 0xFFFF
        state = (state + 0x9E37 + round_idx) & 0xFFFF
        keys.append(state)
    return keys


def _key_bits(round_key: int) -> np.ndarray:
    value = int(round_key) & 0xFFFF
    shifts = np.arange(BLOCK_BITS - 1, -1, -1, dtype=np.int64)
    return ((value >> shifts) & 1).astype(np.uint8)


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != BLOCK_BITS:
        raise ValueError("state must have shape (N, 16)")
    key = _key_bits(int(round_key))
    x = arr ^ key[None, :]
    return np.roll(x, -3, axis=1).astype(np.uint8)


def encrypt_blocks(plaintexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    arr = np.asarray(plaintexts)
    if arr.ndim != 2 or arr.shape[1] != BLOCK_BITS:
        raise ValueError("plaintexts must have shape (N, 16)")
    if not bool(np.all((arr == 0) | (arr == 1))):
        raise ValueError("plaintexts must contain only 0/1 bits")
    state = arr.astype(np.uint8)
    round_keys = expand_key(key, rounds)
    for round_idx in range(rounds):
        state = encrypt_round(state, round_keys[round_idx], round_idx)
    return state
'''


def _make_spec(*, total_rounds: int = 2) -> CipherSpecIR:
    return CipherSpecIR(
        name="TOY-16",
        family="SPN",
        block_bits=16,
        key_bits=16,
        total_rounds=total_rounds,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=8),
        final_round=FinalRoundSpec(
            operations=["xor_round_key", "bit_rotation"],
            has_bit_permutation=False,
            has_word_rotations=True,
            word_rotations=[3],
            has_modular_addition=False,
            has_linear_mix=False,
            feistel_like=False,
        ),
    )


def _write_toy_cipher(tmp_path: Path) -> tuple[Any, Path]:
    module_path = tmp_path / "toy_cipher.py"
    module_path.write_text(_TOY_CIPHER_SOURCE, encoding="utf-8")
    module = load_cipher_module_from_path(module_path)
    return module, module_path


def _make_artifact(module_path: Path) -> VerifiedCipherArtifact:
    spec = _make_spec()
    code_sha = hashlib.sha256(_TOY_CIPHER_SOURCE.encode("utf-8")).hexdigest()
    report = SandboxVerificationReport(
        passed=True,
        ast_safe=True,
        roundtrip_ok=True,
        kat_status="UNVERIFIED_NO_KAT",
        avalanche_ok=True,
        code_sha256=code_sha,
        errors=[],
    )
    return VerifiedCipherArtifact(
        spec=spec,
        module_path=str(module_path),
        code_sha256=code_sha,
        verification=report,
    )


def test_encode_bits_all_representations_and_soft_xor_gradient() -> None:
    pattern = (torch.arange(64, dtype=torch.float32) % 2).reshape(2, 1, 2, 16)
    bits = pattern.clone()

    r0 = RepresentationSpec(
        name="R0+", kind="R0+", block_bits=16, channels=3, length=16
    )
    out0 = encode_bits(bits, r0)
    assert out0.shape == (2, 3, 16)
    assert out0.dtype == torch.float32
    assert torch.equal(out0[:, 0], bits[:, 0, 0])
    assert torch.equal(out0[:, 1], bits[:, 0, 1])
    expected_xor = (bits[:, 0, 0] != bits[:, 0, 1]).float()
    assert torch.equal(out0[:, 2], expected_xor)

    permutation = list(reversed(range(16)))
    r1 = RepresentationSpec(
        name="R1_perm",
        kind="R1_perm",
        block_bits=16,
        channels=3,
        length=16,
        bit_permutation=permutation,
    )
    out1 = encode_bits(bits, r1)
    assert out1.shape == (2, 3, 16)
    index = torch.tensor(permutation, dtype=torch.long)
    assert torch.equal(out1, out0.index_select(-1, index))

    r2 = RepresentationSpec(
        name="R2_fold",
        kind="R2_fold",
        block_bits=16,
        channels=6,
        length=8,
        word_grid=(2, 8),
    )
    out2 = encode_bits(bits, r2)
    assert out2.shape == (2, 6, 8)
    c_words = bits[:, 0, 0].reshape(2, 2, 8)
    cp_words = bits[:, 0, 1].reshape(2, 2, 8)
    assert torch.equal(out2[:, :2], c_words)
    assert torch.equal(out2[:, 2:4], cp_words)
    assert torch.equal(out2[:, 4:6], (c_words != cp_words).float())

    rotations = [1, -2]
    r2_rot = RepresentationSpec(
        name="R2_rot_fold",
        kind="R2_rot_fold",
        block_bits=16,
        channels=6,
        length=8,
        word_grid=(2, 8),
        inverse_word_rotations=rotations,
    )
    out3 = encode_bits(bits, r2_rot)
    assert out3.shape == (2, 6, 8)
    rolled_c = torch.stack(
        tuple(
            torch.roll(c_words[:, word], shifts=shift, dims=-1)
            for word, shift in enumerate(rotations)
        ),
        dim=1,
    )
    rolled_cp = torch.stack(
        tuple(
            torch.roll(cp_words[:, word], shifts=shift, dims=-1)
            for word, shift in enumerate(rotations)
        ),
        dim=1,
    )
    assert torch.equal(out3[:, :2], rolled_c)
    assert torch.equal(out3[:, 2:4], rolled_cp)
    assert torch.equal(out3[:, 4:6], (rolled_c != rolled_cp).float())

    r3 = RepresentationSpec(
        name="R3_derived",
        kind="R3_derived",
        block_bits=16,
        channels=7,
        length=8,
        word_grid=(2, 8),
    )
    out4 = encode_bits(
        bits, r3, derived_fn=lambda tensor: torch.full((tensor.shape[0], 1, 8), 0.25)
    )
    assert out4.shape == (2, 7, 8)
    assert torch.equal(out4[:, :6], out2)
    assert torch.allclose(out4[:, 6], torch.full((2, 8), 0.25))
    out5 = encode_bits(bits, r3)
    assert out5.shape == (2, 7, 8)
    assert torch.equal(out5[:, 6], torch.zeros(2, 8))

    continuous_base = torch.empty((1, 1, 2, 16), dtype=torch.float32)
    continuous_base[:, 0, 0, :] = 0.3
    continuous_base[:, 0, 1, :] = 0.6
    continuous = continuous_base.requires_grad_(True)
    continuous_out = encode_bits(continuous, r0)
    expected_soft = 0.3 + 0.6 - 2.0 * 0.3 * 0.6
    assert torch.allclose(
        continuous_out[:, 2], torch.full((1, 16), expected_soft), atol=1e-6
    )
    continuous_out[:, 2].sum().backward()  # type: ignore[no-untyped-call]
    assert continuous.grad is not None
    assert torch.any(continuous.grad != 0)

    with pytest.raises(ValueError):
        encode_bits(torch.zeros((1, 1, 2, 15)), r0)


def test_paired_trunk_readout_sha256_identical_across_shapes() -> None:
    shapes = [(3, 64), (6, 32), (12, 16)]
    resnet_hashes: list[str] = []
    for channels_in, length in shapes:
        resnet = FlexibleUnifiedRepResNet(
            channels_in=channels_in, length=length, block_bits=64
        )
        resnet.initialize_paired(shared_seed=20261225, adapter_seed=7)
        resnet_hashes.append(resnet.trunk_readout_sha256())
        assert resnet.projection_flat == 512
        features = torch.randn(2, channels_in, length, dtype=torch.float32)
        logits = resnet(features)
        assert logits.shape == (2, 1)
        assert bool(torch.isfinite(logits).all())
        assert resnet.parameter_count() > 0
    assert len(resnet_hashes) == 3
    assert len(set(resnet_hashes)) == 1
    assert len(resnet_hashes[0]) == 64

    mlp_hashes: list[str] = []
    for channels_in, length in shapes:
        mlp = FlexibleUnifiedRepMLP(
            channels_in=channels_in, length=length, block_bits=64
        )
        mlp.initialize_paired(shared_seed=20261225, adapter_seed=7)
        mlp_hashes.append(mlp.trunk_readout_sha256())
        features = torch.randn(2, channels_in, length, dtype=torch.float32)
        logits = mlp(features)
        assert logits.shape == (2, 1)
        assert bool(torch.isfinite(logits).all())
        assert mlp.parameter_count() > 0
    assert len(set(mlp_hashes)) == 1

    block = ResidualBlock1D()
    hidden = torch.randn(2, 64, 8, dtype=torch.float32)
    assert block(hidden).shape == hidden.shape

    fallback = FlexibleUnifiedRepResNet(channels_in=3, length=17, block_bits=64)
    fallback.initialize_paired(shared_seed=1, adapter_seed=2)
    assert fallback.pool is not None
    fallback_logits = fallback(torch.randn(2, 3, 17, dtype=torch.float32))
    assert fallback_logits.shape == (2, 1)


def test_wilson_interval_and_mcnemar_numerical_correctness() -> None:
    low, high = wilson_interval(50, 100)
    assert abs(low - 0.40383) < 1e-4
    assert abs(high - 0.59617) < 1e-4
    low_zero, high_zero = wilson_interval(0, 100)
    assert low_zero >= 0.0 and low_zero < 1e-12
    assert abs(high_zero - 0.03699) < 2e-4
    low_full, high_full = wilson_interval(100, 100)
    assert abs(low_full - 0.96301) < 1e-4
    assert high_full == 1.0
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)

    baseline = np.array([True] * 5 + [False] * 5, dtype=bool)
    candidate = np.array([False] * 5 + [False] * 5, dtype=bool)
    chi2, p_value = mcnemar_exact_or_cc(baseline, candidate)
    assert abs(chi2 - 3.2) < 1e-12
    assert abs(p_value - 0.0625) < 1e-12

    same = np.array([True, False, True, False], dtype=bool)
    chi2_same, p_same = mcnemar_exact_or_cc(same, same)
    assert chi2_same == 0.0
    assert p_same == 1.0

    base_big = np.array([True] * 300 + [False] * 100, dtype=bool)
    cand_big = np.array([False] * 300 + [True] * 100, dtype=bool)
    chi2_big, p_big = mcnemar_exact_or_cc(base_big, cand_big)
    expected_chi2 = ((300 - 100 - 1) ** 2) / 400.0
    assert abs(chi2_big - expected_chi2) < 1e-12
    expected_p = math.erfc(math.sqrt(expected_chi2 / 2.0))
    assert abs(p_big - expected_p) < 1e-12

    with pytest.raises(ValueError):
        mcnemar_exact_or_cc(np.array([True]), np.array([True, False]))


def test_probe_and_generate_random_key_pair_split(tmp_path: Path) -> None:
    module, _ = _write_toy_cipher(tmp_path)
    spec = _make_spec()
    diff_one = probe_best_input_diff(module, spec, probe_pairs=16, seed=17)
    diff_two = probe_best_input_diff(module, spec, probe_pairs=16, seed=17)
    assert diff_one == diff_two
    assert len(diff_one) == 4
    int(diff_one, 16)

    recommended = spec.model_copy(update={"recommended_input_diff_hex": "4000"})
    assert probe_best_input_diff(module, recommended) == "4000"

    bits, labels = generate_random_key_pair_split(module, spec, 2, "8000", 16, 7)
    assert bits.shape == (16, 1, 2, 16)
    assert bits.dtype == torch.float32
    assert labels.shape == (16, 1)
    assert labels.dtype == torch.float32
    assert set(labels.reshape(-1).tolist()) == {0.0, 1.0}
    assert int(labels.sum().item()) == 8


def test_run_innovation1_experiment_cpu_smoke(tmp_path: Path) -> None:
    _, module_path = _write_toy_cipher(tmp_path)
    artifact = _make_artifact(module_path)
    baseline = RepresentationSpec(
        name="R0+", kind="R0+", block_bits=16, channels=3, length=16
    )
    selected = RepresentationSpec(
        name="R2_fold_2x8",
        kind="R2_fold",
        block_bits=16,
        channels=6,
        length=8,
        word_grid=(2, 8),
    )
    diagnosis = TopologyDiagnosis(
        block_bits=16,
        coupling_pairs=[(0, 1)],
        detected_word_grid=(2, 8),
        detected_word_rotations=None,
        detected_permutation=None,
        feistel_derived_verified=False,
        candidates=[baseline, selected],
        selected_representation="R2_fold_2x8",
    )
    budget = BudgetPolicy(
        execution_mode="demo_fast",
        device="cpu",
        train_samples=64,
        dev_samples=32,
        test_samples=32,
        batch_size=16,
        epochs=2,
        include_mlp_control=True,
        seed=20261225,
    )
    store = RunStore.claim(tmp_path / "runs", "innovation1-cpu-smoke")
    store.start_attempt()
    result = run_innovation1_experiment(
        artifact, diagnosis, budget, store, rounds=2, input_diff_hex="8000"
    )
    assert isinstance(result, Innovation1Result)
    assert result.cipher_name == "TOY-16"
    assert result.rounds == 2
    assert result.input_diff_hex == "8000"
    assert result.selected_representation == "R2_fold_2x8"
    assert 0.0 <= result.mcnemar_p_value <= 1.0
    assert len(result.arms) == 4
    backbones = {arm.backbone for arm in result.arms}
    assert backbones == {"FlexibleUnifiedRepResNet", "FlexibleUnifiedRepMLP"}
    resnet_arms = [
        arm for arm in result.arms if arm.backbone == "FlexibleUnifiedRepResNet"
    ]
    mlp_arms = [
        arm for arm in result.arms if arm.backbone == "FlexibleUnifiedRepMLP"
    ]
    assert len(resnet_arms) == 2
    assert len(mlp_arms) == 2
    assert len({arm.trunk_readout_sha256 for arm in resnet_arms}) == 1
    assert len({arm.trunk_readout_sha256 for arm in mlp_arms}) == 1
    for arm in result.arms:
        assert arm.param_count > 0
        assert len(arm.learning_curve) == 2
        assert 0.0 <= arm.wilson_ci_low <= 1.0
        assert 0.0 <= arm.wilson_ci_high <= 1.0
        assert arm.wilson_ci_low <= arm.wilson_ci_high
        checkpoint = Path(arm.checkpoint_path)
        assert checkpoint.is_file()
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == arm.checkpoint_sha256

    assert store.current_attempt is not None
    result_path = store.current_attempt / "innovation1_result.json"
    assert result_path.is_file()
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert_no_runtime_secrets(payload)
    assert_no_runtime_secrets(result.model_dump(mode="json"))
    assert store.verify_manifest() is True


def test_stage2_arx_keyless_unmix_bijection_and_three_stage_ablation(
    tmp_path: Path,
) -> None:
    from cipher_agent.topology.planner import diagnose_and_plan_representations

    speck_source = '''\
from __future__ import annotations
import numpy as np

def _bits_to_u16(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(bits, axis=1, bitorder="big")
    return packed.view(">u2").reshape(-1).astype(np.uint32)

def _u16_to_bits(vals: np.ndarray) -> np.ndarray:
    be = vals.astype(">u2").view(np.uint8).reshape(-1, 2)
    return np.unpackbits(be, axis=1, bitorder="big").astype(np.uint8)

def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    val = int.from_bytes(master_key, "big")
    return [((val + r * 0x9E37) & 0xFFFF) for r in range(total_rounds)]

def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    x = _bits_to_u16(arr[:, :16])
    y = _bits_to_u16(arr[:, 16:])
    rk = np.uint32(int(round_key) & 0xFFFF)
    x_ror7 = ((x >> 7) | (x << 9)) & 0xFFFF
    x_new = ((x_ror7 + y) & 0xFFFF) ^ rk
    y_rol2 = ((y << 2) | (y >> 14)) & 0xFFFF
    y_new = y_rol2 ^ x_new
    return np.concatenate((_u16_to_bits(x_new), _u16_to_bits(y_new)), axis=1)

def encrypt_blocks(plaintexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    s = np.asarray(plaintexts, dtype=np.uint8).copy()
    for r, rk in enumerate(expand_key(key, rounds)):
        s = encrypt_round(s, rk, r)
    return s

def decrypt_blocks(ciphertexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    s = np.asarray(ciphertexts, dtype=np.uint8).copy()
    rks = expand_key(key, rounds)
    for r in range(rounds - 1, -1, -1):
        x = _bits_to_u16(s[:, :16])
        y = _bits_to_u16(s[:, 16:])
        rk = np.uint32(rks[r] & 0xFFFF)
        y_rot = x ^ y
        y_prev = ((y_rot >> 2) | (y_rot << 14)) & 0xFFFF
        x_sum = (x ^ rk)
        x_rot = (x_sum - y_prev) & 0xFFFF
        x_prev = ((x_rot << 7) | (x_rot >> 9)) & 0xFFFF
        s = np.concatenate((_u16_to_bits(x_prev), _u16_to_bits(y_prev)), axis=1)
    return s
'''
    mod_path = tmp_path / "speck32.py"
    mod_path.write_text(speck_source, encoding="utf-8")
    spec = CipherSpecIR(
        name="SPECK-32/64",
        family="ARX",
        block_bits=32,
        key_bits=64,
        total_rounds=22,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=16),
        final_round=FinalRoundSpec(
            operations=["ror", "add", "xor", "rol"],
            has_bit_permutation=False,
            has_word_rotations=True,
            word_rotations=[7, 2],
            has_modular_addition=True,
            has_linear_mix=False,
            feistel_like=False,
        ),
    )
    artifact = VerifiedCipherArtifact(
        spec=spec,
        module_path=str(mod_path),
        code_sha256="b" * 64,
        verification=SandboxVerificationReport(
            passed=True,
            ast_safe=True,
            roundtrip_ok=True,
            kat_status="UNVERIFIED_NO_KAT",
            avalanche_ok=True,
            code_sha256="b" * 64,
            errors=[],
        ),
    )
    diag = diagnose_and_plan_representations(artifact, target_rounds=4)
    assert diag.stage1_representation == "R2_fold"
    assert diag.stage2_representation == "R3_derived"
    assert diag.selected_representation == "R3_derived"
    r3_spec = next(c for c in diag.candidates if c.name == "R3_derived")
    assert r3_spec.gpd_mode == "arx_keyless_word_unmix"

    # Differentiability check on continuous [0, 1] inputs
    soft_bits = torch.full((4, 1, 2, 32), 0.3, dtype=torch.float32, requires_grad=True)
    enc = encode_bits(soft_bits, r3_spec)
    assert enc.shape == (4, 6, 16)
    (grad,) = torch.autograd.grad(enc.sum(), (soft_bits,))
    assert bool(torch.isfinite(grad).all())

    # 3-stage ablation: R0+ -> R2_fold -> R3_derived with identical trunk SHA-256
    budget = BudgetPolicy(
        execution_mode="demo_fast",
        device="cpu",
        train_samples=64,
        dev_samples=32,
        test_samples=32,
        batch_size=32,
        epochs=1,
        include_mlp_control=False,
    )
    store = RunStore.claim(tmp_path / "runs", "speck32-3stage")
    res = run_innovation1_experiment(
        artifact, diag, budget, store, rounds=4, input_diff_hex="00400000"
    )
    rep_names = [arm.representation_name for arm in res.arms]
    assert rep_names == ["R0+", "R2_fold", "R3_derived"]
    assert len({arm.trunk_readout_sha256 for arm in res.arms}) == 1
    r2_arm = next(arm for arm in res.arms if arm.representation_name == "R2_fold")
    r3_arm = next(arm for arm in res.arms if arm.representation_name == "R3_derived")
    assert r2_arm.param_count == r3_arm.param_count
