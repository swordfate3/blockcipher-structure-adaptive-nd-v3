from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import get_type_hints

import pytest
from pydantic import ValidationError

from cipher_agent.schemas import (
    AnalysisState,
    ArmResult,
    BudgetPolicy,
    CipherSpecIR,
    CovScore,
    EpochPoint,
    FinalRoundSpec,
    Innovation1Result,
    Innovation2ArmResult,
    Innovation2Result,
    KatVector,
    PeelProbeResult,
    RepresentationSpec,
    RoundScanPoint,
    SandboxVerificationReport,
    TopologyDiagnosis,
    VerifiedCipherArtifact,
    WordLayout,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _kat() -> KatVector:
    return KatVector(
        plaintext_hex="0000000000000000",
        key_hex="0000000000000000",
        ciphertext_hex="0000000000000000",
        rounds=8,
    )


def _spec(**overrides: object) -> CipherSpecIR:
    data: dict[str, object] = {
        "name": "TOY64",
        "family": "ARX",
        "block_bits": 64,
        "key_bits": 64,
        "total_rounds": 8,
        "bit_order": "MSB0",
        "word_layout": WordLayout(num_words=2, word_bits=32),
        "final_round": FinalRoundSpec(
            operations=["xor", "rot"],
            has_bit_permutation=False,
            has_word_rotations=True,
            word_rotations=[8, 1],
            has_modular_addition=True,
            has_linear_mix=False,
            feistel_like=False,
            notes="toy",
        ),
        "recommended_input_diff_hex": "0x0000000000000001",
        "kat_vectors": [_kat()],
        "source_path": "toy.pdf",
        "source_sha256": "abc123",
    }
    data.update(overrides)
    return CipherSpecIR.model_validate(data)


def test_cipher_spec_valid_and_roundtrip() -> None:
    spec = _spec()
    dumped = spec.model_dump()
    assert CipherSpecIR.model_validate(dumped) == spec
    assert spec.kat_vectors[0].rounds == 8


@pytest.mark.parametrize("block_bits", [0, 8, 12, 15, 20, -16])
def test_cipher_spec_rejects_invalid_block_bits(block_bits: int) -> None:
    with pytest.raises(ValidationError):
        _spec(block_bits=block_bits)


def test_cipher_spec_accepts_minimum_block_bits() -> None:
    spec = _spec(block_bits=16, word_layout=WordLayout(num_words=1, word_bits=16))
    assert spec.block_bits == 16


def test_schemas_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        _spec(unexpected_field=1)
    with pytest.raises(ValidationError):
        KatVector.model_validate(
            {
                "plaintext_hex": "00",
                "key_hex": "00",
                "ciphertext_hex": "00",
                "rounds": 1,
                "extra": True,
            }
        )
    with pytest.raises(ValidationError):
        WordLayout.model_validate({"num_words": 1, "word_bits": 64, "extra": 1})


@pytest.mark.parametrize(
    "bad_hex",
    ["", "zz", "0xGG", " 00", "00 ", "0x", "not-hex"],
)
def test_hex_fields_reject_invalid_values(bad_hex: str) -> None:
    with pytest.raises(ValidationError):
        KatVector(
            plaintext_hex=bad_hex,
            key_hex="00",
            ciphertext_hex="00",
            rounds=1,
        )
    with pytest.raises(ValidationError):
        _spec(recommended_input_diff_hex=bad_hex)


def test_hex_fields_accept_plain_and_prefixed_hex() -> None:
    kat = KatVector(
        plaintext_hex="0x00ff",
        key_hex="FF",
        ciphertext_hex="a1b2",
        rounds=1,
    )
    assert kat.key_hex == "FF"
    assert _spec(recommended_input_diff_hex="0000000000000001").recommended_input_diff_hex == (
        "0000000000000001"
    )
    assert _spec(recommended_input_diff_hex=None).recommended_input_diff_hex is None


def test_word_layout_and_final_round_validation() -> None:
    with pytest.raises(ValidationError):
        WordLayout(num_words=0, word_bits=32)
    with pytest.raises(ValidationError):
        WordLayout(num_words=2, word_bits=0)
    with pytest.raises(ValidationError):
        KatVector(plaintext_hex="00", key_hex="00", ciphertext_hex="00", rounds=0)
    with pytest.raises(ValidationError):
        FinalRoundSpec.model_validate({"operations": ["xor"]})


def test_sandbox_report_and_verified_artifact() -> None:
    report = SandboxVerificationReport(
        passed=True,
        ast_safe=True,
        roundtrip_ok=True,
        kat_status="PASS",
        avalanche_ok=True,
        code_sha256="deadbeef",
    )
    artifact = VerifiedCipherArtifact(
        spec=_spec(),
        module_path="attempts/001/cipher.py",
        code_sha256="deadbeef",
        verification=report,
    )
    assert artifact.verification.kat_status == "PASS"
    with pytest.raises(ValidationError):
        SandboxVerificationReport.model_validate(
            {
                "passed": True,
                "ast_safe": True,
                "roundtrip_ok": True,
                "kat_status": "MAYBE",
                "avalanche_ok": True,
                "code_sha256": "deadbeef",
            }
        )


def test_representation_spec_and_cov_score_validation() -> None:
    cov = CovScore(cov_k1=1.0, cov_k3=0.75, cov_k7=0.5, mean_distance=2.0, pair_count=8)
    rep = RepresentationSpec(
        name="R2_rot_fold",
        kind="R2_rot_fold",
        block_bits=64,
        channels=2,
        length=32,
        word_grid=(2, 32),
        inverse_word_rotations=[8, 1],
        cov_score=cov,
    )
    assert rep.word_grid == (2, 32)
    perm = list(reversed(range(64)))
    rep_r1 = RepresentationSpec(
        name="R1_perm",
        kind="R1_perm",
        block_bits=64,
        channels=1,
        length=64,
        bit_permutation=perm,
    )
    assert rep_r1.bit_permutation == perm

    with pytest.raises(ValidationError):
        CovScore(cov_k1=1.1, cov_k3=0.0, cov_k7=0.0, mean_distance=0.0, pair_count=0)
    with pytest.raises(ValidationError):
        CovScore(cov_k1=0.0, cov_k3=0.0, cov_k7=0.0, mean_distance=-1.0, pair_count=0)
    with pytest.raises(ValidationError):
        RepresentationSpec(
            name="bad_perm",
            kind="R1_perm",
            block_bits=64,
            channels=1,
            length=64,
            bit_permutation=[0, 0, 1],
        )
    with pytest.raises(ValidationError):
        RepresentationSpec(
            name="bad_grid",
            kind="R2_fold",
            block_bits=64,
            channels=2,
            length=32,
            word_grid=(3, 16),
        )
    with pytest.raises(ValidationError):
        RepresentationSpec.model_validate(
            {
                "name": "bad_kind",
                "kind": "R9",
                "block_bits": 64,
                "channels": 1,
                "length": 64,
            }
        )


def test_topology_diagnosis_validation() -> None:
    rep = RepresentationSpec(
        name="R0+",
        kind="R0+",
        block_bits=64,
        channels=1,
        length=64,
    )
    diag = TopologyDiagnosis(
        block_bits=64,
        coupling_pairs=[(0, 63), (1, 62)],
        detected_word_grid=(2, 32),
        detected_word_rotations=[8, 1],
        detected_permutation=None,
        feistel_derived_verified=False,
        candidates=[rep],
        selected_representation="R0+",
    )
    assert diag.selected_representation == "R0+"
    with pytest.raises(ValidationError):
        TopologyDiagnosis(
            block_bits=12,
            coupling_pairs=[],
            detected_word_grid=None,
            detected_word_rotations=None,
            detected_permutation=None,
            feistel_derived_verified=False,
            candidates=[],
            selected_representation="R0+",
        )


def test_experiment_models_validate() -> None:
    point = EpochPoint(epoch=1, train_loss=0.5, dev_acc=0.6, dev_bce=0.65, peel_exact_acc=None)
    arm = ArmResult(
        arm_name="resnet_r0",
        backbone="resnet",
        representation_name="R0+",
        param_count=1000,
        trunk_readout_sha256="abc",
        best_epoch=1,
        dev_acc=0.6,
        dev_bce=0.65,
        test_acc=0.61,
        test_bce=0.64,
        wilson_ci_low=0.55,
        wilson_ci_high=0.67,
        learning_curve=[point],
        checkpoint_path="attempts/001/arm.pt",
        checkpoint_sha256="def",
    )
    result1 = Innovation1Result(
        cipher_name="TOY64",
        rounds=8,
        input_diff_hex="0000000000000001",
        selected_representation="R0+",
        arms=[arm],
        baseline_vs_best_delta_acc=0.1,
        mcnemar_chi2=2.5,
        mcnemar_p_value=0.11,
        status="ok",
    )
    assert result1.arms[0].learning_curve[0].epoch == 1

    scan = RoundScanPoint(
        rounds=4,
        test_acc=0.5,
        test_bce=0.69,
        wilson_ci_low=0.45,
        wilson_ci_high=0.55,
        is_near_random=True,
    )
    probe = PeelProbeResult(
        peel_rounds=1,
        peeler_kind="arx_carry_lstm",
        bit_acc=0.9,
        exact_block_acc=0.4,
        feasible=True,
        checkpoint_path="attempts/001/peel.pt",
        checkpoint_sha256="123",
    )
    arm2 = Innovation2ArmResult(
        arm_name="direct",
        rounds=4,
        peel_rounds=0,
        test_acc=0.5,
        test_bce=0.69,
        wilson_ci_low=0.45,
        wilson_ci_high=0.55,
        learning_curve=[point],
    )
    result2 = Innovation2Result(
        cipher_name="TOY64",
        input_diff_hex="0000000000000001",
        frontier_scan=[scan],
        near_random_round=4,
        public_unmix_test_acc=None,
        peel_probes=[probe],
        selected_peel_rounds=1,
        selected_peeler_kind="arx_carry_lstm",
        arms=[arm2],
        status="ok",
    )
    assert result2.selected_peel_rounds == 1

    with pytest.raises(ValidationError):
        EpochPoint(epoch=1, train_loss=0.5, dev_acc=1.5, dev_bce=0.5)
    with pytest.raises(ValidationError):
        Innovation1Result(
            cipher_name="TOY64",
            rounds=8,
            input_diff_hex="zz",
            selected_representation="R0+",
            arms=[arm],
            baseline_vs_best_delta_acc=0.0,
            mcnemar_chi2=0.0,
            mcnemar_p_value=1.0,
            status="ok",
        )


@pytest.mark.parametrize(
    ("filename", "mode"),
    [
        ("budget-smoke.json", "demo_fast"),
        ("budget-screen.json", "screen"),
        ("budget-formal.json", "formal"),
    ],
)
def test_budget_presets_validate_strictly(filename: str, mode: str) -> None:
    path = PROJECT_ROOT / "configs" / filename
    policy = BudgetPolicy.model_validate_json(path.read_text(encoding="utf-8"))
    assert policy.execution_mode == mode
    assert policy.train_samples >= 1
    assert policy.max_llm_calls >= 0
    if mode == "demo_fast":
        assert policy.device == "cpu"
    else:
        assert policy.device == "cuda"


def test_budget_policy_rejects_invalid_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        BudgetPolicy.model_validate({"train_samples": 0})
    with pytest.raises(ValidationError):
        BudgetPolicy.model_validate({"unknown": 1})
    with pytest.raises(ValidationError):
        BudgetPolicy.model_validate({"execution_mode": "turbo"})


def test_analysis_state_is_public_typed_dict() -> None:
    hints = get_type_hints(AnalysisState)
    forbidden = {
        "master_key_bytes",
        "runtime_key_hex",
        "raw_plaintexts",
        "raw_ciphertexts",
        "sample_labels",
    }
    assert forbidden.isdisjoint(hints)
    assert "run_id" in hints
    assert "status" in hints
    state: AnalysisState = {"run_id": "abc", "status": "running"}
    assert state["run_id"] == "abc"


def test_schemas_storage_llm_import_without_torch() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    code = (
        "import sys; "
        "import cipher_agent.schemas, cipher_agent.storage, cipher_agent.llm; "
        "print('torch' in sys.modules)"
    )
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
