from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn

from cipher_agent.innovation1.data import load_cipher_module_from_path
from cipher_agent.innovation1.models import FlexibleUnifiedRepResNet
from cipher_agent.innovation2.fusion import (
    GeneralizedPeelPairNet,
    build_differential_optimizer,
)
from cipher_agent.innovation2.peelers import build_peeler, select_peeler_kind
from cipher_agent.innovation2.runner import (
    _generate_fixed_key_panels,
    run_innovation2_experiment,
)
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    FinalRoundSpec,
    SandboxVerificationReport,
    VerifiedCipherArtifact,
    WordLayout,
)
from cipher_agent.schemas.experiment import BudgetPolicy, Innovation2Result, PeelerKind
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
    base = (master_key[0] << 8) | master_key[1]
    return [((base + 0x1357 * (idx + 1)) & 0xFFFF) for idx in range(total_rounds)]


def _key_bits(round_key: int) -> np.ndarray:
    shifts = np.arange(BLOCK_BITS - 1, -1, -1, dtype=np.int64)
    return (((int(round_key) & 0xFFFF) >> shifts) & 1).astype(np.uint8)


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = np.asarray(state, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != BLOCK_BITS:
        raise ValueError("state must have shape (N, 16)")
    return (arr ^ _key_bits(int(round_key))[None, :]).astype(np.uint8)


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


def decrypt_blocks(ciphertexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    arr = np.asarray(ciphertexts)
    if arr.ndim != 2 or arr.shape[1] != BLOCK_BITS:
        raise ValueError("ciphertexts must have shape (N, 16)")
    if not bool(np.all((arr == 0) | (arr == 1))):
        raise ValueError("ciphertexts must contain only 0/1 bits")
    state = arr.astype(np.uint8)
    round_keys = expand_key(key, rounds)
    for round_idx in range(rounds - 1, -1, -1):
        state = state ^ _key_bits(round_keys[round_idx])[None, :]
    return state
'''


def _make_spec(
    family: str,
    *,
    has_modular_addition: bool = False,
    has_linear_mix: bool = False,
    total_rounds: int = 2,
) -> CipherSpecIR:
    return CipherSpecIR(
        name="TOY2-16",
        family=cast(Any, family),
        block_bits=16,
        key_bits=16,
        total_rounds=total_rounds,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=8),
        final_round=FinalRoundSpec(
            operations=["xor_round_key"],
            has_bit_permutation=False,
            has_word_rotations=False,
            word_rotations=[],
            has_modular_addition=has_modular_addition,
            has_linear_mix=has_linear_mix,
            feistel_like=family == "Feistel",
        ),
    )


def _make_rep() -> RepresentationSpec:
    return RepresentationSpec(
        name="R0+", kind="R0+", block_bits=16, channels=3, length=16
    )


def _make_diagnosis(rep: RepresentationSpec) -> TopologyDiagnosis:
    return TopologyDiagnosis(
        block_bits=16,
        coupling_pairs=[(0, 1)],
        detected_word_grid=None,
        detected_word_rotations=None,
        detected_permutation=None,
        feistel_derived_verified=False,
        candidates=[rep],
        selected_representation=rep.name,
    )


def _write_toy_cipher(tmp_path: Path) -> Path:
    module_path = tmp_path / "toy2_cipher.py"
    module_path.write_text(_TOY_CIPHER_SOURCE, encoding="utf-8")
    return module_path


def _make_artifact(module_path: Path) -> VerifiedCipherArtifact:
    spec = _make_spec("SPN")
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


def test_peel_pair_net_zero_cross_half_leakage() -> None:
    block_bits = 16
    rep = _make_rep()
    word_layout = WordLayout(num_words=2, word_bits=8)
    peeler = build_peeler("generic_bit_bilstm", block_bits, word_layout)
    classifier = FlexibleUnifiedRepResNet(
        channels_in=rep.channels, length=rep.length, block_bits=block_bits
    )
    net = GeneralizedPeelPairNet(peeler, classifier, rep, block_bits).eval()
    generator = torch.Generator().manual_seed(11)
    inputs = torch.randint(0, 2, (4, 1, 2, block_bits), generator=generator).float()
    perturbed = inputs.clone()
    perturbed[:, 0, 1, :] = 1.0 - perturbed[:, 0, 1, :]

    with torch.no_grad():
        cls_a, peel_a = net.forward_with_peel(inputs)
        cls_b, peel_b = net.forward_with_peel(perturbed)
    assert cls_a.shape == (4, 1)
    assert cls_b.shape == (4, 1)
    assert peel_a.shape == (4, 2, block_bits)
    max_diff = float((peel_a[:, 0, :] - peel_b[:, 0, :]).abs().max().item())
    assert max_diff == 0.0
    assert not torch.equal(peel_a[:, 1, :], peel_b[:, 1, :])

    flat = inputs.reshape(4, 2 * block_bits)
    with torch.no_grad():
        cls_flat, peel_flat = net.forward_with_peel(flat)
    assert torch.allclose(cls_flat, cls_a)
    assert torch.allclose(peel_flat, peel_a)


def test_peel_pair_net_gradients_flow_through_sigmoid_to_peeler() -> None:
    block_bits = 16
    rep = _make_rep()
    word_layout = WordLayout(num_words=2, word_bits=8)
    peeler = build_peeler("spn_group_lstm", block_bits, word_layout)
    classifier = FlexibleUnifiedRepResNet(
        channels_in=rep.channels, length=rep.length, block_bits=block_bits
    )
    net = GeneralizedPeelPairNet(peeler, classifier, rep, block_bits)
    generator = torch.Generator().manual_seed(23)
    inputs = torch.randint(0, 2, (8, 1, 2, block_bits), generator=generator).float()
    labels = torch.tensor(
        [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float32
    ).reshape(8, 1)
    criterion = nn.BCEWithLogitsLoss()
    cls_logits, _ = net.forward_with_peel(inputs)
    loss = criterion(cls_logits, labels)
    loss.backward()
    peeler_grads = [parameter.grad for parameter in net.peeler.parameters()]
    assert peeler_grads
    assert all(grad is not None for grad in peeler_grads)
    total_grad = sum(
        float(cast(Tensor, grad).abs().sum().item()) for grad in peeler_grads
    )
    assert total_grad > 0.0

    optimizer = build_differential_optimizer(
        net, base_lr=1e-3, peeler_lr_ratio=0.2, weight_decay=1e-5
    )
    groups = optimizer.param_groups
    assert len(groups) == 2
    peeler_lr = float(groups[0]["lr"])
    classifier_lr = float(groups[1]["lr"])
    assert abs(peeler_lr - 2e-4) < 1e-12
    assert abs(classifier_lr - 1e-3) < 1e-12
    assert abs(classifier_lr / peeler_lr - 5.0) < 1e-9


def test_peeler_selection_matches_arx_spn_feistel_specs() -> None:
    rep = _make_rep()
    diagnosis = _make_diagnosis(rep)
    assert select_peeler_kind(_make_spec("ARX"), diagnosis) == "arx_carry_lstm"
    assert (
        select_peeler_kind(
            _make_spec("Feistel", has_modular_addition=True), diagnosis
        )
        == "arx_carry_lstm"
    )
    assert select_peeler_kind(_make_spec("SPN"), diagnosis) == "spn_group_lstm"
    assert (
        select_peeler_kind(_make_spec("Unknown", has_linear_mix=True), diagnosis)
        == "spn_group_lstm"
    )
    assert select_peeler_kind(_make_spec("Feistel"), diagnosis) == "generic_bit_bilstm"
    assert select_peeler_kind(_make_spec("Hybrid"), diagnosis) == "generic_bit_bilstm"

    block_bits = 16
    word_layout = WordLayout(num_words=2, word_bits=8)
    kinds: tuple[PeelerKind, ...] = (
        "arx_carry_lstm",
        "spn_group_lstm",
        "generic_bit_bilstm",
    )
    for kind in kinds:
        peeler = build_peeler(kind, block_bits, word_layout)
        inputs = torch.randint(0, 2, (3, block_bits)).float()
        logits = peeler(inputs)
        assert logits.shape == (3, block_bits)
        assert logits.dtype == torch.float32
        assert bool(torch.isfinite(logits).all())


def test_fixed_key_panel_disjointness_and_no_key_in_result_json(tmp_path: Path) -> None:
    spec = _make_spec("SPN")
    panels = _generate_fixed_key_panels(spec, 16, 8, 8, seed=123)
    arrays = [
        panels.train_first,
        panels.train_second_neg,
        panels.dev_first,
        panels.dev_second_neg,
        panels.test_first,
        panels.test_second_neg,
    ]
    combined = np.concatenate(arrays, axis=0)
    assert combined.shape == (64, 16)
    rows = {tuple(int(value) for value in row) for row in combined}
    assert len(rows) == 64
    again = _generate_fixed_key_panels(spec, 16, 8, 8, seed=123)
    assert np.array_equal(panels.train_first, again.train_first)
    assert np.array_equal(panels.test_second_neg, again.test_second_neg)

    module_path = _write_toy_cipher(tmp_path)
    artifact = _make_artifact(module_path)
    rep = _make_rep()
    diagnosis = _make_diagnosis(rep)
    budget = BudgetPolicy(
        execution_mode="demo_fast",
        device="cpu",
        train_samples=16,
        dev_samples=8,
        test_samples=8,
        batch_size=16,
        epochs=1,
        scan_train_samples=8,
        scan_dev_samples=4,
        scan_test_samples=4,
        scan_epochs=1,
        max_scan_rounds=1,
        max_peel_rounds=1,
        peel_epochs=1,
        fusion_epochs=1,
        seed=20261225,
    )
    store = RunStore.claim(tmp_path / "runs", "innovation2-no-key")
    store.start_attempt()
    result = run_innovation2_experiment(
        artifact, diagnosis, rep, "8000", budget, store, forced_round=1
    )
    assert store.current_attempt is not None
    result_path = store.current_attempt / "innovation2_result.json"
    assert result_path.is_file()
    text = result_path.read_text(encoding="utf-8")
    payload = json.loads(text)
    assert_no_runtime_secrets(payload)
    assert "master_key" not in text
    assert "key_hex" not in text
    assert_no_runtime_secrets(result.model_dump(mode="json"))
    assert store.verify_manifest() is True


def test_innovation2_runner_cpu_smoke_scans_probes_and_runs_fusion(
    tmp_path: Path,
) -> None:
    module_path = _write_toy_cipher(tmp_path)
    module = load_cipher_module_from_path(module_path)
    assert callable(getattr(module, "decrypt_blocks", None))
    artifact = _make_artifact(module_path)
    baseline = _make_rep()
    rep = RepresentationSpec(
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
        candidates=[baseline, rep],
        selected_representation=rep.name,
    )
    budget = BudgetPolicy(
        execution_mode="demo_fast",
        device="cpu",
        train_samples=128,
        dev_samples=32,
        test_samples=32,
        batch_size=32,
        epochs=1,
        scan_train_samples=128,
        scan_dev_samples=32,
        scan_test_samples=32,
        scan_epochs=3,
        max_scan_rounds=2,
        max_peel_rounds=1,
        peel_epochs=20,
        fusion_epochs=1,
        seed=20261225,
    )
    store = RunStore.claim(tmp_path / "runs", "innovation2-cpu-smoke")
    store.start_attempt()
    result = run_innovation2_experiment(artifact, diagnosis, rep, "8000", budget, store)
    assert isinstance(result, Innovation2Result)
    assert result.cipher_name == "TOY2-16"
    assert result.status == "COMPLETED"
    assert result.input_diff_hex == "8000"
    assert result.near_random_round == 2
    assert [point.rounds for point in result.frontier_scan] == [1, 2]
    for point in result.frontier_scan:
        assert 0.0 <= point.wilson_ci_low <= point.wilson_ci_high <= 1.0
    assert result.public_unmix_test_acc is not None
    assert 0.0 <= result.public_unmix_test_acc <= 1.0
    assert len(result.peel_probes) == 1
    probe = result.peel_probes[0]
    assert probe.peel_rounds == 1
    assert probe.peeler_kind == "spn_group_lstm"
    checkpoint = Path(probe.checkpoint_path)
    assert checkpoint.is_file()
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == probe.checkpoint_sha256
    assert result.selected_peel_rounds == 1
    assert result.selected_peeler_kind == "spn_group_lstm"
    arm_names = {arm.arm_name for arm in result.arms}
    assert arm_names == {"direct_r2", "frozen_peel_k1", "soft_gated_e2e_k1"}
    for arm in result.arms:
        assert arm.rounds == 2
        assert 0.0 <= arm.wilson_ci_low <= arm.wilson_ci_high <= 1.0
        assert len(arm.learning_curve) == 1
        assert 0.0 <= arm.test_acc <= 1.0
    frozen_arm = next(arm for arm in result.arms if arm.arm_name == "frozen_peel_k1")
    e2e_arm = next(arm for arm in result.arms if arm.arm_name == "soft_gated_e2e_k1")
    assert frozen_arm.peel_exact_acc is not None
    assert e2e_arm.peel_exact_acc is not None
    assert frozen_arm.learning_curve[0].peel_exact_acc is not None
    assert e2e_arm.learning_curve[0].peel_exact_acc is not None
    assert store.current_attempt is not None
    result_path = store.current_attempt / "innovation2_result.json"
    assert result_path.is_file()
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert_no_runtime_secrets(payload)
    assert store.verify_manifest() is True
