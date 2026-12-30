"""Innovation 1 controlled dual-backbone training and paired statistics."""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn

from cipher_agent.innovation1.data import (
    generate_random_key_pair_split,
    load_cipher_module_from_path,
)
from cipher_agent.innovation1.diff_search import select_best_input_diff_two_stage
from cipher_agent.innovation1.encoder import encode_bits
from cipher_agent.innovation1.models import (
    FlexibleUnifiedRepMLP,
    FlexibleUnifiedRepResNet,
)
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    VerifiedCipherArtifact,
    validate_hex_string,
)
from cipher_agent.schemas.experiment import (
    ArmResult,
    BudgetPolicy,
    EpochPoint,
    Innovation1Result,
)
from cipher_agent.schemas.representation import RepresentationSpec, TopologyDiagnosis
from cipher_agent.storage.run_store import RunStore

Model = FlexibleUnifiedRepResNet | FlexibleUnifiedRepMLP
_RESNET_BACKBONE = "FlexibleUnifiedRepResNet"
_MLP_BACKBONE = "FlexibleUnifiedRepMLP"
_EXACT_MCNEMAR_THRESHOLD = 200
_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def wilson_interval(
    correct: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return the Wilson score confidence interval for a binomial proportion."""

    if type(correct) is not int or type(total) is not int:
        raise ValueError("correct and total must be ints")
    if total < 1:
        raise ValueError("total must be positive")
    if correct < 0 or correct > total:
        raise ValueError("correct must be between 0 and total")
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError("z must be a positive finite number")
    p = correct / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denominator
    half_width = (
        z * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total)) / denominator
    )
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return float(low), float(high)


def mcnemar_exact_or_cc(
    baseline_correct: np.ndarray, candidate_correct: np.ndarray
) -> tuple[float, float]:
    """Return continuity-corrected McNemar chi-square and two-sided p-value.

    Discordant counts are extracted from paired correctness arrays. The
    p-value uses the exact two-sided binomial test for small discordant counts
    and the asymptotic chi-square tail ``erfc(sqrt(chi2 / 2))`` otherwise.
    """

    baseline = np.asarray(baseline_correct).astype(bool).reshape(-1)
    candidate = np.asarray(candidate_correct).astype(bool).reshape(-1)
    if baseline.shape != candidate.shape:
        raise ValueError("baseline_correct and candidate_correct must have equal shape")
    if baseline.size == 0:
        return 0.0, 1.0
    baseline_only = int(np.count_nonzero(baseline & ~candidate))
    candidate_only = int(np.count_nonzero(~baseline & candidate))
    discordant = baseline_only + candidate_only
    if discordant == 0:
        return 0.0, 1.0
    difference = abs(candidate_only - baseline_only)
    chi2 = (max(0.0, float(difference) - 1.0) ** 2) / float(discordant)
    if discordant <= _EXACT_MCNEMAR_THRESHOLD:
        tail = min(candidate_only, baseline_only)
        tail_mass = sum(math.comb(discordant, k) for k in range(tail + 1))
        p_value = min(1.0, 2.0 * float(tail_mass) / float(2**discordant))
    else:
        p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return float(chi2), float(min(1.0, max(0.0, p_value)))


def _derive_seed(base: int, *parts: object) -> int:
    digest = hashlib.sha256()
    digest.update(str(base).encode("ascii"))
    for part in parts:
        digest.update(b"\x00")
        digest.update(str(part).encode("ascii"))
    return int.from_bytes(digest.digest()[:8], "big")


def _resolve_device(device: str) -> torch.device:
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string")
    text = device.strip()
    if text == "cpu":
        return torch.device("cpu")
    if text == "cuda" or text.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError(f"requested CUDA device {device!r} is unavailable")
        if ":" in text:
            index_text = text.split(":", 1)[1]
            if not index_text.isdigit():
                raise ValueError(f"invalid CUDA device: {device!r}")
        return torch.device(text if ":" in text else "cuda:0")
    raise ValueError(f"unsupported device: {device!r}")


def _baseline_representation(block_bits: int) -> RepresentationSpec:
    return RepresentationSpec(
        name="R0+",
        kind="R0+",
        block_bits=block_bits,
        channels=3,
        length=block_bits,
        rationale="Always-retained R0+ baseline representation.",
    )


def _construct_model(is_mlp: bool, rep: RepresentationSpec, block_bits: int) -> Model:
    if is_mlp:
        return FlexibleUnifiedRepMLP(
            channels_in=rep.channels, length=rep.length, block_bits=block_bits
        )
    return FlexibleUnifiedRepResNet(
        channels_in=rep.channels, length=rep.length, block_bits=block_bits
    )


def _evaluate(
    model: Model,
    features: Tensor,
    labels: Tensor,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    model.eval()
    total = int(features.shape[0])
    if total < 1:
        raise ValueError("evaluation panel must be non-empty")
    logits_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch = features[start : start + batch_size].to(device)
            logits = cast(Tensor, model(batch))
            if logits.shape != (batch.shape[0], 1):
                raise ValueError("model produced invalid logits shape")
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("model produced non-finite logits")
            logits_chunks.append(logits.detach().cpu().numpy().astype(np.float64))
    logits_np = np.concatenate(logits_chunks, axis=0).reshape(-1)
    labels_np = labels.detach().cpu().numpy().astype(np.float64).reshape(-1)
    if logits_np.size != labels_np.size or logits_np.size != total:
        raise ValueError("evaluation logits/labels size mismatch")
    if not np.isin(labels_np, [0.0, 1.0]).all():
        raise ValueError("labels must be binary {0, 1}")
    losses = (
        np.maximum(logits_np, 0.0)
        - logits_np * labels_np
        + np.log1p(np.exp(-np.abs(logits_np)))
    )
    bce = float(np.mean(losses, dtype=np.float64))
    correct = (logits_np >= 0.0) == (labels_np == 1.0)
    accuracy = float(np.mean(correct, dtype=np.float64))
    return logits_np, accuracy, bce, correct


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".pt")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class _ArmFit:
    arm_result: ArmResult
    test_correct: np.ndarray


def _build_gpd_callable(
    rep: RepresentationSpec,
    cipher_module: Any,
    spec: CipherSpecIR,
    selected_rounds: int,
) -> Callable[[Tensor], Tensor] | None:
    """Build a deterministic Stage-2 GPD transform callable when cipher calls are needed."""
    if rep.kind != "R3_derived":
        return None
    params = rep.gpd_params or {}
    if rep.gpd_mode == "feistel_round_diff" and rep.word_grid is not None:
        _rows, width = rep.word_grid
        pass_word = int(params.get("pass_word", 1))
        upd_word = int(params.get("upd_word", 0))
        in_word = int(params.get("in_word", 0))
        round_idx = int(params.get("round_idx", selected_rounds - 1))
        key_bytes = max(1, spec.key_bits // 8)
        zero_rks = cipher_module.expand_key(
            b"\x00" * key_bytes, max(selected_rounds, round_idx + 1)
        )
        raw_rk = zero_rks[round_idx]
        if isinstance(raw_rk, int):
            zero_rk: Any = 0
        elif isinstance(raw_rk, (bytes, bytearray)):
            zero_rk = bytes(len(raw_rk))
        elif isinstance(raw_rk, np.ndarray):
            zero_rk = np.zeros_like(raw_rk)
        else:
            zero_rk = raw_rk

        def _feistel_derived(bits: Tensor) -> Tensor:
            device = bits.device
            arr = bits.detach().cpu().numpy()
            n = int(arr.shape[0])
            c0 = (arr[:, 0, 0] >= 0.5).astype(np.uint8)
            c1 = (arr[:, 0, 1] >= 0.5).astype(np.uint8)
            w0_pass = c0[:, pass_word * width : (pass_word + 1) * width]
            w1_pass = c1[:, pass_word * width : (pass_word + 1) * width]
            w0_upd = c0[:, upd_word * width : (upd_word + 1) * width]
            w1_upd = c1[:, upd_word * width : (upd_word + 1) * width]
            probe0 = np.zeros((n, 2, width), dtype=np.uint8)
            probe1 = np.zeros((n, 2, width), dtype=np.uint8)
            probe0[:, in_word, :] = w0_pass
            probe1[:, in_word, :] = w1_pass
            f0 = np.asarray(
                cipher_module.encrypt_round(
                    probe0.reshape(n, spec.block_bits), zero_rk, round_idx
                ),
                dtype=np.uint8,
            )[:, upd_word * width : (upd_word + 1) * width]
            f1 = np.asarray(
                cipher_module.encrypt_round(
                    probe1.reshape(n, spec.block_bits), zero_rk, round_idx
                ),
                dtype=np.uint8,
            )[:, upd_word * width : (upd_word + 1) * width]
            derived_np = ((w0_upd ^ w1_upd) ^ (f0 ^ f1)).astype(np.float32)
            return torch.from_numpy(derived_np).to(device=device)

        return _feistel_derived

    if rep.gpd_mode == "zero_key_linear_unmix":
        key_bytes = max(1, spec.key_bits // 8)
        zero_key = b"\x00" * key_bytes

        def _linear_unmix(bits: Tensor) -> Tensor:
            device = bits.device
            arr = bits.detach().cpu().numpy()
            c0 = (arr[:, 0, 0] >= 0.5).astype(np.uint8)
            c1 = (arr[:, 0, 1] >= 0.5).astype(np.uint8)
            u0 = np.asarray(
                cipher_module.decrypt_blocks(c0, zero_key, 1), dtype=np.float32
            )
            u1 = np.asarray(
                cipher_module.decrypt_blocks(c1, zero_key, 1), dtype=np.float32
            )
            stacked = np.stack((u0, u1), axis=1)[:, None, :, :]
            return torch.from_numpy(stacked).to(device=device)

        return _linear_unmix

    return None


def _fit_arm(
    *,
    arm_name: str,
    backbone: str,
    rep: RepresentationSpec,
    is_mlp: bool,
    arm_index: int,
    block_bits: int,
    features_train: Tensor,
    features_dev: Tensor,
    features_test: Tensor,
    labels_train: Tensor,
    labels_dev: Tensor,
    labels_test: Tensor,
    epoch_orders: list[np.ndarray],
    budget: BudgetPolicy,
    device: torch.device,
    store: RunStore,
    attempt_dir: Path,
    shared_seed: int,
) -> _ArmFit:
    model = _construct_model(is_mlp, rep, block_bits)
    adapter_seed = _derive_seed(budget.seed, "innovation1", "adapter", arm_index) & (
        (1 << 63) - 1
    )
    model.initialize_paired(shared_seed=shared_seed, adapter_seed=adapter_seed)
    trunk_sha = model.trunk_readout_sha256()
    param_count = model.parameter_count()
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    n_train = int(features_train.shape[0])
    batch_size = budget.batch_size
    curve: list[EpochPoint] = []
    best_dev_bce = float("inf")
    best_dev_acc = 0.0
    best_epoch = 0
    best_state_bytes: bytes | None = None

    for epoch in range(budget.epochs):
        model.train()
        order = epoch_orders[epoch]
        total_loss = 0.0
        total_count = 0
        for start in range(0, n_train, batch_size):
            batch_indices = order[start : start + batch_size]
            index_tensor = torch.from_numpy(
                np.asarray(batch_indices, dtype=np.int64)
            )
            inputs = features_train.index_select(0, index_tensor.to(device))
            targets = labels_train.index_select(0, index_tensor).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = cast(Tensor, model(inputs))
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
            batch_count = int(index_tensor.numel())
            total_loss += float(loss.detach().item()) * batch_count
            total_count += batch_count
        train_loss = max(0.0, total_loss / max(1, total_count))
        _, dev_acc, dev_bce, _ = _evaluate(
            model, features_dev, labels_dev, device, batch_size
        )
        dev_bce = max(0.0, dev_bce)
        curve.append(
            EpochPoint(
                epoch=epoch,
                train_loss=train_loss,
                dev_acc=dev_acc,
                dev_bce=dev_bce,
            )
        )
        if dev_bce < best_dev_bce:
            best_dev_bce = dev_bce
            best_dev_acc = dev_acc
            best_epoch = epoch
            state = {
                name: tensor.detach().cpu().contiguous()
                for name, tensor in model.state_dict().items()
            }
            buffer = io.BytesIO()
            torch.save(state, buffer)
            best_state_bytes = buffer.getvalue()

    if best_state_bytes is None:
        raise RuntimeError("training did not produce a best checkpoint")

    slug = _SLUG_RE.sub("_", arm_name).strip("_") or "arm"
    checkpoint_path = attempt_dir / "checkpoints" / f"{arm_index:02d}_{slug}.pt"
    _write_bytes_atomic(checkpoint_path, best_state_bytes)
    checkpoint_sha = hashlib.sha256(best_state_bytes).hexdigest()
    artifact_key = f"innovation1_checkpoint_{arm_index:02d}_{slug}"
    recorded_sha = store.record_artifact(artifact_key, checkpoint_path)
    if recorded_sha != checkpoint_sha:
        raise RuntimeError("checkpoint manifest SHA-256 mismatch")

    reloaded = _construct_model(is_mlp, rep, block_bits)
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise RuntimeError("checkpoint payload is not a state dict")
    reloaded.load_state_dict(cast(dict[str, Tensor], loaded), strict=True)
    reloaded = reloaded.to(device)
    _, test_acc, test_bce, test_correct = _evaluate(
        reloaded, features_test, labels_test, device, batch_size
    )
    test_bce = max(0.0, test_bce)
    correct_count = int(np.count_nonzero(test_correct))
    ci_low, ci_high = wilson_interval(correct_count, int(test_correct.size))
    arm_result = ArmResult(
        arm_name=arm_name,
        backbone=backbone,
        representation_name=rep.name,
        param_count=param_count,
        trunk_readout_sha256=trunk_sha,
        best_epoch=best_epoch,
        dev_acc=best_dev_acc,
        dev_bce=best_dev_bce,
        test_acc=test_acc,
        test_bce=test_bce,
        wilson_ci_low=ci_low,
        wilson_ci_high=ci_high,
        learning_curve=curve,
        checkpoint_path=str(checkpoint_path.resolve()),
        checkpoint_sha256=checkpoint_sha,
    )
    return _ArmFit(arm_result=arm_result, test_correct=test_correct)


def run_innovation1_experiment(
    artifact: VerifiedCipherArtifact,
    diagnosis: TopologyDiagnosis,
    budget: BudgetPolicy,
    store: RunStore,
    *,
    rounds: int | None = None,
    input_diff_hex: str | None = None,
) -> Innovation1Result:
    """Run the controlled Innovation 1 representation comparison."""

    if not artifact.verification.passed:
        raise ValueError("Innovation 1 requires a verified cipher artifact")
    spec = artifact.spec
    if diagnosis.block_bits != spec.block_bits:
        raise ValueError("diagnosis block_bits does not match cipher spec block_bits")
    device = _resolve_device(budget.device)
    cipher_module = load_cipher_module_from_path(Path(artifact.module_path))

    selected_rounds = spec.total_rounds if rounds is None else rounds
    if type(selected_rounds) is not int or selected_rounds < 1:
        raise ValueError("rounds must be a positive int")
    if selected_rounds > spec.total_rounds:
        raise ValueError("rounds cannot exceed cipher spec total_rounds")

    if store.current_attempt is None:
        store.start_attempt()
    attempt_dir = store.current_attempt
    if attempt_dir is None:
        raise RuntimeError("failed to create run attempt directory")

    baseline = next(
        (
            candidate
            for candidate in diagnosis.candidates
            if candidate.name == "R0+" and candidate.kind == "R0+"
        ),
        None,
    )
    if baseline is None:
        baseline = _baseline_representation(spec.block_bits)
    if baseline.block_bits != spec.block_bits:
        raise ValueError("baseline representation block_bits mismatch")
    selected: RepresentationSpec
    if diagnosis.selected_representation == baseline.name:
        selected = baseline
    else:
        selected_candidate = next(
            (
                candidate
                for candidate in diagnosis.candidates
                if candidate.name == diagnosis.selected_representation
            ),
            None,
        )
        if selected_candidate is None:
            raise ValueError(
                "selected representation not found in diagnosis candidates: "
                f"{diagnosis.selected_representation!r}"
            )
        selected = selected_candidate
    if selected.block_bits != spec.block_bits:
        raise ValueError("selected representation block_bits mismatch")

    if input_diff_hex is None:
        probe_rep = selected
        if probe_rep.kind == "R3_derived":
            stage1_rep = next(
                (
                    candidate
                    for candidate in diagnosis.candidates
                    if candidate.name == diagnosis.stage1_representation
                    and candidate.kind != "R3_derived"
                ),
                None,
            )
            probe_rep = stage1_rep if stage1_rep is not None else baseline
        diff_report = select_best_input_diff_two_stage(
            cipher_module,
            spec,
            probe_rep,
            budget,
            target_rounds=selected_rounds,
            device=device,
            top_k=3,
        )
        resolved_diff = diff_report.selected_diff_hex
        if not store.has_completed_step("diff_search.json"):
            store.write_json_atomic(
                "diff_search.json", diff_report.model_dump(mode="json")
            )
        store.append_event(
            {
                "event": "input_diff_selected",
                "node": "run_innovation1",
                "method": diff_report.method,
                "selected_diff_hex": resolved_diff,
                "probe_round": diff_report.probe_round,
                "neural_eval_round": diff_report.neural_eval_round,
                "candidates_evaluated": diff_report.total_candidates_evaluated,
                "top_candidates": [
                    {
                        "diff_hex": c.diff_hex,
                        "source": c.source,
                        "static_score": c.static_score,
                        "neural_dev_acc": c.neural_dev_acc,
                    }
                    for c in diff_report.top_candidates[:3]
                ],
            }
        )
    else:
        validate_hex_string(input_diff_hex)
        resolved_diff = input_diff_hex
    validate_hex_string(resolved_diff)

    train_bits, train_labels = generate_random_key_pair_split(
        cipher_module,
        spec,
        selected_rounds,
        resolved_diff,
        budget.train_samples,
        _derive_seed(budget.seed, "innovation1", "data", "train"),
    )
    dev_bits, dev_labels = generate_random_key_pair_split(
        cipher_module,
        spec,
        selected_rounds,
        resolved_diff,
        budget.dev_samples,
        _derive_seed(budget.seed, "innovation1", "data", "dev"),
    )
    test_bits, test_labels = generate_random_key_pair_split(
        cipher_module,
        spec,
        selected_rounds,
        resolved_diff,
        budget.test_samples,
        _derive_seed(budget.seed, "innovation1", "data", "test"),
    )
    train_bits = train_bits.to(device)
    dev_bits = dev_bits.to(device)
    test_bits = test_bits.to(device)

    representations: list[RepresentationSpec] = [baseline]
    # When Stage-2 GPD is selected and a distinct Stage-1 geometric alignment
    # exists, run the full 3-stage ablation: R0+ -> Stage-1 -> Stage-2 GPD.
    if (
        diagnosis.stage1_representation is not None
        and diagnosis.stage1_representation not in {baseline.name, selected.name}
    ):
        stage1_cand = next(
            (
                candidate
                for candidate in diagnosis.candidates
                if candidate.name == diagnosis.stage1_representation
            ),
            None,
        )
        if stage1_cand is not None and stage1_cand.block_bits == spec.block_bits:
            representations.append(stage1_cand)
    if selected.name != baseline.name:
        representations.append(selected)

    arm_plan: list[tuple[str, str, RepresentationSpec, bool]] = []
    used_names: set[str] = set()
    for rep in representations:
        names: list[tuple[str, str, bool]] = [
            (rep.name, _RESNET_BACKBONE, False),
        ]
        if budget.include_mlp_control:
            names.append((f"{rep.name}_mlp", _MLP_BACKBONE, True))
        for raw_name, backbone, is_mlp in names:
            arm_name = raw_name
            suffix = 2
            while arm_name in used_names:
                arm_name = f"{raw_name}_{suffix}"
                suffix += 1
            used_names.add(arm_name)
            arm_plan.append((arm_name, backbone, rep, is_mlp))

    epoch_orders = [
        np.random.default_rng(
            _derive_seed(budget.seed, "innovation1", "shuffle", epoch)
        ).permutation(budget.train_samples).astype(np.int64)
        for epoch in range(budget.epochs)
    ]
    shared_seed = _derive_seed(budget.seed, "innovation1", "shared") & ((1 << 63) - 1)
    feature_cache: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    arm_fits: list[_ArmFit] = []
    for arm_index, (arm_name, backbone, rep, is_mlp) in enumerate(arm_plan):
        if rep.name not in feature_cache:
            derived_fn = _build_gpd_callable(
                rep, cipher_module, spec, selected_rounds
            )
            feature_cache[rep.name] = (
                encode_bits(train_bits, rep, derived_fn=derived_fn),
                encode_bits(dev_bits, rep, derived_fn=derived_fn),
                encode_bits(test_bits, rep, derived_fn=derived_fn),
            )
        features_train, features_dev, features_test = feature_cache[rep.name]
        fit = _fit_arm(
            arm_name=arm_name,
            backbone=backbone,
            rep=rep,
            is_mlp=is_mlp,
            arm_index=arm_index,
            block_bits=spec.block_bits,
            features_train=features_train,
            features_dev=features_dev,
            features_test=features_test,
            labels_train=train_labels,
            labels_dev=dev_labels,
            labels_test=test_labels,
            epoch_orders=epoch_orders,
            budget=budget,
            device=device,
            store=store,
            attempt_dir=attempt_dir,
            shared_seed=shared_seed,
        )
        arm_fits.append(fit)

    baseline_fit = next(
        fit
        for fit in arm_fits
        if fit.arm_result.backbone == _RESNET_BACKBONE
        and fit.arm_result.representation_name == baseline.name
    )
    if selected.name == baseline.name:
        selected_fit = baseline_fit
    else:
        selected_fit = next(
            fit
            for fit in arm_fits
            if fit.arm_result.backbone == _RESNET_BACKBONE
            and fit.arm_result.representation_name == selected.name
        )

    delta_acc = (
        selected_fit.arm_result.test_acc - baseline_fit.arm_result.test_acc
    )
    chi2, p_value = mcnemar_exact_or_cc(
        baseline_fit.test_correct, selected_fit.test_correct
    )
    result = Innovation1Result(
        cipher_name=spec.name,
        rounds=selected_rounds,
        input_diff_hex=resolved_diff,
        selected_representation=diagnosis.selected_representation,
        arms=[fit.arm_result for fit in arm_fits],
        baseline_vs_best_delta_acc=float(delta_acc),
        mcnemar_chi2=float(chi2),
        mcnemar_p_value=float(p_value),
        status="COMPLETED",
    )
    store.write_json_atomic("innovation1_result.json", result.model_dump(mode="json"))
    return result
