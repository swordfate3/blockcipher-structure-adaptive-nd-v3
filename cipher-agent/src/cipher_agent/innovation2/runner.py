"""Innovation 2 experiment runner with fixed-key isolation protocol.

A fixed synthetic master key is generated inside this module from the run seed
and never returned, printed, or written to any JSON/log artifact. Under that
single fixed key, strictly disjoint TRAIN/DEV/TEST plaintext panels are
generated via an affine bijection over ``2 ** block_bits`` so plaintexts never
repeat across splits. The runner scans the direct frontier, probes zero-key
public unmixing, trains structure-aligned peelers for ``k = 1..max_peel_rounds``
and runs controlled direct / frozen-peel / soft-gated end-to-end arms.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from cipher_agent.innovation1.data import load_cipher_module_from_path
from cipher_agent.innovation1.models import FlexibleUnifiedRepResNet
from cipher_agent.innovation1.runner import wilson_interval
from cipher_agent.innovation2.frontier import (
    _binary_metrics,
    _copy_state_dict,
    _derive_seed,
    _resolve_device,
    fit_direct_classifier,
    scan_direct_frontier,
)
from cipher_agent.innovation2.fusion import (
    GeneralizedPeelPairNet,
    build_differential_optimizer,
)
from cipher_agent.innovation2.peelers import (
    build_peeler,
    detect_feistel_branch_mapping,
    select_peeler_kind,
)
from cipher_agent.innovation2.public_unmix import probe_public_unmix
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    VerifiedCipherArtifact,
    WordLayout,
    validate_hex_string,
)
from cipher_agent.schemas.experiment import (
    BudgetPolicy,
    EpochPoint,
    Innovation2ArmResult,
    Innovation2Result,
    PeelerKind,
    PeelProbeResult,
)
from cipher_agent.schemas.representation import RepresentationSpec, TopologyDiagnosis
from cipher_agent.storage.run_store import RunStore, assert_no_runtime_secrets

PEEL_BIT_ACC_THRESHOLD = 0.55


def _hex_to_bits(hex_str: str, block_bits: int) -> np.ndarray:
    validate_hex_string(hex_str)
    text = hex_str.strip()
    if text.startswith(("0x", "0X")):
        text = text[2:]
    if len(text) % 2 == 1:
        text = "0" + text
    raw = bytes.fromhex(text)
    expected_bytes = block_bits // 8
    if len(raw) > expected_bytes:
        raise ValueError(
            f"input difference must fit in {expected_bytes} bytes for "
            f"{block_bits}-bit block"
        )
    if len(raw) < expected_bytes:
        raw = b"\x00" * (expected_bytes - len(raw)) + raw
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")
    return bits.astype(np.uint8)


def _int_to_bits(value: int, block_bits: int) -> np.ndarray:
    raw = int(value).to_bytes(block_bits // 8, "big")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")
    return bits.astype(np.uint8)


@dataclass(frozen=True)
class _PlaintextPanels:
    train_first: np.ndarray
    train_second_neg: np.ndarray
    dev_first: np.ndarray
    dev_second_neg: np.ndarray
    test_first: np.ndarray
    test_second_neg: np.ndarray


def _generate_master_key(spec: CipherSpecIR, seed: int) -> bytes:
    """Generate the internal fixed synthetic master key (never exposed)."""

    key_bytes = max(1, (spec.key_bits + 7) // 8)
    rng = np.random.default_rng(seed)
    key = rng.integers(0, 256, size=key_bytes, dtype=np.uint8).tobytes()
    return key


def _generate_fixed_key_panels(
    spec: CipherSpecIR,
    train_samples: int,
    dev_samples: int,
    test_samples: int,
    seed: int,
) -> _PlaintextPanels:
    """Generate strictly disjoint plaintext panels via an affine bijection."""

    counts = (train_samples, dev_samples, test_samples)
    if any(type(count) is not int or count < 1 for count in counts):
        raise ValueError("sample counts must be positive ints")
    total = 2 * sum(counts)
    space = 1 << spec.block_bits
    if total > space:
        raise ValueError("requested panels exceed the plaintext space")
    start_digest = hashlib.sha256(
        f"innovation2-panels-{seed}-{spec.block_bits}".encode("ascii")
    ).digest()
    step_digest = hashlib.sha256(
        f"innovation2-step-{seed}-{spec.block_bits}".encode("ascii")
    ).digest()
    start = int.from_bytes(start_digest, "big") % space
    step = (int.from_bytes(step_digest, "big") % space) | 1
    values = [(start + step * index) % space for index in range(total)]
    rows = np.stack(
        [_int_to_bits(value, spec.block_bits) for value in values], axis=0
    )
    offset = 0
    train_first = rows[offset : offset + train_samples]
    offset += train_samples
    train_second_neg = rows[offset : offset + train_samples]
    offset += train_samples
    dev_first = rows[offset : offset + dev_samples]
    offset += dev_samples
    dev_second_neg = rows[offset : offset + dev_samples]
    offset += dev_samples
    test_first = rows[offset : offset + test_samples]
    offset += test_samples
    test_second_neg = rows[offset : offset + test_samples]
    return _PlaintextPanels(
        train_first=train_first,
        train_second_neg=train_second_neg,
        dev_first=dev_first,
        dev_second_neg=dev_second_neg,
        test_first=test_first,
        test_second_neg=test_second_neg,
    )


def _encrypt_bits(
    cipher_module: Any,
    plaintexts: np.ndarray,
    key: bytes,
    rounds: int,
    block_bits: int,
) -> np.ndarray:
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a non-negative int")
    if rounds == 0:
        return plaintexts.copy()
    raw = cipher_module.encrypt_blocks(plaintexts, key, rounds)
    arr = np.asarray(raw)
    if arr.shape != plaintexts.shape:
        raise ValueError("encrypt_blocks returned an unexpected shape")
    if not bool(np.all((arr == 0) | (arr == 1))):
        raise ValueError("encrypt_blocks returned values outside {0, 1}")
    return arr.astype(np.uint8)


@dataclass(frozen=True)
class _DifferentialSplit:
    pair_bits: Tensor
    labels: Tensor


def _build_differential_split(
    cipher_module: Any,
    spec: CipherSpecIR,
    key: bytes,
    first_pt: np.ndarray,
    second_neg_pt: np.ndarray,
    rounds: int,
    delta_bits: np.ndarray,
    seed: int,
) -> _DifferentialSplit:
    n_samples = int(first_pt.shape[0])
    labels = np.zeros(n_samples, dtype=np.float32)
    positive_count = (n_samples + 1) // 2
    labels[:positive_count] = 1.0
    rng = np.random.default_rng(seed)
    rng.shuffle(labels)
    second_pt = np.empty_like(first_pt)
    positive_mask = labels == 1.0
    second_pt[positive_mask] = first_pt[positive_mask] ^ delta_bits[None, :]
    second_pt[~positive_mask] = second_neg_pt[~positive_mask]
    cipher_first = _encrypt_bits(
        cipher_module, first_pt, key, rounds, spec.block_bits
    )
    cipher_second = _encrypt_bits(
        cipher_module, second_pt, key, rounds, spec.block_bits
    )
    pair = np.stack((cipher_first, cipher_second), axis=1)
    pair_tensor = torch.from_numpy(pair.astype(np.float32)).reshape(
        n_samples, 1, 2, spec.block_bits
    )
    label_tensor = torch.from_numpy(labels.astype(np.float32)).reshape(n_samples, 1)
    return _DifferentialSplit(pair_bits=pair_tensor, labels=label_tensor)


def _step_intermediate_bits(
    cipher_module: Any,
    plaintexts: np.ndarray,
    key: bytes,
    target_rounds: int,
    total_round: int,
    block_bits: int,
) -> np.ndarray | None:
    """Capture true intermediate state S_{target_rounds} inside a total_round run.

    Uses ``expand_key(key, total_round)`` + ``encrypt_round`` whenever consistent
    with ``encrypt_blocks(plaintexts, key, total_round)``, preventing mismatch on
    ciphers whose round constants depend on total rounds or whose final round
    omits a swap/linear layer (e.g., RoadRunneR, AES).
    """
    expand_fn = getattr(cipher_module, "expand_key", None)
    round_fn = getattr(cipher_module, "encrypt_round", None)
    if not callable(expand_fn) or not callable(round_fn):
        return None
    if total_round < 1 or target_rounds < 0 or target_rounds > total_round:
        return None
    if target_rounds == 0:
        return plaintexts.copy()
    try:
        round_keys = expand_fn(key, total_round)
        if not isinstance(round_keys, (list, tuple)) or len(round_keys) < total_round:
            return None
        probe_n = min(2, int(plaintexts.shape[0]))
        if probe_n > 0:
            probe_pt = plaintexts[:probe_n].astype(np.uint8, copy=True)
            probe_state = probe_pt
            for r_idx in range(total_round):
                probe_state = np.asarray(
                    round_fn(probe_state, round_keys[r_idx], r_idx),
                    dtype=np.uint8,
                )
            expected = _encrypt_bits(
                cipher_module, probe_pt, key, total_round, block_bits
            )
            if probe_state.shape != expected.shape or not bool(
                np.array_equal(probe_state, expected)
            ):
                return None
        state = plaintexts.astype(np.uint8, copy=True)
        for r_idx in range(target_rounds):
            state = np.asarray(
                round_fn(state, round_keys[r_idx], r_idx),
                dtype=np.uint8,
            )
        if state.shape != plaintexts.shape:
            return None
        if not bool(np.all((state == 0) | (state == 1))):
            return None
        return state
    except Exception:
        return None


def _build_peel_target(
    cipher_module: Any,
    spec: CipherSpecIR,
    key: bytes,
    first_pt: np.ndarray,
    rounds_before_peel: int,
    *,
    total_round: int | None = None,
) -> Tensor:
    if total_round is not None and rounds_before_peel < total_round:
        stepped = _step_intermediate_bits(
            cipher_module,
            first_pt,
            key,
            rounds_before_peel,
            total_round,
            spec.block_bits,
        )
        if stepped is not None:
            return torch.from_numpy(stepped.astype(np.float32))
    target = _encrypt_bits(
        cipher_module, first_pt, key, rounds_before_peel, spec.block_bits
    )
    return torch.from_numpy(target.astype(np.float32))


def _evaluate_peeler(
    module: nn.Module,
    inputs: Tensor,
    targets: Tensor,
    device: torch.device,
    batch_size: int,
    *,
    active_slice: tuple[int, int] | None = None,
) -> tuple[float, float, float, float | None]:
    module.eval()
    total = int(inputs.shape[0])
    if total < 1:
        raise ValueError("peeler evaluation panel must be non-empty")
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    bit_correct = 0
    bit_total = 0
    active_bit_correct = 0
    active_bit_total = 0
    exact_correct = 0
    loss_sum = 0.0
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch_inputs = inputs[start : start + batch_size].to(device)
            batch_targets = targets[start : start + batch_size].to(device)
            logits = module(batch_inputs)
            if logits.shape != batch_targets.shape:
                raise ValueError("peeler produced an unexpected output shape")
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("peeler produced non-finite logits")
            losses = loss_fn(logits, batch_targets)
            loss_sum += float(losses.sum().item())
            correct_bits = (logits >= 0.0) == (batch_targets >= 0.5)
            bit_correct += int(correct_bits.sum().item())
            bit_total += int(correct_bits.numel())
            if active_slice is not None:
                a_start, a_end = active_slice
                active_bits = correct_bits[:, a_start:a_end]
                active_bit_correct += int(active_bits.sum().item())
                active_bit_total += int(active_bits.numel())
            exact_correct += int(correct_bits.all(dim=1).sum().item())
    bit_acc = float(bit_correct / max(1, bit_total))
    exact_acc = float(exact_correct / max(1, total))
    bce = float(loss_sum / max(1, bit_total))
    active_acc = (
        float(active_bit_correct / max(1, active_bit_total))
        if active_slice is not None
        else None
    )
    return bit_acc, exact_acc, bce, active_acc


@dataclass(frozen=True)
class _PeelFit:
    bit_acc: float
    exact_block_acc: float
    best_state: dict[str, Tensor]
    active_bit_acc: float | None = None


def _train_peeler(
    peeler: nn.Module,
    *,
    train_inputs: Tensor,
    train_targets: Tensor,
    dev_inputs: Tensor,
    dev_targets: Tensor,
    test_inputs: Tensor,
    test_targets: Tensor,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    active_slice: tuple[int, int] | None = None,
) -> _PeelFit:
    peeler = peeler.to(device)
    optimizer = torch.optim.Adam(peeler.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    n_train = int(train_inputs.shape[0])
    orders = [
        np.random.default_rng(_derive_seed(seed, "order", epoch))
        .permutation(n_train)
        .astype(np.int64)
        for epoch in range(epochs)
    ]
    best_dev_score = -1.0
    best_dev_bce = float("inf")
    best_state: dict[str, Tensor] | None = None

    for epoch in range(epochs):
        peeler.train()
        order = orders[epoch]
        for start in range(0, n_train, batch_size):
            batch_indices = torch.from_numpy(order[start : start + batch_size])
            inputs = train_inputs.index_select(0, batch_indices).to(device)
            targets = train_targets.index_select(0, batch_indices).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = peeler(inputs)
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
        dev_bit_acc, _, dev_bce, dev_active_acc = _evaluate_peeler(
            peeler,
            dev_inputs,
            dev_targets,
            device,
            batch_size,
            active_slice=active_slice,
        )
        dev_score = dev_active_acc if dev_active_acc is not None else dev_bit_acc
        better = dev_score > best_dev_score + 1e-12 or (
            abs(dev_score - best_dev_score) <= 1e-12 and dev_bce < best_dev_bce
        )
        if better:
            best_dev_score = dev_score
            best_dev_bce = dev_bce
            best_state = _copy_state_dict(peeler)

    if best_state is None:
        raise RuntimeError("peeler training did not produce a best checkpoint")
    peeler.load_state_dict(best_state, strict=True)
    test_bit_acc, test_exact_acc, _, test_active_acc = _evaluate_peeler(
        peeler,
        test_inputs,
        test_targets,
        device,
        batch_size,
        active_slice=active_slice,
    )
    return _PeelFit(
        bit_acc=test_bit_acc,
        exact_block_acc=test_exact_acc,
        best_state=best_state,
        active_bit_acc=test_active_acc,
    )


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


def _state_dict_bytes(state: dict[str, Tensor]) -> bytes:
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def _save_peeler_checkpoint(
    store: RunStore,
    attempt_dir: Path,
    peel_rounds: int,
    peeler_kind: PeelerKind,
    state: dict[str, Tensor],
) -> tuple[Path, str]:
    checkpoint_path = (
        attempt_dir / "checkpoints" / f"peeler_k{peel_rounds:02d}_{peeler_kind}.pt"
    )
    data = _state_dict_bytes(state)
    _write_bytes_atomic(checkpoint_path, data)
    sha = hashlib.sha256(data).hexdigest()
    artifact_key = f"innovation2_peeler_k{peel_rounds:02d}_{peeler_kind}"
    recorded_sha = store.record_artifact(artifact_key, checkpoint_path)
    if recorded_sha != sha:
        raise RuntimeError("peeler checkpoint manifest SHA-256 mismatch")
    return checkpoint_path, sha


def _build_classifier(
    rep: RepresentationSpec, block_bits: int, seed: int
) -> FlexibleUnifiedRepResNet:
    classifier = FlexibleUnifiedRepResNet(
        channels_in=rep.channels, length=rep.length, block_bits=block_bits
    )
    shared_seed = _derive_seed(seed, "shared") & ((1 << 63) - 1)
    adapter_seed = _derive_seed(seed, "adapter", rep.name) & ((1 << 63) - 1)
    classifier.initialize_paired(shared_seed=shared_seed, adapter_seed=adapter_seed)
    return classifier


def _evaluate_pair_net(
    net: GeneralizedPeelPairNet,
    pair_bits: Tensor,
    labels: Tensor,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float, np.ndarray]:
    net.eval()
    total = int(pair_bits.shape[0])
    if total < 1:
        raise ValueError("pair evaluation panel must be non-empty")
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch = pair_bits[start : start + batch_size].to(device)
            cls_logits, _ = net.forward_with_peel(batch)
            if cls_logits.shape != (batch.shape[0], 1):
                raise ValueError("pair net produced invalid logits shape")
            if not bool(torch.isfinite(cls_logits).all()):
                raise ValueError("pair net produced non-finite logits")
            chunks.append(cls_logits.detach().cpu().numpy().astype(np.float64))
    logits_np = np.concatenate(chunks, axis=0).reshape(-1)
    labels_np = labels.detach().cpu().numpy().astype(np.float64).reshape(-1)
    return _binary_metrics(logits_np, labels_np)


def _peel_exact_on_pairs(
    net: GeneralizedPeelPairNet,
    pair_bits: Tensor,
    peel_targets: Tensor,
    device: torch.device,
    batch_size: int,
) -> float:
    net.eval()
    total = int(pair_bits.shape[0])
    if total < 1:
        raise ValueError("peel evaluation panel must be non-empty")
    exact_correct = 0
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch = pair_bits[start : start + batch_size].to(device)
            targets = peel_targets[start : start + batch_size].to(device)
            _, peel_logits = net.forward_with_peel(batch)
            first_half = peel_logits[:, 0, :]
            correct_bits = (first_half >= 0.0) == (targets >= 0.5)
            exact_correct += int(correct_bits.all(dim=1).sum().item())
    return float(exact_correct / max(1, total))


def _train_frozen_peel_arm(
    *,
    peeler_state: dict[str, Tensor],
    peeler_kind: PeelerKind,
    rep: RepresentationSpec,
    block_bits: int,
    word_layout: WordLayout,
    rounds: int,
    peel_rounds: int,
    train_pair: Tensor,
    train_labels: Tensor,
    dev_pair: Tensor,
    dev_labels: Tensor,
    test_pair: Tensor,
    test_labels: Tensor,
    dev_peel_targets: Tensor,
    test_peel_targets: Tensor,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[Innovation2ArmResult, dict[str, Tensor]]:
    peeler = build_peeler(peeler_kind, block_bits, word_layout)
    peeler.load_state_dict(peeler_state, strict=True)
    for parameter in peeler.parameters():
        parameter.requires_grad_(False)
    classifier = _build_classifier(rep, block_bits, _derive_seed(seed, "classifier"))
    net = GeneralizedPeelPairNet(peeler, classifier, rep, block_bits).to(device)
    optimizer = torch.optim.Adam(
        [p for p in net.classifier.parameters() if p.requires_grad], lr=1e-3
    )
    loss_fn = nn.BCEWithLogitsLoss()
    n_train = int(train_pair.shape[0])
    orders = [
        np.random.default_rng(_derive_seed(seed, "order", epoch))
        .permutation(n_train)
        .astype(np.int64)
        for epoch in range(epochs)
    ]
    curve: list[EpochPoint] = []
    best_dev_bce = float("inf")
    best_classifier_state: dict[str, Tensor] | None = None

    for epoch in range(epochs):
        net.train()
        order = orders[epoch]
        total_loss = 0.0
        total_count = 0
        for start in range(0, n_train, batch_size):
            batch_indices = torch.from_numpy(order[start : start + batch_size])
            inputs = train_pair.index_select(0, batch_indices).to(device)
            targets = train_labels.index_select(0, batch_indices).to(device)
            optimizer.zero_grad(set_to_none=True)
            cls_logits, _ = net.forward_with_peel(inputs)
            loss = loss_fn(cls_logits, targets)
            loss.backward()
            optimizer.step()
            batch_count = int(batch_indices.numel())
            total_loss += float(loss.detach().item()) * batch_count
            total_count += batch_count
        train_loss = max(0.0, total_loss / max(1, total_count))
        dev_acc, dev_bce, _ = _evaluate_pair_net(
            net, dev_pair, dev_labels, device, batch_size
        )
        dev_bce = max(0.0, dev_bce)
        dev_peel_exact = _peel_exact_on_pairs(
            net, dev_pair, dev_peel_targets, device, batch_size
        )
        curve.append(
            EpochPoint(
                epoch=epoch,
                train_loss=train_loss,
                dev_acc=dev_acc,
                dev_bce=dev_bce,
                peel_exact_acc=dev_peel_exact,
            )
        )
        if dev_bce < best_dev_bce:
            best_dev_bce = dev_bce
            best_classifier_state = _copy_state_dict(net.classifier)

    if best_classifier_state is None:
        raise RuntimeError("frozen peel training did not produce a best checkpoint")
    net.classifier.load_state_dict(best_classifier_state, strict=True)
    test_acc, test_bce, test_correct = _evaluate_pair_net(
        net, test_pair, test_labels, device, batch_size
    )
    test_peel_exact = _peel_exact_on_pairs(
        net, test_pair, test_peel_targets, device, batch_size
    )
    correct_count = int(np.count_nonzero(test_correct))
    ci_low, ci_high = wilson_interval(correct_count, int(test_correct.size))
    arm = Innovation2ArmResult(
        arm_name=f"frozen_peel_k{peel_rounds}",
        rounds=rounds,
        peel_rounds=peel_rounds,
        test_acc=test_acc,
        test_bce=max(0.0, test_bce),
        wilson_ci_low=ci_low,
        wilson_ci_high=ci_high,
        peel_exact_acc=test_peel_exact,
        learning_curve=curve,
    )
    return arm, best_classifier_state


def _train_e2e_arm(
    *,
    peeler_state: dict[str, Tensor],
    classifier_state: dict[str, Tensor],
    peeler_kind: PeelerKind,
    rep: RepresentationSpec,
    block_bits: int,
    word_layout: WordLayout,
    rounds: int,
    peel_rounds: int,
    train_pair: Tensor,
    train_labels: Tensor,
    dev_pair: Tensor,
    dev_labels: Tensor,
    test_pair: Tensor,
    test_labels: Tensor,
    dev_peel_targets: Tensor,
    test_peel_targets: Tensor,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Innovation2ArmResult:
    peeler = build_peeler(peeler_kind, block_bits, word_layout)
    peeler.load_state_dict(peeler_state, strict=True)
    classifier = FlexibleUnifiedRepResNet(
        channels_in=rep.channels, length=rep.length, block_bits=block_bits
    )
    classifier.load_state_dict(classifier_state, strict=True)
    net = GeneralizedPeelPairNet(peeler, classifier, rep, block_bits).to(device)
    optimizer = build_differential_optimizer(
        net, base_lr=1e-3, peeler_lr_ratio=0.2, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )
    loss_fn = nn.BCEWithLogitsLoss()
    n_train = int(train_pair.shape[0])
    orders = [
        np.random.default_rng(_derive_seed(seed, "order", epoch))
        .permutation(n_train)
        .astype(np.int64)
        for epoch in range(epochs)
    ]
    curve: list[EpochPoint] = []
    best_dev_bce = float("inf")
    best_state: dict[str, Tensor] | None = None

    for epoch in range(epochs):
        net.train()
        order = orders[epoch]
        total_loss = 0.0
        total_count = 0
        for start in range(0, n_train, batch_size):
            batch_indices = torch.from_numpy(order[start : start + batch_size])
            inputs = train_pair.index_select(0, batch_indices).to(device)
            targets = train_labels.index_select(0, batch_indices).to(device)
            optimizer.zero_grad(set_to_none=True)
            cls_logits, _ = net.forward_with_peel(inputs)
            loss = loss_fn(cls_logits, targets)
            loss.backward()
            optimizer.step()
            batch_count = int(batch_indices.numel())
            total_loss += float(loss.detach().item()) * batch_count
            total_count += batch_count
        scheduler.step()
        train_loss = max(0.0, total_loss / max(1, total_count))
        dev_acc, dev_bce, _ = _evaluate_pair_net(
            net, dev_pair, dev_labels, device, batch_size
        )
        dev_bce = max(0.0, dev_bce)
        dev_peel_exact = _peel_exact_on_pairs(
            net, dev_pair, dev_peel_targets, device, batch_size
        )
        curve.append(
            EpochPoint(
                epoch=epoch,
                train_loss=train_loss,
                dev_acc=dev_acc,
                dev_bce=dev_bce,
                peel_exact_acc=dev_peel_exact,
            )
        )
        if dev_bce < best_dev_bce:
            best_dev_bce = dev_bce
            best_state = _copy_state_dict(net)

    if best_state is None:
        raise RuntimeError("e2e training did not produce a best checkpoint")
    net.load_state_dict(best_state, strict=True)
    test_acc, test_bce, test_correct = _evaluate_pair_net(
        net, test_pair, test_labels, device, batch_size
    )
    test_peel_exact = _peel_exact_on_pairs(
        net, test_pair, test_peel_targets, device, batch_size
    )
    correct_count = int(np.count_nonzero(test_correct))
    ci_low, ci_high = wilson_interval(correct_count, int(test_correct.size))
    return Innovation2ArmResult(
        arm_name=f"soft_gated_e2e_k{peel_rounds}",
        rounds=rounds,
        peel_rounds=peel_rounds,
        test_acc=test_acc,
        test_bce=max(0.0, test_bce),
        wilson_ci_low=ci_low,
        wilson_ci_high=ci_high,
        peel_exact_acc=test_peel_exact,
        learning_curve=curve,
    )


def run_innovation2_experiment(
    artifact: VerifiedCipherArtifact,
    diagnosis: TopologyDiagnosis,
    best_rep: RepresentationSpec,
    input_diff_hex: str,
    budget: BudgetPolicy,
    store: RunStore,
    *,
    forced_round: int | None = None,
) -> Innovation2Result:
    """Run the full Innovation 2 frontier/peeling/fusion experiment."""

    if not artifact.verification.passed:
        raise ValueError("Innovation 2 requires a verified cipher artifact")
    spec = artifact.spec
    if diagnosis.block_bits != spec.block_bits:
        raise ValueError("diagnosis block_bits does not match cipher spec block_bits")
    if best_rep.block_bits != spec.block_bits:
        raise ValueError("representation block_bits mismatch")
    validate_hex_string(input_diff_hex)
    device = _resolve_device(budget.device)
    cipher_module = load_cipher_module_from_path(Path(artifact.module_path))

    if store.current_attempt is None:
        store.start_attempt()
    attempt_dir = store.current_attempt
    if attempt_dir is None:
        raise RuntimeError("failed to create run attempt directory")

    if forced_round is None:
        frontier_scan, near_random_round = scan_direct_frontier(
            cipher_module, spec, best_rep, input_diff_hex, budget
        )
    else:
        if (
            type(forced_round) is not int
            or forced_round < 1
            or forced_round > spec.total_rounds
        ):
            raise ValueError("forced_round must be within [1, total_rounds]")
        single_budget = budget.model_copy(update={"max_scan_rounds": forced_round})
        frontier_scan, _ = scan_direct_frontier(
            cipher_module,
            spec,
            best_rep,
            input_diff_hex,
            single_budget,
            start_round=forced_round,
        )
        near_random_round = forced_round

    public_unmix_acc = probe_public_unmix(
        cipher_module,
        spec,
        best_rep,
        near_random_round,
        input_diff_hex,
        budget,
    )

    base_peeler_kind = select_peeler_kind(spec, diagnosis)
    is_feistel_cipher = (
        spec.family == "Feistel" or spec.final_round.feistel_like
    )
    delta_bits = _hex_to_bits(input_diff_hex, spec.block_bits)
    key = _generate_master_key(
        spec, _derive_seed(budget.seed, "innovation2", "fixed_key")
    )
    panels = _generate_fixed_key_panels(
        spec,
        budget.train_samples,
        budget.dev_samples,
        budget.test_samples,
        _derive_seed(budget.seed, "innovation2", "panels"),
    )
    train_split = _build_differential_split(
        cipher_module,
        spec,
        key,
        panels.train_first,
        panels.train_second_neg,
        near_random_round,
        delta_bits,
        _derive_seed(budget.seed, "innovation2", "labels", "train"),
    )
    dev_split = _build_differential_split(
        cipher_module,
        spec,
        key,
        panels.dev_first,
        panels.dev_second_neg,
        near_random_round,
        delta_bits,
        _derive_seed(budget.seed, "innovation2", "labels", "dev"),
    )
    test_split = _build_differential_split(
        cipher_module,
        spec,
        key,
        panels.test_first,
        panels.test_second_neg,
        near_random_round,
        delta_bits,
        _derive_seed(budget.seed, "innovation2", "labels", "test"),
    )
    train_peel_inputs = train_split.pair_bits[:, 0, 0, :]
    dev_peel_inputs = dev_split.pair_bits[:, 0, 0, :]
    test_peel_inputs = test_split.pair_bits[:, 0, 0, :]

    max_peel = min(budget.max_peel_rounds, max(1, near_random_round - 1))
    peel_probes: list[PeelProbeResult] = []
    peeler_states: dict[int, dict[str, Tensor]] = {}
    peeler_kinds: dict[int, PeelerKind] = {}
    feasible_rounds: list[int] = []
    for peel_rounds in range(1, max_peel + 1):
        rounds_before_peel = near_random_round - peel_rounds
        train_target = _build_peel_target(
            cipher_module,
            spec,
            key,
            panels.train_first,
            rounds_before_peel,
            total_round=near_random_round,
        )
        dev_target = _build_peel_target(
            cipher_module,
            spec,
            key,
            panels.dev_first,
            rounds_before_peel,
            total_round=near_random_round,
        )
        test_target = _build_peel_target(
            cipher_module,
            spec,
            key,
            panels.test_first,
            rounds_before_peel,
            total_round=near_random_round,
        )
        round_peeler_kind: PeelerKind = base_peeler_kind
        active_slice: tuple[int, int] | None = None
        copy_src = 0
        copy_dst = 0
        if peel_rounds == 1 and is_feistel_cipher:
            branch_map = detect_feistel_branch_mapping(
                train_peel_inputs, train_target
            )
            if branch_map is not None:
                copy_src, copy_dst = branch_map
                round_peeler_kind = "feistel_branch_peeler"
                half = spec.block_bits // 2
                active_slice = (
                    (half, spec.block_bits) if copy_dst == 0 else (0, half)
                )
        peeler = build_peeler(
            round_peeler_kind,
            spec.block_bits,
            spec.word_layout,
            copy_src=copy_src,
            copy_dst=copy_dst,
        )
        peel_fit = _train_peeler(
            peeler,
            train_inputs=train_peel_inputs,
            train_targets=train_target,
            dev_inputs=dev_peel_inputs,
            dev_targets=dev_target,
            test_inputs=test_peel_inputs,
            test_targets=test_target,
            epochs=budget.peel_epochs,
            batch_size=budget.batch_size,
            seed=_derive_seed(budget.seed, "innovation2", "peel_fit", peel_rounds),
            device=device,
            active_slice=active_slice,
        )
        checkpoint_path, checkpoint_sha = _save_peeler_checkpoint(
            store, attempt_dir, peel_rounds, round_peeler_kind, peel_fit.best_state
        )
        if peel_fit.active_bit_acc is not None:
            # Feistel active-half gate: do not short-circuit on exact_block_acc > 0
            # because copying the unchanged half leaves only block_bits/2 random bits,
            # which can yield a single lucky exact block on small blocks/panels.
            feasible = peel_fit.active_bit_acc >= PEEL_BIT_ACC_THRESHOLD
        else:
            feasible = (
                peel_fit.bit_acc >= PEEL_BIT_ACC_THRESHOLD
                or peel_fit.exact_block_acc > 0.0
            )
        peel_probes.append(
            PeelProbeResult(
                peel_rounds=peel_rounds,
                peeler_kind=round_peeler_kind,
                bit_acc=peel_fit.bit_acc,
                active_bit_acc=peel_fit.active_bit_acc,
                exact_block_acc=peel_fit.exact_block_acc,
                feasible=feasible,
                checkpoint_path=str(checkpoint_path.resolve()),
                checkpoint_sha256=checkpoint_sha,
            )
        )
        if feasible:
            feasible_rounds.append(peel_rounds)
            peeler_states[peel_rounds] = peel_fit.best_state
            peeler_kinds[peel_rounds] = round_peeler_kind
        if peel_rounds == 1 and not feasible:
            break

    if feasible_rounds:
        selected_peel_rounds = max(feasible_rounds)
        selected_peeler_kind_typed: PeelerKind = peeler_kinds[selected_peel_rounds]
        selected_peeler_kind: str | None = selected_peeler_kind_typed
    else:
        selected_peel_rounds = 0
        selected_peeler_kind = None

    arms: list[Innovation2ArmResult] = []
    if selected_peel_rounds > 0:
        selected_kind = peeler_kinds[selected_peel_rounds]
        rounds_before_peel = near_random_round - selected_peel_rounds
        dev_target = _build_peel_target(
            cipher_module,
            spec,
            key,
            panels.dev_first,
            rounds_before_peel,
            total_round=near_random_round,
        )
        test_target = _build_peel_target(
            cipher_module,
            spec,
            key,
            panels.test_first,
            rounds_before_peel,
            total_round=near_random_round,
        )

        direct_fit = fit_direct_classifier(
            rep=best_rep,
            block_bits=spec.block_bits,
            train_bits=train_split.pair_bits,
            train_labels=train_split.labels,
            dev_bits=dev_split.pair_bits,
            dev_labels=dev_split.labels,
            test_bits=test_split.pair_bits,
            test_labels=test_split.labels,
            epochs=budget.epochs,
            batch_size=budget.batch_size,
            seed=_derive_seed(budget.seed, "innovation2", "direct_arm", near_random_round),
            device=device,
        )
        direct_correct = int(np.count_nonzero(direct_fit.test_correct))
        direct_low, direct_high = wilson_interval(
            direct_correct, int(direct_fit.test_correct.size)
        )
        arms.append(
            Innovation2ArmResult(
                arm_name=f"direct_r{near_random_round}",
                rounds=near_random_round,
                peel_rounds=0,
                test_acc=direct_fit.test_acc,
                test_bce=max(0.0, direct_fit.test_bce),
                wilson_ci_low=direct_low,
                wilson_ci_high=direct_high,
                peel_exact_acc=None,
                learning_curve=direct_fit.learning_curve,
            )
        )

        frozen_arm, classifier_state = _train_frozen_peel_arm(
            peeler_state=peeler_states[selected_peel_rounds],
            peeler_kind=selected_kind,
            rep=best_rep,
            block_bits=spec.block_bits,
            word_layout=spec.word_layout,
            rounds=near_random_round,
            peel_rounds=selected_peel_rounds,
            train_pair=train_split.pair_bits,
            train_labels=train_split.labels,
            dev_pair=dev_split.pair_bits,
            dev_labels=dev_split.labels,
            test_pair=test_split.pair_bits,
            test_labels=test_split.labels,
            dev_peel_targets=dev_target,
            test_peel_targets=test_target,
            epochs=budget.fusion_epochs,
            batch_size=budget.batch_size,
            seed=_derive_seed(
                budget.seed, "innovation2", "frozen_arm", selected_peel_rounds
            ),
            device=device,
        )
        arms.append(frozen_arm)

        e2e_arm = _train_e2e_arm(
            peeler_state=peeler_states[selected_peel_rounds],
            classifier_state=classifier_state,
            peeler_kind=selected_kind,
            rep=best_rep,
            block_bits=spec.block_bits,
            word_layout=spec.word_layout,
            rounds=near_random_round,
            peel_rounds=selected_peel_rounds,
            train_pair=train_split.pair_bits,
            train_labels=train_split.labels,
            dev_pair=dev_split.pair_bits,
            dev_labels=dev_split.labels,
            test_pair=test_split.pair_bits,
            test_labels=test_split.labels,
            dev_peel_targets=dev_target,
            test_peel_targets=test_target,
            epochs=budget.fusion_epochs,
            batch_size=budget.batch_size,
            seed=_derive_seed(
                budget.seed, "innovation2", "e2e_arm", selected_peel_rounds
            ),
            device=device,
        )
        arms.append(e2e_arm)

    result = Innovation2Result(
        cipher_name=spec.name,
        input_diff_hex=input_diff_hex,
        frontier_scan=frontier_scan,
        near_random_round=near_random_round,
        public_unmix_test_acc=public_unmix_acc,
        peel_probes=peel_probes,
        selected_peel_rounds=selected_peel_rounds,
        selected_peeler_kind=selected_peeler_kind,
        arms=arms,
        status="COMPLETED",
    )
    payload = result.model_dump(mode="json")
    assert_no_runtime_secrets(payload)
    store.write_json_atomic("innovation2_result.json", payload)
    return result
