"""Round frontier scanning for Innovation 2.

Sweeps reduced rounds of a cipher using the Innovation 1 representation and
``FlexibleUnifiedRepResNet`` direct distinguisher, locating the first
near-random round ``r_rand`` where the Wilson CI lower bound drops to ``<= 0.50``
or test accuracy falls below ``0.505``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn

from cipher_agent.innovation1.data import generate_random_key_pair_split
from cipher_agent.innovation1.encoder import encode_bits
from cipher_agent.innovation1.models import FlexibleUnifiedRepResNet
from cipher_agent.innovation1.runner import wilson_interval
from cipher_agent.schemas.cipher_spec import CipherSpecIR, validate_hex_string
from cipher_agent.schemas.experiment import BudgetPolicy, EpochPoint, RoundScanPoint
from cipher_agent.schemas.representation import RepresentationSpec

NEAR_RANDOM_CI_LOW = 0.50
NEAR_RANDOM_ACC = 0.505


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


def _binary_metrics(
    logits_np: np.ndarray, labels_np: np.ndarray
) -> tuple[float, float, np.ndarray]:
    if logits_np.size != labels_np.size or logits_np.size < 1:
        raise ValueError("logits/labels size mismatch")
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
    return accuracy, bce, correct


def _evaluate_model(
    model: nn.Module,
    features: Tensor,
    labels: Tensor,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float, np.ndarray]:
    model.eval()
    total = int(features.shape[0])
    if total < 1:
        raise ValueError("evaluation panel must be non-empty")
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch = features[start : start + batch_size].to(device)
            logits = cast(Tensor, model(batch))
            if logits.shape != (batch.shape[0], 1):
                raise ValueError("model produced invalid logits shape")
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("model produced non-finite logits")
            chunks.append(logits.detach().cpu().numpy().astype(np.float64))
    logits_np = np.concatenate(chunks, axis=0).reshape(-1)
    labels_np = labels.detach().cpu().numpy().astype(np.float64).reshape(-1)
    return _binary_metrics(logits_np, labels_np)


def _copy_state_dict(module: nn.Module) -> dict[str, Tensor]:
    return {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in module.state_dict().items()
    }


@dataclass(frozen=True)
class DirectFit:
    """Result of training a direct representation classifier."""

    best_state: dict[str, Tensor]
    best_epoch: int
    dev_acc: float
    dev_bce: float
    test_acc: float
    test_bce: float
    test_correct: np.ndarray
    learning_curve: list[EpochPoint]


def fit_direct_classifier(
    *,
    rep: RepresentationSpec,
    block_bits: int,
    train_bits: Tensor,
    train_labels: Tensor,
    dev_bits: Tensor,
    dev_labels: Tensor,
    test_bits: Tensor,
    test_labels: Tensor,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> DirectFit:
    """Train and evaluate a direct ``FlexibleUnifiedRepResNet`` distinguisher."""

    if rep.block_bits != block_bits:
        raise ValueError("representation block_bits mismatch")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    train_bits = train_bits.to(device)
    dev_bits = dev_bits.to(device)
    test_bits = test_bits.to(device)
    features_train = encode_bits(train_bits, rep)
    features_dev = encode_bits(dev_bits, rep)
    features_test = encode_bits(test_bits, rep)

    model = FlexibleUnifiedRepResNet(
        channels_in=rep.channels, length=rep.length, block_bits=block_bits
    )
    shared_seed = _derive_seed(seed, "shared") & ((1 << 63) - 1)
    adapter_seed = _derive_seed(seed, "adapter", rep.name) & ((1 << 63) - 1)
    model.initialize_paired(shared_seed=shared_seed, adapter_seed=adapter_seed)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    n_train = int(features_train.shape[0])
    orders = [
        np.random.default_rng(_derive_seed(seed, "order", epoch))
        .permutation(n_train)
        .astype(np.int64)
        for epoch in range(epochs)
    ]

    curve: list[EpochPoint] = []
    best_dev_bce = float("inf")
    best_dev_acc = 0.0
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None

    for epoch in range(epochs):
        model.train()
        order = orders[epoch]
        total_loss = 0.0
        total_count = 0
        for start in range(0, n_train, batch_size):
            batch_indices = torch.from_numpy(order[start : start + batch_size])
            inputs = features_train.index_select(0, batch_indices.to(device))
            targets = train_labels.index_select(0, batch_indices).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
            batch_count = int(batch_indices.numel())
            total_loss += float(loss.detach().item()) * batch_count
            total_count += batch_count
        train_loss = max(0.0, total_loss / max(1, total_count))
        dev_acc, dev_bce, _ = _evaluate_model(
            model, features_dev, dev_labels, device, batch_size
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
            best_state = _copy_state_dict(model)

    if best_state is None:
        raise RuntimeError("training did not produce a best checkpoint")

    model.load_state_dict(best_state, strict=True)
    test_acc, test_bce, test_correct = _evaluate_model(
        model, features_test, test_labels, device, batch_size
    )
    return DirectFit(
        best_state=best_state,
        best_epoch=best_epoch,
        dev_acc=best_dev_acc,
        dev_bce=best_dev_bce,
        test_acc=test_acc,
        test_bce=max(0.0, test_bce),
        test_correct=test_correct,
        learning_curve=curve,
    )


def scan_direct_frontier(
    cipher_module: Any,
    spec: CipherSpecIR,
    rep: RepresentationSpec,
    input_diff_hex: str,
    budget: BudgetPolicy,
    *,
    start_round: int = 1,
) -> tuple[list[RoundScanPoint], int]:
    """Scan reduced rounds to locate the first near-random direct boundary."""

    validate_hex_string(input_diff_hex)
    if rep.block_bits != spec.block_bits:
        raise ValueError("representation block_bits mismatch")
    if type(start_round) is not int or start_round < 1:
        raise ValueError("start_round must be a positive int")
    max_round = min(spec.total_rounds, budget.max_scan_rounds)
    if start_round > max_round:
        raise ValueError("start_round exceeds scan round range")
    device = _resolve_device(budget.device)

    points: list[RoundScanPoint] = []
    for rounds in range(start_round, max_round + 1):
        train_bits, train_labels = generate_random_key_pair_split(
            cipher_module,
            spec,
            rounds,
            input_diff_hex,
            budget.scan_train_samples,
            _derive_seed(budget.seed, "innovation2", "frontier", rounds, "train"),
        )
        dev_bits, dev_labels = generate_random_key_pair_split(
            cipher_module,
            spec,
            rounds,
            input_diff_hex,
            budget.scan_dev_samples,
            _derive_seed(budget.seed, "innovation2", "frontier", rounds, "dev"),
        )
        test_bits, test_labels = generate_random_key_pair_split(
            cipher_module,
            spec,
            rounds,
            input_diff_hex,
            budget.scan_test_samples,
            _derive_seed(budget.seed, "innovation2", "frontier", rounds, "test"),
        )
        fit = fit_direct_classifier(
            rep=rep,
            block_bits=spec.block_bits,
            train_bits=train_bits,
            train_labels=train_labels,
            dev_bits=dev_bits,
            dev_labels=dev_labels,
            test_bits=test_bits,
            test_labels=test_labels,
            epochs=budget.scan_epochs,
            batch_size=budget.batch_size,
            seed=_derive_seed(budget.seed, "innovation2", "frontier_fit", rounds),
            device=device,
        )
        correct_count = int(np.count_nonzero(fit.test_correct))
        total = int(fit.test_correct.size)
        ci_low, ci_high = wilson_interval(correct_count, total)
        near_random = ci_low <= NEAR_RANDOM_CI_LOW or fit.test_acc < NEAR_RANDOM_ACC
        points.append(
            RoundScanPoint(
                rounds=rounds,
                test_acc=fit.test_acc,
                test_bce=max(0.0, fit.test_bce),
                wilson_ci_low=ci_low,
                wilson_ci_high=ci_high,
                is_near_random=near_random,
            )
        )
        if near_random:
            return points, rounds
    return points, max_round
