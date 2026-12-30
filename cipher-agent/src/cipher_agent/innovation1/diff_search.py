"""Two-stage input difference discovery for reduced-round block ciphers.

Stage 1 (deterministic structure-aware static probe, CPU-fast):
  1. Generates a structured candidate pool:
     - All single-bit differences (``block_bits``)
     - Word-boundary differences (word MSB, word LSB, full-word mask)
     - 1-round inverse pullback differences obtained by decrypting low-weight
       output differences through 1 round (automatically recovers ARX/Feistel
       cancellation differences such as Speck's ``0x0040_0000`` class)
     - Local multi-bit & cross-branch paired differences
  2. Evaluates candidates across progressively increasing rounds starting at
     ``min(2, max_round)``, advancing past saturated deterministic rounds
     (``max_bias >= 0.48``) to the highest round whose best candidate remains
     statistically above random noise.
  3. Combines single-bit marginal bias (max + top-4 mean) with word/nibble
     truncated-zero-difference bias so SPN and linear-mix ciphers are scored
     faithfully.

Stage 2 (Top-K fast neural tie-breaker):
  - Evaluates the Top-K static candidates with a lightweight, isolated-seed
    ``FlexibleUnifiedRepResNet`` probe at the transition round
    (``min(target_rounds, probe_round + 1)``) and picks the winner by
    validation accuracy (``dev_acc``), negative BCE, and Stage-1 static score.
  - Uses strictly separate RNG seeds from downstream Innovation 1/2 splits to
    guarantee zero train/dev/test leakage.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn

from cipher_agent.innovation1.encoder import encode_bits
from cipher_agent.innovation1.models import FlexibleUnifiedRepResNet
from cipher_agent.schemas.cipher_spec import CipherSpecIR, validate_hex_string
from cipher_agent.schemas.experiment import BudgetPolicy
from cipher_agent.schemas.representation import RepresentationSpec

CandidateSource = Literal[
    "recommended",
    "single_bit",
    "word_boundary",
    "pullback_1r",
    "multi_bit",
]

_SATURATION_BIAS = 0.48
_MIN_NEURAL_SIGNAL_ACC = 0.52


class DiffCandidateScore(BaseModel):
    """Evaluated input difference candidate from Stage 1 and optional Stage 2."""

    model_config = ConfigDict(extra="forbid")

    diff_hex: str
    source: CandidateSource
    hamming_weight: int = Field(ge=1)
    probe_round: int = Field(ge=1)
    max_bit_bias: float = Field(ge=0.0, le=0.5)
    top4_bit_bias: float = Field(ge=0.0, le=0.5)
    sum_bit_bias: float = Field(ge=0.0)
    word_trunc_bias: float = Field(ge=0.0, le=0.5)
    static_score: float = Field(ge=0.0)
    neural_eval_round: int | None = None
    neural_dev_acc: float | None = Field(default=None, ge=0.0, le=1.0)
    neural_dev_bce: float | None = Field(default=None, ge=0.0)


class DiffSearchReport(BaseModel):
    """Serializable provenance report for automatic input difference discovery."""

    model_config = ConfigDict(extra="forbid")

    selected_diff_hex: str
    method: Literal["recommended", "static_probe", "static_plus_neural_topk"]
    probe_round: int = Field(ge=1)
    neural_eval_round: int | None = None
    total_candidates_evaluated: int = Field(ge=1)
    top_candidates: list[DiffCandidateScore] = Field(default_factory=list)


@dataclass(frozen=True)
class _CandidateEntry:
    mask: np.ndarray
    hex_str: str
    source: CandidateSource
    weight: int


def _bits_to_hex(bits: np.ndarray) -> str:
    arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
    return np.packbits(arr, bitorder="big").tobytes().hex()


def _hex_to_bits(value: str, block_bits: int) -> np.ndarray:
    cleaned = value[2:] if value.startswith(("0x", "0X")) else value
    expected_chars = block_bits // 4
    if len(cleaned) < expected_chars:
        cleaned = cleaned.zfill(expected_chars)
    elif len(cleaned) > expected_chars:
        cleaned = cleaned[-expected_chars:]
    raw = bytes.fromhex(cleaned)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big").astype(
        np.uint8
    )


def _key_bytes_for_spec(spec: CipherSpecIR) -> int:
    return max(1, (spec.key_bits + 7) // 8)


def _derive_seed(base: int, *parts: object) -> int:
    digest = hashlib.sha256()
    digest.update(str(base).encode("ascii"))
    for part in parts:
        digest.update(b"\x00")
        digest.update(str(part).encode("ascii"))
    return int.from_bytes(digest.digest()[:8], "big")


def _coerce_bits_matrix(
    output: object, expected_rows: int, block_bits: int
) -> np.ndarray:
    arr = np.asarray(output, dtype=np.uint8)
    if arr.shape != (expected_rows, block_bits):
        raise ValueError(
            f"cipher output shape {arr.shape}, expected ({expected_rows}, {block_bits})"
        )
    return arr


def _group_width_for_truncation(spec: CipherSpecIR) -> int:
    """Choose a sensible bit-group width (4 or 8 bits) for truncated-zero bias."""
    wb = spec.word_layout.word_bits
    if wb in (4, 8):
        return wb
    if spec.block_bits % 8 == 0:
        return 8
    return 4


def _generate_pullback_candidates(
    cipher_module: Any,
    spec: CipherSpecIR,
    *,
    rng: np.random.Generator,
    max_candidates: int = 24,
) -> list[np.ndarray]:
    """Pull single-bit output differences backward through 1 decryption round.

    For Feistel and ARX ciphers (e.g. Speck, Simon, RoadRunneR), pulling a
    single-bit state difference back by 1 round surfaces input differences that
    collapse to Hamming weight 1 after round 1 with high probability.
    """
    decrypt_fn = getattr(cipher_module, "decrypt_blocks", None)
    if not callable(decrypt_fn):
        return []

    block_bits = spec.block_bits
    key_bytes = _key_bytes_for_spec(spec)
    num_words = spec.word_layout.num_words
    word_bits = spec.word_layout.word_bits

    # Select representative target output bit indices (all word MSBs/LSBs + evenly spaced)
    target_bits: list[int] = []
    seen_bits: set[int] = set()
    if num_words >= 1 and word_bits >= 1 and num_words * word_bits == block_bits:
        for w in range(num_words):
            for pos in (w * word_bits, (w + 1) * word_bits - 1):
                if 0 <= pos < block_bits and pos not in seen_bits:
                    seen_bits.add(pos)
                    target_bits.append(pos)
    step = max(1, block_bits // 16)
    for pos in range(0, block_bits, step):
        if pos not in seen_bits:
            seen_bits.add(pos)
            target_bits.append(pos)
    target_bits = target_bits[:24]

    samples_per_target = 6
    freq: Counter[str] = Counter()
    mask_by_hex: dict[str, np.ndarray] = {}
    max_allowed_weight = max(4, min(12, block_bits // 4))

    for target_bit in target_bits:
        out_diff = np.zeros(block_bits, dtype=np.uint8)
        out_diff[target_bit] = 1
        for _ in range(samples_per_target):
            key = rng.integers(0, 256, size=key_bytes, dtype=np.uint8).tobytes()
            base = rng.integers(0, 2, size=block_bits, dtype=np.uint8)
            pair = np.stack((base, base ^ out_diff), axis=0)
            try:
                dec = _coerce_bits_matrix(
                    decrypt_fn(pair, key, 1), 2, block_bits
                )
            except Exception:
                return []
            in_diff = (dec[0] ^ dec[1]).astype(np.uint8)
            weight = int(in_diff.sum())
            if 2 <= weight <= max_allowed_weight:
                h = _bits_to_hex(in_diff)
                freq[h] += 1
                if h not in mask_by_hex:
                    mask_by_hex[h] = in_diff

    # Prioritize differences that recur across independent keys/plaintexts (high prob)
    # and have smaller Hamming weight.
    ranked_hex = sorted(
        freq.keys(),
        key=lambda h: (-freq[h], int(mask_by_hex[h].sum()), h),
    )
    selected: list[np.ndarray] = []
    for h in ranked_hex:
        # Require at least 2 hits across random keys/plaintexts so we keep structured
        # high-probability pullbacks instead of random high-weight noise.
        if freq[h] < 2 and len(selected) >= 8:
            break
        selected.append(mask_by_hex[h])
        if len(selected) >= max_candidates:
            break
    return selected


def _generate_diff_candidates(
    cipher_module: Any,
    spec: CipherSpecIR,
    *,
    seed: int,
) -> list[_CandidateEntry]:
    """Build a deduplicated structure-aware candidate pool for Stage-1 probing."""
    block_bits = spec.block_bits
    rng = np.random.default_rng(_derive_seed(seed, "diff_candidates"))
    entries: list[_CandidateEntry] = []
    seen: set[str] = set()

    def _add(mask: np.ndarray, source: CandidateSource) -> None:
        arr = np.asarray(mask, dtype=np.uint8).reshape(block_bits)
        weight = int(arr.sum())
        if weight < 1:
            return
        hex_str = _bits_to_hex(arr)
        if hex_str in seen:
            return
        seen.add(hex_str)
        entries.append(
            _CandidateEntry(mask=arr, hex_str=hex_str, source=source, weight=weight)
        )

    # 1. All single-bit differences
    for bit_idx in range(block_bits):
        m = np.zeros(block_bits, dtype=np.uint8)
        m[bit_idx] = 1
        _add(m, "single_bit")

    # 2. Word-boundary differences (full word masks + cross-word MSB/LSB pairs)
    num_words = spec.word_layout.num_words
    word_bits = spec.word_layout.word_bits
    valid_words = (
        num_words >= 1 and word_bits >= 1 and num_words * word_bits == block_bits
    )
    if valid_words:
        for w in range(num_words):
            start = w * word_bits
            full = np.zeros(block_bits, dtype=np.uint8)
            full[start : start + word_bits] = 1
            _add(full, "word_boundary")

        # Cross-branch MSB+MSB and LSB+LSB pairs (important for Feistel / ARX cancellation)
        if num_words >= 2:
            half = num_words // 2
            for w in range(half):
                partner = w + half
                for offset in (0, word_bits - 1):
                    m = np.zeros(block_bits, dtype=np.uint8)
                    m[w * word_bits + offset] = 1
                    m[partner * word_bits + offset] = 1
                    _add(m, "multi_bit")
                if len(entries) >= block_bits + num_words + 16:
                    break

        # Local 2-bit pairs within each word (MSB+LSB and adjacent low bits)
        for w in range(min(num_words, 8)):
            start = w * word_bits
            if word_bits >= 2:
                m_adj = np.zeros(block_bits, dtype=np.uint8)
                m_adj[start + word_bits - 2] = 1
                m_adj[start + word_bits - 1] = 1
                _add(m_adj, "multi_bit")
            if word_bits >= 4:
                m_ends = np.zeros(block_bits, dtype=np.uint8)
                m_ends[start] = 1
                m_ends[start + word_bits - 1] = 1
                _add(m_ends, "multi_bit")

    # 3. 1-round inverse pullback candidates (keyless / high-probability multi-bit diffs)
    for pulled in _generate_pullback_candidates(
        cipher_module, spec, rng=rng, max_candidates=24
    ):
        _add(pulled, "pullback_1r")

    return entries


def _evaluate_candidates_at_round(
    cipher_module: Any,
    spec: CipherSpecIR,
    candidates: list[_CandidateEntry],
    *,
    rounds: int,
    probe_pairs: int,
    seed: int,
) -> list[DiffCandidateScore]:
    """Batch-vectorized evaluation of all candidates at a given round count.

    Uses ``num_keys`` independent synthetic random keys, batching all pairs per
    key into a single ``encrypt_blocks`` call for ~20-30x speedup over per-pair
    Python loops while remaining strictly multi-key.
    """
    block_bits = spec.block_bits
    key_bytes = _key_bytes_for_spec(spec)
    group_w = _group_width_for_truncation(spec)
    num_groups = block_bits // group_w
    random_zero_prob = 2.0 ** (-group_w)

    rng = np.random.default_rng(_derive_seed(seed, "probe_round", rounds))
    num_keys = min(max(4, probe_pairs // 32), 16, probe_pairs)
    base_per_key = probe_pairs // num_keys
    remainder = probe_pairs % num_keys
    key_batches: list[tuple[bytes, np.ndarray]] = []
    for k_idx in range(num_keys):
        n_pairs = base_per_key + (1 if k_idx < remainder else 0)
        key = rng.integers(0, 256, size=key_bytes, dtype=np.uint8).tobytes()
        pts = rng.integers(0, 2, size=(n_pairs, block_bits), dtype=np.uint8)
        key_batches.append((key, pts))

    # Precompute base ciphertexts once per key batch (shared across all candidates!)
    base_cts: list[np.ndarray] = []
    for key, pts in key_batches:
        ct0 = _coerce_bits_matrix(
            cipher_module.encrypt_blocks(pts, key, rounds), pts.shape[0], block_bits
        )
        base_cts.append(ct0)

    total_pairs = float(probe_pairs)
    scored: list[DiffCandidateScore] = []
    for entry in candidates:
        bit_counts = np.zeros(block_bits, dtype=np.int64)
        zero_group_counts = np.zeros(num_groups, dtype=np.int64)
        mask_row = entry.mask.reshape(1, block_bits)

        for (key, pts), ct0 in zip(key_batches, base_cts, strict=True):
            ct1 = _coerce_bits_matrix(
                cipher_module.encrypt_blocks(pts ^ mask_row, key, rounds),
                pts.shape[0],
                block_bits,
            )
            diff = ct0 ^ ct1
            bit_counts += diff.sum(axis=0, dtype=np.int64)
            grouped = diff.reshape(diff.shape[0], num_groups, group_w)
            zero_group_counts += np.all(grouped == 0, axis=2).sum(
                axis=0, dtype=np.int64
            )

        biases = np.abs(bit_counts.astype(np.float64) / total_pairs - 0.5)
        max_bit_bias = float(np.max(biases))
        top4_k = min(4, block_bits)
        top4_bit_bias = float(np.mean(np.sort(biases)[-top4_k:]))
        sum_bit_bias = float(np.sum(biases))

        # Truncated zero-group bias mapped to [0, 0.5]
        zero_probs = zero_group_counts.astype(np.float64) / total_pairs
        max_trunc_excess = float(np.max(np.maximum(0.0, zero_probs - random_zero_prob)))
        word_trunc_bias = min(0.5, 0.5 * max_trunc_excess / max(1e-9, 1.0 - random_zero_prob))

        # Combined score rewards strong marginal bit bias, multi-bit spread,
        # and truncated word/nibble preservation.
        static_score = (
            0.55 * max_bit_bias
            + 0.25 * top4_bit_bias
            + 0.20 * word_trunc_bias
            + 0.002 * min(sum_bit_bias, float(block_bits) * 0.5)
        )

        scored.append(
            DiffCandidateScore(
                diff_hex=entry.hex_str,
                source=entry.source,
                hamming_weight=entry.weight,
                probe_round=rounds,
                max_bit_bias=round(max_bit_bias, 6),
                top4_bit_bias=round(top4_bit_bias, 6),
                sum_bit_bias=round(sum_bit_bias, 6),
                word_trunc_bias=round(word_trunc_bias, 6),
                static_score=round(static_score, 6),
            )
        )

    scored.sort(
        key=lambda item: (
            item.static_score,
            item.max_bit_bias,
            item.word_trunc_bias,
            item.sum_bit_bias,
            -item.hamming_weight,
        ),
        reverse=True,
    )
    return scored


def probe_diff_candidates(
    cipher_module: Any,
    spec: CipherSpecIR,
    *,
    target_rounds: int | None = None,
    probe_pairs: int = 256,
    top_k: int = 5,
    seed: int = 17,
) -> DiffSearchReport:
    """Stage 1: Structure-aware candidate search at the adaptive critical round."""
    if spec.recommended_input_diff_hex is not None:
        validate_hex_string(spec.recommended_input_diff_hex)
        bits = _hex_to_bits(spec.recommended_input_diff_hex, spec.block_bits)
        weight = max(1, int(bits.sum()))
        rec = DiffCandidateScore(
            diff_hex=spec.recommended_input_diff_hex,
            source="recommended",
            hamming_weight=weight,
            probe_round=min(2, spec.total_rounds),
            max_bit_bias=0.0,
            top4_bit_bias=0.0,
            sum_bit_bias=0.0,
            word_trunc_bias=0.0,
            static_score=0.0,
        )
        return DiffSearchReport(
            selected_diff_hex=spec.recommended_input_diff_hex,
            method="recommended",
            probe_round=rec.probe_round,
            total_candidates_evaluated=1,
            top_candidates=[rec],
        )

    if type(probe_pairs) is not int or probe_pairs < 1:
        raise ValueError("probe_pairs must be a positive int")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative int")

    candidates = _generate_diff_candidates(cipher_module, spec, seed=seed)
    if not candidates:
        raise RuntimeError("no input difference candidates were generated")

    max_round = spec.total_rounds
    if target_rounds is not None and target_rounds >= 1:
        max_round = min(max_round, target_rounds)
    scan_cap = min(max_round, 6)
    start_round = min(2, scan_cap)

    # Multi-testing corrected noise floor for max over B output bits
    # (Bonferroni at alpha=0.01: sqrt(2 * ln(2 * B / 0.01)) * sigma)
    sigma = 0.5 / math.sqrt(float(max(1, probe_pairs)))
    z_bonf = math.sqrt(2.0 * math.log(max(2.0, 2.0 * float(spec.block_bits) / 0.01)))
    noise_floor = max(0.08, min(0.24, z_bonf * sigma))

    chosen_round = start_round
    chosen_scored = _evaluate_candidates_at_round(
        cipher_module,
        spec,
        candidates,
        rounds=start_round,
        probe_pairs=probe_pairs,
        seed=seed,
    )

    # Advance past deterministic saturation (max_bit_bias >= 0.48) to the
    # highest critical round that still shows statistically significant bias.
    # Only carry candidates that survived above noise_floor in the previous round
    # so dead candidates cannot sneak in via random sampling fluctuations.
    current_round = start_round
    while current_round < scan_cap:
        best_now = chosen_scored[0]
        if best_now.max_bit_bias < _SATURATION_BIAS and best_now.word_trunc_bias < _SATURATION_BIAS:
            break
        next_round = current_round + 1
        survivors = [
            item.diff_hex
            for item in chosen_scored
            if item.max_bit_bias >= noise_floor or item.word_trunc_bias >= noise_floor
        ][:32]
        if not survivors:
            break
        survivor_set = set(survivors)
        next_pool = [c for c in candidates if c.hex_str in survivor_set]
        next_scored = _evaluate_candidates_at_round(
            cipher_module,
            spec,
            next_pool,
            rounds=next_round,
            probe_pairs=probe_pairs,
            seed=seed,
        )
        best_next = next_scored[0]
        if (
            best_next.max_bit_bias >= noise_floor
            or best_next.word_trunc_bias >= noise_floor
        ):
            chosen_round = next_round
            chosen_scored = next_scored
            current_round = next_round
        else:
            break

    keep_k = max(1, min(int(top_k), len(chosen_scored)))
    top_list = chosen_scored[:keep_k]
    return DiffSearchReport(
        selected_diff_hex=top_list[0].diff_hex,
        method="static_probe",
        probe_round=chosen_round,
        total_candidates_evaluated=len(candidates),
        top_candidates=top_list,
    )


def _fast_neural_score_diff(
    cipher_module: Any,
    spec: CipherSpecIR,
    rep: RepresentationSpec,
    diff_hex: str,
    *,
    rounds: int,
    train_samples: int,
    dev_samples: int,
    batch_size: int,
    epochs: int,
    device: torch.device,
    seed: int,
) -> tuple[float, float]:
    """Train a tiny isolated-seed ResNet probe and return ``(dev_acc, dev_bce)``."""
    from cipher_agent.innovation1.data import generate_random_key_pair_split

    train_bits, train_labels = generate_random_key_pair_split(
        cipher_module,
        spec,
        rounds,
        diff_hex,
        train_samples,
        _derive_seed(seed, "neural_diff_probe", "train", diff_hex, rounds),
    )
    dev_bits, dev_labels = generate_random_key_pair_split(
        cipher_module,
        spec,
        rounds,
        diff_hex,
        dev_samples,
        _derive_seed(seed, "neural_diff_probe", "dev", diff_hex, rounds),
    )

    train_x = encode_bits(train_bits.to(device), rep)
    train_y = train_labels.to(device)
    dev_x = encode_bits(dev_bits.to(device), rep)
    dev_y = dev_labels.to(device)

    torch.manual_seed(_derive_seed(seed, "neural_diff_probe", "model", diff_hex) & 0xFFFFFFFF)
    model = FlexibleUnifiedRepResNet(
        channels_in=rep.channels,
        length=rep.length,
        block_bits=rep.block_bits,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    gen = torch.Generator()
    gen.manual_seed(_derive_seed(seed, "neural_diff_probe", "shuffle", diff_hex) & 0xFFFFFFFF)
    n_train = train_x.shape[0]
    eff_batch = max(16, min(batch_size, n_train))

    best_acc = 0.0
    best_bce = float("inf")

    for _ in range(max(1, epochs)):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        for start in range(0, n_train, eff_batch):
            idx = perm[start : start + eff_batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits: Tensor = model(train_x[idx])
            loss = criterion(logits, train_y[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            dev_logits = model(dev_x)
            dev_bce = float(criterion(dev_logits, dev_y).item())
            preds = (torch.sigmoid(dev_logits) >= 0.5).to(dev_y.dtype)
            dev_acc = float((preds == dev_y).to(torch.float32).mean().item())
        if dev_acc > best_acc or (dev_acc == best_acc and dev_bce < best_bce):
            best_acc = dev_acc
            best_bce = dev_bce

    return best_acc, best_bce


def select_best_input_diff_two_stage(
    cipher_module: Any,
    spec: CipherSpecIR,
    rep: RepresentationSpec,
    budget: BudgetPolicy,
    *,
    target_rounds: int | None = None,
    device: torch.device | None = None,
    top_k: int = 3,
    probe_pairs: int = 256,
) -> DiffSearchReport:
    """Run Stage 1 static probe followed by Stage 2 Top-K fast neural tie-breaker."""
    report = probe_diff_candidates(
        cipher_module,
        spec,
        target_rounds=target_rounds,
        probe_pairs=probe_pairs,
        top_k=max(3, top_k),
        seed=budget.seed,
    )
    if report.method == "recommended" or len(report.top_candidates) <= 1:
        return report

    # Select an informative transition round for neural comparison:
    # if the static critical round is already below target_rounds, evaluate at
    # min(target_rounds, probe_round + 1) so neural distinguishers differentiate
    # candidates where linear/single-bit bias starts fading.
    max_r = spec.total_rounds if target_rounds is None else min(spec.total_rounds, target_rounds)
    neural_round = min(max_r, report.probe_round + 1)
    if report.top_candidates[0].max_bit_bias < _SATURATION_BIAS and max_r <= report.probe_round:
        neural_round = report.probe_round

    eval_device = device if device is not None else torch.device("cpu")
    eval_train = max(64, min(budget.train_samples, 1024))
    eval_dev = max(32, min(budget.dev_samples, 512))
    eval_epochs = max(1, min(budget.epochs, 2))
    eval_k = min(max(2, top_k), len(report.top_candidates))

    updated: list[DiffCandidateScore] = []
    for idx, cand in enumerate(report.top_candidates):
        if idx < eval_k:
            dev_acc, dev_bce = _fast_neural_score_diff(
                cipher_module,
                spec,
                rep,
                cand.diff_hex,
                rounds=neural_round,
                train_samples=eval_train,
                dev_samples=eval_dev,
                batch_size=budget.batch_size,
                epochs=eval_epochs,
                device=eval_device,
                seed=budget.seed,
            )
            updated.append(
                cand.model_copy(
                    update={
                        "neural_eval_round": neural_round,
                        "neural_dev_acc": round(dev_acc, 6),
                        "neural_dev_bce": round(dev_bce, 6),
                    }
                )
            )
        else:
            updated.append(cand)

    neural_scored = [c for c in updated if c.neural_dev_acc is not None]
    best_neural = max(
        neural_scored,
        key=lambda c: (
            c.neural_dev_acc or 0.0,
            -(c.neural_dev_bce if c.neural_dev_bce is not None else 1e9),
            c.static_score,
        ),
    )

    # Require a statistically significant Wilson 95% CI lower bound > 0.50
    # before letting the fast neural probe override the Stage-1 static ranking.
    best_acc = best_neural.neural_dev_acc or 0.0
    z = 1.959963984540054
    n_f = float(eval_dev)
    denom = 1.0 + (z * z) / n_f
    center = (best_acc + (z * z) / (2.0 * n_f)) / denom
    half = (
        z * math.sqrt(max(0.0, best_acc * (1.0 - best_acc) / n_f + (z * z) / (4.0 * n_f * n_f)))
    ) / denom
    best_ci_low = center - half

    if best_acc >= _MIN_NEURAL_SIGNAL_ACC and best_ci_low > 0.50:
        selected_hex = best_neural.diff_hex
        updated.sort(
            key=lambda c: (
                1 if c.neural_dev_acc is not None else 0,
                c.neural_dev_acc or 0.0,
                -(c.neural_dev_bce if c.neural_dev_bce is not None else 1e9),
                c.static_score,
            ),
            reverse=True,
        )
    else:
        selected_hex = report.selected_diff_hex

    return DiffSearchReport(
        selected_diff_hex=selected_hex,
        method="static_plus_neural_topk",
        probe_round=report.probe_round,
        neural_eval_round=neural_round,
        total_candidates_evaluated=report.total_candidates_evaluated,
        top_candidates=updated,
    )
