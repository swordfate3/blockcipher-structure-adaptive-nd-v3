"""Unit tests for two-stage input difference discovery (static + Top-K neural)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from cipher_agent.innovation1.diff_search import (
    _generate_diff_candidates,
    probe_diff_candidates,
    select_best_input_diff_two_stage,
)
from cipher_agent.schemas.cipher_spec import CipherSpecIR, FinalRoundSpec, WordLayout
from cipher_agent.schemas.experiment import BudgetPolicy
from cipher_agent.schemas.representation import RepresentationSpec


def _build_speck32_module() -> tuple[Any, CipherSpecIR]:
    """Minimal Speck32/64 reference module for testing 1-round pullback discovery."""
    mask16 = 0xFFFF

    def _rol16(x: np.ndarray, r: int) -> np.ndarray:
        return (((x << r) | (x >> (16 - r))) & mask16).astype(np.uint32)

    def _ror16(x: np.ndarray, r: int) -> np.ndarray:
        return (((x >> r) | (x << (16 - r))) & mask16).astype(np.uint32)

    def _bits_to_words(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = np.asarray(bits, dtype=np.uint32)
        weights = 1 << np.arange(15, -1, -1, dtype=np.uint32)
        left = (b[:, :16] * weights).sum(axis=1)
        right = (b[:, 16:32] * weights).sum(axis=1)
        return left, right

    def _words_to_bits(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        shifts = np.arange(15, -1, -1, dtype=np.uint32)
        l_bits = ((left[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        r_bits = ((right[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        return np.concatenate([l_bits, r_bits], axis=1)

    def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
        words = [int.from_bytes(master_key[i : i + 2], "big") for i in range(0, 8, 2)]
        k = words[3]
        l_words = [words[2], words[1], words[0]]
        rks = [k]
        for r in range(total_rounds - 1):
            l_val = l_words[r]
            new_l = ((((l_val >> 7) | (l_val << 9)) & mask16) + k) & mask16
            new_l ^= r
            k = ((((k << 2) | (k >> 14)) & mask16) ^ new_l) & mask16
            l_words.append(new_l)
            rks.append(k)
        return rks[:total_rounds]

    def encrypt_blocks(plaintexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
        x, y = _bits_to_words(plaintexts)
        for rk in expand_key(key, rounds):
            x = (_ror16(x, 7) + y) & mask16
            x = (x ^ np.uint32(rk)) & mask16
            y = (_rol16(y, 2) ^ x) & mask16
        return _words_to_bits(x, y)

    def decrypt_blocks(ciphertexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
        x, y = _bits_to_words(ciphertexts)
        for rk in reversed(expand_key(key, rounds)):
            y = _ror16((y ^ x) & mask16, 2)
            x = _rol16(((x ^ np.uint32(rk)) - y) & mask16, 7)
        return _words_to_bits(x, y)

    mod = SimpleNamespace(
        expand_key=expand_key,
        encrypt_blocks=encrypt_blocks,
        decrypt_blocks=decrypt_blocks,
    )
    spec = CipherSpecIR(
        name="Speck32-64",
        family="ARX",
        block_bits=32,
        key_bits=64,
        total_rounds=22,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=16),
        final_round=FinalRoundSpec(
            operations=["ror7", "add_mod", "xor_key", "rol2", "xor"],
            has_bit_permutation=False,
            has_word_rotations=True,
            word_rotations=[7, 2],
            has_modular_addition=True,
            has_linear_mix=False,
            feistel_like=False,
            notes="Speck32/64",
        ),
        recommended_input_diff_hex=None,
        kat_vectors=[],
        source_path="",
        source_sha256="",
    )
    return mod, spec


def test_recommended_diff_short_circuits_probe() -> None:
    mod, spec = _build_speck32_module()
    spec_rec = spec.model_copy(update={"recommended_input_diff_hex": "00400000"})
    report = probe_diff_candidates(mod, spec_rec)
    assert report.method == "recommended"
    assert report.selected_diff_hex == "00400000"
    assert report.total_candidates_evaluated == 1


def test_speck32_pullback_discovers_classic_00400000_and_advances_critical_round() -> None:
    mod, spec = _build_speck32_module()
    candidates = _generate_diff_candidates(mod, spec, seed=17)
    hex_to_src = {c.hex_str: c.source for c in candidates}
    # 00400000 is single-bit (bit 9 of left word), and 02110a04 / 00400040 / 00408000 etc.
    # Pullback from single-bit output after 1 round must surface classic low-weight ARX diffs!
    assert "00400000" in hex_to_src
    pullbacks = [c for c in candidates if c.source == "pullback_1r"]
    assert len(pullbacks) >= 1

    # Stage 1 must advance beyond saturated round 2 (Speck32 has strong bias at r=4..5)
    report = probe_diff_candidates(
        mod, spec, target_rounds=5, probe_pairs=256, top_k=5, seed=17
    )
    assert report.method == "static_probe"
    assert report.probe_round >= 3
    assert len(report.top_candidates) == 5
    top_hexes = [c.diff_hex for c in report.top_candidates]
    # Classic Speck32/64 Gohr difference 00400000 (or pullback 0040_0000 family) must rank in top-5
    assert "00400000" in top_hexes


def test_two_stage_neural_tie_breaker_runs_cleanly_on_speck32() -> None:
    mod, spec = _build_speck32_module()
    rep = RepresentationSpec(
        name="R2_fold",
        kind="R2_fold",
        block_bits=32,
        channels=6,
        length=16,
        word_grid=(2, 16),
    )
    budget = BudgetPolicy(
        execution_mode="demo_fast",
        device="cpu",
        train_samples=256,
        dev_samples=128,
        test_samples=128,
        batch_size=64,
        epochs=2,
        seed=20261225,
    )
    report = select_best_input_diff_two_stage(
        mod,
        spec,
        rep,
        budget,
        target_rounds=5,
        device=torch.device("cpu"),
        top_k=3,
        probe_pairs=256,
    )
    assert report.method == "static_plus_neural_topk"
    assert report.neural_eval_round is not None
    scored_with_nn = [c for c in report.top_candidates if c.neural_dev_acc is not None]
    assert len(scored_with_nn) == 3
    assert max(c.neural_dev_acc or 0.0 for c in scored_with_nn) > 0.65
    assert report.selected_diff_hex == scored_with_nn[0].diff_hex
