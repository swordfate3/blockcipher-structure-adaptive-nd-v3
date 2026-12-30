#!/usr/bin/env python3
"""Million-scale GPU random-boundary benchmark for RoadRunneR-128 (906.pdf).

Runs controlled multi-round neural differential experiments on the KAT-verified
RoadRunneR-128 implementation extracted from IACR ePrint 2015/906:

1. Independently re-verifies AST safety, roundtrip, avalanche, and all 3
   official 128-bit Appendix B KAT vectors via ``verify_cipher_code``.
2. Runs deterministic final-round topology diagnosis (``R0+``, ``R2_fold``,
   ``R2_rot_fold``).
3. Evaluates multiple rounds (default ``r = 3, 4, 5``) under multi-key
   vectorized million-scale splits (``train=1_000_000, dev=100_000,
   test=100_000``) comparing ``R0+`` vs ``R2_fold`` vs ``R2_rot_fold`` with
   paired McNemar tests and 95% Wilson confidence intervals.
4. Also evaluates a second right-half single-bit control difference
   (``0000000008000000``) at the boundary rounds (``r = 4, 5``), and probes
   fixed-key 1-round neural peeling on the critical boundary round.

All results are persisted incrementally to ``<out>/results.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cipher_agent.extraction.sandbox import verify_cipher_code  # noqa: E402
from cipher_agent.innovation1.data import (  # noqa: E402
    generate_random_key_pair_split,
    load_cipher_module_from_path,
)
from cipher_agent.innovation1.runner import (  # noqa: E402
    mcnemar_exact_or_cc,
    wilson_interval,
)
from cipher_agent.innovation2.frontier import fit_direct_classifier  # noqa: E402
from cipher_agent.innovation2.runner import run_innovation2_experiment  # noqa: E402
from cipher_agent.schemas.cipher_spec import (  # noqa: E402
    CipherSpecIR,
    FinalRoundSpec,
    KatVector,
    VerifiedCipherArtifact,
    WordLayout,
)
from cipher_agent.schemas.experiment import BudgetPolicy  # noqa: E402
from cipher_agent.storage.run_store import RunStore  # noqa: E402
from cipher_agent.topology.planner import diagnose_and_plan_representations  # noqa: E402


def _build_roadrunner_spec(source_path: Path) -> CipherSpecIR:
    return CipherSpecIR(
        name="RoadRunneR-128",
        family="Feistel",
        block_bits=64,
        key_bits=128,
        total_rounds=12,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=8, word_bits=8),
        final_round=FinalRoundSpec(
            operations=[
                "initial/final whitening (WK0/WK1 XOR on left half)",
                "round function F on left half: SLK(RK0), SLK(RK1), XOR Ci, SLK(RK2), S",
                "F output XORed into right half",
                "no Feistel swap in final round",
            ],
            has_bit_permutation=False,
            has_word_rotations=True,
            word_rotations=[0, 1, 2],
            has_modular_addition=False,
            has_linear_mix=True,
            feistel_like=True,
            notes="Extracted from IACR ePrint 2015/906 (RoadRunneR-128)",
        ),
        recommended_input_diff_hex=None,
        kat_vectors=[
            KatVector(
                plaintext_hex="0000000000000000",
                key_hex="00000000000000000000000000000000",
                ciphertext_hex="3b07de72964254ac",
                rounds=12,
            ),
            KatVector(
                plaintext_hex="0000000000000002",
                key_hex="80000000000000000000000000000000",
                ciphertext_hex="c168c69ac195845e",
                rounds=12,
            ),
            KatVector(
                plaintext_hex="fedcba9876543210",
                key_hex="0123456789abcdef0123456789abcdef",
                ciphertext_hex="d9df068f59938882",
                rounds=12,
            ),
        ],
        source_path=str(source_path),
        source_sha256="",
    )


def _save_snapshot(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _parse_rounds(raw: str) -> list[int]:
    out = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not out or any(r < 1 or r > 12 for r in out):
        raise ValueError(f"invalid rounds list: {raw!r}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Million-scale GPU random-boundary benchmark for RoadRunneR-128"
    )
    parser.add_argument("--device", default="cuda:1", help="Torch device (default: cuda:1)")
    parser.add_argument("--out", required=True, help="Output directory for results and logs")
    parser.add_argument("--train-samples", type=int, default=1_000_000)
    parser.add_argument("--dev-samples", type=int, default=100_000)
    parser.add_argument("--test-samples", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--rounds", default="3,4,5", help="Comma-separated rounds for primary diff")
    parser.add_argument(
        "--control-rounds",
        default="4,5",
        help="Comma-separated boundary rounds for secondary single-bit control diff",
    )
    parser.add_argument("--primary-diff", default="0000000010000000")
    parser.add_argument("--control-diff", default="0000000008000000")
    parser.add_argument("--peel-round", type=int, default=4)
    parser.add_argument("--peel-samples", type=int, default=200_000)
    parser.add_argument("--peel-epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args(argv)

    t_start = time.monotonic()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA unavailable for requested device {args.device}")
        torch.cuda.set_device(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "CPU"

    cipher_path = _PROJECT_ROOT / "examples" / "roadrunner128_verified.py"
    source_code = cipher_path.read_text(encoding="utf-8")
    spec = _build_roadrunner_spec(cipher_path)

    print(f"[1/4] Verifying RoadRunneR-128 KATs on {device} ({gpu_name})...", flush=True)
    report = verify_cipher_code(source_code, spec)
    if not report.passed or report.kat_status != "PASS":
        raise RuntimeError(f"RoadRunneR-128 verification failed: {report.errors}")

    artifact = VerifiedCipherArtifact(
        spec=spec,
        module_path=str(cipher_path.resolve()),
        code_sha256=report.code_sha256,
        verification=report,
    )
    mod = load_cipher_module_from_path(cipher_path)
    diag = diagnose_and_plan_representations(artifact)
    reps_by_name = {c.name: c for c in diag.candidates}
    print(
        f"  Verified PASS (sha256={report.code_sha256[:12]}), "
        f"candidates={list(reps_by_name.keys())}, selected={diag.selected_representation}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "cipher": spec.name,
        "code_sha256": report.code_sha256,
        "kat_status": report.kat_status,
        "device": str(device),
        "gpu_name": gpu_name,
        "config": {
            "train_samples": args.train_samples,
            "dev_samples": args.dev_samples,
            "test_samples": args.test_samples,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "primary_diff": args.primary_diff,
            "control_diff": args.control_diff,
            "rounds": _parse_rounds(args.rounds),
            "control_rounds": _parse_rounds(args.control_rounds),
            "seed": args.seed,
            "multi_key_count_train": min(args.train_samples, 2000),
        },
        "diagnosis": {
            "selected_representation": diag.selected_representation,
            "stop_boundary": diag.stop_boundary,
            "detected_word_grid": list(diag.detected_word_grid)
            if diag.detected_word_grid
            else None,
            "detected_word_rotations": diag.detected_word_rotations,
            "final_round_update_density": diag.final_round_update_density,
        },
        "random_key_frontier": [],
        "peel_probes_fixed_key": [],
        "status": "RUNNING",
    }
    _save_snapshot(results_path, payload)

    primary_rounds = _parse_rounds(args.rounds)
    control_rounds = _parse_rounds(args.control_rounds)

    schedule: list[tuple[str, str, list[int], tuple[str, ...]]] = [
        ("primary", args.primary_diff, primary_rounds, ("R0+", "R2_fold", "R2_rot_fold")),
        ("control", args.control_diff, control_rounds, ("R0+", "R2_fold")),
    ]

    print("[2/4] Running million-scale multi-round GPU frontier...", flush=True)
    for diff_label, diff_hex, rounds_list, rep_names in schedule:
        for r in rounds_list:
            t_gen = time.monotonic()
            seed_base = args.seed + r * 1009 + (0 if diff_label == "primary" else 50000)
            train_bits, train_labels = generate_random_key_pair_split(
                mod, spec, r, diff_hex, args.train_samples, seed_base + 1
            )
            dev_bits, dev_labels = generate_random_key_pair_split(
                mod, spec, r, diff_hex, args.dev_samples, seed_base + 2
            )
            test_bits, test_labels = generate_random_key_pair_split(
                mod, spec, r, diff_hex, args.test_samples, seed_base + 3
            )
            gen_sec = time.monotonic() - t_gen
            print(
                f"\n  [{diff_label} diff={diff_hex}] r={r}: generated "
                f"{args.train_samples}/{args.dev_samples}/{args.test_samples} "
                f"pairs in {gen_sec:.1f}s",
                flush=True,
            )

            base_correct: np.ndarray | None = None
            round_results: list[dict[str, Any]] = []
            for rname in rep_names:
                t_fit = time.monotonic()
                rep = reps_by_name[rname]
                fit = fit_direct_classifier(
                    rep=rep,
                    block_bits=spec.block_bits,
                    train_bits=train_bits,
                    train_labels=train_labels,
                    dev_bits=dev_bits,
                    dev_labels=dev_labels,
                    test_bits=test_bits,
                    test_labels=test_labels,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    seed=seed_base + 17,
                    device=device,
                )
                fit_sec = time.monotonic() - t_fit
                correct_cnt = int(np.count_nonzero(fit.test_correct))
                ci_lo, ci_hi = wilson_interval(correct_cnt, args.test_samples)
                near_rand = (ci_lo <= 0.50) or (fit.test_acc < 0.505)

                chi2: float | None = None
                p_val: float | None = None
                delta_vs_r0: float | None = None
                if rname == "R0+":
                    base_correct = fit.test_correct
                    base_acc = fit.test_acc
                elif base_correct is not None:
                    chi2, p_val = mcnemar_exact_or_cc(base_correct, fit.test_correct)
                    delta_vs_r0 = fit.test_acc - base_acc

                rec: dict[str, Any] = {
                    "diff_label": diff_label,
                    "diff_hex": diff_hex,
                    "rounds": r,
                    "representation": rname,
                    "best_epoch": fit.best_epoch,
                    "dev_acc": round(fit.dev_acc, 6),
                    "dev_bce": round(fit.dev_bce, 6),
                    "test_acc": round(fit.test_acc, 6),
                    "test_bce": round(fit.test_bce, 6),
                    "test_correct": correct_cnt,
                    "test_total": args.test_samples,
                    "wilson_ci_low": round(ci_lo, 6),
                    "wilson_ci_high": round(ci_hi, 6),
                    "is_near_random": near_rand,
                    "delta_vs_r0": round(delta_vs_r0, 6) if delta_vs_r0 is not None else None,
                    "mcnemar_chi2": round(chi2, 4) if chi2 is not None else None,
                    "mcnemar_p_value": p_val,
                    "fit_sec": round(fit_sec, 2),
                    "gen_sec": round(gen_sec, 2),
                }
                round_results.append(rec)
                payload["random_key_frontier"].append(rec)
                _save_snapshot(results_path, payload)

                extra = (
                    f" delta_vs_R0+={delta_vs_r0:+.4f} (p={p_val:.2e})"
                    if delta_vs_r0 is not None and p_val is not None
                    else ""
                )
                print(
                    f"    {rname:12s}: test_acc={fit.test_acc:.4f} "
                    f"[{ci_lo:.4f}, {ci_hi:.4f}] bce={fit.test_bce:.4f} "
                    f"best_ep={fit.best_epoch} ({fit_sec:.1f}s){extra}"
                    f"{' [NEAR_RANDOM]' if near_rand else ''}",
                    flush=True,
                )

                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del train_bits, train_labels, dev_bits, dev_labels, test_bits, test_labels
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Fixed-key large-sample Innovation 2 frontier + 1-round neural peeling at peel_round
    print(
        f"\n[3/4] Fixed-key Innovation 2 peeler/fusion probe at r={args.peel_round} "
        f"(train={args.peel_samples}, epochs={args.peel_epochs})...",
        flush=True,
    )
    peel_store = RunStore.claim(out_dir / "peel_runs", f"peel-r{args.peel_round}")
    peel_store.start_attempt()
    peel_dev = max(64, min(50_000, args.peel_samples // 5))
    peel_budget = BudgetPolicy(
        execution_mode="formal",
        device=str(device),
        train_samples=args.peel_samples,
        dev_samples=peel_dev,
        test_samples=peel_dev,
        scan_train_samples=min(args.peel_samples, 100_000),
        scan_dev_samples=min(peel_dev, 20_000),
        scan_test_samples=min(peel_dev, 20_000),
        scan_epochs=min(args.peel_epochs, 4),
        max_scan_rounds=args.peel_round,
        max_peel_rounds=1,
        batch_size=args.batch_size,
        peel_epochs=args.peel_epochs,
        fusion_epochs=args.peel_epochs,
        seed=args.seed,
    )
    t_p = time.monotonic()
    i2_res = run_innovation2_experiment(
        artifact=artifact,
        diagnosis=diag,
        best_rep=reps_by_name["R2_fold"],
        input_diff_hex=args.primary_diff,
        budget=peel_budget,
        store=peel_store,
        forced_round=args.peel_round,
    )
    p_sec = time.monotonic() - t_p
    payload["peel_probes_fixed_key"] = {
        "peel_round": args.peel_round,
        "train_samples": args.peel_samples,
        "selected_peel_rounds": i2_res.selected_peel_rounds,
        "peel_probes": [pp.model_dump(mode="json") for pp in i2_res.peel_probes],
        "arms": [
            {
                "arm_name": arm.arm_name,
                "rounds": arm.rounds,
                "peel_rounds": arm.peel_rounds,
                "test_acc": round(arm.test_acc, 6),
                "test_bce": round(arm.test_bce, 6),
                "wilson_ci_low": round(arm.wilson_ci_low, 6),
                "wilson_ci_high": round(arm.wilson_ci_high, 6),
            }
            for arm in i2_res.arms
        ],
        "elapsed_sec": round(p_sec, 2),
    }
    _save_snapshot(results_path, payload)
    for pp in i2_res.peel_probes:
        print(
            f"  peeler={pp.peeler_kind} (k={pp.peel_rounds}): bit_acc={pp.bit_acc:.4f}, "
            f"exact_block_acc={pp.exact_block_acc:.4f}, feasible={pp.feasible} ({p_sec:.1f}s)",
            flush=True,
        )

    payload["status"] = "SUCCEEDED"
    payload["total_elapsed_sec"] = round(time.monotonic() - t_start, 2)
    _save_snapshot(results_path, payload)
    print(f"\n[4/4] DONE in {payload['total_elapsed_sec']:.1f}s -> {results_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
