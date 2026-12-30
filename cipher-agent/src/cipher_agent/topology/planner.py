from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from cipher_agent.schemas.cipher_spec import VerifiedCipherArtifact
from cipher_agent.schemas.representation import (
    RepresentationKind,
    RepresentationSpec,
    StopBoundaryKind,
    TopologyDiagnosis,
)

if TYPE_CHECKING:
    from cipher_agent.llm.client import GuardedLLMClient
from cipher_agent.topology.derived_check import (
    detect_arx_keyless_word_unmix,
    detect_feistel_round_diff,
    detect_zero_key_linear_unmix,
    verify_key_cancelling_derived_channel,
)
from cipher_agent.topology.metrics import compute_cov_score
from cipher_agent.topology.tracer import (
    load_cipher_module,
    trace_final_round_topology_detailed,
)

_KIND_PRIORITY: dict[RepresentationKind, int] = {
    "R0+": 0,
    "R1_perm": 1,
    "R2_fold": 2,
    "R2_rot_fold": 3,
    "R3_derived": 4,
}

# Multi-word (>= 4 words) ciphers whose final round updates strictly fewer than
# half of the words (e.g. CHAM 1/4 single-word update) hit the low-density
# boundary when no keyless Stage-2 GPD is available.
_LOW_UPDATE_DENSITY_THRESHOLD = 0.5


def _verify_feistel_branch_xor(
    cipher_module: object,
    artifact: VerifiedCipherArtifact,
    width: int,
) -> tuple[str, dict[str, int]] | None:
    spec = artifact.spec

    def left_branch_diff(cipher: np.ndarray, cipher_alt: np.ndarray) -> np.ndarray:
        return np.asarray(cipher[:, :width] ^ cipher_alt[:, :width], dtype=np.uint8)

    def right_branch_diff(cipher: np.ndarray, cipher_alt: np.ndarray) -> np.ndarray:
        return np.asarray(
            cipher[:, width : 2 * width] ^ cipher_alt[:, width : 2 * width],
            dtype=np.uint8,
        )

    if verify_key_cancelling_derived_channel(cipher_module, spec, left_branch_diff):
        return "C_left ^ C'_left", {"branch": 0}
    if verify_key_cancelling_derived_channel(cipher_module, spec, right_branch_diff):
        return "C_right ^ C'_right", {"branch": 1}
    return None


def diagnose_and_plan_representations(
    artifact: VerifiedCipherArtifact,
    *,
    target_rounds: int | None = None,
    llm: GuardedLLMClient | None = None,
) -> TopologyDiagnosis:
    """Deterministically trace topology and plan Stage-1 / Stage-2 representations."""

    del llm  # LLM enrichment is optional; deterministic tools own all scoring.
    spec = artifact.spec
    cipher_module = load_cipher_module(Path(artifact.module_path))
    (
        coupling_pairs,
        detected_word_grid,
        detected_word_rotations,
        detected_permutation,
        update_density,
    ) = trace_final_round_topology_detailed(
        cipher_module, spec, target_rounds=target_rounds
    )

    candidates: list[RepresentationSpec] = [
        RepresentationSpec(
            name="R0+",
            kind="R0+",
            block_bits=spec.block_bits,
            channels=3,
            length=spec.block_bits,
            rationale="Always-retained raw-plus-explicit-xor baseline",
        )
    ]

    if detected_permutation is not None:
        candidates.append(
            RepresentationSpec(
                name="R1_perm",
                kind="R1_perm",
                block_bits=spec.block_bits,
                channels=3,
                length=spec.block_bits,
                bit_permutation=list(detected_permutation),
                rationale="Stage-1 greedy clustering of strong final-round coupling adjacency",
            )
        )

    if detected_word_grid is not None:
        rows, width = detected_word_grid
        candidates.append(
            RepresentationSpec(
                name="R2_fold",
                kind="R2_fold",
                block_bits=spec.block_bits,
                channels=3 * rows,
                length=width,
                word_grid=detected_word_grid,
                rationale="Stage-1 word-grid channel folding detected from final-round layout",
            )
        )
        if detected_word_rotations is not None and any(
            shift != 0 for shift in detected_word_rotations
        ):
            candidates.append(
                RepresentationSpec(
                    name="R2_rot_fold",
                    kind="R2_rot_fold",
                    block_bits=spec.block_bits,
                    channels=3 * rows,
                    length=width,
                    word_grid=detected_word_grid,
                    inverse_word_rotations=list(detected_word_rotations),
                    rationale="Stage-1 word-grid folding with keyless inverse rotation alignment",
                )
            )

    # ------------------------------------------------------------------
    # Stage-2 keyless / key-cancelling GPD discovery (verified across keys)
    # ------------------------------------------------------------------
    feistel_derived_verified = False
    stage2_candidate: RepresentationSpec | None = None

    # 1. External-XOR 2-branch Feistel round-function difference (SIMON / SIMECK)
    if (
        spec.final_round.feistel_like
        and detected_word_grid is not None
        and detected_word_grid[0] == 2
    ):
        rows, width = detected_word_grid
        feistel_round = detect_feistel_round_diff(
            cipher_module, spec, width, target_rounds=target_rounds
        )
        if feistel_round is not None:
            expr, params = feistel_round
            feistel_derived_verified = True
            stage2_candidate = RepresentationSpec(
                name="R3_derived",
                kind="R3_derived",
                block_bits=spec.block_bits,
                channels=3 * rows + 1,
                length=width,
                word_grid=detected_word_grid,
                derived_channel_expr=expr,
                derived_key_invariant=True,
                gpd_mode="feistel_round_diff",
                gpd_params=params,
                rationale=(
                    "Stage-2 keyless Feistel round-function differential recovery "
                    "verified bit-exact across independent synthetic keys"
                ),
            )
        else:
            branch_xor = _verify_feistel_branch_xor(cipher_module, artifact, width)
            if branch_xor is not None:
                expr, params = branch_xor
                feistel_derived_verified = True
                stage2_candidate = RepresentationSpec(
                    name="R3_derived",
                    kind="R3_derived",
                    block_bits=spec.block_bits,
                    channels=3 * rows + 1,
                    length=width,
                    word_grid=detected_word_grid,
                    derived_channel_expr=expr,
                    derived_key_invariant=True,
                    gpd_mode="feistel_branch_xor",
                    gpd_params=params,
                    rationale=(
                        "Stage-2 key-invariant Feistel branch difference "
                        "verified across keys"
                    ),
                )

    # 2. Keyless outer ARX word XOR+rotation bijection (SPECK family)
    if stage2_candidate is None and detected_word_grid is not None:
        rows, width = detected_word_grid
        arx_unmix = detect_arx_keyless_word_unmix(
            cipher_module,
            spec,
            detected_word_grid,
            target_rounds=target_rounds,
        )
        if arx_unmix is not None:
            expr, params = arx_unmix
            stage2_candidate = RepresentationSpec(
                name="R3_derived",
                kind="R3_derived",
                block_bits=spec.block_bits,
                channels=3 * rows,
                length=width,
                word_grid=detected_word_grid,
                derived_channel_expr=expr,
                derived_key_invariant=True,
                gpd_mode="arx_keyless_word_unmix",
                gpd_params=params,
                rationale=(
                    "Stage-2 iso-shape keyless ARX word bijection unmix "
                    "verified bit-exact across independent synthetic keys"
                ),
            )

    # 3. General 1-round zero-key linear unmix (unwhitened SPN / SPARX outer linear layer)
    if stage2_candidate is None and detected_word_grid is not None:
        rows, width = detected_word_grid
        linear_unmix = detect_zero_key_linear_unmix(
            cipher_module, spec, target_rounds=target_rounds
        )
        if linear_unmix is not None:
            expr, params = linear_unmix
            stage2_candidate = RepresentationSpec(
                name="R3_derived",
                kind="R3_derived",
                block_bits=spec.block_bits,
                channels=3 * rows,
                length=width,
                word_grid=detected_word_grid,
                derived_channel_expr=expr,
                derived_key_invariant=True,
                gpd_mode="zero_key_linear_unmix",
                gpd_params=params,
                rationale=(
                    "Stage-2 keyless 1-round zero-key linear unmix "
                    "verified key-invariant across independent synthetic keys"
                ),
            )

    if stage2_candidate is not None:
        candidates.append(stage2_candidate)

    scored_candidates: list[RepresentationSpec] = []
    for candidate in candidates:
        score = compute_cov_score(coupling_pairs, candidate)
        scored_candidates.append(candidate.model_copy(update={"cov_score": score}))

    baseline = scored_candidates[0]
    baseline_cov = baseline.cov_score
    assert baseline_cov is not None
    baseline_triple = (
        baseline_cov.cov_k1,
        baseline_cov.cov_k3,
        -baseline_cov.mean_distance,
    )

    # Identify best Stage-1 geometric alignment candidate (strictly beats R0+)
    stage1_eligible: list[tuple[tuple[float, float, float, int], RepresentationSpec]] = []
    stage2_scored: RepresentationSpec | None = None
    for candidate in scored_candidates:
        cov = candidate.cov_score
        if cov is None:
            continue
        if candidate.kind == "R3_derived":
            stage2_scored = candidate
            continue
        triple = (cov.cov_k1, cov.cov_k3, -cov.mean_distance)
        if triple > baseline_triple:
            key = (
                cov.cov_k1,
                cov.cov_k3,
                -cov.mean_distance,
                _KIND_PRIORITY[candidate.kind],
            )
            stage1_eligible.append((key, candidate))

    stage1_best = (
        max(stage1_eligible, key=lambda item: item[0])[1].name
        if stage1_eligible
        else None
    )

    stage2_best: str | None = None
    if stage2_scored is not None and stage2_scored.cov_score is not None:
        s2_cov = stage2_scored.cov_score
        s2_triple = (s2_cov.cov_k1, s2_cov.cov_k3, -s2_cov.mean_distance)
        if s2_triple >= baseline_triple:
            stage2_best = stage2_scored.name

    # Stop-boundary & final representation selection
    stop_boundary: StopBoundaryKind = "none"
    stop_boundary_reason = ""

    low_density_boundary = (
        stage2_best is None
        and detected_word_grid is not None
        and detected_word_grid[0] >= 4
        and update_density is not None
        and update_density < _LOW_UPDATE_DENSITY_THRESHOLD
    )

    if stage2_best is not None:
        selected = stage2_best
        stop_boundary = "none"
    elif low_density_boundary:
        selected = baseline.name
        stop_boundary = "low_update_density"
        rows = detected_word_grid[0] if detected_word_grid is not None else 0
        updated_cnt = round((update_density or 0.0) * rows)
        stop_boundary_reason = (
            f"Final round updates only {updated_cnt}/{rows} words "
            f"(update_density={update_density:.2f} < {_LOW_UPDATE_DENSITY_THRESHOLD:.2f}) "
            "with no keyless Stage-2 GPD; stop at flat R0+."
        )
    elif stage1_best is not None:
        selected = stage1_best
        stop_boundary = "keyed_stage1_only"
        stop_boundary_reason = (
            "No keyless Stage-2 GPD passed multi-key verification; "
            f"stop at Stage-1 geometric alignment ({stage1_best})."
        )
    else:
        selected = baseline.name
        stop_boundary = "no_gain_over_r0"
        stop_boundary_reason = (
            "No geometric candidate strictly improves static Cov_k over R0+; "
            "stop at flat R0+."
        )

    return TopologyDiagnosis(
        block_bits=spec.block_bits,
        coupling_pairs=[(int(first), int(second)) for first, second in coupling_pairs],
        detected_word_grid=detected_word_grid,
        detected_word_rotations=detected_word_rotations,
        detected_permutation=detected_permutation,
        feistel_derived_verified=feistel_derived_verified,
        final_round_update_density=update_density,
        stop_boundary=stop_boundary,
        stop_boundary_reason=stop_boundary_reason,
        stage1_representation=stage1_best,
        stage2_representation=stage2_best,
        candidates=scored_candidates,
        selected_representation=selected,
    )
