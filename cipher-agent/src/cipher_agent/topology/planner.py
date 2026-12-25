from __future__ import annotations

from pathlib import Path

import numpy as np

from cipher_agent.llm.client import GuardedLLMClient
from cipher_agent.schemas.cipher_spec import VerifiedCipherArtifact
from cipher_agent.schemas.representation import (
    RepresentationKind,
    RepresentationSpec,
    TopologyDiagnosis,
)
from cipher_agent.topology.derived_check import verify_key_cancelling_derived_channel
from cipher_agent.topology.metrics import compute_cov_score
from cipher_agent.topology.tracer import load_cipher_module, trace_final_round_topology

_KIND_PRIORITY: dict[RepresentationKind, int] = {
    "R0+": 0,
    "R1_perm": 1,
    "R2_fold": 2,
    "R2_rot_fold": 3,
    "R3_derived": 4,
}


def _verify_feistel_derived(
    cipher_module: object,
    artifact: VerifiedCipherArtifact,
    width: int,
) -> str | None:
    spec = artifact.spec

    def left_branch_diff(cipher: np.ndarray, cipher_alt: np.ndarray) -> np.ndarray:
        return np.asarray(cipher[:, :width] ^ cipher_alt[:, :width], dtype=np.uint8)

    def right_branch_diff(cipher: np.ndarray, cipher_alt: np.ndarray) -> np.ndarray:
        return np.asarray(
            cipher[:, width : 2 * width] ^ cipher_alt[:, width : 2 * width],
            dtype=np.uint8,
        )

    if verify_key_cancelling_derived_channel(cipher_module, spec, left_branch_diff):
        return "C_left ^ C'_left"
    if verify_key_cancelling_derived_channel(cipher_module, spec, right_branch_diff):
        return "C_right ^ C'_right"
    return None


def diagnose_and_plan_representations(
    artifact: VerifiedCipherArtifact,
    *,
    target_rounds: int | None = None,
    llm: GuardedLLMClient | None = None,
) -> TopologyDiagnosis:
    """Deterministically trace topology and plan scored representation candidates."""

    del llm  # LLM enrichment is optional; deterministic tools own all scoring.
    spec = artifact.spec
    cipher_module = load_cipher_module(Path(artifact.module_path))
    (
        coupling_pairs,
        detected_word_grid,
        detected_word_rotations,
        detected_permutation,
    ) = trace_final_round_topology(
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
                rationale="Greedy clustering of strong final-round coupling adjacency",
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
                rationale="Word-grid channel folding detected from final-round layout",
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
                    rationale="Word-grid folding with keyless inverse rotation alignment",
                )
            )

    feistel_derived_verified = False
    if (
        spec.final_round.feistel_like
        and detected_word_grid is not None
        and detected_word_grid[0] == 2
    ):
        rows, width = detected_word_grid
        derived_expr = _verify_feistel_derived(cipher_module, artifact, width)
        if derived_expr is not None:
            feistel_derived_verified = True
            candidates.append(
                RepresentationSpec(
                    name="R3_derived",
                    kind="R3_derived",
                    block_bits=spec.block_bits,
                    channels=3 * rows + 1,
                    length=width,
                    word_grid=detected_word_grid,
                    derived_channel_expr=derived_expr,
                    derived_key_invariant=True,
                    rationale="Key-invariant Feistel branch difference verified across keys",
                )
            )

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

    eligible: list[tuple[tuple[float, float, float, int], RepresentationSpec]] = []
    for candidate in scored_candidates:
        cov = candidate.cov_score
        if cov is None:
            continue
        triple = (cov.cov_k1, cov.cov_k3, -cov.mean_distance)
        if triple > baseline_triple:
            key = (
                cov.cov_k1,
                cov.cov_k3,
                -cov.mean_distance,
                _KIND_PRIORITY[candidate.kind],
            )
            eligible.append((key, candidate))

    if eligible:
        selected = max(eligible, key=lambda item: item[0])[1].name
    else:
        selected = baseline.name

    return TopologyDiagnosis(
        block_bits=spec.block_bits,
        coupling_pairs=[(int(first), int(second)) for first, second in coupling_pairs],
        detected_word_grid=detected_word_grid,
        detected_word_rotations=detected_word_rotations,
        detected_permutation=detected_permutation,
        feistel_derived_verified=feistel_derived_verified,
        candidates=scored_candidates,
        selected_representation=selected,
    )
