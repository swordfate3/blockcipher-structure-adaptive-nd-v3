from __future__ import annotations

from typing import Any, TypedDict


class AnalysisState(TypedDict, total=False):
    """Public LangGraph workflow state.

    This state only carries public metadata, serialized Pydantic models and
    aggregate metrics. Runtime synthetic keys, raw plaintext/ciphertext panels
    and per-sample labels must never be stored here.
    """

    run_id: str
    input_path: str
    input_kind: str
    input_sha256: str
    budget: dict[str, Any]
    input_diff_hex: str | None
    rounds_override: int | None
    kat_vectors: list[dict[str, Any]]
    auto_approve: bool
    cipher_spec: dict[str, Any] | None
    verification_report: dict[str, Any] | None
    verified_cipher: dict[str, Any] | None
    extraction_repair_count: int
    topology_diagnosis: dict[str, Any] | None
    innovation1_result: dict[str, Any] | None
    innovation2_result: dict[str, Any] | None
    report_artifacts: dict[str, Any] | None
    llm_call_count: int
    approved: bool
    status: str
    error: str | None
    events: list[dict[str, Any]]
