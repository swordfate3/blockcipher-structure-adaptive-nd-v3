"""LangGraph workflow nodes for the neuro-symbolic cipher analysis agent.

Nodes are pure orchestration wrappers around the deterministic tool subsystems.
Heavy modules (document extraction, topology tracing, PyTorch experiment
runners, Matplotlib reporting) are imported lazily inside each node so graph
construction and the CLI ``check`` path never import PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.types import interrupt

from cipher_agent.execution.backend import ExecutionBackend
from cipher_agent.execution.budget import BudgetMeter, BudgetStoppedError
from cipher_agent.llm.client import (
    BudgetExceededError,
    GuardedLLMClient,
    LLMInvocationError,
)
from cipher_agent.schemas.cipher_spec import KatVector, VerifiedCipherArtifact
from cipher_agent.schemas.experiment import (
    BudgetPolicy,
    Innovation1Result,
    Innovation2Result,
)
from cipher_agent.schemas.representation import RepresentationSpec, TopologyDiagnosis
from cipher_agent.schemas.state import AnalysisState
from cipher_agent.storage.run_store import RunStore, assert_no_runtime_secrets

_TERMINAL_STATUSES = frozenset(
    {"FAILED_EXTRACTION", "REJECTED_BY_USER", "STOPPED_BUDGET"}
)


@dataclass
class WorkflowContext:
    """Dependency bundle injected into every LangGraph node."""

    llm: GuardedLLMClient
    store: RunStore
    backend: ExecutionBackend
    budget: BudgetPolicy
    meter: BudgetMeter
    auto_approve: bool = False


@contextmanager
def _no_bytecode() -> Iterator[None]:
    """Prevent Python from writing __pycache__ into immutable attempt dirs."""

    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = previous


def _guard_update(update: dict[str, Any]) -> dict[str, Any]:
    assert_no_runtime_secrets(update)
    return update


def _append_event(
    state: AnalysisState,
    ctx: WorkflowContext,
    event: dict[str, Any],
) -> list[dict[str, Any]]:
    assert_no_runtime_secrets(event)
    ctx.store.append_event(event)
    return [*list(state.get("events") or []), event]


def _parse_approval_decision(decision: object) -> tuple[bool, bool]:
    if isinstance(decision, dict):
        approved = bool(decision.get("approved", False))
        approve_all = bool(decision.get("approve_all", False))
        return approved, approve_all
    return bool(decision), False


def ingest_input(state: AnalysisState, ctx: WorkflowContext) -> dict[str, Any]:
    """Read the input paper/source file and record SHA-256 plus a text digest."""

    from cipher_agent.extraction.pdf_reader import read_source_document

    raw_path = state.get("input_path")
    if not raw_path:
        event: dict[str, Any] = {
            "event": "input_ingest_failed",
            "node": "ingest_input",
            "error": "missing input_path in state",
        }
        events = _append_event(state, ctx, event)
        return _guard_update(
            {
                "status": "FAILED_EXTRACTION",
                "error": "missing input_path in state",
                "events": events,
            }
        )

    input_path = Path(str(raw_path))
    try:
        doc = read_source_document(input_path)
    except (OSError, ValueError) as exc:
        error_text = str(exc)[:1000]
        event = {
            "event": "input_ingest_failed",
            "node": "ingest_input",
            "input_path": str(input_path),
            "error": error_text,
        }
        events = _append_event(state, ctx, event)
        return _guard_update(
            {
                "status": "FAILED_EXTRACTION",
                "error": error_text,
                "events": events,
            }
        )

    event = {
        "event": "input_ingested",
        "node": "ingest_input",
        "run_id": state.get("run_id", ""),
        "input_path": str(input_path),
        "input_kind": doc.source_kind,
        "input_sha256": doc.source_sha256,
        "page_count": doc.page_count,
        "ocr_used": doc.ocr_used,
        "text_chars": len(doc.text),
        "text_sha256": hashlib.sha256(doc.text.encode("utf-8")).hexdigest(),
    }
    events = _append_event(state, ctx, event)
    return _guard_update(
        {
            "input_path": str(input_path),
            "input_kind": doc.source_kind,
            "input_sha256": doc.source_sha256,
            "status": "RUNNING",
            "events": events,
        }
    )


def extract_and_verify(state: AnalysisState, ctx: WorkflowContext) -> dict[str, Any]:
    """Reuse a verified cipher artifact or run bounded LLM extraction + sandbox."""

    from cipher_agent.extraction.codegen import (
        CipherExtractionError,
        extract_and_verify_cipher,
    )
    from cipher_agent.extraction.pdf_reader import read_source_document
    from cipher_agent.extraction.pi_extractor import (
        extract_and_verify_cipher_via_pi,
        probe_pi_extractor_runtime,
    )

    if ctx.store.has_completed_step("verified_cipher.json"):
        payload = ctx.store.load_step_json("verified_cipher.json")
        if payload is not None:
            artifact = VerifiedCipherArtifact.model_validate(payload)
            event: dict[str, Any] = {
                "event": "cipher_artifact_reused",
                "node": "extract_and_verify",
                "run_id": state.get("run_id", ""),
                "cipher_name": artifact.spec.name,
                "code_sha256": artifact.code_sha256,
                "kat_status": artifact.verification.kat_status,
                "llm_call_count": state.get("llm_call_count", 0),
            }
            events = _append_event(state, ctx, event)
            return _guard_update(
                {
                    "verified_cipher": payload,
                    "cipher_spec": artifact.spec.model_dump(mode="json"),
                    "verification_report": artifact.verification.model_dump(mode="json"),
                    "events": events,
                }
            )

    raw_path = state.get("input_path")
    if not raw_path:
        event = {
            "event": "cipher_extraction_failed_node",
            "node": "extract_and_verify",
            "error": "missing input_path in state",
        }
        events = _append_event(state, ctx, event)
        return _guard_update(
            {
                "status": "FAILED_EXTRACTION",
                "error": "missing input_path in state",
                "events": events,
            }
        )

    doc = read_source_document(Path(str(raw_path)))
    external_raw = state.get("kat_vectors") or []
    external_kats: list[KatVector] = []
    for item in external_raw:
        external_kats.append(KatVector.model_validate(item))

    calls_before = ctx.llm.call_count
    events_path = ctx.store.events_path
    events_before = 0
    if events_path.is_file():
        with events_path.open("r", encoding="utf-8") as fh:
            events_before = sum(1 for _ in fh)
    backend_pref = ctx.budget.extractor_backend
    use_pi_sdk = False
    if not ctx.llm.has_injected_backend:
        if backend_pref == "pi_sdk":
            use_pi_sdk = True
        elif backend_pref == "auto":
            probe = probe_pi_extractor_runtime()
            if probe.ready:
                use_pi_sdk = True
            else:
                _append_event(
                    state,
                    ctx,
                    {
                        "event": "extractor_backend_fallback",
                        "node": "extract_and_verify",
                        "requested": "auto",
                        "selected": "langchain",
                        "reason": (probe.reason or "Pi SDK runtime unavailable")[:300],
                    },
                )

    try:
        if use_pi_sdk:
            artifact = extract_and_verify_cipher_via_pi(
                doc,
                ctx.llm,
                ctx.store,
                max_repairs=ctx.budget.max_kat_repair_attempts,
                max_tool_calls=ctx.budget.max_extractor_tool_calls,
                external_kats=external_kats or None,
            )
        else:
            artifact = extract_and_verify_cipher(
                doc,
                ctx.llm,
                ctx.store,
                max_repairs=ctx.budget.max_kat_repair_attempts,
                external_kats=external_kats or None,
            )
    except (CipherExtractionError, LLMInvocationError, BudgetExceededError) as exc:
        if isinstance(exc, CipherExtractionError):
            attempts = int(exc.attempts)
        else:
            attempts = max(0, ctx.llm.call_count - calls_before)
        repairs = max(0, attempts - 1)
        error_text = str(exc)[:1000]
        event = {
            "event": "cipher_extraction_failed_node",
            "node": "extract_and_verify",
            "run_id": state.get("run_id", ""),
            "attempts": attempts,
            "repairs": repairs,
            "error": error_text,
            "llm_call_count": ctx.llm.call_count,
        }
        events = _append_event(state, ctx, event)
        return _guard_update(
            {
                "status": "FAILED_EXTRACTION",
                "error": error_text,
                "extraction_repair_count": repairs,
                "llm_call_count": ctx.llm.call_count,
                "events": events,
            }
        )

    payload = artifact.model_dump(mode="json")
    calls_used = max(0, ctx.llm.call_count - calls_before)
    verify_attempts = 0
    if events_path.is_file():
        with events_path.open("r", encoding="utf-8") as fh:
            new_lines = fh.readlines()[events_before:]
        for raw_line in new_lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed_ev = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(parsed_ev, dict)
                and parsed_ev.get("event") == "cipher_verification_attempt"
            ):
                verify_attempts += 1
    if verify_attempts == 0:
        verify_attempts = max(1, calls_used)
    repairs_used = max(0, verify_attempts - 1)
    event = {
        "event": "cipher_verified_node",
        "node": "extract_and_verify",
        "run_id": state.get("run_id", ""),
        "cipher_name": artifact.spec.name,
        "code_sha256": artifact.code_sha256,
        "kat_status": artifact.verification.kat_status,
        "verify_attempts": verify_attempts,
        "repairs_used": repairs_used,
        "llm_call_count": ctx.llm.call_count,
    }
    events = _append_event(state, ctx, event)
    return _guard_update(
        {
            "verified_cipher": payload,
            "cipher_spec": artifact.spec.model_dump(mode="json"),
            "verification_report": artifact.verification.model_dump(mode="json"),
            "extraction_repair_count": repairs_used,
            "llm_call_count": ctx.llm.call_count,
            "status": "RUNNING",
            "events": events,
        }
    )


def approval_extraction(state: AnalysisState, ctx: WorkflowContext) -> dict[str, Any]:
    """Optional LangGraph interrupt gate after extraction/verification."""

    verification = state.get("verification_report") or {}
    kat_status = str(verification.get("kat_status", "UNVERIFIED_NO_KAT"))
    auto = bool(ctx.auto_approve or state.get("auto_approve", False))
    requires_approval = (
        ctx.budget.require_human_approval or kat_status == "UNVERIFIED_NO_KAT"
    ) and not auto

    if not requires_approval:
        event: dict[str, Any] = {
            "event": "approval_extraction_not_required",
            "node": "approval_extraction",
            "run_id": state.get("run_id", ""),
            "kat_status": kat_status,
        }
        events = _append_event(state, ctx, event)
        return _guard_update({"approved": True, "events": events})

    cipher_spec = state.get("cipher_spec") or {}
    request_payload: dict[str, Any] = {
        "gate": "approval_extraction",
        "run_id": state.get("run_id", ""),
        "cipher_name": cipher_spec.get("name"),
        "kat_status": kat_status,
        "require_human_approval": ctx.budget.require_human_approval,
        "verification": verification,
        "message": (
            "Human approval required to continue after cipher extraction and "
            "sandbox verification."
        ),
    }
    assert_no_runtime_secrets(request_payload)
    decision: Any = interrupt(request_payload)
    approved, approve_all = _parse_approval_decision(decision)

    if not approved:
        event = {
            "event": "approval_extraction_rejected",
            "node": "approval_extraction",
            "run_id": state.get("run_id", ""),
            "kat_status": kat_status,
        }
        events = _append_event(state, ctx, event)
        return _guard_update(
            {
                "approved": False,
                "status": "REJECTED_BY_USER",
                "events": events,
            }
        )

    event = {
        "event": "approval_extraction_granted",
        "node": "approval_extraction",
        "run_id": state.get("run_id", ""),
        "kat_status": kat_status,
        "approval_scope": "all_gates" if approve_all else "current_gate",
    }
    events = _append_event(state, ctx, event)
    update: dict[str, Any] = {"approved": True, "events": events}
    if approve_all:
        update["auto_approve"] = True
    return _guard_update(update)


def diagnose_topology(state: AnalysisState, ctx: WorkflowContext) -> dict[str, Any]:
    """Reuse or deterministically trace final-round topology and plan candidates."""

    from cipher_agent.topology.planner import diagnose_and_plan_representations

    if ctx.store.has_completed_step("topology_diagnosis.json"):
        payload = ctx.store.load_step_json("topology_diagnosis.json")
        if payload is not None:
            diagnosis = TopologyDiagnosis.model_validate(payload)
            event: dict[str, Any] = {
                "event": "topology_diagnosis_reused",
                "node": "diagnose_topology",
                "run_id": state.get("run_id", ""),
                "selected_representation": diagnosis.selected_representation,
                "candidate_count": len(diagnosis.candidates),
            }
            events = _append_event(state, ctx, event)
            return _guard_update({"topology_diagnosis": payload, "events": events})

    verified_raw = state.get("verified_cipher")
    if verified_raw is None:
        raise RuntimeError("missing verified_cipher for topology diagnosis")
    artifact = VerifiedCipherArtifact.model_validate(verified_raw)
    target_rounds = state.get("rounds_override")
    with _no_bytecode():
        diagnosis = diagnose_and_plan_representations(
            artifact, target_rounds=target_rounds
        )
    payload = diagnosis.model_dump(mode="json")
    if ctx.store.current_attempt is None:
        ctx.store.start_attempt()
    ctx.store.write_json_atomic("topology_diagnosis.json", payload)

    word_grid = (
        list(diagnosis.detected_word_grid)
        if diagnosis.detected_word_grid is not None
        else None
    )
    event = {
        "event": "topology_diagnosed",
        "node": "diagnose_topology",
        "run_id": state.get("run_id", ""),
        "selected_representation": diagnosis.selected_representation,
        "stage1_representation": diagnosis.stage1_representation,
        "stage2_representation": diagnosis.stage2_representation,
        "stop_boundary": diagnosis.stop_boundary,
        "final_round_update_density": diagnosis.final_round_update_density,
        "candidate_count": len(diagnosis.candidates),
        "coupling_pair_count": len(diagnosis.coupling_pairs),
        "detected_word_grid": word_grid,
        "feistel_derived_verified": diagnosis.feistel_derived_verified,
    }
    events = _append_event(state, ctx, event)
    return _guard_update({"topology_diagnosis": payload, "events": events})


def approval_training(state: AnalysisState, ctx: WorkflowContext) -> dict[str, Any]:
    """Optional LangGraph interrupt gate before Innovation 1/2 training."""

    auto = bool(ctx.auto_approve or state.get("auto_approve", False))
    if not (ctx.budget.require_human_approval and not auto):
        event: dict[str, Any] = {
            "event": "approval_training_not_required",
            "node": "approval_training",
            "run_id": state.get("run_id", ""),
        }
        events = _append_event(state, ctx, event)
        return _guard_update({"approved": True, "events": events})

    budget_payload = ctx.budget.model_dump(mode="json")
    request_payload: dict[str, Any] = {
        "gate": "approval_training",
        "run_id": state.get("run_id", ""),
        "message": (
            "Human approval required before Innovation 1/2 training under the "
            "configured BudgetPolicy."
        ),
        "budget": budget_payload,
    }
    assert_no_runtime_secrets(request_payload)
    decision: Any = interrupt(request_payload)
    approved, approve_all = _parse_approval_decision(decision)

    if not approved:
        event = {
            "event": "approval_training_rejected",
            "node": "approval_training",
            "run_id": state.get("run_id", ""),
        }
        events = _append_event(state, ctx, event)
        return _guard_update(
            {
                "approved": False,
                "status": "REJECTED_BY_USER",
                "events": events,
            }
        )

    event = {
        "event": "approval_training_granted",
        "node": "approval_training",
        "run_id": state.get("run_id", ""),
        "execution_mode": ctx.budget.execution_mode,
        "device": ctx.budget.device,
        "approval_scope": "all_gates" if approve_all else "current_gate",
    }
    events = _append_event(state, ctx, event)
    update: dict[str, Any] = {"approved": True, "events": events}
    if approve_all:
        update["auto_approve"] = True
    return _guard_update(update)


def run_innovation1(state: AnalysisState, ctx: WorkflowContext) -> dict[str, Any]:
    """Reuse or execute the Innovation 1 representation comparison experiment."""

    if ctx.budget.analysis_scope == "innovation2":
        event_skip: dict[str, Any] = {
            "event": "innovation1_skipped",
            "node": "run_innovation1",
            "run_id": state.get("run_id", ""),
            "reason": "analysis_scope=innovation2",
        }
        events = _append_event(state, ctx, event_skip)
        return _guard_update({"events": events})

    if ctx.store.has_completed_step("innovation1_result.json"):
        payload = ctx.store.load_step_json("innovation1_result.json")
        if payload is not None:
            result = Innovation1Result.model_validate(payload)
            event: dict[str, Any] = {
                "event": "innovation1_reused",
                "node": "run_innovation1",
                "run_id": state.get("run_id", ""),
                "cipher_name": result.cipher_name,
                "rounds": result.rounds,
                "selected_representation": result.selected_representation,
                "arm_count": len(result.arms),
            }
            events = _append_event(state, ctx, event)
            return _guard_update(
                {
                    "innovation1_result": payload,
                    "input_diff_hex": result.input_diff_hex,
                    "events": events,
                }
            )

    try:
        ctx.meter.check_or_raise("innovation1")
        verified_raw = state.get("verified_cipher")
        diagnosis_raw = state.get("topology_diagnosis")
        if verified_raw is None or diagnosis_raw is None:
            raise RuntimeError(
                "missing verified_cipher or topology_diagnosis for Innovation 1"
            )
        artifact = VerifiedCipherArtifact.model_validate(verified_raw)
        diagnosis = TopologyDiagnosis.model_validate(diagnosis_raw)
        with _no_bytecode():
            result = ctx.backend.run_innovation1(
                artifact,
                diagnosis,
                ctx.budget,
                ctx.store,
                rounds=state.get("rounds_override"),
                input_diff_hex=state.get("input_diff_hex"),
            )
        payload = result.model_dump(mode="json")
        if not ctx.store.has_completed_step("innovation1_result.json"):
            if ctx.store.current_attempt is None:
                ctx.store.start_attempt()
            ctx.store.write_json_atomic("innovation1_result.json", payload)
        ctx.meter.mark_completed("innovation1")
    except BudgetStoppedError as exc:
        event = {
            "event": "budget_stopped",
            "node": "run_innovation1",
            "run_id": state.get("run_id", ""),
            "stage": "innovation1",
            "reason": exc.reason,
        }
        events = _append_event(state, ctx, event)
        return _guard_update(
            {
                "status": "STOPPED_BUDGET",
                "error": exc.reason,
                "events": events,
            }
        )

    event = {
        "event": "innovation1_completed",
        "node": "run_innovation1",
        "run_id": state.get("run_id", ""),
        "cipher_name": result.cipher_name,
        "rounds": result.rounds,
        "input_diff_hex": result.input_diff_hex,
        "selected_representation": result.selected_representation,
        "arm_count": len(result.arms),
        "baseline_vs_best_delta_acc": result.baseline_vs_best_delta_acc,
        "status": result.status,
    }
    events = _append_event(state, ctx, event)
    return _guard_update(
        {
            "innovation1_result": payload,
            "input_diff_hex": result.input_diff_hex,
            "events": events,
        }
    )


def _select_best_representation(
    diagnosis: TopologyDiagnosis, state: AnalysisState
) -> RepresentationSpec:
    wanted_names: list[str] = [diagnosis.selected_representation]
    i1_raw = state.get("innovation1_result")
    if i1_raw is not None:
        wanted_names.append(
            Innovation1Result.model_validate(i1_raw).selected_representation
        )
    for name in wanted_names:
        for candidate in diagnosis.candidates:
            if candidate.name == name:
                return candidate
    for candidate in diagnosis.candidates:
        if candidate.kind == "R0+":
            return candidate
    return RepresentationSpec(
        name="R0+",
        kind="R0+",
        block_bits=diagnosis.block_bits,
        channels=3,
        length=diagnosis.block_bits,
        rationale="Fallback R0+ baseline representation.",
    )


def run_innovation2(state: AnalysisState, ctx: WorkflowContext) -> dict[str, Any]:
    """Reuse or execute the Innovation 2 frontier scan, peeling and fusion."""

    if ctx.budget.analysis_scope == "innovation1":
        event_skip: dict[str, Any] = {
            "event": "innovation2_skipped",
            "node": "run_innovation2",
            "run_id": state.get("run_id", ""),
            "reason": "analysis_scope=innovation1",
        }
        events = _append_event(state, ctx, event_skip)
        return _guard_update({"events": events})

    if ctx.store.has_completed_step("innovation2_result.json"):
        payload = ctx.store.load_step_json("innovation2_result.json")
        if payload is not None:
            result = Innovation2Result.model_validate(payload)
            event: dict[str, Any] = {
                "event": "innovation2_reused",
                "node": "run_innovation2",
                "run_id": state.get("run_id", ""),
                "cipher_name": result.cipher_name,
                "near_random_round": result.near_random_round,
                "selected_peel_rounds": result.selected_peel_rounds,
                "arm_count": len(result.arms),
            }
            events = _append_event(state, ctx, event)
            return _guard_update(
                {
                    "innovation2_result": payload,
                    "input_diff_hex": result.input_diff_hex,
                    "events": events,
                }
            )

    try:
        ctx.meter.check_or_raise("innovation2")
        verified_raw = state.get("verified_cipher")
        diagnosis_raw = state.get("topology_diagnosis")
        if verified_raw is None or diagnosis_raw is None:
            raise RuntimeError(
                "missing verified_cipher or topology_diagnosis for Innovation 2"
            )
        artifact = VerifiedCipherArtifact.model_validate(verified_raw)
        diagnosis = TopologyDiagnosis.model_validate(diagnosis_raw)
        input_diff = state.get("input_diff_hex")
        if input_diff is None:
            i1_raw = state.get("innovation1_result")
            if i1_raw is not None:
                input_diff = Innovation1Result.model_validate(i1_raw).input_diff_hex
        if input_diff is None:
            input_diff = artifact.spec.recommended_input_diff_hex
        best_rep = _select_best_representation(diagnosis, state)
        if input_diff is None:
            import torch

            from cipher_agent.innovation1.data import load_cipher_module_from_path
            from cipher_agent.innovation1.diff_search import (
                select_best_input_diff_two_stage,
            )

            probe_rep = best_rep
            if probe_rep.kind == "R3_derived":
                fallback_rep = next(
                    (
                        c
                        for c in diagnosis.candidates
                        if c.name == diagnosis.stage1_representation
                        and c.kind != "R3_derived"
                    ),
                    None,
                ) or next(
                    (c for c in diagnosis.candidates if c.kind == "R0+"),
                    best_rep,
                )
                probe_rep = fallback_rep
            diff_device = (
                torch.device(ctx.budget.device)
                if ctx.budget.device == "cpu" or torch.cuda.is_available()
                else torch.device("cpu")
            )
            with _no_bytecode():
                cipher_module = load_cipher_module_from_path(Path(artifact.module_path))
                diff_report = select_best_input_diff_two_stage(
                    cipher_module,
                    artifact.spec,
                    probe_rep,
                    ctx.budget,
                    target_rounds=state.get("rounds_override"),
                    device=diff_device,
                    top_k=3,
                )
            input_diff = diff_report.selected_diff_hex
            if ctx.store.current_attempt is None:
                ctx.store.start_attempt()
            if not ctx.store.has_completed_step("diff_search.json"):
                ctx.store.write_json_atomic(
                    "diff_search.json", diff_report.model_dump(mode="json")
                )
            _append_event(
                state,
                ctx,
                {
                    "event": "input_diff_selected",
                    "node": "run_innovation2",
                    "method": diff_report.method,
                    "selected_diff_hex": input_diff,
                    "probe_round": diff_report.probe_round,
                    "neural_eval_round": diff_report.neural_eval_round,
                    "candidates_evaluated": diff_report.total_candidates_evaluated,
                },
            )
        with _no_bytecode():
            result = ctx.backend.run_innovation2(
                artifact,
                diagnosis,
                best_rep,
                input_diff,
                ctx.budget,
                ctx.store,
                forced_round=None,
            )
        payload = result.model_dump(mode="json")
        if not ctx.store.has_completed_step("innovation2_result.json"):
            if ctx.store.current_attempt is None:
                ctx.store.start_attempt()
            ctx.store.write_json_atomic("innovation2_result.json", payload)
        ctx.meter.mark_completed("innovation2")
    except BudgetStoppedError as exc:
        event = {
            "event": "budget_stopped",
            "node": "run_innovation2",
            "run_id": state.get("run_id", ""),
            "stage": "innovation2",
            "reason": exc.reason,
        }
        events = _append_event(state, ctx, event)
        return _guard_update(
            {
                "status": "STOPPED_BUDGET",
                "error": exc.reason,
                "events": events,
            }
        )

    event = {
        "event": "innovation2_completed",
        "node": "run_innovation2",
        "run_id": state.get("run_id", ""),
        "cipher_name": result.cipher_name,
        "near_random_round": result.near_random_round,
        "selected_peel_rounds": result.selected_peel_rounds,
        "selected_peeler_kind": result.selected_peeler_kind,
        "arm_count": len(result.arms),
        "status": result.status,
    }
    events = _append_event(state, ctx, event)
    return _guard_update(
        {
            "innovation2_result": payload,
            "input_diff_hex": input_diff,
            "events": events,
        }
    )


def render_charts_and_report(
    state: AnalysisState, ctx: WorkflowContext
) -> dict[str, Any]:
    """Render read-only charts and evidence-bound report from saved artifacts."""

    from cipher_agent.reporting.report import render_report

    if ctx.store.current_attempt is None:
        ctx.store.start_attempt()
    attempt_dir = ctx.store.current_attempt
    if attempt_dir is None:
        raise RuntimeError("failed to create run attempt directory for report")
    out_dir = attempt_dir / "report"
    artifacts = render_report(ctx.store.run_dir, out_dir, llm_summary=None)

    prior_status = str(state.get("status", "RUNNING"))
    if prior_status in _TERMINAL_STATUSES:
        final_status = prior_status
    else:
        final_status = "SUCCEEDED"

    chart_count = sum(
        1
        for path in (
            artifacts.charts.innovation1_png,
            artifacts.charts.innovation1_svg,
            artifacts.charts.innovation2_frontier_png,
            artifacts.charts.innovation2_frontier_svg,
            artifacts.charts.innovation2_dynamics_png,
            artifacts.charts.innovation2_dynamics_svg,
        )
        if path is not None
    )
    event: dict[str, Any] = {
        "event": "report_rendered",
        "node": "render_charts_and_report",
        "run_id": state.get("run_id", ""),
        "markdown_path": artifacts.markdown_path,
        "html_path": artifacts.html_path,
        "chart_count": chart_count,
        "status": final_status,
    }
    events = _append_event(state, ctx, event)
    return _guard_update(
        {
            "report_artifacts": artifacts.model_dump(mode="json"),
            "status": final_status,
            "events": events,
        }
    )
