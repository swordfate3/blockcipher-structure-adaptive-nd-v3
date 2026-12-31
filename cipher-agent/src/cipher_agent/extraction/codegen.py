from __future__ import annotations

from typing import Any

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict

from cipher_agent.extraction.pdf_reader import IngestedDocument
from cipher_agent.extraction.prompts import (
    MAX_REPAIR_SOURCE_CHARS,
    MAX_SOURCE_CHARS,
    build_extraction_messages,
    build_repair_messages,
)
from cipher_agent.extraction.sandbox import verify_cipher_code
from cipher_agent.extraction.tools import (
    kats_match_spec_lengths,
    strip_markdown_code_fences,
)
from cipher_agent.llm.client import GuardedLLMClient
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    KatVector,
    SandboxVerificationReport,
    VerifiedCipherArtifact,
)
from cipher_agent.storage.run_store import (
    RunStore,
    RuntimeSecretLeakError,
    assert_no_runtime_secrets,
)


class GeneratedCipherBundle(BaseModel):
    """Structured LLM output: extracted spec plus generated Python module."""

    model_config = ConfigDict(extra="forbid")

    spec: CipherSpecIR
    python_source: str
    extraction_notes: str = ""


class CipherExtractionError(RuntimeError):
    """Raised when extraction and all bounded repair attempts fail verification."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int = 0,
        last_report: SandboxVerificationReport | None = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_report = last_report


def _normalize_spec(
    spec: CipherSpecIR,
    doc: IngestedDocument,
    *,
    external_kats: list[KatVector] | None,
    pinned_kats: list[KatVector] | None,
) -> CipherSpecIR:
    update: dict[str, Any] = {
        "source_path": doc.source_path,
        "source_sha256": doc.source_sha256,
    }
    if external_kats:
        update["kat_vectors"] = list(external_kats)
    elif pinned_kats is not None:
        update["kat_vectors"] = list(pinned_kats)
    return spec.model_copy(update=update)


def _sanitize_notes(notes: str) -> str:
    if not notes:
        return ""
    try:
        assert_no_runtime_secrets(notes)
    except RuntimeSecretLeakError:
        return "[redacted: extraction notes contained a forbidden runtime secret token]"
    return notes[:1000]


def extract_and_verify_cipher(
    doc: IngestedDocument,
    llm: GuardedLLMClient,
    store: RunStore,
    *,
    max_repairs: int = 3,
    external_kats: list[KatVector] | None = None,
) -> VerifiedCipherArtifact:
    """Extract cipher spec/code from a document and verify it with bounded repairs.

    On the first failed verification the exact sandbox diagnostics (AST
    violations, protocol/roundtrip failures, bit-level KAT differences,
    timeouts) are fed back to the LLM for at most ``max_repairs`` repair rounds.
    Once verified, the module and artifact JSON are written to the store's
    current attempt directory and an event is appended to the trace log.
    """

    if max_repairs < 0:
        raise ValueError("max_repairs must be non-negative")
    if store.current_attempt is None:
        store.start_attempt()

    external = list(external_kats) if external_kats else None
    source_char_limit = llm.config.effective_source_chars(MAX_SOURCE_CHARS)
    repair_char_limit = llm.config.effective_repair_source_chars(MAX_REPAIR_SOURCE_CHARS)
    store.append_event(
        {
            "event": "cipher_extraction_started",
            "source_path": doc.source_path,
            "source_kind": doc.source_kind,
            "source_sha256": doc.source_sha256,
            "max_repairs": max_repairs,
            "external_kat_count": len(external) if external else 0,
            "llm_model": llm.config.model,
            "llm_thinking_level": llm.config.thinking_level,
            "llm_reasoning_effort": llm.config.resolved_reasoning_effort(),
            "llm_context_window": llm.config.context_window,
            "llm_max_tokens": llm.config.max_tokens,
            "source_char_limit": source_char_limit,
        }
    )

    pinned_kats: list[KatVector] | None = None
    previous_bundle: GeneratedCipherBundle | None = None
    last_report: SandboxVerificationReport | None = None
    last_errors: list[str] = []
    total_attempts = max_repairs + 1

    for attempt in range(total_attempts):
        messages: list[BaseMessage]
        if previous_bundle is None:
            messages = build_extraction_messages(
                doc,
                external_kats=external,
                max_source_chars=source_char_limit,
            )
        else:
            if last_report is None:
                raise RuntimeError("missing verification report for repair attempt")
            messages = build_repair_messages(
                doc,
                previous_source=previous_bundle.python_source,
                previous_spec=previous_bundle.spec,
                verification=last_report,
                attempt=attempt,
                external_kats=external,
                max_source_chars=source_char_limit,
                max_repair_source_chars=repair_char_limit,
            )

        bundle = llm.invoke_structured(messages, GeneratedCipherBundle)
        clean_source = strip_markdown_code_fences(bundle.python_source)
        spec = _normalize_spec(
            bundle.spec,
            doc,
            external_kats=external,
            pinned_kats=pinned_kats,
        )
        if (
            pinned_kats is None
            and not external
            and spec.kat_vectors
            and kats_match_spec_lengths(spec)
        ):
            pinned_kats = list(spec.kat_vectors)

        report = verify_cipher_code(clean_source, spec)
        last_report = report
        last_errors = list(report.errors)

        store.append_event(
            {
                "event": "cipher_verification_attempt",
                "attempt": attempt,
                "passed": report.passed,
                "ast_safe": report.ast_safe,
                "roundtrip_ok": report.roundtrip_ok,
                "kat_status": report.kat_status,
                "avalanche_ok": report.avalanche_ok,
                "code_sha256": report.code_sha256,
                "error_count": len(report.errors),
                "errors": report.errors[:8],
            }
        )

        if report.passed:
            source_path, _ = store.write_text_atomic(
                "verified_cipher.py", clean_source
            )
            artifact = VerifiedCipherArtifact(
                spec=spec,
                module_path=str(source_path.resolve()),
                code_sha256=report.code_sha256,
                verification=report,
            )
            store.write_json_atomic("verified_cipher.json", artifact.model_dump())
            store.append_event(
                {
                    "event": "cipher_verified",
                    "attempt": attempt,
                    "repairs_used": attempt,
                    "code_sha256": report.code_sha256,
                    "module_path": artifact.module_path,
                    "kat_status": report.kat_status,
                    "cipher_name": spec.name,
                    "family": spec.family,
                    "block_bits": spec.block_bits,
                    "key_bits": spec.key_bits,
                    "total_rounds": spec.total_rounds,
                    "kat_count": len(spec.kat_vectors),
                    "extraction_notes": _sanitize_notes(bundle.extraction_notes),
                }
            )
            return artifact

        previous_bundle = bundle.model_copy(update={"spec": spec})

    summary = "; ".join(last_errors[:5]) if last_errors else "unknown verification failure"
    store.append_event(
        {
            "event": "cipher_extraction_failed",
            "attempts": total_attempts,
            "last_errors": last_errors[:8],
            "last_kat_status": last_report.kat_status if last_report else "FAIL",
        }
    )
    raise CipherExtractionError(
        f"cipher extraction failed after {total_attempts} attempt(s): {summary}",
        attempts=total_attempts,
        last_report=last_report,
    )
