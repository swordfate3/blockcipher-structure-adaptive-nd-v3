"""Pi Agent SDK extraction runner bridged via stdin/stdout NDJSON."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from cipher_agent.extraction.codegen import CipherExtractionError
from cipher_agent.extraction.pdf_reader import IngestedDocument
from cipher_agent.extraction.sandbox import verify_cipher_code
from cipher_agent.extraction.tools import (
    DocumentToolbox,
    can_render_pdf_images,
    serialize_external_kats,
)
from cipher_agent.llm.client import GuardedLLMClient, LLMInvocationError
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    KatVector,
    VerifiedCipherArtifact,
)
from cipher_agent.storage.run_store import (
    RunStore,
    RuntimeSecretLeakError,
    assert_no_runtime_secrets,
)

MIN_NODE_VERSION: tuple[int, int, int] = (22, 19, 0)
_NODE_VER_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_SENSITIVE_KEY_NAMES: frozenset[str] = frozenset(
    {
        "type",
        "api_key",
        "authorization",
        "token",
        "password",
        "secret",
        "x-api-key",
    }
)
_URL_USERINFO_RE = re.compile(r"(://)([^/\s:@]+):([^/\s@]+)@")
_BEARER_RE = re.compile(r"\bBearer\s+\S+", re.IGNORECASE)
_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")


def _is_local_or_private_llm_endpoint(base_url: str, model_name: str = "") -> bool:
    """Strictly detect loopback/private/link-local/unspecified URL hosts via ipaddress.

    ``model_name`` is accepted for call-site compatibility but host classification
    is purely URL-based so public domains like ``10.evil.com`` are never treated as
    local endpoints.
    """
    raw = (base_url or "").strip()
    if not raw:
        return False
    if "://" not in raw:
        raw = f"http://{raw}"
    try:
        host = (urlparse(raw).hostname or "").strip().rstrip(".").lower()
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    candidates: tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, ...] = (ip,)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        candidates = (ip, ip.ipv4_mapped)
    return any(
        candidate.is_loopback
        or candidate.is_private
        or candidate.is_link_local
        or candidate.is_unspecified
        for candidate in candidates
    )


def _resolve_effective_thinking_level(
    configured_level: str | None,
    *,
    base_url: str,
    model_name: str,
) -> tuple[str | None, bool]:
    """Default local/private endpoints to low effort when thinking_level is unset."""
    if configured_level is not None:
        return configured_level, False
    if _is_local_or_private_llm_endpoint(base_url, model_name):
        return "low", True
    return None, False


def _resolve_effective_supports_vision(
    *,
    model_name: str,
    context_window: int | None,
    base_url: str,
) -> bool:
    """Disable image tool messages by default on local/private OpenAI-compatible servers.

    Local inference engines may reject ``image_url`` content blocks with HTTP 400,
    which permanently poisons the conversation history. Host-side rendering is
    therefore opt-in only for trusted remote multimodal providers.
    """
    if _is_local_or_private_llm_endpoint(base_url, model_name):
        return False
    return _model_likely_supports_vision(model_name, context_window)


@dataclass(frozen=True)
class PiExtractorStatus:
    """Read-only availability probe for the local Pi SDK extraction worker."""

    ready: bool
    node_path: str | None
    node_version: str | None
    worker_entry: str | None
    sdk_installed: bool
    pdf_image_render_available: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "node_path": self.node_path,
            "node_version": self.node_version,
            "worker_entry": self.worker_entry,
            "sdk_installed": self.sdk_installed,
            "pdf_image_render_available": self.pdf_image_render_available,
            "reason": self.reason,
        }


def default_package_root() -> Path:
    """Locate the cipher-agent project root containing ``pi-extractor/``."""
    return Path(__file__).resolve().parents[3]


def _parse_node_version(raw: str) -> tuple[int, int, int] | None:
    match = _NODE_VER_RE.search(raw.strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _probe_node_binary(candidate: Path) -> tuple[str, tuple[int, int, int]] | None:
    if not candidate.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(candidate), "-v"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    parsed = _parse_node_version(proc.stdout or proc.stderr)
    if parsed is None:
        return None
    return f"{parsed[0]}.{parsed[1]}.{parsed[2]}", parsed


def _candidate_node_paths(package_root: Path) -> list[Path]:
    candidates: list[Path] = []
    override = os.environ.get("CIPHER_AGENT_NODE", "").strip()
    if override:
        candidates.append(Path(override))
    tools_node = package_root / ".tools" / "node"
    candidates.extend(
        [
            tools_node / "bin" / "node",
            tools_node / "node.exe",
            tools_node / "node",
        ]
    )
    sys_node = shutil.which("node")
    if sys_node:
        candidates.append(Path(sys_node))
    deduped: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            deduped.append(path)
    return deduped


def probe_pi_extractor_runtime(
    package_root: Path | None = None,
) -> PiExtractorStatus:
    """Check whether Node >= 22.19 and the built Pi SDK worker are available."""
    root = package_root.resolve() if package_root is not None else default_package_root()
    worker_dir = root / "pi-extractor"
    worker_entry = worker_dir / "dist" / "index.js"
    sdk_pkg = (
        worker_dir
        / "node_modules"
        / "@earendil-works"
        / "pi-coding-agent"
        / "package.json"
    )
    pdf_img_ok = can_render_pdf_images("pdf")

    selected_node: str | None = None
    selected_ver: str | None = None
    too_old_ver: str | None = None

    for candidate in _candidate_node_paths(root):
        probed = _probe_node_binary(candidate)
        if probed is None:
            continue
        ver_str, ver_tuple = probed
        if ver_tuple >= MIN_NODE_VERSION:
            selected_node = str(candidate)
            selected_ver = ver_str
            break
        if too_old_ver is None:
            too_old_ver = ver_str

    worker_ok = worker_entry.is_file()
    sdk_ok = sdk_pkg.is_file()

    if selected_node is None:
        if too_old_ver is not None:
            reason = (
                f"Node.js {too_old_ver} is below required >= "
                f"{MIN_NODE_VERSION[0]}.{MIN_NODE_VERSION[1]}.{MIN_NODE_VERSION[2]}"
            )
        else:
            reason = "Node.js >= 22.19.0 not found (run start-web.sh / start-web.ps1 to install)"
        return PiExtractorStatus(
            ready=False,
            node_path=None,
            node_version=too_old_ver,
            worker_entry=str(worker_entry) if worker_ok else None,
            sdk_installed=sdk_ok,
            pdf_image_render_available=pdf_img_ok,
            reason=reason,
        )

    if not worker_ok:
        return PiExtractorStatus(
            ready=False,
            node_path=selected_node,
            node_version=selected_ver,
            worker_entry=None,
            sdk_installed=sdk_ok,
            pdf_image_render_available=pdf_img_ok,
            reason=f"pi-extractor entry not built: {worker_entry}",
        )

    if not sdk_ok:
        return PiExtractorStatus(
            ready=False,
            node_path=selected_node,
            node_version=selected_ver,
            worker_entry=str(worker_entry),
            sdk_installed=False,
            pdf_image_render_available=pdf_img_ok,
            reason=(
                "pi-extractor dependencies not installed "
                "(run npm ci --omit=dev in pi-extractor/)"
            ),
        )

    return PiExtractorStatus(
        ready=True,
        node_path=selected_node,
        node_version=selected_ver,
        worker_entry=str(worker_entry),
        sdk_installed=True,
        pdf_image_render_available=pdf_img_ok,
        reason=None,
    )


def _build_node_subprocess_env() -> dict[str, str]:
    """Build a minimal environment for the Pi SDK worker without leaking secrets."""
    keep = (
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "NODE_EXTRA_CA_CERTS",
    )
    env: dict[str, str] = {}
    for key in keep:
        val = os.environ.get(key)
        if val:
            env[key] = val
    env["NODE_NO_WARNINGS"] = "1"
    return env


def _redact_text(text: str, secret: str | None, *, max_len: int = 1000) -> str:
    """Redact secrets/credentials first, then truncate to ``max_len`` characters."""
    out = text or ""
    if secret:
        out = out.replace(secret, "[REDACTED]")
    out = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", out)
    out = _BEARER_RE.sub("Bearer [REDACTED]", out)
    out = _SK_TOKEN_RE.sub("[REDACTED]", out)
    try:
        assert_no_runtime_secrets(out)
    except RuntimeSecretLeakError:
        return "[redacted error detail]"
    return out[:max_len]


def _sanitize_diag_value(
    val: Any,
    *,
    secret: str | None,
    depth: int = 0,
) -> Any:
    """Recursively redact/bound a diagnostic event value."""
    if isinstance(val, str):
        return _redact_text(val, secret, max_len=500)
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    if isinstance(val, list):
        if depth >= 2:
            return [
                _redact_text(str(item), secret, max_len=120)
                for item in val[:20]
            ]
        return [
            _sanitize_diag_value(item, secret=secret, depth=depth + 1)
            for item in val[:20]
        ]
    if isinstance(val, dict):
        nested: dict[str, Any] = {}
        for key, item in list(val.items())[:30]:
            raw_key = str(key)
            if raw_key.lower() in _SENSITIVE_KEY_NAMES:
                continue
            key_str = _redact_text(raw_key, secret, max_len=60)
            if depth >= 2:
                nested[key_str] = _redact_text(str(item), secret, max_len=120)
            else:
                nested[key_str] = _sanitize_diag_value(
                    item, secret=secret, depth=depth + 1
                )
        return nested
    return None


def _sanitize_event_payload(
    raw: dict[str, Any],
    *,
    secret: str | None,
) -> dict[str, Any]:
    """Remove secret tokens and oversized strings before appending to trace log."""
    cleaned: dict[str, Any] = {}
    for key, val in raw.items():
        raw_key = str(key)
        if raw_key.lower() in _SENSITIVE_KEY_NAMES:
            continue
        cleaned[_redact_text(raw_key, secret, max_len=60)] = _sanitize_diag_value(
            val, secret=secret
        )
    return cleaned


_VISION_MODEL_HINTS: tuple[str, ...] = (
    "gpt-4o",
    "gpt-4.1",
    "gpt-5",
    "o1",
    "o3",
    "o4",
    "claude",
    "gemini",
    "deepseek-flash",
    "vl",
    "vision",
    "llava",
    "pixtral",
    "glm-4v",
    "glm-4.5v",
    "kimi",
    "minimax",
    "qwen-vl",
    "qwen2-vl",
    "qwen2.5-vl",
    "qwen3-vl",
)
_TEXT_ONLY_MODEL_HINTS: tuple[str, ...] = (
    "deepseek-chat",
    "deepseek-reasoner",
    "deepseek-coder",
    "deepseek-r1",
    "qwen2.5-coder",
    "qwen2.5:",
    "qwen2.5-",
    "qwen3:",
    "qwen3-",
    "llama3",
    "llama-3",
    "codellama",
    "mistral",
    "mixtral",
    "phi-",
    "phi3",
    "phi4",
    "gemma2",
    "starcoder",
    "yi-",
    "coder",
)


def _model_likely_supports_vision(
    model_name: str,
    context_window: int | None,
) -> bool:
    """Conservatively disable PDF image rendering for text-only / small-context models."""
    low = model_name.strip().lower()
    if any(hint in low for hint in _VISION_MODEL_HINTS):
        return True
    if context_window is not None and context_window <= 32_768:
        return False
    if any(hint in low for hint in _TEXT_ONLY_MODEL_HINTS):
        return False
    return True


def extract_and_verify_cipher_via_pi(
    doc: IngestedDocument,
    llm: GuardedLLMClient,
    store: RunStore,
    *,
    max_repairs: int = 3,
    max_tool_calls: int = 16,
    external_kats: Sequence[KatVector] | None = None,
    package_root: Path | None = None,
) -> VerifiedCipherArtifact:
    """Extract and verify a block cipher using the Pi Agent SDK worker."""
    if max_repairs < 0:
        raise ValueError("max_repairs must be non-negative")
    if max_tool_calls < 1:
        raise ValueError("max_tool_calls must be positive")
    if store.current_attempt is None:
        store.start_attempt()

    status = probe_pi_extractor_runtime(package_root=package_root)
    if not status.ready or not status.node_path or not status.worker_entry:
        raise LLMInvocationError(
            f"Pi SDK extractor is not ready: {status.reason or 'unknown error'}"
        )

    api_key = llm.config.api_key
    if not api_key:
        raise LLMInvocationError(
            "No LLM API key configured for Pi SDK extractor "
            "(set CIPHER_AGENT_API_KEY or configure in web UI)"
        )

    base_url = (llm.config.base_url or _DEFAULT_OPENAI_BASE_URL).strip()
    external = list(external_kats) if external_kats else None
    toolbox = DocumentToolbox(
        doc=doc,
        store=store,
        external_kats=external,
        context_window=llm.config.context_window,
    )

    max_verify_attempts = max(5, max_repairs + 2)
    local_endpoint = _is_local_or_private_llm_endpoint(base_url, llm.config.model)
    configured_thinking_level = llm.config.thinking_level
    effective_thinking_level, thinking_default_applied = (
        _resolve_effective_thinking_level(
            configured_thinking_level,
            base_url=base_url,
            model_name=llm.config.model,
        )
    )
    supports_vision = _resolve_effective_supports_vision(
        model_name=llm.config.model,
        context_window=llm.config.context_window,
        base_url=base_url,
    )
    effective_timeout = max(60.0, min(1800.0, float(llm.config.timeout_sec) * 2.5))
    doc_meta = toolbox.build_document_meta()
    if not supports_vision:
        doc_meta["can_render_images"] = False

    store.append_event(
        {
            "event": "cipher_extraction_started",
            "extractor": "pi_sdk",
            "node_version": status.node_version,
            "source_path": doc.source_path,
            "source_kind": doc.source_kind,
            "source_sha256": doc.source_sha256,
            "max_repairs": max_repairs,
            "max_tool_calls": max_tool_calls,
            "external_kat_count": len(external) if external else 0,
            "can_render_images": bool(doc_meta["can_render_images"]),
            "llm_model": llm.config.model,
            "llm_api_type": llm.config.api_type,
            "llm_thinking_level": configured_thinking_level,
            "llm_thinking_level_effective": effective_thinking_level,
            "llm_thinking_level_default_applied": thinking_default_applied,
            "local_endpoint": local_endpoint,
            "supports_vision": supports_vision,
            "llm_context_window": llm.config.context_window,
            "llm_max_tokens": llm.config.max_tokens,
        }
    )

    start_payload: dict[str, Any] = {
        "type": "start",
        "document": doc_meta,
        "external_kats": serialize_external_kats(external),
        "llm": {
            "base_url": base_url,
            "api_key": api_key,
            "model": llm.config.model,
            "api_type": llm.config.api_type,
            "thinking_level": effective_thinking_level,
            "context_window": llm.config.context_window,
            "max_tokens": llm.config.max_tokens,
            "temperature": llm.config.temperature,
            "supports_vision": supports_vision,
        },
        "limits": {
            "max_tool_calls": int(max_tool_calls),
            "max_verify_attempts": int(max_verify_attempts),
            "timeout_sec": effective_timeout,
        },
    }

    started_at = time.monotonic()
    proc = subprocess.Popen(
        [status.node_path, status.worker_entry],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_build_node_subprocess_env(),
        cwd=str(Path(status.worker_entry).resolve().parents[1]),
        bufsize=1,
    )

    done_payload: dict[str, Any] | None = None
    worker_error: str | None = None
    turns_observed = 0

    try:
        assert proc.stdin is not None
        assert proc.stdout is not None
        proc.stdin.write(json.dumps(start_payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()

        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue

            msg_type = msg.get("type")
            if msg_type == "tool_request":
                req_id = str(msg.get("id", ""))
                tool_name = str(msg.get("tool", ""))
                raw_args = msg.get("args")
                args = raw_args if isinstance(raw_args, dict) else {}
                result = toolbox.dispatch(tool_name, args)
                reply: dict[str, Any] = {
                    "type": "tool_response",
                    "id": req_id,
                    "ok": bool(result.get("ok", False)),
                    "content": result.get("content", []),
                    "details": result.get("details", {}),
                }
                if result.get("error"):
                    reply["error"] = str(result["error"])
                try:
                    proc.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                except BrokenPipeError:
                    break
            elif msg_type == "event":
                kind = str(msg.get("kind", "progress"))
                if kind == "turn_start":
                    turns_observed += 1
                sanitized = _sanitize_event_payload(msg, secret=api_key)
                store.append_event(
                    {
                        "event": "pi_extraction_event",
                        **sanitized,
                    }
                )
            elif msg_type == "done":
                done_payload = msg
                break
            elif msg_type == "error":
                worker_error = _redact_text(
                    str(msg.get("message", "unknown Pi worker error")),
                    api_key,
                )
                break

        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass

    elapsed_sec = max(0.0, time.monotonic() - started_at)
    raw_stats = done_payload.get("stats") if isinstance(done_payload, dict) else None
    stats_obj: dict[str, Any] = raw_stats if isinstance(raw_stats, dict) else {}
    reported_turns = int(stats_obj.get("turns", turns_observed) or turns_observed or 1)
    llm.record_external_usage(calls=max(1, reported_turns), latency_sec=elapsed_sec)

    stderr_tail = ""
    if proc.stderr is not None:
        try:
            stderr_tail = _redact_text(proc.stderr.read().strip(), api_key, max_len=500)
        except OSError:
            stderr_tail = ""

    # Independent host-side re-verification: never trust worker output blindly.
    candidate = toolbox.verified
    if candidate is None and isinstance(done_payload, dict):
        sub = done_payload.get("submission")
        if isinstance(sub, dict):
            spec_raw = sub.get("spec")
            py_src = sub.get("python_source")
            if isinstance(spec_raw, dict) and isinstance(py_src, str):
                parsed_spec = CipherSpecIR.model_validate(spec_raw).model_copy(
                    update={
                        "source_path": doc.source_path,
                        "source_sha256": doc.source_sha256,
                        **(
                            {"kat_vectors": list(external)}
                            if external
                            else {}
                        ),
                    }
                )
                recheck = verify_cipher_code(py_src, parsed_spec)
                if recheck.passed:
                    from cipher_agent.extraction.tools import VerifiedCandidate

                    candidate = VerifiedCandidate(
                        spec=parsed_spec,
                        python_source=py_src,
                        extraction_notes=str(sub.get("extraction_notes", ""))[:1000],
                        report=recheck,
                    )

    if candidate is None:
        detail = worker_error or (
            "; ".join(toolbox.last_report.errors[:5])
            if toolbox.last_report and toolbox.last_report.errors
            else (stderr_tail or f"Pi worker exited with code {proc.returncode}")
        )
        attempts = max(0, toolbox.verify_attempts)
        store.append_event(
            {
                "event": "cipher_extraction_failed",
                "extractor": "pi_sdk",
                "attempts": attempts,
                "repairs_used": max(0, attempts - 1),
                "last_errors": (
                    list(toolbox.last_report.errors[:8])
                    if toolbox.last_report
                    else [detail[:400]]
                ),
                "last_kat_status": (
                    toolbox.last_report.kat_status if toolbox.last_report else "FAIL"
                ),
            }
        )
        raise CipherExtractionError(
            f"Pi SDK cipher extraction failed: {detail}",
            attempts=attempts,
            last_report=toolbox.last_report,
        )

    # Final independent host-side verification before writing immutable artifacts.
    final_report = verify_cipher_code(candidate.python_source, candidate.spec)
    if not final_report.passed:
        summary = "; ".join(final_report.errors[:5]) or "independent re-verification failed"
        raise CipherExtractionError(
            f"Pi SDK candidate failed host re-verification: {summary}",
            attempts=max(0, toolbox.verify_attempts),
            last_report=final_report,
        )

    source_path, _ = store.write_text_atomic("verified_cipher.py", candidate.python_source)
    artifact = VerifiedCipherArtifact(
        spec=candidate.spec,
        module_path=str(source_path.resolve()),
        code_sha256=final_report.code_sha256,
        verification=final_report,
    )
    store.write_json_atomic("verified_cipher.json", artifact.model_dump())
    store.append_event(
        {
            "event": "cipher_verified",
            "extractor": "pi_sdk",
            "attempt": max(0, toolbox.verify_attempts - 1),
            "repairs_used": max(0, toolbox.verify_attempts - 1),
            "turns": reported_turns,
            "tool_calls": int(stats_obj.get("tool_calls", 0) or 0),
            "elapsed_sec": round(elapsed_sec, 3),
            "code_sha256": final_report.code_sha256,
            "module_path": artifact.module_path,
            "kat_status": final_report.kat_status,
            "cipher_name": candidate.spec.name,
            "family": candidate.spec.family,
            "block_bits": candidate.spec.block_bits,
            "key_bits": candidate.spec.key_bits,
            "total_rounds": candidate.spec.total_rounds,
            "kat_count": len(candidate.spec.kat_vectors),
            "extraction_notes": candidate.extraction_notes,
        }
    )
    return artifact
