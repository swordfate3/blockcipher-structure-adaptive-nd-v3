"""FastAPI application for the local Cipher Agent analysis workbench."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile

from cipher_agent.llm.client import GuardedLLMClient, LLMConfig, LLMInvocationError
from cipher_agent.schemas.cipher_spec import KatVector, validate_hex_string
from cipher_agent.schemas.experiment import BudgetPolicy
from cipher_agent.web import reader
from cipher_agent.web.manager import (
    INPUT_SUFFIXES,
    KAT_SUFFIXES,
    JobConfigError,
    JobConflictError,
    JobLaunchError,
    JobManager,
    sanitize_upload_filename,
)
from cipher_agent.web.schemas import (
    CancelResponse,
    CheckResponse,
    CreateRunResponse,
    FetchedModelItem,
    HealthResponse,
    LLMModelsRequest,
    LLMModelsResponse,
    LLMTestRequest,
    LLMTestResponse,
    LogsResponse,
    PendingInterrupt,
    ReportResponse,
    ResumeRequest,
    ResumeResponse,
    RunDetail,
    RunSummary,
    WebLLMOptions,
)

MAX_INPUT_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_KAT_UPLOAD_BYTES = 5 * 1024 * 1024
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_GPU_CACHE_TTL_SEC = 45.0
_gpu_cache: tuple[float, bool, str | None] | None = None
_hw_cache: tuple[float, dict[str, Any]] | None = None
_pi_ext_cache: tuple[float, dict[str, Any]] | None = None
_TORCH_CUDA_RE = re.compile(r"""^cuda(?:\s*:\s*[^=]+)?\s*=\s*['"]([^'"]+)['"]""", re.MULTILINE)

PRESET_FILES: dict[str, str] = {
    "smoke": "budget-smoke.json",
    "screen": "budget-screen.json",
    "formal": "budget-formal.json",
}
CHECK_FIELDS = frozenset(
    {"input_file", "preset", "budget_json", "use_pi_ds_flash", "llm_config_json"}
)
RUN_FIELDS = frozenset(
    {
        "input_file",
        "kat_file",
        "run_id",
        "budget_json",
        "preset",
        "rounds",
        "input_diff",
        "auto_approve",
        "use_pi_ds_flash",
        "llm_config_json",
    }
)

_MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".html": "text/html; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".jsonl": "application/x-ndjson; charset=utf-8",
    ".py": "text/x-python; charset=utf-8",
}


def _detect_pi_extractor_summary() -> dict[str, Any]:
    global _pi_ext_cache
    now = time.monotonic()
    if _pi_ext_cache is not None and (now - _pi_ext_cache[0]) < _GPU_CACHE_TTL_SEC:
        return dict(_pi_ext_cache[1])
    from cipher_agent.extraction.pi_extractor import probe_pi_extractor_runtime

    status = probe_pi_extractor_runtime()
    summary: dict[str, Any] = {
        "ready": status.ready,
        "node_version": status.node_version,
        "reason": status.reason,
        "pdf_image_render_available": status.pdf_image_render_available,
    }
    _pi_ext_cache = (now, summary)
    return dict(summary)


def _extract_model_int(
    item: dict[str, Any], keys: tuple[str, ...], minimum: int
) -> int | None:
    for key in keys:
        val = item.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= minimum:
            return val
    return None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _default_presets(configs_dir: Path) -> dict[str, dict[str, Any]]:
    presets: dict[str, dict[str, Any]] = {}
    defaults: dict[str, dict[str, Any]] = {
        "smoke": {
            "execution_mode": "demo_fast",
            "device": "cpu",
            "include_mlp_control": False,
            "require_human_approval": False,
        },
        "screen": {
            "execution_mode": "screen",
            "device": "cuda",
            "require_human_approval": True,
        },
        "formal": {
            "execution_mode": "formal",
            "device": "cuda",
            "require_human_approval": True,
        },
    }
    for name, file_name in PRESET_FILES.items():
        path = configs_dir / file_name
        try:
            budget = BudgetPolicy.model_validate_json(path.read_text(encoding="utf-8"))
            presets[name] = budget.model_dump(mode="json")
        except (OSError, ValueError, ValidationError):
            budget = BudgetPolicy.model_validate(defaults[name])
            presets[name] = budget.model_dump(mode="json")
    return presets


def _parse_llm_options(raw: str | None) -> WebLLMOptions | None:
    if raw is None or not raw.strip():
        return None
    try:
        parsed: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"llm_config_json is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("llm_config_json must be a JSON object")
    try:
        return WebLLMOptions.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"invalid llm_config_json: {exc}") from exc


def _resolve_budget(
    presets: dict[str, dict[str, Any]],
    budget_json: str | None,
    preset: str | None,
) -> BudgetPolicy:
    if budget_json is not None and budget_json.strip():
        try:
            parsed: Any = json.loads(budget_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid budget_json: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("budget_json must be a JSON object")
        try:
            return BudgetPolicy.model_validate(parsed)
        except ValidationError as exc:
            raise ValueError(
                f"invalid BudgetPolicy: {exc.error_count()} validation error(s)"
            ) from exc
    preset_name = preset if preset is not None and preset != "" else "smoke"
    if preset_name not in presets:
        raise ValueError(f"unknown preset: {preset_name}")
    try:
        return BudgetPolicy.model_validate(presets[preset_name])
    except ValidationError as exc:
        raise ValueError(
            f"invalid preset budget: {exc.error_count()} validation error(s)"
        ) from exc


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        candidate = Path(program_files) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def _detect_cpu() -> tuple[int, str | None]:
    cores = max(1, int(os.cpu_count() or 1))
    cpu_name: str | None = None
    if os.name != "nt":
        try:
            for line in Path("/proc/cpuinfo").read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    candidate = line.split(":", 1)[1].strip()
                    if candidate:
                        cpu_name = candidate
                        break
        except OSError:
            pass
    if not cpu_name:
        proc = platform.processor().strip()
        if proc:
            cpu_name = proc
    if not cpu_name:
        env_proc = os.environ.get("PROCESSOR_IDENTIFIER", "").strip()
        if env_proc:
            cpu_name = env_proc
    if not cpu_name:
        machine = platform.machine().strip()
        if machine:
            cpu_name = machine
    return cores, cpu_name


def _detect_torch_runtime() -> tuple[bool, str | None]:
    """Check whether PyTorch is installed and built with CUDA without importing torch."""
    spec = importlib.util.find_spec("torch")
    if spec is None:
        return False, None
    origin = spec.origin
    if not origin:
        return True, None
    version_file = Path(origin).resolve().parent / "version.py"
    try:
        content = version_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return True, None
    match = _TORCH_CUDA_RE.search(content)
    if match:
        cuda_ver = match.group(1).strip()
        if cuda_ver:
            return True, cuda_ver
    return True, None


def _detect_gpu_hardware() -> tuple[bool, str | None, int | None]:
    nvidia_smi = _find_nvidia_smi()
    if nvidia_smi is None:
        return False, None, None
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False, None, None
    if proc.returncode != 0:
        return False, None, None
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        name = parts[0] if parts and parts[0] else None
        mem_mib: int | None = None
        if len(parts) >= 2:
            try:
                mem_mib = int(float(parts[1]))
            except ValueError:
                mem_mib = None
        if name:
            return True, name, mem_mib
    return False, None, None


def _detect_hardware_summary() -> dict[str, Any]:
    global _hw_cache, _gpu_cache
    now = time.monotonic()
    if _hw_cache is not None and (now - _hw_cache[0]) < _GPU_CACHE_TTL_SEC:
        return dict(_hw_cache[1])
    cpu_count, cpu_name = _detect_cpu()
    gpu_hw, gpu_name, gpu_mem_mib = _detect_gpu_hardware()
    torch_installed, torch_cuda_ver = _detect_torch_runtime()
    cuda_available = bool(gpu_hw and torch_installed and torch_cuda_ver is not None)
    summary: dict[str, Any] = {
        "cpu_count": cpu_count,
        "cpu_name": cpu_name,
        "gpu_hardware_detected": gpu_hw,
        "gpu_name": gpu_name,
        "gpu_memory_mib": gpu_mem_mib,
        "torch_installed": torch_installed,
        "torch_cuda_version": torch_cuda_ver,
        "cuda_available": cuda_available,
        "recommended_device": "cuda:0" if cuda_available else "cpu",
    }
    _hw_cache = (now, summary)
    _gpu_cache = (now, gpu_hw, gpu_name)
    return dict(summary)


def _detect_gpu() -> tuple[bool, str | None]:
    global _gpu_cache
    now = time.monotonic()
    if _gpu_cache is not None and (now - _gpu_cache[0]) < _GPU_CACHE_TTL_SEC:
        return _gpu_cache[1], _gpu_cache[2]
    gpu_hw, gpu_name, _ = _detect_gpu_hardware()
    _gpu_cache = (now, gpu_hw, gpu_name)
    return gpu_hw, gpu_name


def _read_new_events(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            if offset > size:
                offset = 0
            handle.seek(offset)
            data = handle.read()
    except OSError:
        return [], offset
    if not data:
        return [], offset
    last_newline = data.rfind(b"\n")
    if last_newline == -1:
        return [], offset
    complete = data[: last_newline + 1]
    new_offset = offset + len(complete)
    events: list[dict[str, Any]] = []
    for raw_line in complete.splitlines():
        if not raw_line.strip():
            continue
        try:
            parsed: Any = json.loads(raw_line.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            events.append(cast(dict[str, Any], parsed))
    return events, new_offset


def _is_absent_optional(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    if isinstance(value, StarletteUploadFile):
        return not value.filename
    return False


async def _read_upload(
    value: Any,
    field_name: str,
    *,
    max_bytes: int | None = None,
) -> tuple[str, bytes]:
    if not isinstance(value, StarletteUploadFile):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be a multipart file upload",
        )
    filename = value.filename
    if not isinstance(filename, str) or not filename:
        raise HTTPException(status_code=400, detail=f"{field_name} filename is missing")
    limit = MAX_INPUT_UPLOAD_BYTES if max_bytes is None else max_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await value.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            limit_mb = max(0.01, limit / (1024 * 1024))
            raise HTTPException(
                status_code=413,
                detail=f"{field_name} exceeds maximum allowed size ({limit_mb:.2f} MB)",
            )
        chunks.append(chunk)
    return filename, b"".join(chunks)


def _as_optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, StarletteUploadFile):
        raise HTTPException(
            status_code=400, detail=f"{field_name} must be a text field"
        )
    if isinstance(value, str):
        return value if value != "" else None
    raise HTTPException(status_code=400, detail=f"{field_name} must be a text field")


def _as_bool(value: Any, field_name: str) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, StarletteUploadFile):
        raise HTTPException(
            status_code=400, detail=f"{field_name} must be a boolean"
        )
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"", "0", "false", "no", "off"}:
            return False
    raise HTTPException(status_code=400, detail=f"{field_name} must be a boolean")


def create_app(
    runs_root: Path,
    *,
    configs_dir: Path | None = None,
    static_dir: Path | None = None,
    staging_dir: Path | None = None,
    pi_models_path: Path | None = None,
    runner_cmd_factory: Callable[..., list[str]] | None = None,
) -> FastAPI:
    """Create the local FastAPI workbench application for ``runs_root``."""
    resolved_runs_root = Path(runs_root).expanduser().resolve()
    resolved_configs_dir = (
        Path(configs_dir).expanduser().resolve()
        if configs_dir is not None
        else Path(__file__).resolve().parents[3] / "configs"
    )
    resolved_static_dir = (
        Path(static_dir).expanduser().resolve()
        if static_dir is not None
        else Path(__file__).resolve().parent / "static"
    )
    manager = JobManager(
        resolved_runs_root,
        staging_dir=staging_dir,
        pi_models_path=pi_models_path,
        runner_cmd_factory=runner_cmd_factory,
    )
    presets = _default_presets(resolved_configs_dir)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            manager.shutdown()

    app = FastAPI(
        title="Cipher Agent Local Workbench",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.job_manager = manager
    app.state.runs_root = resolved_runs_root
    app.state.configs_dir = resolved_configs_dir
    app.state.static_dir = resolved_static_dir

    def _error(status_code: int, detail: str) -> HTTPException:
        return HTTPException(status_code=status_code, detail=manager.redact(detail))

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(
        _request: Request, exc: HTTPException
    ) -> JSONResponse:
        detail = manager.redact_obj(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": detail},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_errors: list[dict[str, Any]] = []
        for item in exc.errors():
            safe_errors.append(
                {
                    "loc": [str(part) for part in item.get("loc", ())],
                    "msg": manager.redact(str(item.get("msg", ""))),
                    "type": str(item.get("type", "")),
                }
            )
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(
        _request: Request, _exc: Exception
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500, content={"detail": "internal server error"}
        )

    async def _parse_multipart(request: Request, allowed: frozenset[str]) -> dict[str, Any]:
        content_type = request.headers.get("content-type", "").lower()
        if "multipart/form-data" not in content_type:
            raise _error(400, "Content-Type must be multipart/form-data")
        try:
            form = await request.form()
        except Exception as exc:  # noqa: BLE001
            raise _error(400, f"invalid multipart form: {exc}") from exc
        keys = set(form.keys())
        unknown = sorted(keys - allowed)
        if unknown:
            raise _error(400, f"unexpected form field(s): {', '.join(unknown)}")
        return {key: form.get(key) for key in keys}

    def _run_dir_or_http(run_id: str) -> Path:
        try:
            return reader.safe_run_dir(resolved_runs_root, run_id)
        except reader.InvalidRunIdError as exc:
            raise _error(400, str(exc)) from exc
        except reader.RunNotFoundError as exc:
            raise _error(404, str(exc)) from exc

    # ------------------------------------------------------------------
    # Read-only status endpoints
    # ------------------------------------------------------------------
    @app.get("/api/v1/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        active = manager.active_job()
        env_key = os.environ.get("CIPHER_AGENT_API_KEY")
        env_llm_configured = bool(env_key)
        pi_ok, pi_base_url = manager.pi_ds_flash_status()
        pi_models = manager.list_pi_models()
        env_cfg = LLMConfig.from_env()
        if env_key:
            llm_configured = True
            llm_model = env_cfg.model
            llm_base_url = env_cfg.base_url
        elif pi_ok:
            llm_configured = True
            llm_model = "deepseek-flash"
            llm_base_url = pi_base_url
        else:
            llm_configured = False
            llm_model = env_cfg.model
            llm_base_url = None
        hw = _detect_hardware_summary()
        pi_ext = _detect_pi_extractor_summary()
        return HealthResponse(
            ok=True,
            runs_root=str(resolved_runs_root),
            llm_configured=llm_configured,
            env_llm_configured=env_llm_configured,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            llm_defaults=env_cfg.public_summary(),
            pi_ds_flash_configured=pi_ok or bool(pi_models),
            pi_models=pi_models,
            pi_extractor_ready=bool(pi_ext["ready"]),
            pi_extractor_node_version=pi_ext["node_version"],
            pi_extractor_reason=pi_ext["reason"],
            pdf_image_render_available=bool(pi_ext["pdf_image_render_available"]),
            cpu_count=int(hw["cpu_count"]),
            cpu_name=hw["cpu_name"],
            gpu_hardware_detected=bool(hw["gpu_hardware_detected"]),
            gpu_memory_mib=hw["gpu_memory_mib"],
            torch_installed=bool(hw["torch_installed"]),
            torch_cuda_version=hw["torch_cuda_version"],
            recommended_device=str(hw["recommended_device"]),
            cuda_available=bool(hw["cuda_available"]),
            gpu_name=hw["gpu_name"],
            active_run_id=active.run_id if active is not None else None,
            presets=presets,
        )

    @app.get("/api/v1/presets")
    def get_presets() -> dict[str, dict[str, Any]]:
        redacted = manager.redact_obj(presets)
        if isinstance(redacted, dict):
            return cast(dict[str, dict[str, Any]], redacted)
        return {}

    @app.get("/api/v1/runs")
    def get_runs() -> list[dict[str, Any]]:
        active = manager.active_job()
        active_run_id = active.run_id if active is not None else None
        summaries: list[RunSummary] = reader.list_runs(
            resolved_runs_root, active_run_id=active_run_id
        )
        redacted = manager.redact_obj(
            [summary.model_dump(mode="json") for summary in summaries]
        )
        if isinstance(redacted, list):
            return cast(list[dict[str, Any]], redacted)
        return []

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str, attempt: str | None = None) -> dict[str, Any]:
        _run_dir_or_http(run_id)
        active = manager.is_run_active(run_id)
        try:
            detail: RunDetail = reader.get_run_detail(
                resolved_runs_root,
                run_id,
                attempt=attempt,
                active_process=active,
            )
        except reader.InvalidRunIdError as exc:
            raise _error(400, str(exc)) from exc
        except reader.InvalidAttemptError as exc:
            raise _error(400, str(exc)) from exc
        except reader.AttemptNotFoundError as exc:
            raise _error(404, str(exc)) from exc
        except reader.RunNotFoundError as exc:
            raise _error(404, str(exc)) from exc
        redacted = manager.redact_obj(detail.model_dump(mode="json"))
        if isinstance(redacted, dict):
            return cast(dict[str, Any], redacted)
        return {}

    @app.get("/api/v1/runs/{run_id}/events")
    def get_run_events(run_id: str) -> list[dict[str, Any]]:
        run_dir = _run_dir_or_http(run_id)
        events = reader.read_events(run_dir)
        redacted = manager.redact_obj(events)
        if isinstance(redacted, list):
            return cast(list[dict[str, Any]], redacted)
        return []

    @app.get("/api/v1/runs/{run_id}/logs", response_model=LogsResponse)
    def get_run_logs(run_id: str, tail: int = 200) -> LogsResponse:
        try:
            reader.validate_run_id(run_id)
        except reader.InvalidRunIdError as exc:
            raise _error(400, str(exc)) from exc
        active, lines, truncated = manager.get_run_logs(run_id, tail=tail)
        if not active and not lines and not (resolved_runs_root / run_id).is_dir():
            raise _error(404, f"run not found: {run_id}")
        safe_lines = [manager.redact(line) for line in lines]
        return LogsResponse(
            run_id=run_id,
            active=active,
            lines=safe_lines,
            truncated=truncated,
        )

    @app.post("/api/v1/runs/{run_id}/cancel", response_model=CancelResponse)
    def post_cancel_run(run_id: str) -> CancelResponse:
        try:
            reader.validate_run_id(run_id)
        except reader.InvalidRunIdError as exc:
            raise _error(400, str(exc)) from exc
        cancelled, pid, message = manager.cancel_run(run_id)
        if not cancelled:
            raise _error(409, message)
        return CancelResponse(
            ok=True,
            run_id=run_id,
            cancelled=True,
            pid=pid,
            message=message,
        )

    @app.get("/api/v1/runs/{run_id}/stream")
    async def stream_run(
        run_id: str,
        once: bool = False,
        timeout: float = 300.0,
    ) -> StreamingResponse:
        run_dir = _run_dir_or_http(run_id)
        clamped_timeout = max(0.0, min(float(timeout), 3600.0))

        def _sse(event_name: str, payload: Any) -> str:
            safe_payload = manager.redact_obj(payload)
            data = json.dumps(
                safe_payload, ensure_ascii=False, separators=(",", ":")
            )
            return f"event: {event_name}\ndata: {data}\n\n"

        async def _event_stream() -> AsyncIterator[str]:
            events_path = run_dir / "state_trace.jsonl"
            offset = 0
            started = time.monotonic()
            last_status_sig: tuple[Any, ...] | None = None
            last_heartbeat = started
            heartbeat_interval = 10.0
            while True:
                active = manager.is_run_active(run_id)
                status, pending = reader.get_run_state(
                    run_dir, run_id, active_process=active
                )
                new_events, offset = _read_new_events(events_path, offset)
                yielded_events = False
                for event in new_events:
                    yield _sse("event", event)
                    yielded_events = True
                pending_payload: dict[str, Any] | None = (
                    pending.model_dump(mode="json")
                    if isinstance(pending, PendingInterrupt)
                    else None
                )
                signature = (
                    status,
                    pending.gate if pending is not None else None,
                    active,
                )
                if yielded_events or signature != last_status_sig:
                    yield _sse(
                        "status",
                        {
                            "run_id": run_id,
                            "status": status,
                            "interrupted": pending is not None,
                            "pending_interrupt": pending_payload,
                            "active_process": active,
                            "timestamp": _utc_now(),
                        },
                    )
                    last_status_sig = signature
                if once:
                    yield _sse("heartbeat", {"timestamp": _utc_now()})
                    break
                terminal = status in reader.TERMINAL_STATUSES
                if not active and (terminal or pending is not None):
                    break
                now = time.monotonic()
                if now - started >= clamped_timeout:
                    yield _sse("heartbeat", {"timestamp": _utc_now()})
                    break
                if now - last_heartbeat >= heartbeat_interval:
                    yield _sse("heartbeat", {"timestamp": _utc_now()})
                    last_heartbeat = now
                if not new_events:
                    remaining = clamped_timeout - (time.monotonic() - started)
                    if remaining <= 0:
                        continue
                    await asyncio.sleep(min(0.15, remaining))

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # LLM connectivity probe & upstream /models discovery (zero disk writes)
    # ------------------------------------------------------------------
    @app.post("/api/v1/llm/models", response_model=LLMModelsResponse)
    async def post_fetch_llm_models(body: LLMModelsRequest) -> LLMModelsResponse:
        from urllib.parse import urlparse

        import httpx

        base_url = body.base_url
        api_key = body.api_key
        if body.use_env_fallback:
            if not base_url:
                base_url = (os.environ.get("CIPHER_AGENT_BASE_URL") or "").strip() or None
            if not api_key:
                api_key = (os.environ.get("CIPHER_AGENT_API_KEY") or "").strip() or None
        if api_key:
            manager._remember_secret(api_key)
        if not base_url:
            raise _error(400, "请先填写接口地址 Base URL（或配置 CIPHER_AGENT_BASE_URL）")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise _error(400, "base_url must be a valid http:// or https:// URL")
        host = parsed.netloc
        trimmed = base_url.rstrip("/")
        models_url = trimmed if trimmed.endswith("/models") else f"{trimmed}/models"
        headers: dict[str, str] = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        started = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=body.timeout_sec) as client:
                response = await client.get(models_url, headers=headers)
            elapsed_ms = int((time.monotonic() - started) * 1000)
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = int((time.monotonic() - started) * 1000)
            return LLMModelsResponse(
                ok=False,
                base_url_host=host,
                latency_ms=elapsed_ms,
                error=manager.redact(f"{type(exc).__name__}: {exc}"),
            )

        if response.status_code >= 400:
            snippet = " ".join(response.text.split())[:200]
            detail = f"HTTP {response.status_code}"
            if snippet:
                detail = f"{detail}: {snippet}"
            return LLMModelsResponse(
                ok=False,
                base_url_host=host,
                latency_ms=elapsed_ms,
                error=manager.redact(detail),
            )

        try:
            payload: Any = response.json()
        except ValueError as exc:
            return LLMModelsResponse(
                ok=False,
                base_url_host=host,
                latency_ms=elapsed_ms,
                error=manager.redact(f"接口返回的不是有效 JSON：{exc}"),
            )

        raw_items: list[Any]
        if isinstance(payload, list):
            raw_items = payload
        elif isinstance(payload, dict):
            candidate = payload.get("data")
            if not isinstance(candidate, list):
                candidate = payload.get("models")
            raw_items = candidate if isinstance(candidate, list) else []
        else:
            raw_items = []

        seen: set[str] = set()
        models: list[FetchedModelItem] = []
        for entry in raw_items:
            if isinstance(entry, str):
                model_id = entry.strip()
                if model_id and model_id not in seen:
                    seen.add(model_id)
                    models.append(FetchedModelItem(id=model_id))
                continue
            if not isinstance(entry, dict):
                continue
            raw_id = entry.get("id") or entry.get("model") or entry.get("name")
            if not isinstance(raw_id, str) or not raw_id.strip():
                continue
            model_id = raw_id.strip()
            if model_id in seen:
                continue
            seen.add(model_id)
            display_raw = entry.get("display_name") or entry.get("name")
            display_name = (
                display_raw.strip()
                if isinstance(display_raw, str)
                and display_raw.strip()
                and display_raw.strip() != model_id
                else None
            )
            owned_raw = entry.get("owned_by")
            owned_by = (
                owned_raw.strip()
                if isinstance(owned_raw, str) and owned_raw.strip()
                else None
            )
            ctx = _extract_model_int(
                entry,
                ("context_window", "contextWindow", "context_length", "max_context_length"),
                4096,
            )
            max_tok = _extract_model_int(
                entry,
                ("max_tokens", "maxTokens", "max_output_tokens", "max_completion_tokens"),
                256,
            )
            models.append(
                FetchedModelItem(
                    id=model_id,
                    display_name=display_name,
                    owned_by=owned_by,
                    context_window=ctx,
                    max_tokens=max_tok,
                )
            )

        models.sort(key=lambda item: item.id.lower())
        return LLMModelsResponse(
            ok=True,
            base_url_host=host,
            models=models,
            latency_ms=elapsed_ms,
        )

    @app.post("/api/v1/llm/test", response_model=LLMTestResponse)
    def post_test_llm(body: LLMTestRequest) -> LLMTestResponse:
        from urllib.parse import urlparse

        if body.llm_config.api_key:
            manager._remember_secret(body.llm_config.api_key)
        try:
            cfg = manager.build_llm_config(
                use_pi_ds_flash=body.use_pi_ds_flash,
                llm_options=body.llm_config,
            )
        except (ValueError, JobConfigError) as exc:
            raise _error(400, manager.redact(str(exc))) from exc

        probe_timeout = min(cfg.timeout_sec, 45.0)
        probe_max_tokens = min(cfg.max_tokens, 64) if cfg.max_tokens is not None else 64
        probe_cfg = cfg.model_copy(
            update={
                "timeout_sec": probe_timeout,
                "max_retries": 0,
                "max_tokens": probe_max_tokens,
            }
        )
        host = urlparse(probe_cfg.base_url).netloc if probe_cfg.base_url else None
        effort = probe_cfg.resolved_reasoning_effort()
        client = GuardedLLMClient(config=probe_cfg, max_calls=1)
        started = time.monotonic()
        try:
            reply = client.invoke_text(
                [{"role": "user", "content": "Reply with OK only."}]
            )
            elapsed_ms = int((time.monotonic() - started) * 1000)
            preview = manager.redact(" ".join(reply.split())[:120])
            return LLMTestResponse(
                ok=True,
                model=probe_cfg.model,
                api_type=probe_cfg.api_type,
                base_url_host=host or None,
                thinking_level=probe_cfg.thinking_level,
                reasoning_effort=effort,
                latency_ms=elapsed_ms,
                reply_preview=preview,
            )
        except LLMInvocationError as exc:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            return LLMTestResponse(
                ok=False,
                model=probe_cfg.model,
                api_type=probe_cfg.api_type,
                base_url_host=host or None,
                thinking_level=probe_cfg.thinking_level,
                reasoning_effort=effort,
                latency_ms=elapsed_ms,
                error=manager.redact(str(exc)),
            )

    # ------------------------------------------------------------------
    # Preflight and job submission
    # ------------------------------------------------------------------
    @app.post("/api/v1/check", response_model=CheckResponse)
    async def post_check(request: Request) -> CheckResponse:
        form = await _parse_multipart(request, CHECK_FIELDS)
        if "input_file" not in form:
            raise _error(400, "input_file is required")
        raw_filename, data = await _read_upload(form["input_file"], "input_file")
        try:
            safe_name = sanitize_upload_filename(
                raw_filename, INPUT_SUFFIXES, reject_traversal=True
            )
        except ValueError as exc:
            raise _error(400, str(exc)) from exc
        preset = _as_optional_str(form.get("preset"), "preset")
        budget_json = _as_optional_str(form.get("budget_json"), "budget_json")
        use_pi_ds_flash = _as_bool(
            form.get("use_pi_ds_flash"), "use_pi_ds_flash"
        )
        llm_config_json = _as_optional_str(
            form.get("llm_config_json"), "llm_config_json"
        )
        try:
            budget = _resolve_budget(presets, budget_json, preset)
            llm_options = _parse_llm_options(llm_config_json)
            llm_configured, llm_preview = manager.resolve_llm_preview(
                use_pi_ds_flash=use_pi_ds_flash,
                llm_options=llm_options,
            )
        except (ValueError, JobConfigError) as exc:
            raise _error(400, str(exc)) from exc
        return CheckResponse(
            ok=True,
            input_filename=safe_name,
            input_sha256=hashlib.sha256(data).hexdigest(),
            input_size=len(data),
            budget_valid=True,
            execution_mode=budget.execution_mode,
            device=budget.device,
            llm_configured=llm_configured,
            llm_model=str(llm_preview["model"]),
            llm_provider=llm_preview.get("provider"),
            llm_base_url_host=llm_preview.get("base_url_host"),
            llm_api_type=llm_preview.get("api_type"),
            llm_thinking_level=llm_preview.get("thinking_level"),
            llm_reasoning_effort=llm_preview.get("reasoning_effort"),
            llm_context_window=llm_preview.get("context_window"),
            llm_max_tokens=llm_preview.get("max_tokens"),
            llm_max_source_chars=llm_preview.get("max_source_chars"),
            llm_timeout_sec=llm_preview.get("timeout_sec"),
            llm_max_retries=llm_preview.get("max_retries"),
        )

    @app.post("/api/v1/runs", status_code=202, response_model=CreateRunResponse)
    async def post_create_run(request: Request) -> CreateRunResponse:
        form = await _parse_multipart(request, RUN_FIELDS)
        if "input_file" not in form:
            raise _error(400, "input_file is required")
        run_id_raw = _as_optional_str(form.get("run_id"), "run_id")
        if run_id_raw is None:
            raise _error(400, "run_id is required")
        try:
            reader.validate_run_id(run_id_raw)
        except reader.InvalidRunIdError as exc:
            raise _error(400, str(exc)) from exc
        if (resolved_runs_root / run_id_raw).exists():
            raise _error(409, f"run already exists: {run_id_raw}")
        raw_filename, input_bytes = await _read_upload(
            form["input_file"], "input_file"
        )
        try:
            safe_input_name = sanitize_upload_filename(
                raw_filename, INPUT_SUFFIXES, reject_traversal=False
            )
        except ValueError as exc:
            raise _error(400, str(exc)) from exc
        kat_name: str | None = None
        kat_bytes: bytes | None = None
        if "kat_file" in form and not _is_absent_optional(form.get("kat_file")):
            raw_kat_name, kat_bytes = await _read_upload(
                form.get("kat_file"), "kat_file", max_bytes=MAX_KAT_UPLOAD_BYTES
            )
            try:
                kat_name = sanitize_upload_filename(
                    raw_kat_name, KAT_SUFFIXES, reject_traversal=False
                )
            except ValueError as exc:
                raise _error(400, str(exc)) from exc
            try:
                parsed_kat: Any = json.loads(kat_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _error(400, "kat_file must be valid JSON") from exc
            if not isinstance(parsed_kat, list):
                raise _error(400, "kat_file must contain a JSON list of KAT objects")
            for index, entry in enumerate(parsed_kat):
                if not isinstance(entry, dict):
                    raise _error(
                        400, f"kat_file entry {index} must be a JSON object"
                    )
                try:
                    KatVector.model_validate(entry)
                except ValidationError as exc:
                    errors = exc.errors()
                    if errors:
                        first = errors[0]
                        loc = ".".join(str(part) for part in first.get("loc", ()))
                        msg = str(first.get("msg", "validation error"))
                        detail = f"kat_file entry {index} invalid KatVector"
                        if loc:
                            detail += f" ({loc})"
                        detail += f": {msg}"
                    else:
                        detail = f"kat_file entry {index} invalid KatVector"
                    raise _error(400, detail) from exc
        preset = _as_optional_str(form.get("preset"), "preset")
        budget_json = _as_optional_str(form.get("budget_json"), "budget_json")
        try:
            budget = _resolve_budget(presets, budget_json, preset)
        except ValueError as exc:
            raise _error(400, str(exc)) from exc
        rounds_raw = _as_optional_str(form.get("rounds"), "rounds")
        rounds: int | None = None
        if rounds_raw is not None:
            try:
                rounds = int(rounds_raw)
            except ValueError as exc:
                raise _error(400, "rounds must be an integer >= 1") from exc
            if rounds < 1:
                raise _error(400, "rounds must be >= 1")
        input_diff = _as_optional_str(form.get("input_diff"), "input_diff")
        if input_diff is not None:
            try:
                validate_hex_string(input_diff)
            except ValueError as exc:
                raise _error(400, str(exc)) from exc
        auto_approve = _as_bool(form.get("auto_approve"), "auto_approve")
        use_pi_ds_flash = _as_bool(
            form.get("use_pi_ds_flash"), "use_pi_ds_flash"
        )
        llm_config_json = _as_optional_str(
            form.get("llm_config_json"), "llm_config_json"
        )
        try:
            llm_options = _parse_llm_options(llm_config_json)
        except ValueError as exc:
            raise _error(400, str(exc)) from exc
        try:
            active = manager.submit_analyze(
                run_id=run_id_raw,
                input_filename=safe_input_name,
                input_bytes=input_bytes,
                budget_payload=budget.model_dump(mode="json"),
                kat_filename=kat_name,
                kat_bytes=kat_bytes,
                rounds=rounds,
                input_diff=input_diff,
                auto_approve=auto_approve,
                use_pi_ds_flash=use_pi_ds_flash,
                llm_options=llm_options,
            )
        except JobConflictError as exc:
            raise _error(409, str(exc)) from exc
        except JobConfigError as exc:
            raise _error(400, str(exc)) from exc
        except JobLaunchError as exc:
            raise _error(500, f"failed to launch job: {exc}") from exc
        except ValueError as exc:
            raise _error(400, str(exc)) from exc
        return CreateRunResponse(
            ok=True,
            run_id=run_id_raw,
            kind=active.kind,
            pid=active.pid,
            started_at=active.started_at,
        )

    @app.post(
        "/api/v1/runs/{run_id}/resume",
        status_code=202,
        response_model=ResumeResponse,
    )
    def post_resume(run_id: str, body: ResumeRequest) -> ResumeResponse:
        run_dir = _run_dir_or_http(run_id)
        if not manager.uses_custom_runner:
            pending = reader.read_pending_interrupt(run_dir, run_id)
            if pending is None:
                raise _error(
                    409,
                    f"run {run_id} has no pending approval interrupt to resume",
                )
        if body.llm_config and body.llm_config.api_key:
            manager._remember_secret(body.llm_config.api_key)
        try:
            active = manager.submit_resume(
                run_id=run_id,
                action=body.action,
                use_pi_ds_flash=body.use_pi_ds_flash,
                llm_options=body.llm_config,
            )
        except JobConflictError as exc:
            raise _error(409, str(exc)) from exc
        except JobConfigError as exc:
            raise _error(400, str(exc)) from exc
        except JobLaunchError as exc:
            raise _error(500, f"failed to launch job: {exc}") from exc
        return ResumeResponse(
            ok=True,
            run_id=run_id,
            action=body.action,
            kind=active.kind,
            pid=active.pid,
            started_at=active.started_at,
        )

    @app.post("/api/v1/runs/{run_id}/report", response_model=ReportResponse)
    def post_report(run_id: str) -> ReportResponse:
        run_dir = _run_dir_or_http(run_id)
        try:
            from cipher_agent.reporting.report import render_report

            artifacts = render_report(run_dir, run_dir / "report")
        except Exception as exc:  # noqa: BLE001
            raise _error(500, f"report rendering failed: {exc}") from exc
        return ReportResponse(
            ok=True,
            run_id=run_id,
            report=artifacts.model_dump(mode="json"),
            report_files=reader.list_report_files(run_dir),
        )

    @app.get("/api/v1/runs/{run_id}/artifacts/{rel_path:path}")
    def get_artifact(run_id: str, rel_path: str) -> FileResponse:
        run_dir = _run_dir_or_http(run_id)
        try:
            target = reader.resolve_safe_artifact_path(run_dir, rel_path)
        except reader.InvalidArtifactPathError as exc:
            raise _error(400, str(exc)) from exc
        except reader.ArtifactNotFoundError as exc:
            raise _error(404, str(exc)) from exc
        media_type = _MEDIA_TYPES.get(target.suffix.lower(), "application/octet-stream")
        return FileResponse(path=target, media_type=media_type)

    # ------------------------------------------------------------------
    # Optional SPA static bundle with history fallback
    # ------------------------------------------------------------------
    if (resolved_static_dir / "index.html").is_file():
        static_root = resolved_static_dir.resolve()

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise _error(404, "Not Found")
            if full_path:
                candidate = (static_root / full_path).resolve()
                try:
                    candidate.relative_to(static_root)
                except ValueError as exc:
                    raise _error(404, "Not Found") from exc
                if candidate.is_file() and candidate != static_root:
                    return FileResponse(candidate)
            return FileResponse(static_root / "index.html")

    return app


__all__ = ["create_app"]
