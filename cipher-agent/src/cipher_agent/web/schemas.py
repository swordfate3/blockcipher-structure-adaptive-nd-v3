"""Pydantic v2 schemas for the local Cipher Agent web workbench API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cipher_agent.llm.client import ApiType, ThinkingLevel


class PiModelInfo(BaseModel):
    """Non-secret metadata for a local Pi OpenAI-compatible model."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model_id: str
    name: str
    api: ApiType = "openai-completions"
    base_url: str | None = None
    reasoning: bool = False
    context_window: int | None = None
    max_tokens: int | None = None
    thinking_levels: list[str] = Field(default_factory=list)
    thinking_level_map: dict[str, str] = Field(default_factory=dict)


class WebLLMOptions(BaseModel):
    """Optional per-run LLM overrides submitted from the web workbench."""

    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    model: str | None = None
    api_type: ApiType | None = None
    thinking_level: ThinkingLevel | None = None
    context_window: int | None = Field(default=None, ge=4096, le=4_000_000)
    max_tokens: int | None = Field(default=None, ge=256, le=1_000_000)
    max_source_chars: int | None = Field(default=None, ge=4000, le=2_000_000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    timeout_sec: float | None = Field(default=None, gt=0.0, le=3600.0)
    max_retries: int | None = Field(default=None, ge=0, le=10)

    @field_validator("provider", "base_url", "api_key", "model", mode="before")
    @classmethod
    def _strip_optional_str(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from urllib.parse import urlparse

        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be a valid http:// or https:// URL")
        return value

    @field_validator("thinking_level", mode="before")
    @classmethod
    def _normalize_thinking_level(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip().lower()
            if not cleaned or cleaned == "default":
                return None
            if cleaned == "none":
                return "off"
            return cleaned
        return value


class PendingInterrupt(BaseModel):
    """A pending LangGraph human-in-the-loop approval gate."""

    model_config = ConfigDict(extra="forbid")

    gate: str
    message: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class RunSummary(BaseModel):
    """Compact read-only summary of a run for the sidebar list."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: str
    cipher_name: str | None = None
    analysis_scope: str = "both"
    attempts_count: int = 0
    has_innovation1: bool = False
    has_innovation2: bool = False
    interrupted: bool = False
    pending_gate: str | None = None
    manifest_valid: bool = False
    created_at: str | None = None


class RunDetail(BaseModel):
    """Full read-only detail payload for a single run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: str
    interrupted: bool = False
    pending_interrupt: PendingInterrupt | None = None
    attempts: list[str] = Field(default_factory=list)
    selected_attempt: str | None = None
    budget: dict[str, Any] | None = None
    verified_cipher: dict[str, Any] | None = None
    topology_diagnosis: dict[str, Any] | None = None
    innovation1_result: dict[str, Any] | None = None
    innovation2_result: dict[str, Any] | None = None
    manifest_valid: bool = False
    report_files: list[str] = Field(default_factory=list)
    active_process: bool = False


class HealthResponse(BaseModel):
    """Service and local environment status without any secret material."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    runs_root: str
    llm_configured: bool
    env_llm_configured: bool = False
    llm_model: str
    llm_base_url: str | None = None
    llm_defaults: dict[str, Any] = Field(default_factory=dict)
    pi_ds_flash_configured: bool = False
    pi_models: list[PiModelInfo] = Field(default_factory=list)
    pi_extractor_ready: bool = False
    pi_extractor_node_version: str | None = None
    pi_extractor_reason: str | None = None
    pdf_image_render_available: bool = False
    cpu_count: int = 1
    cpu_name: str | None = None
    gpu_hardware_detected: bool = False
    gpu_memory_mib: int | None = None
    torch_installed: bool = False
    torch_cuda_version: str | None = None
    recommended_device: str = "cpu"
    cuda_available: bool
    gpu_name: str | None = None
    active_run_id: str | None = None
    presets: dict[str, dict[str, Any]] = Field(default_factory=dict)


class CheckResponse(BaseModel):
    """Multipart-only offline preflight response."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    input_filename: str
    input_sha256: str
    input_size: int
    budget_valid: bool
    execution_mode: str
    device: str
    llm_configured: bool
    llm_model: str
    llm_provider: str | None = None
    llm_base_url_host: str | None = None
    llm_api_type: str | None = None
    llm_thinking_level: str | None = None
    llm_reasoning_effort: str | None = None
    llm_context_window: int | None = None
    llm_max_tokens: int | None = None
    llm_max_source_chars: int | None = None
    llm_timeout_sec: float | None = None
    llm_max_retries: int | None = None


class LLMTestRequest(BaseModel):
    """Request payload for testing custom/env/Pi LLM connectivity."""

    model_config = ConfigDict(extra="forbid")

    use_pi_ds_flash: bool = False
    llm_config: WebLLMOptions = Field(default_factory=WebLLMOptions)


class LLMTestResponse(BaseModel):
    """Sanitized result of a lightweight LLM connectivity test."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    model: str
    api_type: str
    base_url_host: str | None = None
    thinking_level: str | None = None
    reasoning_effort: str | None = None
    latency_ms: int
    reply_preview: str = ""
    error: str | None = None


class LLMModelsRequest(BaseModel):
    """Request payload to fetch available model IDs from an OpenAI-compatible endpoint."""

    model_config = ConfigDict(extra="forbid")

    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    use_env_fallback: bool = False
    timeout_sec: float = Field(default=15.0, gt=0.0, le=60.0)

    @field_validator("base_url", "api_key", mode="before")
    @classmethod
    def _strip_optional(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from urllib.parse import urlparse

        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be a valid http:// or https:// URL")
        return value


class FetchedModelItem(BaseModel):
    """Single model entry fetched from an upstream /models endpoint."""

    model_config = ConfigDict(extra="forbid")

    id: str
    display_name: str | None = None
    owned_by: str | None = None
    context_window: int | None = None
    max_tokens: int | None = None


class LLMModelsResponse(BaseModel):
    """Sanitized response from fetching an upstream /models endpoint."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    base_url_host: str | None = None
    models: list[FetchedModelItem] = Field(default_factory=list)
    latency_ms: int = 0
    error: str | None = None


class CreateRunResponse(BaseModel):
    """202 response returned after launching a new analyze subprocess."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    run_id: str
    kind: str
    pid: int
    started_at: str
    status: str = "RUNNING"


ResumeAction = Literal["approve", "approve_all", "reject"]


class ResumeRequest(BaseModel):
    """Human approval decision submitted to a paused run."""

    model_config = ConfigDict(extra="forbid")

    action: ResumeAction
    use_pi_ds_flash: bool | None = None
    llm_config: WebLLMOptions | None = None


class ResumeResponse(BaseModel):
    """202 response returned after launching a resume subprocess."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    run_id: str
    action: ResumeAction
    kind: str
    pid: int
    started_at: str
    status: str = "RUNNING"


class CancelResponse(BaseModel):
    """Response returned when cancelling an active analysis/resume subprocess."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    run_id: str
    cancelled: bool
    pid: int | None = None
    message: str = ""


class LogsResponse(BaseModel):
    """Sanitized subprocess stdout/stderr tail for an active or recent run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    active: bool
    lines: list[str] = Field(default_factory=list)
    truncated: bool = False


class ReportResponse(BaseModel):
    """Read-only report re-render response."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    run_id: str
    report: dict[str, Any]
    report_files: list[str] = Field(default_factory=list)
