"""Pydantic v2 schemas for the local Cipher Agent web workbench API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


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
    pi_ds_flash_configured: bool = False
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


class ReportResponse(BaseModel):
    """Read-only report re-render response."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    run_id: str
    report: dict[str, Any]
    report_files: list[str] = Field(default_factory=list)
