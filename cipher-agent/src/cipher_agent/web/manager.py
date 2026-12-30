"""Subprocess job manager with single-active-job lock and secret redaction."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from cipher_agent.llm.client import THINKING_LEVELS, ApiType, LLMConfig
from cipher_agent.web.schemas import PiModelInfo, WebLLMOptions

_SUPPORTED_PI_APIS: frozenset[str] = frozenset(
    {"openai-completions", "openai-responses"}
)

INPUT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pdf",
        ".py",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cc",
        ".cxx",
        ".hh",
        ".hxx",
        ".txt",
        ".md",
    }
)
KAT_SUFFIXES: frozenset[str] = frozenset({".json"})
REDACTED_TOKEN = "[REDACTED]"


class JobManagerError(RuntimeError):
    """Base error for job manager failures."""


class JobConflictError(JobManagerError):
    """Raised when another analysis job is already active (HTTP 409)."""


class JobConfigError(JobManagerError, ValueError):
    """Raised when required LLM configuration is missing/invalid (HTTP 400)."""


class JobLaunchError(JobManagerError):
    """Raised when the child process cannot be staged or launched."""


def _format_num_env(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def redact_secrets(text: str, secrets: Sequence[str]) -> str:
    """Replace every known non-empty secret string with ``[REDACTED]``."""
    if not text or not secrets:
        return text
    unique = {secret for secret in secrets if isinstance(secret, str) and secret}
    result = text
    for secret in sorted(unique, key=len, reverse=True):
        if secret in result:
            result = result.replace(secret, REDACTED_TOKEN)
    return result


def sanitize_upload_filename(
    raw_filename: str,
    allowed_suffixes: frozenset[str],
    *,
    reject_traversal: bool = False,
) -> str:
    """Return a basename-only filename validated against an allowlist suffix."""
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        raise ValueError("uploaded filename must be non-empty")
    if "\x00" in raw_filename:
        raise ValueError("uploaded filename contains NUL byte")
    normalized = raw_filename.replace("\\", "/")
    if reject_traversal and (
        normalized.startswith("/") or "/" in normalized or ".." in normalized
    ):
        raise ValueError("uploaded filename must not contain path traversal components")
    name = Path(normalized).name
    if name in {"", ".", ".."} or name.startswith("."):
        raise ValueError("invalid uploaded filename")
    if Path(name).suffix.lower() not in allowed_suffixes:
        suffix = Path(name).suffix or "<none>"
        raise ValueError(f"unsupported upload suffix: {suffix}")
    return name


def _pid_alive_windows(pid: int) -> bool:
    """Check whether a Windows PID is still active via kernel32."""
    import ctypes

    process_query_limited_info = 0x1000
    still_active = 259
    error_access_denied = 5

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return False
    kernel32 = windll.kernel32
    handle = kernel32.OpenProcess(process_query_limited_info, False, int(pid))
    if not handle:
        err = kernel32.GetLastError()
        return bool(err == error_access_denied)
    try:
        exit_code = ctypes.c_ulong(0)
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        if not ok:
            return False
        return int(exit_code.value) == still_active
    finally:
        kernel32.CloseHandle(handle)


def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if os.name == "nt":
        return _pid_alive_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        after_comm = stat_text.rsplit(")", 1)[1].strip()
        state = after_comm.split()[0]
        if state == "Z":
            return False
    except (OSError, IndexError):
        pass
    return True


@dataclass
class ActiveJob:
    """A managed child analyze/resume subprocess."""

    run_id: str
    kind: str
    pid: int
    started_at: str
    staging_dir: Path | None = None
    returncode: int | None = None
    output_tail: tuple[str, ...] = field(default_factory=tuple)

    def public_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "kind": self.kind,
            "pid": self.pid,
            "started_at": self.started_at,
        }


def build_analyze_argv(
    *,
    root: Path,
    run_id: str,
    input_path: Path,
    budget_path: Path,
    kat_path: Path | None = None,
    rounds: int | None = None,
    input_diff: str | None = None,
    auto_approve: bool = False,
    python_executable: str | None = None,
) -> list[str]:
    python = python_executable or sys.executable
    argv = [
        python,
        "-B",
        "-m",
        "cipher_agent",
        "analyze",
        "--input",
        str(input_path),
        "--budget",
        str(budget_path),
        "--root",
        str(root),
        "--run-id",
        run_id,
    ]
    if kat_path is not None:
        argv.extend(["--kat-file", str(kat_path)])
    if rounds is not None:
        argv.extend(["--rounds", str(rounds)])
    if input_diff is not None:
        argv.extend(["--input-diff", input_diff])
    if auto_approve:
        argv.append("--auto-approve")
    return argv


def build_resume_argv(
    *,
    root: Path,
    run_id: str,
    action: str,
    python_executable: str | None = None,
) -> list[str]:
    python = python_executable or sys.executable
    argv = [
        python,
        "-B",
        "-m",
        "cipher_agent",
        "resume",
        "--root",
        str(root),
        "--run-id",
        run_id,
    ]
    if action == "approve":
        argv.append("--approve")
    elif action == "approve_all":
        argv.append("--approve-all")
    elif action == "reject":
        pass
    else:
        raise JobConfigError(f"unsupported resume action: {action}")
    return argv


class JobManager:
    """Manage one active child process at a time for a local runs root."""

    def __init__(
        self,
        runs_root: Path,
        *,
        staging_dir: Path | None = None,
        pi_models_path: Path | None = None,
        runner_cmd_factory: Callable[..., list[str]] | None = None,
    ) -> None:
        self.runs_root = Path(runs_root).expanduser().resolve()
        self.lock_file = self.runs_root / ".active_job.json"
        if staging_dir is not None:
            self.staging_root = Path(staging_dir).expanduser().resolve()
        else:
            self.staging_root = self.runs_root.parent / ".web_staging"
        self._pi_models_path = (
            Path(pi_models_path).expanduser() if pi_models_path is not None else None
        )
        self._runner_cmd_factory = runner_cmd_factory
        self._lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self._active: ActiveJob | None = None
        self._monitor_thread: threading.Thread | None = None
        self._secrets: set[str] = set()
        self._outputs: dict[str, str] = {}
        self._output_lines: dict[str, deque[str]] = {}
        self._output_truncated: dict[str, bool] = {}
        self._run_llm_prefs: dict[str, tuple[bool, WebLLMOptions | None]] = {}
        self._pi_models_cache: tuple[tuple[str, int, int], list[PiModelInfo]] | None = None
        self._src_root = Path(__file__).resolve().parents[2]
        self._project_root = Path(__file__).resolve().parents[3]
        self._cleanup_orphan_staging_dirs()

    @property
    def uses_custom_runner(self) -> bool:
        return self._runner_cmd_factory is not None

    # ------------------------------------------------------------------
    # Secret handling
    # ------------------------------------------------------------------
    def _pi_models_file(self) -> Path:
        if self._pi_models_path is not None:
            return self._pi_models_path
        env_path = os.environ.get("CIPHER_AGENT_PI_MODELS_PATH")
        if env_path:
            return Path(env_path).expanduser()
        return Path.home() / ".pi" / "agent" / "models.json"

    def _load_pi_models_root(self) -> dict[str, Any]:
        path = self._pi_models_file()
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except OSError as exc:
            raise JobConfigError(f"Pi models config not found: {path}") from exc
        except json.JSONDecodeError as exc:
            raise JobConfigError(f"Pi models config is not valid JSON: {path}") from exc
        if not isinstance(data, dict):
            raise JobConfigError("Pi models config root must be a JSON object")
        providers = data.get("providers")
        if not isinstance(providers, dict):
            raise JobConfigError("Pi models config missing providers object")
        return providers

    def _load_pi_provider(
        self, provider_name: str = "subopenai"
    ) -> tuple[str, str | None, dict[str, Any]]:
        providers = self._load_pi_models_root()
        provider = providers.get(provider_name)
        if not isinstance(provider, dict):
            raise JobConfigError(
                f"Pi models config missing providers.{provider_name}"
            )
        api_key = provider.get("apiKey")
        if not isinstance(api_key, str) or not api_key.strip():
            raise JobConfigError(
                f"Pi models config missing providers.{provider_name}.apiKey"
            )
        base_url_raw = provider.get("baseUrl")
        base_url = (
            base_url_raw.strip()
            if isinstance(base_url_raw, str) and base_url_raw.strip()
            else None
        )
        return api_key.strip(), base_url, provider

    def list_pi_models(self) -> list[PiModelInfo]:
        """Return all OpenAI-compatible (completions & responses) models in Pi models.json."""
        path = self._pi_models_file()
        try:
            st = path.stat()
        except OSError:
            self._pi_models_cache = None
            return []
        cache_key = (str(path), st.st_mtime_ns, st.st_size)
        with self._lock:
            if self._pi_models_cache is not None and self._pi_models_cache[0] == cache_key:
                return list(self._pi_models_cache[1])
        try:
            providers = self._load_pi_models_root()
        except JobConfigError:
            return []
        catalog: list[PiModelInfo] = []
        for provider_name, provider in providers.items():
            if not isinstance(provider_name, str) or not isinstance(provider, dict):
                continue
            api_key = provider.get("apiKey")
            if not isinstance(api_key, str) or not api_key.strip():
                continue
            self._remember_secret(api_key.strip())
            provider_api = str(provider.get("api") or "openai-completions").strip()
            base_url_raw = provider.get("baseUrl")
            base_url = (
                base_url_raw.strip()
                if isinstance(base_url_raw, str) and base_url_raw.strip()
                else None
            )
            models_raw = provider.get("models")
            if not isinstance(models_raw, list):
                continue
            for entry in models_raw:
                if not isinstance(entry, dict):
                    continue
                model_api_str = str(entry.get("api") or provider_api).strip()
                if model_api_str not in _SUPPORTED_PI_APIS:
                    continue
                model_api: ApiType = (
                    "openai-responses"
                    if model_api_str == "openai-responses"
                    else "openai-completions"
                )
                model_id_raw = entry.get("id")
                if not isinstance(model_id_raw, str) or not model_id_raw.strip():
                    continue
                model_id = model_id_raw.strip()
                name_raw = entry.get("name")
                name = (
                    name_raw.strip()
                    if isinstance(name_raw, str) and name_raw.strip()
                    else model_id
                )
                ctx_raw = entry.get("contextWindow")
                ctx = (
                    ctx_raw
                    if isinstance(ctx_raw, int)
                    and not isinstance(ctx_raw, bool)
                    and ctx_raw >= 4096
                    else None
                )
                max_tok_raw = entry.get("maxTokens")
                max_tok = (
                    max_tok_raw
                    if isinstance(max_tok_raw, int)
                    and not isinstance(max_tok_raw, bool)
                    and max_tok_raw >= 256
                    else None
                )
                raw_tmap = entry.get("thinkingLevelMap")
                thinking_map: dict[str, str] = {}
                thinking_levels: list[str] = []
                if isinstance(raw_tmap, dict):
                    for level in THINKING_LEVELS:
                        mapped = raw_tmap.get(level)
                        if isinstance(mapped, str) and mapped.strip():
                            thinking_map[level] = mapped.strip()
                            thinking_levels.append(level)
                catalog.append(
                    PiModelInfo(
                        provider=provider_name,
                        model_id=model_id,
                        name=name,
                        api=model_api,
                        base_url=base_url,
                        reasoning=bool(entry.get("reasoning", False)),
                        context_window=ctx,
                        max_tokens=max_tok,
                        thinking_levels=thinking_levels,
                        thinking_level_map=thinking_map,
                    )
                )
        with self._lock:
            self._pi_models_cache = (cache_key, list(catalog))
        return catalog

    def pi_ds_flash_status(self) -> tuple[bool, str | None]:
        """Return ``(available, base_url)`` without raising or exposing the key."""
        try:
            api_key, base_url, _ = self._load_pi_provider("subopenai")
        except JobConfigError:
            return False, None
        if api_key:
            self._remember_secret(api_key)
        return True, base_url

    def _remember_secret(self, value: str | None) -> None:
        if isinstance(value, str) and value:
            with self._lock:
                self._secrets.add(value)

    def _refresh_secrets(self) -> tuple[str, ...]:
        env_key = os.environ.get("CIPHER_AGENT_API_KEY")
        if env_key:
            self._remember_secret(env_key)
        try:
            providers = self._load_pi_models_root()
        except JobConfigError:
            providers = {}
        for provider in providers.values():
            if isinstance(provider, dict):
                key = provider.get("apiKey")
                if isinstance(key, str) and key.strip():
                    self._remember_secret(key.strip())
        with self._lock:
            return tuple(sorted(self._secrets, key=len, reverse=True))

    def known_secrets(self) -> tuple[str, ...]:
        return self._refresh_secrets()

    def redact(self, text: str) -> str:
        return redact_secrets(text, self._refresh_secrets())

    def redact_obj(self, value: Any) -> Any:
        secrets = self._refresh_secrets()
        return _redact_value(value, secrets)

    def _find_pi_model(
        self, provider_name: str, model_id: str
    ) -> PiModelInfo | None:
        for item in self.list_pi_models():
            if item.provider == provider_name and item.model_id == model_id:
                return item
        return None

    def resolve_llm_preview(
        self,
        *,
        use_pi_ds_flash: bool,
        llm_options: WebLLMOptions | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Validate and resolve effective non-secret LLM settings for preflight."""
        opts = llm_options or WebLLMOptions()
        if opts.api_key:
            self._remember_secret(opts.api_key)
        use_pi = bool(use_pi_ds_flash or opts.provider is not None)
        if use_pi:
            provider_name = opts.provider or "subopenai"
            try:
                api_key, base_url, _ = self._load_pi_provider(provider_name)
                self._remember_secret(api_key)
            except JobConfigError:
                return False, {
                    "provider": provider_name,
                    "model": opts.model or "deepseek-flash",
                    "api_type": opts.api_type or "openai-completions",
                    "base_url_host": urlparse(opts.base_url).netloc if opts.base_url else None,
                    "thinking_level": opts.thinking_level,
                    "reasoning_effort": None,
                    "context_window": opts.context_window,
                    "max_tokens": opts.max_tokens,
                    "max_source_chars": opts.max_source_chars,
                    "timeout_sec": opts.timeout_sec or 300.0,
                    "max_retries": opts.max_retries if opts.max_retries is not None else 3,
                }
            env_map, _, _ = self._build_child_env(
                use_pi_ds_flash=True,
                llm_options=opts,
            )
            cfg = LLMConfig.from_env(env_map)
            return True, {
                "provider": provider_name,
                "model": cfg.model,
                "api_type": cfg.api_type,
                "base_url": base_url,
                "base_url_host": urlparse(cfg.base_url).netloc if cfg.base_url else None,
                "thinking_level": cfg.thinking_level,
                "reasoning_effort": cfg.resolved_reasoning_effort(),
                "context_window": cfg.context_window,
                "max_tokens": cfg.max_tokens,
                "max_source_chars": cfg.effective_source_chars(),
                "timeout_sec": cfg.timeout_sec,
                "max_retries": cfg.max_retries,
            }
        has_key = bool(opts.api_key or os.environ.get("CIPHER_AGENT_API_KEY"))
        base_cfg = LLMConfig.from_env()
        merged = base_cfg.model_dump()
        if opts.api_key is not None:
            merged["api_key"] = opts.api_key
        if opts.base_url is not None:
            merged["base_url"] = opts.base_url
        if opts.model is not None:
            merged["model"] = opts.model
        if opts.api_type is not None:
            merged["api_type"] = opts.api_type
        if opts.thinking_level is not None:
            merged["thinking_level"] = opts.thinking_level
            merged["reasoning_effort"] = None
        if opts.context_window is not None:
            merged["context_window"] = opts.context_window
        if opts.max_tokens is not None:
            merged["max_tokens"] = opts.max_tokens
        if opts.max_source_chars is not None:
            merged["max_source_chars"] = opts.max_source_chars
        if opts.temperature is not None:
            merged["temperature"] = opts.temperature
        if opts.timeout_sec is not None:
            merged["timeout_sec"] = opts.timeout_sec
        if opts.max_retries is not None:
            merged["max_retries"] = opts.max_retries
        cfg = LLMConfig.model_validate(merged)
        return has_key, {
            "provider": "custom" if (opts.api_key or opts.base_url) else None,
            "model": cfg.model,
            "api_type": cfg.api_type,
            "base_url": cfg.base_url,
            "base_url_host": urlparse(cfg.base_url).netloc if cfg.base_url else None,
            "thinking_level": cfg.thinking_level,
            "reasoning_effort": cfg.resolved_reasoning_effort(),
            "context_window": cfg.context_window,
            "max_tokens": cfg.max_tokens,
            "max_source_chars": cfg.effective_source_chars(),
            "timeout_sec": cfg.timeout_sec,
            "max_retries": cfg.max_retries,
        }

    def build_llm_config(
        self,
        *,
        use_pi_ds_flash: bool,
        llm_options: WebLLMOptions | None = None,
    ) -> LLMConfig:
        """Build a validated LLMConfig for direct connectivity testing."""
        env_map, _, _ = self._build_child_env(
            use_pi_ds_flash=use_pi_ds_flash,
            llm_options=llm_options,
        )
        cfg = LLMConfig.from_env(env_map)
        if not cfg.api_key:
            raise JobConfigError(
                "请先在「模型与推理配置」填写 API Key，"
                "或配置宿主机 CIPHER_AGENT_API_KEY 环境变量"
            )
        return cfg

    def _build_child_env(
        self,
        *,
        use_pi_ds_flash: bool,
        allow_pi_fallback: bool = False,
        llm_options: WebLLMOptions | None = None,
    ) -> tuple[dict[str, str], tuple[str, ...], bool]:
        secrets_list = list(self._refresh_secrets())
        env = os.environ.copy()
        opts = llm_options or WebLLMOptions()
        if opts.api_key:
            self._remember_secret(opts.api_key)
            if opts.api_key not in secrets_list:
                secrets_list.append(opts.api_key)
        use_pi_env = bool(use_pi_ds_flash or opts.provider is not None)
        if (
            not use_pi_env
            and allow_pi_fallback
            and not opts.api_key
            and not env.get("CIPHER_AGENT_API_KEY")
        ):
            try:
                self._load_pi_provider("subopenai")
            except JobConfigError:
                use_pi_env = False
            else:
                use_pi_env = True

        if use_pi_env:
            provider_name = opts.provider or "subopenai"
            api_key, base_url, _provider_raw = self._load_pi_provider(provider_name)
            provider_models = [
                m for m in self.list_pi_models() if m.provider == provider_name
            ]
            if opts.model is not None:
                model_id = opts.model
            elif any(m.model_id == "deepseek-flash" for m in provider_models):
                model_id = "deepseek-flash"
            elif provider_models:
                model_id = provider_models[0].model_id
            else:
                model_id = "deepseek-flash"

            matched = self._find_pi_model(provider_name, model_id)
            env["CIPHER_AGENT_API_KEY"] = api_key
            effective_base = opts.base_url or base_url
            if effective_base:
                env["CIPHER_AGENT_BASE_URL"] = effective_base
            else:
                env.pop("CIPHER_AGENT_BASE_URL", None)
            env["CIPHER_AGENT_MODEL"] = model_id
            api_type_val = (
                opts.api_type
                if opts.api_type is not None
                else (matched.api if matched is not None else "openai-completions")
            )
            env["CIPHER_AGENT_API_TYPE"] = api_type_val
            timeout_val = opts.timeout_sec if opts.timeout_sec is not None else 300.0
            env["CIPHER_AGENT_TIMEOUT_SEC"] = _format_num_env(timeout_val)
            if opts.max_retries is not None:
                env["CIPHER_AGENT_MAX_RETRIES"] = str(opts.max_retries)
            if opts.temperature is not None:
                env["CIPHER_AGENT_TEMPERATURE"] = str(opts.temperature)

            # Thinking level & reasoning_effort mapping
            env.pop("CIPHER_AGENT_THINKING_LEVEL", None)
            env.pop("CIPHER_AGENT_REASONING_EFFORT", None)
            if opts.thinking_level is not None:
                if matched is not None and matched.thinking_level_map:
                    mapped = matched.thinking_level_map.get(opts.thinking_level)
                    if not mapped:
                        supported = ", ".join(matched.thinking_levels)
                        raise JobConfigError(
                            f"thinking_level '{opts.thinking_level}' is not supported by "
                            f"{provider_name}/{model_id} (supported: {supported})"
                        )
                    env["CIPHER_AGENT_THINKING_LEVEL"] = opts.thinking_level
                    env["CIPHER_AGENT_REASONING_EFFORT"] = mapped
                else:
                    env["CIPHER_AGENT_THINKING_LEVEL"] = opts.thinking_level

            # Context window & max output tokens (user override > Pi model metadata)
            ctx_val = (
                opts.context_window
                if opts.context_window is not None
                else (matched.context_window if matched is not None else None)
            )
            if ctx_val is not None:
                env["CIPHER_AGENT_CONTEXT_WINDOW"] = str(ctx_val)
            else:
                env.pop("CIPHER_AGENT_CONTEXT_WINDOW", None)

            max_tok_val = (
                opts.max_tokens
                if opts.max_tokens is not None
                else (matched.max_tokens if matched is not None else None)
            )
            if max_tok_val is not None:
                env["CIPHER_AGENT_MAX_TOKENS"] = str(max_tok_val)
            else:
                env.pop("CIPHER_AGENT_MAX_TOKENS", None)

            if opts.max_source_chars is not None:
                env["CIPHER_AGENT_MAX_SOURCE_CHARS"] = str(opts.max_source_chars)
            else:
                env.pop("CIPHER_AGENT_MAX_SOURCE_CHARS", None)

            if api_key not in secrets_list:
                secrets_list.append(api_key)
            self._remember_secret(api_key)
        else:
            if opts.api_key is not None:
                env["CIPHER_AGENT_API_KEY"] = opts.api_key
            if opts.base_url is not None:
                env["CIPHER_AGENT_BASE_URL"] = opts.base_url
            if self._runner_cmd_factory is None and not env.get("CIPHER_AGENT_API_KEY"):
                raise JobConfigError(
                    "请先在「模型与推理配置」填写 API Key，"
                    "或配置宿主机 CIPHER_AGENT_API_KEY 环境变量"
                )
            if env.get("CIPHER_AGENT_API_KEY"):
                self._remember_secret(env["CIPHER_AGENT_API_KEY"])
            if opts.model is not None:
                env["CIPHER_AGENT_MODEL"] = opts.model
            if opts.api_type is not None:
                env["CIPHER_AGENT_API_TYPE"] = opts.api_type
            if opts.thinking_level is not None:
                env["CIPHER_AGENT_THINKING_LEVEL"] = opts.thinking_level
                env.pop("CIPHER_AGENT_REASONING_EFFORT", None)
            if opts.context_window is not None:
                env["CIPHER_AGENT_CONTEXT_WINDOW"] = str(opts.context_window)
            if opts.max_tokens is not None:
                env["CIPHER_AGENT_MAX_TOKENS"] = str(opts.max_tokens)
            if opts.max_source_chars is not None:
                env["CIPHER_AGENT_MAX_SOURCE_CHARS"] = str(opts.max_source_chars)
            if opts.temperature is not None:
                env["CIPHER_AGENT_TEMPERATURE"] = str(opts.temperature)
            if opts.timeout_sec is not None:
                env["CIPHER_AGENT_TIMEOUT_SEC"] = _format_num_env(opts.timeout_sec)
            if opts.max_retries is not None:
                env["CIPHER_AGENT_MAX_RETRIES"] = str(opts.max_retries)
        src_root = str(self._src_root)
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            src_root + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
        )
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        ordered = tuple(sorted(set(secrets_list), key=len, reverse=True))
        return env, ordered, use_pi_env

    # ------------------------------------------------------------------
    # Lock file and liveness
    # ------------------------------------------------------------------
    def _lockfile_job_locked(self) -> ActiveJob | None:
        path = self.lock_file
        if not path.exists():
            return None
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError):
            self._remove_path(path)
            return None
        if not isinstance(data, dict):
            self._remove_path(path)
            return None
        pid_raw = data.get("pid")
        if not isinstance(pid_raw, int) or isinstance(pid_raw, bool) or pid_raw <= 0:
            self._remove_path(path)
            return None
        if not _pid_alive(pid_raw):
            self._remove_path(path)
            return None
        run_id = data.get("run_id")
        kind = data.get("kind")
        started_at = data.get("started_at")
        return ActiveJob(
            run_id=run_id if isinstance(run_id, str) else "",
            kind=kind if isinstance(kind, str) else "",
            pid=pid_raw,
            started_at=started_at if isinstance(started_at, str) else "",
        )

    @staticmethod
    def _remove_path(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _remove_lock_file_locked(self, pid: int, run_id: str) -> None:
        path = self.lock_file
        if not path.exists():
            return
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError):
            self._remove_path(path)
            return
        if isinstance(data, dict):
            matches_pid = data.get("pid") == pid
            matches_run = data.get("run_id") == run_id
            if not (matches_pid or matches_run):
                return
        self._remove_path(path)

    def _write_lock_file_locked(self, job: ActiveJob) -> None:
        self.runs_root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "pid": job.pid,
                "run_id": job.run_id,
                "started_at": job.started_at,
                "kind": job.kind,
            },
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            dir=self.runs_root, prefix=".active_job-", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            if os.name != "nt":
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
            os.replace(tmp_path, self.lock_file)
        except BaseException:
            self._remove_path(tmp_path)
            raise

    def _finalize_locked(self, proc: subprocess.Popen[str], returncode: int) -> None:
        job = self._active if self._process is proc else None
        if job is not None:
            job.returncode = returncode
            self._outputs[job.run_id] = "\n".join(job.output_tail)
        if self._process is proc:
            self._process = None
            self._active = None
            self._monitor_thread = None
            if job is not None:
                self._remove_lock_file_locked(job.pid, job.run_id)
                self._cleanup_staging(job.staging_dir)

    def _busy_job(self) -> ActiveJob | None:
        with self._lock:
            proc = self._process
            job = self._active
            monitor = self._monitor_thread
        if proc is not None:
            if proc.poll() is None:
                return job
            if (
                monitor is not None
                and monitor.is_alive()
                and monitor is not threading.current_thread()
            ):
                monitor.join(timeout=1.0)
        with self._lock:
            if proc is not None and self._process is proc:
                returncode = proc.poll()
                if returncode is None:
                    return self._active
                self._finalize_locked(proc, returncode)
            return self._lockfile_job_locked()

    def active_job(self) -> ActiveJob | None:
        """Return the active job after cleaning stale lock state."""
        return self._busy_job()

    def is_run_active(self, run_id: str) -> bool:
        try:
            active = self._busy_job()
        except Exception:  # noqa: BLE001 - status probing must never 500
            return False
        return active is not None and active.run_id == run_id

    def last_redacted_output(self, run_id: str) -> str | None:
        with self._lock:
            return self._outputs.get(run_id)

    def get_run_logs(self, run_id: str, *, tail: int = 200) -> tuple[bool, list[str], bool]:
        """Return ``(active, redacted_lines, truncated)`` for a live or finished run."""
        clamped = max(1, min(int(tail), 1000))
        active = self.is_run_active(run_id)
        with self._lock:
            buf = self._output_lines.get(run_id)
            if buf is not None:
                all_lines = list(buf)
                truncated = bool(self._output_truncated.get(run_id, False)) or (
                    len(all_lines) > clamped
                )
                return active, all_lines[-clamped:], truncated
            raw = self._outputs.get(run_id)
            if raw is None:
                return active, [], False
            split_lines = raw.splitlines()
            return active, split_lines[-clamped:], len(split_lines) > clamped

    def cancel_run(self, run_id: str) -> tuple[bool, int | None, str]:
        """Terminate the currently active subprocess if it belongs to ``run_id``."""
        with self._lock:
            proc = self._process
            job = self._active
            monitor = self._monitor_thread
        if proc is None or job is None or job.run_id != run_id:
            return False, None, f"run {run_id} is not currently active"
        if proc.poll() is not None:
            self._busy_job()
            return False, None, f"run {run_id} has already finished"
        pid = proc.pid
        self._terminate_process(proc)
        if (
            monitor is not None
            and monitor.is_alive()
            and monitor is not threading.current_thread()
        ):
            monitor.join(timeout=2.0)
        with self._lock:
            buf = self._output_lines.setdefault(run_id, deque(maxlen=400))
            buf.append(f"[{_utc_now()}] [cancelled by user via web workbench]")
            self._outputs[run_id] = "\n".join(buf)
            if self._process is proc:
                current_rc = proc.poll()
                self._finalize_locked(
                    proc, current_rc if current_rc is not None else -15
                )
            self._remove_lock_file_locked(pid, run_id)
            self._cleanup_staging(job.staging_dir)
        return True, pid, f"cancelled active process (pid={pid})"

    # ------------------------------------------------------------------
    # Monitoring and shutdown
    # ------------------------------------------------------------------
    def _monitor_process(
        self,
        proc: subprocess.Popen[str],
        job: ActiveJob,
        secrets: tuple[str, ...],
    ) -> None:
        with self._lock:
            buf = self._output_lines.setdefault(job.run_id, deque(maxlen=400))
            if job.kind == "analyze":
                buf.clear()
                self._output_truncated[job.run_id] = False
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    redacted = redact_secrets(line.rstrip("\n"), secrets)
                    with self._lock:
                        buf = self._output_lines.setdefault(job.run_id, deque(maxlen=400))
                        if len(buf) >= 400:
                            self._output_truncated[job.run_id] = True
                        buf.append(redacted)
        except Exception:  # noqa: BLE001 - drain errors must not leak raw output
            pass
        try:
            returncode = proc.wait()
        except Exception:  # noqa: BLE001
            returncode = -1
        with self._lock:
            buf = self._output_lines.setdefault(job.run_id, deque(maxlen=400))
            lines = list(buf)
            job.returncode = returncode
            job.output_tail = tuple(lines)
            self._outputs[job.run_id] = "\n".join(lines)
            if self._process is proc:
                self._process = None
                self._active = None
                self._monitor_thread = None
                self._remove_lock_file_locked(job.pid, job.run_id)
            self._cleanup_staging(job.staging_dir)

    def _terminate_process(self, proc: subprocess.Popen[str], timeout: float = 3.0) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
        except OSError:
            return
        try:
            proc.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.kill()
            proc.wait(timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def shutdown(self) -> None:
        """Terminate any managed child process and release the lock file."""
        with self._lock:
            proc = self._process
            job = self._active
            monitor = self._monitor_thread
        if proc is not None:
            self._terminate_process(proc)
            if (
                monitor is not None
                and monitor.is_alive()
                and monitor is not threading.current_thread()
            ):
                monitor.join(timeout=1.0)
        with self._lock:
            if proc is not None and self._process is proc:
                current_rc = proc.poll()
                self._finalize_locked(proc, current_rc if current_rc is not None else -15)
            if job is not None:
                self._remove_lock_file_locked(job.pid, job.run_id)
                self._cleanup_staging(job.staging_dir)

    # ------------------------------------------------------------------
    # Staging and command building
    # ------------------------------------------------------------------
    def _create_staging_dir_locked(self, run_id: str) -> Path:
        self.staging_root.mkdir(parents=True, exist_ok=True)
        staging = self.staging_root / f"{run_id}-{uuid.uuid4().hex[:8]}"
        staging.mkdir(exist_ok=False)
        return staging

    def _cleanup_staging(self, staging: Path | None) -> None:
        if staging is None:
            return
        try:
            shutil.rmtree(staging, ignore_errors=True)
        except OSError:
            pass

    def _cleanup_orphan_staging_dirs(self) -> None:
        """Remove staging directories not associated with a live locked job."""
        if not self.staging_root.is_dir():
            return
        active_run_id: str | None = None
        with self._lock:
            lock_job = self._lockfile_job_locked()
            if lock_job is not None and lock_job.run_id:
                active_run_id = lock_job.run_id
        try:
            entries = list(self.staging_root.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink() or not entry.is_dir():
                continue
            if active_run_id is not None and entry.name.startswith(f"{active_run_id}-"):
                continue
            self._cleanup_staging(entry)

    def _run_factory(
        self,
        *,
        kind: str,
        default_argv: list[str],
        root: Path,
        run_id: str,
        input_path: Path | None,
        budget_path: Path | None,
        kat_path: Path | None,
        rounds: int | None,
        input_diff: str | None,
        auto_approve: bool,
        action: str | None,
        use_pi_ds_flash: bool,
    ) -> list[str]:
        factory = self._runner_cmd_factory
        if factory is None:
            return default_argv
        result = factory(
            kind=kind,
            argv=list(default_argv),
            root=str(root),
            run_id=run_id,
            input_path=str(input_path) if input_path is not None else None,
            budget_path=str(budget_path) if budget_path is not None else None,
            kat_path=str(kat_path) if kat_path is not None else None,
            rounds=rounds,
            input_diff=input_diff,
            auto_approve=auto_approve,
            action=action,
            use_pi_ds_flash=use_pi_ds_flash,
        )
        if (
            not isinstance(result, (list, tuple))
            or not result
            or not all(isinstance(item, str) and item for item in result)
        ):
            raise JobLaunchError("runner_cmd_factory must return a non-empty list of strings")
        return [str(item) for item in result]

    def _spawn_locked(
        self,
        *,
        job: ActiveJob,
        cmd: list[str],
        env: dict[str, str],
        secrets: tuple[str, ...],
    ) -> ActiveJob:
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                cwd=str(self._project_root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                close_fds=True,
            )
            active_job = ActiveJob(
                run_id=job.run_id,
                kind=job.kind,
                pid=proc.pid,
                started_at=job.started_at,
                staging_dir=job.staging_dir,
            )
            self._process = proc
            self._active = active_job
            self._write_lock_file_locked(active_job)
            monitor = threading.Thread(
                target=self._monitor_process,
                args=(proc, active_job, secrets),
                name=f"cipher-job-monitor-{active_job.run_id}",
                daemon=True,
            )
            self._monitor_thread = monitor
            monitor.start()
            return active_job
        except Exception as exc:  # noqa: BLE001 - wrap launch failures safely
            if proc is not None:
                self._terminate_process(proc)
            if proc is not None and self._process is proc:
                self._process = None
                self._active = None
                self._monitor_thread = None
            self._remove_lock_file_locked(job.pid, job.run_id)
            message = redact_secrets(str(exc), secrets)
            raise JobLaunchError(message) from exc

    # ------------------------------------------------------------------
    # Public submission API
    # ------------------------------------------------------------------
    def submit_analyze(
        self,
        *,
        run_id: str,
        input_filename: str,
        input_bytes: bytes,
        budget_payload: dict[str, Any],
        kat_filename: str | None = None,
        kat_bytes: bytes | None = None,
        rounds: int | None = None,
        input_diff: str | None = None,
        auto_approve: bool = False,
        use_pi_ds_flash: bool = False,
        llm_options: WebLLMOptions | None = None,
    ) -> ActiveJob:
        busy = self._busy_job()
        if busy is not None:
            raise JobConflictError(
                f"another job is already active (run_id={busy.run_id or 'unknown'})"
            )
        safe_input = sanitize_upload_filename(input_filename, INPUT_SUFFIXES)
        safe_kat: str | None = None
        if kat_filename is not None:
            safe_kat = sanitize_upload_filename(kat_filename, KAT_SUFFIXES)
        env, secrets, used_pi = self._build_child_env(
            use_pi_ds_flash=use_pi_ds_flash,
            llm_options=llm_options,
        )
        with self._lock:
            self._run_llm_prefs[run_id] = (used_pi, llm_options)
            if self._process is not None and self._process.poll() is None:
                raise JobConflictError("another job is already active")
            existing = self._lockfile_job_locked()
            if existing is not None:
                raise JobConflictError(
                    f"another job is already active (run_id={existing.run_id or 'unknown'})"
                )
            if self._process is not None:
                returncode = self._process.poll()
                if returncode is None:
                    raise JobConflictError("another job is already active")
                self._finalize_locked(self._process, returncode)
            staging: Path | None = None
            try:
                staging = self._create_staging_dir_locked(run_id)
                input_dir = staging / "input"
                input_dir.mkdir(parents=True, exist_ok=True)
                input_path = input_dir / safe_input
                input_path.write_bytes(input_bytes)
                budget_path = staging / "budget.json"
                budget_path.write_text(
                    json.dumps(
                        budget_payload,
                        indent=2,
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                kat_path: Path | None = None
                if safe_kat is not None and kat_bytes is not None:
                    kat_dir = staging / "kat"
                    kat_dir.mkdir(parents=True, exist_ok=True)
                    kat_path = kat_dir / safe_kat
                    kat_path.write_bytes(kat_bytes)
                default_argv = build_analyze_argv(
                    root=self.runs_root,
                    run_id=run_id,
                    input_path=input_path,
                    budget_path=budget_path,
                    kat_path=kat_path,
                    rounds=rounds,
                    input_diff=input_diff,
                    auto_approve=auto_approve,
                )
                cmd = self._run_factory(
                    kind="analyze",
                    default_argv=default_argv,
                    root=self.runs_root,
                    run_id=run_id,
                    input_path=input_path,
                    budget_path=budget_path,
                    kat_path=kat_path,
                    rounds=rounds,
                    input_diff=input_diff,
                    auto_approve=auto_approve,
                    action=None,
                    use_pi_ds_flash=use_pi_ds_flash,
                )
                job = ActiveJob(
                    run_id=run_id,
                    kind="analyze",
                    pid=0,
                    started_at=_utc_now(),
                    staging_dir=staging,
                )
                try:
                    return self._spawn_locked(job=job, cmd=cmd, env=env, secrets=secrets)
                except Exception:
                    self._cleanup_staging(staging)
                    raise
            except JobLaunchError:
                self._cleanup_staging(staging)
                raise
            except Exception as exc:
                self._cleanup_staging(staging)
                message = redact_secrets(str(exc), secrets)
                raise JobLaunchError(message) from exc

    def submit_resume(
        self,
        *,
        run_id: str,
        action: str,
        use_pi_ds_flash: bool | None = None,
        llm_options: WebLLMOptions | None = None,
    ) -> ActiveJob:
        if action not in {"approve", "approve_all", "reject"}:
            raise JobConfigError(f"unsupported resume action: {action}")
        busy = self._busy_job()
        if busy is not None:
            raise JobConflictError(
                f"another job is already active (run_id={busy.run_id or 'unknown'})"
            )
        with self._lock:
            saved_pref = self._run_llm_prefs.get(run_id)
        if llm_options is not None or use_pi_ds_flash is not None:
            pref_use_pi = bool(use_pi_ds_flash) if use_pi_ds_flash is not None else False
            pref_opts = llm_options
            allow_fallback = not bool(pref_opts and pref_opts.api_key)
        elif saved_pref is not None:
            pref_use_pi, pref_opts = saved_pref
            allow_fallback = not bool(pref_opts and pref_opts.api_key)
        else:
            pref_use_pi, pref_opts = False, None
            allow_fallback = True
        env, secrets, used_pi = self._build_child_env(
            use_pi_ds_flash=pref_use_pi,
            allow_pi_fallback=allow_fallback,
            llm_options=pref_opts,
        )
        if llm_options is not None or use_pi_ds_flash is not None:
            with self._lock:
                self._run_llm_prefs[run_id] = (used_pi, pref_opts)
        default_argv = build_resume_argv(
            root=self.runs_root, run_id=run_id, action=action
        )
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise JobConflictError("another job is already active")
            existing = self._lockfile_job_locked()
            if existing is not None:
                raise JobConflictError(
                    f"another job is already active (run_id={existing.run_id or 'unknown'})"
                )
            if self._process is not None:
                returncode = self._process.poll()
                if returncode is None:
                    raise JobConflictError("another job is already active")
                self._finalize_locked(self._process, returncode)
            try:
                cmd = self._run_factory(
                    kind="resume",
                    default_argv=default_argv,
                    root=self.runs_root,
                    run_id=run_id,
                    input_path=None,
                    budget_path=None,
                    kat_path=None,
                    rounds=None,
                    input_diff=None,
                    auto_approve=False,
                    action=action,
                    use_pi_ds_flash=used_pi,
                )
                job = ActiveJob(
                    run_id=run_id,
                    kind="resume",
                    pid=0,
                    started_at=_utc_now(),
                )
                return self._spawn_locked(job=job, cmd=cmd, env=env, secrets=secrets)
            except JobLaunchError:
                raise
            except Exception as exc:
                message = redact_secrets(str(exc), secrets)
                raise JobLaunchError(message) from exc


def _redact_value(value: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return redact_secrets(value, secrets)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            key_out = redact_secrets(key, secrets) if isinstance(key, str) else str(key)
            result[key_out] = _redact_value(item, secrets)
        return result
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, secrets) for item in value]
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return redact_secrets(str(value), secrets)


__all__ = [
    "ActiveJob",
    "INPUT_SUFFIXES",
    "JobConfigError",
    "JobConflictError",
    "JobLaunchError",
    "JobManager",
    "JobManagerError",
    "KAT_SUFFIXES",
    "REDACTED_TOKEN",
    "build_analyze_argv",
    "build_resume_argv",
    "redact_secrets",
    "sanitize_upload_filename",
]

