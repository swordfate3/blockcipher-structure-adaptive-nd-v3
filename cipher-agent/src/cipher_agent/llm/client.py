from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError

T = TypeVar("T", bound=BaseModel)
MessageLike = BaseMessage | dict[str, Any] | str


class BudgetExceededError(RuntimeError):
    """Raised when the guarded LLM client exceeds its hard call budget."""


class LLMInvocationError(RuntimeError):
    """Raised when an LLM backend is unavailable or returns an invalid payload."""


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str | None = Field(default=None, repr=False)
    base_url: str | None = None
    model: str = "deepseek-chat"
    temperature: float = Field(default=0.0, ge=0.0)
    timeout_sec: float = Field(default=240.0, gt=0.0)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LLMConfig:
        source = os.environ if env is None else env
        api_key = source.get("CIPHER_AGENT_API_KEY") or None
        base_url = source.get("CIPHER_AGENT_BASE_URL") or None
        model = source.get("CIPHER_AGENT_MODEL") or "deepseek-chat"
        raw_timeout = source.get("CIPHER_AGENT_TIMEOUT_SEC")
        timeout_sec = float(raw_timeout) if raw_timeout else 240.0
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout_sec=timeout_sec,
        )


class GuardedLLMClient:
    """Thin guard around a LangChain chat model or offline fake backend."""

    def __init__(
        self,
        backend: Any = None,
        *,
        max_calls: int = 20,
        config: LLMConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_calls < 0:
            raise ValueError("max_calls must be non-negative")
        self._backend: Any = backend
        self.max_calls = max_calls
        self.config = config or LLMConfig.from_env()
        self._clock = clock or time.perf_counter
        self.call_count = 0
        self.total_latency_sec = 0.0
        self.call_log: list[dict[str, Any]] = []

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.call_count)

    def _reserve_call(self) -> None:
        if self.call_count >= self.max_calls:
            raise BudgetExceededError(
                f"LLM call budget exceeded: {self.call_count}/{self.max_calls}"
            )
        self.call_count += 1

    def _record_call(
        self, kind: str, schema_name: str | None, start: float, success: bool
    ) -> None:
        latency = max(0.0, self._clock() - start)
        self.total_latency_sec += latency
        self.call_log.append(
            {
                "kind": kind,
                "schema": schema_name,
                "latency_sec": latency,
                "success": success,
            }
        )

    def _build_backend(self) -> Any:
        if not self.config.api_key:
            raise LLMInvocationError(
                "No LLM backend configured and CIPHER_AGENT_API_KEY is not set"
            )
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "timeout": self.config.timeout_sec,
            "max_retries": 1,
            "api_key": self.config.api_key,
        }
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        return ChatOpenAI(**kwargs)

    def _get_backend(self) -> Any:
        if self._backend is None:
            self._backend = self._build_backend()
        return self._backend

    @staticmethod
    def _coerce_structured(raw: object, schema: type[T]) -> T:
        if isinstance(raw, schema):
            return raw
        if isinstance(raw, BaseModel):
            try:
                return schema.model_validate(raw.model_dump())
            except ValidationError as exc:
                raise LLMInvocationError(
                    f"structured response does not match {schema.__name__}: {exc}"
                ) from exc
        if isinstance(raw, Mapping):
            try:
                return schema.model_validate(dict(raw))
            except ValidationError as exc:
                raise LLMInvocationError(
                    f"structured response does not match {schema.__name__}: {exc}"
                ) from exc
        raise LLMInvocationError(
            f"structured LLM returned unexpected type: {type(raw).__name__}"
        )

    @staticmethod
    def _coerce_text(raw: object) -> str:
        if isinstance(raw, str):
            return raw
        if isinstance(raw, Mapping):
            content = raw.get("content")
            if isinstance(content, str):
                return content
        content = getattr(raw, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, Mapping):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        raise LLMInvocationError(f"LLM returned non-text payload: {type(raw).__name__}")

    def invoke_structured(self, messages: Sequence[MessageLike], schema: type[T]) -> T:
        self._reserve_call()
        start = self._clock()
        success = False
        try:
            backend = self._get_backend()
            invoke_structured = getattr(backend, "invoke_structured", None)
            if callable(invoke_structured):
                raw: object = invoke_structured(messages, schema)
            else:
                with_structured_output = getattr(backend, "with_structured_output", None)
                if not callable(with_structured_output):
                    raise LLMInvocationError(
                        "LLM backend does not support structured invocation"
                    )
                structured = with_structured_output(schema)
                invoke = getattr(structured, "invoke", None)
                if not callable(invoke):
                    raise LLMInvocationError(
                        "structured LLM backend does not expose invoke()"
                    )
                try:
                    raw = invoke(list(messages))
                except LLMInvocationError:
                    raise
                except Exception as exc:
                    raise LLMInvocationError(
                        f"structured LLM call failed: {type(exc).__name__}: {exc}"
                    ) from exc
            result = self._coerce_structured(raw, schema)
            success = True
            return result
        finally:
            self._record_call("structured", schema.__name__, start, success)

    def invoke_text(self, messages: Sequence[MessageLike]) -> str:
        self._reserve_call()
        start = self._clock()
        success = False
        try:
            backend = self._get_backend()
            invoke_text = getattr(backend, "invoke_text", None)
            if callable(invoke_text):
                raw: object = invoke_text(messages)
            else:
                invoke = getattr(backend, "invoke", None)
                if not callable(invoke):
                    raise LLMInvocationError("LLM backend does not support text invocation")
                try:
                    raw = invoke(list(messages))
                except LLMInvocationError:
                    raise
                except Exception as exc:
                    raise LLMInvocationError(
                        f"text LLM call failed: {type(exc).__name__}: {exc}"
                    ) from exc
            text = self._coerce_text(raw)
            success = True
            return text
        finally:
            self._record_call("text", None, start, success)
