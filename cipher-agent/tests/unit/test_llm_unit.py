from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, ConfigDict

from cipher_agent.llm import (
    BudgetExceededError,
    FakeResponseExhaustedError,
    FakeStructuredLLM,
    GuardedLLMClient,
    LLMConfig,
    LLMInvocationError,
)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int


class OtherAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str


def test_llm_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CIPHER_AGENT_API_KEY", "sk-secret-value")
    monkeypatch.setenv("CIPHER_AGENT_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("CIPHER_AGENT_MODEL", "custom-model")
    config = LLMConfig.from_env()
    assert config.api_key == "sk-secret-value"
    assert config.base_url == "https://example.invalid/v1"
    assert config.model == "custom-model"
    assert "sk-secret-value" not in repr(config)

    monkeypatch.delenv("CIPHER_AGENT_API_KEY")
    monkeypatch.delenv("CIPHER_AGENT_BASE_URL")
    monkeypatch.delenv("CIPHER_AGENT_MODEL")
    default = LLMConfig.from_env()
    assert default.api_key is None
    assert default.base_url is None
    assert default.model == "deepseek-chat"

    custom = LLMConfig.from_env(
        {"CIPHER_AGENT_API_KEY": "k", "CIPHER_AGENT_BASE_URL": "http://localhost:8000/v1"}
    )
    assert custom.api_key == "k"
    assert custom.model == "deepseek-chat"


def test_llm_config_forbids_extra_fields() -> None:
    with pytest.raises(ValueError):
        LLMConfig.model_validate({"unknown": 1})


def test_guarded_client_structured_and_text_with_fake() -> None:
    fake = FakeStructuredLLM(
        structured_responses={Answer: [Answer(value=7), {"value": 8}]},
        text_responses=["first text", "second text"],
    )
    client = GuardedLLMClient(fake, max_calls=10)
    messages = [HumanMessage(content="hello")]

    first = client.invoke_structured(messages, Answer)
    second = client.invoke_structured(messages, Answer)
    text = client.invoke_text(messages)

    assert first == Answer(value=7)
    assert second == Answer(value=8)
    assert text == "first text"
    assert client.call_count == 3
    assert client.remaining_calls == 7
    assert client.total_latency_sec >= 0.0
    assert len(client.call_log) == 3
    assert client.call_log[0]["kind"] == "structured"
    assert client.call_log[2]["kind"] == "text"


def test_guarded_client_enforces_max_calls() -> None:
    fake = FakeStructuredLLM(
        structured_responses={Answer: [Answer(value=1), Answer(value=2), Answer(value=3)]},
        text_responses=["never used"],
    )
    client = GuardedLLMClient(backend=fake, max_calls=2)
    assert client.invoke_structured([HumanMessage(content="a")], Answer) == Answer(value=1)
    assert client.invoke_text([HumanMessage(content="b")]) == "never used"
    with pytest.raises(BudgetExceededError):
        client.invoke_structured([HumanMessage(content="c")], Answer)
    assert client.call_count == 2

    zero_budget = GuardedLLMClient(fake, max_calls=0)
    with pytest.raises(BudgetExceededError):
        zero_budget.invoke_text([HumanMessage(content="x")])
    assert zero_budget.call_count == 0


def test_guarded_client_wraps_langchain_style_backend() -> None:
    class _Structured:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, messages: Sequence[Any]) -> dict[str, Any]:
            return {"value": len(messages) + 10}

    class _Backend:
        def with_structured_output(self, schema: type[BaseModel]) -> _Structured:
            return _Structured(schema)

        def invoke(self, messages: Sequence[Any]) -> AIMessage:
            return AIMessage(content=f"seen {len(messages)}")

    client = GuardedLLMClient(_Backend(), max_calls=5)
    answer = client.invoke_structured([HumanMessage(content="hi")], Answer)
    assert answer == Answer(value=11)
    assert client.invoke_text([HumanMessage(content="hi")]) == "seen 1"
    assert client.call_count == 2


def test_guarded_client_raises_on_missing_backend() -> None:
    client = GuardedLLMClient(config=LLMConfig(), max_calls=2)
    with pytest.raises(LLMInvocationError):
        client.invoke_text([HumanMessage(content="hi")])
    assert client.call_count == 1


def test_guarded_client_validates_wrong_structured_type() -> None:
    fake = FakeStructuredLLM(structured_sequence=[OtherAnswer(label="x")])
    client = GuardedLLMClient(fake, max_calls=3)
    with pytest.raises(LLMInvocationError):
        client.invoke_structured([HumanMessage(content="hi")], Answer)
    assert client.call_count == 1


def test_fake_sequence_callables_and_exhaustion() -> None:
    fake = FakeStructuredLLM(
        structured_sequence=[
            Answer(value=1),
            lambda messages, schema: schema(value=2),
        ],
        text_responses=["alpha"],
    )
    client = GuardedLLMClient(fake, max_calls=10)
    assert client.invoke_structured([], Answer) == Answer(value=1)
    assert client.invoke_structured([], Answer) == Answer(value=2)
    assert client.invoke_text([]) == "alpha"
    with pytest.raises(FakeResponseExhaustedError):
        client.invoke_structured([], Answer)
    with pytest.raises(FakeResponseExhaustedError):
        client.invoke_text([])
    assert client.call_count == 5


def test_fake_by_schema_name_and_direct_calls() -> None:
    fake = FakeStructuredLLM(structured_responses={"Answer": [Answer(value=42)]})
    result = fake.invoke_structured([HumanMessage(content="x")], Answer)
    assert result == Answer(value=42)
    assert fake.call_count == 1
    with pytest.raises(FakeResponseExhaustedError):
        fake.invoke_structured([HumanMessage(content="x")], OtherAnswer)
    with pytest.raises(FakeResponseExhaustedError):
        fake.invoke_text([])


def test_guarded_client_with_fake_from_keyword_and_max_calls_property() -> None:
    fake = FakeStructuredLLM(text_responses=["ok"])
    client = GuardedLLMClient(backend=fake, max_calls=1, config=LLMConfig(model="m"))
    assert client.max_calls == 1
    assert client.config.model == "m"
    assert client.invoke_text([HumanMessage(content="hello")]) == "ok"
    with pytest.raises(BudgetExceededError):
        client.invoke_text([HumanMessage(content="again")])


class _DummyResponse:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text


class _DummyAPIError(RuntimeError):
    def __init__(self, message: str, *, status_code: int, body_text: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = _DummyResponse(status_code, body_text)


def test_llm_config_max_retries_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CIPHER_AGENT_MAX_RETRIES", raising=False)
    assert LLMConfig.from_env().max_retries == 3

    monkeypatch.setenv("CIPHER_AGENT_MAX_RETRIES", "5")
    assert LLMConfig.from_env().max_retries == 5


def test_guarded_client_retries_transient_502_and_succeeds() -> None:
    attempts = 0
    sleeps: list[float] = []

    class _FlakyStructured:
        def invoke(self, messages: Sequence[Any]) -> dict[str, Any]:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise _DummyAPIError(
                    "Error code: 502",
                    status_code=502,
                    body_text="<html>502 Bad Gateway</html>",
                )
            return {"value": 99}

    class _FlakyBackend:
        def with_structured_output(self, schema: type[BaseModel]) -> _FlakyStructured:
            return _FlakyStructured()

    cfg = LLMConfig(
        api_key="sk-top-secret-key",
        base_url="https://gateway.example.invalid/v1",
        model="deepseek-flash",
        max_retries=3,
    )
    client = GuardedLLMClient(
        _FlakyBackend(),
        max_calls=2,
        config=cfg,
        sleep=sleeps.append,
    )
    result = client.invoke_structured([HumanMessage(content="extract")], Answer)
    assert result == Answer(value=99)
    assert attempts == 3
    assert client.call_count == 1
    assert sleeps == [2.0, 4.0]


def test_guarded_client_502_exhausted_reports_host_status_and_redacts_secret() -> None:
    sleeps: list[float] = []

    class _Always502Backend:
        def invoke(self, messages: Sequence[Any]) -> AIMessage:
            raise _DummyAPIError(
                "Error code: 502 with sk-top-secret-key",
                status_code=502,
                body_text="Bad Gateway upstream timeout sk-top-secret-key",
            )

    cfg = LLMConfig(
        api_key="sk-top-secret-key",
        base_url="https://gateway.example.invalid/v1",
        model="deepseek-flash",
        max_retries=2,
    )
    client = GuardedLLMClient(
        _Always502Backend(),
        max_calls=5,
        config=cfg,
        sleep=sleeps.append,
    )
    with pytest.raises(LLMInvocationError) as exc_info:
        client.invoke_text([HumanMessage(content="ping")])

    msg = str(exc_info.value)
    assert "status=502" in msg
    assert "model=deepseek-flash" in msg
    assert "host=gateway.example.invalid" in msg
    assert "retries=2" in msg
    assert "Bad Gateway" in msg
    assert "sk-top-secret-key" not in msg
    assert sleeps == [2.0, 4.0]
    assert client.call_count == 1


def test_guarded_client_does_not_retry_non_transient_401() -> None:
    attempts = 0
    sleeps: list[float] = []

    class _AuthFailStructured:
        def invoke(self, messages: Sequence[Any]) -> dict[str, Any]:
            nonlocal attempts
            attempts += 1
            raise _DummyAPIError("Error code: 401", status_code=401, body_text="Unauthorized")

    class _AuthFailBackend:
        def with_structured_output(self, schema: type[BaseModel]) -> _AuthFailStructured:
            return _AuthFailStructured()

    cfg = LLMConfig(
        api_key="sk-bad",
        base_url="https://gateway.example.invalid/v1",
        model="deepseek-flash",
        max_retries=3,
    )
    client = GuardedLLMClient(
        _AuthFailBackend(),
        max_calls=5,
        config=cfg,
        sleep=sleeps.append,
    )
    with pytest.raises(LLMInvocationError) as exc_info:
        client.invoke_structured([HumanMessage(content="extract")], Answer)

    assert attempts == 1
    assert sleeps == []
    assert "status=401" in str(exc_info.value)


def test_llm_config_thinking_window_and_max_tokens_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = LLMConfig.from_env(
        {
            "CIPHER_AGENT_API_KEY": "sk-hidden",
            "CIPHER_AGENT_BASE_URL": "https://swordfate.cn/v1",
            "CIPHER_AGENT_MODEL": "deepseek-flash",
            "CIPHER_AGENT_TEMPERATURE": "0.2",
            "CIPHER_AGENT_THINKING_LEVEL": "none",
            "CIPHER_AGENT_CONTEXT_WINDOW": "1048576",
            "CIPHER_AGENT_MAX_TOKENS": "32000",
            "CIPHER_AGENT_MAX_SOURCE_CHARS": "180000",
        }
    )
    assert cfg.thinking_level == "off"
    assert cfg.resolved_reasoning_effort() == "none"
    assert cfg.context_window == 1048576
    assert cfg.max_tokens == 32000
    assert cfg.max_source_chars == 180000
    assert cfg.effective_source_chars() == 180000
    assert cfg.effective_repair_source_chars() == 135000
    summary = cfg.public_summary()
    assert summary["model"] == "deepseek-flash"
    assert summary["base_url_host"] == "swordfate.cn"
    assert summary["thinking_level"] == "off"
    assert summary["reasoning_effort"] == "none"
    assert summary["context_window"] == 1048576
    assert summary["max_tokens"] == 32000
    assert "sk-hidden" not in str(summary)

    # Derived source char budget scales with context_window when max_source_chars is unset
    small_ctx = LLMConfig(context_window=16384, max_tokens=4096)
    large_ctx = LLMConfig(context_window=1048576, max_tokens=32000)
    assert 8_000 <= small_ctx.effective_source_chars() < 40_000
    assert large_ctx.effective_source_chars() == 400_000

    # Explicit reasoning_effort overrides default thinking_level mapping
    custom_effort = LLMConfig(thinking_level="off", reasoning_effort="off")
    assert custom_effort.resolved_reasoning_effort() == "off"

    # Responses API protocol from env
    resp_cfg = LLMConfig.from_env(
        {
            "CIPHER_AGENT_API_KEY": "sk-resp",
            "CIPHER_AGENT_API_TYPE": "openai-responses",
            "CIPHER_AGENT_MODEL": "sol",
            "CIPHER_AGENT_THINKING_LEVEL": "high",
        }
    )
    assert resp_cfg.api_type == "openai-responses"
    assert resp_cfg.public_summary()["api_type"] == "openai-responses"
