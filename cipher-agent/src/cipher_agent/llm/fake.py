from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from cipher_agent.llm.client import LLMInvocationError

T = TypeVar("T", bound=BaseModel)


class FakeResponseExhaustedError(RuntimeError):
    """Raised when the scripted fake LLM has no remaining response."""


class FakeStructuredLLM:
    """Deterministic offline test double for structured and text LLM calls."""

    def __init__(
        self,
        structured_sequence: Sequence[Any] | None = None,
        *,
        structured_responses: Mapping[type[BaseModel] | str, Sequence[Any]] | None = None,
        text_responses: Sequence[Any] | None = None,
        default_text: str | None = None,
    ) -> None:
        self._schema_queues: dict[type[BaseModel] | str, deque[Any]] = {}
        if structured_responses:
            for key, values in structured_responses.items():
                self._schema_queues[key] = deque(values)
        self._sequence: deque[Any] = deque(structured_sequence or [])
        self._text: deque[Any] = deque(text_responses or [])
        self.default_text = default_text
        self.call_count = 0
        self.calls: list[dict[str, Any]] = []

    def _pop_schema_item(self, schema: type[BaseModel]) -> Any:
        queue = self._schema_queues.get(schema)
        if queue is None:
            queue = self._schema_queues.get(schema.__name__)
        if queue:
            return queue.popleft()
        if self._sequence:
            return self._sequence.popleft()
        raise FakeResponseExhaustedError(
            f"no scripted structured response for {schema.__name__}"
        )

    @staticmethod
    def _materialize(item: Any, messages: Sequence[Any], schema: type[T]) -> T:
        if callable(item) and not isinstance(item, (BaseModel, dict, str)):
            item = item(messages, schema)
        if isinstance(item, schema):
            return item
        if isinstance(item, BaseModel):
            try:
                return schema.model_validate(item.model_dump())
            except ValidationError as exc:
                raise LLMInvocationError(
                    f"scripted response does not match {schema.__name__}: {exc}"
                ) from exc
        if isinstance(item, Mapping):
            try:
                return schema.model_validate(dict(item))
            except ValidationError as exc:
                raise LLMInvocationError(
                    f"scripted response does not match {schema.__name__}: {exc}"
                ) from exc
        raise LLMInvocationError(
            f"scripted structured response has unexpected type: {type(item).__name__}"
        )

    def invoke_structured(self, messages: Sequence[Any], schema: type[T]) -> T:
        self.call_count += 1
        self.calls.append({"kind": "structured", "schema": schema.__name__})
        item = self._pop_schema_item(schema)
        return self._materialize(item, messages, schema)

    def invoke_text(self, messages: Sequence[Any]) -> str:
        self.call_count += 1
        self.calls.append({"kind": "text"})
        if self._text:
            item = self._text.popleft()
        elif self.default_text is not None:
            item = self.default_text
        else:
            raise FakeResponseExhaustedError("no scripted text response")
        if callable(item) and not isinstance(item, str):
            item = item(messages)
        if isinstance(item, str):
            return item
        raise LLMInvocationError(
            f"scripted text response has unexpected type: {type(item).__name__}"
        )

