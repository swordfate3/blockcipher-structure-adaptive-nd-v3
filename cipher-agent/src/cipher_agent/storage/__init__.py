from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cipher_agent.storage.run_store import (
    FORBIDDEN_SECRET_KEYS,
    FORBIDDEN_SECRET_TOKENS,
    RunAlreadyExistsError,
    RunNotFoundError,
    RunStore,
    RunStoreError,
    RuntimeSecretLeakError,
    assert_no_runtime_secrets,
)

if TYPE_CHECKING:
    from cipher_agent.storage.checkpoint import open_sqlite_checkpointer

__all__ = [
    "FORBIDDEN_SECRET_KEYS",
    "FORBIDDEN_SECRET_TOKENS",
    "RunAlreadyExistsError",
    "RunNotFoundError",
    "RunStore",
    "RunStoreError",
    "RuntimeSecretLeakError",
    "assert_no_runtime_secrets",
    "open_sqlite_checkpointer",
]


def __getattr__(name: str) -> Any:
    if name == "open_sqlite_checkpointer":
        from cipher_agent.storage.checkpoint import open_sqlite_checkpointer

        globals()[name] = open_sqlite_checkpointer
        return open_sqlite_checkpointer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
