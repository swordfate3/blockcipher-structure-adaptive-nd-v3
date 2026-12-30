"""Cipher specification extraction, verification sandbox, and Pi SDK bridge.

Submodules are resolved lazily via PEP 562 ``__getattr__`` so deterministic
numeric tools (e.g. ``cipher_agent.extraction.sandbox``) can run on pure
PyTorch GPU training hosts without importing ``langchain_core``.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cipher_agent.extraction.codegen import (
        CipherExtractionError,
        GeneratedCipherBundle,
        extract_and_verify_cipher,
    )
    from cipher_agent.extraction.pdf_reader import (
        IngestedDocument,
        SourceKind,
        read_source_document,
    )
    from cipher_agent.extraction.pi_extractor import (
        PiExtractorStatus,
        extract_and_verify_cipher_via_pi,
        probe_pi_extractor_runtime,
    )
    from cipher_agent.extraction.prompts import (
        build_extraction_messages,
        build_repair_messages,
    )
    from cipher_agent.extraction.sandbox import (
        ALLOWED_IMPORTS,
        FORBIDDEN_CALLS,
        check_ast_safety,
        run_sandbox_probe,
        verify_cipher_code,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "CipherExtractionError": ("cipher_agent.extraction.codegen", "CipherExtractionError"),
    "GeneratedCipherBundle": ("cipher_agent.extraction.codegen", "GeneratedCipherBundle"),
    "extract_and_verify_cipher": (
        "cipher_agent.extraction.codegen",
        "extract_and_verify_cipher",
    ),
    "IngestedDocument": ("cipher_agent.extraction.pdf_reader", "IngestedDocument"),
    "SourceKind": ("cipher_agent.extraction.pdf_reader", "SourceKind"),
    "read_source_document": ("cipher_agent.extraction.pdf_reader", "read_source_document"),
    "PiExtractorStatus": ("cipher_agent.extraction.pi_extractor", "PiExtractorStatus"),
    "extract_and_verify_cipher_via_pi": (
        "cipher_agent.extraction.pi_extractor",
        "extract_and_verify_cipher_via_pi",
    ),
    "probe_pi_extractor_runtime": (
        "cipher_agent.extraction.pi_extractor",
        "probe_pi_extractor_runtime",
    ),
    "build_extraction_messages": (
        "cipher_agent.extraction.prompts",
        "build_extraction_messages",
    ),
    "build_repair_messages": ("cipher_agent.extraction.prompts", "build_repair_messages"),
    "ALLOWED_IMPORTS": ("cipher_agent.extraction.sandbox", "ALLOWED_IMPORTS"),
    "FORBIDDEN_CALLS": ("cipher_agent.extraction.sandbox", "FORBIDDEN_CALLS"),
    "check_ast_safety": ("cipher_agent.extraction.sandbox", "check_ast_safety"),
    "run_sandbox_probe": ("cipher_agent.extraction.sandbox", "run_sandbox_probe"),
    "verify_cipher_code": ("cipher_agent.extraction.sandbox", "verify_cipher_code"),
}

__all__ = [
    "ALLOWED_IMPORTS",
    "FORBIDDEN_CALLS",
    "CipherExtractionError",
    "GeneratedCipherBundle",
    "IngestedDocument",
    "PiExtractorStatus",
    "SourceKind",
    "build_extraction_messages",
    "build_repair_messages",
    "check_ast_safety",
    "extract_and_verify_cipher",
    "extract_and_verify_cipher_via_pi",
    "probe_pi_extractor_runtime",
    "read_source_document",
    "run_sandbox_probe",
    "verify_cipher_code",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value
