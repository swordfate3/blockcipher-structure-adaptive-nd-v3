from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict
from pypdf import PdfReader

SourceKind = Literal["pdf", "python", "c_cpp", "text"]

_PYTHON_SUFFIXES = frozenset({".py"})
_C_CPP_SUFFIXES = frozenset({".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".hh", ".hxx"})
_TEXT_SUFFIXES = frozenset({".txt", ".md"})


class IngestedDocument(BaseModel):
    """Normalized text extracted from a paper or cipher source file."""

    model_config = ConfigDict(extra="forbid")

    source_path: str
    source_kind: SourceKind
    source_sha256: str
    text: str
    page_count: int
    ocr_used: bool


def _decode_source(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace")


def _classify_suffix(suffix: str) -> SourceKind:
    if suffix == ".pdf":
        return "pdf"
    if suffix in _PYTHON_SUFFIXES:
        return "python"
    if suffix in _C_CPP_SUFFIXES:
        return "c_cpp"
    if suffix in _TEXT_SUFFIXES:
        return "text"
    raise ValueError(f"unsupported source file extension: {suffix or '<none>'}")


def _read_pdf(
    path: Path, ocr_hook: Callable[[Path], str] | None
) -> tuple[str, int, bool]:
    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # pypdf raises several concrete exception types
        raise ValueError(f"failed to read PDF document {path}: {exc}") from exc
    pages = list(reader.pages)
    page_count = len(pages)
    chunks: list[str] = []
    for idx, page in enumerate(pages, start=1):
        extracted = page.extract_text()
        if extracted:
            chunks.append(f"--- PAGE {idx} ---\n{extracted}")
    text = "\n\n".join(chunks).strip()
    ocr_used = False
    if not text and ocr_hook is not None:
        text = ocr_hook(path)
        ocr_used = True
    return text, page_count, ocr_used


def read_source_document(
    path: Path,
    ocr_hook: Callable[[Path], str] | None = None,
) -> IngestedDocument:
    """Read a PDF paper or source file into a normalized document.

    PDFs are parsed with ``pypdf``. If no extractable text is found and
    ``ocr_hook`` is provided, the hook is invoked and ``ocr_used`` is set.
    Source files are decoded as UTF-8 (with replacement on invalid bytes) and
    reported with ``page_count=1``.
    """

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    suffix = source_path.suffix.lower()
    source_kind = _classify_suffix(suffix)
    raw = source_path.read_bytes()
    source_sha256 = hashlib.sha256(raw).hexdigest()

    if source_kind == "pdf":
        text, page_count, ocr_used = _read_pdf(source_path, ocr_hook)
    else:
        text = _decode_source(raw)
        page_count = 1
        ocr_used = False

    return IngestedDocument(
        source_path=str(source_path),
        source_kind=source_kind,
        source_sha256=source_sha256,
        text=text,
        page_count=page_count,
        ocr_used=ocr_used,
    )
