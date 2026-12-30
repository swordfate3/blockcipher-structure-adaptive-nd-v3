"""Deterministic document & sandbox tools exposed to the Pi SDK extractor."""

from __future__ import annotations

import base64
import importlib.util
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from cipher_agent.extraction.pdf_reader import IngestedDocument
from cipher_agent.extraction.sandbox import run_sandbox_probe, verify_cipher_code
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    KatVector,
    SandboxVerificationReport,
)
from cipher_agent.storage.run_store import (
    RunStore,
    RuntimeSecretLeakError,
    assert_no_runtime_secrets,
)

_PAGE_HEADER_RE = re.compile(r"^--- PAGE (\d+) ---$", re.MULTILINE)
_MAX_READ_CHARS = 24_000
_MAX_PREVIEW_CHARS = 4_000
_MAX_IMAGE_EDGE = 1024
_MAX_IMAGE_RENDERS_PER_RUN = 2

_PAGE_INDEX_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("test vector", "test_vector"),
    ("specification", "spec"),
    ("round function", "round"),
    ("s-box", "sbox"),
    ("sbox", "sbox"),
    ("linear layer", "linear"),
    ("key schedule", "key_schedule"),
    ("key scheduling", "key_schedule"),
    ("round constant", "rc"),
    ("decryption", "decrypt"),
    ("appendix", "appendix"),
    ("algorithm ", "algo"),
    ("table ", "table"),
)


def can_render_pdf_images(source_kind: str) -> bool:
    """Return True if input is a PDF and ``pypdfium2`` is importable."""
    if source_kind != "pdf":
        return False
    return importlib.util.find_spec("pypdfium2") is not None


def _split_pdf_pages(doc: IngestedDocument) -> dict[int, str]:
    """Split ``IngestedDocument.text`` back into a 1-indexed page map."""
    if doc.source_kind != "pdf":
        return {}
    matches = list(_PAGE_HEADER_RE.finditer(doc.text))
    if not matches:
        return {1: doc.text} if doc.text else {}
    pages: dict[int, str] = {}
    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(doc.text)
        pages[page_num] = doc.text[start:end].strip()
    return pages


def _sanitize_notes(notes: str) -> str:
    if not notes:
        return ""
    try:
        assert_no_runtime_secrets(notes)
    except RuntimeSecretLeakError:
        return "[redacted: extraction notes contained a forbidden runtime secret token]"
    return notes[:1000]


def _normalize_spec(
    spec: CipherSpecIR,
    doc: IngestedDocument,
    *,
    external_kats: list[KatVector] | None,
    pinned_kats: list[KatVector] | None,
) -> CipherSpecIR:
    update: dict[str, Any] = {
        "source_path": doc.source_path,
        "source_sha256": doc.source_sha256,
    }
    if external_kats:
        update["kat_vectors"] = list(external_kats)
    elif pinned_kats is not None:
        update["kat_vectors"] = list(pinned_kats)
    return spec.model_copy(update=update)


@dataclass
class VerifiedCandidate:
    """Candidate cipher submission that passed deterministic sandbox verification."""

    spec: CipherSpecIR
    python_source: str
    extraction_notes: str
    report: SandboxVerificationReport


@dataclass
class DocumentToolbox:
    """Stateful deterministic tool dispatcher for one cipher extraction run."""

    doc: IngestedDocument
    store: RunStore
    external_kats: list[KatVector] | None = None
    _pages: dict[int, str] = field(init=False, default_factory=dict)
    _lines: list[str] = field(init=False, default_factory=list)
    pinned_kats: list[KatVector] | None = field(init=False, default=None)
    verify_attempts: int = field(init=False, default=0)
    image_renders_used: int = field(init=False, default=0)
    last_report: SandboxVerificationReport | None = field(init=False, default=None)
    verified: VerifiedCandidate | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self._pages = _split_pdf_pages(self.doc)
        self._lines = self.doc.text.splitlines()

    def _build_page_index(self) -> str:
        if self.doc.source_kind != "pdf" or not self._pages:
            return ""
        rows: list[str] = []
        for page_num in sorted(self._pages):
            body = self._pages[page_num]
            low = body.lower()
            tags: list[str] = []
            for kw, label in _PAGE_INDEX_KEYWORDS:
                if kw in low and label not in tags:
                    tags.append(label)
            first_line = ""
            for ln in body.splitlines():
                s = ln.strip()
                if len(s) >= 6:
                    first_line = s[:90]
                    break
            tag_str = f" [{','.join(tags[:5])}]" if tags else ""
            rows.append(f"p.{page_num} ({len(body)}ch){tag_str}: {first_line}")
        return "\n".join(rows[:60])

    def build_document_meta(self) -> dict[str, Any]:
        """Build sanitized metadata + compact initial preview for the Pi worker."""
        preview = self.doc.text[:_MAX_PREVIEW_CHARS]
        if len(self.doc.text) > _MAX_PREVIEW_CHARS:
            preview += (
                f"\n...[preview truncated; total {len(self.doc.text)} chars across "
                f"{self.doc.page_count} page(s); use search_document / read_document_pages]"
            )
        return {
            "source_name": Path(self.doc.source_path).name,
            "source_kind": self.doc.source_kind,
            "page_count": (
                self.doc.page_count
                if self.doc.source_kind == "pdf"
                else max(1, len(self._lines))
            ),
            "text_chars": len(self.doc.text),
            "ocr_used": self.doc.ocr_used,
            "can_render_images": can_render_pdf_images(self.doc.source_kind),
            "page_index": self._build_page_index(),
            "preview_text": preview,
        }

    def search_document(
        self,
        *,
        query: str,
        regex: bool = False,
        max_hits: int = 12,
    ) -> dict[str, Any]:
        cleaned = query.strip()
        if not cleaned:
            return {"ok": False, "error": "query must be non-empty", "content": []}

        limit = max(1, min(30, int(max_hits)))
        flags = re.IGNORECASE | re.MULTILINE
        try:
            pattern = re.compile(cleaned if regex else re.escape(cleaned), flags)
        except re.error as exc:
            return {"ok": False, "error": f"invalid regex: {exc}", "content": []}

        hits: list[str] = []
        if self.doc.source_kind == "pdf" and self._pages:
            for page_num in sorted(self._pages):
                page_text = self._pages[page_num]
                for match in pattern.finditer(page_text):
                    start = max(0, match.start() - 120)
                    end = min(len(page_text), match.end() + 180)
                    snippet = page_text[start:end].replace("\n", " ").strip()
                    hits.append(f"[Page {page_num}] ...{snippet}...")
                    if len(hits) >= limit:
                        break
                if len(hits) >= limit:
                    break
        else:
            for line_no, line in enumerate(self._lines, start=1):
                if pattern.search(line):
                    lo = max(0, line_no - 2)
                    hi = min(len(self._lines), line_no + 2)
                    snippet = " | ".join(
                        f"L{idx}: {self._lines[idx - 1][:160]}"
                        for idx in range(lo + 1, hi + 1)
                    )
                    hits.append(f"[Line {line_no}] {snippet}")
                    if len(hits) >= limit:
                        break

        if not hits:
            text = f"No matches found for {cleaned!r}."
        else:
            text = (
                f"Found {len(hits)} match(es) for {cleaned!r}:\n"
                + "\n".join(hits)
            )
        return {
            "ok": True,
            "content": [{"type": "text", "text": text}],
            "details": {"hit_count": len(hits)},
        }

    def read_document_pages(
        self,
        *,
        start_page: int,
        end_page: int | None = None,
    ) -> dict[str, Any]:
        start = max(1, int(start_page))
        if self.doc.source_kind == "pdf":
            total_pages = max(1, self.doc.page_count)
            end = start if end_page is None else max(start, int(end_page))
            end = min(end, start + 5, total_pages)
            if start > total_pages:
                return {
                    "ok": False,
                    "error": f"start_page {start} exceeds PDF page count {total_pages}",
                    "content": [],
                }
            parts: list[str] = []
            for p in range(start, end + 1):
                body = self._pages.get(p, "(no extractable text on this page)")
                parts.append(f"--- PAGE {p} / {total_pages} ---\n{body}")
            text = "\n\n".join(parts)
            if len(text) > _MAX_READ_CHARS:
                text = (
                    text[:_MAX_READ_CHARS]
                    + f"\n...[truncated {len(text) - _MAX_READ_CHARS} chars; read fewer pages]"
                )
            return {
                "ok": True,
                "content": [
                    {
                        "type": "text",
                        "text": f"<UNTRUSTED_SOURCE_DATA>\n{text}\n</UNTRUSTED_SOURCE_DATA>",
                    }
                ],
                "details": {"start_page": start, "end_page": end, "total_pages": total_pages},
            }

        total_lines = max(1, len(self._lines))
        if start > total_lines:
            return {
                "ok": False,
                "error": f"start_page (line) {start} exceeds total lines {total_lines}",
                "content": [],
            }
        end = (start + 119) if end_page is None else max(start, int(end_page))
        end = min(end, start + 249, total_lines)
        chunk = "\n".join(
            f"{idx}: {self._lines[idx - 1]}" for idx in range(start, end + 1)
        )
        if len(chunk) > _MAX_READ_CHARS:
            chunk = (
                chunk[:_MAX_READ_CHARS]
                + f"\n...[truncated {len(chunk) - _MAX_READ_CHARS} chars]"
            )
        return {
            "ok": True,
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"<UNTRUSTED_SOURCE_DATA>\n"
                        f"Lines {start}..{end} / {total_lines}:\n{chunk}\n"
                        f"</UNTRUSTED_SOURCE_DATA>"
                    ),
                }
            ],
            "details": {"start_line": start, "end_line": end, "total_lines": total_lines},
        }

    def render_pdf_page_image(
        self,
        *,
        page: int,
        dpi: int = 110,
    ) -> dict[str, Any]:
        if self.doc.source_kind != "pdf":
            return {
                "ok": False,
                "error": "render_pdf_page_image is only available for PDF documents",
                "content": [],
            }
        if self.image_renders_used >= _MAX_IMAGE_RENDERS_PER_RUN:
            return {
                "ok": False,
                "error": (
                    f"image render cap reached ({_MAX_IMAGE_RENDERS_PER_RUN} pages max "
                    "per extraction to keep latency bounded); use read_document_pages instead"
                ),
                "content": [],
            }
        page_num = int(page)
        if page_num < 1 or page_num > self.doc.page_count:
            return {
                "ok": False,
                "error": f"page {page_num} out of range 1..{self.doc.page_count}",
                "content": [],
            }
        try:
            import pypdfium2 as pdfium
        except ImportError:
            return {
                "ok": False,
                "error": "pypdfium2 is not installed in this environment",
                "content": [],
            }

        clamped_dpi = max(96, min(180, int(dpi)))
        scale = clamped_dpi / 72.0
        pdf = pdfium.PdfDocument(self.doc.source_path)
        try:
            pdf_page = pdf[page_num - 1]
            try:
                bitmap = pdf_page.render(scale=scale)
                pil_image = bitmap.to_pil()
                if max(pil_image.width, pil_image.height) > _MAX_IMAGE_EDGE:
                    pil_image.thumbnail((_MAX_IMAGE_EDGE, _MAX_IMAGE_EDGE))
                buf = io.BytesIO()
                pil_image.save(buf, format="PNG", optimize=True)
                raw_png = buf.getvalue()
                width, height = pil_image.size
            finally:
                pdf_page.close()
        finally:
            pdf.close()

        self.image_renders_used += 1
        encoded = base64.b64encode(raw_png).decode("ascii")
        return {
            "ok": True,
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Rendered PDF page {page_num}/{self.doc.page_count} "
                        f"at {clamped_dpi} DPI ({width}x{height} px, {len(raw_png)} bytes). "
                        f"Inspect tables, S-boxes, and formulas carefully."
                    ),
                },
                {
                    "type": "image",
                    "data": encoded,
                    "mimeType": "image/png",
                },
            ],
            "details": {
                "page": page_num,
                "dpi": clamped_dpi,
                "width": width,
                "height": height,
                "bytes": len(raw_png),
            },
        }

    def probe_cipher_python(self, *, code: str) -> dict[str, Any]:
        if not code.strip():
            return {"ok": False, "error": "code must be non-empty", "content": []}
        ok, output = run_sandbox_probe(code)
        return {
            "ok": True,
            "content": [
                {
                    "type": "text",
                    "text": f"PROBE_OK={ok}\n{output}",
                }
            ],
            "details": {"probe_ok": ok},
        }

    def submit_and_verify_cipher(
        self,
        *,
        spec: dict[str, Any],
        python_source: str,
        extraction_notes: str = "",
    ) -> dict[str, Any]:
        attempt = self.verify_attempts
        self.verify_attempts += 1

        try:
            parsed_spec = CipherSpecIR.model_validate(spec)
        except ValidationError as exc:
            err_lines = [
                f"{'.'.join(str(p) for p in item['loc'])}: {item['msg']}"
                for item in exc.errors()[:10]
            ]
            self.store.append_event(
                {
                    "event": "cipher_verification_attempt",
                    "extractor": "pi_sdk",
                    "attempt": attempt,
                    "passed": False,
                    "ast_safe": False,
                    "roundtrip_ok": False,
                    "kat_status": "FAIL",
                    "avalanche_ok": False,
                    "code_sha256": "",
                    "error_count": len(err_lines),
                    "errors": err_lines[:8],
                }
            )
            return {
                "ok": True,
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "VERIFIED=false\nCipherSpecIR schema validation failed:\n"
                            + "\n".join(f"- {line}" for line in err_lines)
                        ),
                    }
                ],
                "details": {"passed": False, "errors": err_lines},
            }

        normalized = _normalize_spec(
            parsed_spec,
            self.doc,
            external_kats=self.external_kats,
            pinned_kats=self.pinned_kats,
        )
        if self.pinned_kats is None and not self.external_kats and normalized.kat_vectors:
            self.pinned_kats = list(normalized.kat_vectors)

        report = verify_cipher_code(python_source, normalized)
        self.last_report = report

        self.store.append_event(
            {
                "event": "cipher_verification_attempt",
                "extractor": "pi_sdk",
                "attempt": attempt,
                "passed": report.passed,
                "ast_safe": report.ast_safe,
                "roundtrip_ok": report.roundtrip_ok,
                "kat_status": report.kat_status,
                "avalanche_ok": report.avalanche_ok,
                "code_sha256": report.code_sha256,
                "error_count": len(report.errors),
                "errors": report.errors[:8],
            }
        )

        clean_notes = _sanitize_notes(extraction_notes)
        if report.passed:
            self.verified = VerifiedCandidate(
                spec=normalized,
                python_source=python_source,
                extraction_notes=clean_notes,
                report=report,
            )
            submission = {
                "spec": normalized.model_dump(mode="json"),
                "python_source": python_source,
                "extraction_notes": clean_notes,
                "code_sha256": report.code_sha256,
                "kat_status": report.kat_status,
            }
            return {
                "ok": True,
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"VERIFIED=true\n"
                            f"cipher={normalized.name}, family={normalized.family}, "
                            f"block_bits={normalized.block_bits}, key_bits={normalized.key_bits}, "
                            f"total_rounds={normalized.total_rounds}, "
                            f"kat_status={report.kat_status}, "
                            f"code_sha256={report.code_sha256[:16]}\n"
                            "All deterministic sandbox checks passed. "
                            "Stop calling tools and finish now."
                        ),
                    }
                ],
                "details": {
                    "passed": True,
                    "submission": submission,
                },
            }

        diag_lines = [
            "VERIFIED=false",
            f"ast_safe={report.ast_safe}, roundtrip_ok={report.roundtrip_ok}, "
            f"kat_status={report.kat_status}, avalanche_ok={report.avalanche_ok}",
            "Errors:",
            *(f"- {err}" for err in report.errors[:16]),
            "Fix the implementation (never alter authoritative KAT vectors) "
            "and call submit_and_verify_cipher again.",
        ]
        return {
            "ok": True,
            "content": [{"type": "text", "text": "\n".join(diag_lines)}],
            "details": {
                "passed": False,
                "errors": list(report.errors),
            },
        }

    def dispatch(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a tool_request from the Pi SDK worker."""
        try:
            if tool == "search_document":
                return self.search_document(
                    query=str(args.get("query", "")),
                    regex=bool(args.get("regex", False)),
                    max_hits=int(args.get("max_hits", 12)),
                )
            if tool == "read_document_pages":
                raw_end = args.get("end_page")
                return self.read_document_pages(
                    start_page=int(args.get("start_page", 1)),
                    end_page=int(raw_end) if raw_end is not None else None,
                )
            if tool == "render_pdf_page_image":
                return self.render_pdf_page_image(
                    page=int(args.get("page", 1)),
                    dpi=int(args.get("dpi", 110)),
                )
            if tool == "probe_cipher_python":
                return self.probe_cipher_python(code=str(args.get("code", "")))
            if tool == "submit_and_verify_cipher":
                raw_spec = args.get("spec")
                if not isinstance(raw_spec, dict):
                    return {
                        "ok": False,
                        "error": "spec must be a JSON object",
                        "content": [],
                    }
                return self.submit_and_verify_cipher(
                    spec=raw_spec,
                    python_source=str(args.get("python_source", "")),
                    extraction_notes=str(args.get("extraction_notes", "")),
                )
            return {
                "ok": False,
                "error": f"unknown extraction tool: {tool}",
                "content": [],
            }
        except Exception as exc:  # pragma: no cover - defensive boundary
            return {
                "ok": False,
                "error": f"tool '{tool}' raised {type(exc).__name__}: {exc}",
                "content": [],
            }


def serialize_external_kats(
    external_kats: Sequence[KatVector] | None,
) -> list[dict[str, Any]]:
    if not external_kats:
        return []
    return [kat.model_dump(mode="json") for kat in external_kats]
