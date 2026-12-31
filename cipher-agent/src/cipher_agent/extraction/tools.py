"""Deterministic document & sandbox tools exposed to the Pi SDK extractor."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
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
_FENCE_BLOCK_RE = re.compile(
    r"^\s*```(?:python|py)?\s*\n(.*?)\n```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_HEX_LONG_RE = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_HEX_SPACED_RE = re.compile(r"(?:[0-9a-fA-F]{2}[ \t]+){7,}[0-9a-fA-F]{2}")
_HEX_GROUPED_RE = re.compile(
    r"\b(?:[0-9a-fA-F]{2,4}[_ \t]+){3,}[0-9a-fA-F]{2,4}\b"
)
_TEST_VECTOR_KEYWORD_RE = re.compile(
    r"test[\s-]*vector|known[\s-]*answer|(?<![a-z0-9])kat(?:s)?(?![a-z0-9])",
    re.IGNORECASE,
)
_MAX_READ_CHARS = 24_000
_MAX_PREVIEW_CHARS = 4_000
_MAX_IMAGE_EDGE = 1024
_MAX_IMAGE_RENDERS_PER_RUN = 2

_FAMILY_ALIASES: dict[str, str] = {
    "spn": "SPN",
    "substitution-permutation": "SPN",
    "substitution permutation": "SPN",
    "feistel": "Feistel",
    "gfn": "Feistel",
    "generalized feistel": "Feistel",
    "balanced feistel": "Feistel",
    "unbalanced feistel": "Feistel",
    "arx": "ARX",
    "hybrid": "Hybrid",
    "unknown": "Unknown",
}
_SPEC_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "family",
        "block_bits",
        "key_bits",
        "total_rounds",
        "bit_order",
        "word_layout",
        "final_round",
        "recommended_input_diff_hex",
        "kat_vectors",
        "source_path",
        "source_sha256",
    }
)
_FINAL_ROUND_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "operations",
        "has_bit_permutation",
        "has_word_rotations",
        "word_rotations",
        "has_modular_addition",
        "has_linear_mix",
        "feistel_like",
        "notes",
    }
)


def strip_markdown_code_fences(source: str) -> str:
    """Remove accidental markdown ```python ... ``` wrappers emitted by small models."""
    text = source.strip()
    match = _FENCE_BLOCK_RE.match(text)
    if match:
        return match.group(1).strip() + "\n"
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip() + "\n"
    return source


def _clean_hex_str(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    cleaned = raw.strip()
    if cleaned.lower().startswith("0x"):
        cleaned = cleaned[2:]
    cleaned = re.sub(r"[\s_\-]+", "", cleaned)
    return cleaned


def _coerce_int(raw: Any) -> Any:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if re.fullmatch(r"-?\d+", stripped):
            return int(stripped)
    return raw


def _coerce_bool(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no", ""}:
            return False
    return default


def coerce_spec_for_validation(raw_spec: Any) -> dict[str, Any]:
    """Normalize common small-model formatting quirks without altering KAT values.

    Handles JSON-string specs, unknown extra keys, lowercase/aliased family
    names, string integers, omitted optional/defaultable fields, ``0x`` or
    space-separated hex formatting, and common KAT field aliases.
    """
    parsed: Any = raw_spec
    if isinstance(raw_spec, str):
        text = strip_markdown_code_fences(raw_spec).strip()
        parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("spec must be a JSON object")

    # Preserve KAT vectors supplied under common small-model top-level aliases
    # before filtering unknown keys.
    if parsed.get("kat_vectors") is None:
        for alias in ("kat_vector", "kats", "test_vectors"):
            candidate = parsed.get(alias)
            if candidate is None:
                for raw_key, raw_val in parsed.items():
                    if isinstance(raw_key, str) and raw_key.lower() == alias:
                        candidate = raw_val
                        break
            if candidate is not None:
                parsed = {**parsed, "kat_vectors": candidate}
                break

    data: dict[str, Any] = {
        k: v for k, v in parsed.items() if k in _SPEC_ALLOWED_KEYS
    }

    # Normalize family name
    raw_family = data.get("family")
    if isinstance(raw_family, str):
        norm_fam = _FAMILY_ALIASES.get(raw_family.strip().lower())
        if norm_fam is None:
            low = raw_family.strip().lower()
            if "feistel" in low:
                norm_fam = "Feistel"
            elif "arx" in low:
                norm_fam = "ARX"
            elif "spn" in low:
                norm_fam = "SPN"
            elif "hybrid" in low:
                norm_fam = "Hybrid"
            else:
                norm_fam = "Unknown"
        data["family"] = norm_fam

    for int_field in ("block_bits", "key_bits", "total_rounds"):
        if int_field in data:
            data[int_field] = _coerce_int(data[int_field])

    # Default bit_order and provenance strings
    raw_order = data.get("bit_order")
    if not raw_order or (isinstance(raw_order, str) and raw_order.strip().upper() == "MSB0"):
        data["bit_order"] = "MSB0"
    data.setdefault("source_path", "")
    data.setdefault("source_sha256", "")
    if data["source_path"] is None:
        data["source_path"] = ""
    if data["source_sha256"] is None:
        data["source_sha256"] = ""

    # Normalize or infer word_layout
    block_bits = data.get("block_bits")
    raw_wl = data.get("word_layout")
    if isinstance(raw_wl, dict):
        wl: dict[str, Any] = {}
        if "num_words" in raw_wl:
            wl["num_words"] = _coerce_int(raw_wl["num_words"])
        if "word_bits" in raw_wl:
            wl["word_bits"] = _coerce_int(raw_wl["word_bits"])
        data["word_layout"] = wl
    elif (
        raw_wl is None
        and isinstance(block_bits, int)
        and block_bits >= 16
        and block_bits % 8 == 0
    ):
        fam = data.get("family", "Unknown")
        if fam in {"Feistel", "ARX"}:
            data["word_layout"] = {"num_words": 2, "word_bits": block_bits // 2}
        elif fam == "SPN" and block_bits % 4 == 0:
            data["word_layout"] = {"num_words": block_bits // 4, "word_bits": 4}
        else:
            data["word_layout"] = {"num_words": block_bits // 8, "word_bits": 8}

    # Normalize final_round with safe defaults for omitted boolean flags
    raw_fr = data.get("final_round")
    fr_in = raw_fr if isinstance(raw_fr, dict) else {}
    fr: dict[str, Any] = {
        k: v for k, v in fr_in.items() if k in _FINAL_ROUND_ALLOWED_KEYS
    }
    raw_ops = fr.get("operations")
    if isinstance(raw_ops, list):
        fr["operations"] = [str(op) for op in raw_ops if str(op).strip()]
    elif isinstance(raw_ops, str) and raw_ops.strip():
        fr["operations"] = [raw_ops.strip()]
    else:
        fr["operations"] = ["round_function"]
    fr["has_bit_permutation"] = _coerce_bool(fr.get("has_bit_permutation"), False)
    fr["has_word_rotations"] = _coerce_bool(fr.get("has_word_rotations"), False)
    raw_rots = fr.get("word_rotations")
    if isinstance(raw_rots, list):
        fr["word_rotations"] = [
            _coerce_int(r) for r in raw_rots if isinstance(_coerce_int(r), int)
        ]
    else:
        fr["word_rotations"] = []
    fr["has_modular_addition"] = _coerce_bool(fr.get("has_modular_addition"), False)
    fr["has_linear_mix"] = _coerce_bool(fr.get("has_linear_mix"), False)
    fr["feistel_like"] = _coerce_bool(
        fr.get("feistel_like"), data.get("family") == "Feistel"
    )
    fr["notes"] = "" if fr.get("notes") is None else str(fr.get("notes"))
    data["final_round"] = fr

    # Clean recommended_input_diff_hex
    raw_diff = data.get("recommended_input_diff_hex")
    if isinstance(raw_diff, str):
        cleaned_diff = _clean_hex_str(raw_diff)
        data["recommended_input_diff_hex"] = cleaned_diff or None

    # Clean KAT vector formatting & common field aliases (never alters values)
    raw_kats = data.get("kat_vectors")
    if raw_kats is None:
        data["kat_vectors"] = []
    elif isinstance(raw_kats, list):
        cleaned_kats: list[Any] = []
        default_rounds = data.get("total_rounds")
        for item in raw_kats:
            if not isinstance(item, dict):
                cleaned_kats.append(item)
                continue
            pt = item.get("plaintext_hex", item.get("plaintext", item.get("pt")))
            key = item.get("key_hex", item.get("key", item.get("master_key")))
            ct = item.get("ciphertext_hex", item.get("ciphertext", item.get("ct")))
            rds = _coerce_int(item.get("rounds", default_rounds))
            cleaned_kats.append(
                {
                    "plaintext_hex": _clean_hex_str(pt),
                    "key_hex": _clean_hex_str(key),
                    "ciphertext_hex": _clean_hex_str(ct),
                    "rounds": rds,
                }
            )
        data["kat_vectors"] = cleaned_kats

    return data


def build_repair_hints(report: SandboxVerificationReport) -> list[str]:
    """Generate concrete, actionable repair hints for small models from sandbox errors."""
    hints: list[str] = []
    joined = "\n".join(report.errors).lower()

    if not report.ast_safe:
        if "struct" in joined:
            hints.append(
                "AST rule: replace `struct` with `int.from_bytes(...)` / `int.to_bytes(...)` "
                "or pure NumPy bit shifts."
            )
        if "import" in joined:
            hints.append(
                "AST rule: only import from __future__, typing, dataclasses, math, numpy, "
                "functools, itertools. Remove all other imports."
            )
        if "dunder" in joined or "__" in joined:
            hints.append(
                "AST rule: avoid accessing dunder attributes like __class__ or __dict__."
            )
        if "call" in joined or "builtin" in joined:
            hints.append(
                "AST rule: do not call eval, exec, open, getattr, setattr, "
                "globals, locals, or print."
            )

    if any(tok in joined for tok in ("shape", "dtype", "outside {0, 1}", "uint8")):
        hints.append(
            "Protocol rule: encrypt_round, encrypt_blocks, and decrypt_blocks MUST return "
            "`np.asarray(out, dtype=np.uint8)` with shape `(N, block_bits)` and values in {0, 1}."
        )

    if report.ast_safe and not report.roundtrip_ok:
        hints.append(
            "Round-trip failed: test `decrypt_blocks(encrypt_blocks(pt, key, 1), key, 1)` "
            "at rounds=1 first using `probe_cipher_python`. Check: "
            "(1) reverse round-key loop `range(rounds - 1, -1, -1)`, "
            "(2) Feistel swap / final-round symmetry, "
            "(3) exact S-box inverse `np.argsort(SBOX)`."
        )

    if report.ast_safe and report.roundtrip_ok and report.kat_status == "FAIL":
        hints.append(
            "Cipher is invertible (roundtrip_ok=True) but disagrees with the KAT vector. "
            "Use `probe_cipher_python` to systematically check: "
            "(1) byte endianness (big-endian vs little-endian word packing), "
            "(2) word ordering `(L, R)` vs `(R, L)` and key-word order, "
            "(3) bit numbering (`MSB0` vs `LSB0` inside S-box / P-box / rotations), "
            "(4) round-constant indexing (0-based vs 1-based or countdown `total_rounds - i`), "
            "(5) final-round omitted swap / omitted MixColumns or pre/post whitening keys."
        )

    if report.ast_safe and report.roundtrip_ok and not report.avalanche_ok:
        hints.append(
            "Avalanche failed: ciphertext did not change on single-bit flip or was constant. "
            "Check bitmasks (`& 0xFFFF`, `& 0xFF`), integer overflow in NumPy uint8/uint16 shifts "
            "(cast to uint32/int32 before shifting), and confirm `encrypt_round` updates the state."
        )

    return hints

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


def _hex_byte_length(value: str) -> int | None:
    cleaned = value.strip()
    if cleaned.lower().startswith("0x"):
        cleaned = cleaned[2:]
    if not cleaned or not re.fullmatch(r"[0-9a-fA-F]+", cleaned):
        return None
    if len(cleaned) % 2 == 1:
        cleaned = "0" + cleaned
    return len(cleaned) // 2


def kats_match_spec_lengths(spec: CipherSpecIR) -> bool:
    """Return True iff every KAT matches the spec block/key byte lengths and rounds."""
    if not spec.kat_vectors:
        return False
    if spec.block_bits % 8 != 0 or spec.key_bits % 8 != 0:
        return False
    block_bytes = spec.block_bits // 8
    key_bytes = spec.key_bits // 8
    for kat in spec.kat_vectors:
        pt_len = _hex_byte_length(kat.plaintext_hex)
        key_len = _hex_byte_length(kat.key_hex)
        ct_len = _hex_byte_length(kat.ciphertext_hex)
        if pt_len != block_bytes or ct_len != block_bytes or key_len != key_bytes:
            return False
        if not (1 <= kat.rounds <= spec.total_rounds):
            return False
    return True


def _notes_confirm_no_applicable_kat(notes: str) -> bool:
    """Detect explicit extraction notes stating checked pages had no applicable KAT."""
    low = (notes or "").lower()
    if not low:
        return False
    if not any(
        token in low
        for token in (
            "kat",
            "test vector",
            "test-vector",
            "known answer",
            "known-answer",
            "测试向量",
        )
    ):
        return False
    negative = (
        "no ",
        "none",
        "not found",
        "not present",
        "absent",
        "without",
        "only a github",
        "only github",
        "无",
        "没有",
        "未找到",
        "未提供",
        "仅",
        "只有",
    )
    return any(neg in low for neg in negative)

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
    context_window: int | None = None
    _pages: dict[int, str] = field(init=False, default_factory=dict)
    _lines: list[str] = field(init=False, default_factory=list)
    _max_read_chars: int = field(init=False, default=_MAX_READ_CHARS)
    _max_preview_chars: int = field(init=False, default=_MAX_PREVIEW_CHARS)
    _max_pages_per_read: int = field(init=False, default=6)
    pinned_kats: list[KatVector] | None = field(init=False, default=None)
    verify_attempts: int = field(init=False, default=0)
    empty_kat_challenges: int = field(init=False, default=0)
    read_pages: set[int] = field(init=False, default_factory=set)
    _test_vector_pages: list[int] = field(init=False, default_factory=list)
    image_renders_used: int = field(init=False, default=0)
    last_report: SandboxVerificationReport | None = field(init=False, default=None)
    verified: VerifiedCandidate | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self._pages = _split_pdf_pages(self.doc)
        self._lines = self.doc.text.splitlines()
        self._test_vector_pages = self._find_test_vector_pages()
        cw = self.context_window
        if cw is not None and cw <= 16_384:
            self._max_read_chars = 6_000
            self._max_preview_chars = 2_000
            self._max_pages_per_read = 3
        elif cw is not None and cw <= 32_768:
            self._max_read_chars = 12_000
            self._max_preview_chars = 3_000
            self._max_pages_per_read = 4
        else:
            self._max_read_chars = _MAX_READ_CHARS
            self._max_preview_chars = _MAX_PREVIEW_CHARS
            self._max_pages_per_read = 6

    def _recommended_pdf_pages(self) -> list[int]:
        if self.doc.source_kind != "pdf" or not self._pages:
            return []
        weights: dict[str, int] = {
            "test_vector": 10,
            "spec": 7,
            "sbox": 7,
            "key_schedule": 7,
            "round": 6,
            "linear": 6,
            "rc": 5,
            "algo": 4,
            "appendix": 4,
            "table": 2,
        }
        scored: list[tuple[int, int]] = []
        tv_pages = set(self._test_vector_pages)
        for page_num in sorted(self._pages):
            low = self._pages[page_num].lower()
            score = 0
            seen: set[str] = set()
            for kw, label in _PAGE_INDEX_KEYWORDS:
                if kw in low and label not in seen:
                    seen.add(label)
                    score += weights.get(label, 1)
            if "references" in low and score < 8:
                score -= 6
            if page_num in tv_pages:
                score += 20
            if score > 0:
                scored.append((score, page_num))
        scored.sort(key=lambda item: (-item[0], item[1]))
        selected = [page_num for _, page_num in scored[:6]]
        if tv_pages:
            ranked_tv = sorted(
                ((score, page) for score, page in scored if page in tv_pages),
                key=lambda item: (-item[0], -item[1]),
            )
            for _, tv_page in ranked_tv[:2]:
                if tv_page in selected:
                    continue
                if len(selected) >= 6:
                    for cand in reversed(selected):
                        if cand not in tv_pages:
                            selected.remove(cand)
                            break
                selected.append(tv_page)
        return sorted(selected[:6])

    def _find_test_vector_pages(self) -> list[int]:
        """Locate likely test-vector / appendix KAT pages (max 6, later/high-hit first)."""
        if self.doc.source_kind != "pdf" or not self._pages:
            return []
        candidates: list[tuple[int, int]] = []
        for page_num, text in sorted(self._pages.items()):
            low = text.lower()
            long_hex = _HEX_LONG_RE.findall(text)
            grouped_hex = _HEX_GROUPED_RE.findall(text)
            spaced_hex = _HEX_SPACED_RE.findall(text)
            hex_count = len(long_hex) + len(grouped_hex)
            has_hex = hex_count > 0 or bool(spaced_hex)
            keyword_hit = bool(_TEST_VECTOR_KEYWORD_RE.search(text))
            appendix_hit = "appendix" in low
            plain_ct_hit = (
                "plaintext" in low and "ciphertext" in low and has_hex
            )
            if not (
                keyword_hit
                or (appendix_hit and (hex_count >= 2 or bool(spaced_hex)))
                or plain_ct_hit
            ):
                continue
            score = 0
            if keyword_hit:
                score += 10
            if appendix_hit:
                score += 6
            if "test vector" in low or "test-vector" in low or "test vectors" in low:
                score += 5
            if has_hex:
                score += min(hex_count + len(spaced_hex), 8) * 2
            if plain_ct_hit:
                score += 4
            candidates.append((score, page_num))
        candidates.sort(key=lambda item: (-item[0], -item[1]))
        chosen = sorted(page_num for _, page_num in candidates[:6])
        return chosen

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

    def _has_test_vectors_hint(self) -> bool:
        if self.doc.source_kind == "pdf":
            return bool(self._test_vector_pages)
        low = self.doc.text.lower()
        return any(
            kw in low
            for kw in (
                "test vector",
                "test-vector",
                "known-answer",
                "known answer",
                "kat vector",
            )
        )

    def build_document_meta(self) -> dict[str, Any]:
        """Build sanitized metadata + compact initial preview for the Pi worker."""
        preview = self.doc.text[: self._max_preview_chars]
        if len(self.doc.text) > self._max_preview_chars:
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
            "recommended_pages": self._recommended_pdf_pages(),
            "test_vector_pages": list(self._test_vector_pages),
            "has_test_vectors_hint": self._has_test_vectors_hint(),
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
            if regex:
                pattern = re.compile(cleaned, flags)
            elif "|" in cleaned:
                # Models frequently pass pipe-separated keywords without regex=true;
                # safely treat each branch as a literal OR term.
                parts = [re.escape(p.strip()) for p in cleaned.split("|") if p.strip()]
                pattern = re.compile("|".join(parts) if parts else re.escape(cleaned), flags)
            else:
                pattern = re.compile(re.escape(cleaned), flags)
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
            end = min(end, start + self._max_pages_per_read - 1, total_pages)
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
            if len(text) > self._max_read_chars:
                text = (
                    text[: self._max_read_chars]
                    + f"\n...[truncated {len(text) - self._max_read_chars} chars; read fewer pages]"
                )
            self.read_pages.update(range(start, end + 1))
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
        if len(chunk) > self._max_read_chars:
            chunk = (
                chunk[: self._max_read_chars]
                + f"\n...[truncated {len(chunk) - self._max_read_chars} chars]"
            )
        self.read_pages.update(range(start, end + 1))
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
        cleaned = strip_markdown_code_fences(code)
        if not cleaned.strip():
            return {"ok": False, "error": "code must be non-empty", "content": []}
        ok, output = run_sandbox_probe(cleaned)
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
        spec: Any,
        python_source: str,
        extraction_notes: str = "",
    ) -> dict[str, Any]:
        attempt = self.verify_attempts
        self.verify_attempts += 1

        clean_source = strip_markdown_code_fences(python_source)
        try:
            coerced_spec = coerce_spec_for_validation(spec)
            parsed_spec = CipherSpecIR.model_validate(coerced_spec)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            if isinstance(exc, ValidationError):
                err_lines = [
                    f"{'.'.join(str(p) for p in item['loc'])}: {item['msg']}"
                    for item in exc.errors()[:10]
                ]
            else:
                err_lines = [str(exc)]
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
                            + "\nHint: ensure `spec` is a JSON object with name, family "
                            "(SPN/Feistel/ARX/Hybrid/Unknown), block_bits, key_bits, "
                            "total_rounds, bit_order='MSB0', word_layout={num_words, word_bits}, "
                            "and final_round={operations, ...}."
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
        if (
            not self.external_kats
            and not normalized.kat_vectors
            and self._test_vector_pages
            and self.empty_kat_challenges == 0
        ):
            unread = [
                p for p in self._test_vector_pages if p not in self.read_pages
            ]
            if unread or not _notes_confirm_no_applicable_kat(extraction_notes):
                self.empty_kat_challenges += 1
                pages_str = ", ".join(str(p) for p in self._test_vector_pages)
                unread_str = (
                    ", ".join(str(p) for p in unread) if unread else "none"
                )
                kat_msg = (
                    "KAT_CHECK_REQUIRED: this document has candidate test-vector "
                    f"pages ({pages_str}), but spec.kat_vectors is empty. Before "
                    "submitting again, call read_document_pages to inspect those "
                    "pages, then copy any official KAT vectors (plaintext_hex, "
                    "key_hex, ciphertext_hex, rounds) verbatim into spec.kat_vectors. "
                    f"Unread candidate pages: {unread_str}. If the checked pages truly "
                    "contain no applicable KAT (e.g. only a GitHub link), state that "
                    "explicitly in extraction_notes and resubmit with kat_vectors: []; "
                    "the next empty-KAT submission will be accepted as "
                    "UNVERIFIED_NO_KAT."
                )
                self.store.append_event(
                    {
                        "event": "cipher_verification_attempt",
                        "extractor": "pi_sdk",
                        "attempt": attempt,
                        "passed": False,
                        "ast_safe": False,
                        "roundtrip_ok": False,
                        "kat_status": "KAT_CHECK_REQUIRED",
                        "avalanche_ok": False,
                        "code_sha256": "",
                        "error_count": 1,
                        "errors": [kat_msg],
                        "kat_gate": True,
                    }
                )
                return {
                    "ok": True,
                    "content": [{"type": "text", "text": kat_msg}],
                    "details": {
                        "passed": False,
                        "errors": [kat_msg],
                        "kat_check_required": True,
                        "test_vector_pages": list(self._test_vector_pages),
                        "unread_test_vector_pages": unread,
                    },
                }
        if (
            self.pinned_kats is None
            and not self.external_kats
            and normalized.kat_vectors
            and kats_match_spec_lengths(normalized)
        ):
            self.pinned_kats = list(normalized.kat_vectors)

        report = verify_cipher_code(clean_source, normalized)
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
                python_source=clean_source,
                extraction_notes=clean_notes,
                report=report,
            )
            submission = {
                "spec": normalized.model_dump(mode="json"),
                "python_source": clean_source,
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

        repair_hints = build_repair_hints(report)
        diag_lines = [
            "VERIFIED=false",
            f"ast_safe={report.ast_safe}, roundtrip_ok={report.roundtrip_ok}, "
            f"kat_status={report.kat_status}, avalanche_ok={report.avalanche_ok}",
            "Errors:",
            *(f"- {err}" for err in report.errors[:16]),
        ]
        if repair_hints:
            diag_lines.append("Repair checklist:")
            diag_lines.extend(f"- {hint}" for hint in repair_hints)
        diag_lines.append(
            "Fix the implementation (never alter authoritative KAT vectors) "
            "and call submit_and_verify_cipher again."
        )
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
                if not isinstance(raw_spec, (dict, str)):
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
