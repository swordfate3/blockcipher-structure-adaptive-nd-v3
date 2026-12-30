"""Strictly read-only run artifact reader for the Cipher Agent web workbench.

This module never invokes ``open_sqlite_checkpointer`` (which would create or
mutate the checkpoint database) and never writes into a run directory. SQLite
checkpoints are inspected only when ``checkpoints.sqlite`` already exists, via
a read-only URI with a short timeout and a graceful degradation path.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Any, cast

from cipher_agent.web.schemas import PendingInterrupt, RunDetail, RunSummary

RUN_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}"
RUN_ID_RE = re.compile(RUN_ID_PATTERN)
ATTEMPT_RE = re.compile(r"[0-9]{3,}")

ARTIFACT_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".svg", ".html", ".md", ".json", ".jsonl", ".py"}
)
TRACKED_JSON_FILES: tuple[str, ...] = (
    "budget.json",
    "verified_cipher.json",
    "topology_diagnosis.json",
    "innovation1_result.json",
    "innovation2_result.json",
)

TERMINAL_STATUSES: frozenset[str] = frozenset(
    {
        "SUCCEEDED",
        "FAILED_EXTRACTION",
        "STOPPED_BUDGET",
        "REJECTED_BY_USER",
        "FAILED_VERIFICATION",
        "FAILED",
    }
)

_SECRET_KEY_HINTS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
)

_MANIFEST_CACHE: dict[str, tuple[int, int, bool]] = {}
_MANIFEST_LOCK = threading.Lock()


class ReaderError(RuntimeError):
    """Base error for read-only run reader operations."""


class InvalidRunIdError(ReaderError, ValueError):
    """Raised when a run identifier does not match the strict pattern."""


class RunNotFoundError(ReaderError, FileNotFoundError):
    """Raised when a run directory or its manifest does not exist."""


class InvalidAttemptError(ReaderError, ValueError):
    """Raised when an attempt selector is malformed."""


class AttemptNotFoundError(ReaderError, FileNotFoundError):
    """Raised when a requested attempt directory does not exist."""


class InvalidArtifactPathError(ReaderError, ValueError):
    """Raised when an artifact path is unsafe or uses a disallowed suffix."""


class ArtifactNotFoundError(ReaderError, FileNotFoundError):
    """Raised when a safe artifact path does not point to a file."""


def validate_run_id(run_id: str) -> str:
    """Validate a run identifier against the strict allowlist pattern."""
    if not isinstance(run_id, str) or RUN_ID_RE.fullmatch(run_id) is None:
        raise InvalidRunIdError("run_id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")
    return run_id


def _validate_attempt(attempt: str) -> str:
    if not isinstance(attempt, str) or ATTEMPT_RE.fullmatch(attempt) is None:
        raise InvalidAttemptError("attempt must be a 3+ digit attempt number such as 001")
    return attempt


def safe_run_dir(runs_root: Path, run_id: str) -> Path:
    """Resolve a run directory, rejecting traversal and symlink escapes."""
    validate_run_id(run_id)
    root = Path(runs_root).expanduser().resolve()
    candidate = root / run_id
    if not candidate.is_dir():
        raise RunNotFoundError(f"run not found: {run_id}")
    resolved = candidate.resolve()
    if resolved.parent != root or resolved.name != run_id:
        raise RunNotFoundError(f"run not found: {run_id}")
    if not (candidate / "manifest.json").is_file():
        # A directory without a manifest is not a persisted run yet.
        raise RunNotFoundError(f"manifest not found for run: {run_id}")
    return resolved


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    return cast(dict[str, Any], parsed)


def list_attempts(run_dir: Path) -> list[str]:
    """List attempt directory names (e.g. ``["001", "002"]``) ascending."""
    attempts_dir = run_dir / "attempts"
    if not attempts_dir.is_dir():
        return []
    names: list[str] = []
    try:
        entries = list(attempts_dir.iterdir())
    except OSError:
        return []
    for entry in entries:
        if entry.is_symlink() or not entry.is_dir():
            continue
        if ATTEMPT_RE.fullmatch(entry.name) is None:
            continue
        names.append(entry.name)
    names.sort(key=int)
    return names


def _candidate_attempt_dirs(run_dir: Path, attempt: str | None) -> list[Path]:
    attempts = list_attempts(run_dir)
    if attempt is not None:
        _validate_attempt(attempt)
        if attempt not in attempts:
            raise AttemptNotFoundError(f"attempt not found: {attempt}")
        return [run_dir / "attempts" / attempt]
    dirs = [run_dir / "attempts" / name for name in reversed(attempts)]
    dirs.append(run_dir)
    return dirs


def _load_tracked_json(
    run_dir: Path, attempt: str | None, filename: str
) -> tuple[dict[str, Any] | None, str | None]:
    run_resolved = run_dir.resolve()
    candidates = _candidate_attempt_dirs(run_dir, attempt)
    for directory in candidates:
        candidate = directory / filename
        if not candidate.is_file():
            continue
        try:
            resolved = candidate.resolve()
            resolved.relative_to(run_resolved)
        except (OSError, ValueError):
            continue
        payload = _read_json_object(resolved)
        if payload is None:
            continue
        try:
            selected = resolved.relative_to(run_resolved)
        except ValueError:
            selected = None
        selected_attempt: str | None = None
        if selected is not None and len(selected.parts) >= 3 and selected.parts[0] == "attempts":
            selected_attempt = selected.parts[1]
        return payload, selected_attempt
    return None, None


def _selected_attempt(run_dir: Path, attempt: str | None) -> str | None:
    attempts = list_attempts(run_dir)
    if attempt is not None:
        _validate_attempt(attempt)
        if attempt not in attempts:
            raise AttemptNotFoundError(f"attempt not found: {attempt}")
        return attempt
    for name in reversed(attempts):
        directory = run_dir / "attempts" / name
        if any((directory / filename).is_file() for filename in TRACKED_JSON_FILES):
            return name
    if attempts:
        return attempts[-1]
    return None


def _parse_trace_line(raw_line: bytes) -> dict[str, Any] | None:
    stripped = raw_line.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return cast(dict[str, Any], parsed)


def read_events(run_dir: Path) -> list[dict[str, Any]]:
    """Parse ``state_trace.jsonl`` strictly read-only, skipping malformed lines."""
    events_path = run_dir / "state_trace.jsonl"
    if not events_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        with events_path.open("rb") as handle:
            for raw_line in handle:
                parsed = _parse_trace_line(raw_line)
                if parsed is not None:
                    events.append(parsed)
    except OSError:
        return events
    return events


def _status_from_events(events: list[dict[str, Any]]) -> str | None:
    for event in reversed(events):
        name = event.get("event")
        if name == "report_rendered":
            status = event.get("status")
            if isinstance(status, str) and status:
                return status
        elif name in {"input_ingest_failed", "cipher_extraction_failed_node"}:
            return "FAILED_EXTRACTION"
        elif name in {"approval_extraction_rejected", "approval_training_rejected"}:
            return "REJECTED_BY_USER"
        elif name == "budget_stopped":
            return "STOPPED_BUDGET"
    return None


def _derive_status(
    events: list[dict[str, Any]],
    *,
    pending_interrupt: PendingInterrupt | None,
    active_process: bool,
) -> str:
    if pending_interrupt is not None:
        return "INTERRUPTED"
    if active_process:
        return "RUNNING"
    from_events = _status_from_events(events)
    if from_events is not None:
        return from_events
    if events:
        return "INCOMPLETE"
    return "UNKNOWN"


def _sanitize_value(value: Any, depth: int = 0) -> Any:
    if depth > 12:
        return None
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                continue
            lowered = key.lower()
            if any(hint in lowered for hint in _SECRET_KEY_HINTS):
                continue
            result[key] = _sanitize_value(item, depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, depth + 1) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)[:500]


def _decode_interrupt_rows(
    rows: list[tuple[Any, Any]],
) -> PendingInterrupt | None:
    if not rows:
        return None
    try:
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    except ImportError:
        return None
    serde = JsonPlusSerializer()
    for row_type, row_value in rows:
        try:
            if isinstance(row_value, (bytes, bytearray, memoryview)):
                value_bytes = bytes(row_value)
            elif isinstance(row_value, str):
                value_bytes = row_value.encode("utf-8")
            else:
                continue
            if isinstance(row_type, str) and row_type == "null":
                continue
            if not isinstance(row_type, str) or not row_type:
                row_type = "msgpack"
            decoded = serde.loads_typed((row_type, value_bytes))
        except Exception:  # noqa: BLE001 - malformed checkpoint payloads degrade gracefully
            continue
        items: list[Any]
        if isinstance(decoded, (list, tuple)):
            items = list(decoded)
        else:
            items = [decoded]
        for item in items:
            payload_obj: Any = getattr(item, "value", item)
            if isinstance(payload_obj, Mapping) and "gate" not in payload_obj:
                nested = payload_obj.get("value")
                if isinstance(nested, Mapping):
                    payload_obj = nested
            if not isinstance(payload_obj, Mapping):
                continue
            gate_raw = payload_obj.get("gate")
            if not isinstance(gate_raw, str) or not gate_raw:
                gate_raw = "approval"
            message_raw = payload_obj.get("message")
            message = message_raw if isinstance(message_raw, str) else ""
            safe_payload = _sanitize_value(payload_obj)
            payload_dict = (
                cast(dict[str, Any], safe_payload)
                if isinstance(safe_payload, dict)
                else {}
            )
            return PendingInterrupt(
                gate=gate_raw,
                message=message,
                payload=payload_dict,
            )
    return None


def _sqlite_readonly_uris(resolved_db: PurePath) -> tuple[str, str]:
    """Return ``(ro_uri, immutable_uri)`` valid on both POSIX and Windows."""
    base_uri = resolved_db.as_uri()
    return (f"{base_uri}?mode=ro", f"{base_uri}?mode=ro&immutable=1")


def read_pending_interrupt(run_dir: Path, run_id: str) -> PendingInterrupt | None:
    """Inspect an existing checkpoint DB read-only for pending interrupts.

    Never creates the SQLite file and degrades to ``None`` on missing tables,
    malformed files, or lock contention.
    """
    db_path = run_dir / "checkpoints.sqlite"
    if not db_path.is_file():
        return None
    try:
        resolved_db = db_path.resolve()
        resolved_db.relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return None
    if not db_path.is_file():
        return None

    ro_uri, immutable_uri = _sqlite_readonly_uris(resolved_db)
    # SQLite in WAL mode creates missing -shm/-wal sidecars even for mode=ro
    # connections. If the DB header indicates WAL mode and no sidecars exist,
    # prefer immutable=1 so read-only inspection never creates files.
    prefer_immutable = False
    try:
        with db_path.open("rb") as handle:
            header = handle.read(20)
        is_wal_header = len(header) >= 20 and header[18:20] == b"\x02\x02"
        has_sidecars = (
            db_path.with_name(db_path.name + "-wal").exists()
            or db_path.with_name(db_path.name + "-shm").exists()
        )
        prefer_immutable = is_wal_header and not has_sidecars
    except OSError:
        prefer_immutable = False
    uris = (
        (immutable_uri, ro_uri) if prefer_immutable else (ro_uri, immutable_uri)
    )
    for uri in uris:
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(uri, uri=True, timeout=0.5)
            connection.execute("PRAGMA busy_timeout = 500")
            checkpoint_row = connection.execute(
                "SELECT thread_id, checkpoint_id FROM checkpoints "
                "WHERE thread_id = ? ORDER BY rowid DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if checkpoint_row is None:
                checkpoint_row = connection.execute(
                    "SELECT thread_id, checkpoint_id FROM checkpoints "
                    "ORDER BY rowid DESC LIMIT 1"
                ).fetchone()
            if checkpoint_row is None:
                return None
            thread_id = checkpoint_row[0]
            checkpoint_id = checkpoint_row[1]
            if not isinstance(thread_id, str) or not isinstance(checkpoint_id, str):
                return None
            rows_raw = connection.execute(
                "SELECT type, value FROM writes "
                "WHERE thread_id = ? AND checkpoint_id = ? AND channel = '__interrupt__' "
                "ORDER BY idx DESC",
                (thread_id, checkpoint_id),
            ).fetchall()
            rows: list[tuple[Any, Any]] = [
                (row[0], row[1]) for row in rows_raw if len(row) >= 2
            ]
            return _decode_interrupt_rows(rows)
        except (sqlite3.Error, OSError, ValueError):
            continue
        except Exception:  # noqa: BLE001 - read-only inspection must never 500
            return None
        finally:
            if connection is not None:
                try:
                    connection.close()
                except sqlite3.Error:
                    pass
    return None


def get_run_state(
    run_dir: Path,
    run_id: str,
    *,
    active_process: bool = False,
) -> tuple[str, PendingInterrupt | None]:
    """Return derived status and pending interrupt for a run."""
    pending = read_pending_interrupt(run_dir, run_id)
    events = read_events(run_dir)
    status = _derive_status(
        events, pending_interrupt=pending, active_process=active_process
    )
    return status, pending


def _compute_manifest_valid(run_dir: Path) -> bool:
    manifest_path = run_dir / "manifest.json"
    manifest = _read_json_object(manifest_path)
    if manifest is None:
        return False
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        return False
    run_resolved = run_dir.resolve()
    for entry in artifacts.values():
        if not isinstance(entry, dict):
            return False
        rel_path = entry.get("path")
        expected_sha = entry.get("sha256")
        expected_size = entry.get("size")
        if (
            not isinstance(rel_path, str)
            or not isinstance(expected_sha, str)
            or not isinstance(expected_size, int)
        ):
            return False
        try:
            candidate = (run_dir / rel_path).resolve()
            candidate.relative_to(run_resolved)
        except (OSError, ValueError):
            return False
        if not candidate.is_file():
            return False
        try:
            data = candidate.read_bytes()
        except OSError:
            return False
        if len(data) != expected_size:
            return False
        if hashlib.sha256(data).hexdigest() != expected_sha:
            return False
    return True


def verify_manifest_cached(run_dir: Path) -> bool:
    """Verify a run manifest, caching by ``(mtime_ns, size)`` per process."""
    manifest_path = (run_dir / "manifest.json").resolve()
    key = str(manifest_path)
    try:
        stat_result = manifest_path.stat()
    except OSError:
        with _MANIFEST_LOCK:
            _MANIFEST_CACHE.pop(key, None)
        return False
    mtime_ns = stat_result.st_mtime_ns
    size = stat_result.st_size
    with _MANIFEST_LOCK:
        cached = _MANIFEST_CACHE.get(key)
        if cached is not None and cached[0] == mtime_ns and cached[1] == size:
            return cached[2]
    valid = _compute_manifest_valid(run_dir)
    with _MANIFEST_LOCK:
        _MANIFEST_CACHE[key] = (mtime_ns, size, valid)
    return valid


def clear_manifest_cache() -> None:
    """Clear the in-process manifest verification cache (test helper)."""
    with _MANIFEST_LOCK:
        _MANIFEST_CACHE.clear()


def list_report_files(run_dir: Path) -> list[str]:
    """List downloadable allowlisted artifact files relative to ``run_dir``."""
    run_resolved = run_dir.resolve()
    collected: list[str] = []
    for current_root, dir_names, file_names in os.walk(run_resolved):
        dir_names[:] = sorted(
            name for name in dir_names if not name.startswith(".") and name != "__pycache__"
        )
        for file_name in sorted(file_names):
            if file_name.startswith("."):
                continue
            path = Path(current_root) / file_name
            if path.is_symlink():
                try:
                    path.resolve().relative_to(run_resolved)
                except (OSError, ValueError):
                    continue
            if path.suffix.lower() not in ARTIFACT_SUFFIXES:
                continue
            if not path.is_file():
                continue
            try:
                relative = path.resolve().relative_to(run_resolved)
            except (OSError, ValueError):
                continue
            collected.append(relative.as_posix())
    collected.sort()
    return collected


def _latest_mtime_ns(run_dir: Path) -> int:
    latest = 0
    candidates = [
        run_dir,
        run_dir / "manifest.json",
        run_dir / "state_trace.jsonl",
        run_dir / "checkpoints.sqlite",
    ]
    for candidate in candidates:
        try:
            latest = max(latest, candidate.stat().st_mtime_ns)
        except OSError:
            continue
    attempts_dir = run_dir / "attempts"
    if attempts_dir.is_dir():
        try:
            for entry in attempts_dir.iterdir():
                try:
                    latest = max(latest, entry.stat().st_mtime_ns)
                except OSError:
                    continue
        except OSError:
            pass
    return latest


def _created_at(run_dir: Path) -> str | None:
    manifest = _read_json_object(run_dir / "manifest.json")
    if manifest is not None:
        created = manifest.get("created_at")
        if isinstance(created, str) and created:
            return created
    try:
        mtime = run_dir.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(mtime, tz=UTC).isoformat()


def _cipher_name(verified_cipher: dict[str, Any] | None) -> str | None:
    if verified_cipher is None:
        return None
    spec = verified_cipher.get("spec")
    if not isinstance(spec, dict):
        return None
    name = spec.get("name")
    return name if isinstance(name, str) and name else None


def _summarize_run(
    runs_root: Path,
    run_id: str,
    *,
    active_process: bool = False,
) -> RunSummary:
    run_dir = safe_run_dir(runs_root, run_id)
    attempts = list_attempts(run_dir)
    pending = read_pending_interrupt(run_dir, run_id)
    events = read_events(run_dir)
    status = _derive_status(
        events, pending_interrupt=pending, active_process=active_process
    )
    budget, _ = _load_tracked_json(run_dir, None, "budget.json")
    raw_scope = budget.get("analysis_scope") if isinstance(budget, dict) else None
    analysis_scope = (
        raw_scope
        if isinstance(raw_scope, str)
        and raw_scope in {"both", "innovation1", "innovation2"}
        else "both"
    )
    verified, _ = _load_tracked_json(run_dir, None, "verified_cipher.json")
    innovation1, _ = _load_tracked_json(run_dir, None, "innovation1_result.json")
    innovation2, _ = _load_tracked_json(run_dir, None, "innovation2_result.json")
    return RunSummary(
        run_id=run_id,
        status=status,
        cipher_name=_cipher_name(verified),
        analysis_scope=analysis_scope,
        attempts_count=len(attempts),
        has_innovation1=innovation1 is not None,
        has_innovation2=innovation2 is not None,
        interrupted=pending is not None,
        pending_gate=pending.gate if pending is not None else None,
        manifest_valid=verify_manifest_cached(run_dir),
        created_at=_created_at(run_dir),
    )


def list_runs(
    runs_root: Path,
    *,
    active_run_id: str | None = None,
) -> list[RunSummary]:
    """List persisted runs under ``runs_root`` newest-first.

    Only directory entries are traversed; files such as ``.active_job.json``
    and hidden directories are skipped. ``active_run_id`` marks the single
    managed active run so its status is derived as ``RUNNING``.
    """
    root = Path(runs_root).expanduser()
    if not root.is_dir():
        return []
    entries: list[tuple[int, str, Path]] = []
    try:
        children = list(root.iterdir())
    except OSError:
        return []
    for entry in children:
        if entry.name.startswith("."):
            continue
        if entry.is_symlink() or not entry.is_dir():
            continue
        if RUN_ID_RE.fullmatch(entry.name) is None:
            continue
        if not (entry / "manifest.json").is_file():
            continue
        entries.append((_latest_mtime_ns(entry), entry.name, entry))
    entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
    summaries: list[RunSummary] = []
    for _, run_id, _ in entries:
        try:
            summaries.append(
                _summarize_run(
                    root,
                    run_id,
                    active_process=(active_run_id == run_id),
                )
            )
        except (RunNotFoundError, InvalidRunIdError):
            continue
    return summaries


def get_run_detail(
    runs_root: Path,
    run_id: str,
    *,
    attempt: str | None = None,
    active_process: bool = False,
) -> RunDetail:
    """Return full read-only detail for a single run/attempt."""
    run_dir = safe_run_dir(runs_root, run_id)
    attempts = list_attempts(run_dir)
    if attempt is not None:
        _validate_attempt(attempt)
        if attempt not in attempts:
            raise AttemptNotFoundError(f"attempt not found: {attempt}")
    selected_attempt = _selected_attempt(run_dir, attempt)
    budget, _ = _load_tracked_json(run_dir, attempt, "budget.json")
    verified, _ = _load_tracked_json(run_dir, attempt, "verified_cipher.json")
    topology, _ = _load_tracked_json(run_dir, attempt, "topology_diagnosis.json")
    innovation1, _ = _load_tracked_json(run_dir, attempt, "innovation1_result.json")
    innovation2, _ = _load_tracked_json(run_dir, attempt, "innovation2_result.json")
    events = read_events(run_dir)
    pending = read_pending_interrupt(run_dir, run_id)
    status = _derive_status(
        events, pending_interrupt=pending, active_process=active_process
    )
    return RunDetail(
        run_id=run_id,
        status=status,
        interrupted=pending is not None,
        pending_interrupt=pending,
        attempts=attempts,
        selected_attempt=selected_attempt,
        budget=budget,
        verified_cipher=verified,
        topology_diagnosis=topology,
        innovation1_result=innovation1,
        innovation2_result=innovation2,
        manifest_valid=verify_manifest_cached(run_dir),
        report_files=list_report_files(run_dir),
        active_process=active_process,
    )


def resolve_safe_artifact_path(run_dir: Path, rel_path: str) -> Path:
    """Resolve a downloadable artifact path strictly inside ``run_dir``.

    Rejects empty/absolute paths, ``..`` traversal, NUL bytes, symlink escapes
    outside ``run_dir.resolve()`` and suffixes outside :data:`ARTIFACT_SUFFIXES`.
    """
    if not isinstance(rel_path, str) or not rel_path:
        raise InvalidArtifactPathError("artifact path must be non-empty")
    if "\x00" in rel_path:
        raise InvalidArtifactPathError("artifact path contains NUL byte")
    normalized = rel_path.replace("\\", "/")
    if normalized.startswith("/"):
        raise InvalidArtifactPathError("artifact path must be relative")
    segments = normalized.split("/")
    if any(segment in {"..", ""} for segment in segments):
        raise InvalidArtifactPathError("artifact path must not contain '..' or empty segments")
    logical = Path(*segments)
    if logical.is_absolute() or ".." in logical.parts:
        raise InvalidArtifactPathError("artifact path must stay inside the run directory")
    if logical.suffix.lower() not in ARTIFACT_SUFFIXES:
        raise InvalidArtifactPathError(
            f"artifact suffix not allowed: {logical.suffix or '<none>'}"
        )
    run_resolved = Path(run_dir).expanduser().resolve()
    if not run_resolved.is_dir():
        raise ArtifactNotFoundError("run directory not found")
    candidate = run_resolved / logical
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ArtifactNotFoundError(f"artifact not found: {rel_path}") from exc
    try:
        resolved.relative_to(run_resolved)
    except ValueError as exc:
        raise InvalidArtifactPathError("artifact path escapes run directory") from exc
    if resolved == run_resolved:
        raise InvalidArtifactPathError("artifact path must point to a file")
    if resolved.suffix.lower() not in ARTIFACT_SUFFIXES:
        raise InvalidArtifactPathError(
            f"artifact suffix not allowed: {resolved.suffix or '<none>'}"
        )
    if not resolved.is_file():
        raise ArtifactNotFoundError(f"artifact not found: {rel_path}")
    return resolved
