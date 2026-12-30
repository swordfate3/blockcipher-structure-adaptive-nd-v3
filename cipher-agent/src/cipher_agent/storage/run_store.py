from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

UTC = timezone.utc  # noqa: UP017 - keep Python 3.10 compatibility for GPU training hosts

_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_ATTEMPT_DIR_RE = re.compile(r"[0-9]{3,}")

FORBIDDEN_SECRET_TOKENS: tuple[str, ...] = (
    "master_key_bytes",
    "master_key_hex",
    "runtime_key_hex",
    "runtime_key_bytes",
    "raw_plaintexts",
    "raw_ciphertexts",
    "sample_labels",
    "plaintext_panel",
    "ciphertext_panel",
)
FORBIDDEN_SECRET_KEYS: tuple[str, ...] = FORBIDDEN_SECRET_TOKENS + (
    "master_key",
    "runtime_key",
    "plaintexts",
    "ciphertexts",
)


class RunStoreError(RuntimeError):
    """Base error for run storage operations."""


class RunAlreadyExistsError(FileExistsError):
    """Raised when claiming a run_id whose directory already exists."""


class RunNotFoundError(FileNotFoundError):
    """Raised when opening a run that does not exist or has no manifest."""


class RuntimeSecretLeakError(ValueError):
    """Raised when runtime secret material is about to be persisted."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _normalize_token(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _find_forbidden_token(text: str, *, normalize: bool = False) -> str | None:
    if normalize:
        haystack = _normalize_token(text)
        tokens = FORBIDDEN_SECRET_KEYS
    else:
        haystack = text.lower()
        tokens = FORBIDDEN_SECRET_TOKENS
    for token in tokens:
        if token in haystack:
            return token
    return None


def assert_no_runtime_secrets(payload: object) -> None:
    """Reject runtime secret keys or text from a payload.

    This guard is intentionally conservative: keys and string values are
    checked for forbidden token names such as ``master_key_bytes``,
    ``runtime_key_hex``, ``raw_plaintexts``, ``raw_ciphertexts`` and
    ``sample_labels``.
    """
    if isinstance(payload, str):
        token = _find_forbidden_token(payload)
        if token is not None:
            raise RuntimeSecretLeakError(f"forbidden runtime secret token in text: {token}")
        return
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if isinstance(key, str):
                token = _find_forbidden_token(key, normalize=True)
                if token is not None:
                    raise RuntimeSecretLeakError(f"forbidden runtime secret key: {key!r}")
            assert_no_runtime_secrets(value)
        return
    if isinstance(payload, (list, tuple, set, frozenset)):
        for item in payload:
            assert_no_runtime_secrets(item)
        return
    model_dump = getattr(payload, "model_dump", None)
    if callable(model_dump):
        assert_no_runtime_secrets(model_dump())


def _validate_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or _RUN_ID_RE.fullmatch(run_id) is None:
        raise ValueError("run_id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def _write_json_replace(path: Path, payload: dict[str, Any]) -> None:
    data = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class RunStore:
    """Append-only run artifact store with a SHA-256 manifest.

    Layout::

        <root>/<run_id>/
            manifest.json
            state_trace.jsonl
            attempts/001/...
            attempts/002/...
    """

    def __init__(
        self,
        *,
        root: Path,
        run_id: str,
        manifest: dict[str, Any],
        current_attempt: Path | None = None,
    ) -> None:
        self.root = root
        self.run_id = run_id
        self.run_dir = root / run_id
        self.attempts_dir = self.run_dir / "attempts"
        self.manifest_path = self.run_dir / "manifest.json"
        self.events_path = self.run_dir / "state_trace.jsonl"
        self._manifest = manifest
        self._current_attempt = current_attempt
        self._lock = threading.RLock()

    @property
    def current_attempt(self) -> Path | None:
        return self._current_attempt

    @classmethod
    def claim(cls, root: Path, run_id: str) -> RunStore:
        root_path = Path(root).expanduser().resolve()
        _validate_run_id(run_id)
        root_path.mkdir(parents=True, exist_ok=True)
        run_dir = root_path / run_id
        try:
            run_dir.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise RunAlreadyExistsError(f"run already exists: {run_id}") from exc
        (run_dir / "attempts").mkdir()
        now = _utc_now()
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "run_id": run_id,
            "created_at": now,
            "updated_at": now,
            "artifacts": {},
        }
        _write_json_replace(run_dir / "manifest.json", manifest)
        return cls(root=root_path, run_id=run_id, manifest=manifest)

    @classmethod
    def open_existing(cls, root: Path, run_id: str) -> RunStore:
        root_path = Path(root).expanduser().resolve()
        _validate_run_id(run_id)
        run_dir = root_path / run_id
        if not run_dir.is_dir():
            raise RunNotFoundError(f"run not found: {run_id}")
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            raise RunNotFoundError(f"manifest not found for run: {run_id}")
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunStoreError(f"failed to read manifest for run {run_id}") from exc
        if not isinstance(raw, dict):
            raise RunStoreError(f"manifest is not a JSON object for run {run_id}")
        manifest = cast(dict[str, Any], raw)
        if manifest.get("run_id") != run_id:
            raise RunStoreError(f"manifest run_id mismatch for run {run_id}")
        if not isinstance(manifest.get("artifacts"), dict):
            raise RunStoreError(f"manifest artifacts field is invalid for run {run_id}")
        return cls(root=root_path, run_id=run_id, manifest=manifest)

    def start_attempt(self) -> Path:
        with self._lock:
            self.attempts_dir.mkdir(parents=True, exist_ok=True)
            max_num = 0
            for entry in self.attempts_dir.iterdir():
                if entry.is_dir() and _ATTEMPT_DIR_RE.fullmatch(entry.name):
                    max_num = max(max_num, int(entry.name))
            num = max_num + 1
            while True:
                attempt = self.attempts_dir / f"{num:03d}"
                try:
                    attempt.mkdir(exist_ok=False)
                except FileExistsError:
                    num += 1
                    continue
                self._current_attempt = attempt
                return attempt

    def _require_attempt(self) -> Path:
        if self._current_attempt is None:
            raise RuntimeError("no active attempt; call start_attempt() first")
        return self._current_attempt

    def _resolve_in_attempt(self, rel_path: str) -> Path:
        attempt = self._require_attempt()
        if not isinstance(rel_path, str) or not rel_path:
            raise ValueError("rel_path must be a non-empty relative path")
        rel = Path(rel_path)
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError(f"invalid relative path: {rel_path!r}")
        attempt_resolved = attempt.resolve()
        target = attempt / rel
        parent_resolved = target.parent.resolve()
        if parent_resolved != attempt_resolved and attempt_resolved not in parent_resolved.parents:
            raise ValueError(f"path escapes attempt directory: {rel_path!r}")
        if target.resolve() == attempt_resolved:
            raise ValueError(f"invalid relative path: {rel_path!r}")
        return target

    @staticmethod
    def _atomic_write_new(target: Path, data: bytes) -> None:
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp-", suffix=".part")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if target.exists():
                raise FileExistsError(target)
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def write_text_atomic(self, rel_path: str, content: str) -> tuple[Path, str]:
        assert_no_runtime_secrets(content)
        with self._lock:
            target = self._resolve_in_attempt(rel_path)
            data = content.encode("utf-8")
            self._atomic_write_new(target, data)
            rel_posix = target.relative_to(self.run_dir).as_posix()
            sha = self.record_artifact(rel_posix, target)
            return target, sha

    def write_json_atomic(self, rel_path: str, payload: dict[str, Any]) -> tuple[Path, str]:
        assert_no_runtime_secrets(payload)
        content = (
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            + "\n"
        )
        return self.write_text_atomic(rel_path, content)

    def append_event(self, event: dict[str, Any]) -> None:
        assert_no_runtime_secrets(event)
        record = dict(event)
        record["timestamp"] = _utc_now()
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        with self._lock:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())

    def _load_manifest(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunStoreError(f"failed to read manifest for run {self.run_id}") from exc
        if not isinstance(raw, dict):
            raise RunStoreError(f"manifest is not a JSON object for run {self.run_id}")
        manifest = cast(dict[str, Any], raw)
        if not isinstance(manifest.get("artifacts"), dict):
            raise RunStoreError(f"manifest artifacts field is invalid for run {self.run_id}")
        return manifest

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        manifest["updated_at"] = _utc_now()
        _write_json_replace(self.manifest_path, manifest)

    def record_artifact(self, key: str, path: Path) -> str:
        if not key or key != key.strip():
            raise ValueError("artifact key must be non-empty without surrounding whitespace")
        assert_no_runtime_secrets(key)
        artifact_path = Path(path)
        if not artifact_path.is_absolute():
            candidate = self.run_dir / artifact_path
            if candidate.is_file():
                artifact_path = candidate
        if not artifact_path.is_file():
            raise FileNotFoundError(artifact_path)
        run_dir_resolved = self.run_dir.resolve()
        resolved = artifact_path.resolve()
        try:
            rel = resolved.relative_to(run_dir_resolved)
        except ValueError as exc:
            raise ValueError(
                f"artifact path must be inside run directory: {artifact_path}"
            ) from exc
        data = resolved.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        rel_posix = rel.as_posix()
        with self._lock:
            manifest = self._load_manifest()
            artifacts = cast(dict[str, Any], manifest["artifacts"])
            if key in artifacts:
                raise FileExistsError(f"artifact key already recorded: {key}")
            artifacts[key] = {
                "path": rel_posix,
                "sha256": sha,
                "size": len(data),
                "created_at": _utc_now(),
            }
            self._write_manifest(manifest)
            self._manifest = manifest
        return sha

    def verify_manifest(self) -> bool:
        try:
            manifest = self._load_manifest()
        except (OSError, json.JSONDecodeError, RunStoreError):
            return False
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            return False
        run_dir_resolved = self.run_dir.resolve()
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
            candidate = (self.run_dir / rel_path).resolve()
            try:
                candidate.relative_to(run_dir_resolved)
            except ValueError:
                return False
            if not candidate.is_file():
                return False
            data = candidate.read_bytes()
            if len(data) != expected_size:
                return False
            if hashlib.sha256(data).hexdigest() != expected_sha:
                return False
        return True

    def _iter_attempt_dirs_desc(self) -> list[Path]:
        if not self.attempts_dir.is_dir():
            return []
        dirs = [
            entry
            for entry in self.attempts_dir.iterdir()
            if entry.is_dir() and _ATTEMPT_DIR_RE.fullmatch(entry.name)
        ]
        dirs.sort(key=lambda path: int(path.name), reverse=True)
        return dirs

    def _find_valid_step(self, step_name: str) -> tuple[Path, bytes] | None:
        if not isinstance(step_name, str) or not step_name:
            raise ValueError("step_name must be a non-empty relative path")
        rel = Path(step_name)
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError(f"invalid step_name: {step_name!r}")
        try:
            manifest = self._load_manifest()
        except (OSError, json.JSONDecodeError, RunStoreError):
            return None
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            return None
        run_dir_resolved = self.run_dir.resolve()
        for attempt in self._iter_attempt_dirs_desc():
            candidate = attempt / rel
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            try:
                rel_posix = resolved.relative_to(run_dir_resolved).as_posix()
            except ValueError:
                continue
            try:
                data = resolved.read_bytes()
            except OSError:
                continue
            sha = hashlib.sha256(data).hexdigest()
            size = len(data)
            for entry in artifacts.values():
                if not isinstance(entry, dict):
                    continue
                if entry.get("path") != rel_posix:
                    continue
                if entry.get("sha256") == sha and entry.get("size") == size:
                    return resolved, data
        return None

    def has_completed_step(self, step_name: str) -> bool:
        return self._find_valid_step(step_name) is not None

    def load_step_json(self, step_name: str) -> dict[str, Any] | None:
        found = self._find_valid_step(step_name)
        if found is None:
            return None
        _, data = found
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, dict):
            raise ValueError(f"step artifact {step_name!r} is not a JSON object")
        return cast(dict[str, Any], parsed)
