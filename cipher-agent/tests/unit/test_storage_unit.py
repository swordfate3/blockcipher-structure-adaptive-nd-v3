from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cipher_agent.storage import (
    RunAlreadyExistsError,
    RunNotFoundError,
    RunStore,
    RuntimeSecretLeakError,
    assert_no_runtime_secrets,
    open_sqlite_checkpointer,
)
from cipher_agent.storage.checkpoint import open_sqlite_checkpointer as open_checkpointer_direct


def test_claim_creates_run_and_rejects_duplicate(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-001")
    assert store.run_dir == tmp_path / "run-001"
    assert store.run_dir.is_dir()
    assert (store.run_dir / "attempts").is_dir()
    manifest = json.loads((store.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "run-001"
    assert manifest["artifacts"] == {}
    assert store.verify_manifest() is True

    with pytest.raises(RunAlreadyExistsError):
        RunStore.claim(tmp_path, "run-001")


@pytest.mark.parametrize(
    "bad_run_id",
    ["", "-bad", "bad id", "a" * 65, "../x", "a/b", ".hidden", "run.1", "a" * 64 + "x"],
)
def test_claim_rejects_invalid_run_id(tmp_path: Path, bad_run_id: str) -> None:
    with pytest.raises(ValueError):
        RunStore.claim(tmp_path, bad_run_id)


def test_claim_accepts_max_length_and_allowed_charset(tmp_path: Path) -> None:
    run_id = "A1_b-" + "x" * 59
    assert len(run_id) == 64
    store = RunStore.claim(tmp_path, run_id)
    assert store.run_id == run_id


def test_open_existing_requires_existing_run(tmp_path: Path) -> None:
    with pytest.raises(RunNotFoundError):
        RunStore.open_existing(tmp_path, "missing")
    with pytest.raises(ValueError):
        RunStore.open_existing(tmp_path, "bad id")


def test_start_attempt_increments_and_preserves_old_attempt(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-attempts")
    first = store.start_attempt()
    assert first == store.run_dir / "attempts" / "001"
    path1, sha1 = store.write_json_atomic("step.json", {"value": 1})
    assert path1 == first / "step.json"
    original_bytes = path1.read_bytes()
    original_mtime_ns = path1.stat().st_mtime_ns
    original_sha = hashlib.sha256(original_bytes).hexdigest()
    assert sha1 == original_sha

    second = store.start_attempt()
    assert second == store.run_dir / "attempts" / "002"
    path2, _ = store.write_json_atomic("step.json", {"value": 2})
    assert path2 == second / "step.json"
    assert path1.read_bytes() == original_bytes
    assert path1.stat().st_mtime_ns == original_mtime_ns
    assert store.current_attempt == second

    reopened = RunStore.open_existing(tmp_path, "run-attempts")
    assert reopened.start_attempt() == store.run_dir / "attempts" / "003"


def test_write_requires_active_attempt(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "no-attempt")
    with pytest.raises(RuntimeError):
        store.write_json_atomic("x.json", {"a": 1})
    with pytest.raises(RuntimeError):
        store.write_text_atomic("x.txt", "hello")


def test_write_atomic_refuses_overwrite_and_updates_manifest(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-write")
    store.start_attempt()
    path, sha = store.write_json_atomic("result.json", {"b": 2, "a": 1})
    content = path.read_text(encoding="utf-8")
    assert content == '{\n  "a": 1,\n  "b": 2\n}\n'
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((store.run_dir / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["artifacts"]["attempts/001/result.json"]
    assert entry["sha256"] == sha
    assert entry["size"] == path.stat().st_size
    assert entry["path"] == "attempts/001/result.json"

    with pytest.raises(FileExistsError):
        store.write_json_atomic("result.json", {"a": 2})
    assert path.read_text(encoding="utf-8") == content

    text_path, text_sha = store.write_text_atomic("nested/note.txt", "hello")
    assert text_path == store.run_dir / "attempts" / "001" / "nested" / "note.txt"
    assert text_sha == hashlib.sha256(b"hello").hexdigest()
    with pytest.raises(FileExistsError):
        store.write_text_atomic("nested/note.txt", "changed")
    assert text_path.read_text(encoding="utf-8") == "hello"
    assert store.verify_manifest() is True


def test_path_traversal_rejected(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-path")
    store.start_attempt()
    for rel_path in ["../escape.json", "/etc/passwd", "a/../../escape.json", "", "."]:
        with pytest.raises(ValueError):
            store.write_json_atomic(rel_path, {"a": 1})
        with pytest.raises(ValueError):
            store.write_text_atomic(rel_path, "x")


def test_manifest_verification_detects_tampering(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-tamper")
    store.start_attempt()
    path, _ = store.write_json_atomic("step.json", {"ok": True})
    assert store.verify_manifest() is True
    path.write_text('{"ok": false}\n', encoding="utf-8")
    assert store.verify_manifest() is False


def test_has_completed_step_and_load_step_json_use_latest_valid_attempt(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-steps")
    assert store.has_completed_step("innovation1_result.json") is False
    assert store.load_step_json("innovation1_result.json") is None

    store.start_attempt()
    path1, _ = store.write_json_atomic("innovation1_result.json", {"attempt": 1})
    assert store.has_completed_step("innovation1_result.json") is True
    assert store.load_step_json("innovation1_result.json") == {"attempt": 1}

    store.start_attempt()
    path2, _ = store.write_json_atomic("innovation1_result.json", {"attempt": 2})
    assert store.load_step_json("innovation1_result.json") == {"attempt": 2}

    path2.write_text('{"attempt": 999}\n', encoding="utf-8")
    assert store.has_completed_step("innovation1_result.json") is True
    assert store.load_step_json("innovation1_result.json") == {"attempt": 1}
    assert path1.exists()

    path1.write_text("corrupted", encoding="utf-8")
    assert store.has_completed_step("innovation1_result.json") is False
    assert store.load_step_json("innovation1_result.json") is None


def test_append_event_adds_utc_timestamp(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-events")
    store.append_event({"event": "started", "step": "extract_cipher"})
    store.append_event({"event": "finished", "timestamp": "2000-01-01T00:00:00+00:00"})
    lines = (store.run_dir / "state_trace.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["event"] == "started"
    assert first["step"] == "extract_cipher"
    ts = datetime.fromisoformat(first["timestamp"])
    assert ts.tzinfo is not None
    assert ts.utcoffset() == UTC.utcoffset(ts)
    ts2 = datetime.fromisoformat(second["timestamp"])
    assert ts2.year >= 2024


def test_assert_no_runtime_secrets_rejects_forbidden_keys_and_text() -> None:
    assert_no_runtime_secrets({"safe": [1, 2, {"note": "public spec"}]})
    with pytest.raises(RuntimeSecretLeakError):
        assert_no_runtime_secrets({"master_key_bytes": "00" * 8})
    with pytest.raises(RuntimeSecretLeakError):
        assert_no_runtime_secrets({"nested": {"raw_plaintexts": [1, 2]}})
    with pytest.raises(RuntimeSecretLeakError):
        assert_no_runtime_secrets({"list": [{"sample_labels": [0, 1]}]})
    with pytest.raises(RuntimeSecretLeakError):
        assert_no_runtime_secrets("trace mentions runtime_key_hex here")


def test_store_write_rejects_runtime_secrets(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-secrets")
    store.start_attempt()
    with pytest.raises(RuntimeSecretLeakError):
        store.write_json_atomic("bad.json", {"ciphertexts": ["00"]})
    assert not (store.run_dir / "attempts" / "001" / "bad.json").exists()
    with pytest.raises(RuntimeSecretLeakError):
        store.write_text_atomic("bad.txt", "raw_plaintexts")
    with pytest.raises(RuntimeSecretLeakError):
        store.append_event({"event": "x", "payload": {"master_key_hex": "00"}})
    assert not (store.run_dir / "state_trace.jsonl").exists()


def test_record_artifact_and_manifest_entry(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-record")
    attempt = store.start_attempt()
    custom_path = attempt / "weights.bin"
    custom_path.write_bytes(b"123456")
    sha = store.record_artifact("weights", custom_path)
    assert sha == hashlib.sha256(b"123456").hexdigest()
    manifest = json.loads((store.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifacts"]["weights"]["path"] == "attempts/001/weights.bin"
    assert manifest["artifacts"]["weights"]["size"] == 6
    assert store.verify_manifest() is True
    with pytest.raises(FileExistsError):
        store.record_artifact("weights", custom_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        store.record_artifact("outside", outside)


def test_open_sqlite_checkpointer_creates_parent_and_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "dir" / "checkpoints.sqlite"
    with open_sqlite_checkpointer(db_path) as saver:
        assert db_path.exists()
        assert saver is not None
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in rows}
    assert "checkpoints" in tables
    assert "writes" in tables

    db_path2 = tmp_path / "direct.sqlite"
    with open_checkpointer_direct(db_path2) as saver2:
        assert saver2 is not None
    assert db_path2.exists()
