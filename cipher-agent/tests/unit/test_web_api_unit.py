from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from cipher_agent.cli import main as cli_main
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    FinalRoundSpec,
    SandboxVerificationReport,
    VerifiedCipherArtifact,
    WordLayout,
)
from cipher_agent.schemas.experiment import (
    ArmResult,
    BudgetPolicy,
    EpochPoint,
    Innovation1Result,
    Innovation2ArmResult,
    Innovation2Result,
    PeelProbeResult,
    RoundScanPoint,
)
from cipher_agent.schemas.representation import (
    CovScore,
    RepresentationSpec,
    TopologyDiagnosis,
)
from cipher_agent.storage import RunStore
from cipher_agent.web import reader
from cipher_agent.web.app import create_app
from cipher_agent.web.manager import (
    JobConfigError,
    JobConflictError,
    JobManager,
    build_resume_argv,
    redact_secrets,
    sanitize_upload_filename,
)
from cipher_agent.web.schemas import PendingInterrupt, RunDetail, RunSummary

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
CONFIGS_DIR = PROJECT_ROOT / "configs"


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_ROOT) + (os.pathsep + existing if existing else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in (
        "CIPHER_AGENT_API_KEY",
        "CIPHER_AGENT_BASE_URL",
        "CIPHER_AGENT_MODEL",
        "CIPHER_AGENT_TIMEOUT_SEC",
        "CIPHER_AGENT_PI_MODELS_PATH",
    ):
        env.pop(key, None)
    return env


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "CIPHER_AGENT_API_KEY",
        "CIPHER_AGENT_BASE_URL",
        "CIPHER_AGENT_MODEL",
        "CIPHER_AGENT_TIMEOUT_SEC",
        "CIPHER_AGENT_PI_MODELS_PATH",
    ):
        monkeypatch.delenv(key, raising=False)


def _snapshot_tree(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _wait_until(predicate: Callable[[], bool], *, timeout: float = 6.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met before timeout")


def _verified_artifact() -> VerifiedCipherArtifact:
    spec = CipherSpecIR(
        name="TOY16",
        family="SPN",
        block_bits=16,
        key_bits=16,
        total_rounds=4,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=8),
        final_round=FinalRoundSpec(
            operations=["xor", "sbox", "perm"],
            has_bit_permutation=True,
            has_word_rotations=False,
            word_rotations=[],
            has_modular_addition=False,
            has_linear_mix=False,
            feistel_like=False,
            notes="toy",
        ),
        recommended_input_diff_hex="8000",
        source_path="toy.txt",
        source_sha256="a" * 64,
    )
    verification = SandboxVerificationReport(
        passed=True,
        ast_safe=True,
        roundtrip_ok=True,
        kat_status="PASS",
        avalanche_ok=True,
        code_sha256="b" * 64,
        errors=[],
    )
    return VerifiedCipherArtifact(
        spec=spec,
        module_path="attempts/001/verified_cipher.py",
        code_sha256="b" * 64,
        verification=verification,
    )


def _topology_diagnosis() -> TopologyDiagnosis:
    baseline = RepresentationSpec(
        name="R0+",
        kind="R0+",
        block_bits=16,
        channels=3,
        length=16,
        cov_score=CovScore(
            cov_k1=0.0, cov_k3=0.0, cov_k7=0.0, mean_distance=4.0, pair_count=64
        ),
        rationale="baseline",
    )
    folded = RepresentationSpec(
        name="R2_fold",
        kind="R2_fold",
        block_bits=16,
        channels=6,
        length=8,
        word_grid=(2, 8),
        cov_score=CovScore(
            cov_k1=1.0, cov_k3=0.8, cov_k7=0.2, mean_distance=1.5, pair_count=64
        ),
        rationale="folded",
    )
    return TopologyDiagnosis(
        block_bits=16,
        coupling_pairs=[(0, 1), (1, 2)],
        detected_word_grid=(2, 8),
        detected_word_rotations=None,
        detected_permutation=None,
        feistel_derived_verified=False,
        candidates=[baseline, folded],
        selected_representation="R2_fold",
    )


def _learning_curve(*, peel: bool = False) -> list[EpochPoint]:
    return [
        EpochPoint(
            epoch=epoch,
            train_loss=0.7 - 0.1 * epoch,
            dev_acc=0.6 + 0.1 * epoch,
            dev_bce=0.5 - 0.1 * epoch,
            peel_exact_acc=(0.2 * epoch) if peel else None,
        )
        for epoch in (1, 2)
    ]


def _innovation1_result(*, empty_arms: bool = False) -> Innovation1Result:
    arms: list[ArmResult] = []
    if not empty_arms:
        arms.append(
            ArmResult(
                arm_name="R0+",
                backbone="FlexibleUnifiedRepResNet",
                representation_name="R0+",
                param_count=1000,
                trunk_readout_sha256="c" * 64,
                best_epoch=1,
                dev_acc=0.75,
                dev_bce=0.4,
                test_acc=0.75,
                test_bce=0.42,
                wilson_ci_low=0.6,
                wilson_ci_high=0.86,
                learning_curve=_learning_curve(),
                checkpoint_path="attempts/001/checkpoints/00_R0.pt",
                checkpoint_sha256="d" * 64,
            )
        )
    return Innovation1Result(
        cipher_name="TOY16",
        rounds=4,
        input_diff_hex="8000",
        selected_representation="R2_fold",
        arms=arms,
        baseline_vs_best_delta_acc=0.0,
        mcnemar_chi2=0.0,
        mcnemar_p_value=1.0,
        status="COMPLETED",
    )


def _innovation2_result(*, empty_arms: bool = False) -> Innovation2Result:
    scan = [
        RoundScanPoint(
            rounds=1,
            test_acc=0.9,
            test_bce=0.2,
            wilson_ci_low=0.8,
            wilson_ci_high=0.95,
            is_near_random=False,
        ),
        RoundScanPoint(
            rounds=2,
            test_acc=0.5,
            test_bce=0.7,
            wilson_ci_low=0.35,
            wilson_ci_high=0.65,
            is_near_random=True,
        ),
    ]
    probes = [
        PeelProbeResult(
            peel_rounds=1,
            peeler_kind="spn_group_lstm",
            bit_acc=0.65,
            exact_block_acc=0.1,
            feasible=True,
            checkpoint_path="attempts/001/checkpoints/peeler_k01.pt",
            checkpoint_sha256="e" * 64,
        )
    ]
    arms: list[Innovation2ArmResult] = []
    if not empty_arms:
        arms.extend(
            [
                Innovation2ArmResult(
                    arm_name="direct_r2",
                    rounds=2,
                    peel_rounds=0,
                    test_acc=0.5,
                    test_bce=0.7,
                    wilson_ci_low=0.35,
                    wilson_ci_high=0.65,
                    peel_exact_acc=None,
                    learning_curve=_learning_curve(),
                ),
                Innovation2ArmResult(
                    arm_name="soft_gated_e2e_k1",
                    rounds=2,
                    peel_rounds=1,
                    test_acc=0.8,
                    test_bce=0.3,
                    wilson_ci_low=0.65,
                    wilson_ci_high=0.9,
                    peel_exact_acc=0.2,
                    learning_curve=_learning_curve(peel=True),
                ),
            ]
        )
    return Innovation2Result(
        cipher_name="TOY16",
        input_diff_hex="8000",
        frontier_scan=scan,
        near_random_round=2,
        public_unmix_test_acc=0.55,
        peel_probes=probes,
        selected_peel_rounds=1,
        selected_peeler_kind="spn_group_lstm",
        arms=arms,
        status="COMPLETED",
    )


def _write_saved_run(
    root: Path,
    run_id: str,
    *,
    include_innovation: bool = True,
    empty_arms: bool = False,
) -> Path:
    store = RunStore.claim(root, run_id)
    store.start_attempt()
    store.write_json_atomic(
        "budget.json", BudgetPolicy().model_dump(mode="json")
    )
    store.write_json_atomic(
        "verified_cipher.json", _verified_artifact().model_dump(mode="json")
    )
    if include_innovation:
        store.write_json_atomic(
            "topology_diagnosis.json",
            _topology_diagnosis().model_dump(mode="json"),
        )
        store.write_json_atomic(
            "innovation1_result.json",
            _innovation1_result(empty_arms=empty_arms).model_dump(mode="json"),
        )
        store.write_json_atomic(
            "innovation2_result.json",
            _innovation2_result(empty_arms=empty_arms).model_dump(mode="json"),
        )
    return store.run_dir


class _ResumeState(TypedDict, total=False):
    status: str
    llm_call_count: int


def _noop_resume_node(state: _ResumeState) -> _ResumeState:
    return {"llm_call_count": int(state.get("llm_call_count", 0))}


class _GateState(TypedDict, total=False):
    x: int


def _gate_node(state: _GateState) -> _GateState:
    _ = interrupt(
        {
            "gate": "approval_extraction",
            "message": "approve extraction gate",
            "cipher_name": "TOY16",
            "kat_status": "PASS",
            "verification": {"kat_status": "PASS"},
        }
    )
    return {"x": int(state.get("x", 0)) + 1}


def _build_interrupt_checkpoint_db(db_path: Path, run_id: str) -> None:
    builder: StateGraph[_GateState] = StateGraph(_GateState)
    builder.add_node("gate", _gate_node)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        saver.setup()
        graph = builder.compile(checkpointer=saver)
        graph.invoke({"x": 1}, {"configurable": {"thread_id": run_id}})


def _factory_from_script(
    captured: list[dict[str, Any]],
    script: str,
) -> Callable[..., list[str]]:
    def factory(**kwargs: Any) -> list[str]:
        captured.append(kwargs)
        return [sys.executable, "-B", "-c", script]

    return factory


# ----------------------------------------------------------------------
# Health, presets, secret hygiene
# ----------------------------------------------------------------------
def test_health_and_presets_never_expose_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
    )
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        payload: dict[str, Any] = response.json()
        assert payload["ok"] is True
        assert payload["runs_root"] == str(runs_root.resolve())
        assert payload["llm_configured"] is False
        assert payload["pi_ds_flash_configured"] is False
        assert payload["active_run_id"] is None
        assert isinstance(payload["cuda_available"], bool)
        assert set(payload["presets"]) == {"smoke", "screen", "formal"}
        smoke_budget = BudgetPolicy.model_validate(payload["presets"]["smoke"])
        assert smoke_budget.execution_mode == "demo_fast"

        presets_response = client.get("/api/v1/presets")
        assert presets_response.status_code == 200
        presets: dict[str, dict[str, Any]] = presets_response.json()
        assert set(presets) == {"smoke", "screen", "formal"}
        assert BudgetPolicy.model_validate(presets["formal"]).execution_mode == "formal"
    assert not runs_root.exists()

    secret = "sk-secret-health-1234567890abcdef"
    pi_path = tmp_path / "models.json"
    pi_path.write_text(
        json.dumps(
            {
                "providers": {
                    "subopenai": {
                        "apiKey": secret,
                        "baseUrl": "https://example.invalid/v1",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    app_pi = create_app(runs_root, pi_models_path=pi_path)
    with TestClient(app_pi) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert secret not in response.text
        payload = response.json()
        assert payload["llm_configured"] is True
        assert payload["pi_ds_flash_configured"] is True
        assert payload["llm_model"] == "deepseek-flash"
        assert payload["llm_base_url"] == "https://example.invalid/v1"

    env_secret = "sk-env-secret-0987654321fedcba"
    monkeypatch.setenv("CIPHER_AGENT_API_KEY", env_secret)
    monkeypatch.setenv("CIPHER_AGENT_BASE_URL", "https://env.invalid/v1")
    app_env = create_app(runs_root, pi_models_path=tmp_path / "missing-models.json")
    with TestClient(app_env) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert env_secret not in response.text
        assert "CIPHER_AGENT_API_KEY" not in response.text
        payload = response.json()
        assert payload["llm_configured"] is True
        assert payload["llm_base_url"] == "https://env.invalid/v1"


# ----------------------------------------------------------------------
# Read-only listing, detail, attempt selection, manifest cache
# ----------------------------------------------------------------------
def test_list_and_detail_runs_partial_empty_arms_and_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    full_dir = _write_saved_run(runs_root, "run-full")
    empty_dir = _write_saved_run(runs_root, "run-empty", empty_arms=True)
    partial_dir = _write_saved_run(runs_root, "run-partial", include_innovation=False)
    (runs_root / ".active_job.json").write_text("{}", encoding="utf-8")
    (runs_root / ".hidden-run").mkdir()
    (runs_root / "not-a-run.txt").write_text("x", encoding="utf-8")
    (runs_root / "bad.dir").mkdir()

    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
    )
    with TestClient(app) as client:
        response = client.get("/api/v1/runs")
        assert response.status_code == 200
        summaries: list[dict[str, Any]] = response.json()
        ids = [item["run_id"] for item in summaries]
        assert set(ids) == {"run-full", "run-empty", "run-partial"}
        assert ".hidden-run" not in ids
        for item in summaries:
            RunSummary.model_validate(item)
            assert item["manifest_valid"] is True
            assert item["attempts_count"] == 1
            assert item["interrupted"] is False
            assert item["pending_gate"] is None
            assert item["created_at"] is not None
            assert item["cipher_name"] == "TOY16"
        by_id = {item["run_id"]: item for item in summaries}
        assert by_id["run-empty"]["has_innovation1"] is True
        assert by_id["run-empty"]["has_innovation2"] is True
        assert by_id["run-partial"]["has_innovation1"] is False
        assert by_id["run-partial"]["has_innovation2"] is False

        empty_detail = client.get("/api/v1/runs/run-empty")
        assert empty_detail.status_code == 200
        empty_payload: dict[str, Any] = empty_detail.json()
        RunDetail.model_validate(empty_payload)
        assert empty_payload["innovation2_result"]["arms"] == []
        assert empty_payload["innovation1_result"]["arms"] == []
        assert empty_payload["attempts"] == ["001"]
        assert empty_payload["selected_attempt"] == "001"
        assert empty_payload["active_process"] is False
        assert "attempts/001/innovation1_result.json" in empty_payload["report_files"]
        assert all(
            Path(name).suffix in reader.ARTIFACT_SUFFIXES
            for name in empty_payload["report_files"]
        )

        partial_detail = client.get("/api/v1/runs/run-partial")
        assert partial_detail.status_code == 200
        partial_payload: dict[str, Any] = partial_detail.json()
        assert partial_payload["verified_cipher"]["spec"]["name"] == "TOY16"
        assert partial_payload["budget"]["execution_mode"] == "demo_fast"
        assert partial_payload["topology_diagnosis"] is None
        assert partial_payload["innovation1_result"] is None
        assert partial_payload["innovation2_result"] is None

        # Add a second append-only attempt and query both attempts explicitly.
        reopened = RunStore.open_existing(runs_root, "run-full")
        reopened.start_attempt()
        reopened.write_json_atomic(
            "budget.json", BudgetPolicy(device="cuda:0").model_dump(mode="json")
        )
        attempt1 = client.get("/api/v1/runs/run-full", params={"attempt": "001"})
        attempt2 = client.get("/api/v1/runs/run-full", params={"attempt": "002"})
        assert attempt1.status_code == 200
        assert attempt2.status_code == 200
        assert attempt1.json()["budget"]["device"] == "cpu"
        assert attempt2.json()["budget"]["device"] == "cuda:0"
        assert attempt2.json()["attempts"] == ["001", "002"]
        assert attempt2.json()["selected_attempt"] == "002"
        # Default selects per-artifact latest valid attempt (002 budget, 001 results).
        default_detail = client.get("/api/v1/runs/run-full")
        assert default_detail.status_code == 200
        assert default_detail.json()["budget"]["device"] == "cuda:0"
        assert default_detail.json()["innovation1_result"] is not None

        assert client.get("/api/v1/runs/run-full", params={"attempt": "abc"}).status_code == 400
        assert client.get("/api/v1/runs/run-full", params={"attempt": "009"}).status_code == 404
        assert client.get("/api/v1/runs/bad%20id").status_code == 400
        assert client.get("/api/v1/runs/does-not-exist").status_code == 404

    assert full_dir.is_dir() and empty_dir.is_dir() and partial_dir.is_dir()


def test_manifest_valid_is_cached_by_mtime_and_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader.clear_manifest_cache()
    run_dir = _write_saved_run(tmp_path / "runs", "cache-run")
    assert reader.verify_manifest_cached(run_dir) is True
    key = str((run_dir / "manifest.json").resolve())
    assert key in reader._MANIFEST_CACHE

    def _boom(_run_dir: Path) -> bool:
        raise AssertionError("manifest should be served from cache")

    monkeypatch.setattr(reader, "_compute_manifest_valid", _boom)
    assert reader.verify_manifest_cached(run_dir) is True
    reader.clear_manifest_cache()


# ----------------------------------------------------------------------
# Read-only SQLite checkpoint inspection
# ----------------------------------------------------------------------
def test_missing_checkpoint_never_creates_db_and_interrupt_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    plain_dir = _write_saved_run(runs_root, "no-checkpoint")
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
    )
    with TestClient(app) as client:
        response = client.get("/api/v1/runs/no-checkpoint")
        assert response.status_code == 200
        payload: dict[str, Any] = response.json()
        assert payload["pending_interrupt"] is None
        assert payload["interrupted"] is False
    assert not (plain_dir / "checkpoints.sqlite").exists()

    gate_dir = _write_saved_run(runs_root, "gate-run")
    db_path = gate_dir / "checkpoints.sqlite"
    _build_interrupt_checkpoint_db(db_path, "gate-run")
    assert db_path.is_file()
    before_bytes = db_path.read_bytes()
    before_sidecars = sorted(
        path.name for path in gate_dir.iterdir() if path.name.startswith("checkpoints.sqlite")
    )

    with TestClient(app) as client:
        detail = client.get("/api/v1/runs/gate-run")
        assert detail.status_code == 200
        data: dict[str, Any] = detail.json()
        assert data["status"] == "INTERRUPTED"
        assert data["interrupted"] is True
        pending = data["pending_interrupt"]
        assert pending is not None
        assert pending["gate"] == "approval_extraction"
        assert "approve extraction gate" in pending["message"]
        PendingInterrupt.model_validate(pending)

        summaries = client.get("/api/v1/runs").json()
        gate_summary = next(item for item in summaries if item["run_id"] == "gate-run")
        assert gate_summary["interrupted"] is True
        assert gate_summary["pending_gate"] == "approval_extraction"
        assert gate_summary["status"] == "INTERRUPTED"

        events = client.get("/api/v1/runs/gate-run/events")
        assert events.status_code == 200
        assert events.json() == []

    assert db_path.read_bytes() == before_bytes
    after_sidecars = sorted(
        path.name for path in gate_dir.iterdir() if path.name.startswith("checkpoints.sqlite")
    )
    assert after_sidecars == before_sidecars

    # Corrupt DB degrades gracefully without 500.
    corrupt_dir = _write_saved_run(runs_root, "corrupt-db")
    corrupt_db = corrupt_dir / "checkpoints.sqlite"
    corrupt_db.write_bytes(b"this is not a sqlite database")
    corrupt_before = corrupt_db.read_bytes()
    with TestClient(app) as client:
        response = client.get("/api/v1/runs/corrupt-db")
        assert response.status_code == 200
        assert response.json()["pending_interrupt"] is None
    assert corrupt_db.read_bytes() == corrupt_before

    # Lock contention degrades gracefully without 500 and within timeout.
    def _locked_connect(*_args: Any, **_kwargs: Any) -> sqlite3.Connection:
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(sqlite3, "connect", _locked_connect)
        with TestClient(app) as client:
            started = time.monotonic()
            response = client.get("/api/v1/runs/gate-run")
            elapsed = time.monotonic() - started
            assert response.status_code == 200
            assert response.json()["pending_interrupt"] is None
            assert elapsed < 5.0


# ----------------------------------------------------------------------
# Artifact path traversal / symlink / suffix security
# ----------------------------------------------------------------------
def test_artifact_download_rejects_traversal_symlink_and_bad_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    run_dir = _write_saved_run(runs_root, "artifact-run")
    report_dir = run_dir / "attempts" / "001" / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    png_bytes = b"\x89PNG\r\n\x1a\nfake-image"
    (report_dir / "chart.png").write_bytes(png_bytes)
    (report_dir / "report.html").write_text("<html>report</html>", encoding="utf-8")
    (run_dir / "attempts" / "001" / "model.pt").write_bytes(b"weights")
    (run_dir / "checkpoints.sqlite").write_bytes(b"sqlite")
    (run_dir / ".env").write_text("API_KEY=should-never-download", encoding="utf-8")
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside-secret")
    symlink = report_dir / "escape.png"
    symlink.symlink_to(outside)

    direct_errors = [
        "../manifest.json",
        "attempts/001/../../manifest.json",
        "/etc/passwd",
        "attempts/001/model.pt",
        "attempts/001/report/escape.png",
        ".env",
    ]
    for bad_path in direct_errors:
        with pytest.raises(reader.InvalidArtifactPathError):
            reader.resolve_safe_artifact_path(run_dir, bad_path)

    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
    )
    with TestClient(app) as client:
        ok_png = client.get(
            "/api/v1/runs/artifact-run/artifacts/attempts/001/report/chart.png"
        )
        assert ok_png.status_code == 200
        assert ok_png.headers["content-type"].startswith("image/png")
        assert ok_png.content == png_bytes

        ok_html = client.get(
            "/api/v1/runs/artifact-run/artifacts/attempts/001/report/report.html"
        )
        assert ok_html.status_code == 200
        assert "<html>report</html>" in ok_html.text

        for rel in (
            "attempts/001/model.pt",
            "checkpoints.sqlite",
            ".env",
            "attempts/001/report/escape.png",
        ):
            response = client.get(
                f"/api/v1/runs/artifact-run/artifacts/{rel}"
            )
            assert response.status_code in {400, 403, 404}

        encoded_traversal = client.get(
            "/api/v1/runs/artifact-run/artifacts/..%2F..%2Foutside.png"
        )
        assert encoded_traversal.status_code in {400, 403, 404}

        missing = client.get(
            "/api/v1/runs/artifact-run/artifacts/attempts/001/report/missing.png"
        )
        assert missing.status_code == 404


# ----------------------------------------------------------------------
# Multipart-only preflight /api/v1/check
# ----------------------------------------------------------------------
def test_check_endpoint_multipart_only_and_zero_runs_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    (runs_root / "sentinel.txt").write_text("keep", encoding="utf-8")
    before = _snapshot_tree(tmp_path)
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
    )
    payload_bytes = b"toy cipher source\n"
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", payload_bytes, "text/plain")},
            data={"preset": "smoke"},
        )
        assert response.status_code == 200
        body: dict[str, Any] = response.json()
        assert body["ok"] is True
        assert body["input_sha256"] == hashlib.sha256(payload_bytes).hexdigest()
        assert body["input_size"] == len(payload_bytes)
        assert body["budget_valid"] is True
        assert body["execution_mode"] == "demo_fast"
        assert body["device"] == "cpu"
        assert body["llm_configured"] is False

        custom_budget = json.dumps(
            {
                "execution_mode": "screen",
                "device": "cpu",
                "require_human_approval": True,
            }
        )
        response_custom = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.c", b"int main(){}", "text/plain")},
            data={"budget_json": custom_budget},
        )
        assert response_custom.status_code == 200
        assert response_custom.json()["execution_mode"] == "screen"
        assert response_custom.json()["device"] == "cpu"

        invalid_budget = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"budget_json": "{"},
        )
        assert invalid_budget.status_code in {400, 422}

        unknown_field = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"input_path": "/etc/passwd"},
        )
        assert unknown_field.status_code == 400

        traversal_name = client.post(
            "/api/v1/check",
            files={"input_file": ("../../etc/passwd.py", b"x=1", "text/plain")},
            data={"preset": "smoke"},
        )
        assert traversal_name.status_code == 400

        bad_suffix = client.post(
            "/api/v1/check",
            files={"input_file": ("malware.exe", b"MZ", "application/octet-stream")},
            data={"preset": "smoke"},
        )
        assert bad_suffix.status_code == 400

        missing_file = client.post(
            "/api/v1/check", data={"preset": "smoke"}
        )
        assert missing_file.status_code == 400

        string_path = client.post(
            "/api/v1/check",
            data={"input_file": "/etc/passwd", "preset": "smoke"},
        )
        assert string_path.status_code == 400

        json_body = client.post(
            "/api/v1/check",
            json={"input_path": "/etc/passwd", "preset": "smoke"},
        )
        assert json_body.status_code in {400, 415, 422}

    assert _snapshot_tree(tmp_path) == before
    assert not (tmp_path / ".web_staging").exists()


# ----------------------------------------------------------------------
# Post /api/v1/runs validation, staging, claim, cleanup
# ----------------------------------------------------------------------
def test_create_run_validation_and_staging_without_claim_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    captured: list[dict[str, Any]] = []
    claim_script = (
        "import sys\n"
        "from cipher_agent.storage.run_store import RunStore\n"
        "assert open(sys.argv[3], 'rb').read() == b'x=1\\n'\n"
        "store = RunStore.claim(sys.argv[1], sys.argv[2])\n"
        "store.start_attempt()\n"
        "store.write_json_atomic('budget.json', {'claimed': True})\n"
    )

    def factory(**kwargs: Any) -> list[str]:
        captured.append(kwargs)
        return [
            sys.executable,
            "-B",
            "-c",
            claim_script,
            str(kwargs["root"]),
            str(kwargs["run_id"]),
            str(kwargs["input_path"]),
        ]

    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
        runner_cmd_factory=factory,
    )
    with TestClient(app) as client:
        # Existing run duplicate -> 409.
        _write_saved_run(runs_root, "dup-run")
        dup_response = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"run_id": "dup-run", "preset": "smoke"},
        )
        assert dup_response.status_code == 409

        for bad_id in ("bad id", "../evil", "a" * 65, "-leading"):
            response = client.post(
                "/api/v1/runs",
                files={"input_file": ("toy.py", b"x=1", "text/plain")},
                data={"run_id": bad_id, "preset": "smoke"},
            )
            assert response.status_code == 400

        invalid_cases: list[tuple[dict[str, str], str]] = [
            ({"run_id": "bad-budget", "budget_json": "{"}, "invalid budget"),
            ({"run_id": "bad-rounds-0", "preset": "smoke", "rounds": "0"}, "rounds"),
            ({"run_id": "bad-rounds-neg", "preset": "smoke", "rounds": "-2"}, "rounds"),
            ({"run_id": "bad-rounds-abc", "preset": "smoke", "rounds": "abc"}, "rounds"),
            ({"run_id": "bad-diff", "preset": "smoke", "input_diff": "zz"}, "diff"),
            ({"run_id": "bad-path-field", "input_path": "/etc/passwd"}, "unknown"),
        ]
        for data, label in invalid_cases:
            response = client.post(
                "/api/v1/runs",
                files={"input_file": ("toy.py", b"x=1", "text/plain")},
                data=data,
            )
            assert response.status_code in {400, 422}, label

        bad_suffix = client.post(
            "/api/v1/runs",
            files={"input_file": ("evil.exe", b"MZ", "application/octet-stream")},
            data={"run_id": "bad-suffix", "preset": "smoke"},
        )
        assert bad_suffix.status_code == 400

        bad_kat_suffix = client.post(
            "/api/v1/runs",
            files={
                "input_file": ("toy.py", b"x=1", "text/plain"),
                "kat_file": ("kat.txt", b"[]", "text/plain"),
            },
            data={"run_id": "bad-kat", "preset": "smoke"},
        )
        assert bad_kat_suffix.status_code == 400

        bad_kat_json = client.post(
            "/api/v1/runs",
            files={
                "input_file": ("toy.py", b"x=1", "text/plain"),
                "kat_file": ("kat.json", b"{", "application/json"),
            },
            data={"run_id": "bad-kat-json", "preset": "smoke"},
        )
        assert bad_kat_json.status_code == 400

        # Missing LLM config with default real runner -> 400 and no staging.
        no_llm_app = create_app(
            runs_root,
            configs_dir=CONFIGS_DIR,
            pi_models_path=tmp_path / "missing-models.json",
        )
        with TestClient(no_llm_app) as no_llm_client:
            no_llm = no_llm_client.post(
                "/api/v1/runs",
                files={"input_file": ("toy.py", b"x=1", "text/plain")},
                data={"run_id": "no-llm", "preset": "smoke"},
            )
            assert no_llm.status_code == 400
            pi_missing = no_llm_client.post(
                "/api/v1/runs",
                files={"input_file": ("toy.py", b"x=1", "text/plain")},
                data={
                    "run_id": "no-llm-pi",
                    "preset": "smoke",
                    "use_pi_ds_flash": "true",
                },
            )
            assert pi_missing.status_code == 400
        assert not runs_root.joinpath("no-llm").exists()
        assert not (tmp_path / ".web_staging").exists()

        # Valid submission with traversal filename sanitized to basename.
        valid_response = client.post(
            "/api/v1/runs",
            files={
                "input_file": ("../../evil.py", b"x=1\n", "text/plain"),
                "kat_file": (
                    "kat.json",
                    json.dumps(
                        [
                            {
                                "plaintext_hex": "0000",
                                "key_hex": "0000",
                                "ciphertext_hex": "0000",
                                "rounds": 4,
                            }
                        ]
                    ).encode("utf-8"),
                    "application/json",
                ),
            },
            data={
                "run_id": "stage-claim",
                "preset": "smoke",
                "rounds": "3",
                "input_diff": "8000",
                "auto_approve": "true",
            },
        )
        assert valid_response.status_code == 202
        body: dict[str, Any] = valid_response.json()
        assert body["ok"] is True
        assert body["run_id"] == "stage-claim"
        assert body["kind"] == "analyze"
        assert isinstance(body["pid"], int) and body["pid"] > 0
        assert captured, "factory should be called"
        call = captured[-1]
        staged_input = Path(str(call["input_path"]))
        staging_root = (tmp_path / ".web_staging").resolve()
        assert staged_input.name == "evil.py"
        assert staged_input.parent.name == "input"
        assert staged_input.parent.parent.parent == staging_root
        assert runs_root.resolve() not in staged_input.resolve().parents
        argv = [str(item) for item in call["argv"]]
        assert "--root" in argv and "--run-id" in argv
        assert call["kind"] == "analyze"
        assert call["rounds"] == 3
        assert call["input_diff"] == "8000"
        assert call["auto_approve"] is True
        assert "--rounds" in argv and "3" in argv
        assert "--input-diff" in argv and "8000" in argv
        assert "--auto-approve" in argv
        assert call["kat_path"] is not None
        assert Path(str(call["kat_path"])).parent.name == "kat"
        assert Path(str(call["budget_path"])).name == "budget.json"

        manager: JobManager = app.state.job_manager
        run_dir = runs_root / "stage-claim"
        _wait_until(
            lambda: manager.active_job() is None
            and (run_dir / "attempts" / "001" / "budget.json").is_file()
        )
        assert (run_dir / "manifest.json").is_file()
        assert json.loads(
            (run_dir / "attempts" / "001" / "budget.json").read_text(encoding="utf-8")
        ) == {"claimed": True}
        assert not (run_dir / ".web_staging").exists()
        assert not staging_root.exists() or list(staging_root.iterdir()) == []
        detail = client.get("/api/v1/runs/stage-claim")
        assert detail.status_code == 200
        assert detail.json()["manifest_valid"] is True


def test_launch_failure_cleans_staging_and_releases_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    staging_root = tmp_path / "staging"
    calls = {"count": 0}

    def factory(**kwargs: Any) -> list[str]:
        calls["count"] += 1
        if calls["count"] == 1:
            return [str(tmp_path / "definitely-missing-binary-xyz")]
        return [sys.executable, "-B", "-c", "pass", str(kwargs["run_id"])]

    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        staging_dir=staging_root,
        pi_models_path=tmp_path / "missing-models.json",
        runner_cmd_factory=factory,
    )
    with TestClient(app) as client:
        failed = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"run_id": "launch-fail", "preset": "smoke"},
        )
        assert failed.status_code == 500
        assert failed.json()["detail"]
        if staging_root.exists():
            assert list(staging_root.iterdir()) == []
        assert not (runs_root / ".active_job.json").exists()
        manager: JobManager = app.state.job_manager
        assert manager.active_job() is None

        ok = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"run_id": "launch-ok", "preset": "smoke"},
        )
        assert ok.status_code == 202
        _wait_until(lambda: manager.active_job() is None)


# ----------------------------------------------------------------------
# Single active job lock, stale PID recovery, external live PID
# ----------------------------------------------------------------------
def test_active_job_lock_conflict_release_and_stale_pid_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    staging_root = tmp_path / "staging"
    sleep_script = "import time\ntime.sleep(0.8)\n"
    captured: list[dict[str, Any]] = []
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        staging_dir=staging_root,
        pi_models_path=tmp_path / "missing-models.json",
        runner_cmd_factory=_factory_from_script(captured, sleep_script),
    )
    manager: JobManager = app.state.job_manager
    with TestClient(app) as client:
        first = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"run_id": "lock-first", "preset": "smoke"},
        )
        assert first.status_code == 202
        lock_path = runs_root / ".active_job.json"
        assert lock_path.is_file()
        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
        assert lock_data["run_id"] == "lock-first"
        assert lock_data["kind"] == "analyze"
        assert isinstance(lock_data["pid"], int)
        assert isinstance(lock_data["started_at"], str)

        second = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=2", "text/plain")},
            data={"run_id": "lock-second", "preset": "smoke"},
        )
        assert second.status_code == 409
        assert not (runs_root / "lock-second").exists()
        staging_names = [p.name for p in staging_root.iterdir()]
        assert not any(name.startswith("lock-second-") for name in staging_names)

        _wait_until(lambda: manager.active_job() is None)
        assert not lock_path.exists()

        third = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=3", "text/plain")},
            data={"run_id": "lock-third", "preset": "smoke"},
        )
        assert third.status_code == 202
        _wait_until(lambda: manager.active_job() is None)
        assert not lock_path.exists()

        # Dead PID lock is cleaned automatically on query/submission.
        dead_process = subprocess.Popen([sys.executable, "-c", "pass"])
        dead_pid = dead_process.pid
        dead_process.wait(timeout=5)
        lock_path.write_text(
            json.dumps(
                {
                    "pid": dead_pid,
                    "run_id": "ghost",
                    "started_at": "2026-01-01T00:00:00+00:00",
                    "kind": "analyze",
                }
            ),
            encoding="utf-8",
        )
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["active_run_id"] is None
        assert not lock_path.exists()

        # Lock file pointing at another live process still blocks submission.
        live_process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(1.5)"]
        )
        try:
            lock_path.write_text(
                json.dumps(
                    {
                        "pid": live_process.pid,
                        "run_id": "external-live",
                        "started_at": "2026-01-01T00:00:00+00:00",
                        "kind": "analyze",
                    }
                ),
                encoding="utf-8",
            )
            blocked = client.post(
                "/api/v1/runs",
                files={"input_file": ("toy.py", b"x=4", "text/plain")},
                data={"run_id": "lock-blocked", "preset": "smoke"},
            )
            assert blocked.status_code == 409
            assert lock_path.is_file()
        finally:
            live_process.terminate()
            live_process.wait(timeout=5)

        recovered = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=5", "text/plain")},
            data={"run_id": "lock-recovered", "preset": "smoke"},
        )
        assert recovered.status_code == 202
        _wait_until(lambda: manager.active_job() is None)


# ----------------------------------------------------------------------
# Secret injection into child env and stderr redaction
# ----------------------------------------------------------------------
def test_pi_ds_flash_env_injection_and_stderr_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    secret = "sk-pi-secret-abcdef0123456789"
    pi_path = tmp_path / "models.json"
    pi_path.write_text(
        json.dumps(
            {
                "providers": {
                    "subopenai": {
                        "apiKey": secret,
                        "baseUrl": "https://pi.invalid/v1",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    env_dump = tmp_path / "child_env.json"
    dump_script = (
        "import json, os, sys\n"
        "keys = ['CIPHER_AGENT_API_KEY', 'CIPHER_AGENT_BASE_URL', "
        "'CIPHER_AGENT_MODEL', 'CIPHER_AGENT_TIMEOUT_SEC', 'PYTHONPATH', "
        "'PYTHONDONTWRITEBYTECODE']\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as handle:\n"
        "    json.dump({key: os.environ.get(key) for key in keys}, handle)\n"
    )
    captured: list[dict[str, Any]] = []

    def _dump_factory(**kwargs: Any) -> list[str]:
        captured.append(kwargs)
        return [sys.executable, "-B", "-c", dump_script, str(env_dump)]

    app = create_app(
        tmp_path / "runs",
        configs_dir=CONFIGS_DIR,
        pi_models_path=pi_path,
        runner_cmd_factory=_dump_factory,
    )
    manager: JobManager = app.state.job_manager
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={
                "run_id": "env-inject",
                "preset": "smoke",
                "use_pi_ds_flash": "true",
            },
        )
        assert response.status_code == 202
        assert secret not in response.text
        assert os.environ.get("CIPHER_AGENT_API_KEY") is None
        _wait_until(
            lambda: manager.active_job() is None and env_dump.is_file()
        )
        child_env: dict[str, str] = json.loads(env_dump.read_text(encoding="utf-8"))
        assert child_env["CIPHER_AGENT_API_KEY"] == secret
        assert child_env["CIPHER_AGENT_BASE_URL"] == "https://pi.invalid/v1"
        assert child_env["CIPHER_AGENT_MODEL"] == "deepseek-flash"
        assert child_env["CIPHER_AGENT_TIMEOUT_SEC"] == "300"
        assert child_env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert str(SRC_ROOT) in child_env["PYTHONPATH"]

        stderr_script = (
            "import os, sys\n"
            "secret = os.environ.get('CIPHER_AGENT_API_KEY', '')\n"
            "sys.stderr.write('fatal secret=' + secret + '\\n')\n"
            "sys.exit(2)\n"
        )
        app2 = create_app(
            tmp_path / "runs2",
            configs_dir=CONFIGS_DIR,
            pi_models_path=pi_path,
            runner_cmd_factory=_factory_from_script([], stderr_script),
        )
        with TestClient(app2) as client2:
            response2 = client2.post(
                "/api/v1/runs",
                files={"input_file": ("toy.py", b"x=1", "text/plain")},
                data={
                    "run_id": "stderr-redact",
                    "preset": "smoke",
                    "use_pi_ds_flash": "true",
                },
            )
            assert response2.status_code == 202
            assert secret not in response2.text
            manager2: JobManager = app2.state.job_manager
            _wait_until(
                lambda: manager2.active_job() is None
                and manager2.last_redacted_output("stderr-redact") is not None
            )
            output = manager2.last_redacted_output("stderr-redact")
            assert output is not None
            assert secret not in output
            assert "[REDACTED]" in output
            for path, expected_status in (
                ("/api/v1/health", 200),
                ("/api/v1/runs", 200),
                ("/api/v1/runs/stderr-redact", 404),
                ("/api/v1/runs/stderr-redact/stream?once=true", 404),
            ):
                check = client2.get(path)
                assert check.status_code == expected_status
                assert secret not in check.text

    # Invalid Pi configs map to HTTP 400 without leaking secrets.
    empty_pi = tmp_path / "empty-models.json"
    empty_pi.write_text(json.dumps({"providers": {}}), encoding="utf-8")
    no_key_pi = tmp_path / "no-key-models.json"
    no_key_pi.write_text(
        json.dumps({"providers": {"subopenai": {"baseUrl": "https://x.invalid"}}}),
        encoding="utf-8",
    )
    for pi_file, run_id in (
        (tmp_path / "missing.json", "pi-missing"),
        (empty_pi, "pi-provider"),
        (no_key_pi, "pi-key"),
    ):
        bad_app = create_app(
            tmp_path / "runs3",
            configs_dir=CONFIGS_DIR,
            pi_models_path=pi_file,
            runner_cmd_factory=factory_noop,
        )
        with TestClient(bad_app) as bad_client:
            bad = bad_client.post(
                "/api/v1/runs",
                files={"input_file": ("toy.py", b"x=1", "text/plain")},
                data={
                    "run_id": run_id,
                    "preset": "smoke",
                    "use_pi_ds_flash": "true",
                },
            )
            assert bad.status_code == 400


def factory_noop(**kwargs: Any) -> list[str]:
    return [sys.executable, "-B", "-c", "pass"]


# ----------------------------------------------------------------------
# Resume action mapping
# ----------------------------------------------------------------------
def test_resume_action_command_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    _write_saved_run(runs_root, "resume-run")
    captured: list[dict[str, Any]] = []
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
        runner_cmd_factory=_factory_from_script(captured, "pass\n"),
    )
    manager: JobManager = app.state.job_manager
    expected_flags: dict[str, tuple[str, ...]] = {
        "approve": ("--approve",),
        "approve_all": ("--approve-all",),
        "reject": (),
    }
    with TestClient(app) as client:
        for action, flags in expected_flags.items():
            response = client.post(
                "/api/v1/runs/resume-run/resume", json={"action": action}
            )
            assert response.status_code == 202
            body: dict[str, Any] = response.json()
            assert body["ok"] is True
            assert body["action"] == action
            assert body["kind"] == "resume"
            assert isinstance(body["pid"], int)
            call = captured[-1]
            argv = [str(item) for item in call["argv"]]
            assert call["kind"] == "resume"
            assert call["action"] == action
            assert argv[1:5] == ["-B", "-m", "cipher_agent", "resume"]
            assert "--root" in argv and str(runs_root.resolve()) in argv
            assert "--run-id" in argv and "resume-run" in argv
            for flag in ("--approve", "--approve-all"):
                if flag in flags:
                    assert flag in argv
                else:
                    assert flag not in argv
            _wait_until(lambda: manager.active_job() is None)

        invalid_action = client.post(
            "/api/v1/runs/resume-run/resume", json={"action": "explode"}
        )
        assert invalid_action.status_code in {400, 422}
        unknown_field = client.post(
            "/api/v1/runs/resume-run/resume",
            json={"action": "approve", "extra": 1},
        )
        assert unknown_field.status_code in {400, 422}
        missing_run = client.post(
            "/api/v1/runs/missing-run/resume", json={"action": "approve"}
        )
        assert missing_run.status_code == 404
        invalid_run_id = client.post(
            "/api/v1/runs/bad%20id/resume", json={"action": "approve"}
        )
        assert invalid_run_id.status_code == 400

        # Missing LLM env without factory -> 400 when a gate is pending.
        no_llm_gate_dir = _write_saved_run(runs_root, "resume-no-llm")
        _build_interrupt_checkpoint_db(
            no_llm_gate_dir / "checkpoints.sqlite", "resume-no-llm"
        )
        no_llm_app = create_app(
            runs_root,
            configs_dir=CONFIGS_DIR,
            pi_models_path=tmp_path / "missing-models.json",
        )
        with TestClient(no_llm_app) as no_llm_client:
            no_llm = no_llm_client.post(
                "/api/v1/runs/resume-no-llm/resume", json={"action": "approve"}
            )
            assert no_llm.status_code == 400

    argv_direct = build_resume_argv(
        root=runs_root,
        run_id="resume-run",
        action="reject",
        python_executable="python-x",
    )
    assert argv_direct[:4] == ["python-x", "-B", "-m", "cipher_agent"]
    assert "--approve" not in argv_direct and "--approve-all" not in argv_direct


# ----------------------------------------------------------------------
# Report re-render endpoint
# ----------------------------------------------------------------------
def test_report_endpoint_rerenders_readonly_without_touching_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    run_dir = _write_saved_run(runs_root, "report-run")
    before = {
        path.relative_to(run_dir).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in run_dir.rglob("*.json")
        if path.is_file()
    }
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/runs/report-run/report")
        assert response.status_code == 200
        body: dict[str, Any] = response.json()
        assert body["ok"] is True
        assert body["report"]["html_path"].endswith("report.html")
        assert "report/report.html" in [p.replace("\\", "/") for p in body["report_files"]]
        detail_report_files = client.get("/api/v1/runs/report-run").json()["report_files"]
        normalized_files = [p.replace("\\", "/") for p in detail_report_files]
        assert "report/report.html" in normalized_files
        html_path = Path(body["report"]["html_path"])
        assert html_path.is_file()
        assert "Cipher Agent Evidence-Bound Report" in html_path.read_text(encoding="utf-8")
        assert client.post("/api/v1/runs/missing/report").status_code == 404
    after = {
        path.relative_to(run_dir).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in run_dir.rglob("*.json")
        if path.is_file()
    }
    assert after == before


# ----------------------------------------------------------------------
# SSE streaming
# ----------------------------------------------------------------------
def test_sse_stream_once_terminal_interrupt_and_realtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    _write_saved_run(runs_root, "sse-terminal")
    store = RunStore.open_existing(runs_root, "sse-terminal")
    store.append_event({"event": "input_ingested", "node": "ingest_input"})
    store.append_event(
        {"event": "report_rendered", "node": "render_charts_and_report", "status": "SUCCEEDED"}
    )
    gate_dir = _write_saved_run(runs_root, "sse-gate")
    _build_interrupt_checkpoint_db(gate_dir / "checkpoints.sqlite", "sse-gate")
    live_dir = _write_saved_run(runs_root, "sse-live", include_innovation=False)
    events_path = live_dir / "state_trace.jsonl"
    events_path.write_text(
        json.dumps({"event": "first", "node": "ingest_input"}) + "\n",
        encoding="utf-8",
    )

    secret = "sk-sse-secret-zaqwsxcde12345"
    pi_path = tmp_path / "models.json"
    pi_path.write_text(
        json.dumps(
            {
                "providers": {
                    "subopenai": {
                        "apiKey": secret,
                        "baseUrl": "https://pi.invalid/v1",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    # Inject secret into a trace line to verify SSE redaction.
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"event": "leak_probe", "note": secret}) + "\n"
        )

    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=pi_path,
    )
    with TestClient(app) as client:
        response = client.get("/api/v1/runs/sse-terminal/stream?once=true")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        text = response.text
        assert "event: status" in text
        assert "event: event" in text
        assert "event: heartbeat" in text
        assert '"status":"SUCCEEDED"' in text
        assert '"event":"input_ingested"' in text
        assert secret not in text

        events_response = client.get("/api/v1/runs/sse-terminal/events")
        assert events_response.status_code == 200
        assert any(item["event"] == "input_ingested" for item in events_response.json())
        live_events_response = client.get("/api/v1/runs/sse-live/events")
        assert live_events_response.status_code == 200
        assert secret not in live_events_response.text
        assert "[REDACTED]" in live_events_response.text

        terminal_stream = client.get("/api/v1/runs/sse-terminal/stream?timeout=1.0")
        assert terminal_stream.status_code == 200
        assert '"status":"SUCCEEDED"' in terminal_stream.text

        gate_stream = client.get("/api/v1/runs/sse-gate/stream?timeout=1.0")
        assert gate_stream.status_code == 200
        assert '"status":"INTERRUPTED"' in gate_stream.text
        assert '"gate":"approval_extraction"' in gate_stream.text

        def _append_later() -> None:
            time.sleep(0.15)
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"event": "second", "node": "extract_and_verify"}) + "\n"
                )

        timer = threading.Timer(0.05, _append_later)
        timer.start()
        try:
            live_stream = client.get(
                "/api/v1/runs/sse-live/stream?timeout=0.8&once=false"
            )
        finally:
            timer.join(timeout=2.0)
        assert live_stream.status_code == 200
        assert '"event":"first"' in live_stream.text
        assert '"event":"second"' in live_stream.text
        assert "event: heartbeat" in live_stream.text
        assert secret not in live_stream.text
        assert "[REDACTED]" in live_stream.text

        assert client.get("/api/v1/runs/missing/stream").status_code == 404


# ----------------------------------------------------------------------
# CLI web subcommand and import hygiene
# ----------------------------------------------------------------------
def test_cli_web_rejects_non_local_host_without_importing_web_stack(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    script = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "from cipher_agent.cli import main\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = main(['web', '--root', sys.argv[1], '--host', '0.0.0.0'])\n"
        "payload = json.loads(buf.getvalue())\n"
        "blocked = {'torch', 'fastapi', 'uvicorn'}\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in blocked)\n"
        "print(json.dumps({'rc': rc, 'payload': payload, 'bad': bad}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path / "runs")],
        cwd=work,
        env=_cli_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    info: dict[str, Any] = json.loads(proc.stdout)
    assert info["rc"] == 1
    assert info["payload"]["ok"] is False
    assert "allow-non-local" in info["payload"]["error"]
    assert info["bad"] == []


def test_cli_check_imports_neither_torch_nor_fastapi_uvicorn(
    tmp_path: Path,
) -> None:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    input_file = fixtures / "toy_cipher.txt"
    input_file.write_text("TOY cipher input\n", encoding="utf-8")
    budget_file = fixtures / "budget.json"
    budget_file.write_text(
        BudgetPolicy(execution_mode="demo_fast", device="cpu").model_dump_json(indent=2),
        encoding="utf-8",
    )
    script = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "from cipher_agent.cli import main\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = main(['check', '--input', sys.argv[1], '--budget', sys.argv[2]])\n"
        "payload = json.loads(buf.getvalue())\n"
        "blocked = {'torch', 'fastapi', 'uvicorn'}\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in blocked)\n"
        "print(json.dumps({'rc': rc, 'payload': payload, 'bad': bad}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(input_file), str(budget_file)],
        cwd=work,
        env=_cli_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    info: dict[str, Any] = json.loads(proc.stdout)
    assert info["rc"] == 0
    assert info["payload"]["ok"] is True
    assert info["bad"] == []


def test_cli_web_loopback_invokes_lazy_uvicorn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    run_calls: list[tuple[Any, str, int]] = []
    fake_uvicorn = types.ModuleType("uvicorn")

    def _fake_run(app: Any, host: str, port: int) -> None:
        run_calls.append((app, host, port))

    setattr(fake_uvicorn, "run", _fake_run)
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    import cipher_agent.web.app as web_app_module

    monkeypatch.setattr(
        web_app_module, "create_app", lambda root: ("fake-app", str(root))
    )
    rc = cli_main(
        ["web", "--root", str(tmp_path / "runs"), "--port", "9999"]
    )
    assert rc == 0
    assert run_calls and run_calls[0][1] == "127.0.0.1"
    assert run_calls[0][2] == 9999

    rc_allowed = cli_main(
        [
            "web",
            "--root",
            str(tmp_path / "runs"),
            "--host",
            "0.0.0.0",
            "--port",
            "9998",
            "--allow-non-local",
        ]
    )
    assert rc_allowed == 0
    assert len(run_calls) == 2
    assert run_calls[1][1] == "0.0.0.0"
    assert run_calls[1][2] == 9998


def test_spa_static_fallback_does_not_intercept_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    static_dir = tmp_path / "static"
    assets_dir = static_dir / "assets"
    assets_dir.mkdir(parents=True)
    (static_dir / "index.html").write_text("<html>spa-index</html>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('spa');", encoding="utf-8")
    app = create_app(
        tmp_path / "runs",
        static_dir=static_dir,
        pi_models_path=tmp_path / "missing-models.json",
    )
    with TestClient(app) as client:
        root_response = client.get("/")
        assert root_response.status_code == 200
        assert "spa-index" in root_response.text

        spa_route = client.get("/runs/some-run/results")
        assert spa_route.status_code == 200
        assert "spa-index" in spa_route.text

        asset = client.get("/assets/app.js")
        assert asset.status_code == 200
        assert "console.log" in asset.text

        api_missing = client.get("/api/v1/unknown-endpoint")
        assert api_missing.status_code == 404
        assert "spa-index" not in api_missing.text

        traversal = client.get("/..%2Foutside.txt")
        assert traversal.status_code in {200, 404}
        assert "spa-index" in traversal.text or traversal.status_code == 404


def test_lifespan_shutdown_terminates_managed_child_and_releases_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    captured: list[dict[str, Any]] = []
    staging_root = tmp_path / "shutdown-staging"
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        staging_dir=staging_root,
        pi_models_path=tmp_path / "missing-models.json",
        runner_cmd_factory=_factory_from_script(
            captured, "import time\ntime.sleep(5)\n"
        ),
    )
    manager: JobManager = app.state.job_manager
    lock_path = runs_root / ".active_job.json"
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"run_id": "shutdown-run", "preset": "smoke"},
        )
        assert response.status_code == 202
        child_pid = int(response.json()["pid"])
        assert lock_path.is_file()
        try:
            os.kill(child_pid, 0)
            alive_before = True
        except ProcessLookupError:
            alive_before = False
        assert alive_before is True
    _wait_until(lambda: manager.active_job() is None)
    assert not lock_path.exists()
    assert not staging_root.exists() or list(staging_root.iterdir()) == []
    try:
        os.kill(child_pid, 0)
        alive_after = True
    except ProcessLookupError:
        alive_after = False
    assert alive_after is False


# ----------------------------------------------------------------------
# Regression tests for code-review findings (Important #1-#5, Minor #6/#9)
# ----------------------------------------------------------------------
def test_resume_pi_only_fallback_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    pi_secret = "sk-pi-resume-secret-1122334455"
    pi_path = tmp_path / "models.json"
    pi_path.write_text(
        json.dumps(
            {
                "providers": {
                    "subopenai": {
                        "apiKey": pi_secret,
                        "baseUrl": "https://pi-resume.invalid/v1",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    runs_root = tmp_path / "runs"
    gate_dir = _write_saved_run(runs_root, "pi-resume")
    _build_interrupt_checkpoint_db(gate_dir / "checkpoints.sqlite", "pi-resume")

    dump_paths = [tmp_path / "env_pi.json", tmp_path / "env_var.json"]
    counter = {"index": 0}
    captured: list[dict[str, Any]] = []
    dump_script = (
        "import json, os, sys\n"
        "keys = ['CIPHER_AGENT_API_KEY', 'CIPHER_AGENT_BASE_URL', "
        "'CIPHER_AGENT_MODEL', 'CIPHER_AGENT_TIMEOUT_SEC']\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as handle:\n"
        "    json.dump({key: os.environ.get(key) for key in keys}, handle)\n"
    )

    def factory(**kwargs: Any) -> list[str]:
        captured.append(kwargs)
        out_path = dump_paths[min(counter["index"], len(dump_paths) - 1)]
        counter["index"] += 1
        return [sys.executable, "-B", "-c", dump_script, str(out_path)]

    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=pi_path,
        runner_cmd_factory=factory,
    )
    manager: JobManager = app.state.job_manager
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/runs/pi-resume/resume", json={"action": "approve"}
        )
        assert response.status_code == 202
        assert pi_secret not in response.text
        assert captured[-1]["use_pi_ds_flash"] is True
        _wait_until(
            lambda: manager.active_job() is None and dump_paths[0].is_file()
        )
        pi_env: dict[str, str] = json.loads(dump_paths[0].read_text(encoding="utf-8"))
        assert pi_env["CIPHER_AGENT_API_KEY"] == pi_secret
        assert pi_env["CIPHER_AGENT_BASE_URL"] == "https://pi-resume.invalid/v1"
        assert pi_env["CIPHER_AGENT_MODEL"] == "deepseek-flash"
        assert pi_env["CIPHER_AGENT_TIMEOUT_SEC"] == "300"

        env_secret = "sk-env-resume-secret-66778899"
        monkeypatch.setenv("CIPHER_AGENT_API_KEY", env_secret)
        monkeypatch.setenv("CIPHER_AGENT_BASE_URL", "https://env-resume.invalid/v1")
        monkeypatch.setenv("CIPHER_AGENT_MODEL", "env-resume-model")
        response2 = client.post(
            "/api/v1/runs/pi-resume/resume", json={"action": "approve_all"}
        )
        assert response2.status_code == 202
        assert env_secret not in response2.text
        assert pi_secret not in response2.text
        assert captured[-1]["use_pi_ds_flash"] is False
        _wait_until(
            lambda: manager.active_job() is None and dump_paths[1].is_file()
        )
        env_var_env: dict[str, str] = json.loads(
            dump_paths[1].read_text(encoding="utf-8")
        )
        assert env_var_env["CIPHER_AGENT_API_KEY"] == env_secret
        assert env_var_env["CIPHER_AGENT_BASE_URL"] == "https://env-resume.invalid/v1"
        assert env_var_env["CIPHER_AGENT_MODEL"] == "env-resume-model"
        assert env_var_env["CIPHER_AGENT_TIMEOUT_SEC"] != "300"


def test_staging_cleanup_on_exit_shutdown_and_orphan_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    staging_root = tmp_path / "staging"
    staging_root.mkdir()
    orphan = staging_root / "orphan-run-aaaa1111"
    orphan.mkdir()
    (orphan / "input").write_text("orphan", encoding="utf-8")
    live = staging_root / "live-run-bbbb2222"
    live.mkdir()
    (live / "input").write_text("live", encoding="utf-8")
    live_process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(5)"]
    )
    try:
        (runs_root / ".active_job.json").write_text(
            json.dumps(
                {
                    "pid": live_process.pid,
                    "run_id": "live-run",
                    "started_at": "2026-01-01T00:00:00+00:00",
                    "kind": "analyze",
                }
            ),
            encoding="utf-8",
        )
        _ = JobManager(
            runs_root,
            staging_dir=staging_root,
            pi_models_path=tmp_path / "missing-models.json",
        )
        assert not orphan.exists()
        assert live.is_dir()
    finally:
        live_process.terminate()
        live_process.wait(timeout=5)
        (runs_root / ".active_job.json").unlink(missing_ok=True)

    # Stale orphan dirs with no live lock are removed at manager startup.
    staging_dead = tmp_path / "staging-dead"
    staging_dead.mkdir()
    dead_dir = staging_dead / "ghost-run-cccc3333"
    dead_dir.mkdir()
    (runs_root / ".active_job.json").write_text(
        json.dumps(
            {
                "pid": 99999999,
                "run_id": "ghost-run",
                "started_at": "2026-01-01T00:00:00+00:00",
                "kind": "analyze",
            }
        ),
        encoding="utf-8",
    )
    _ = JobManager(
        runs_root,
        staging_dir=staging_dead,
        pi_models_path=tmp_path / "missing-models.json",
    )
    assert not dead_dir.exists()
    assert not (runs_root / ".active_job.json").exists()

    # Normal process exit cleans its staging directory.
    runs_clean = tmp_path / "runs-clean"
    staging_clean = tmp_path / "staging-clean"
    app_clean = create_app(
        runs_clean,
        configs_dir=CONFIGS_DIR,
        staging_dir=staging_clean,
        pi_models_path=tmp_path / "missing-models.json",
        runner_cmd_factory=_factory_from_script([], "import time\ntime.sleep(0.1)\n"),
    )
    manager_clean: JobManager = app_clean.state.job_manager
    with TestClient(app_clean) as client_clean:
        response = client_clean.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"run_id": "clean-exit", "preset": "smoke"},
        )
        assert response.status_code == 202
        assert staging_clean.is_dir() and list(staging_clean.iterdir())
        _wait_until(lambda: manager_clean.active_job() is None)
        assert not staging_clean.exists() or list(staging_clean.iterdir()) == []

    # Shutdown cleans any staging directory of the terminated managed child.
    runs_shutdown = tmp_path / "runs-shutdown"
    staging_shutdown = tmp_path / "staging-shutdown"
    app_shutdown = create_app(
        runs_shutdown,
        configs_dir=CONFIGS_DIR,
        staging_dir=staging_shutdown,
        pi_models_path=tmp_path / "missing-models.json",
        runner_cmd_factory=_factory_from_script([], "import time\ntime.sleep(5)\n"),
    )
    manager_shutdown: JobManager = app_shutdown.state.job_manager
    with TestClient(app_shutdown) as client_shutdown:
        response = client_shutdown.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"run_id": "shutdown-clean", "preset": "smoke"},
        )
        assert response.status_code == 202
        assert staging_shutdown.is_dir() and list(staging_shutdown.iterdir())
    _wait_until(lambda: manager_shutdown.active_job() is None)
    assert not staging_shutdown.exists() or list(staging_shutdown.iterdir()) == []


def test_get_runs_marks_active_run_as_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    script = (
        "import sys, time\n"
        "from cipher_agent.storage.run_store import RunStore\n"
        "store = RunStore.claim(sys.argv[1], sys.argv[2])\n"
        "store.start_attempt()\n"
        "time.sleep(1.0)\n"
    )

    def factory(**kwargs: Any) -> list[str]:
        return [
            sys.executable,
            "-B",
            "-c",
            script,
            str(kwargs["root"]),
            str(kwargs["run_id"]),
        ]

    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
        runner_cmd_factory=factory,
    )
    manager: JobManager = app.state.job_manager
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"run_id": "active-status", "preset": "smoke"},
        )
        assert response.status_code == 202
        _wait_until(lambda: (runs_root / "active-status" / "manifest.json").is_file())
        summaries = client.get("/api/v1/runs").json()
        active_summary = next(
            item for item in summaries if item["run_id"] == "active-status"
        )
        assert active_summary["status"] == "RUNNING"
        detail = client.get("/api/v1/runs/active-status")
        assert detail.status_code == 200
        assert detail.json()["status"] == "RUNNING"
        assert detail.json()["active_process"] is True
        _wait_until(lambda: manager.active_job() is None)


def test_kat_file_named_budget_json_does_not_overwrite_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    kat_payload = json.dumps(
        [
            {
                "plaintext_hex": "0000",
                "key_hex": "0000",
                "ciphertext_hex": "0000",
                "rounds": 4,
            }
        ]
    ).encode("utf-8")
    captured: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> list[str]:
        entry = dict(kwargs)
        entry["_budget_text"] = Path(str(kwargs["budget_path"])).read_text(
            encoding="utf-8"
        )
        entry["_kat_bytes"] = Path(str(kwargs["kat_path"])).read_bytes()
        entry["_input_bytes"] = Path(str(kwargs["input_path"])).read_bytes()
        captured.append(entry)
        return [sys.executable, "-B", "-c", "pass"]

    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-models.json",
        runner_cmd_factory=factory,
    )
    manager: JobManager = app.state.job_manager
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/runs",
            files={
                "input_file": ("toy.py", b"input-bytes", "text/plain"),
                "kat_file": ("budget.json", kat_payload, "application/json"),
            },
            data={"run_id": "kat-budget", "preset": "smoke"},
        )
        assert response.status_code == 202
        _wait_until(lambda: manager.active_job() is None)
    assert captured, "factory should capture staged files"
    call = captured[0]
    budget_path = Path(str(call["budget_path"]))
    kat_path = Path(str(call["kat_path"]))
    input_path = Path(str(call["input_path"]))
    assert budget_path.name == "budget.json"
    assert budget_path.parent.name.startswith("kat-budget-")
    assert kat_path.name == "budget.json"
    assert kat_path.parent.name == "kat"
    assert kat_path.parent.parent == budget_path.parent
    assert input_path.parent.name == "input"
    assert input_path.parent.parent == budget_path.parent
    budget_policy = BudgetPolicy.model_validate_json(str(call["_budget_text"]))
    assert budget_policy.execution_mode == "demo_fast"
    assert json.loads(str(call["_budget_text"])) == budget_policy.model_dump(mode="json")
    assert call["_kat_bytes"] == kat_payload
    assert call["_input_bytes"] == b"input-bytes"
    staging_root = (tmp_path / ".web_staging").resolve()
    assert not staging_root.exists() or list(staging_root.iterdir()) == []


def test_check_auth_mode_consistency_and_health_env_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    pi_secret = "sk-check-pi-secret-abcdef123456"
    pi_path = tmp_path / "models.json"
    pi_path.write_text(
        json.dumps(
            {
                "providers": {
                    "subopenai": {
                        "apiKey": pi_secret,
                        "baseUrl": "https://pi-check.invalid/v1",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    runs_root = tmp_path / "runs"
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=pi_path,
    )
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert pi_secret not in health.text
        health_payload: dict[str, Any] = health.json()
        assert health_payload["env_llm_configured"] is False
        assert health_payload["pi_ds_flash_configured"] is True
        assert health_payload["llm_configured"] is True

        default_check = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"preset": "smoke"},
        )
        assert default_check.status_code == 200
        assert default_check.json()["llm_configured"] is False
        assert default_check.json()["llm_model"] == "deepseek-chat"

        pi_check = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"preset": "smoke", "use_pi_ds_flash": "true"},
        )
        assert pi_check.status_code == 200
        assert pi_secret not in pi_check.text
        assert pi_check.json()["llm_configured"] is True
        assert pi_check.json()["llm_model"] == "deepseek-flash"

        monkeypatch.setenv("CIPHER_AGENT_API_KEY", "sk-env-check-secret-123456")
        monkeypatch.setenv("CIPHER_AGENT_MODEL", "env-check-model")
        env_health = client.get("/api/v1/health")
        assert env_health.status_code == 200
        assert env_health.json()["env_llm_configured"] is True
        assert "sk-env-check-secret-123456" not in env_health.text
        env_check = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"preset": "smoke"},
        )
        assert env_check.status_code == 200
        assert env_check.json()["llm_configured"] is True
        assert env_check.json()["llm_model"] == "env-check-model"

    _clear_llm_env(monkeypatch)
    missing_app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-pi.json",
    )
    with TestClient(missing_app) as missing_client:
        missing_pi_check = missing_client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1", "text/plain")},
            data={"preset": "smoke", "use_pi_ds_flash": "true"},
        )
        assert missing_pi_check.status_code == 200
        assert missing_pi_check.json()["llm_configured"] is False
        assert missing_pi_check.json()["llm_model"] == "deepseek-flash"


def test_post_resume_without_pending_interrupt_returns_409_and_cli_creates_no_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("CIPHER_AGENT_API_KEY", "sk-env-resume-guard")
    runs_root = tmp_path / "runs"
    _write_saved_run(runs_root, "no-gate-run")
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-pi.json",
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/runs/no-gate-run/resume", json={"action": "approve"}
        )
        assert response.status_code == 409
        assert "no pending approval interrupt" in response.json()["detail"]
        attempts_dir = runs_root / "no-gate-run" / "attempts"
        assert sorted(p.name for p in attempts_dir.iterdir()) == ["001"]

    # CLI resume without interrupts must not create an empty attempts/002.
    cli_root = tmp_path / "cli-runs"
    run_id = "cli-no-interrupt"
    store = RunStore.claim(cli_root, run_id)
    store.start_attempt()
    store.write_json_atomic("budget.json", BudgetPolicy().model_dump(mode="json"))
    builder: StateGraph[_ResumeState] = StateGraph(_ResumeState)
    builder.add_node("noop", _noop_resume_node)
    builder.add_edge(START, "noop")
    builder.add_edge("noop", END)
    with SqliteSaver.from_conn_string(str(store.run_dir / "checkpoints.sqlite")) as saver:
        saver.setup()
        graph = builder.compile(checkpointer=saver)
        graph.invoke(
            {"status": "SUCCEEDED", "llm_call_count": 0},
            {"configurable": {"thread_id": run_id}},
        )
    rc = cli_main(["resume", "--root", str(cli_root), "--run-id", run_id])
    captured_out = capsys.readouterr()
    summary: dict[str, Any] = json.loads(captured_out.out)
    assert rc == 0
    assert summary["ok"] is True
    assert summary["interrupted"] is False
    assert summary["status"] == "SUCCEEDED"
    attempts_dir = store.run_dir / "attempts"
    assert sorted(p.name for p in attempts_dir.iterdir()) == ["001"]
    assert not (attempts_dir / "002").exists()


def test_kat_file_vector_validation_rejects_invalid_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    runs_root = tmp_path / "runs"
    app = create_app(
        runs_root,
        configs_dir=CONFIGS_DIR,
        pi_models_path=tmp_path / "missing-pi.json",
    )
    invalid_entries: list[tuple[Any, str]] = [
        (
            [
                {
                    "plaintext_hex": "zz",
                    "key_hex": "0000",
                    "ciphertext_hex": "0000",
                    "rounds": 4,
                }
            ],
            "entry 0",
        ),
        (
            ["not-an-object"],
            "entry 0",
        ),
        (
            [
                {
                    "plaintext_hex": "0000",
                    "key_hex": "0000",
                    "ciphertext_hex": "0000",
                }
            ],
            "entry 0",
        ),
        (
            [
                {
                    "plaintext_hex": "0000",
                    "key_hex": "0000",
                    "ciphertext_hex": "0000",
                    "rounds": 4,
                },
                {
                    "plaintext_hex": "0000",
                    "key_hex": "0000",
                    "ciphertext_hex": "0000",
                    "rounds": 0,
                },
            ],
            "entry 1",
        ),
    ]
    with TestClient(app) as client:
        for index, (entries, expected_fragment) in enumerate(invalid_entries):
            response = client.post(
                "/api/v1/runs",
                files={
                    "input_file": ("toy.py", b"x=1", "text/plain"),
                    "kat_file": (
                        "kat.json",
                        json.dumps(entries).encode("utf-8"),
                        "application/json",
                    ),
                },
                data={"run_id": f"bad-kat-vector-{index}", "preset": "smoke"},
            )
            assert response.status_code == 400
            detail = str(response.json()["detail"])
            assert "kat_file" in detail
            assert expected_fragment in detail
            assert "KatVector" in detail or "JSON object" in detail
    assert not (tmp_path / ".web_staging").exists()
    assert not any(
        (runs_root / f"bad-kat-vector-{index}").exists()
        for index in range(len(invalid_entries))
    )


# ----------------------------------------------------------------------
# Direct helper checks
# ----------------------------------------------------------------------
def test_redact_secrets_and_filename_sanitization() -> None:
    assert redact_secrets("hello sk-secret world", ["sk-secret"]) == "hello [REDACTED] world"
    assert redact_secrets("abc sk-longer-token", ["sk-longer", "sk-longer-token"]) == (
        "abc [REDACTED]"
    )
    assert redact_secrets("plain", []) == "plain"
    assert sanitize_upload_filename("../../evil.py", frozenset({".py"})) == "evil.py"
    with pytest.raises(ValueError):
        sanitize_upload_filename(
            "../../evil.py", frozenset({".py"}), reject_traversal=True
        )
    with pytest.raises(ValueError):
        sanitize_upload_filename("evil.exe", frozenset({".py"}))
    with pytest.raises(ValueError):
        sanitize_upload_filename(".env", frozenset({".py"}))


def test_job_manager_direct_exceptions(tmp_path: Path) -> None:
    manager = JobManager(tmp_path / "runs", pi_models_path=tmp_path / "missing.json")
    with pytest.raises(JobConfigError):
        manager.submit_analyze(
            run_id="direct",
            input_filename="toy.py",
            input_bytes=b"x",
            budget_payload={"execution_mode": "demo_fast"},
        )
    assert manager.active_job() is None
    # Direct helper types are importable and typed for callers.
    with pytest.raises(JobConfigError):
        build_resume_argv(
            root=tmp_path / "runs",
            run_id="x",
            action="invalid",
        )
    assert JobConflictError.__name__ == "JobConflictError"


def test_pi_model_catalog_and_llm_config_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    pi_secret = "sk-pi-catalog-secret-999"
    pi_models = tmp_path / "models.json"
    pi_models.write_text(
        json.dumps(
            {
                "providers": {
                    "subopenai": {
                        "baseUrl": "https://gateway.example.invalid/v1",
                        "api": "openai-completions",
                        "apiKey": pi_secret,
                        "models": [
                            {
                                "id": "sol",
                                "name": "Sol Responses Only",
                                "api": "openai-responses",
                                "reasoning": True,
                                "contextWindow": 350000,
                                "maxTokens": 128000,
                            },
                            {
                                "id": "deepseek-flash",
                                "name": "DeepSeek Flash",
                                "reasoning": True,
                                "contextWindow": 1048576,
                                "maxTokens": 32000,
                                "thinkingLevelMap": {
                                    "off": "none",
                                    "minimal": None,
                                    "low": "low",
                                    "medium": None,
                                    "high": "high",
                                    "max": "max",
                                },
                            },
                            {
                                "id": "glm",
                                "name": "GLM",
                                "reasoning": True,
                                "contextWindow": 1048576,
                                "maxTokens": 131072,
                                "thinkingLevelMap": {
                                    "low": "low",
                                    "high": "high",
                                    "max": "max",
                                },
                            },
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    runs_root = tmp_path / "runs"
    env_dump = tmp_path / "child_env.json"
    dump_script = (
        "import json, os, sys\n"
        "keys = [k for k in os.environ if k.startswith('CIPHER_AGENT_')]\n"
        "out = {k: ('[SET]' if k == 'CIPHER_AGENT_API_KEY' else os.environ[k]) for k in keys}\n"
        "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(out))\n"
    )

    def factory(**kwargs: Any) -> list[str]:
        return [sys.executable, "-B", "-c", dump_script, str(env_dump)]

    app = create_app(
        runs_root,
        pi_models_path=pi_models,
        runner_cmd_factory=factory,
    )
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert pi_secret not in health.text
        body = health.json()
        model_ids = [m["model_id"] for m in body["pi_models"]]
        assert model_ids == ["sol", "deepseek-flash", "glm"]
        sol_info = body["pi_models"][0]
        assert sol_info["api"] == "openai-responses"
        assert sol_info["context_window"] == 350000
        assert sol_info["max_tokens"] == 128000
        ds_info = body["pi_models"][1]
        assert ds_info["api"] == "openai-completions"
        assert ds_info["context_window"] == 1048576
        assert ds_info["max_tokens"] == 32000
        assert ds_info["thinking_levels"] == ["off", "low", "high", "max"]
        assert ds_info["thinking_level_map"]["off"] == "none"

        # Preflight with valid thinking level & window override
        check_ok = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1\n", "text/plain")},
            data={
                "preset": "smoke",
                "use_pi_ds_flash": "true",
                "llm_config_json": json.dumps(
                    {
                        "provider": "subopenai",
                        "model": "deepseek-flash",
                        "thinking_level": "off",
                        "context_window": 262144,
                        "max_tokens": 16384,
                        "max_source_chars": 120000,
                        "timeout_sec": 180,
                        "max_retries": 4,
                    }
                ),
            },
        )
        assert check_ok.status_code == 200
        cjson = check_ok.json()
        assert cjson["llm_configured"] is True
        assert cjson["llm_provider"] == "subopenai"
        assert cjson["llm_model"] == "deepseek-flash"
        assert cjson["llm_thinking_level"] == "off"
        assert cjson["llm_reasoning_effort"] == "none"
        assert cjson["llm_context_window"] == 262144
        assert cjson["llm_max_tokens"] == 16384
        assert cjson["llm_max_source_chars"] == 120000
        assert cjson["llm_timeout_sec"] == 180.0
        assert cjson["llm_max_retries"] == 4

        # Unsupported thinking level rejected with 400
        check_bad = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1\n", "text/plain")},
            data={
                "preset": "smoke",
                "use_pi_ds_flash": "true",
                "llm_config_json": json.dumps(
                    {
                        "provider": "subopenai",
                        "model": "deepseek-flash",
                        "thinking_level": "medium",
                    }
                ),
            },
        )
        assert check_bad.status_code == 400
        assert "not supported" in str(check_bad.json()["detail"])

        # Launch run and verify child process env receives all LLM settings
        create = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1\n", "text/plain")},
            data={
                "run_id": "llm-opts-run",
                "preset": "smoke",
                "use_pi_ds_flash": "true",
                "llm_config_json": json.dumps(
                    {
                        "provider": "subopenai",
                        "model": "glm",
                        "thinking_level": "low",
                        "context_window": 524288,
                        "max_tokens": 32768,
                        "max_source_chars": 160000,
                        "temperature": 0.1,
                        "timeout_sec": 210,
                        "max_retries": 5,
                    }
                ),
            },
        )
        assert create.status_code == 202
        deadline = time.monotonic() + 5.0
        while not env_dump.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert env_dump.exists()
        child_env = json.loads(env_dump.read_text(encoding="utf-8"))
        assert child_env["CIPHER_AGENT_API_KEY"] == "[SET]"
        assert child_env["CIPHER_AGENT_MODEL"] == "glm"
        assert child_env["CIPHER_AGENT_API_TYPE"] == "openai-completions"
        assert child_env["CIPHER_AGENT_THINKING_LEVEL"] == "low"

        # Responses API model preflight inherits openai-responses automatically
        check_resp = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1\n", "text/plain")},
            data={
                "preset": "smoke",
                "use_pi_ds_flash": "true",
                "llm_config_json": json.dumps(
                    {
                        "provider": "subopenai",
                        "model": "sol",
                        "thinking_level": "high",
                    }
                ),
            },
        )
        assert check_resp.status_code == 200
        rjson = check_resp.json()
        assert rjson["llm_model"] == "sol"
        assert rjson["llm_api_type"] == "openai-responses"
        assert rjson["llm_context_window"] == 350000
        assert rjson["llm_max_tokens"] == 128000


def test_custom_frontend_llm_config_without_pi_or_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    custom_secret = "sk-custom-user-secret-xyz123"
    runs_root = tmp_path / "runs"
    env_dump = tmp_path / "custom_child_env.json"
    dump_script = (
        "import json, os, sys\n"
        "keys = [k for k in os.environ if k.startswith('CIPHER_AGENT_')]\n"
        "out = {k: os.environ[k] for k in keys}\n"
        "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(out))\n"
    )

    def factory(**kwargs: Any) -> list[str]:
        return [sys.executable, "-B", "-c", dump_script, str(env_dump)]

    app = create_app(
        runs_root,
        pi_models_path=tmp_path / "nonexistent-models.json",
        runner_cmd_factory=factory,
    )
    with TestClient(app) as client:
        # Invalid base_url scheme rejected
        bad_url = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1\n", "text/plain")},
            data={
                "preset": "smoke",
                "llm_config_json": json.dumps(
                    {
                        "base_url": "ftp://invalid.example/v1",
                        "api_key": custom_secret,
                        "model": "deepseek-chat",
                    }
                ),
            },
        )
        assert bad_url.status_code == 400
        assert custom_secret not in bad_url.text

        # Valid custom config works with zero Pi and zero env vars
        payload = {
            "base_url": "https://api.custom.example/v1",
            "api_key": custom_secret,
            "model": "deepseek-reasoner",
            "api_type": "openai-responses",
            "thinking_level": "medium",
            "context_window": 262144,
            "max_tokens": 32768,
            "max_source_chars": 150000,
            "temperature": 0.2,
            "timeout_sec": 180,
            "max_retries": 4,
        }
        check_ok = client.post(
            "/api/v1/check",
            files={"input_file": ("toy.py", b"x=1\n", "text/plain")},
            data={
                "preset": "smoke",
                "use_pi_ds_flash": "false",
                "llm_config_json": json.dumps(payload),
            },
        )
        assert check_ok.status_code == 200
        assert custom_secret not in check_ok.text
        cjson = check_ok.json()
        assert cjson["llm_configured"] is True
        assert cjson["llm_provider"] == "custom"
        assert cjson["llm_base_url_host"] == "api.custom.example"
        assert cjson["llm_model"] == "deepseek-reasoner"
        assert cjson["llm_api_type"] == "openai-responses"
        assert cjson["llm_thinking_level"] == "medium"
        assert cjson["llm_context_window"] == 262144
        assert cjson["llm_max_tokens"] == 32768
        assert cjson["llm_max_source_chars"] == 150000

        # Launch run passes custom key/base_url cleanly to child process only
        create = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1\n", "text/plain")},
            data={
                "run_id": "custom-only-run",
                "preset": "smoke",
                "use_pi_ds_flash": "false",
                "llm_config_json": json.dumps(payload),
            },
        )
        assert create.status_code == 202
        assert custom_secret not in create.text
        deadline = time.monotonic() + 5.0
        while not env_dump.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert env_dump.exists()
        child_env = json.loads(env_dump.read_text(encoding="utf-8"))
        assert child_env["CIPHER_AGENT_API_KEY"] == custom_secret
        assert child_env["CIPHER_AGENT_BASE_URL"] == "https://api.custom.example/v1"
        assert child_env["CIPHER_AGENT_MODEL"] == "deepseek-reasoner"
        assert child_env["CIPHER_AGENT_API_TYPE"] == "openai-responses"
        assert child_env["CIPHER_AGENT_THINKING_LEVEL"] == "medium"
        assert child_env["CIPHER_AGENT_CONTEXT_WINDOW"] == "262144"
        assert child_env["CIPHER_AGENT_MAX_TOKENS"] == "32768"
        assert child_env["CIPHER_AGENT_MAX_SOURCE_CHARS"] == "150000"
        assert child_env["CIPHER_AGENT_TEMPERATURE"] == "0.2"
        assert child_env["CIPHER_AGENT_TIMEOUT_SEC"] == "180"
        assert child_env["CIPHER_AGENT_MAX_RETRIES"] == "4"

        # Missing key on /api/v1/llm/test returns 400
        test_missing = client.post(
            "/api/v1/llm/test",
            json={"use_pi_ds_flash": False, "llm_config": {"model": "deepseek-chat"}},
        )
        assert test_missing.status_code == 400


def test_fetch_llm_models_endpoint_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    import httpx

    secret_key = "sk-models-fetch-secret-888"
    seen_calls: list[tuple[str, dict[str, str]]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any, text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text

        def json(self) -> Any:
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *, timeout: float = 15.0) -> None:
            self.timeout = timeout

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(
            self, url: str, *, headers: dict[str, str]
        ) -> _FakeResp:
            seen_calls.append((url, dict(headers)))
            if "fail-host" in url:
                return _FakeResp(
                    401,
                    {},
                    text=f"Unauthorized for {secret_key}",
                )
            return _FakeResp(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "gpt-5.2",
                            "owned_by": "openai",
                            "context_length": 272000,
                            "max_tokens": 128000,
                        },
                        {
                            "id": "deepseek-chat",
                            "display_name": "DeepSeek Chat",
                            "owned_by": "deepseek",
                            "context_window": 131072,
                        },
                        {"id": "deepseek-chat"},
                    ],
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    app = create_app(tmp_path / "runs", pi_models_path=tmp_path / "none.json")
    with TestClient(app) as client:
        # Missing base_url returns 400
        missing = client.post("/api/v1/llm/models", json={})
        assert missing.status_code == 400

        # Valid fetch returns deduplicated sorted models with metadata
        ok_resp = client.post(
            "/api/v1/llm/models",
            json={
                "base_url": "https://api.example.invalid/v1/",
                "api_key": secret_key,
            },
        )
        assert ok_resp.status_code == 200
        assert secret_key not in ok_resp.text
        data = ok_resp.json()
        assert data["ok"] is True
        assert data["base_url_host"] == "api.example.invalid"
        assert [m["id"] for m in data["models"]] == ["deepseek-chat", "gpt-5.2"]
        assert data["models"][0]["display_name"] == "DeepSeek Chat"
        assert data["models"][0]["context_window"] == 131072
        assert data["models"][1]["context_window"] == 272000
        assert data["models"][1]["max_tokens"] == 128000
        assert seen_calls[0][0] == "https://api.example.invalid/v1/models"
        assert seen_calls[0][1]["Authorization"] == f"Bearer {secret_key}"

        # Upstream error redacts API key completely
        err_resp = client.post(
            "/api/v1/llm/models",
            json={
                "base_url": "https://fail-host.invalid/v1",
                "api_key": secret_key,
            },
        )
        assert err_resp.status_code == 200
        assert secret_key not in err_resp.text
        err_data = err_resp.json()
        assert err_data["ok"] is False
        assert "HTTP 401" in (err_data["error"] or "")
        assert "[REDACTED]" in (err_data["error"] or "")


def test_cancel_active_run_live_logs_and_resume_with_custom_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    secret = "sk-live-cancel-secret-4242"
    runs_root = tmp_path / "runs"
    resume_env_dump = tmp_path / "resume_env.json"

    long_script = (
        "import os, sys, time\n"
        "print('BOOT_OK key=' + os.environ.get('CIPHER_AGENT_API_KEY', ''), flush=True)\n"
        "time.sleep(30)\n"
    )
    resume_script = (
        "import json, os, sys\n"
        "out = {k: os.environ[k] for k in os.environ if k.startswith('CIPHER_AGENT_')}\n"
        "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(out))\n"
    )

    def factory(**kwargs: Any) -> list[str]:
        if kwargs.get("kind") == "resume":
            return [sys.executable, "-B", "-c", resume_script, str(resume_env_dump)]
        return [sys.executable, "-B", "-c", long_script]

    app = create_app(
        runs_root,
        pi_models_path=tmp_path / "none.json",
        runner_cmd_factory=factory,
    )
    with TestClient(app) as client:
        # Start long-running job
        create = client.post(
            "/api/v1/runs",
            files={"input_file": ("toy.py", b"x=1\n", "text/plain")},
            data={
                "run_id": "cancel-target",
                "preset": "smoke",
                "llm_config_json": json.dumps(
                    {
                        "base_url": "https://api.example.invalid/v1",
                        "api_key": secret,
                        "model": "deepseek-chat",
                    }
                ),
            },
        )
        assert create.status_code == 202

        # Wait until live log line appears and verify API key redaction
        deadline = time.monotonic() + 5.0
        logs_body: dict[str, Any] = {}
        while time.monotonic() < deadline:
            r_logs = client.get("/api/v1/runs/cancel-target/logs?tail=50")
            assert r_logs.status_code == 200
            assert secret not in r_logs.text
            logs_body = r_logs.json()
            if any("BOOT_OK" in line for line in logs_body.get("lines", [])):
                break
            time.sleep(0.05)
        assert logs_body["active"] is True
        assert any("BOOT_OK key=[REDACTED]" in line for line in logs_body["lines"])

        # Cancelling wrong run returns 409
        wrong = client.post("/api/v1/runs/other-run/cancel")
        assert wrong.status_code == 409

        # Cancel active run succeeds and releases lock
        cancelled = client.post("/api/v1/runs/cancel-target/cancel")
        assert cancelled.status_code == 200
        cbody = cancelled.json()
        assert cbody["cancelled"] is True
        assert isinstance(cbody["pid"], int)

        # Cancelling again returns 409
        again = client.post("/api/v1/runs/cancel-target/cancel")
        assert again.status_code == 409

        # Logs remain readable after cancel and contain cancellation marker
        after_logs = client.get("/api/v1/runs/cancel-target/logs").json()
        assert after_logs["active"] is False
        assert any("cancelled by user" in line for line in after_logs["lines"])

        # Post-restart resume with custom llm_config passes key/base_url cleanly
        gate_dir = _write_saved_run(runs_root, "restart-resume")
        _build_interrupt_checkpoint_db(
            gate_dir / "checkpoints.sqlite", "restart-resume"
        )
        resume_secret = "sk-post-restart-secret-777"
        resumed = client.post(
            "/api/v1/runs/restart-resume/resume",
            json={
                "action": "approve",
                "use_pi_ds_flash": False,
                "llm_config": {
                    "base_url": "https://resume.example.invalid/v1",
                    "api_key": resume_secret,
                    "model": "deepseek-flash",
                    "thinking_level": "low",
                },
            },
        )
        assert resumed.status_code == 202
        assert resume_secret not in resumed.text
        deadline2 = time.monotonic() + 5.0
        while not resume_env_dump.exists() and time.monotonic() < deadline2:
            time.sleep(0.05)
        assert resume_env_dump.exists()
        child_env = json.loads(resume_env_dump.read_text(encoding="utf-8"))
        assert child_env["CIPHER_AGENT_API_KEY"] == resume_secret
        assert child_env["CIPHER_AGENT_BASE_URL"] == "https://resume.example.invalid/v1"
        assert child_env["CIPHER_AGENT_MODEL"] == "deepseek-flash"
        assert child_env["CIPHER_AGENT_THINKING_LEVEL"] == "low"


def test_upload_size_limit_returns_413(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cipher_agent.web import app as web_app_mod

    monkeypatch.setattr(web_app_mod, "MAX_INPUT_UPLOAD_BYTES", 32)
    app = create_app(tmp_path / "runs", pi_models_path=tmp_path / "none.json")
    with TestClient(app) as client:
        oversized = client.post(
            "/api/v1/check",
            files={"input_file": ("big.py", b"x" * 64, "text/plain")},
            data={"preset": "smoke"},
        )
        assert oversized.status_code == 413
