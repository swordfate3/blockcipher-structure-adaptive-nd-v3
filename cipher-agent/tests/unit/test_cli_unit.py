from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cipher_agent.cli import main as cli_main
from cipher_agent.execution.backend import (
    ExecutionBackend,
    LocalExecutionBackend,
    RemoteExecutionStub,
)
from cipher_agent.execution.budget import BudgetMeter, BudgetStoppedError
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(SRC_ROOT) + (os.pathsep + existing if existing else "")
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("CIPHER_AGENT_API_KEY", None)
    return env


def _snapshot_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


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
    points: list[EpochPoint] = []
    for epoch in range(1, 3):
        points.append(
            EpochPoint(
                epoch=epoch,
                train_loss=0.7 - 0.1 * epoch,
                dev_acc=0.6 + 0.1 * epoch,
                dev_bce=0.5 - 0.1 * epoch,
                peel_exact_acc=(0.2 * epoch) if peel else None,
            )
        )
    return points


def _innovation1_result() -> Innovation1Result:
    arms = [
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
    ]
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


def _innovation2_result() -> Innovation2Result:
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
    arms = [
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


def _write_saved_run(root: Path, run_id: str) -> Path:
    store = RunStore.claim(root, run_id)
    store.start_attempt()
    store.write_json_atomic(
        "verified_cipher.json", _verified_artifact().model_dump(mode="json")
    )
    store.write_json_atomic(
        "topology_diagnosis.json", _topology_diagnosis().model_dump(mode="json")
    )
    store.write_json_atomic(
        "innovation1_result.json", _innovation1_result().model_dump(mode="json")
    )
    store.write_json_atomic(
        "innovation2_result.json", _innovation2_result().model_dump(mode="json")
    )
    return store.run_dir


def test_cli_check_does_not_import_torch_or_write_files(tmp_path: Path) -> None:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    input_file = fixtures / "toy_cipher.txt"
    input_file.write_text("TOY-16 cipher description with public KAT.\n", encoding="utf-8")
    budget = BudgetPolicy(
        execution_mode="demo_fast",
        device="cpu",
        max_total_gpu_minutes=60.0,
    )
    budget_file = fixtures / "budget.json"
    budget_file.write_text(budget.model_dump_json(indent=2), encoding="utf-8")
    expected_sha = hashlib.sha256(input_file.read_bytes()).hexdigest()
    before = _snapshot_tree(tmp_path)

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "cipher_agent",
            "check",
            "--input",
            str(input_file),
            "--budget",
            str(budget_file),
        ],
        cwd=work,
        env=_cli_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["input_path"] == str(input_file)
    assert payload["input_sha256"] == expected_sha
    assert payload["budget_valid"] is True
    assert payload["llm_configured"] is False
    assert payload["execution_mode"] == "demo_fast"
    assert payload["device"] == "cpu"
    assert _snapshot_tree(tmp_path) == before

    script = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "from cipher_agent.cli import main\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = main(['check', '--input', sys.argv[1], '--budget', sys.argv[2]])\n"
        "payload = json.loads(buf.getvalue())\n"
        "bad = sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))\n"
        "print(json.dumps({'rc': rc, 'payload': payload, 'torch_modules': bad}))\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-B", "-c", script, str(input_file), str(budget_file)],
        cwd=work,
        env=_cli_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    info: dict[str, Any] = json.loads(proc2.stdout)
    assert info["rc"] == 0
    assert info["torch_modules"] == []
    assert info["payload"]["ok"] is True
    assert _snapshot_tree(tmp_path) == before


def test_cli_report_rerenders_readonly_from_saved_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "runs"
    run_id = "cli-report-run"
    run_dir = _write_saved_run(root, run_id)
    before = _snapshot_tree(run_dir)
    out_dir = tmp_path / "report-out"

    rc = cli_main(
        [
            "report",
            "--root",
            str(root),
            "--run-id",
            run_id,
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    summary: dict[str, Any] = json.loads(captured.out)
    assert summary["ok"] is True
    report = summary["report"]
    assert report["markdown_path"] == str(out_dir / "report.md")
    assert report["html_path"] == str(out_dir / "report.html")
    md_path = out_dir / "report.md"
    html_path = out_dir / "report.html"
    assert md_path.is_file() and md_path.stat().st_size > 0
    assert html_path.is_file() and html_path.stat().st_size > 0
    assert run_id in md_path.read_text(encoding="utf-8")
    assert "TOY16" in md_path.read_text(encoding="utf-8")
    for png_key, svg_key in (
        ("innovation1_png", "innovation1_svg"),
        ("innovation2_frontier_png", "innovation2_frontier_svg"),
        ("innovation2_dynamics_png", "innovation2_dynamics_svg"),
    ):
        png_path = Path(str(report["charts"][png_key]))
        svg_path = Path(str(report["charts"][svg_key]))
        assert png_path.is_file() and png_path.stat().st_size > 0
        assert svg_path.is_file() and svg_path.stat().st_size > 0
        assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert "<svg" in svg_path.read_text(encoding="utf-8")
    assert _snapshot_tree(run_dir) == before


def test_remote_backend_stub_raises_clear_not_implemented(tmp_path: Path) -> None:
    artifact = _verified_artifact()
    diagnosis = _topology_diagnosis()
    best_rep = diagnosis.candidates[1]
    budget = BudgetPolicy(max_total_gpu_minutes=60.0)
    store = RunStore.claim(tmp_path / "runs", "stub-run")
    store.start_attempt()

    stub = RemoteExecutionStub()
    local = LocalExecutionBackend()
    assert isinstance(stub, ExecutionBackend)
    assert isinstance(local, ExecutionBackend)

    with pytest.raises(NotImplementedError, match="REMOTE_BACKEND_NOT_CONFIGURED"):
        stub.run_innovation1(artifact, diagnosis, budget, store)
    with pytest.raises(NotImplementedError, match="REMOTE_BACKEND_NOT_CONFIGURED"):
        stub.run_innovation2(artifact, diagnosis, best_rep, "8000", budget, store)

    script = (
        "import json, sys\n"
        "import cipher_agent.execution.backend\n"
        "import cipher_agent.graph.workflow\n"
        "bad = sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))\n"
        "print(json.dumps(bad))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=PROJECT_ROOT,
        env=_cli_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == []


def test_budget_meter_raises_budget_stopped_error_with_reason() -> None:
    now = [0.0]
    policy = BudgetPolicy(max_total_gpu_minutes=1.0)
    meter = BudgetMeter(policy, clock=lambda: now[0])
    meter.check_or_raise("innovation1")
    meter.mark_completed("innovation1")
    assert meter.completed_stage_count == 1
    now[0] = 61.0
    with pytest.raises(BudgetStoppedError) as exc_info:
        meter.check_or_raise("innovation2")
    assert "innovation2" in exc_info.value.reason
    assert abs(meter.elapsed_minutes() - 61.0 / 60.0) < 1e-12
