from __future__ import annotations

import ast
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest
from pydantic import ValidationError

from cipher_agent.reporting import (
    ChartArtifacts,
    ReportArtifacts,
    load_artifact,
    render_all_charts,
    render_report,
)
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    FinalRoundSpec,
    KatVector,
    SandboxVerificationReport,
    VerifiedCipherArtifact,
    WordLayout,
)
from cipher_agent.schemas.experiment import (
    ArmResult,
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
from cipher_agent.storage import RunStore, RuntimeSecretLeakError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
REPORTING_DIR = SRC_ROOT / "cipher_agent" / "reporting"
FORBIDDEN_IMPORT_PREFIXES = (
    "torch",
    "cipher_agent.extraction",
    "cipher_agent.innovation1",
    "cipher_agent.innovation2",
    "cipher_agent.topology",
    "cipher_agent.execution",
    "cipher_agent.graph",
    "cipher_agent.cli",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified_artifact() -> VerifiedCipherArtifact:
    spec = CipherSpecIR(
        name="TOY64",
        family="ARX",
        block_bits=64,
        key_bits=64,
        total_rounds=8,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=32),
        final_round=FinalRoundSpec(
            operations=["xor", "rot", "add"],
            has_bit_permutation=False,
            has_word_rotations=True,
            word_rotations=[8, 1],
            has_modular_addition=True,
            has_linear_mix=False,
            feistel_like=False,
            notes="toy",
        ),
        recommended_input_diff_hex="0000000000000001",
        kat_vectors=[
            KatVector(
                plaintext_hex="0000000000000000",
                key_hex="0000000000000000",
                ciphertext_hex="0000000000000000",
                rounds=8,
            )
        ],
        source_path="toy.pdf",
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
        module_path="attempts/001/cipher_module.py",
        code_sha256="b" * 64,
        verification=verification,
    )


def _topology_diagnosis() -> TopologyDiagnosis:
    candidates = [
        RepresentationSpec(
            name="R0_baseline",
            kind="R0+",
            block_bits=64,
            channels=1,
            length=64,
            cov_score=CovScore(
                cov_k1=0.0, cov_k3=0.0, cov_k7=0.0, mean_distance=4.0, pair_count=128
            ),
            rationale="baseline",
        ),
        RepresentationSpec(
            name="R2_rot_fold",
            kind="R2_rot_fold",
            block_bits=64,
            channels=2,
            length=32,
            word_grid=(2, 32),
            inverse_word_rotations=[8, 1],
            cov_score=CovScore(
                cov_k1=1.0, cov_k3=0.9, cov_k7=0.25, mean_distance=1.5, pair_count=128
            ),
            rationale="detected",
        ),
    ]
    return TopologyDiagnosis(
        block_bits=64,
        coupling_pairs=[(0, 1), (1, 2)],
        detected_word_grid=(2, 32),
        detected_word_rotations=[8, 1],
        detected_permutation=None,
        feistel_derived_verified=False,
        candidates=candidates,
        selected_representation="R2_rot_fold",
    )


def _learning_curve(base: float, *, peel: bool = False) -> list[EpochPoint]:
    points: list[EpochPoint] = []
    for epoch in range(1, 4):
        peel_value = (0.25 * epoch) if peel else None
        points.append(
            EpochPoint(
                epoch=epoch,
                train_loss=0.7 - 0.1 * epoch,
                dev_acc=min(1.0, base + 0.05 * epoch),
                dev_bce=max(0.05, 0.6 - 0.1 * epoch),
                peel_exact_acc=peel_value,
            )
        )
    return points


def _innovation1_result(test_accs: list[float] | None = None) -> Innovation1Result:
    if test_accs is None:
        test_accs = [0.8125, 0.9375]
    arms = [
        ArmResult(
            arm_name="R0_baseline_resnet",
            backbone="FlexibleUnifiedRepResNet",
            representation_name="R0_baseline",
            param_count=123456,
            trunk_readout_sha256="c" * 64,
            best_epoch=2,
            dev_acc=0.82,
            dev_bce=0.41,
            test_acc=test_accs[0],
            test_bce=0.44,
            wilson_ci_low=0.7,
            wilson_ci_high=0.89,
            learning_curve=_learning_curve(0.7),
            checkpoint_path="attempts/001/ckpt_r0.pt",
            checkpoint_sha256="d" * 64,
        ),
        ArmResult(
            arm_name="R2_rot_fold_resnet",
            backbone="FlexibleUnifiedRepResNet",
            representation_name="R2_rot_fold",
            param_count=123456,
            trunk_readout_sha256="c" * 64,
            best_epoch=3,
            dev_acc=0.95,
            dev_bce=0.18,
            test_acc=test_accs[1],
            test_bce=0.19,
            wilson_ci_low=0.85,
            wilson_ci_high=0.98,
            learning_curve=_learning_curve(0.78),
            checkpoint_path="attempts/001/ckpt_r2.pt",
            checkpoint_sha256="e" * 64,
        ),
    ]
    return Innovation1Result(
        cipher_name="TOY64",
        rounds=8,
        input_diff_hex="0000000000000001",
        selected_representation="R2_rot_fold",
        arms=arms,
        baseline_vs_best_delta_acc=0.125,
        mcnemar_chi2=7.5,
        mcnemar_p_value=0.006169,
        status="completed",
    )


def _innovation2_result(*, with_peel_exact: bool = True) -> Innovation2Result:
    scan = [
        RoundScanPoint(
            rounds=1,
            test_acc=0.99,
            test_bce=0.05,
            wilson_ci_low=0.96,
            wilson_ci_high=1.0,
            is_near_random=False,
        ),
        RoundScanPoint(
            rounds=2,
            test_acc=0.85,
            test_bce=0.3,
            wilson_ci_low=0.78,
            wilson_ci_high=0.9,
            is_near_random=False,
        ),
        RoundScanPoint(
            rounds=3,
            test_acc=0.52,
            test_bce=0.69,
            wilson_ci_low=0.46,
            wilson_ci_high=0.58,
            is_near_random=True,
        ),
    ]
    probes = [
        PeelProbeResult(
            peel_rounds=1,
            peeler_kind="arx_carry_lstm",
            bit_acc=0.94,
            exact_block_acc=0.5625,
            feasible=True,
            checkpoint_path="attempts/001/peeler_k1.pt",
            checkpoint_sha256="f" * 64,
        )
    ]
    arms = [
        Innovation2ArmResult(
            arm_name="direct_r3",
            rounds=3,
            peel_rounds=0,
            test_acc=0.52,
            test_bce=0.69,
            wilson_ci_low=0.46,
            wilson_ci_high=0.58,
            peel_exact_acc=None,
            learning_curve=_learning_curve(0.45, peel=with_peel_exact),
        ),
        Innovation2ArmResult(
            arm_name="soft_gated_e2e",
            rounds=3,
            peel_rounds=1,
            test_acc=0.84,
            test_bce=0.34,
            wilson_ci_low=0.77,
            wilson_ci_high=0.89,
            peel_exact_acc=0.5625 if with_peel_exact else None,
            learning_curve=_learning_curve(0.6, peel=with_peel_exact),
        ),
    ]
    return Innovation2Result(
        cipher_name="TOY64",
        input_diff_hex="0000000000000001",
        frontier_scan=scan,
        near_random_round=3,
        public_unmix_test_acc=0.61,
        peel_probes=probes,
        selected_peel_rounds=1,
        selected_peeler_kind="arx_carry_lstm",
        arms=arms,
        status="completed",
    )


def _write_run(
    tmp_path: Path,
    *,
    run_id: str = "run-report-001",
    include_verified: bool = True,
    include_diag: bool = True,
    include_i1: bool = True,
    include_i2: bool = True,
    with_peel_exact: bool = True,
    i1_test_accs: list[float] | None = None,
) -> Path:
    store = RunStore.claim(tmp_path, run_id)
    store.start_attempt()
    if include_verified:
        store.write_json_atomic(
            "verified_cipher.json", _verified_artifact().model_dump(mode="json")
        )
    if include_diag:
        store.write_json_atomic(
            "topology_diagnosis.json", _topology_diagnosis().model_dump(mode="json")
        )
    if include_i1:
        store.write_json_atomic(
            "innovation1_result.json", _innovation1_result(i1_test_accs).model_dump(mode="json")
        )
    if include_i2:
        store.write_json_atomic(
            "innovation2_result.json",
            _innovation2_result(with_peel_exact=with_peel_exact).model_dump(mode="json"),
        )
    return store.run_dir


def _run_tree_hashes(run_dir: Path) -> dict[str, str]:
    return {
        path.relative_to(run_dir).as_posix(): _sha256(path)
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
    }


def test_render_all_charts_and_report_with_readonly_mpl_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _write_run(tmp_path)
    out_dir = tmp_path / "report-out"
    monkeypatch.setenv("HOME", "/nonexistent-readonly-home")
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)

    artifacts = render_report(run_dir, out_dir)

    configured = os.environ.get("MPLCONFIGDIR")
    assert configured is not None
    assert Path(configured).is_dir()
    assert os.access(configured, os.W_OK)

    md_path = Path(artifacts.markdown_path)
    html_path = Path(artifacts.html_path)
    assert md_path == out_dir / "report.md"
    assert html_path == out_dir / "report.html"
    assert md_path.is_file() and md_path.stat().st_size > 0
    assert html_path.is_file() and html_path.stat().st_size > 0

    charts = artifacts.charts
    for png, svg in (
        (charts.innovation1_png, charts.innovation1_svg),
        (charts.innovation2_frontier_png, charts.innovation2_frontier_svg),
        (charts.innovation2_dynamics_png, charts.innovation2_dynamics_svg),
    ):
        assert png is not None and svg is not None
        png_path = Path(png)
        svg_path = Path(svg)
        assert png_path.is_file() and png_path.stat().st_size > 0
        assert svg_path.is_file() and svg_path.stat().st_size > 0
        assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert "<svg" in svg_path.read_text(encoding="utf-8")

    html_text = html_path.read_text(encoding="utf-8")
    assert html_text.startswith("<!DOCTYPE html>")
    assert "data:image/png;base64," in html_text
    assert "http://" not in html_text and "https://" not in html_text


def test_render_with_nonwritable_mplconfigdir_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _write_run(tmp_path)
    blocker = tmp_path / "mplconfig-blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("MPLCONFIGDIR", str(blocker))
    monkeypatch.setenv("HOME", "/nonexistent-readonly-home")

    charts = render_all_charts(run_dir, tmp_path / "charts-out")

    assert charts.innovation1_png is not None
    assert Path(charts.innovation1_png).is_file()
    configured = os.environ.get("MPLCONFIGDIR")
    assert configured is not None
    assert configured != str(blocker)
    assert Path(configured).is_dir() and os.access(configured, os.W_OK)


def test_subprocess_render_under_restricted_home_without_torch_import(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path)
    out_dir = tmp_path / "subprocess-out"
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from cipher_agent.reporting.report import render_report\n"
        "art = render_report(Path(sys.argv[1]), Path(sys.argv[2]))\n"
        "print('PNG=' + str(art.charts.innovation1_png))\n"
        "bad = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m == 'torch' or m.startswith(('cipher_agent.extraction',\n"
        "        'cipher_agent.innovation1', 'cipher_agent.innovation2',\n"
        "        'cipher_agent.topology', 'cipher_agent.execution',\n"
        "        'cipher_agent.graph', 'cipher_agent.cli'))\n"
        ")\n"
        "print('BAD_MODULES=' + ','.join(bad))\n"
        "print('MPLCONFIGDIR=' + str(__import__('os').environ.get('MPLCONFIGDIR')))\n"
    )
    env = os.environ.copy()
    env["HOME"] = "/nonexistent-readonly-home"
    env.pop("MPLCONFIGDIR", None)
    env["PYTHONPATH"] = str(SRC_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(run_dir), str(out_dir)],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "PNG=" in result.stdout
    assert "BAD_MODULES=\n" in result.stdout
    assert "mkdir -p failed" not in result.stderr
    assert "Matplotlib created a temporary cache directory" not in result.stderr
    assert "not a writable directory" not in result.stderr
    mpl_line = next(
        line for line in result.stdout.splitlines() if line.startswith("MPLCONFIGDIR=")
    )
    mpl_config_dir = Path(mpl_line.split("=", 1)[1])
    assert mpl_config_dir.is_dir()
    assert os.access(mpl_config_dir, os.W_OK)


def test_reporting_never_imports_torch_or_cipher_execution_modules() -> None:
    source_files = sorted(REPORTING_DIR.glob("*.py"))
    assert source_files, "reporting sources must exist"
    imported: set[str] = set()
    for source_file in source_files:
        tree = ast.parse(source_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module)
    for module_name in sorted(imported):
        for prefix in FORBIDDEN_IMPORT_PREFIXES:
            assert module_name != prefix and not module_name.startswith(prefix + "."), (
                f"{source_file} imports forbidden module {module_name}"
            )
    for source_file in source_files:
        assert "import torch" not in source_file.read_text(encoding="utf-8")


def test_report_embeds_exact_saved_metrics_and_run_id_provenance(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, run_id="run-prov-777")
    out_dir = tmp_path / "out"
    llm_summary = "Synthetic summary: R2_rot_fold reached TEST acc 0.9375 with Cov_k3 0.90."
    artifacts = render_report(run_dir, out_dir, llm_summary=llm_summary)

    md_text = Path(artifacts.markdown_path).read_text(encoding="utf-8")
    html_text = Path(artifacts.html_path).read_text(encoding="utf-8")

    expected_i1 = run_dir / "attempts" / "001" / "innovation1_result.json"
    expected_i2 = run_dir / "attempts" / "001" / "innovation2_result.json"
    expected_diag = run_dir / "attempts" / "001" / "topology_diagnosis.json"
    expected_verified = run_dir / "attempts" / "001" / "verified_cipher.json"
    manifest_path = run_dir / "manifest.json"

    assert artifacts.provenance_sha256 == {
        "manifest.json": _sha256(manifest_path),
        "attempts/001/verified_cipher.json": _sha256(expected_verified),
        "attempts/001/topology_diagnosis.json": _sha256(expected_diag),
        "attempts/001/innovation1_result.json": _sha256(expected_i1),
        "attempts/001/innovation2_result.json": _sha256(expected_i2),
    }

    for text in (md_text, html_text):
        assert "run-prov-777" in text
        assert "attempts/001/innovation1_result.json" in text
        assert _sha256(expected_i1) in text
        assert "attempts/001/innovation2_result.json" in text
        assert _sha256(expected_i2) in text
        assert "attempts/001/topology_diagnosis.json" in text
        assert "attempts/001/verified_cipher.json" in text
        assert "Manifest verification" in text
        assert "PASS (4/4 recorded artifacts verified)" in text
        # Exact saved metrics from Innovation 1.
        assert "0.9375" in text
        assert "0.8125" in text
        assert "0.7000" in text
        assert "0.8900" in text
        assert "0.1250" in text
        assert "7.5000" in text
        assert "0.006169" in text
        assert "0.9000" in text
        # Exact saved metrics from Innovation 2.
        assert "0.5625" in text
        assert "0.6100" in text
        assert "arx_carry_lstm" in text
        assert "0.9400" in text
        # Sandbox / KAT verification.
        assert "PASS" in text
        assert "UNVERIFIED_NO_KAT" not in text
        # LLM summary is marked non-authoritative.
        assert "LLM Synthesis" in text
        assert "non-authoritative" in text
        assert "Synthetic summary" in text

    assert "| Arm | Backbone | Representation |" in md_text
    assert "McNemar p-value" in md_text
    assert "Near-random round (r_rand)" in md_text
    assert "<table>" in html_text
    assert "data:image/png;base64," in html_text


def test_render_report_is_strictly_read_only(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path)
    before = _run_tree_hashes(run_dir)
    render_report(run_dir, tmp_path / "out-readonly")
    after = _run_tree_hashes(run_dir)
    assert before == after


def test_render_report_with_only_innovation1(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, include_i2=False)
    artifacts = render_report(run_dir, tmp_path / "out-i1-only")
    assert artifacts.charts.innovation1_png is not None
    assert artifacts.charts.innovation1_svg is not None
    assert artifacts.charts.innovation2_frontier_png is None
    assert artifacts.charts.innovation2_frontier_svg is None
    assert artifacts.charts.innovation2_dynamics_png is None
    assert artifacts.charts.innovation2_dynamics_svg is None
    md_text = Path(artifacts.markdown_path).read_text(encoding="utf-8")
    assert "innovation2_result.json" in md_text
    assert "was not found" in md_text
    assert "0.9375" in md_text


def test_render_report_with_only_innovation2_without_peel_exact(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, include_i1=False, with_peel_exact=False)
    artifacts = render_report(run_dir, tmp_path / "out-i2-only")
    assert artifacts.charts.innovation1_png is None
    assert artifacts.charts.innovation1_svg is None
    assert artifacts.charts.innovation2_frontier_png is not None
    assert artifacts.charts.innovation2_dynamics_png is not None
    assert artifacts.charts.innovation2_dynamics_svg is not None
    md_text = Path(artifacts.markdown_path).read_text(encoding="utf-8")
    assert "innovation1_result.json" in md_text
    assert "was not found" in md_text
    assert "Peel exact acc" in md_text
    assert "n/a" in md_text


def test_render_report_with_no_innovation_results(tmp_path: Path) -> None:
    run_dir = _write_run(
        tmp_path, include_verified=True, include_diag=True, include_i1=False, include_i2=False
    )
    artifacts = render_report(run_dir, tmp_path / "out-empty")
    assert artifacts.charts == ChartArtifacts()
    md_text = Path(artifacts.markdown_path).read_text(encoding="utf-8")
    assert "No accuracy charts were generated" in md_text
    assert "TOY64" in md_text
    assert Path(artifacts.html_path).is_file()


def test_latest_valid_attempt_preferred_and_corrupted_latest_skipped(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, "run-attempts-report")
    store.start_attempt()
    store.write_json_atomic(
        "innovation1_result.json", _innovation1_result([0.8125, 0.9375]).model_dump(mode="json")
    )
    store.start_attempt()
    store.write_json_atomic(
        "innovation1_result.json", _innovation1_result([0.7000, 0.9000]).model_dump(mode="json")
    )
    run_dir = store.run_dir

    first_out = tmp_path / "out-attempt2"
    first = render_report(run_dir, first_out)
    assert "attempts/002/innovation1_result.json" in first.provenance_sha256
    assert "attempts/001/innovation1_result.json" not in first.provenance_sha256
    first_md = Path(first.markdown_path).read_text(encoding="utf-8")
    assert "0.9000" in first_md

    corrupted = run_dir / "attempts" / "002" / "innovation1_result.json"
    corrupted.write_bytes(corrupted.read_bytes() + b"corrupted")
    second = render_report(run_dir, tmp_path / "out-fallback")
    assert "attempts/001/innovation1_result.json" in second.provenance_sha256
    assert "attempts/002/innovation1_result.json" not in second.provenance_sha256
    second_md = Path(second.markdown_path).read_text(encoding="utf-8")
    assert "attempts/001/innovation1_result.json" in second_md
    assert "FAIL (1/2 recorded artifacts verified)" in second_md
    assert "0.9000" not in second_md
    assert "0.8125" in second_md


def test_report_rejects_runtime_secret_in_llm_summary(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path)
    out_dir = tmp_path / "out-secret"
    with pytest.raises(RuntimeSecretLeakError):
        render_report(run_dir, out_dir, llm_summary="leaked master_key_hex=deadbeef")
    assert not (out_dir / "report.md").exists()
    assert not (out_dir / "report.html").exists()


def test_load_artifact_rejects_path_traversal_and_missing_run(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path)
    assert load_artifact(run_dir, "../manifest.json") is None
    assert load_artifact(run_dir, "does_not_exist.json") is None
    assert load_artifact(tmp_path / "missing-run", "manifest.json") is None
    with pytest.raises(FileNotFoundError):
        render_all_charts(tmp_path / "missing-run", tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        render_report(tmp_path / "missing-run", tmp_path / "out")


def test_artifact_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ChartArtifacts(unexpected="value")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ReportArtifacts(
            markdown_path="a",
            html_path="b",
            charts=ChartArtifacts(),
            provenance_sha256={},
            extra_field="x",  # type: ignore[call-arg]
        )


def test_charts_module_uses_agg_backend_and_ascii_font(tmp_path: Path) -> None:
    assert matplotlib.get_backend().lower() == "agg"
    assert list(matplotlib.rcParams["font.family"]) == ["DejaVu Sans"]
    assert matplotlib.rcParams["svg.fonttype"] == "path"
    run_dir = _write_run(tmp_path)
    artifacts = render_all_charts(run_dir, tmp_path / "out-font")
    assert artifacts.innovation1_svg is not None
    svg_text = Path(artifacts.innovation1_svg).read_text(encoding="utf-8")
    assert "<svg" in svg_text
    assert "Cov_k3=" in svg_text
    assert "Innovation 1" in svg_text
