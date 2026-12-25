"""Evidence-bound Markdown/HTML report generation from saved run artifacts.

The reporter is strictly read-only with respect to experiment results: it reads
persisted JSON artifacts and the SHA manifest, renders deterministic programmatic
tables, and embeds charts produced by :mod:`cipher_agent.reporting.charts`. It
never imports PyTorch, cipher execution modules, or retrains/recomputes metrics.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from cipher_agent.reporting.charts import (
    ChartArtifacts,
    SavedArtifact,
    load_artifact,
    render_all_charts,
)
from cipher_agent.schemas.cipher_spec import VerifiedCipherArtifact
from cipher_agent.schemas.experiment import Innovation1Result, Innovation2Result
from cipher_agent.schemas.representation import TopologyDiagnosis
from cipher_agent.storage.run_store import assert_no_runtime_secrets

_XML_PROLOG_RE = re.compile(r"<\?xml[^>]*\?>", re.IGNORECASE)


class ReportArtifacts(BaseModel):
    """Paths and provenance hashes for a rendered evidence-bound report."""

    model_config = ConfigDict(extra="forbid")

    markdown_path: str
    html_path: str
    charts: ChartArtifacts
    provenance_sha256: dict[str, str]


@dataclass(frozen=True)
class _Heading:
    level: int
    text: str


@dataclass(frozen=True)
class _Para:
    text: str


@dataclass(frozen=True)
class _Source:
    run_id: str
    relative_path: str
    sha256: str
    fields: str


@dataclass(frozen=True)
class _Table:
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class _Image:
    png_path: str | None
    svg_path: str | None
    caption: str


@dataclass(frozen=True)
class _LlmSummary:
    text: str


_Block = _Heading | _Para | _Source | _Table | _Image | _LlmSummary


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _bool_text(value: bool) -> str:
    return "yes" if value else "no"


def _optional_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return _fmt(value, digits)


def _int_list_text(values: list[int] | None) -> str:
    if values is None:
        return "none"
    if not values:
        return "[]"
    return ", ".join(str(item) for item in values)


def _table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> _Table:
    return _Table(headers=headers, rows=tuple(rows))


def _read_manifest_payload(run_dir: Path) -> dict[str, Any] | None:
    manifest_path = run_dir / "manifest.json"
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    return cast(dict[str, Any], raw)


def _verify_manifest(run_dir: Path) -> tuple[str, int, int]:
    manifest = _read_manifest_payload(run_dir)
    if manifest is None:
        return "MISSING", 0, 0
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        return "FAIL", 0, 0
    run_resolved = run_dir.resolve()
    total = 0
    verified = 0
    for entry in artifacts.values():
        total += 1
        if not isinstance(entry, dict):
            continue
        rel_path = entry.get("path")
        expected_sha = entry.get("sha256")
        expected_size = entry.get("size")
        if (
            not isinstance(rel_path, str)
            or not isinstance(expected_sha, str)
            or not isinstance(expected_size, int)
        ):
            continue
        candidate = (run_dir / rel_path).resolve()
        try:
            candidate.relative_to(run_resolved)
        except ValueError:
            continue
        try:
            data = candidate.read_bytes()
        except OSError:
            continue
        if len(data) == expected_size and hashlib.sha256(data).hexdigest() == expected_sha:
            verified += 1
    status = "PASS" if verified == total else "FAIL"
    return status, verified, total


def _validate_saved[T: BaseModel](
    saved: SavedArtifact,
    model_type: type[T],
    warnings: list[str],
) -> T | None:
    try:
        return model_type.model_validate(saved.payload)
    except ValidationError as exc:
        warnings.append(
            f"{saved.relative_path}: schema validation failed ({exc.error_count()} error(s)); "
            "section omitted"
        )
        return None


def _resolve_run_id(run_dir: Path, manifest_payload: dict[str, Any] | None) -> str:
    if manifest_payload is not None:
        candidate = manifest_payload.get("run_id")
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return run_dir.name


def _build_overview_blocks(
    run_id: str,
    run_dir: Path,
    provenance: dict[str, str],
    warnings: list[str],
) -> list[_Block]:
    manifest_status, verified, total = _verify_manifest(run_dir)
    blocks: list[_Block] = [
        _Heading(1, f"Cipher Agent Evidence-Bound Report - run {run_id}"),
        _Para(
            "Generated by deterministic read-only reporting: no encryption, no model forward, "
            "and no metric recomputation. Every numeric value below is read directly from "
            "persisted JSON artifacts; each data block cites its run_id, JSON relative path, "
            "field paths, and SHA-256 digest."
        ),
        _table(
            ("Field", "Value"),
            [
                ("Run ID", run_id),
                ("Run directory", str(run_dir)),
                (
                    "Manifest verification",
                    f"{manifest_status} ({verified}/{total} recorded artifacts verified)",
                ),
                ("Recorded source artifacts", str(len(provenance))),
            ],
        ),
    ]
    if warnings:
        blocks.append(_Heading(2, "Artifact Warnings"))
        blocks.append(_table(("Warning",), [(warning,) for warning in warnings]))
    blocks.append(_Heading(2, "Artifact Provenance"))
    if provenance:
        rows: list[tuple[str, ...]] = []
        for relative_path in sorted(provenance):
            rows.append((Path(relative_path).name, relative_path, provenance[relative_path]))
        blocks.append(_table(("JSON artifact", "Relative path", "SHA-256"), rows))
    else:
        blocks.append(_Para("No persisted JSON artifacts were found for this run."))
    return blocks


def _build_cipher_blocks(
    run_id: str,
    saved: SavedArtifact | None,
    artifact: VerifiedCipherArtifact | None,
) -> list[_Block]:
    blocks: list[_Block] = [ _Heading(2, "1. Cipher Specification & Sandbox / KAT Verification")]
    if saved is None:
        blocks.append(
            _Para("Artifact `verified_cipher.json` was not found in the run directory or attempts.")
        )
        return blocks
    blocks.append(
        _Source(
            run_id=run_id,
            relative_path=saved.relative_path,
            sha256=saved.sha256,
            fields="spec.*, module_path, code_sha256, verification.*",
        )
    )
    if artifact is None:
        blocks.append(_Para("Artifact `verified_cipher.json` failed schema validation."))
        return blocks
    spec = artifact.spec
    final_round = spec.final_round
    blocks.append(
        _table(
            ("Cipher field", "Value"),
            [
                ("Name", spec.name),
                ("Family", spec.family),
                ("Block bits", str(spec.block_bits)),
                ("Key bits", str(spec.key_bits)),
                ("Total rounds", str(spec.total_rounds)),
                ("Bit order", spec.bit_order),
                ("Word layout", f"{spec.word_layout.num_words} x {spec.word_layout.word_bits}"),
                ("Final-round operations", ", ".join(final_round.operations) or "none"),
                ("Has bit permutation", _bool_text(final_round.has_bit_permutation)),
                ("Has word rotations", _bool_text(final_round.has_word_rotations)),
                ("Word rotations", _int_list_text(final_round.word_rotations)),
                ("Has modular addition", _bool_text(final_round.has_modular_addition)),
                ("Has linear mix", _bool_text(final_round.has_linear_mix)),
                ("Feistel-like", _bool_text(final_round.feistel_like)),
                (
                    "Recommended input diff",
                    spec.recommended_input_diff_hex
                    if spec.recommended_input_diff_hex is not None
                    else "none",
                ),
                ("Public KAT vectors", str(len(spec.kat_vectors))),
                ("Source SHA-256", spec.source_sha256 or "n/a"),
            ],
        )
    )
    verification = artifact.verification
    blocks.append(
        _table(
            ("Verification field", "Value"),
            [
                ("Passed", _bool_text(verification.passed)),
                ("AST safe", _bool_text(verification.ast_safe)),
                ("Round-trip OK", _bool_text(verification.roundtrip_ok)),
                ("KAT status", verification.kat_status),
                ("Avalanche OK", _bool_text(verification.avalanche_ok)),
                ("Code SHA-256", verification.code_sha256),
                ("Module path", artifact.module_path),
                ("Errors", "; ".join(verification.errors) if verification.errors else "none"),
            ],
        )
    )
    return blocks


def _build_topology_blocks(
    run_id: str,
    saved: SavedArtifact | None,
    diagnosis: TopologyDiagnosis | None,
) -> list[_Block]:
    blocks: list[_Block] = [ _Heading(2, "2. Final-Round Topology & Candidate Representations")]
    if saved is None:
        blocks.append(
            _Para(
                "Artifact `topology_diagnosis.json` was not found in the run directory "
                "or attempts."
            )
        )
        return blocks
    blocks.append(
        _Source(
            run_id=run_id,
            relative_path=saved.relative_path,
            sha256=saved.sha256,
            fields=(
                "block_bits, coupling_pairs, detected_word_grid, detected_word_rotations, "
                "detected_permutation, feistel_derived_verified, candidates[].cov_score.*, "
                "selected_representation"
            ),
        )
    )
    if diagnosis is None:
        blocks.append(_Para("Artifact `topology_diagnosis.json` failed schema validation."))
        return blocks
    blocks.append(
        _table(
            ("Diagnosis field", "Value"),
            [
                ("Block bits", str(diagnosis.block_bits)),
                ("Coupling pairs (count)", str(len(diagnosis.coupling_pairs))),
                (
                    "Detected word grid",
                    f"{diagnosis.detected_word_grid[0]} x {diagnosis.detected_word_grid[1]}"
                    if diagnosis.detected_word_grid is not None
                    else "none",
                ),
                (
                    "Detected word rotations",
                    _int_list_text(diagnosis.detected_word_rotations),
                ),
                (
                    "Detected permutation",
                    _int_list_text(diagnosis.detected_permutation),
                ),
                ("Feistel derived verified", _bool_text(diagnosis.feistel_derived_verified)),
                ("Selected representation", diagnosis.selected_representation),
            ],
        )
    )
    candidate_rows: list[tuple[str, ...]] = []
    for candidate in diagnosis.candidates:
        cov = candidate.cov_score
        candidate_rows.append(
            (
                candidate.name,
                candidate.kind,
                str(candidate.channels),
                str(candidate.length),
                _optional_float(cov.cov_k1 if cov is not None else None),
                _optional_float(cov.cov_k3 if cov is not None else None),
                _optional_float(cov.cov_k7 if cov is not None else None),
                _optional_float(cov.mean_distance if cov is not None else None),
                str(cov.pair_count) if cov is not None else "n/a",
                "yes" if candidate.name == diagnosis.selected_representation else "no",
            )
        )
    blocks.append(
        _table(
            (
                "Representation",
                "Kind",
                "Channels",
                "Length",
                "Cov_k1",
                "Cov_k3",
                "Cov_k7",
                "Mean distance",
                "Pair count",
                "Selected",
            ),
            candidate_rows,
        )
    )
    return blocks


def _build_innovation1_blocks(
    run_id: str,
    saved: SavedArtifact | None,
    result: Innovation1Result | None,
    charts: ChartArtifacts,
) -> list[_Block]:
    blocks: list[_Block] = [ _Heading(2, "3. Innovation 1 - Representation Arms & Accuracy")]
    if saved is None:
        blocks.append(
            _Para(
                "Artifact `innovation1_result.json` was not found in the run directory "
                "or attempts."
            )
        )
        return blocks
    blocks.append(
        _Source(
            run_id=run_id,
            relative_path=saved.relative_path,
            sha256=saved.sha256,
            fields=(
                "arms[].{arm_name,backbone,representation_name,param_count,"
                "trunk_readout_sha256,best_epoch,dev_acc,dev_bce,test_acc,test_bce,"
                "wilson_ci_low,wilson_ci_high}, baseline_vs_best_delta_acc, mcnemar_chi2, "
                "mcnemar_p_value, status"
            ),
        )
    )
    if result is None:
        blocks.append(_Para("Artifact `innovation1_result.json` failed schema validation."))
        return blocks
    blocks.append(
        _table(
            ("Summary field", "Value"),
            [
                ("Cipher", result.cipher_name),
                ("Rounds", str(result.rounds)),
                ("Input difference", result.input_diff_hex),
                ("Selected representation", result.selected_representation),
                ("Baseline vs best delta acc", _fmt(result.baseline_vs_best_delta_acc)),
                ("McNemar chi2", _fmt(result.mcnemar_chi2)),
                ("McNemar p-value", _fmt(result.mcnemar_p_value, digits=6)),
                ("Status", result.status),
            ],
        )
    )
    arm_rows: list[tuple[str, ...]] = []
    for arm in result.arms:
        arm_rows.append(
            (
                arm.arm_name,
                arm.backbone,
                arm.representation_name,
                str(arm.param_count),
                arm.trunk_readout_sha256,
                str(arm.best_epoch),
                _fmt(arm.dev_acc),
                _fmt(arm.dev_bce),
                _fmt(arm.test_acc),
                _fmt(arm.test_bce),
                _fmt(arm.wilson_ci_low),
                _fmt(arm.wilson_ci_high),
            )
        )
    blocks.append(
        _table(
            (
                "Arm",
                "Backbone",
                "Representation",
                "Params",
                "Trunk+readout SHA-256",
                "Best epoch",
                "DEV acc",
                "DEV BCE",
                "TEST acc",
                "TEST BCE",
                "Wilson CI low",
                "Wilson CI high",
            ),
            arm_rows,
        )
    )
    if charts.innovation1_png is not None or charts.innovation1_svg is not None:
        blocks.append(
            _Image(
                png_path=charts.innovation1_png,
                svg_path=charts.innovation1_svg,
                caption=(
                    f"Innovation 1 accuracy curves and final TEST accuracy for "
                    f"{result.cipher_name} (rounds={result.rounds})"
                ),
            )
        )
    return blocks


def _build_innovation2_blocks(
    run_id: str,
    saved: SavedArtifact | None,
    result: Innovation2Result | None,
    charts: ChartArtifacts,
) -> list[_Block]:
    blocks: list[_Block] = [ _Heading(2, "4. Innovation 2 - Near-Random Frontier & Peeling")]
    if saved is None:
        blocks.append(
            _Para(
                "Artifact `innovation2_result.json` was not found in the run directory "
                "or attempts."
            )
        )
        return blocks
    blocks.append(
        _Source(
            run_id=run_id,
            relative_path=saved.relative_path,
            sha256=saved.sha256,
            fields=(
                "frontier_scan[].{rounds,test_acc,test_bce,wilson_ci_low,wilson_ci_high,"
                "is_near_random}, near_random_round, public_unmix_test_acc, "
                "peel_probes[].{peel_rounds,peeler_kind,bit_acc,exact_block_acc,feasible}, "
                "arms[].{arm_name,rounds,peel_rounds,test_acc,test_bce,wilson_ci_low,"
                "wilson_ci_high,peel_exact_acc}, selected_peel_rounds, selected_peeler_kind, status"
            ),
        )
    )
    if result is None:
        blocks.append(_Para("Artifact `innovation2_result.json` failed schema validation."))
        return blocks
    blocks.append(
        _table(
            ("Summary field", "Value"),
            [
                ("Cipher", result.cipher_name),
                ("Input difference", result.input_diff_hex),
                ("Near-random round (r_rand)", str(result.near_random_round)),
                ("Selected peel rounds", str(result.selected_peel_rounds)),
                ("Selected peeler kind", result.selected_peeler_kind or "none"),
                ("Public unmix TEST acc", _optional_float(result.public_unmix_test_acc)),
                ("Status", result.status),
            ],
        )
    )
    frontier_rows: list[tuple[str, ...]] = []
    for point in result.frontier_scan:
        frontier_rows.append(
            (
                str(point.rounds),
                _fmt(point.test_acc),
                _fmt(point.test_bce),
                _fmt(point.wilson_ci_low),
                _fmt(point.wilson_ci_high),
                _bool_text(point.is_near_random),
            )
        )
    blocks.append(
        _table(
            (
                "Rounds",
                "TEST acc",
                "TEST BCE",
                "Wilson CI low",
                "Wilson CI high",
                "Near random",
            ),
            frontier_rows,
        )
    )
    probe_rows: list[tuple[str, ...]] = []
    for probe in result.peel_probes:
        probe_rows.append(
            (
                str(probe.peel_rounds),
                probe.peeler_kind,
                _fmt(probe.bit_acc),
                _fmt(probe.exact_block_acc),
                _bool_text(probe.feasible),
                probe.checkpoint_path,
                probe.checkpoint_sha256,
            )
        )
    blocks.append(
        _table(
            (
                "Peel rounds",
                "Peeler kind",
                "Bit acc",
                "Exact block acc",
                "Feasible",
                "Checkpoint path",
                "Checkpoint SHA-256",
            ),
            probe_rows,
        )
    )
    arm_rows: list[tuple[str, ...]] = []
    for arm in result.arms:
        arm_rows.append(
            (
                arm.arm_name,
                str(arm.rounds),
                str(arm.peel_rounds),
                _fmt(arm.test_acc),
                _fmt(arm.test_bce),
                _fmt(arm.wilson_ci_low),
                _fmt(arm.wilson_ci_high),
                _optional_float(arm.peel_exact_acc),
            )
        )
    blocks.append(
        _table(
            (
                "Arm",
                "Rounds",
                "Peel rounds",
                "TEST acc",
                "TEST BCE",
                "Wilson CI low",
                "Wilson CI high",
                "Peel exact acc",
            ),
            arm_rows,
        )
    )
    if charts.innovation2_frontier_png is not None or charts.innovation2_frontier_svg is not None:
        blocks.append(
            _Image(
                png_path=charts.innovation2_frontier_png,
                svg_path=charts.innovation2_frontier_svg,
                caption=(
                    f"Innovation 2 round frontier scan and recovery accuracy at "
                    f"r_rand={result.near_random_round} for {result.cipher_name}"
                ),
            )
        )
    if charts.innovation2_dynamics_png is not None or charts.innovation2_dynamics_svg is not None:
        blocks.append(
            _Image(
                png_path=charts.innovation2_dynamics_png,
                svg_path=charts.innovation2_dynamics_svg,
                caption=(
                    f"Innovation 2 training dynamics at r_rand={result.near_random_round} "
                    f"for {result.cipher_name}"
                ),
            )
        )
    return blocks


def _build_llm_blocks(llm_summary: str | None) -> list[_Block]:
    if llm_summary is None or not llm_summary.strip():
        return []
    return [
        _Heading(2, "5. LLM Synthesis (summary text only; programmatic tables are authoritative)"),
        _Para(
            "The following text is an LLM-generated summary. It is non-authoritative: all "
            "numeric values in this report come from the deterministic programmatic tables "
            "above and the cited JSON artifacts. If the summary disagrees with a table, the "
            "programmatic table prevails."
        ),
        _LlmSummary(text=llm_summary.strip()),
    ]


def _md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _render_markdown(blocks: list[_Block]) -> str:
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, _Heading):
            parts.append(f"{'#' * block.level} {block.text}\n\n")
        elif isinstance(block, _Para):
            parts.append(f"{block.text}\n\n")
        elif isinstance(block, _Source):
            parts.append(
                f"> Source: run_id=`{block.run_id}` | JSON=`{block.relative_path}` | "
                f"sha256=`{block.sha256}` | fields=`{block.fields}`\n\n"
            )
        elif isinstance(block, _Table):
            lines = [
                "| " + " | ".join(_md_cell(cell) for cell in block.headers) + " |",
                "| " + " | ".join("---" for _ in block.headers) + " |",
            ]
            for row in block.rows:
                lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
            parts.append("\n".join(lines) + "\n\n")
        elif isinstance(block, _Image):
            png_name = Path(block.png_path).name if block.png_path is not None else None
            svg_name = Path(block.svg_path).name if block.svg_path is not None else None
            lines = []
            if png_name is not None:
                lines.append(f"![{block.caption}]({png_name})")
            if svg_name is not None:
                lines.append(f"Vector figure: [{svg_name}]({svg_name})")
            if lines:
                lines.append(f"*{block.caption}*")
                parts.append("\n\n".join(lines) + "\n\n")
        elif isinstance(block, _LlmSummary):
            parts.append(block.text + "\n\n")
    return "".join(parts).rstrip() + "\n"


def _embed_chart_html(block: _Image) -> str:
    if block.png_path is not None:
        png_file = Path(block.png_path)
        try:
            encoded = base64.b64encode(png_file.read_bytes()).decode("ascii")
        except OSError:
            encoded = ""
        if encoded:
            svg_name = Path(block.svg_path).name if block.svg_path is not None else None
            vector_note = (
                f' <a href="{html.escape(svg_name)}">{html.escape(svg_name)}</a>'
                if svg_name is not None
                else ""
            )
            return (
                '<figure>'
                f'<img alt="{html.escape(block.caption)}" '
                f'src="data:image/png;base64,{encoded}">'
                f"<figcaption>{html.escape(block.caption)}{vector_note}</figcaption>"
                "</figure>"
            )
    if block.svg_path is not None:
        svg_file = Path(block.svg_path)
        try:
            svg_text = svg_file.read_text(encoding="utf-8")
        except OSError:
            svg_text = ""
        if svg_text:
            svg_inline = _XML_PROLOG_RE.sub("", svg_text, count=1).strip()
            return (
                '<figure>'
                f'<div class="chart-svg">{svg_inline}</div>'
                f"<figcaption>{html.escape(block.caption)}</figcaption>"
                "</figure>"
            )
    return f"<p><em>Chart unavailable: {html.escape(block.caption)}</em></p>"


def _render_html(blocks: list[_Block], run_id: str) -> str:
    body: list[str] = []
    for block in blocks:
        if isinstance(block, _Heading):
            level = min(max(block.level, 1), 6)
            body.append(f"<h{level}>{html.escape(block.text)}</h{level}>")
        elif isinstance(block, _Para):
            body.append(f"<p>{html.escape(block.text)}</p>")
        elif isinstance(block, _Source):
            body.append(
                '<p class="source">Source: run_id=<code>'
                f"{html.escape(block.run_id)}</code> | JSON=<code>"
                f"{html.escape(block.relative_path)}</code> | sha256=<code>"
                f"{html.escape(block.sha256)}</code> | fields=<code>"
                f"{html.escape(block.fields)}</code></p>"
            )
        elif isinstance(block, _Table):
            header_cells = "".join(
                f"<th>{html.escape(cell)}</th>" for cell in block.headers
            )
            row_html: list[str] = []
            for row in block.rows:
                cells = "".join(f"<td>{html.escape(cell)}</td>" for cell in row)
                row_html.append(f"<tr>{cells}</tr>")
            body.append(
                "<table><thead><tr>"
                + header_cells
                + "</tr></thead><tbody>"
                + "".join(row_html)
                + "</tbody></table>"
            )
        elif isinstance(block, _Image):
            body.append(_embed_chart_html(block))
        elif isinstance(block, _LlmSummary):
            body.append(f'<div class="llm-summary">{html.escape(block.text)}</div>')
    style = (
        "body{font-family:DejaVu Sans,Arial,Helvetica,sans-serif;margin:24px;"
        "color:#1a1a1a;line-height:1.45;}"
        "h1{font-size:1.6rem;}h2{font-size:1.25rem;margin-top:1.6rem;"
        "border-bottom:1px solid #dddddd;padding-bottom:4px;}"
        "table{border-collapse:collapse;margin:10px 0 18px 0;font-size:0.86rem;}"
        "th,td{border:1px solid #cccccc;padding:4px 7px;text-align:left;"
        "vertical-align:top;word-break:break-word;}"
        "th{background:#f2f4f7;}"
        "code{background:#f5f5f5;padding:1px 4px;border-radius:3px;font-size:0.85em;}"
        ".source{color:#555555;font-size:0.82rem;background:#fafafa;"
        "border-left:3px solid #bbbbbb;padding:4px 8px;}"
        "figure{margin:16px 0;}figure img,.chart-svg svg{max-width:100%;height:auto;}"
        "figcaption{font-size:0.84rem;color:#555555;}"
        ".llm-summary{white-space:pre-wrap;background:#fffaf0;border:1px solid #e6d9b8;"
        "padding:10px 12px;border-radius:4px;}"
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>Cipher Agent Report - {html.escape(run_id)}</title>\n"
        f"<style>{style}</style>\n</head>\n<body>\n"
        + "\n".join(body)
        + "\n</body>\n</html>\n"
    )


def render_report(
    run_dir: Path,
    out_dir: Path,
    *,
    llm_summary: str | None = None,
) -> ReportArtifacts:
    """Render read-only charts and an evidence-bound Markdown/HTML report."""
    run_path = Path(run_dir)
    out_path = Path(out_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_path}")
    if llm_summary is not None:
        assert_no_runtime_secrets(llm_summary)

    charts = render_all_charts(run_path, out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest_saved = load_artifact(run_path, "manifest.json")
    manifest_payload = manifest_saved.payload if manifest_saved is not None else None
    run_id = _resolve_run_id(run_path, manifest_payload)

    saved_verified = load_artifact(run_path, "verified_cipher.json")
    saved_diag = load_artifact(run_path, "topology_diagnosis.json")
    saved_i1 = load_artifact(run_path, "innovation1_result.json")
    saved_i2 = load_artifact(run_path, "innovation2_result.json")

    provenance: dict[str, str] = {}
    for saved in (manifest_saved, saved_verified, saved_diag, saved_i1, saved_i2):
        if saved is not None:
            provenance[saved.relative_path] = saved.sha256

    warnings: list[str] = []
    artifact = (
        _validate_saved(saved_verified, VerifiedCipherArtifact, warnings)
        if saved_verified is not None
        else None
    )
    diagnosis = (
        _validate_saved(saved_diag, TopologyDiagnosis, warnings)
        if saved_diag is not None
        else None
    )
    innovation1 = (
        _validate_saved(saved_i1, Innovation1Result, warnings) if saved_i1 is not None else None
    )
    innovation2 = (
        _validate_saved(saved_i2, Innovation2Result, warnings) if saved_i2 is not None else None
    )

    blocks: list[_Block] = []
    blocks.extend(_build_overview_blocks(run_id, run_path, provenance, warnings))
    blocks.extend(_build_cipher_blocks(run_id, saved_verified, artifact))
    blocks.extend(_build_topology_blocks(run_id, saved_diag, diagnosis))
    blocks.extend(_build_innovation1_blocks(run_id, saved_i1, innovation1, charts))
    blocks.extend(_build_innovation2_blocks(run_id, saved_i2, innovation2, charts))
    if saved_i1 is None and saved_i2 is None:
        blocks.append(
            _Para(
                "No accuracy charts were generated because neither innovation1_result.json "
                "nor innovation2_result.json is present."
            )
        )
    blocks.extend(_build_llm_blocks(llm_summary))

    markdown_text = _render_markdown(blocks)
    html_text = _render_html(blocks, run_id)
    assert_no_runtime_secrets(markdown_text)
    assert_no_runtime_secrets(html_text)

    markdown_path = out_path / "report.md"
    html_path = out_path / "report.html"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(html_text, encoding="utf-8")

    return ReportArtifacts(
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        charts=charts,
        provenance_sha256=provenance,
    )
