"""Strictly read-only accuracy curve chart generation for saved run artifacts.

This module never imports PyTorch, cipher execution modules, or training code.
Every plotted number is loaded from persisted JSON artifacts under a run
directory (``manifest.json`` and the latest valid ``attempts/<n>/*.json``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from cipher_agent.schemas.experiment import (
    Innovation1Result,
    Innovation2ArmResult,
    Innovation2Result,
)
from cipher_agent.schemas.representation import TopologyDiagnosis

_ATTEMPT_DIR_RE = re.compile(r"[0-9]{3,}")


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    try:
        return path.is_dir() and os.access(path, os.W_OK | os.X_OK)
    except OSError:
        return False


def _ensure_writable_mpl_config_dir() -> str:
    """Ensure ``MPLCONFIGDIR`` points at a writable directory before matplotlib import."""
    configured = os.environ.get("MPLCONFIGDIR")
    if configured:
        configured_path = Path(configured).expanduser()
        if _is_writable_dir(configured_path):
            return str(configured_path)
    fallback = Path(tempfile.gettempdir()) / "cipher-agent-mplconfig"
    if _is_writable_dir(fallback):
        os.environ["MPLCONFIGDIR"] = str(fallback)
        return str(fallback)
    created = Path(tempfile.mkdtemp(prefix="cipher-agent-mplconfig-"))
    os.environ["MPLCONFIGDIR"] = str(created)
    return str(created)


_MPL_CONFIG_DIR = _ensure_writable_mpl_config_dir()

import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["svg.fonttype"] = "path"

_PALETTE = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)
_PNG_DPI = 160


class SavedArtifact(BaseModel):
    """A validated-on-read JSON artifact located inside a run directory."""

    model_config = ConfigDict(extra="forbid")

    relative_path: str
    sha256: str
    payload: dict[str, Any]


class ChartArtifacts(BaseModel):
    """Paths to chart files rendered from saved run artifacts."""

    model_config = ConfigDict(extra="forbid")

    innovation1_png: str | None = None
    innovation1_svg: str | None = None
    innovation2_frontier_png: str | None = None
    innovation2_frontier_svg: str | None = None
    innovation2_dynamics_png: str | None = None
    innovation2_dynamics_svg: str | None = None


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    return cast(dict[str, Any], raw)


def _manifest_entries(run_dir: Path) -> dict[str, tuple[str, int]] | None:
    manifest = _read_json_dict(run_dir / "manifest.json")
    if manifest is None:
        return None
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        return {}
    entries: dict[str, tuple[str, int]] = {}
    for entry in artifacts.values():
        if not isinstance(entry, dict):
            continue
        rel_path = entry.get("path")
        sha = entry.get("sha256")
        size = entry.get("size")
        if isinstance(rel_path, str) and isinstance(sha, str) and isinstance(size, int):
            entries[rel_path] = (sha, size)
    return entries


def _attempt_dirs_desc(run_dir: Path) -> list[Path]:
    attempts_dir = run_dir / "attempts"
    if not attempts_dir.is_dir():
        return []
    dirs = [
        entry
        for entry in attempts_dir.iterdir()
        if entry.is_dir() and _ATTEMPT_DIR_RE.fullmatch(entry.name)
    ]
    dirs.sort(key=lambda path: int(path.name), reverse=True)
    return dirs


def load_artifact(run_dir: Path, filename: str) -> SavedArtifact | None:
    """Load the latest valid copy of ``filename`` from ``run_dir`` read-only.

    Candidate locations are checked in order: ``attempts/<n>/`` from highest
    ``n`` down to lowest, then the run directory root. A candidate recorded in
    ``manifest.json`` is accepted only when its SHA-256 and byte size match the
    manifest entry; unmanifested files are accepted when they parse as a JSON
    object. Corrupted or schema-invalid candidates are skipped.
    """
    run_path = Path(run_dir)
    if not run_path.is_dir():
        return None
    if not filename or Path(filename).name != filename or filename in {".", ".."}:
        return None
    manifest = _manifest_entries(run_path)
    candidates: list[tuple[Path, str]] = []
    for attempt_dir in _attempt_dirs_desc(run_path):
        candidate = attempt_dir / filename
        if candidate.is_file():
            candidates.append((candidate, candidate.relative_to(run_path).as_posix()))
    root_candidate = run_path / filename
    if root_candidate.is_file():
        candidates.append((root_candidate, root_candidate.relative_to(run_path).as_posix()))
    for path, rel_posix in candidates:
        try:
            data = path.read_bytes()
        except OSError:
            continue
        sha = hashlib.sha256(data).hexdigest()
        if manifest is not None:
            recorded = manifest.get(rel_posix)
            if recorded is not None:
                recorded_sha, recorded_size = recorded
                if recorded_sha != sha or recorded_size != len(data):
                    continue
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(parsed, dict):
            continue
        return SavedArtifact(
            relative_path=rel_posix,
            sha256=sha,
            payload=cast(dict[str, Any], parsed),
        )
    return None


def _style_axis(ax: Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)


def _accuracy_bounds(values: list[float]) -> tuple[float, float]:
    low = min([0.5, *values]) - 0.03
    high = max([0.5, *values]) + 0.03
    return max(0.0, low), min(1.0, high)


def _save_figure(fig: Figure, out_dir: Path, stem: str) -> tuple[str, str]:
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.tight_layout()
    fig.savefig(png_path, format="png", dpi=_PNG_DPI, bbox_inches="tight")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    return str(png_path), str(svg_path)


def _render_innovation1_chart(run_dir: Path, out_dir: Path) -> tuple[str, str] | None:
    saved = load_artifact(run_dir, "innovation1_result.json")
    if saved is None:
        return None
    try:
        result = Innovation1Result.model_validate(saved.payload)
    except ValidationError:
        return None
    if not result.arms:
        return None

    cov_k3_by_rep: dict[str, float] = {}
    saved_diag = load_artifact(run_dir, "topology_diagnosis.json")
    if saved_diag is not None:
        try:
            diagnosis = TopologyDiagnosis.model_validate(saved_diag.payload)
        except ValidationError:
            diagnosis = None
        if diagnosis is not None:
            for candidate in diagnosis.candidates:
                if candidate.cov_score is not None:
                    cov_k3_by_rep[candidate.name] = candidate.cov_score.cov_k3

    fig = plt.figure(figsize=(12.5, 5.0))
    try:
        ax_curve = fig.add_subplot(1, 2, 1)
        _style_axis(ax_curve)
        curve_values: list[float] = []
        for index, arm in enumerate(result.arms):
            if not arm.learning_curve:
                continue
            epochs = [point.epoch for point in arm.learning_curve]
            dev_acc = [point.dev_acc for point in arm.learning_curve]
            curve_values.extend(dev_acc)
            ax_curve.plot(
                epochs,
                dev_acc,
                marker="o",
                linewidth=1.8,
                color=_PALETTE[index % len(_PALETTE)],
                label=f"{arm.arm_name} ({arm.backbone})",
            )
        ax_curve.axhline(0.5, color="#666666", linestyle="--", linewidth=0.9, label="Chance (0.50)")
        low, high = _accuracy_bounds(curve_values if curve_values else [0.5])
        ax_curve.set_ylim(low, high)
        ax_curve.set_xlabel("Epoch")
        ax_curve.set_ylabel("DEV accuracy")
        ax_curve.set_title("Innovation 1: DEV accuracy by epoch")
        if curve_values:
            ax_curve.legend(fontsize=7.5, loc="best", framealpha=0.9)
        else:
            ax_curve.text(
                0.5,
                0.5,
                "No learning-curve points saved",
                transform=ax_curve.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="#555555",
            )

        ax_bar = fig.add_subplot(1, 2, 2)
        _style_axis(ax_bar)
        positions = list(range(len(result.arms)))
        heights = [arm.test_acc for arm in result.arms]
        lower_err = [max(0.0, arm.test_acc - arm.wilson_ci_low) for arm in result.arms]
        upper_err = [max(0.0, arm.wilson_ci_high - arm.test_acc) for arm in result.arms]
        bar_colors = [_PALETTE[index % len(_PALETTE)] for index in positions]
        ax_bar.bar(
            positions,
            heights,
            yerr=[lower_err, upper_err],
            capsize=4,
            color=bar_colors,
            edgecolor="#333333",
            linewidth=0.8,
        )
        ax_bar.axhline(0.5, color="#666666", linestyle="--", linewidth=0.9, label="Chance (0.50)")
        tick_labels: list[str] = []
        for index, arm in enumerate(result.arms):
            cov_k3 = cov_k3_by_rep.get(arm.representation_name)
            cov_text = f"Cov_k3={cov_k3:.2f}" if cov_k3 is not None else "Cov_k3=n/a"
            tick_labels.append(f"{arm.arm_name}\n{cov_text}")
            ax_bar.text(
                index,
                min(1.0, arm.wilson_ci_high) + 0.012,
                f"{arm.test_acc:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax_bar.set_xticks(positions)
        ax_bar.set_xticklabels(tick_labels, fontsize=7.5)
        test_values = [arm.test_acc for arm in result.arms]
        bar_low, bar_high = _accuracy_bounds(test_values)
        ax_bar.set_ylim(bar_low, min(1.05, bar_high + 0.06))
        ax_bar.set_ylabel("Final TEST accuracy")
        ax_bar.set_title("Innovation 1: final TEST accuracy (Wilson 95% CI)")
        ax_bar.legend(fontsize=8, loc="best", framealpha=0.9)

        fig.suptitle(
            f"Innovation 1 accuracy overview - cipher {result.cipher_name}, "
            f"rounds={result.rounds}, selected={result.selected_representation}",
            fontsize=10.5,
        )
        return _save_figure(fig, out_dir, "innovation1_accuracy")
    finally:
        plt.close(fig)


def _select_round_arms(result: Innovation2Result) -> list[Innovation2ArmResult]:
    if result.near_random_round > 0:
        matched = [arm for arm in result.arms if arm.rounds == result.near_random_round]
        if matched:
            return matched
    return list(result.arms)


def _render_innovation2_frontier_chart(
    run_dir: Path, out_dir: Path
) -> tuple[str, str] | None:
    saved = load_artifact(run_dir, "innovation2_result.json")
    if saved is None:
        return None
    try:
        result = Innovation2Result.model_validate(saved.payload)
    except ValidationError:
        return None
    if not result.frontier_scan:
        return None

    points = sorted(result.frontier_scan, key=lambda point: point.rounds)
    rounds = [point.rounds for point in points]
    accs = [point.test_acc for point in points]
    lows = [point.wilson_ci_low for point in points]
    highs = [point.wilson_ci_high for point in points]

    fig = plt.figure(figsize=(12.5, 5.0))
    try:
        ax_scan = fig.add_subplot(1, 2, 1)
        _style_axis(ax_scan)
        ax_scan.fill_between(
            rounds,
            lows,
            highs,
            color=_PALETTE[0],
            alpha=0.18,
            label="Wilson 95% CI",
        )
        ax_scan.plot(
            rounds,
            accs,
            marker="o",
            linewidth=1.8,
            color=_PALETTE[0],
            label="Direct distinguisher TEST accuracy",
        )
        near_points = [point for point in points if point.is_near_random]
        if near_points:
            ax_scan.scatter(
                [point.rounds for point in near_points],
                [point.test_acc for point in near_points],
                marker="x",
                s=55,
                linewidths=1.8,
                color=_PALETTE[3],
                zorder=5,
                label="Near-random points",
            )
        ax_scan.axhline(0.5, color="#666666", linestyle="--", linewidth=0.9, label="Chance (0.50)")
        if result.near_random_round > 0:
            ax_scan.axvline(
                result.near_random_round,
                color=_PALETTE[3],
                linestyle=":",
                linewidth=1.4,
                label=f"r_rand = {result.near_random_round}",
            )
        ax_bar = fig.add_subplot(1, 2, 2)
        _style_axis(ax_bar)
        selected_arms = _select_round_arms(result)
        labels: list[str] = []
        values: list[float] = []
        lower_err: list[float] = []
        upper_err: list[float] = []
        for arm in selected_arms:
            label = f"{arm.arm_name}\nrounds={arm.rounds}"
            if arm.peel_exact_acc is not None:
                label += f"\npeel_exact={arm.peel_exact_acc:.3f}"
            labels.append(label)
            values.append(arm.test_acc)
            lower_err.append(max(0.0, arm.test_acc - arm.wilson_ci_low))
            upper_err.append(max(0.0, arm.wilson_ci_high - arm.test_acc))
        has_unmix_arm = any("unmix" in arm.arm_name.lower() for arm in result.arms)
        if result.public_unmix_test_acc is not None and not has_unmix_arm:
            labels.append("Public-Unmix\nzero-key baseline")
            values.append(result.public_unmix_test_acc)
            lower_err.append(0.0)
            upper_err.append(0.0)
        if result.near_random_round > 0 and values:
            spread = 0.32
            count = len(values)
            offsets = [
                0.0 if count == 1 else -spread / 2 + spread * i / (count - 1)
                for i in range(count)
            ]
            for index, value in enumerate(values):
                ax_scan.scatter(
                    result.near_random_round + offsets[index],
                    value,
                    marker="D",
                    s=42,
                    color=_PALETTE[index % len(_PALETTE)],
                    edgecolors="#222222",
                    linewidths=0.6,
                    zorder=6,
                    label="Scheme recovery at r_rand" if index == 0 else None,
                )
        low, high = _accuracy_bounds(accs + lows + highs + values)
        ax_scan.set_ylim(low, high)
        ax_scan.set_xticks(rounds)
        ax_scan.set_xlabel("Cipher rounds")
        ax_scan.set_ylabel("Direct distinguisher TEST accuracy")
        ax_scan.set_title("Innovation 2: round frontier scan")
        ax_scan.legend(fontsize=7.0, loc="best", framealpha=0.9)

        if values:
            positions = list(range(len(values)))
            colors = [_PALETTE[index % len(_PALETTE)] for index in positions]
            ax_bar.bar(
                positions,
                values,
                yerr=[lower_err, upper_err],
                capsize=4,
                color=colors,
                edgecolor="#333333",
                linewidth=0.8,
            )
            ax_bar.axhline(
                0.5, color="#666666", linestyle="--", linewidth=0.9, label="Chance (0.50)"
            )
            for index, value in enumerate(values):
                ax_bar.text(
                    index,
                    min(1.0, value + upper_err[index]) + 0.012,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
            ax_bar.set_xticks(positions)
            ax_bar.set_xticklabels(labels, fontsize=7.0)
            bar_low, bar_high = _accuracy_bounds(values)
            ax_bar.set_ylim(bar_low, min(1.05, bar_high + 0.06))
            ax_bar.legend(fontsize=8, loc="best", framealpha=0.9)
        else:
            ax_bar.text(
                0.5,
                0.5,
                "No recovery arms saved",
                transform=ax_bar.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="#555555",
            )
        r_label = str(result.near_random_round) if result.near_random_round > 0 else "n/a"
        ax_bar.set_ylabel("Recovery TEST accuracy")
        ax_bar.set_title(f"Innovation 2: schemes at r_rand = {r_label}")

        fig.suptitle(
            f"Innovation 2 round frontier and recovery - cipher {result.cipher_name}, "
            f"r_rand={r_label}",
            fontsize=10.5,
        )
        return _save_figure(fig, out_dir, "innovation2_frontier")
    finally:
        plt.close(fig)


def _render_innovation2_dynamics_chart(
    run_dir: Path, out_dir: Path
) -> tuple[str, str] | None:
    saved = load_artifact(run_dir, "innovation2_result.json")
    if saved is None:
        return None
    try:
        result = Innovation2Result.model_validate(saved.payload)
    except ValidationError:
        return None
    selected_arms = [arm for arm in _select_round_arms(result) if arm.learning_curve]
    if not selected_arms:
        return None

    has_peel_curve = any(
        point.peel_exact_acc is not None
        for arm in selected_arms
        for point in arm.learning_curve
    )
    if has_peel_curve:
        fig = plt.figure(figsize=(12.5, 5.0))
    else:
        fig = plt.figure(figsize=(8.0, 5.0))
    try:
        ax_acc = fig.add_subplot(1, 2, 1) if has_peel_curve else fig.add_subplot(1, 1, 1)
        _style_axis(ax_acc)
        acc_values: list[float] = []
        for index, arm in enumerate(selected_arms):
            epochs = [point.epoch for point in arm.learning_curve]
            dev_acc = [point.dev_acc for point in arm.learning_curve]
            acc_values.extend(dev_acc)
            ax_acc.plot(
                epochs,
                dev_acc,
                marker="o",
                linewidth=1.8,
                color=_PALETTE[index % len(_PALETTE)],
                label=arm.arm_name,
            )
        ax_acc.axhline(0.5, color="#666666", linestyle="--", linewidth=0.9, label="Chance (0.50)")
        low, high = _accuracy_bounds(acc_values)
        ax_acc.set_ylim(low, high)
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Validation accuracy")
        r_label = str(result.near_random_round) if result.near_random_round > 0 else "n/a"
        ax_acc.set_title(f"Innovation 2: validation accuracy at r_rand = {r_label}")
        ax_acc.legend(fontsize=7.5, loc="best", framealpha=0.9)

        if has_peel_curve:
            ax_peel = fig.add_subplot(1, 2, 2)
            _style_axis(ax_peel)
            peel_values: list[float] = []
            for index, arm in enumerate(selected_arms):
                peel_points: list[tuple[int, float]] = []
                for point in arm.learning_curve:
                    if point.peel_exact_acc is not None:
                        peel_points.append((point.epoch, point.peel_exact_acc))
                if not peel_points:
                    continue
                epochs = [item[0] for item in peel_points]
                peel_exact = [item[1] for item in peel_points]
                peel_values.extend(peel_exact)
                ax_peel.plot(
                    epochs,
                    peel_exact,
                    marker="s",
                    linewidth=1.8,
                    color=_PALETTE[index % len(_PALETTE)],
                    label=arm.arm_name,
                )
            ax_peel.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
            ax_peel.set_ylim(0.0, min(1.05, max([0.0, *peel_values]) + 0.08))
            ax_peel.set_xlabel("Epoch")
            ax_peel.set_ylabel("Peel exact block accuracy")
            ax_peel.set_title("Innovation 2: peeled exact-block accuracy drift")
            ax_peel.legend(fontsize=7.5, loc="best", framealpha=0.9)

        fig.suptitle(
            f"Innovation 2 training dynamics - cipher {result.cipher_name}, "
            f"r_rand={r_label}",
            fontsize=10.5,
        )
        return _save_figure(fig, out_dir, "innovation2_dynamics")
    finally:
        plt.close(fig)


def render_all_charts(run_dir: Path, out_dir: Path) -> ChartArtifacts:
    """Render all available accuracy charts from saved JSON artifacts read-only."""
    run_path = Path(run_dir)
    out_path = Path(out_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_path}")
    _ensure_writable_mpl_config_dir()
    matplotlib.use("Agg", force=True)
    out_path.mkdir(parents=True, exist_ok=True)

    artifacts = ChartArtifacts()
    innovation1 = _render_innovation1_chart(run_path, out_path)
    if innovation1 is not None:
        artifacts.innovation1_png, artifacts.innovation1_svg = innovation1
    frontier = _render_innovation2_frontier_chart(run_path, out_path)
    if frontier is not None:
        artifacts.innovation2_frontier_png, artifacts.innovation2_frontier_svg = frontier
    dynamics = _render_innovation2_dynamics_chart(run_path, out_path)
    if dynamics is not None:
        artifacts.innovation2_dynamics_png, artifacts.innovation2_dynamics_svg = dynamics
    return artifacts
