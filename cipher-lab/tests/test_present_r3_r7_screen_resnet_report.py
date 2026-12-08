"""Artificial saved-report checks for the R3-screen ResNet comparison.

No real key, ciphertext, historical weight or scientific fit is read. The
fixtures imitate the public aggregate snapshot that the owner saves, including
the historical MLP reference copied into the new recipe.
"""

from __future__ import annotations

import ast
import copy
import json
from math import log, sqrt
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_r7_screen import (
    report as shared_report,
)
from cipher_lab_plugins.direct_block.present_r3_r7_screen import (
    score,
)
from cipher_lab_plugins.direct_block.present_r3_r7_screen_resnet import report
from numpy.typing import NDArray

_ARMS = ("baseline", "screened")
_MISSING = object()
_REFERENCE_ID = "innovation2-present-r3-r7-screen-20261208"
_REFERENCE_SHA = "6ea26dd7137dcd562cd600d405a49a5c9ba0418ca13e9dba9f8d64e1793a9584"


def _labels(rows: int = 64) -> NDArray[np.uint8]:
    return (np.arange(rows, dtype=np.uint32) % 2).astype(np.uint8).reshape(-1, 1)


def _class_logits(
    labels: NDArray[np.uint8], correct: bool | NDArray[np.bool_]
) -> NDArray[np.float32]:
    expected = np.broadcast_to(np.asarray(correct, dtype=np.bool_), (len(labels),))
    positive = labels[:, 0] == 1
    sign = np.where(expected == positive, 1.0, -1.0)
    return sign.astype(np.float32).reshape(-1, 1)


def _radius(rows: int) -> float:
    return sqrt(2 * log(40) / rows)


def _result() -> dict[str, object]:
    labels = _labels()
    baseline_correct = np.array([True] * 32 + [False] * 32, dtype=np.bool_)
    return score.test(
        labels,
        _class_logits(labels, baseline_correct),
        _class_logits(labels, True),
    )


def _reference_metrics() -> dict[str, dict[str, object]]:
    labels = _labels()
    return {
        "baseline": score.measure(
            labels, _class_logits(labels, np.array([True] * 30 + [False] * 34))
        ),
        "screened": score.measure(
            labels, _class_logits(labels, np.array([True] * 40 + [False] * 24))
        ),
    }


def _reference() -> dict[str, object]:
    return {
        "run_id": _REFERENCE_ID,
        "run_sha256": _REFERENCE_SHA,
        "arms": _reference_metrics(),
        "test_endpoints_sha256": "3" * 64,
    }


def _screening() -> dict[str, object]:
    return {
        "classes": {
            "positive": {
                "candidates": 17_408,
                "correct_endpoints": 34_200,
                "correct_pairs": 17_000,
                "consistent_r7_pairs": 17_000,
                "baseline_selected": 16_384,
                "screened_selected": 16_384,
                "selected_overlap": 16_200,
            },
            "negative": {
                "candidates": 17_408,
                "correct_endpoints": 34_600,
                "correct_pairs": 17_200,
                "consistent_r7_pairs": 17_200,
                "baseline_selected": 16_384,
                "screened_selected": 16_384,
                "selected_overlap": 16_250,
            },
        },
        "train_endpoints_sha256": {"baseline": "b" * 64, "screened": "c" * 64},
        "candidate_endpoints_sha256": "d" * 64,
    }


def _panel_audit() -> dict[str, object]:
    return {
        "key_id": "K01",
        "key_batch_sha256": "e" * 64,
        "split_seed": 2026120812,
        "split_domain": "cipher-lab/present80/r3-r7-screen/v1",
        "split_rows": {"train": 32_768, "dev": 64, "test": 64},
        "train_candidates": 34_816,
        "difference": 0xD00000,
        "rounds": 7,
        "cipher_bits": 128,
        "kat_blocks": 24,
        "split_endpoints_sha256": {"train": "d" * 64, "dev": "2" * 64, "test": "3" * 64},
    }


def _metrics(rows: int = 64) -> dict[str, object]:
    labels = _labels(rows)
    return score.measure(labels, _class_logits(labels, True))


def _work() -> dict[str, int]:
    units = (
        "fits",
        "train_presentations",
        "dev_forward_pairs",
        "test_forward_pairs",
        "frozen_predictor_endpoints",
        "reference_r3_blocks",
        "direct_r7_blocks",
        "resumed_r7_blocks",
        "kat_blocks",
    )
    values: dict[str, int] = {}
    for unit in units:
        values[f"attempted_{unit}"] = 3
        values[f"completed_{unit}"] = 2
    return values


def _arm(*, fitted: bool = True, dev: bool = True) -> dict[str, object]:
    arm: dict[str, object] = {
        "slot": "baseline",
        "epochs_completed": 20 if fitted else 3,
        "fit_attempted": True,
        "fit_completed": fitted,
        "best_reloaded": fitted,
        "selected": {
            "epoch": 20,
            "step": 2560,
            "train_bce": 0.4,
            "ref": "model/baseline.pt",
            "sha256": "f" * 64,
        },
        "train": [
            {"epoch": 1, "step": 128, "train_bce": 0.7},
            {"epoch": 20, "step": 2560, "train_bce": 0.4},
        ],
    }
    if dev:
        arm["dev"] = _metrics()
    return arm


def _saved(
    test: dict[str, object] | None = None,
    *,
    status: str = "SUCCEEDED",
    phase: str = "COMPLETE",
    screening: dict[str, object] | None = None,
    panel_audit: dict[str, object] | None = None,
    arms: dict[str, object] | None = None,
    recipe: dict[str, object] | None = None,
    reference: object = _MISSING,
) -> dict[str, Any]:
    baseline, screened = _arm(), _arm()
    screened["slot"] = "screened"
    fits = {"baseline": baseline, "screened": screened}
    saved: dict[str, Any] = {
        "schema": 2,
        "run_id": "innovation2-present-r3-r7-screen-resnet-20261208",
        "run_ref": "data/innovation2-present-r3-r7-screen-resnet-20261208/run.json",
        "run_sha256": "a" * 64,
        "status": status,
        "summary": {
            "phase": phase,
            "reason": None if status == "SUCCEEDED" else "FIT_FAILED",
            "test_admitted": status == "SUCCEEDED" and phase == "COMPLETE",
            "public_kat": "PASSED",
            "screening": screening if screening is not None else _screening(),
            "panel_audit": panel_audit if panel_audit is not None else _panel_audit(),
            "arms": arms if arms is not None else fits,
            "work": _work(),
        },
        "recipe": recipe
        if recipe is not None
        else {
            "method": "direct-block-present80-r3-r7-screen-resnet-v1",
            "cipher": "PRESENT-80",
            "rounds": 7,
            "key_id": "K01",
            "epochs": 20,
            "train_candidates": 34_816,
            "split_rows": {"train": 32_768, "dev": 64, "test": 64},
            "source_binding": {
                "predictor": {
                    "run_id": "fixture-absolute-r3",
                    "ref": "model/fixture-r3.pt",
                    "sha256": "9" * 64,
                    "checkpoint_identity": "fixture/r3/e100",
                    "rounds": 3,
                    "slot": "predicted",
                    "path_env": "FIXTURE_R3",
                }
            },
        },
        "counts": {
            "completed_forward_rows": 1234,
            "attempted_forward_rows": 1300,
            "completed_real_blocks": 2000,
            "attempted_real_blocks": 2100,
            "completed_optimizer_updates": 5120,
            "attempted_optimizer_updates": 5120,
            "completed_null_words": 0,
            "attempted_null_words": 0,
            "wall_elapsed_seconds": 1.5,
            "cpu_elapsed_seconds": 1.25,
        },
    }
    if test is not None:
        cast(dict[str, object], saved["summary"])["test"] = test
    if reference is not _MISSING:
        cast(dict[str, object], saved["recipe"])["mlp_reference"] = reference
    return saved


def _set(record: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    target: dict[str, Any] = record
    for field in path[:-1]:
        target = cast(dict[str, Any], target[field])
    target[path[-1]] = value


def test_shared_default_rendering_stays_mlp_and_accepts_narrow_overrides() -> None:
    saved = _saved(_result())
    default = shared_report.report_files(saved)
    assert (
        shared_report.report_files(saved, title=None, model_description=None, mlp_reference=None)
        == default
    )
    text = default["report.md"].decode()
    assert "33,153" in text
    assert "128→128→128→1" in text
    assert "历史 MLP" not in text
    assert "自定义模型" not in text

    custom = shared_report.report_files(
        saved, title="自定义标题", model_description="自定义模型描述", mlp_reference=_reference()
    )
    for name in ("report.md", "index.html"):
        rendered = custom[name].decode()
        assert "自定义标题" in rendered
        assert "自定义模型描述" in rendered
        assert "历史 MLP" in rendered
        assert "128→128→128→1" not in rendered
        assert "46.8750%" in rendered
        assert "62.5000%" in rendered
        assert "+3.1250 百分点" in rendered
        assert "+37.5000 百分点" in rendered
    assert custom["source.json"] == default["source.json"]


def test_resnet_report_binds_raw_run_and_renders_both_arms_with_reference() -> None:
    saved = _saved(_result(), reference=_reference())
    before = copy.deepcopy(saved)
    files = report.report_files(saved)
    assert set(files) == {"report.md", "index.html", "source.json"}
    assert json.loads(files["source.json"]) == {
        "schema": 1,
        "run_id": "innovation2-present-r3-r7-screen-resnet-20261208",
        "run_ref": "data/innovation2-present-r3-r7-screen-resnet-20261208/run.json",
        "run_sha256": "a" * 64,
    }
    _radius(64)
    reference = _reference_metrics()
    for name in ("report.md", "index.html"):
        text = files[name].decode()
        for expected in (
            "1D ResNet",
            "32,817",
            "ResNet",
            "同面板",
            "历史 MLP",
            _REFERENCE_ID,
            _REFERENCE_SHA,
            "3" * 64,
            "50.0000%",
            "100.0000%",
            f"{cast(float, reference['baseline']['accuracy']):.4%}",
            f"{cast(float, reference['screened']['accuracy']):.4%}",
            f"{cast(float, reference['baseline']['bce']):.8g}",
            f"{cast(float, reference['screened']['bce']):.8g}",
            "+3.1250 百分点",
            "+37.5000 百分点",
            "screened − baseline",
            "正类（固定差分）",
            "负类（排除该差分）",
        ):
            assert expected in text, (name, expected)
        assert "128→128→128→1" not in text
        assert "33,153" not in text
        assert "TEST 未提交" not in text
    assert saved == before


def test_resnet_failure_does_not_require_reference_test_timing_or_test_results() -> None:
    saved = _saved(
        None,
        status="FAILED",
        phase="FIT",
        reference={**_reference(), "test_endpoints_sha256": "4" * 64},
    )
    files = report.report_files(saved)
    for name in ("report.md", "index.html"):
        text = files[name].decode()
        for expected in ("FAILED", "FIT", "1D ResNet", "32,817", "DEV", "执行计量"):
            assert expected in text, (name, expected)
        for absent in (
            "历史 MLP",
            'id="test-results"',
            "TEST 结果图",
            "screened − baseline",
            "4" * 64,
        ):
            assert absent not in text
    assert "TEST 未提交" in files["report.md"].decode()

    no_reference = _saved(None, status="FAILED", phase="FIT")
    assert report.report_files(no_reference)["source.json"] == files["source.json"]


@pytest.mark.parametrize(
    ("reference", "error"),
    [
        (None, "historical MLP reference"),
        (
            {"run_id": _REFERENCE_ID, "run_sha256": _REFERENCE_SHA, "arms": _reference_metrics()},
            "historical MLP reference",
        ),
        ({**_reference(), "extra": 1}, "historical MLP reference"),
        ({**_reference(), "run_id": "../private/path"}, "historical MLP reference"),
        ({**_reference(), "run_sha256": "short"}, "historical MLP reference"),
        ({**_reference(), "test_endpoints_sha256": "4" * 64}, "historical MLP reference"),
        (
            {**_reference(), "arms": {"baseline": _reference_metrics()["baseline"]}},
            "historical MLP reference",
        ),
        (
            {
                **_reference(),
                "arms": {"baseline": _reference_metrics()["baseline"], "screened": {"correct": 64}},
            },
            "historical MLP reference",
        ),
    ],
)
def test_resnet_success_requires_an_exact_same_panel_reference(
    reference: object, error: str
) -> None:
    saved = _saved(_result(), reference=reference)
    with pytest.raises(ValueError, match=error):
        report.report_files(saved)


def test_shared_reference_renderer_rejects_malformed_aggregates() -> None:
    saved = _saved(_result())
    bad = _reference()
    cast(dict[str, object], bad["arms"])["baseline"] = {"correct": 64}
    with pytest.raises(ValueError, match="historical MLP reference"):
        shared_report.report_files(saved, mlp_reference=bad)


def test_report_modules_do_not_import_private_data_model_or_torch_owners() -> None:
    forbidden = (
        "torch",
        "cipher_lab",
        "cipher_lab_plugins.direct_block.data",
        "cipher_lab_plugins.direct_block.model",
    )
    for module in (shared_report, report):
        assert module.__file__ is not None
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
        assert not any(
            name == item or name.startswith(f"{item}.") for name in imports for item in forbidden
        )
