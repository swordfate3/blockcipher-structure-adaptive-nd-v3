"""Render the PRESENT R3-screen ResNet comparison through the shared reporter.

The wrapper only supplies a narrow model title/description and validates the
aggregate-only historical MLP reference that Task B copies into the saved
recipe. It never loads weights, labels or ciphertext and never recomputes metrics.
"""

from __future__ import annotations

import re
from typing import cast

from ..present_r3_r7_screen import report as shared
from ..present_r3_r7_screen.score import ARMS, valid_metrics

_TITLE = "PRESENT-80 三轮筛错续算至七轮的 1D ResNet 对照"
_MODEL_DESCRIPTION = (
    "两组一维 ResNet（输入按半字节重排为 [N,8,16]；8→32 通道，三层无偏置卷积与三次 BN、"
    "一次 32 通道残差相加，展平 512；头 512→48→32→1，32,817 参数）共享初值、批序、"
    "batch 256 与固定 e20。DEV 只作等预算诊断。"
)
_REFERENCE_KEYS = frozenset(("run_id", "run_sha256", "arms", "test_endpoints_sha256"))
_ERROR = "complete ResNet report with same-panel historical MLP reference required"
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_SHA = re.compile(r"[0-9a-f]{64}")


def _record(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _integer(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _public_digest(value: object) -> str | None:
    return value if isinstance(value, str) and _SHA.fullmatch(value) else None


def _reference(saved: dict[str, object]) -> dict[str, object]:
    """Return the exact historical reference only when it matches this TEST panel."""
    recipe = _record(saved.get("recipe"))
    summary = _record(saved.get("summary"))
    test_rows = _integer(_record(recipe.get("split_rows")).get("test"))
    audit = _record(summary.get("panel_audit"))
    test_digest = _public_digest(_record(audit.get("split_endpoints_sha256")).get("test"))
    reference = recipe.get("mlp_reference")
    if (
        not isinstance(reference, dict)
        or set(reference) != _REFERENCE_KEYS
        or test_rows is None
        or test_rows <= 0
        or test_digest is None
    ):
        raise ValueError(_ERROR)
    run_id = reference.get("run_id")
    run_sha256 = _public_digest(reference.get("run_sha256"))
    reference_digest = _public_digest(reference.get("test_endpoints_sha256"))
    arms = _record(reference.get("arms"))
    if (
        not isinstance(run_id, str)
        or not _TOKEN.fullmatch(run_id)
        or run_sha256 is None
        or reference_digest != test_digest
        or set(arms) != set(ARMS)
        or any(valid_metrics(arms.get(name), test_rows) is None for name in ARMS)
    ):
        raise ValueError(_ERROR)
    return reference


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Render the saved public ResNet snapshot through the shared R3R7 reporter."""
    reference = _reference(saved) if saved.get("status") == "SUCCEEDED" else None
    return shared.report_files(
        saved, title=_TITLE, model_description=_MODEL_DESCRIPTION, mlp_reference=reference
    )
