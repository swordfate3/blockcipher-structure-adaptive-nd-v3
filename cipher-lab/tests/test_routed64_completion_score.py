"""Artificial counts only; no cipher, sampling or optimization."""

from __future__ import annotations

from copy import deepcopy
from math import log, sqrt
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.routed64_completion import config, score


def fixture_score(cipher: str, rows: int = 65536, *, perfect: bool = False) -> dict[str, object]:
    hits = [rows if perfect else rows // 2] * 64
    correct = sum(hits)
    radius = sqrt(log(2 * 56 / 0.05) / (2 * rows))
    model = dict(
        rows=rows,
        correct_bits=correct,
        total_bits=64 * rows,
        correct_blocks=rows if perfect else 0,
        accuracy=correct / (64 * rows),
        block_accuracy=1.0 if perfect else 0.0,
        bce=0.001 if perfect else 0.7,
        ci_lo=max(0.0, correct / (64 * rows) - radius),
        ci_hi=min(1.0, correct / (64 * rows) + radius),
    )
    constant = {**model, "bce": 0.71}
    return dict(
        model=model,
        constant=constant,
        bce_gain=0.71 - model["bce"],
        per_bit={"rows": rows, "model_correct": hits},
        groups={
            name: dict(
                start=start,
                stop=stop,
                model=dict(
                    correct_bits=sum(hits[start:stop]),
                    total_bits=rows * (stop - start),
                    accuracy=correct / (64 * rows),
                ),
                constant=dict(
                    correct_bits=sum(hits[start:stop]),
                    total_bits=rows * (stop - start),
                    accuracy=correct / (64 * rows),
                ),
            )
            for name, (start, stop) in score.group_limits(cipher).items()
        },
    )


@pytest.mark.parametrize("cipher", config.CIPHERS)
def test_artificial_measure_compact_and_valid(cipher: str) -> None:
    train = np.array([[0, 1] * 32, [1, 0] * 32, [1] * 64], dtype=np.uint8)
    test = np.array([[0, 1] * 32, [1, 0] * 32], dtype=np.uint8)
    logits = np.array([[-2.0, 2.0] * 32, [2.0, -2.0] * 32], dtype=np.float32)
    result = score.measure(cipher, train, logits, test)
    score.validate(result, cipher, rows=2)
    assert set(cast(dict[str, object], result["per_bit"])) == {"rows", "model_correct"}
    assert cast(dict[str, object], result["model"])["correct_blocks"] == 2
    assert cast(dict[str, object], result["model"])["bce"] == pytest.approx(np.logaddexp(0.0, -2.0))
    public = repr(result).lower()
    assert not any(word in public for word in ("ones", "majority", "frequency", "label_sha"))


@pytest.mark.parametrize(
    "fault",
    [
        "bool",
        "extra",
        "nan",
        "rows",
        "ci",
        "bits",
        "blocks",
        "bce",
        "gain",
        "positions",
        "group",
        "constant_group",
    ],
)
def test_saved_score_rejects_inconsistency(fault: str) -> None:
    value = fixture_score("simon")
    model = cast(dict[str, object], value["model"])
    if fault == "bool":
        model["correct_blocks"] = False
    elif fault == "extra":
        value["label_sha256"] = "a" * 64
    elif fault == "nan":
        model["bce"] = float("nan")
    elif fault == "rows":
        model["rows"] = 1
    elif fault == "ci":
        model["ci_lo"] = 0.49
    elif fault == "bits":
        model["correct_bits"] = 0
    elif fault == "blocks":
        model["correct_blocks"] = 65536
        model["block_accuracy"] = 1.0
    elif fault == "bce":
        model["bce"] = 0.01
        value["bce_gain"] = 0.70
    elif fault == "gain":
        value["bce_gain"] = 0.0
    elif fault == "positions":
        cast(dict[str, object], value["per_bit"])["model_correct"] = [True] * 64
    else:
        groups = cast(dict[str, dict[str, object]], value["groups"])
        group = cast(
            dict[str, object], groups["high"]["constant" if fault == "constant_group" else "model"]
        )
        group["correct_bits"] = 0
        group["accuracy"] = 0.0
    with pytest.raises(ValueError):
        score.validate(value, "simon", rows=65536)


def test_constant_group_errors_fit_wrong_block_capacity() -> None:
    value = fixture_score("simon", rows=100)
    constant = cast(dict[str, object], value["constant"])
    radius = sqrt(log(2 * 56 / 0.05) / 200)
    constant.update(
        correct_bits=6367,
        correct_blocks=99,
        accuracy=6367 / 6400,
        block_accuracy=0.99,
        ci_lo=6367 / 6400 - radius,
        ci_hi=1.0,
    )
    groups = cast(dict[str, dict[str, object]], value["groups"])
    groups["high"]["constant"] = dict(correct_bits=3167, total_bits=3200, accuracy=3167 / 3200)
    groups["low"]["constant"] = dict(correct_bits=3200, total_bits=3200, accuracy=1.0)
    with pytest.raises(ValueError):
        score.validate(value, "simon", rows=100)


def test_each_position_contains_all_whole_block_hits() -> None:
    value = fixture_score("simon")
    model = cast(dict[str, object], value["model"])
    model.update(correct_blocks=32768, block_accuracy=0.5)
    per = cast(dict[str, object], value["per_bit"])
    per["model_correct"] = [32767, 32769] + [32768] * 62
    # Overall/group counts remain unchanged, but one column lost a whole-block hit.
    with pytest.raises(ValueError):
        score.validate(value, "simon", rows=65536)


def test_dual_key_usable_is_separate_and_not_monotonic() -> None:
    keys = {slot: fixture_score(config.CELLS[slot][0]) for slot in config.SLOTS}
    for slot in ("cham-r1-k01", "cham-r1-k02", "cham-r3-k01", "cham-r3-k02"):
        keys[slot] = fixture_score("cham", perfect=True)
    result = score.aggregate(keys)
    cham = cast(dict[str, dict[str, object]], result["ciphers"])["cham"]
    assert cham["r_usable"] == 3
    assert cham["usable_rounds"] == [1, 3]
    broken = deepcopy(keys)
    del broken[config.SLOTS[-1]]
    with pytest.raises(ValueError):
        score.aggregate(broken)
