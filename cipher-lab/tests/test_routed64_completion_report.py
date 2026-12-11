"""Saved-only validation and report tests with literal artificial counts."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
from cipher_lab_plugins.direct_block.routed64_completion import config, identity, reference, report
from routed64_completion_fakes import audit, complete, mapping
from test_routed64_completion_score import fixture_score

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, _encode


@pytest.mark.parametrize(
    "fault",
    [
        "device_missing",
        "device_free",
        "uuid",
        "physical",
        "logical",
        "name",
        "wall_missing",
        "cpu_missing",
        "rss_missing",
        "wall_negative",
        "cpu_nan",
        "rss_excess",
        "deadline_space",
        "unknown_arm",
        "arm_binding",
    ],
)
def test_review_evidence_fail_closed(fault: str) -> None:
    saved = complete()
    summary = mapping(saved["summary"])
    counts = mapping(saved["counts"])
    device = mapping(
        summary.setdefault(
            "device",
            dict(
                uuid=config.GPU_UUID,
                physical_gpu_index=1,
                logical_device="cuda:0",
                name="NVIDIA RTX A6000",
                free_bytes_at_admission=config.GPU_FREE_BYTES,
            ),
        )
    )
    if fault == "device_missing":
        summary.pop("device")
    elif fault == "device_free":
        device["free_bytes_at_admission"] = 0
    elif fault in ("uuid", "physical", "logical", "name"):
        device[
            {"physical": "physical_gpu_index", "logical": "logical_device"}.get(fault, fault)
        ] = "wrong"
    elif fault.endswith("_missing"):
        counts.pop(
            {
                "wall_missing": "wall_elapsed_seconds",
                "cpu_missing": "cpu_elapsed_seconds",
                "rss_missing": "rss_bytes",
            }[fault],
            None,
        )
    elif fault == "wall_negative":
        counts["wall_elapsed_seconds"] = -1.0
    elif fault == "cpu_nan":
        counts["cpu_elapsed_seconds"] = float("nan")
    elif fault == "rss_excess":
        counts["rss_bytes"] = config.RSS_BYTES + 1
    elif fault == "deadline_space":
        mapping(saved["policy"])["deadline_utc"] = "2026-12-13 00:00:00+00:00"
    elif fault == "unknown_arm":
        saved["status"] = "FAILED"
        mapping(summary["arms"])["/private/keys.bin"] = {"train": [{"epoch": 1, "train_bce": 0.7}]}
    elif fault == "arm_binding":
        saved["status"] = "FAILED"
        mapping(mapping(summary["arms"])[config.SLOTS[0]])["checkpoint_identity"] = "wrong"
    with pytest.raises(ValueError):
        report.report_files(saved)


def test_worst_complete_evidence_size_and_saved_report() -> None:
    saved = complete()
    test = mapping(mapping(saved["summary"])["test"])
    encoded = _encode({"test": test})
    assert len(encoded) <= _MAX_FAILURE_EVIDENCE == 131072
    # Wide five-digit hits plus long float representations, without large arrays.
    wide = deepcopy(test)
    for slot, raw in mapping(wide["keys"]).items():
        v = mapping(raw)
        hits = [32767, 32769] * 32
        mapping(v["per_bit"])["model_correct"] = hits
        for series in ("model", "constant"):
            mapping(v[series])["bce"] = (
                0.7123456789012345 if series == "model" else 0.8123456789012345
            )
        v["bce_gain"] = 0.8123456789012345 - 0.7123456789012345
        assert len(hits) == 64 and slot in config.SLOTS
    assert len(_encode({"test": wide})) <= 131072
    report.validate_complete(saved)
    files = report.report_files(saved)
    assert set(files) == {"report.md", "index.html", "source.json"}
    text = files["report.md"].decode()
    for term in ("online TRAIN", "TEST", "64", "r+d", "98%", "不同批次", "原钥", "未授权"):
        assert term in text
    assert b"<svg" in files["index.html"]
    assert "rows=65536" in text
    assert json.loads(files["source.json"])["run_sha256"] == saved["run_sha256"]
    for term in ("label_sha", "train_ones", "majority", "frequency", "keys.bin"):
        assert term not in repr(files).lower()


@pytest.mark.parametrize("status", ["SUCCEEDED", "FAILED", "STOPPED", "RUNNING", "ALARM"])
@pytest.mark.parametrize("field", ["method", "model_identity", "source_sha256"])
def test_all_status_identity_rejected(status: str, field: str) -> None:
    saved = complete()
    saved["status"] = status
    mapping(mapping(saved["summary"])["test"])[field] = "wrong"
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize(
    "fault",
    [
        "recipe",
        "policy",
        "deadline",
        "counts",
        "step",
        "epoch",
        "archive",
        "key",
        "source",
        "wiring",
        "artifact",
        "curve",
        "boundary",
        "score",
        "missing",
        "encoding",
    ],
)
def test_complete_rejects_forged_evidence(fault: str) -> None:
    saved = complete()
    summary = mapping(saved["summary"])
    test = mapping(summary["test"])
    slot = config.SLOTS[0]
    arm = mapping(mapping(summary["arms"])[slot])
    binding = mapping(mapping(test["bindings"])[slot])
    if fault == "recipe":
        mapping(saved["recipe"])["epochs"] = 1
    elif fault == "policy":
        mapping(saved["policy"])["cpu_seconds"] = 86400
    elif fault == "deadline":
        mapping(saved["policy"])["deadline_utc"] = "tomorrow"
    elif fault == "counts":
        mapping(saved["counts"])["completed_optimizer_updates"] = 0
    elif fault in ("epoch", "step"):
        mapping(binding["selected"])[fault] = 99
    elif fault == "archive":
        mapping(test["key_archive_ids"])["simeck"] = "routed64-v1"
    elif fault in ("key", "wiring", "encoding"):
        mapping(binding["descriptor"])[
            {"key": "key_sha256", "wiring": "wiring_sha256", "encoding": "encoding_sha256"}[fault]
        ] = "a" * 64
    elif fault == "source":
        saved["source"] = {"cipher_lab_plugins/wrong.py": "1" * 64}
    elif fault == "artifact":
        mapping(mapping(saved["artifacts"])[f"model/{slot}.pt"])["sha256"] = "2" * 64
    elif fault == "curve":
        arm["train"] = []
    elif fault == "boundary":
        test["boundary"] = {}
    elif fault == "score":
        mapping(mapping(mapping(test["keys"])[slot])["model"])["bce"] = 0.01
    elif fault == "missing":
        del mapping(test["keys"])[slot]
    with pytest.raises(ValueError):
        report.validate_complete(saved)


@pytest.mark.parametrize("where", ["complete", "compact", "arm", "unscored_arm"])
@pytest.mark.parametrize("wrong_round", [1.0, True])
def test_descriptor_json_types_are_checkpoint_identity(where: str, wrong_round: object) -> None:
    saved = complete()
    summary = mapping(saved["summary"])
    test = mapping(summary["test"])
    slot = config.SLOTS[0]
    if where in ("complete", "compact"):
        descriptor = mapping(mapping(mapping(test["bindings"])[slot])["descriptor"])
    else:
        saved["status"] = "FAILED"
        arm = mapping(mapping(summary["arms"])[slot])
        arm["descriptor"] = deepcopy(arm["descriptor"])
        descriptor = mapping(arm["descriptor"])
        if where == "unscored_arm":
            for field in ("keys", "activated", "bindings"):
                del mapping(test[field])[slot]
            arm["test_activated"] = False
            test["boundary"] = None
    assert descriptor["rounds"] == wrong_round
    descriptor["rounds"] = wrong_round
    if where == "compact":
        saved.update(status="FAILED", summary={"reason": "WRITE_FAILED", "test": test})
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize("field", ["epoch", "step"])
def test_partial_arm_selected_binding_is_type_sensitive(field: str) -> None:
    saved = complete()
    saved["status"] = "FAILED"
    arm = mapping(mapping(mapping(saved["summary"])["arms"])[config.SLOTS[0]])
    arm["selected"] = deepcopy(arm["selected"])
    selected = mapping(arm["selected"])
    selected[field] = float(str(selected[field]))
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize("status", ["FAILED", "STOPPED"])
@pytest.mark.parametrize(
    "field", ["fit_attempted", "fit_completed", "best_reloaded", "epochs_completed"]
)
def test_committed_partial_key_requires_completed_restored_fit(status: str, field: str) -> None:
    saved = complete()
    saved["status"] = status
    summary = mapping(saved["summary"])
    slot = config.SLOTS[0]
    arm = mapping(mapping(summary["arms"])[slot])
    if field == "epochs_completed":
        arm[field] = 99
        curve = arm["train"]
        assert isinstance(curve, list)
        arm["train"] = curve[:-1]
    else:
        arm[field] = False
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize("status", ["FAILED", "STOPPED"])
def test_unscored_pre_restore_arm_is_valid_partial(status: str) -> None:
    saved = complete()
    saved["status"] = status
    summary = mapping(saved["summary"])
    test = mapping(summary["test"])
    slot = config.SLOTS[0]
    for field in ("keys", "activated", "bindings"):
        del mapping(test[field])[slot]
    test["boundary"] = None
    arm = mapping(mapping(summary["arms"])[slot])
    arm.update(best_reloaded=False, test_activated=False)
    files = report.report_files(saved)
    assert b"28/28" not in files["report.md"]
    assert "rows=65536" in files["report.md"].decode()


def test_compact_failure_retains_identity_without_arms_or_fabrication() -> None:
    saved = complete()
    summary = mapping(saved["summary"])
    test = deepcopy(mapping(summary["test"]))
    slot = config.SLOTS[0]
    test.update(
        keys={slot: mapping(test["keys"])[slot]},
        activated={slot: True},
        bindings={slot: mapping(test["bindings"])[slot]},
        boundary=None,
    )
    saved.update(status="FAILED", summary={"reason": "WRITE_FAILED", "test": test})
    text = report.report_files(saved)["report.md"].decode()
    assert slot in text and "未完成" in text
    test["method"] = "old-method"
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize("compact", [False, True])
def test_duplicate_checkpoint_digest_rejected(compact: bool) -> None:
    saved = complete()
    summary = mapping(saved["summary"])
    test = mapping(summary["test"])
    first, second = config.SLOTS[:2]
    bindings = mapping(test["bindings"])
    sha = mapping(mapping(bindings[first])["selected"])["sha256"]
    mapping(mapping(bindings[second])["selected"])["sha256"] = sha
    mapping(mapping(saved["artifacts"])[f"model/{second}.pt"])["sha256"] = sha
    if compact:
        saved.update(status="FAILED", summary={"reason": "WRITE_FAILED", "test": test})
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize("case", ["paired_partial", "missing_mate", "all28_failed"])
def test_available_pairs_describe_partial_planning_without_boundary(case: str) -> None:
    saved = complete()
    summary = mapping(saved["summary"])
    test = mapping(summary["test"])
    keys = mapping(test["keys"])
    pair = ("simeck-r1-k01", "simeck-r1-k02")
    for slot in pair:
        keys[slot] = fixture_score("simeck", perfect=True)
    if case != "all28_failed":
        keep = pair if case == "paired_partial" else pair[:1]
        for field in ("keys", "activated", "bindings"):
            test[field] = {slot: mapping(test[field])[slot] for slot in keep}
        summary["arms"] = {slot: mapping(summary["arms"])[slot] for slot in keep}
    saved["status"] = "FAILED" if case == "all28_failed" else "STOPPED"
    summary.update(
        reason="WRITE_FAILED" if case == "all28_failed" else "DEADLINE",
        phase="FINALIZE" if case == "all28_failed" else "TEST_LABELS",
    )
    test["boundary"] = None
    before = deepcopy(saved)
    text = report.report_files(saved)["report.md"].decode()
    assert saved == before  # Presentation must never fill the stored boundary.
    if case == "missing_mate":
        assert "| simeck | None | None | 阻塞：无可用 r |" in text
        line = next(line for line in text.splitlines() if line.startswith("| simeck |"))
        assert "'1': 'UNKNOWN'" in line
    else:
        assert "| simeck | 1 | None | 1+16=17 |" in text
        line = next(line for line in text.splitlines() if line.startswith("| simeck |"))
        assert "'1': 'PREDICTABLE'" in line
    if case == "all28_failed":
        assert "| simon | 3 | 4 | 3+13=16 |" in text
    assert "描述性" in text and "双钥" in text


@pytest.mark.parametrize("compact", [False, True])
def test_new_archive_cannot_reuse_legacy_digest_even_with_synced_panel(compact: bool) -> None:
    saved = complete()
    summary = mapping(saved["summary"])
    test = mapping(summary["test"])
    for public in (test, mapping(summary["panel"])):
        mapping(mapping(public["key_archives"])["simeck-cham-v1"])["sha256"] = (
            config.KEY_ARCHIVE_SHA256
        )
    if compact:
        saved.update(status="FAILED", summary={"reason": "WRITE_FAILED", "test": test})
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize("slot", ["simon-r1-k01", "simeck-r1-k01"])
def test_key_digest_rejects_equal_archive_shas(slot: str) -> None:
    public = audit()
    mapping(mapping(public["key_archives"])["simeck-cham-v1"])["sha256"] = config.KEY_ARCHIVE_SHA256
    with pytest.raises(ValueError):
        identity.key_digest(public, slot)


@pytest.mark.parametrize(("field", "wrong"), [("amp", 0), ("epochs", 100.0)])
def test_exact_recipe_rejects_equal_python_value_with_wrong_json_type(
    field: str,
    wrong: object,
) -> None:
    saved = complete()
    recipe = mapping(saved["recipe"])
    assert recipe[field] == wrong and type(recipe[field]) is not type(wrong)
    recipe[field] = wrong
    with pytest.raises(ValueError):
        report.validate_complete(saved)


def test_combined_historical_and_new_planning_uses_saved_r3() -> None:
    text = report.report_files(complete())["report.md"].decode()
    assert "| simon | 3 | 4 | 3+13=16 |" in text


def test_historical_literals_keep_original_family_and_archive_identities() -> None:
    assert set(reference.HISTORICAL) == {"3", "4"}
    for rounds, old in reference.HISTORICAL.items():
        assert old["ci_family"] == 12
        assert len(mapping(old["keys"])) == 6
        assert len(str(old["source_sha256"])) == 64
        for slot, value in mapping(old["keys"]).items():
            entry = mapping(value)
            assert f"-r{rounds}-" in slot
            assert str(entry["checkpoint_identity"]).startswith(f"direct-block-routed64-r{rounds}")
            assert "legacy_loader" in entry
