from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cipher_agent.cli import main as cli_main
from cipher_agent.execution.backend import LocalExecutionBackend
from cipher_agent.extraction import GeneratedCipherBundle
from cipher_agent.graph.workflow import build_analysis_graph
from cipher_agent.llm import FakeStructuredLLM, GuardedLLMClient
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    FinalRoundSpec,
    KatVector,
    WordLayout,
)
from cipher_agent.schemas.experiment import BudgetPolicy
from cipher_agent.storage import RunStore, assert_no_runtime_secrets
from cipher_agent.storage.checkpoint import open_sqlite_checkpointer

_TOY_CIPHER_SOURCE = '''\
from __future__ import annotations

import numpy as np

BLOCK_BITS = 16
KEY_BYTES = 2
_SBOX = np.array(
    [((((x << 1) | (x >> 7)) & 0xFF) ^ 0x5A) for x in range(256)], dtype=np.uint8
)
_INV_SBOX = np.zeros(256, dtype=np.uint8)
for _x in range(256):
    _INV_SBOX[int(_SBOX[_x])] = _x
_PERM = np.array([(i * 5 + 3) % BLOCK_BITS for i in range(BLOCK_BITS)], dtype=np.int64)
_INV_PERM = np.empty(BLOCK_BITS, dtype=np.int64)
for _j in range(BLOCK_BITS):
    _INV_PERM[int(_PERM[_j])] = _j


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    if len(master_key) != KEY_BYTES:
        raise ValueError("master_key must be 2 bytes")
    state = (master_key[0] << 8) | master_key[1]
    keys: list[int] = []
    for round_idx in range(total_rounds):
        state = ((state << 3) | (state >> 13)) & 0xFFFF
        state = (state + 0x9E37 + round_idx) & 0xFFFF
        keys.append(state)
    return keys


def _key_bits(round_key: int) -> np.ndarray:
    value = int(round_key) & 0xFFFF
    shifts = np.arange(BLOCK_BITS - 1, -1, -1, dtype=np.int64)
    return ((value >> shifts) & 1).astype(np.uint8)


def _sub_bytes(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(bits, axis=1, bitorder="big")
    substituted = _SBOX[packed]
    return np.unpackbits(substituted, axis=1, bitorder="big").astype(np.uint8)


def _inv_sub_bytes(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(bits, axis=1, bitorder="big")
    substituted = _INV_SBOX[packed]
    return np.unpackbits(substituted, axis=1, bitorder="big").astype(np.uint8)


def _check_state(state: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(state)
    if arr.ndim != 2 or arr.shape[1] != BLOCK_BITS:
        raise ValueError(f"{name} must have shape (N, {BLOCK_BITS})")
    return arr.astype(np.uint8)


def _check_bits_input(bits: np.ndarray, name: str) -> np.ndarray:
    arr = _check_state(bits, name)
    if not bool(np.all((arr == 0) | (arr == 1))):
        raise ValueError(f"{name} must contain only 0/1 bits")
    return arr


def encrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = _check_state(state, "state")
    key_vec = _key_bits(int(round_key))
    x = arr ^ key_vec[None, :]
    y = _sub_bytes(x)
    return y[:, _PERM].astype(np.uint8)


def decrypt_round(state: np.ndarray, round_key: object, round_idx: int) -> np.ndarray:
    arr = _check_state(state, "state")
    y = arr[:, _INV_PERM]
    x = _inv_sub_bytes(y)
    key_vec = _key_bits(int(round_key))
    return (x ^ key_vec[None, :]).astype(np.uint8)


def encrypt_blocks(plaintexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    arr = _check_bits_input(plaintexts, "plaintexts")
    rks = expand_key(key, rounds)
    state = arr.copy()
    for round_idx in range(rounds):
        state = encrypt_round(state, rks[round_idx], round_idx)
    return state


def decrypt_blocks(ciphertexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    arr = _check_bits_input(ciphertexts, "ciphertexts")
    rks = expand_key(key, rounds)
    state = arr.copy()
    for round_idx in range(rounds - 1, -1, -1):
        state = decrypt_round(state, rks[round_idx], round_idx)
    return state
'''

_FORBIDDEN_SECRET_TOKENS = (
    "master_key_bytes",
    "master_key_hex",
    "runtime_key_hex",
    "runtime_key_bytes",
    "raw_plaintexts",
    "raw_ciphertexts",
    "sample_labels",
    "plaintext_panel",
    "ciphertext_panel",
    "master_key",
    "runtime_key",
)


def _toy_kat(
    plaintext_hex: str = "0000",
    key_hex: str = "0000",
    rounds: int = 4,
) -> KatVector:
    namespace: dict[str, Any] = {}
    exec(compile(_TOY_CIPHER_SOURCE, "<toy_cipher>", "exec"), namespace)
    encrypt = namespace["encrypt_blocks"]
    raw_pt = bytes.fromhex(plaintext_hex)
    pt_bits = (
        np.unpackbits(np.frombuffer(raw_pt, dtype=np.uint8), bitorder="big")
        .astype(np.uint8)
        .reshape(1, 16)
    )
    ct_bits = np.asarray(encrypt(pt_bits, bytes.fromhex(key_hex), rounds), dtype=np.uint8)
    ct_hex = np.packbits(ct_bits.reshape(-1), bitorder="big").tobytes().hex()
    return KatVector(
        plaintext_hex=plaintext_hex,
        key_hex=key_hex,
        ciphertext_hex=ct_hex,
        rounds=rounds,
    )


def _cipher_spec(kat: KatVector) -> CipherSpecIR:
    return CipherSpecIR(
        name="TOY-SPN16",
        family="SPN",
        block_bits=16,
        key_bits=16,
        total_rounds=4,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=8),
        final_round=FinalRoundSpec(
            operations=["xor_round_key", "sbox", "bit_permutation"],
            has_bit_permutation=True,
            has_word_rotations=False,
            word_rotations=[],
            has_modular_addition=False,
            has_linear_mix=False,
            feistel_like=False,
        ),
        recommended_input_diff_hex="8000",
        kat_vectors=[kat],
    )


def _bundles() -> tuple[GeneratedCipherBundle, GeneratedCipherBundle]:
    kat = _toy_kat()
    spec = _cipher_spec(kat)
    # First attempt: invertible cipher with a wrong key-schedule constant so
    # the sandbox catches a KAT mismatch and feeds the diagnostics back to the
    # LLM for a bounded repair.
    bad_source = _TOY_CIPHER_SOURCE.replace("0x9E37", "0x9E38")
    assert bad_source != _TOY_CIPHER_SOURCE
    bad_bundle = GeneratedCipherBundle(
        spec=spec,
        python_source=bad_source,
        extraction_notes="first attempt with wrong key-schedule constant",
    )
    good_spec = spec.model_copy(update={"kat_vectors": []})
    good_bundle = GeneratedCipherBundle(
        spec=good_spec,
        python_source=_TOY_CIPHER_SOURCE,
        extraction_notes="repaired key schedule; KATs pinned from first spec",
    )
    return bad_bundle, good_bundle


def _tiny_budget(*, require_human_approval: bool = False) -> BudgetPolicy:
    return BudgetPolicy(
        execution_mode="demo_fast",
        device="cpu",
        max_llm_calls=5,
        max_kat_repair_attempts=2,
        max_total_gpu_minutes=60.0,
        train_samples=32,
        dev_samples=16,
        test_samples=16,
        batch_size=16,
        epochs=1,
        scan_train_samples=64,
        scan_dev_samples=16,
        scan_test_samples=32,
        scan_epochs=2,
        max_scan_rounds=4,
        max_peel_rounds=1,
        peel_epochs=20,
        fusion_epochs=1,
        include_mlp_control=False,
        fixed_key_repeats=1,
        require_human_approval=require_human_approval,
        seed=20261225,
    )


def _initial_state(
    run_id: str, input_path: Path, budget: BudgetPolicy
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "input_path": str(input_path),
        "input_diff_hex": None,
        "rounds_override": None,
        "kat_vectors": [],
        "auto_approve": False,
        "budget": budget.model_dump(mode="json"),
        "status": "RUNNING",
        "approved": False,
        "llm_call_count": 0,
        "events": [],
    }


def _write_input(tmp_path: Path) -> Path:
    input_path = tmp_path / "toy_spn.txt"
    input_path.write_text(
        "TOY-SPN16 toy cipher description with a public test vector.\n",
        encoding="utf-8",
    )
    return input_path


def _snapshot_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _read_events(store: RunStore) -> list[dict[str, Any]]:
    lines = store.events_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_e2e_workflow_with_fake_llm_and_toy_cipher_produces_charts_and_report(
    tmp_path: Path,
) -> None:
    torch.manual_seed(20261225)
    input_path = _write_input(tmp_path)
    budget = _tiny_budget()
    bad_bundle, good_bundle = _bundles()
    fake = FakeStructuredLLM(structured_sequence=[bad_bundle, good_bundle])
    llm = GuardedLLMClient(fake, max_calls=budget.max_llm_calls)

    root = tmp_path / "runs"
    run_id = "e2e-run"
    store = RunStore.claim(root, run_id)
    store.start_attempt()
    store.write_json_atomic("budget.json", budget.model_dump(mode="json"))

    config = {"configurable": {"thread_id": run_id}}
    with open_sqlite_checkpointer(store.run_dir / "checkpoints.sqlite") as saver:
        graph = build_analysis_graph(
            llm=llm,
            store=store,
            backend=LocalExecutionBackend(),
            budget=budget,
            checkpointer=saver,
            auto_approve=False,
        )
        result: dict[str, Any] = graph.invoke(
            _initial_state(run_id, input_path, budget), config
        )

    assert result["status"] == "SUCCEEDED"
    assert result.get("error") is None
    assert fake.call_count == 2
    assert result["extraction_repair_count"] == 1
    assert result["cipher_spec"]["name"] == "TOY-SPN16"
    assert result["verification_report"]["kat_status"] == "PASS"
    assert result["innovation1_result"]["status"] == "COMPLETED"
    assert result["innovation2_result"]["status"] == "COMPLETED"
    assert len(result["innovation2_result"]["arms"]) >= 1
    assert_no_runtime_secrets(result)

    attempt_dir = store.current_attempt
    assert attempt_dir is not None
    for name in (
        "verified_cipher.py",
        "verified_cipher.json",
        "topology_diagnosis.json",
        "innovation1_result.json",
        "innovation2_result.json",
    ):
        assert (attempt_dir / name).is_file()

    report_dir = attempt_dir / "report"
    md_text = (report_dir / "report.md").read_text(encoding="utf-8")
    html_text = (report_dir / "report.html").read_text(encoding="utf-8")
    assert run_id in md_text
    assert "TOY-SPN16" in md_text
    assert html_text.startswith("<!DOCTYPE html>")
    assert "data:image/png;base64," in html_text
    for stem in ("innovation1_accuracy", "innovation2_frontier", "innovation2_dynamics"):
        png_path = report_dir / f"{stem}.png"
        svg_path = report_dir / f"{stem}.svg"
        assert png_path.is_file() and png_path.stat().st_size > 0
        assert svg_path.is_file() and svg_path.stat().st_size > 0
        assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert "<svg" in svg_path.read_text(encoding="utf-8")

    assert store.verify_manifest() is True
    events = _read_events(store)
    verification_events = [
        event for event in events if event.get("event") == "cipher_verification_attempt"
    ]
    assert [event["passed"] for event in verification_events] == [False, True]
    assert verification_events[0]["kat_status"] == "FAIL"
    assert verification_events[1]["kat_status"] == "PASS"


def test_e2e_interrupt_and_resume_creates_attempt_002_without_modifying_attempt_001(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(20261225)
    input_path = _write_input(tmp_path)
    budget = _tiny_budget(require_human_approval=True)
    bad_bundle, good_bundle = _bundles()
    fake = FakeStructuredLLM(structured_sequence=[bad_bundle, good_bundle])
    llm = GuardedLLMClient(fake, max_calls=budget.max_llm_calls)

    root = tmp_path / "runs"
    run_id = "interrupt-run"
    store = RunStore.claim(root, run_id)
    store.start_attempt()
    store.write_json_atomic("budget.json", budget.model_dump(mode="json"))
    config = {"configurable": {"thread_id": run_id}}

    with open_sqlite_checkpointer(store.run_dir / "checkpoints.sqlite") as saver:
        graph = build_analysis_graph(
            llm=llm,
            store=store,
            backend=LocalExecutionBackend(),
            budget=budget,
            checkpointer=saver,
            auto_approve=False,
        )
        first_result: dict[str, Any] = graph.invoke(
            _initial_state(run_id, input_path, budget), config
        )
        assert "__interrupt__" in first_result
        snapshot = graph.get_state(config)
        assert snapshot.interrupts

    assert fake.call_count == 2
    attempt1 = store.run_dir / "attempts" / "001"
    assert (attempt1 / "verified_cipher.json").is_file()
    assert (attempt1 / "verified_cipher.py").is_file()
    assert not (attempt1 / "topology_diagnosis.json").exists()
    before1 = _snapshot_tree(attempt1)

    # First resume: approve the extraction gate only. With
    # require_human_approval=True the training gate must still interrupt after
    # diagnose_topology writes its artifact into attempts/002/.
    rc1 = cli_main(["resume", "--root", str(root), "--run-id", run_id, "--approve"])
    assert rc1 == 0
    captured1 = capsys.readouterr()
    summary1: dict[str, Any] = json.loads(captured1.out)
    assert summary1["ok"] is True
    assert summary1["interrupted"] is True
    assert summary1["status"] == "RUNNING"
    assert _snapshot_tree(attempt1) == before1
    assert fake.call_count == 2

    attempt2 = store.run_dir / "attempts" / "002"
    assert (attempt2 / "topology_diagnosis.json").is_file()
    assert not (attempt2 / "innovation1_result.json").exists()
    assert not (attempt2 / "report").exists()
    before2 = _snapshot_tree(attempt2)

    # Second resume: approve the training gate; Innovation 1/2 and the report
    # are written into attempts/003/ without touching attempts/001 or 002.
    rc2 = cli_main(["resume", "--root", str(root), "--run-id", run_id, "--approve"])
    assert rc2 == 0
    captured2 = capsys.readouterr()
    summary2: dict[str, Any] = json.loads(captured2.out)
    assert summary2["ok"] is True
    assert summary2["status"] == "SUCCEEDED"
    assert summary2["interrupted"] is False

    assert _snapshot_tree(attempt1) == before1
    assert _snapshot_tree(attempt2) == before2
    attempt3 = store.run_dir / "attempts" / "003"
    assert (attempt3 / "innovation1_result.json").is_file()
    assert (attempt3 / "innovation2_result.json").is_file()
    report_dir = attempt3 / "report"
    for name in (
        "report.md",
        "report.html",
        "innovation1_accuracy.png",
        "innovation1_accuracy.svg",
        "innovation2_frontier.png",
        "innovation2_frontier.svg",
        "innovation2_dynamics.png",
        "innovation2_dynamics.svg",
    ):
        assert (report_dir / name).is_file()

    assert fake.call_count == 2
    events = _read_events(store)
    assert sum(1 for e in events if e.get("event") == "cipher_extraction_started") == 1
    assert (
        sum(1 for e in events if e.get("event") == "cipher_verification_attempt") == 2
    )
    extraction_granted = next(
        e for e in events if e.get("event") == "approval_extraction_granted"
    )
    training_granted = next(
        e for e in events if e.get("event") == "approval_training_granted"
    )
    assert extraction_granted["approval_scope"] == "current_gate"
    assert training_granted["approval_scope"] == "current_gate"

    reopened = RunStore.open_existing(root, run_id)
    assert reopened.verify_manifest() is True
    with open_sqlite_checkpointer(reopened.run_dir / "checkpoints.sqlite") as saver:
        final_graph = build_analysis_graph(
            llm=GuardedLLMClient(max_calls=0),
            store=reopened,
            backend=LocalExecutionBackend(),
            budget=budget,
            checkpointer=saver,
        )
        final_snapshot = final_graph.get_state(config)
        final_values: dict[str, Any] = dict(final_snapshot.values)
        assert final_values["status"] == "SUCCEEDED"
        assert final_values["approved"] is True
        assert final_values["auto_approve"] is False
        assert final_values["llm_call_count"] == 2
        assert_no_runtime_secrets(final_values)


def test_state_and_trace_contain_no_runtime_secrets(tmp_path: Path) -> None:
    torch.manual_seed(20261225)
    input_path = _write_input(tmp_path)
    budget = _tiny_budget()
    bad_bundle, good_bundle = _bundles()
    fake = FakeStructuredLLM(structured_sequence=[bad_bundle, good_bundle])
    llm = GuardedLLMClient(fake, max_calls=budget.max_llm_calls)

    root = tmp_path / "runs"
    run_id = "secret-audit-run"
    store = RunStore.claim(root, run_id)
    store.start_attempt()
    store.write_json_atomic("budget.json", budget.model_dump(mode="json"))
    config = {"configurable": {"thread_id": run_id}}
    with open_sqlite_checkpointer(store.run_dir / "checkpoints.sqlite") as saver:
        graph = build_analysis_graph(
            llm=llm,
            store=store,
            backend=LocalExecutionBackend(),
            budget=budget,
            checkpointer=saver,
            auto_approve=False,
        )
        result: dict[str, Any] = graph.invoke(
            _initial_state(run_id, input_path, budget), config
        )

    assert result["status"] == "SUCCEEDED"
    assert_no_runtime_secrets(result)
    state_text = json.dumps(result, sort_keys=True).lower()
    for token in _FORBIDDEN_SECRET_TOKENS:
        assert token not in state_text, f"{token} leaked into AnalysisState"

    attempt_dir = store.current_attempt
    assert attempt_dir is not None
    report_dir = attempt_dir / "report"
    for path in (
        store.events_path,
        store.manifest_path,
        report_dir / "report.md",
        report_dir / "report.html",
    ):
        text = path.read_text(encoding="utf-8")
        assert_no_runtime_secrets(text)
        lowered = text.lower()
        for token in _FORBIDDEN_SECRET_TOKENS:
            assert token not in lowered, f"{token} leaked into {path}"


def test_e2e_budget_stop_routes_to_report_with_stopped_budget_status(
    tmp_path: Path,
) -> None:
    torch.manual_seed(20261225)
    input_path = _write_input(tmp_path)
    budget = _tiny_budget().model_copy(update={"max_total_gpu_minutes": 0.0})
    bad_bundle, good_bundle = _bundles()
    fake = FakeStructuredLLM(structured_sequence=[bad_bundle, good_bundle])
    llm = GuardedLLMClient(fake, max_calls=budget.max_llm_calls)

    root = tmp_path / "runs"
    run_id = "budget-stop-run"
    store = RunStore.claim(root, run_id)
    store.start_attempt()
    store.write_json_atomic("budget.json", budget.model_dump(mode="json"))
    config = {"configurable": {"thread_id": run_id}}
    with open_sqlite_checkpointer(store.run_dir / "checkpoints.sqlite") as saver:
        graph = build_analysis_graph(
            llm=llm,
            store=store,
            backend=LocalExecutionBackend(),
            budget=budget,
            checkpointer=saver,
            auto_approve=True,
        )
        result: dict[str, Any] = graph.invoke(
            _initial_state(run_id, input_path, budget), config
        )

    assert result["status"] == "STOPPED_BUDGET"
    assert result.get("error") is not None
    assert "budget exceeded" in str(result["error"])
    attempt_dir = store.current_attempt
    assert attempt_dir is not None
    assert (attempt_dir / "verified_cipher.json").is_file()
    assert (attempt_dir / "topology_diagnosis.json").is_file()
    assert not (attempt_dir / "innovation1_result.json").exists()
    assert (attempt_dir / "report" / "report.md").is_file()
    assert (attempt_dir / "report" / "report.html").is_file()
    assert store.verify_manifest() is True


def test_e2e_analysis_scope_innovation1_only(tmp_path: Path) -> None:
    from cipher_agent.web import reader as web_reader

    torch.manual_seed(20261225)
    input_path = _write_input(tmp_path)
    budget = _tiny_budget().model_copy(update={"analysis_scope": "innovation1"})
    _, good_bundle = _bundles()
    fake = FakeStructuredLLM(structured_sequence=[good_bundle])
    llm = GuardedLLMClient(fake, max_calls=budget.max_llm_calls)

    root = tmp_path / "runs"
    run_id = "scope-inn1-only"
    store = RunStore.claim(root, run_id)
    store.start_attempt()
    store.write_json_atomic("budget.json", budget.model_dump(mode="json"))
    config = {"configurable": {"thread_id": run_id}}
    with open_sqlite_checkpointer(store.run_dir / "checkpoints.sqlite") as saver:
        graph = build_analysis_graph(
            llm=llm,
            store=store,
            backend=LocalExecutionBackend(),
            budget=budget,
            checkpointer=saver,
            auto_approve=True,
        )
        result: dict[str, Any] = graph.invoke(
            _initial_state(run_id, input_path, budget), config
        )

    assert result["status"] == "SUCCEEDED"
    attempt_dir = store.current_attempt
    assert attempt_dir is not None
    assert (attempt_dir / "innovation1_result.json").is_file()
    assert not (attempt_dir / "innovation2_result.json").exists()
    assert (attempt_dir / "report" / "innovation1_accuracy.png").is_file()
    events = _read_events(store)
    assert any(e.get("event") == "innovation2_skipped" for e in events)
    summaries = web_reader.list_runs(root)
    assert len(summaries) == 1
    assert summaries[0].analysis_scope == "innovation1"
    assert summaries[0].has_innovation1 is True
    assert summaries[0].has_innovation2 is False


def test_e2e_analysis_scope_innovation2_only_auto_probes_diff(tmp_path: Path) -> None:
    from cipher_agent.web import reader as web_reader

    torch.manual_seed(20261225)
    input_path = _write_input(tmp_path)
    budget = _tiny_budget().model_copy(update={"analysis_scope": "innovation2"})
    _, good_bundle = _bundles()
    fake = FakeStructuredLLM(structured_sequence=[good_bundle])
    llm = GuardedLLMClient(fake, max_calls=budget.max_llm_calls)

    root = tmp_path / "runs"
    run_id = "scope-inn2-only"
    store = RunStore.claim(root, run_id)
    store.start_attempt()
    store.write_json_atomic("budget.json", budget.model_dump(mode="json"))
    initial = _initial_state(run_id, input_path, budget)
    initial["input_diff_hex"] = None
    config = {"configurable": {"thread_id": run_id}}
    with open_sqlite_checkpointer(store.run_dir / "checkpoints.sqlite") as saver:
        graph = build_analysis_graph(
            llm=llm,
            store=store,
            backend=LocalExecutionBackend(),
            budget=budget,
            checkpointer=saver,
            auto_approve=True,
        )
        result: dict[str, Any] = graph.invoke(initial, config)

    assert result["status"] == "SUCCEEDED"
    attempt_dir = store.current_attempt
    assert attempt_dir is not None
    assert not (attempt_dir / "innovation1_result.json").exists()
    assert (attempt_dir / "innovation2_result.json").is_file()
    assert (attempt_dir / "report" / "innovation2_frontier.png").is_file()
    events = _read_events(store)
    assert any(e.get("event") == "innovation1_skipped" for e in events)
    summaries = web_reader.list_runs(root)
    assert len(summaries) == 1
    assert summaries[0].analysis_scope == "innovation2"
    assert summaries[0].has_innovation1 is False
    assert summaries[0].has_innovation2 is True
