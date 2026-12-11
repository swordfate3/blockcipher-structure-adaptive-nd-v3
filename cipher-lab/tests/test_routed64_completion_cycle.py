"""Real RunStore, fake 28 engines, explicit arrays; zero actual updates/labels."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Indices, Labels
from cipher_lab_plugins.direct_block.present_r45_transfer.data import Panel
from cipher_lab_plugins.direct_block.routed64_completion import (
    cli,
    config,
    geometry,
    identity,
    report,
    training,
)
from cipher_lab_plugins.direct_block.routed64_frontier import training as old
from cipher_lab_plugins.innovation1.prefix_bridge.config import Counts
from routed64_completion_fakes import audit, mapping

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter


@pytest.mark.parametrize("with_callback", [True, False])
def test_finalize_callback_refreshes_actual_counts_only_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_callback: bool,
) -> None:
    slot = config.SLOTS[0]
    clock = 0.0
    rss = 10
    seen: list[dict[str, object]] = []

    class Recipe:
        SLOTS: tuple[str, ...] = (slot,)
        CELLS = {slot: config.CELLS[slot]}
        EPOCHS = TRAIN_ROWS = TEST_ROWS = BATCH_SIZE = 1
        WIDTH = 64
        CHECKPOINT_BYTES = 1024
        INIT_SEED, ORDER_SEED = config.INIT_SEED, config.ORDER_SEED
        work_summary = staticmethod(config.work_summary)

        def counts(
            self,
            fits: int = 0,
            *,
            kat: bool = False,
            train_panels: int = 0,
            test_panels: int = 0,
            predictions: int = 0,
        ) -> Counts:
            return Counts(
                real_blocks=0, null_words=0, optimizer_updates=fits, forward_rows=fits + predictions
            )

    caps = Recipe().counts(1, predictions=1)
    policy = Policy(
        2, 30, 30, "2026-12-13T00:00:00Z", **caps, rss_stop_bytes=100, output_bytes=2**20
    )
    meter = Meter(
        policy,
        Clocks(
            wall=lambda: clock, cpu=lambda: clock, utc=lambda: datetime(2026, 12, 11, tzinfo=UTC)
        ),
        lambda: rss,
    )
    store = RunStore.claim(
        tmp_path,
        "callback-counts-fixture",
        output_bytes=2**20,
        needs_models=True,
        model_slots=(slot,),
        source_supplier=lambda: {"cipher_lab_plugins/public.py": "a" * 64},
    )
    summary: dict[str, object] = {}
    store.write_snapshot({"summary": summary, "counts": meter.snapshot()})

    class Panels:
        audit = {"key_archive_sha256": "d" * 64}

        def panel(self, slot: str, split: str) -> Panel:
            return Panel(np.array([1], dtype=np.uint64), np.array([[0] * 64], dtype=np.uint8))

    class Fake:
        def train_forward(self, x: Floats) -> Callable[[Labels], float]:
            return lambda y: 0.7

        def update(self) -> None:
            pass

        def dump(self) -> bytes:
            return b"artificial-model-only"

        def restore(self, raw: bytes) -> None:
            assert raw == self.dump()

        def activate(self) -> None:
            pass

        def predict(self, x: Floats) -> Floats:
            return np.zeros_like(x)

    def before_finalize(update: dict[str, object]) -> None:
        nonlocal clock, rss
        assert read_saved(tmp_path, "callback-counts-fixture")["status"] == "RUNNING"
        seen.append(dict(mapping(update["counts"])))
        clock, rss = 7.0, 20

    monkeypatch.setattr(
        old, "seeded_order", lambda rows, seed: lambda epoch: np.array([0], dtype=np.intp)
    )
    old.run(
        meter,
        store,
        summary,
        gate=lambda meter: None,
        make_panels=lambda meter: Panels(),
        make=lambda slot, arm: Fake(),
        measure=lambda cipher, train, logits, test: {},
        aggregate=lambda keys: {},
        test_forwards={},
        recipe=Recipe(),
        before_finalize=before_finalize if with_callback else None,
    )
    saved = read_saved(tmp_path, "callback-counts-fixture")
    counts = mapping(saved["counts"])
    assert saved["status"] == "SUCCEEDED"
    assert counts["completed_optimizer_updates"] == 1
    assert counts["completed_forward_rows"] == 2
    assert counts["wall_elapsed_seconds"] == (7.0 if with_callback else 0.0)
    assert counts["cpu_elapsed_seconds"] == (7.0 if with_callback else 0.0)
    assert counts["rss_bytes"] == (20 if with_callback else 10)
    assert len(seen) == int(with_callback)


def test_corrupt_later_artifact_blocks_saved_reader_and_report(tmp_path: Path) -> None:
    run_id = "failclosed-artifact-fixture"
    slots = config.SLOTS[:3]
    store = RunStore.claim(
        tmp_path,
        run_id,
        output_bytes=2**20,
        needs_models=True,
        model_slots=slots,
        source_supplier=lambda: {"cipher_lab_plugins/public.py": "a" * 64},
    )
    public = {"reason": "UNRECOVERABLE", "test": {"keys": dict.fromkeys(slots[:2], "opaque")}}
    for slot in slots:
        store.write_model(slot, f"public-opaque-{slot}".encode())
    store.finalize({"status": "FAILED", "summary": public})
    record_path = tmp_path / "data" / run_id / "run.json"
    original = record_path.read_bytes()
    path = tmp_path / "models" / run_id / f"{slots[-1]}.pt"
    raw = path.read_bytes()
    path.write_bytes(b"!" + raw[1:])
    with pytest.raises(ArtifactError, match="HASH_MISMATCH"):
        report.report_files(read_saved(tmp_path, run_id))
    assert record_path.read_bytes() == original
    assert path.read_bytes() == b"!" + raw[1:]
    assert not (tmp_path / "result" / run_id / "index.html").exists()


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "restore",
        "source",
        "corrupt",
        "score",
        "storage",
        "deadline",
        "validator",
        "finalize",
        "train",
    ],
)
def test_owned_28_slot_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    # Tiny denominators are explicit typed settings, never patch production constants.
    train_sha = sha256(np.arange(3, dtype="<u8").tobytes()).hexdigest()
    test_sha = sha256((np.arange(2, dtype="<u8") + 32).tobytes()).hexdigest()
    settings = training._Settings(
        train_rows=3,
        test_rows=2,
        batch_size=2,
        train_plaintext_sha256=train_sha,
        test_plaintext_sha256=test_sha,
    )
    recipe = settings.recipe()
    now = datetime(2026, 12, 11, tzinfo=UTC)
    policy = Policy(
        2,
        config.WALL_SECONDS,
        config.CPU_SECONDS,
        (now + timedelta(hours=48)).isoformat(),
        **settings.caps(),
        rss_stop_bytes=config.RSS_BYTES,
        output_bytes=config.OUTPUT_BYTES,
    )
    source = {"cipher_lab_plugins/public_fake.py": "a" * 64}
    monkeypatch.setenv(config.SOURCE_PIN_ENV, identity.canonical_sha(source))
    monkeypatch.setattr(cli, "source_identity", lambda: dict(source))
    monkeypatch.setattr(cli, "_rss", lambda: 10)
    monkeypatch.setattr(
        cli,
        "_device",
        lambda: dict(
            uuid=config.GPU_UUID,
            physical_gpu_index=1,
            logical_device="cuda:0",
            name="NVIDIA RTX A6000",
            free_bytes_at_admission=config.GPU_FREE_BYTES,
        ),
    )

    def order(rows: int, seed: int) -> Callable[[int], Indices]:
        return lambda epoch: np.arange(rows, dtype=np.intp)

    monkeypatch.setattr(old, "seeded_order", order)
    monkeypatch.setattr(
        Panel,
        "label_sha256",
        property(
            lambda self: (_ for _ in ()).throw(AssertionError("label SHA must not be requested"))
        ),
    )
    requests: list[tuple[str, str]] = []
    states: dict[str, str] = {}
    validations: list[str] = []
    success_writes: list[str] = []
    updates: list[str] = []
    model_dir = tmp_path / "models" / config.RUN_ID

    class Panels:
        def __init__(self, meter: Meter) -> None:
            self.meter = meter
            self.audit = {
                **audit(),
                "train_rows": 3,
                "test_rows": 2,
                "train_plaintext_sha256": train_sha,
                "test_plaintext_sha256": test_sha,
            }

        def panel(self, slot: str, split: str) -> Panel:
            requests.append((slot, split))
            if split == "test":
                assert states[slot] == "active"
            n = 3 if split == "train" else 2
            self.meter.reserve("real_blocks", n)
            self.meter.complete("real_blocks", n)
            return Panel(
                np.arange(n, dtype=np.uint64) + (32 if split == "test" else 0),
                np.array([[0, 1] * 32] * n, dtype=np.uint8),
            )

    class Fake:
        def __init__(self, slot: str) -> None:
            self.slot, self.steps = slot, 0
            states[slot] = "fit"

        def train_forward(self, x: Floats) -> Callable[[Labels], float]:
            if fault == "train" and self.slot == config.SLOTS[1]:
                raise ValueError("artificial train fault")
            return lambda y: 0.7

        def update(self) -> None:
            self.steps += 1
            updates.append(self.slot)

        def dump(self) -> bytes:
            assert self.steps == 200
            return self.slot.encode().ljust(
                2**20 + 1 if self.slot == config.SLOTS[-1] else 32, b"."
            )

        def restore(self, raw: bytes) -> None:
            assert raw == self.dump()
            if self.slot == config.SLOTS[1] and fault == "restore":
                raise ValueError("bad strict restore")
            states[self.slot] = "cpu"

        def activate(self) -> None:
            assert states[self.slot] == "cpu"
            states[self.slot] = "active"
            if self.slot == config.SLOTS[1]:
                if fault == "source":
                    source["cipher_lab_plugins/public_fake.py"] = "b" * 64
                if fault == "corrupt":
                    path = model_dir / f"{self.slot}.pt"
                    raw = path.read_bytes()
                    path.write_bytes(b"!" + raw[1:])

        def predict(self, x: Floats) -> Floats:
            nonlocal now
            if self.slot == config.SLOTS[1] and fault == "deadline":
                now += timedelta(days=3)
            return np.zeros_like(x)

    public: dict[str, object] = {}

    def make(slot: str, arm: dict[str, object]) -> Fake:
        assert public  # Factory itself was created while this was empty.
        cipher, _, _ = config.CELLS[slot]
        desc = identity.descriptor(
            slot,
            key_sha256=identity.key_digest(public, slot),
            source_sha256=identity.canonical_sha(source),
        )
        arm.update(
            descriptor=desc,
            checkpoint_identity=identity.literal(desc),
            parameters=config.PARAMETERS[config.CELLS[slot][:2]],
            wiring_sha=desc["wiring_sha256"],
        )
        assert cipher in config.CIPHERS
        return Fake(slot)

    def gate(meter: Meter) -> None:
        meter.reserve("real_blocks", 170)
        meter.complete("real_blocks", 170)

    def validate(saved: dict[str, object]) -> None:
        assert read_saved(tmp_path, config.RUN_ID)["status"] == "RUNNING"
        validations.append("RUNNING")
        if fault == "validator":
            raise ValueError("artificial validator failure")
        report._validate_complete(saved, report._Settings(recipe))

    def execute(
        meter: Meter, store: RunStore, summary: dict[str, object], *, test_forwards: dict[str, int]
    ) -> None:
        training._run(
            meter,
            store,
            summary,
            settings=settings,
            gate=gate,
            provider=Panels,
            make=make,
            public_audit=public,
            validate=validate,
            test_forwards=test_forwards,
        )

    monkeypatch.setattr(cli, "_execute", execute)
    monkeypatch.setattr(
        cli, "_report", lambda saved: report._report_files(saved, report._Settings(recipe))
    )
    original_atomic = RunStore._atomic

    def atomic(store: RunStore, target: Path, raw: bytes) -> None:
        if target.name == "run.json":
            proposed = json.loads(raw)
            s = proposed["summary"]
            if (
                fault == "storage"
                and s.get("phase") == "TEST_SCORED"
                and len(s["test"]["keys"]) == 2
            ):
                raise OSError("artificial storage fault")
            if (
                fault == "score"
                and s.get("phase") == "TEST_FORWARDED"
                and s.get("active_slot") == config.SLOTS[1]
            ):
                if proposed["status"] == "RUNNING":
                    raise OSError("artificial score commit fault")
            if proposed["status"] == "SUCCEEDED":
                success_writes.append("SUCCEEDED")
                if fault == "finalize":
                    raise OSError("artificial final write fault")
        original_atomic(store, target, raw)

    monkeypatch.setattr(RunStore, "_atomic", atomic)
    code = cli._run(tmp_path, config.RUN_ID, recipe, policy, Clocks(utc=lambda: now))
    assert code == (0 if fault is None else 3 if fault == "deadline" else 4)
    raw_saved = json.loads((tmp_path / "data" / config.RUN_ID / "run.json").read_bytes())
    assert raw_saved["status"] == (
        "SUCCEEDED" if fault is None else "STOPPED" if fault == "deadline" else "FAILED"
    )
    assert len(success_writes) == (1 if fault in (None, "finalize") else 0)
    if fault in (None, "validator", "finalize"):
        assert validations == ["RUNNING"]
        assert len(updates) == 5600
    if fault in ("restore", "corrupt", "source", "train"):
        assert (config.SLOTS[1], "test") not in requests
    summary = mapping(raw_saved["summary"])
    test = mapping(summary["test"])
    assert test["method"] == config.METHOD and test["source_sha256"] == identity.canonical_sha(
        {"cipher_lab_plugins/public_fake.py": "a" * 64}
    )
    if fault in ("storage", "finalize"):
        assert set(summary) == {"reason", "test"}
        assert len(mapping(test["keys"])) == (1 if fault == "storage" else 28)
    if fault == "deadline":
        assert (tmp_path / "result" / config.RUN_ID / "report.md").is_file()
        work = mapping(summary["work"])
        assert work["completed_test_forward_rows"] == 4
        assert work["completed_train_presentations"] == 600
        assert work["attempted_test_forward_rows"] == 4
    if fault in ("restore", "source", "corrupt", "train"):
        assert requests[-1] == (config.SLOTS[1], "train")
        assert len(mapping(test["keys"])) == 1
    serialized = json.dumps(raw_saved).lower()
    assert not any(
        term in serialized
        for term in ("label_sha", "train_ones", 'majority":', 'frequency":', "keys.bin")
    )


@pytest.mark.parametrize("pin", [None, "bad", "F" * 64])
def test_missing_or_malformed_pin_no_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: str | None
) -> None:
    monkeypatch.delenv(config.SOURCE_PIN_ENV, raising=False)
    if pin is not None:
        monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
    policy = Policy(
        2,
        1,
        1,
        "2026-12-12T00:00:00Z",
        **config.CAPS,
        rss_stop_bytes=config.RSS_BYTES,
        output_bytes=config.OUTPUT_BYTES,
    )
    assert cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, Clocks()) == 4
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["device", "kat"])
def test_initial_failure_has_actual_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    source = {"cipher_lab_plugins/public_fake.py": "a" * 64}
    pin = identity.canonical_sha(source)
    monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
    monkeypatch.setattr(cli, "source_identity", lambda: source)
    monkeypatch.setattr(cli, "_rss", lambda: 0)

    def fail() -> dict[str, object]:
        raise ValueError("fixture admission fail")

    monkeypatch.setattr(cli, "_device", fail if failure == "device" else lambda: {})

    def execute(
        meter: Meter, store: RunStore, summary: dict[str, object], *, test_forwards: dict[str, int]
    ) -> None:
        assert mapping(summary["test"])["source_sha256"] == pin
        summary["phase"] = "KAT"
        raise ValueError("fixture KAT fail; no real KAT called")

    monkeypatch.setattr(cli, "_execute", execute)
    policy = Policy(
        2,
        172800,
        172800,
        "2026-12-13T00:00:00Z",
        **config.CAPS,
        rss_stop_bytes=config.RSS_BYTES,
        output_bytes=config.OUTPUT_BYTES,
    )
    code = cli._run(
        tmp_path,
        config.RUN_ID,
        config.recipe(),
        policy,
        Clocks(utc=lambda: datetime(2026, 12, 11, tzinfo=UTC)),
    )
    assert code == 4
    saved = read_saved(tmp_path, config.RUN_ID)
    summary = mapping(saved["summary"])
    assert mapping(summary["test"])["source_sha256"] == pin
    assert summary["model_identity"] == geometry.MODEL_IDENTITY
    assert summary["phase"] == ("DEVICE" if failure == "device" else "KAT")


def test_source_changes_after_claim_keep_initial_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = {"cipher_lab_plugins/public_fake.py": "a" * 64}
    changed = {"cipher_lab_plugins/public_fake.py": "b" * 64}
    calls = 0

    def source() -> dict[str, str]:
        nonlocal calls
        calls += 1
        return original if calls == 1 else changed

    monkeypatch.setenv(config.SOURCE_PIN_ENV, identity.canonical_sha(original))
    monkeypatch.setattr(cli, "source_identity", source)
    monkeypatch.setattr(cli, "_rss", lambda: 0)
    monkeypatch.setattr(cli, "_device", lambda: pytest.fail("device must not run"))
    policy = Policy(
        2,
        172800,
        172800,
        "2026-12-13T00:00:00Z",
        **config.CAPS,
        rss_stop_bytes=config.RSS_BYTES,
        output_bytes=config.OUTPUT_BYTES,
    )
    assert (
        cli._run(
            tmp_path,
            config.RUN_ID,
            config.recipe(),
            policy,
            Clocks(utc=lambda: datetime(2026, 12, 11, tzinfo=UTC)),
        )
        == 4
    )
    saved = read_saved(tmp_path, config.RUN_ID)
    assert saved["status"] == "FAILED"
    assert mapping(mapping(saved["summary"])["test"])["source_sha256"] == identity.canonical_sha(
        original
    )


def test_stdlib_clean_copy_cli_and_source_shadow(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ("src", "plugins", "configs"):
        shutil.copytree(root / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    script = """
import sys
class NoScience:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch'}: raise AssertionError(fullname)
sys.meta_path.insert(0, NoScience())
from cipher_lab_plugins.direct_block.routed64_completion import cli
from cipher_lab.cli import main
assert cli.source_identity()
raise SystemExit(main())
"""
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(str(tmp_path / n) for n in ("src", "plugins")),
    }
    args = [
        sys.executable,
        "-B",
        "-S",
        "-c",
        script,
        "--plugin",
        "cipher_lab_plugins.direct_block.routed64_completion.cli",
        "check",
        "--config",
        "configs/direct-block-routed64-completion.json",
    ]
    result = subprocess.run(
        args, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert json.loads(result.stdout)["status"] == "VALID"
    shadow = """
import sys, types
from cipher_lab_plugins.direct_block.routed64_completion import cli
m = types.ModuleType('cipher_lab.ciphers.prefix64'); m.__file__ = '/wrong/prefix64.py'
sys.modules[m.__name__] = m
try: cli.source_identity()
except Exception as e:
    assert str(e) == 'SOURCE_CHANGED'
else: raise AssertionError('accepted loaded shadow')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-c", shadow],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
