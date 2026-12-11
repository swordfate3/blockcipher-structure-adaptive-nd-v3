"""Explicit literal public metadata; never production keys or scientific labels."""

from __future__ import annotations

from hashlib import sha256
from typing import cast

from cipher_lab_plugins.direct_block.routed64_completion import config, geometry, identity
from test_routed64_completion_score import fixture_score


def audit() -> dict[str, object]:
    return dict(
        train_rows=config.TRAIN_ROWS,
        test_rows=config.TEST_ROWS,
        train_plaintext_sha256=config.TRAIN_PLAINTEXT_SHA256,
        test_plaintext_sha256=config.TEST_PLAINTEXT_SHA256,
        key_archive_sha256=config.KEY_ARCHIVE_SHA256,
        key_archives={
            "routed64-v1": {"sha256": config.KEY_ARCHIVE_SHA256, "bytes": 80},
            "simeck-cham-v1": {"sha256": "d" * 64, "bytes": 64},
        },
        key_archive_ids=dict(identity.ARCHIVES),
        key_sha256={
            cipher: {
                f"k{k:02d}": sha256(f"public-{cipher}-{k}".encode()).hexdigest() for k in (1, 2)
            }
            for cipher in config.CIPHERS
        },
    )


def seed(source: dict[str, str]) -> dict[str, object]:
    return dict(
        method=config.METHOD,
        model_identity=geometry.MODEL_IDENTITY,
        source_sha256=identity.canonical_sha(source),
        keys={},
        activated={},
        boundary=None,
        bindings={},
    )


def complete() -> dict[str, object]:
    from cipher_lab_plugins.direct_block.routed64_completion import score

    source = {"cipher_lab_plugins/public_fixture.py": "f" * 64}
    public = audit()
    test = {**seed(source), **public}
    keys: dict[str, object] = {}
    arms: dict[str, object] = {}
    bindings: dict[str, object] = {}
    artifacts: dict[str, object] = {}
    for slot, (cipher, rounds, key) in config.CELLS.items():
        desc = identity.descriptor(
            slot,
            key_sha256=identity.key_digest(public, slot),
            source_sha256=identity.canonical_sha(source),
        )
        selected = dict(
            epoch=100,
            step=209800,
            train_bce=0.7,
            ref=f"model/{slot}.pt",
            sha256=sha256(slot.encode()).hexdigest(),
        )
        binding = dict(
            descriptor=desc, checkpoint_identity=identity.literal(desc), selected=selected
        )
        bindings[slot] = binding
        arms[slot] = dict(
            slot=slot,
            cipher=cipher,
            rounds=rounds,
            key=key,
            init_seed=73,
            parameters=config.PARAMETERS[cipher, rounds],
            epochs_completed=100,
            fit_attempted=True,
            fit_completed=True,
            best_reloaded=True,
            test_activated=True,
            wiring_sha=geometry.wiring_sha(cipher),
            **binding,
            train=[dict(epoch=e, step=e * 2098, train_bce=0.7) for e in range(1, 101)],
        )
        keys[slot] = fixture_score(cipher)
        artifacts[f"model/{slot}.pt"] = dict(
            kind="model", bytes=64 * 2**20, sha256=selected["sha256"]
        )
    counts = {
        f"{stage}_{unit}": n
        for stage in ("attempted", "completed")
        for unit, n in config.CAPS.items()
    }
    counts.update(wall_elapsed_seconds=1.0, cpu_elapsed_seconds=1.0, rss_bytes=0)
    forwards = dict.fromkeys(("attempted", "completed"), 28 * config.TEST_ROWS)
    work = config.work_summary(counts, arms, test_forwards=forwards)
    test.update(
        keys=keys,
        activated=dict.fromkeys(config.SLOTS, True),
        bindings=bindings,
        boundary=score.aggregate(keys),
        work=work,
    )
    policy = dict(
        schema=2,
        wall_seconds=config.WALL_SECONDS,
        cpu_seconds=config.CPU_SECONDS,
        deadline_utc="2026-12-13T00:00:00+00:00",
        rss_stop_bytes=config.RSS_BYTES,
        output_bytes=config.OUTPUT_BYTES,
        **config.CAPS,
    )
    summary = dict(
        method=config.METHOD,
        model_identity=geometry.MODEL_IDENTITY,
        source_sha256=identity.canonical_sha(source),
        test=test,
        arms=arms,
        panel=public,
        device=dict(
            uuid=config.GPU_UUID,
            physical_gpu_index=1,
            logical_device="cuda:0",
            name="NVIDIA RTX A6000",
            free_bytes_at_admission=config.GPU_FREE_BYTES,
        ),
        work=work,
        phase="COMPLETE",
        active_slot=None,
        public_kat="PASSED",
        test_admitted=True,
        dev_selections=0,
        retry_count=0,
        train_plaintext_sha256=config.TRAIN_PLAINTEXT_SHA256,
        test_plaintext_sha256=config.TEST_PLAINTEXT_SHA256,
    )
    return dict(
        schema=1,
        status="SUCCEEDED",
        run_id=config.RUN_ID,
        run_ref=f"data/{config.RUN_ID}/run.json",
        run_sha256="e" * 64,
        source=source,
        recipe=config.recipe(),
        policy=policy,
        counts=counts,
        summary=summary,
        artifacts=artifacts,
    )


def mapping(value: object) -> dict[str, object]:
    return cast(dict[str, object], value)
