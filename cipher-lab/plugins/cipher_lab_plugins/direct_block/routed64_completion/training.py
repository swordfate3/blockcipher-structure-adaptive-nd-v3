"""Completion adapters around the retained slot runner, not another fit loop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, cast

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import Counts
from ..fit import Floats, Labels, assert_source
from ..present_r45_transfer.data import Panel
from ..routed64_frontier import training as old
from . import config, identity, score
from .score import record


@dataclass(frozen=True)
class _Settings:
    """Typed fixture denominators; production uses only the exact defaults."""

    train_rows: int = config.TRAIN_ROWS
    test_rows: int = config.TEST_ROWS
    batch_size: int = config.BATCH_SIZE
    train_plaintext_sha256: str = config.TRAIN_PLAINTEXT_SHA256
    test_plaintext_sha256: str = config.TEST_PLAINTEXT_SHA256

    def caps(self) -> Counts:
        return _Recipe(self).counts(28, kat=True, train_panels=28, test_panels=28, predictions=28)

    def recipe(self) -> dict[str, object]:
        value = config.recipe()
        value.update(
            train_rows=self.train_rows,
            test_rows=self.test_rows,
            batch_size=self.batch_size,
            tail_batch_rows=self.train_rows % self.batch_size,
            count_caps=dict(self.caps()),
            updates_per_fit=100 * ((self.train_rows + self.batch_size - 1) // self.batch_size),
            train_presentations_per_fit=100 * self.train_rows,
            train_presentations_cap=28 * 100 * self.train_rows,
            test_forward_rows_cap=28 * self.test_rows,
        )
        record(value["panel"]).update(
            train_plaintext_sha256=self.train_plaintext_sha256,
            test_plaintext_sha256=self.test_plaintext_sha256,
        )
        return value


class _Recipe:
    SLOTS, CELLS = config.SLOTS, config.CELLS
    EPOCHS, CHECKPOINT_BYTES, WIDTH = config.EPOCHS, config.CHECKPOINT_BYTES, config.WIDTH
    ORDER_SEED, INIT_SEED = config.ORDER_SEED, config.INIT_SEED
    work_summary = staticmethod(config.work_summary)

    def __init__(self, settings: _Settings) -> None:
        self.TRAIN_ROWS, self.TEST_ROWS = settings.train_rows, settings.test_rows
        self.BATCH_SIZE = settings.batch_size
        if any(
            type(n) is not int or n <= 0 for n in (self.TRAIN_ROWS, self.TEST_ROWS, self.BATCH_SIZE)
        ):
            raise ValueError("invalid adapter settings")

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
            real_blocks=kat * config.KAT_BLOCKS
            + train_panels * self.TRAIN_ROWS
            + test_panels * self.TEST_ROWS,
            null_words=0,
            optimizer_updates=fits
            * self.EPOCHS
            * ((self.TRAIN_ROWS + self.BATCH_SIZE - 1) // self.BATCH_SIZE),
            forward_rows=fits * self.EPOCHS * self.TRAIN_ROWS + predictions * self.TEST_ROWS,
        )


def _run(
    meter: Meter,
    store: RunStore,
    summary: dict[str, object],
    *,
    settings: _Settings,
    gate: Callable[[Meter], None],
    provider: Callable[[Meter], old.Panels],
    make: Callable[[str, dict[str, object]], old.RoutedEngine],
    public_audit: dict[str, object],
    validate: Callable[[dict[str, object]], None],
    test_forwards: dict[str, int],
) -> None:
    recipe = _Recipe(settings)

    class Adapter:
        def __init__(self, meter: Meter) -> None:
            self.provider = provider(meter)
            public_audit.update(self.provider.audit)
            self.audit = public_audit
            test = record(summary["test"])
            test.update(public_audit)

        def panel(self, slot: str, split: str) -> Panel:
            if split == "test":
                # File corruption after activation must be caught BEFORE label request.
                assert_source(store)
                arm = record(record(summary["arms"])[slot])
                selected = record(arm["selected"])
                store.read_model(
                    cast(str, selected["ref"]),
                    identity.digest(selected["sha256"]),
                    recipe.CHECKPOINT_BYTES,
                )
                expected = identity.descriptor(
                    slot,
                    key_sha256=identity.key_digest(public_audit, slot),
                    source_sha256=identity.digest(summary["source_sha256"]),
                )
                if (
                    arm.get("descriptor") != expected
                    or arm.get("checkpoint_identity") != identity.literal(expected)
                    or arm.get("best_reloaded") is not True
                ):
                    raise ValueError("wrong restored per-key checkpoint")
                record(record(summary["test"])["bindings"])[slot] = {
                    "descriptor": expected,
                    "checkpoint_identity": identity.literal(expected),
                    "selected": dict(selected),
                }
                meter.check()
            return self.provider.panel(slot, split)

    def audit_panel(
        slot: str, split: Literal["train", "test"], panel: Panel, arm: dict[str, object]
    ) -> None:
        expected = public_audit.get(f"{split}_plaintext_sha256")
        if panel.plaintext_sha256 != expected:
            raise ValueError("wrong ordered panel identity")
        arm[f"{split}_panel"] = dict(rows=len(panel), plaintext_sha256=panel.plaintext_sha256)

    def before_finalize(update: dict[str, object]) -> None:
        saved = read_saved(store._root, store._run_id)
        if saved["status"] != "RUNNING":
            raise ValueError("completion validator requires RUNNING owner")
        validate({**saved, **update})

    def measure_slot(
        slot: str, cipher: str, train: Labels, logits: Floats, test: Labels
    ) -> dict[str, object]:
        return score.measure(cipher, train, logits, test)

    old.run(
        meter,
        store,
        summary,
        gate=gate,
        make_panels=Adapter,
        make=make,
        measure_slot=measure_slot,
        aggregate=score.aggregate,
        test_forwards=test_forwards,
        recipe=recipe,
        audit_panel=audit_panel,
        before_finalize=before_finalize,
    )


def production(
    meter: Meter, store: RunStore, summary: dict[str, object], *, test_forwards: dict[str, int]
) -> None:
    assert_source(store)
    import torch

    from ..present_r3_key_control.runtime import configure
    from . import data, report, runtime

    assert_source(store)
    device = torch.device(config.GPU_DEVICE)
    summary["runtime"] = configure(device)
    public: dict[str, object] = {}
    make = runtime.make_engine_factory(
        device, public, source_sha256=identity.digest(summary["source_sha256"])
    )
    _run(
        meter,
        store,
        summary,
        settings=_Settings(),
        gate=data.gate,
        provider=data.production,
        make=make,
        public_audit=public,
        validate=report.validate_complete,
        test_forwards=test_forwards,
    )
