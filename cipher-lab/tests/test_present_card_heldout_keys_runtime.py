from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest
import torch
from cipher_lab_plugins.innovation1.present_card_fresh import config as pure
from cipher_lab_plugins.innovation1.present_card_fresh import model as card
from cipher_lab_plugins.innovation1.present_card_fresh import runtime as pure_runtime
from cipher_lab_plugins.innovation1.present_card_fresh.layout import STRUCTURE_SHA256
from cipher_lab_plugins.innovation1.present_card_heldout_keys import config
from cipher_lab_plugins.innovation1.present_card_per_pair_key import runtime as paired
from cipher_lab_plugins.innovation1.present_card_swap import views
from torch import nn

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter


def test_seed_constructor_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import runtime

    geometry = dict.fromkeys(('public', 'skinny_column', *(
        f'shared.stems.{s}.indices' for s in ('local', 'word', 'nibble'))), 'b' * 64)
    geometry['shared.stems.nibble.indices'] = STRUCTURE_SHA256
    builds: list[int | None] = []

    class Toy(nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            self.register_parameter('weight', nn.Parameter(torch.tensor([float(seed)])))

    def build(*, init_seed: int | None = None) -> Toy:
        builds.append(init_seed)
        return Toy(config.SEEDS.index(init_seed) if init_seed is not None else -1)

    monkeypatch.setattr(card, 'build', build)
    monkeypatch.setattr(card, 'geometry', lambda _: geometry)
    digests: list[str] = []
    for slot in config.SLOTS:
        seed, condition, repeat = config.slot_identity(slot)
        arm: dict[str, Any] = dict(seed=seed, condition=condition, repeat=repeat)
        bound = runtime.FitRuntime(slot, arm, False, source={'stub/file.py': 'a' * 64},
                                   run_id=config.RUN_ID, origin=0)
        model = bound._runtime._fresh_cpu()
        assert isinstance(model, Toy)
        digests.append(bound.initial_sha)
        arm.update(initial_sha256=bound.initial_sha, parameters=1, geometry=bound.geometry)
        metadata = bound._metadata({'epoch': 2, 'step': 200, 'bce': .6})
        assert metadata['method'] == config.METHOD and metadata['slot'] == slot
        assert metadata['run_id'] == config.RUN_ID and metadata['round'] == 7
        assert metadata['seed'] == seed and metadata['condition'] == condition
        assert metadata['repeat'] == repeat and metadata['initial_sha256'] == digests[-1]
        runtime._require_identity(slot, metadata)
        for field, corrupt in [('seed', seed + 1), ('repeat', 0), ('condition', ''), ('step', 2)]:
            with pytest.raises(ValueError, match='CHECKPOINT_IDENTITY'):
                runtime._require_identity(slot, {**metadata, field: corrupt})
        other = next(candidate for candidate in config.SLOTS if candidate != slot)
        with pytest.raises(ValueError, match='CHECKPOINT_IDENTITY'):
            runtime._require_identity(other, metadata)
        with pytest.raises(ValueError, match='INVALID_DEV_STEP'):
            bound._metadata({'epoch': 2, 'step': 201, 'bce': .6})
    assert len(set(digests)) == 3 and digests[::2] == digests[1::2]
    assert builds == [seed for seed in config.SEEDS for _ in config.CONDITIONS]
    paired.Runtime('fixed-key', origin=0)._fresh_cpu()
    assert builds[-1] is None  # Existing callers still use their default builder.


def test_local_updates_and_train_only_swapping(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import runtime

    monkeypatch.setattr(pure, 'BATCH_SIZE', 4)
    calls: list[tuple[int, int]] = []
    inputs = np.zeros((4, 1, 2, 64), dtype=np.float32)
    inputs[:, :, 1, :] = 1
    labels = np.array([[1], [0], [1], [0]], dtype=np.uint8)
    meter = Meter(Policy(2, 7200, 7200, '2026-12-02T01:00:00Z', real_blocks=0, null_words=0,
                         rss_stop_bytes=2**20, output_bytes=2**20, optimizer_updates=24,
                         forward_rows=0),
                  Clocks(lambda: 0., lambda: 0., lambda: datetime(2026, 12, 2, tzinfo=UTC)),
                  lambda: 1)

    def swap_half(x: Any, *, seed: int, step: int) -> Any:
        assert x is inputs
        calls.append((seed, step))
        return x[:, :, ::-1, :].copy()

    def update(engine: pure_runtime.Runtime, x: Any, y: Any, active: Meter) -> float:
        assert y is labels and active is meter
        assert np.array_equal(x, inputs[:, :, ::-1, :])
        assert engine._learning_rate(active) == pure.learning_rate(calls[-1][1])
        return .6

    def predict(engine: pure_runtime.Runtime, x: Any) -> Any:
        assert x is inputs
        return labels.astype('f4')

    monkeypatch.setattr(views, 'swap_half', swap_half)
    monkeypatch.setattr(pure_runtime.Runtime, 'batch_update', update)
    monkeypatch.setattr(pure_runtime.Runtime, 'predict_inputs', predict)
    for i, slot in enumerate(config.SLOTS):
        engine = runtime.Runtime(slot, origin=2 * i)
        with pytest.raises(ValueError, match='UPDATE_SEQUENCE'):
            engine.batch_update(inputs, labels, meter)
        for _ in range(2):
            meter.reserve('optimizer_updates', 1)
            assert engine.batch_update(inputs, labels, meter) == .6
            meter.complete('optimizer_updates', 1)
        assert engine.predict_inputs(inputs).dtype == np.float32
    assert calls == [(config.SWAP_SEED, n) for _ in config.SLOTS for n in (0, 1)]
