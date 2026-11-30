from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.bit_structure.data import Bytes, Floats, Words
from cipher_lab_plugins.direct_block.round_scale import config, training

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter


@pytest.mark.parametrize('fault', ['none', 'restore', 'identity'])
def test_round_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    for name, value in dict(TRAIN=9, DEV=2, TEST=3, BATCH=2, STEPS=5, DEV_STEPS=(2, 5)).items():
        monkeypatch.setattr(config, name, value)
    policy = Policy(2, 60, 60, (datetime.now(UTC) + timedelta(seconds=59)).isoformat(),
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES,
                    **config.counts())
    meter = Meter(policy, Clocks(), lambda: 1)
    store = RunStore.claim(tmp_path, 'fixture', output_bytes=config.OUTPUT_BYTES,
                           needs_models=True, model_slots=config.SLOTS,
                           source_supplier=lambda: {'fixture/x.py': '1' * 64})
    restored: list[str] = []
    tests: list[int] = []
    batches: dict[str, list[Floats]] = {}

    class StubEngine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            batches[slot] = []

        def train_forward(self, inputs: Floats) -> Callable[[Bytes], float]:
            batches[self.slot].append(inputs.copy())
            return lambda _: .7

        def update(self) -> None:
            pass

        def predict(self, inputs: Floats) -> Floats:
            return np.zeros((len(inputs), 1), dtype=np.float32)

        def dump(self) -> bytes:
            return self.slot.encode()

        def restore(self, raw: bytes) -> None:
            assert raw == self.slot.encode()
            if fault == 'restore' and self.slot == 'r6':
                raise ValueError('fixture restore')
            restored.append(self.slot)

    def charge(m: Meter, n: int) -> None:
        m.reserve('real_blocks', n)
        m.complete('real_blocks', n)

    class StubPanel:
        def points(self, split: str) -> Words:
            if split == 'test':
                assert restored == list(config.SLOTS)
            return np.arange({'train': 9, 'dev': 2, 'test': 3}[split], dtype=np.uint32)

        def label(self, rounds: int, split: str) -> Bytes:
            points = self.points(split)
            if split == 'test':
                tests.append(rounds)
            charge(meter, len(points))
            return ((points + rounds) % 2).astype(np.uint8)[:, None]

    def make(slot: str, arm: dict[str, object], seed: int) -> StubEngine:
        assert seed == config.INIT_SEED
        arm.update(parameters=config.PARAMS, initial_sha256=(
            '2' if fault == 'identity' and slot == 'r6' else '1') * 64)
        return StubEngine(slot)

    summary: dict[str, Any] = {}

    def execute() -> None:
        training.run(meter, store, summary, gate=lambda m: charge(m, config.KAT_BLOCKS),
                     make_panel=lambda _: StubPanel(), make=make)

    if fault != 'none':
        message = 'fixture restore' if fault == 'restore' else 'identity'
        with pytest.raises(ValueError, match=message):
            execute()
        assert not tests
        return
    execute()
    assert tests == list(config.ROUNDS)
    assert read_saved(tmp_path, 'fixture')['status'] == 'SUCCEEDED'
    assert summary['phase'] == 'COMPLETE' and summary['stop_reason'] == 'FIXED_MATRIX_COMPLETE'
    assert summary['train_presentations'] == 18 and summary['dev_evaluations'] == 4
    assert [len(batch) for batch in batches['r5']] == [2, 2, 2, 2, 1]
    for left, right in zip(batches['r5'], batches['r6'], strict=True):
        np.testing.assert_array_equal(left, right)
    for slot in config.SLOTS:
        assert set(summary['test'][slot]) == {'model', 'constant'}
        assert set(summary['split_hashes'][slot]) == {'train', 'dev', 'test'}
        assert summary['arms'][slot]['selected']['step'] == 2
        assert summary['arms'][slot]['optimizer_updates'] == 5
    for name, expected in config.counts().items():
        assert meter.snapshot()[f'completed_{name}'] == expected
