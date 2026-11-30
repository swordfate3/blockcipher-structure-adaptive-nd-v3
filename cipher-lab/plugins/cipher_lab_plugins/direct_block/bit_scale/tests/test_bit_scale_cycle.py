from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.bit_scale import config, data, training
from cipher_lab_plugins.direct_block.bit_structure.data import Bytes, Floats, Words

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter


@pytest.mark.parametrize('restore_fault', [False, True])
def test_matched_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_fault: bool,
) -> None:
    for name, value in dict(TRAIN_SMALL=4, TRAIN_LARGE=9, DEV=2, TEST=3, BATCH=2,
                            STEPS=5, DEV_STEPS=(2, 5)).items():
        monkeypatch.setattr(config, name, value)
    caps = config.counts()
    policy = Policy(2, 60, 60, (datetime.now(UTC) + timedelta(seconds=59)).isoformat(),
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES, **caps)
    meter = Meter(policy, Clocks(), lambda: 1)
    store = RunStore.claim(tmp_path, 'fixture', output_bytes=config.OUTPUT_BYTES,
                           needs_models=True, model_slots=config.SLOTS,
                           source_supplier=lambda: {'fixture/x.py': '1' * 64})
    restored: list[str] = []
    test_calls: list[int] = []
    fitted: dict[str, list[int]] = {}
    first_batches: dict[str, list[Floats]] = {}

    class StubEngine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            fitted[slot] = []
            first_batches[slot] = []

        def train_forward(self, inputs: Floats) -> Callable[[Bytes], float]:
            fitted[self.slot].append(len(inputs))
            if len(first_batches[self.slot]) < 2:
                first_batches[self.slot].append(inputs.copy())
            return lambda _: .7

        def update(self) -> None:
            return None

        def predict(self, inputs: Floats) -> Floats:
            return np.zeros((len(inputs), 1), dtype=np.float32)

        def dump(self) -> bytes:
            return self.slot.encode()

        def restore(self, raw: bytes) -> None:
            assert raw == self.slot.encode()
            if restore_fault and self.slot == config.SLOTS[-1]:
                raise ValueError('fixture restore failure')
            restored.append(self.slot)

    def fake_encrypt(rows: Words, key: tuple[int, ...], depth: int) -> Words:
        assert depth == 4
        if not restored and len(rows) == config.TEST:
            raise AssertionError('TEST requested before restores')
        if len(rows) == config.TEST:
            assert restored == list(config.SLOTS)
            test_calls.append(key[0])
        return ((rows & np.uint32(1)) << np.uint32(31)).copy()

    def make(slot: str, arm: dict[str, object], seed: int) -> StubEngine:
        arm.update(parameters=config.PARAMS, initial_sha256=format(seed, '064x'))
        return StubEngine(slot)

    def gate(m: Meter) -> None:
        m.reserve('real_blocks', config.KAT_BLOCKS)
        m.complete('real_blocks', config.KAT_BLOCKS)

    keys = iter((1, 2))
    summary: dict[str, Any] = {}

    def execute() -> None:
        training.run(meter, store, summary, gate=gate, make=make, make_panels=lambda m: (
            data.make_panels(m, lambda _: next(keys), fake_encrypt,
                             sizes=(9, 2, 3), sample=lambda n, _: np.arange(n, dtype=np.uint32))))

    if restore_fault:
        with pytest.raises(ValueError, match='fixture restore failure'):
            execute()
        assert not test_calls
    else:
        execute()
        assert summary['phase'] == 'COMPLETE'
        assert read_saved(tmp_path, 'fixture')['status'] == 'SUCCEEDED'
        assert test_calls == [1, 2]
        for repeat in ('r1', 'r2'):
            for a, b in zip(first_batches[f'{repeat}-small'], first_batches[f'{repeat}-large'],
                            strict=True):
                assert np.array_equal(a, b)
            assert summary['test'][repeat]['paired_large_minus_small']['left_only'] == 0
        assert summary['dev_evaluations'] == 8
        for arm in summary['arms'].values():
            assert [point['step'] for point in arm['dev']] == [2, 5]
            assert arm['selected']['step'] == 2
    assert list(fitted) == list(config.SLOTS)
    assert all(lengths == [2, 2, 2, 2, 1] for lengths in fitted.values())
    for name, expected in config.counts(test=not restore_fault).items():
        assert meter.snapshot()[f'completed_{name}'] == expected
