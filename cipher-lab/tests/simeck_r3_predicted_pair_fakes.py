"""Artificial-only shared fakes for the predicted-pair lifecycle.

No real cipher, key archive, torch optimizer or CUDA device is touched here.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import config
from numpy.typing import NDArray

from cipher_lab.artifacts import read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

NOW = datetime(2026, 12, 13, tzinfo=UTC)
DEADLINE = NOW + timedelta(hours=1)
ROWS = {'train': 6, 'dev': 4, 'test': 8}
DIGEST = 'a' * 64
SOURCE = {'plugins/cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/report.py': 'b' * 64}
Floats = NDArray[np.float32]
Labels = NDArray[np.uint8]
Indices = NDArray[np.intp]


def install_config(monkeypatch: pytest.MonkeyPatch, rows: dict[str, int] = ROWS,
                   epochs: int = 2, batch: int = 4) -> None:
    """Shrink the frozen recipe consistently: rows, epochs, batch and derived caps."""
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict(rows))
    monkeypatch.setattr(config, 'TRAIN_ROWS', rows['train'])
    monkeypatch.setattr(config, 'DEV_ROWS', rows['dev'])
    monkeypatch.setattr(config, 'TEST_ROWS', rows['test'])
    monkeypatch.setattr(config, 'EPOCHS', epochs)
    monkeypatch.setattr(config, 'BATCH_SIZE', batch)
    monkeypatch.setattr(config, 'CAPS', config.count_caps())


def clocks(wall: Callable[[], float] = lambda: 0.,
           now: datetime = NOW) -> Clocks:
    return Clocks(wall=wall, cpu=lambda: 0., utc=lambda: now)


def policy() -> Policy:
    return Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, DEADLINE.isoformat(),
                  real_blocks=config.CAPS['real_blocks'], null_words=config.CAPS['null_words'],
                  rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES,
                  optimizer_updates=config.CAPS['optimizer_updates'],
                  forward_rows=config.CAPS['forward_rows'])


def meter(wall: float = 0., now: datetime = NOW) -> Meter:
    return Meter(policy(), clocks(lambda: wall, now), lambda: 1)


class Panel:
    def __init__(self, rows: int) -> None:
        self.labels = np.tile(np.array([[0], [1]], dtype=np.uint8), (rows // 2, 1))

    def __len__(self) -> int:
        return len(self.labels)

    def batch(self, indices: Indices) -> tuple[Floats, Labels]:
        rows = len(indices)
        bits = np.zeros((rows, config.INPUT_BITS), dtype=np.float32)
        bits[np.arange(rows), (indices * 7) % config.INPUT_BITS] = 1.
        return bits, self.labels[indices]


class FakePanels:
    """Meter-exact stand-in for ``data.Panels`` with an observable admission order."""

    on_test: Callable[[FakePanels], None] | None = None

    def __init__(self, key_id: str, meter_: Meter, predict: Callable[[Floats], Floats],
                 events: dict[str, list[str]], fault: str = '',
                 log: list[str] | None = None) -> None:
        self.key_id, self.fault = key_id, fault
        self.meter, self.predict = meter_, predict
        self.events = events.setdefault(key_id, [])
        self.log = log if log is not None else []
        self.sizes: dict[str, int] = {}
        self.audit: dict[str, object] = {
            'key_id': key_id, 'key_sha256': DIGEST, 'difference': config.DIFFERENCE,
            'anchor_round': config.ANCHOR_ROUND, 'd_rounds': list(config.D_ROUNDS),
            'control_d': list(config.CONTROL_D), 'split_rows': self.sizes,
            'plaintext_sha256': {}, 'mask_sha256': {}, 'label_sha256': {},
            'state_pair_sha256': {},
        }
        self.panels: dict[tuple[str, int, str], Panel] = {}
        self.announced: set[str] = set()

    def _note(self, item: str) -> None:
        self.events.append(item)
        self.log.append(f'{self.key_id}:{item}')

    def prepare(self, split: str) -> None:
        self._note(f'prepare-{split}')
        rows = self.sizes[split] = ROWS[split]
        self.audit['rows'] = sum(self.sizes.values())
        for field in ('plaintext_sha256', 'mask_sha256', 'label_sha256'):
            target = self.audit[field]
            assert isinstance(target, dict)
            target[split] = DIGEST
        pairs = self.audit['state_pair_sha256']
        assert isinstance(pairs, dict)
        pairs[split] = {}
        inputs = np.zeros((rows, 64), dtype=np.float32)
        self.meter.reserve('real_blocks', rows)
        self.meter.complete('real_blocks', rows)
        logits = self.predict(inputs)
        assert logits.shape == inputs.shape
        self.meter.reserve('forward_rows', rows)
        self.meter.complete('forward_rows', rows)

    def panel(self, split: str, rounds: int, arm: str) -> Panel:
        assert split in self.sizes, 'split must be prepared before its panels'
        key = split, rounds, arm
        if key in self.panels:
            return self.panels[key]
        if split == 'test' and 'test' not in self.announced:
            self.announced.add('test')
            if self.on_test is not None:
                self.on_test(self)
        self._note(f'{split}-d{rounds}-{arm}')
        rows = self.sizes[split]
        self.meter.reserve('real_blocks', 2 * rows)
        if self.fault == 'test' and split == 'test':
            raise ValueError('private provider detail')
        self.meter.complete('real_blocks', 2 * rows)
        pairs = self.audit['state_pair_sha256']
        assert isinstance(pairs, dict)
        target = pairs[split]
        assert isinstance(target, dict)
        target[f'd{rounds}-{arm}'] = DIGEST
        self.panels[key] = result = Panel(rows)
        return result

    def train(self, rounds: int, arm: str) -> Panel:
        return self.panel('train', rounds, arm)


class FakePredictor:
    """Raw logits only: the data layer owns the ``>= 0`` threshold and MSB0 packing."""

    def __init__(self, calls: list[int] | None = None) -> None:
        self.calls = calls if calls is not None else []

    def __call__(self, inputs: Floats) -> Floats:
        self.calls.append(len(inputs))
        return (2 * inputs - 1).astype(np.float32)


class FakeEngine:
    """Counts updates and refuses evaluation before a strict restore."""

    def __init__(self, slot: str, updates: list[str], fault: str = '',
                 corrupt: Callable[[], None] | None = None,
                 restored: list[str] | None = None) -> None:
        self.slot, self.fault, self.corrupt = slot, fault, corrupt
        self.updates = updates
        self.log = restored if restored is not None else []
        self.restored = False
        self.identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
        self.payload = self.identity.encode('utf-8')

    def _flagged(self) -> bool:
        return self.slot == f'{config.KEY_IDS[1]}-d4-true'

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        def backward(labels: Labels) -> float:
            return .6

        return backward

    def update(self) -> None:
        self.updates.append(self.slot)

    def predict(self, inputs: Floats) -> Floats:
        assert self.restored, 'predict before strict checkpoint restore'
        rows = len(inputs)
        logits = np.empty((rows, 1), dtype=np.float32)
        logits[:, 0] = np.where(inputs.sum(axis=1) % 2 == 0, .5, -.5)
        if self.fault == 'dev' and self._flagged():
            raise ValueError('private provider detail')
        return logits

    def dump(self) -> bytes:
        if self.corrupt is not None and self._flagged():
            self.corrupt()
        return self.payload

    def restore(self, raw: bytes) -> None:
        if raw != self.payload:
            raise ValueError('private provider detail')
        if self.fault == 'restore' and self._flagged():
            raise ValueError('private provider detail')
        self.restored = True
        self.log.append(self.slot)


def corrupt_model(root: Path, slot: str) -> None:
    (root / 'models' / config.RUN_ID / f'{slot}.pt').write_bytes(b'corrupt')


def saved_summary(root: Path) -> dict[str, object]:
    summary = read_saved(root, config.RUN_ID)['summary']
    assert isinstance(summary, dict)
    return summary


def source_identity() -> dict[str, str]:
    return dict(SOURCE)


__all__ = ('DEADLINE', 'DIGEST', 'FakeEngine', 'FakePanels', 'FakePredictor', 'NOW', 'Panel',
           'ROWS', 'SOURCE', 'clocks', 'corrupt_model', 'install_config', 'meter', 'policy',
           'saved_summary', 'source_identity')
