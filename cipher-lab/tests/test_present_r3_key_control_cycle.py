"""Exercise the training schedule and deterministic gate with artificial fixtures."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present64_frontier.data import Panel
from cipher_lab_plugins.direct_block.present_r3_key_control import config, runtime, training

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped


def _meter(*, updates: int, forwards: int, blocks: int = 0, wall: int = 600) -> Meter:
    policy = Policy(2, wall, 600, '2030-01-02T00:00:00Z', rss_stop_bytes=2**30,
                    output_bytes=2**20, real_blocks=blocks, null_words=0,
                    optimizer_updates=updates, forward_rows=forwards)
    ticks = count()
    clocks = Clocks(wall=lambda: next(ticks) / 100, cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    return Meter(policy, clocks, lambda: 1)


@pytest.mark.parametrize('fault', [None, 'preflight', 'verify', 'reload', 'score'])
def test_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None) -> None:
    for name, value in dict(TRAIN_ROWS=5, TEST_ROWS=3, EPOCHS=2, BATCH_SIZE=2).items():
        monkeypatch.setattr(config, name, value)
    slots = config.SLOTS
    keys = ('K01', 'K02')
    blocks = config.KAT_BLOCKS + 16
    meter = _meter(updates=24, forwards=52, blocks=blocks)
    store = RunStore.claim(tmp_path, 'fixture', output_bytes=2**20, needs_models=True,
                           model_slots=slots,
                           source_supplier=lambda: {'fixture/source.py': 'a' * 64})
    store.write_snapshot({'recipe': {'test_fixture': True}, 'policy': {'test_fixture': True}})
    trace: list[tuple[object, ...]] = []
    batches: dict[str, list[bytes]] = {slot: [] for slot in slots}
    labels: dict[str, list[bytes]] = {slot: [] for slot in slots}
    predictions: dict[str, list[bytes]] = {slot: [] for slot in slots}
    panels = {
        (key, split): Panel(np.arange(start, start + rows, dtype=np.uint64),
                            np.full((rows, 64), bit, dtype=np.uint8))
        for bit, key in enumerate(keys)
        for split, start, rows in (('train', 10, 5), ('test', 20, 3))
    }
    metadata: dict[str, object] = {'sha256': 'f' * 64, 'train_sha256': 'c' * 64}
    result: dict[str, object] = {'paired': {'difference': 0.0}}
    summary: dict[str, object] = {'runtime': {'device': 'fixture'}}

    class FakeEngine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.reloaded = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            batches[self.slot].append(inputs.tobytes())

            def backward(y: Labels) -> float:
                labels[self.slot].append(y.tobytes())
                return len(y) / 2

            return backward

        def update(self) -> None:
            pass

        def predict(self, inputs: Floats) -> Floats:
            assert self.reloaded
            predictions[self.slot].append(inputs.tobytes())
            return np.full(inputs.shape, slots.index(self.slot) + 1, dtype=np.float32)

        def dump(self) -> bytes:
            trace.append(('save', self.slot))
            return self.slot.encode()

        def restore(self, raw: bytes) -> None:
            assert raw == self.slot.encode()
            trace.append(('reload', self.slot))
            if fault == 'reload' and self.slot == slots[-1]:
                raise ValueError('injected reload fault')
            self.reloaded = True

    def make(slot: str, seed: int, arm: dict[str, object]) -> FakeEngine:
        trace.append(('make', slot, seed))
        assert arm['key_verification'] == 'PASSED'
        arm['wiring_sha'] = 'b' * 64
        return FakeEngine(slot)

    read_model = RunStore.read_model

    def read(owner: RunStore, ref: str, digest: str, limit: int) -> bytes:
        assert owner is store
        slot = Path(ref).stem
        trace.append(('read', slot))
        assert digest == sha256(slot.encode()).hexdigest()
        return read_model(owner, ref, digest, limit)

    monkeypatch.setattr(RunStore, 'read_model', read)

    def gate(ledger: Meter) -> None:
        trace.append(('kat',))
        ledger.reserve('real_blocks', config.KAT_BLOCKS)
        ledger.complete('real_blocks', config.KAT_BLOCKS)

    def preflight(ledger: Meter, evidence: dict[str, object]) -> None:
        assert ledger is meter
        trace.append(('preflight',))
        if fault == 'preflight':
            evidence['status'] = 'FAILED'
            raise ValueError('injected preflight fault')
        evidence['status'] = 'PASSED'

    def load(key_id: str, split: str) -> Panel:
        event = ('labels', key_id, split)
        assert event not in trace
        trace.append(event)
        saved: Any = read_saved(tmp_path, 'fixture')['summary']
        assert saved['preflight']['status'] == 'PASSED'
        if split == 'test':
            assert all(saved['arms'][slot]['best_reloaded'] for slot in slots)
            assert all(len(saved['arms'][slot]['train']) == 2 for slot in slots)
        panel = panels[key_id, split]
        meter.reserve('real_blocks', len(panel))
        meter.complete('real_blocks', len(panel))
        return panel

    def verify(key_id: str) -> None:
        trace.append(('verify', key_id))
        assert ('labels', key_id, 'train') in trace
        if fault == 'verify' and trace.count(('verify', 'K02')) == 2:
            raise ValueError('injected verification fault')

    def stage(ledger: Meter) -> training.PanelSource:
        assert ledger is meter
        trace.append(('panels',))
        return metadata, load, verify

    def measure(train: Mapping[str, Labels], logits: Mapping[str, Floats],
                test: Mapping[str, Labels]) -> dict[str, object]:
        trace.append(('score',))
        assert set(train) == set(test) == set(keys)
        assert tuple(logits) == slots
        for key_id in keys:
            np.testing.assert_array_equal(train[key_id], panels[key_id, 'train'].labels)
            np.testing.assert_array_equal(test[key_id], panels[key_id, 'test'].labels)
        for i, slot in enumerate(slots, 1):
            assert logits[slot].dtype == np.float32 and not logits[slot].flags.writeable
            np.testing.assert_array_equal(logits[slot], np.full((3, 64), i, dtype=np.float32))
        if fault == 'score':
            raise ValueError('injected score fault')
        return result

    def execute() -> None:
        training.run(meter, store, summary, gate=gate, preflight=preflight,
                     make_panels=stage, make=make, measure=measure)

    if fault is not None:
        with pytest.raises(ValueError, match='injected'):
            execute()
        saved: Any = read_saved(tmp_path, 'fixture')
        assert saved['status'] == 'RUNNING' and 'test' not in saved['summary']
        if fault != 'score':
            assert all(event[0] != 'labels' or event[2] != 'test' for event in trace)
            assert all(not batches for batches in predictions.values())
        if fault == 'preflight':
            assert trace == [('kat',), ('preflight',)]
            assert summary['preflight'] == {'status': 'FAILED'}
        elif fault == 'verify':
            assert trace[-1] == ('verify', 'K02')
            assert saved['summary']['arms'][slots[1]]['epochs_completed'] == 2
        elif fault == 'reload':
            assert trace[-1] == ('reload', slots[-1])
            assert not saved['summary']['arms'][slots[-1]]['best_reloaded']
        return

    execute()
    expected: list[tuple[object, ...]] = [('kat',), ('preflight',), ('panels',)]
    for i, slot in enumerate(slots):
        key_id, seed = config.ARMS[slot]
        if i < 2:
            expected.append(('labels', key_id, 'train'))
        expected.extend((('verify', key_id), ('make', slot, seed), ('save', slot)))
    for slot in slots:
        expected.extend((('read', slot), ('reload', slot)))
    expected.extend((('labels', 'K01', 'test'), ('labels', 'K02', 'test'), ('score',)))
    assert trace == expected
    success: Any = read_saved(tmp_path, 'fixture')
    receipt = success['summary']
    assert success['status'] == 'SUCCEEDED' and receipt['phase'] == 'COMPLETE'
    assert receipt['public_kat'] == 'PASSED' and receipt['panel'] == metadata
    assert receipt['test'] == result and receipt['key_batch_id'] == config.KEY_BATCH_ID
    assert receipt['key_batch_sha256'] == config.KEY_BATCH_SHA256
    assert receipt['runtime'] == summary['runtime']
    for status in ('attempted', 'completed'):
        assert success['counts'][f'{status}_optimizer_updates'] == 24
        assert success['counts'][f'{status}_forward_rows'] == 52
        assert success['counts'][f'{status}_real_blocks'] == blocks
    for slot, (key_id, seed) in config.ARMS.items():
        assert batches[slot] == batches[slots[0]]
        assert [len(batch) // (64 * 4) for batch in batches[slot]] == [2, 2, 1] * 2
        assert predictions[slot] == predictions[slots[0]]
        assert [len(batch) // (64 * 4) for batch in predictions[slot]] == [2, 1]
        arm = receipt['arms'][slot]
        assert (arm['slot'], arm['key_id'], arm['init_seed']) == (slot, key_id, seed)
        assert (arm['key_verification'], arm['wiring_sha']) == ('PASSED', 'b' * 64)
        assert arm['train_label_sha256'] == sha256(panels[key_id, 'train'].labels.data).hexdigest()
        assert arm['train_panel_sha256'] == panels[key_id, 'train'].digest()
        assert arm['best_reloaded'] and arm['epochs_completed'] == 2
        assert [point['train_bce'] for point in arm['train']] == [0.9, 0.9]
        assert arm['selected']['epoch'] == 2
        assert arm['prepared_counts']['completed_optimizer_updates'] == 6
        assert arm['prepared_counts']['completed_forward_rows'] == 10
    assert labels[slots[0]] == labels[slots[3]] != labels[slots[1]] == labels[slots[2]]


@pytest.mark.parametrize('fault', [None, 'state', 'output', 'wall'])
def test_preflight(monkeypatch: pytest.MonkeyPatch, fault: str | None) -> None:
    meter = _meter(updates=0, forwards=0, wall=1 if fault == 'wall' else 600)
    trace: list[str] = []
    assets: list[tuple[Floats, Labels]] = []
    seeds: list[int] = []
    device = torch.device('cpu')

    class Replay:
        def __init__(self, i: int) -> None:
            self.i = i
            self.updated = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            trace.append('train')
            assert inputs.shape == (250, 64) and inputs.dtype == np.float32

            def backward(labels: Labels) -> float:
                assert labels.shape == (250, 64) and labels.dtype == np.uint8
                assets.append((inputs.copy(), labels.copy()))
                if fault == 'wall':
                    while True:
                        meter.check()
                return .5

            return backward

        def update(self) -> None:
            assert not self.updated
            self.updated = True
            trace.append('update')

        def predict(self, inputs: Floats) -> Floats:
            assert self.updated
            trace.append('predict')
            np.testing.assert_array_equal(inputs, assets[-1][0])
            return np.full_like(inputs, self.i if fault == 'output' else 1)

        def replay_state(self) -> dict[str, torch.Tensor]:
            assert self.updated
            return {'weight': torch.tensor([self.i if fault == 'state' else 1.0])}

    def make(actual: torch.device, seed: int, identity: str) -> Replay:
        assert actual == device
        seeds.append(seed)
        return Replay(len(seeds))

    monkeypatch.setattr(runtime, 'make_engine', make)
    evidence: dict[str, object] = {}

    if fault == 'wall':
        with pytest.raises(Stopped, match='WALL_LIMIT'):
            runtime.preflight(meter, evidence, device=device)
        assert evidence['status'] == 'STOPPED'
        assert evidence['completed_forward_rows'] == 250
        assert evidence['attempted_optimizer_updates'] == 0
    else:
        if fault is not None:
            with pytest.raises(ValueError, match='replay'):
                runtime.preflight(meter, evidence, device=device)
            assert evidence['status'] == 'FAILED'
        else:
            runtime.preflight(meter, evidence, device=device)
            assert evidence['status'] == 'PASSED'
        assert evidence['batch_rows'] == 250 and evidence['replays'] == 2
        assert len(seeds) == 2 and seeds[0] == seeds[1] == evidence['init_seed']
        assert trace == ['train', 'update', 'predict'] * 2
        np.testing.assert_array_equal(assets[0][0], assets[1][0])
        np.testing.assert_array_equal(assets[0][1], assets[1][1])
        assert evidence['state_equal'] == (fault != 'state')
        assert evidence['output_equal'] == (fault != 'output')
        for status in ('attempted', 'completed'):
            assert evidence[f'{status}_optimizer_updates'] == 2
            assert evidence[f'{status}_forward_rows'] == 1000
    wall_seconds = evidence['wall_seconds']
    assert isinstance(wall_seconds, float) and wall_seconds > 0
    assert meter.snapshot()['attempted_optimizer_updates'] == 0
    assert meter.snapshot()['attempted_forward_rows'] == 0


def test_runtime_flags_precede_shared_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    enabled = False
    warn_only_flag = True

    def set_algorithms(mode: bool, *, warn_only: bool = False) -> None:
        nonlocal enabled, warn_only_flag
        enabled = mode
        warn_only_flag = warn_only

    monkeypatch.setattr(torch, 'use_deterministic_algorithms', set_algorithms)
    monkeypatch.setattr(torch, 'are_deterministic_algorithms_enabled', lambda: enabled)
    monkeypatch.setattr(torch, 'is_deterministic_algorithms_warn_only_enabled',
                        lambda: warn_only_flag)
    monkeypatch.setattr(torch.backends.cudnn, 'deterministic', False)
    monkeypatch.setattr(torch.backends.cudnn, 'version', lambda: 90000)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda device: 'fixture CUDA device')
    device = torch.device('cuda:0')
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)

    def shared() -> dict[str, object]:
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.backends.cudnn.deterministic
        return {'amp': False, 'deterministic_algorithms': True, 'cudnn_deterministic': True}

    monkeypatch.setattr(runtime, 'configure_runtime', shared)
    with pytest.raises(ValueError, match='CUBLAS_WORKSPACE_CONFIG'):
        runtime.configure(device)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    actual = runtime.configure(device)
    assert actual['python'] and actual['torch']
    assert actual['cuda'] == torch.version.cuda and actual['cudnn'] == 90000
    assert actual['device'] == 'cuda:0' and actual['device_name'] == 'fixture CUDA device'
    assert actual['cublas_workspace_config'] == ':16:8'
    assert actual['deterministic_algorithms'] and actual['cudnn_deterministic']
    assert actual['deterministic_warn_only'] is False
