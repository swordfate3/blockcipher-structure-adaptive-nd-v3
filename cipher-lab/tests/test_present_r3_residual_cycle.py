"""Exercise the lifecycle with artificial panels and engines."""
import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.fit import Engine, Floats, Labels
from cipher_lab_plugins.direct_block.present64_frontier.data import Panel
from cipher_lab_plugins.direct_block.present_r3_residual_stability import (
    cli,
    config,
    report,
    runtime,
    training,
)
from cipher_lab_plugins.direct_block.routed_lstm import model as routed_model
from cipher_lab_plugins.direct_block.routed_lstm.geometry import wiring_indices
from test_present_r3_residual_observe import _ToyOptimizer
from torch import nn

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, RunStore, _encode, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter


def test_recipe() -> None:
    assert config.CAPS == {
        'real_blocks': 1_179_664, 'null_words': 0, 'optimizer_updates': 1_678_400,
        'forward_rows': 419_954_688,
    }
    assert len(config.PROBE_STEPS) == 311 and config.PROBE_STEPS[-1] == 209_799
    assert config.PROBE_ROWS == 77_538


def test_runtime_variant_checkpoint_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, int, bool]] = []

    def build(cipher: str, arm: str, seed: int, *, residual: bool = False) -> nn.Module:
        calls.append((cipher, arm, seed, residual))
        model = nn.Module()
        model.register_parameter('w', nn.Parameter(torch.tensor([.125, -.25])))
        (gather,) = wiring_indices(cipher, arm)
        routes = nn.ModuleList([nn.Module(), nn.Module()])
        for route in routes:
            route.register_buffer('indices', torch.tensor(gather), persistent=False)
        model.add_module('routes', routes)
        return model

    optimizers: list[tuple[tuple[nn.Parameter, ...], dict[str, object]]] = []

    def fake_rmsprop(params: Iterable[nn.Parameter], **options: object) -> _ToyOptimizer:
        tensors = tuple(params)
        optimizers.append((tensors, options))
        return _ToyOptimizer(tensors)

    monkeypatch.setattr(routed_model, 'build', build)
    monkeypatch.setattr(f'{runtime.__name__}.torch.optim.RMSprop', fake_rmsprop)
    monkeypatch.setattr(config, 'PARAMETERS', 2)
    slots = config.SLOTS[:2]
    device = torch.device('cpu')
    a: dict[str, object] = {}
    b: dict[str, object] = {}
    original = runtime.make_engine(device, slots[0], 71, a)
    residual = runtime.make_engine(device, slots[1], 71, b)
    assert calls == [('present', 'routed', 71, False), ('present', 'routed', 71, True)]
    assert a['initial_sha256'] == b['initial_sha256']
    assert a['checkpoint_identity'] != b['checkpoint_identity']
    assert [options for _, options in optimizers] == [{
        'lr': .001, 'alpha': .9, 'eps': 1e-7, 'momentum': 0., 'centered': False,
        'weight_decay': 0., 'foreach': False,
    }] * 2
    assert original._optimizer is not residual._optimizer
    assert original._model.get_parameter('w').data_ptr() != (
        residual._model.get_parameter('w').data_ptr()
    )
    raw = original.dump()
    original.restore(raw)
    with pytest.raises(ValueError, match='invalid checkpoint identity'):
        residual.restore(raw)


@pytest.mark.parametrize('fault', [
    None, 'invalid_probe', 'label', 'init', 'update', 'restore', 'hash', 'payload_write',
    'payload_metadata', 'payload_oversize',
])
def test_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None) -> None:
    payload_fault = fault in ('payload_write', 'payload_metadata', 'payload_oversize')
    if fault == 'payload_oversize':
        monkeypatch.setattr(config, 'RECOVERY_MAX_RAW_BYTES', 1024)
    epochs = 100 if payload_fault else 2
    probe_steps = tuple(range(300)) if payload_fault else (0, 5)
    for key, val in {'TRAIN_ROWS': 5, 'TEST_ROWS': 3, 'EPOCHS': epochs,
                     'BATCH_SIZE': 2, 'PROBE_STEPS': probe_steps}.items():
        monkeypatch.setattr(config, key, val)
    slots = config.SLOTS
    metadata = config.panel_identity()
    keys = ('K01', 'K02')
    panels = {
        (key, split): Panel(np.arange(start, start + rows, dtype=np.uint64),
                            np.full((rows, 64), bit, dtype=np.uint8))
        for bit, key in enumerate(keys)
        for split, start, rows in [('train', 1, 5), ('test', 8, 3)]
    }
    pins = {key: {field: value for split in ('train', 'test')
                  for field, value in training.label_identity(panels[key, split], split).items()}
            for key in keys}
    if fault == 'label':
        pins['K02']['train_label_sha256'] = '0' * 64
    monkeypatch.setattr(config, 'LABEL_PINS', pins)
    policy = Policy(2, 240, 240, '2030-01-02T00:00:00Z', rss_stop_bytes=2**30, output_bytes=2**20,
                    **config.counts(8, kat=True, train_panels=2, test_panels=2, predictions=8))
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    events: list[tuple[str, ...]] = []
    batches: dict[str, list[bytes]] = {slot: [] for slot in slots}

    class Fake:
        def __init__(self, slot: str) -> None:
            self.slot, self.step = slot, 0
            self.ready = False
            self.group: list[dict[str, object]] = []
            self.trace: list[dict[str, object]] = []
            self.inputs = np.empty((0, 64), dtype=np.float32)

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            batches[self.slot].append(inputs.tobytes())
            self.inputs = inputs
            return lambda labels: .01

        def update(self) -> None:
            if fault == 'update' and self.slot == slots[1] and self.step == 5:
                raise ValueError('failed update')
            if self.step in config.PROBE_STEPS:
                record: dict[str, object] = {'step': self.step, 'rows': len(self.inputs),
                                             'input_sha256': sha256(self.inputs).hexdigest()}
                if fault == 'invalid_probe' and self.slot == slots[1] and self.step == 0:
                    record.update(status='INVALID', reason='INVALID_PROBE_NUMERICS',
                                  branches=None, grad_rms=None)
                else:
                    record.update(branches={branch: {'std_rms': .12345678901234567,
                                                     'group_cov_rms': [.23456789012345678] * 4}
                                            for branch in ('native', 'skip', 'readout')},
                                  grad_rms=[.34567890123456789] * 4)
                self.trace.append(record)
            self.step += 1
            if self.step % 3 == 0:
                self.group.append({'epoch': self.step // 3, 'rows': 5, 'groups': [
                    {'bce': .12345678901234567, 'correct_bits': 41, 'bits': 80, 'accuracy': 41 / 80}
                    for _ in range(4)
                ]})

        def predict(self, inputs: Floats) -> Floats:
            assert self.ready
            events.append(('predict', self.slot))
            return np.zeros_like(inputs)

        def dump(self) -> bytes:
            return self.slot.encode()

        def restore(self, raw: bytes) -> None:
            assert raw.decode() == self.slot
            if fault == 'restore' and self.slot == slots[-1]:
                raise ValueError('failed restore')
            self.ready = True
            events.append(('restore', self.slot))

    def make(slot: str, seed: int, arm: dict[str, object]) -> Fake:
        events.append(('make', slot))
        arm['initial_sha256'] = sha256(str(seed).encode()).hexdigest()
        if fault == 'init' and slot == slots[1]:
            arm['initial_sha256'] = '0' * 64
        arm['wiring_sha'] = config.WIRING_SHA
        return Fake(slot)

    def wrap(engine: Fake, rows: int, group: list[dict[str, object]], probes: tuple[int, ...],
             trace: list[dict[str, object]]) -> Engine:
        assert rows == 5 and probes == probe_steps
        engine.group, engine.trace = group, trace
        return engine

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        def gate(meter: Meter) -> None:
            meter.reserve('real_blocks', config.KAT_BLOCKS)
            meter.complete('real_blocks', config.KAT_BLOCKS)

        def preflight(_meter: Meter, evidence: dict[str, object]) -> None:
            evidence['status'] = 'PASSED'

        def load(key: str, split: str) -> Panel:
            event = ('labels', key, split)
            assert event not in events
            events.append(event)
            if split == 'test':
                assert [event[1] for event in events if event[0] == 'restore'] == list(slots)
                durable: Any = read_saved(tmp_path, config.RUN_ID)
                assert durable['summary']['test_admitted'] is True
            panel = panels[key, split]
            meter.reserve('real_blocks', len(panel))
            meter.complete('real_blocks', len(panel))
            return panel

        training.run(meter, store, summary, gate=gate, preflight=preflight,
                     make_panels=lambda _: (metadata, load, lambda _: None), make=make,
                     observer=wrap)

    read = RunStore.read_model

    def read_model(owner: RunStore, ref: str, digest: str, cap: int) -> bytes:
        if fault == 'hash' and ref == f'model/{slots[-1]}.pt':
            digest = '0' * 64
        return read(owner, ref, digest, cap)

    atomic = RunStore._atomic
    expected_pending: dict[str, Any] = {}

    def write(owner: RunStore, target: Path, content: bytes) -> None:
        if payload_fault and target.name == f'{slots[1]}.json':
            expected_pending.update(json.loads(content))
            if fault in ('payload_write', 'payload_oversize'):
                raise OSError('injected payload write failure')
        if fault == 'payload_metadata' and target.name == 'run.json' and expected_pending:
            record = json.loads(content)
            if record['status'] == 'RUNNING' and f'payload/{slots[1]}.json' in record['artifacts']:
                raise OSError('injected payload metadata failure')
        atomic(owner, target, content)

    monkeypatch.setattr(RunStore, '_atomic', write)
    monkeypatch.setattr(RunStore, 'read_model', read_model)
    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'artificial'})
    monkeypatch.setattr(cli, 'source_identity', lambda: {'src/fake.py': 'a' * 64})
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    code = cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, clocks)
    saved: Any = read_saved(tmp_path, config.RUN_ID)
    summary = saved['summary']
    ledger = saved['counts']
    if fault in (None, 'invalid_probe'):
        assert code == 0 and saved['status'] == 'SUCCEEDED'
        assert ledger['completed_optimizer_updates'] == ledger['attempted_optimizer_updates'] == 48
        assert ledger['completed_forward_rows'] == ledger['attempted_forward_rows'] == 104
        assert summary['work']['completed_train_presentations'] == 80
        assert summary['work']['completed_fits'] == 8
        assert set(summary['test']['paired']) == set(config.PAIRS)
        for slot in slots:
            assert batches[slot] == batches[slots[0]]
            assert list(map(len, batches[slot])) == [512, 512, 256] * 2
            arm = summary['arms'][slot]
            assert arm['best_reloaded']
            curve = saved['payloads'][arm['fit_ref']]
            assert len(curve['train']) == len(curve['group_train']) == 2
            assert curve['probe_rows'] == 3
            invalid = 1 if fault == 'invalid_probe' and slot == slots[1] else 0
            assert curve['invalid_probes'] == invalid
            assert sum(point.get('status') == 'INVALID' for point in curve['probes']) == invalid
            if slot.endswith('-original'):
                assert arm['historical']['slot'] == slot.removesuffix('-original')
                assert arm['historical']['key_id'] == config.ARMS[slot][0]
        assert [event[1:] for event in events if event[0] == 'labels'] == [
            ('K01', 'train'), ('K02', 'train'), ('K01', 'test'), ('K02', 'test')]
    else:
        assert code == 4 and saved['status'] == 'FAILED'
        assert not any(event[0] == 'predict' or event[-1] == 'test' for event in events)
        assert 'test' not in summary
        if payload_fault:
            compact = summary['recovery']
            assert compact['phase'] == 'FIT_EVIDENCE' and compact['active_slot'] == slots[1]
            assert compact['test_admitted'] is False
            assert compact['arms'][slots[0]]['fit_ref'] == f'payload/{slots[0]}.json'
            assert compact['arms'][slots[1]]['epochs_completed'] == epochs
            assert 'fit_ref' not in compact['arms'][slots[1]]
            assert f'model/{slots[1]}.pt' in saved['artifacts']
            assert ledger['attempted_optimizer_updates'] == 2 * len(probe_steps)
            assert ledger['completed_optimizer_updates'] == 2 * len(probe_steps)
            assert len(_encode(expected_pending)) > _MAX_FAILURE_EVIDENCE
            assert len(_encode({'recovery': compact})) <= _MAX_FAILURE_EVIDENCE
            restored = report.recover_fit(compact, slots[1])
            if fault == 'payload_oversize':
                assert restored == {}
                assert compact['pending_fit_omitted'] == 'SIZE_LIMIT'
                files = report.report_files(saved)
                assert '超出失败证据大小上限' in files['report.md'].decode()
            else:
                assert restored == expected_pending
            assert (f'payload/{slots[1]}.json' in saved['payloads']) == (
                fault == 'payload_metadata'
            )
        if fault in ('restore', 'hash'):
            assert len(saved['payloads']) == 8
            arms = summary.get('arms', summary.get('recovery', {}).get('arms', {}))
            assert all(arms[s]['best_reloaded'] for s in slots[:-1])
            assert not arms[slots[-1]]['best_reloaded']
        if fault == 'update':
            assert ledger['attempted_optimizer_updates'] == 12
            assert ledger['completed_optimizer_updates'] == 11
            assert summary['arms'][slots[1]]['epochs_completed'] == 1
            assert [point['step'] for point in summary['arms'][slots[1]]['probes']] == [0]
    assert (tmp_path / 'result' / config.RUN_ID / 'source.json').is_file()
