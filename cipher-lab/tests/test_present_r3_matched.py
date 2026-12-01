"""Artificial contracts for the fixed matched PRESENT output-prediction recipe."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare import engine, preflight, resources
from cipher_lab_plugins.direct_block.fit import Floats, Labels, _train_batch
from cipher_lab_plugins.direct_block.present64_frontier import model as sharedm_model
from cipher_lab_plugins.direct_block.present64_frontier.data import Panel
from cipher_lab_plugins.direct_block.present_kimura import config as kimura_config
from cipher_lab_plugins.direct_block.present_kimura import data, model
from cipher_lab_plugins.direct_block.present_r3_matched import cli, config, report, runtime, score

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_LAB = Path(__file__).resolve().parents[1]
_PLUGIN = 'cipher_lab_plugins.direct_block.present_r3_matched.cli'
_CONFIG = _LAB / 'configs/direct-block-present80-r3-matched.json'


def test_stdlib_check_and_source_identity(tmp_path: Path) -> None:
    script = '''
import runpy, sys
from importlib.abc import MetaPathFinder
class BlockScience(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in ('torch', 'numpy')
                or fullname.startswith('cipher_lab.ciphers')
                or fullname.endswith(('.data', '.engine', '.model', '.runtime', '.training'))):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
sys.argv[0] = 'cipher_lab.cli'
runpy.run_module('cipher_lab.cli', run_name='__main__')
'''
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, 'check', '--plugin', _PLUGIN,
         '--config', str(_CONFIG)], cwd=tmp_path, check=True, capture_output=True, text=True,
        env={**os.environ, 'PYTHONPATH': os.pathsep.join(str(_LAB / name)
                                                        for name in ('src', 'plugins', 'tests'))},
    )
    assert sorted(tmp_path.iterdir()) == []
    recipe = json.loads(result.stdout)['recipe']
    assert recipe == json.loads(_CONFIG.read_bytes()) == config.recipe()
    assert (recipe['method'], recipe['rounds'], recipe['fits']) == (config.METHOD, 3, 2)
    assert recipe['slots'] == ['sharedm-final', 'lstm-final']
    assert recipe['train_rows'] == 524288 and recipe['test_rows'] == 65536
    assert recipe['updates_per_fit'] == 209800
    assert recipe['train_presentations_per_fit'] == 52428800
    assert recipe['count_caps'] == dict(real_blocks=589840, null_words=0,
                                        optimizer_updates=419600, forward_rows=104988672)
    assert recipe['optimizer'] == dict(name='RMSprop', lr=.001, alpha=.9, eps=1e-7,
                                        momentum=0., centered=False, weight_decay=0., foreach=False)
    assert recipe['paired']['radius'] == pytest.approx(sqrt(2 * log(80) / 65536))
    tampered = tmp_path / 'different.json'
    tampered.write_text(json.dumps({**recipe, 'epochs': 1}), encoding='utf-8')
    assert cli.main(['check', '--config', str(tampered)]) == 2
    identity = cli.source_identity()
    for rel in ('present_r3_matched/cli.py', 'present_r3_matched/training.py',
                'present_r3_matched/score.py', 'present_r3_matched/report.py',
                'present_r3_matched/runtime.py', 'present64_frontier/model.py',
                'present_kimura/data.py', 'present_kimura/model.py', 'fit.py',
                'cube_compare/engine.py'):
        name = f'cipher_lab_plugins/direct_block/{rel}'
        assert identity[name] == sha256((_LAB / 'plugins' / name).read_bytes()).hexdigest()


def test_paired_score_counts_sign_ties_and_interval() -> None:
    train = np.zeros((2, 64), dtype=np.uint8)
    train[0, ::4] = 1  # Tied TRAIN votes predict 0 at exactly these positions.
    target = np.zeros((2, 64), dtype=np.uint8)
    target[1, ::4] = 1
    sharedm = -np.ones((2, 64), dtype=np.float32)
    sharedm[1, ::4] = 0  # Tied logits predict 1.
    lstm = -np.ones((2, 64), dtype=np.float32)
    lstm[0, 1::4] = 1
    result: Any = score.measure(train, sharedm, lstm, target)
    assert result['sharedm']['correct_blocks'] == 2
    assert result['lstm']['correct_blocks'] == 0
    assert result['sharedm']['correct_bits'] == result['sharedm']['total_bits'] == 128
    assert result['lstm']['correct_bits'] == 96
    assert result['lstm']['groups']['0'] == dict(correct_bits=16, total_bits=32, accuracy=.5)
    assert result['lstm']['groups']['1']['accuracy'] == .5
    assert result['lstm']['groups']['2']['accuracy'] == 1.
    assert result['lstm']['groups']['3']['accuracy'] == 1.
    good_bce = log(1 + np.exp(-1))
    assert result['sharedm']['bce'] == pytest.approx((112 * good_bce + 16 * log(2)) / 128)
    constant = result['constant']
    assert constant['correct_bits'] == 112 and constant['correct_blocks'] == 1
    assert constant['train_probability_ones'][::4] == [.5] * 16
    assert constant['train_probability_ones'][1::4] == [1 / 6] * 16
    assert constant['train_majority'] == [0] * 64
    assert constant['bce'] == pytest.approx((32 * log(2) - 96 * log(5 / 6)) / 128)
    paired = result['paired']
    assert paired['overall']['difference'] == .25
    assert paired['group0']['difference'] == .5
    assert paired['radius'] == pytest.approx(sqrt(2 * log(80) / 2))
    assert paired['group0']['ci_lo'] == -1. and paired['group0']['ci_hi'] == 1.
    # A larger artificial panel exercises the unclipped limits and opposite sign.
    reverse: Any = score.measure(train, np.tile(lstm, (128, 1)), np.tile(sharedm, (128, 1)),
                                 np.tile(target, (128, 1)))['paired']
    assert reverse['overall']['ci_hi'] == pytest.approx(-.25 + sqrt(2 * log(80) / 256))
    assert reverse['group0']['ci_lo'] == pytest.approx(-.5 - sqrt(2 * log(80) / 256))
    with pytest.raises(ValueError):
        score.measure(train, sharedm.astype(np.float64), lstm, target)


def test_optimizer_and_model_binding_matches_existing_r3(monkeypatch: pytest.MonkeyPatch) -> None:
    sharedm, lstm = object(), object()
    seen: list[tuple[object, ...]] = []
    settings: list[dict[str, object]] = []
    fake_optimizer = object()

    def build_sharedm(seed: int) -> object:
        seen.append(('sharedm', seed))
        return sharedm

    def build_lstm(seed: int, *, layers: int, width: int) -> object:
        seen.append(('lstm', seed, layers, width))
        return lstm

    def rmsprop(parameters: object, **kwargs: object) -> object:
        assert parameters == ()
        settings.append(kwargs)
        return fake_optimizer

    def fake_init(self: engine.TorchEngine, network: object, device: object, *,
                  optimizer_factory: Callable[..., object], **kwargs: object) -> None:
        assert device == torch.device('cpu')
        assert optimizer_factory(()) is fake_optimizer
        assert kwargs == {'identity': kwargs['identity'], 'width': 64, 'clip': None,
                          'checkpoint_bytes': config.CHECKPOINT_BYTES}
        seen.append((network, kwargs['identity']))

    monkeypatch.setattr(sharedm_model, 'build', build_sharedm)
    monkeypatch.setattr(model, 'build', build_lstm)
    monkeypatch.setattr(torch.optim, 'RMSprop', rmsprop)
    monkeypatch.setattr(engine.TorchEngine, '__init__', fake_init)
    device = torch.device('cpu')
    runtime.make_engine('sharedm', device)
    runtime.make_engine('lstm', device)
    layers, width, optimizer, lr = kimura_config.ARCHITECTURES[3]
    model.make_engine(71, layers=layers, width=width, optimizer=optimizer, lr=lr,
                      device=device, identity='previous')
    assert seen == [('sharedm', 71), (sharedm, f'{config.METHOD}/sharedm-final'),
                    ('lstm', 71, 6, 300), (lstm, f'{config.METHOD}/lstm-final'),
                    ('lstm', 71, 6, 300), (lstm, 'previous')]
    assert settings == [config.optimizer_options()] * 3


@pytest.mark.parametrize('arm,device_name,async_failure', [
    ('sharedm', 'cuda:0', True), ('lstm', 'cuda:0', False), ('sharedm', 'cpu', False),
])
def test_forward_completion_waits_for_cuda(
    monkeypatch: pytest.MonkeyPatch, arm: str, device_name: str, async_failure: bool,
) -> None:
    policy = Policy(2, 60, 60, '2030-01-02T00:00:00Z', real_blocks=0, null_words=0,
                    rss_stop_bytes=2**30, output_bytes=2**20, forward_rows=2, optimizer_updates=1)
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    meter = Meter(policy, clocks, lambda: 1)
    device = torch.device(device_name)
    trace = []
    x = np.zeros((2, 64), dtype=np.float32)
    y = np.zeros((2, 64), dtype=np.uint8)

    def fake_init(self: engine.TorchEngine, network: object, device: torch.device,
                  **kwargs: object) -> None:
        self._device = device

    def enqueue(self: engine.TorchEngine, inputs: Floats) -> Callable[[Labels], float]:
        assert inputs is x
        trace.append('enqueue')

        def backward(labels: Labels) -> float:
            assert labels is y
            assert meter.snapshot()['completed_forward_rows'] == 2
            trace.append('backward')
            return .5

        return backward

    def synchronize(actual_device: torch.device) -> None:
        trace.append('synchronize')
        assert actual_device == device and device.type == 'cuda'
        assert meter.snapshot()['attempted_forward_rows'] == 2
        assert meter.snapshot()['completed_forward_rows'] == 0
        if async_failure:
            raise RuntimeError('fake asynchronous CUDA forward failure')

    monkeypatch.setattr(sharedm_model, 'build', lambda *a, **kw: object())
    monkeypatch.setattr(model, 'build', lambda *a, **kw: object())
    monkeypatch.setattr(engine.TorchEngine, '__init__', fake_init)
    monkeypatch.setattr(engine.TorchEngine, 'train_forward', enqueue)
    monkeypatch.setattr(engine.TorchEngine, 'update', lambda self: trace.append('update'))
    monkeypatch.setattr(torch.cuda, 'synchronize', synchronize)
    matched = runtime.make_engine(arm, device)
    if async_failure:
        with pytest.raises(RuntimeError, match='fake asynchronous CUDA forward failure'):
            _train_batch(matched, x, y, meter, 0., 0, record_train_bce=True)
        assert trace == ['enqueue', 'synchronize']
        assert meter.snapshot()['attempted_forward_rows'] == 2
        assert meter.snapshot()['completed_forward_rows'] == 0
        assert meter.snapshot()['attempted_optimizer_updates'] == 0
    else:
        assert _train_batch(matched, x, y, meter, 0., 0, record_train_bce=True) == (1., 2)
        expected = ['enqueue', 'synchronize'] if device.type == 'cuda' else ['enqueue']
        assert trace == [*expected, 'backward', 'update']


class _Engine:
    def __init__(self, arm: str, trace: list[tuple[Any, ...]], fail: str | None) -> None:
        self.arm, self.trace, self.fail = arm, trace, fail
        self.restored = False

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        self.trace.append(('train', self.arm, inputs.tobytes()))

        def backward(labels: Labels) -> float:
            self.trace.append(('backward', self.arm, labels.tobytes()))
            return .5

        return backward

    def update(self) -> None:
        if self.fail == 'update' and self.arm == 'lstm':
            raise ValueError('fake update fault')

    def predict(self, inputs: Floats) -> Floats:
        assert self.restored
        self.trace.append(('predict', self.arm, inputs.tobytes()))
        if self.fail == 'predict' and self.arm == 'lstm':
            raise ValueError('fake prediction fault')
        return np.full(inputs.shape, -1 if self.arm == 'sharedm' else 1, dtype=np.float32)

    def dump(self) -> bytes:
        self.trace.append(('dump', self.arm))
        return self.arm.encode()

    def restore(self, raw: bytes) -> None:
        assert raw == self.arm.encode()
        self.trace.append(('restore', self.arm))
        if self.fail == 'restore' and self.arm == 'lstm':
            raise ValueError('fake strict reload fault')
        self.restored = True


@pytest.mark.parametrize('failure', [None, 'model', 'update', 'snapshot', 'restore', 'predict'])
def test_artificial_run_order_tail_counts_and_dual_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None,
) -> None:
    for name, value in dict(TRAIN_ROWS=5, TEST_ROWS=3, EPOCHS=2, BATCH_SIZE=2).items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(resources, 'working_set_bytes', lambda: 1)
    caps = dict(real_blocks=24, null_words=0, optimizer_updates=12, forward_rows=26)
    policy = Policy(2, 600, 600, '2030-01-02T00:00:00Z', rss_stop_bytes=2**30,
                    output_bytes=2**20, **caps)
    tick = iter(range(6000))
    clocks = Clocks(wall=lambda: next(tick) / 10, cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    trace: list[tuple[Any, ...]] = []
    engines: dict[str, _Engine] = {}
    train_labels = np.zeros((5, 64), dtype=np.uint8)
    train_labels[np.arange(5), np.arange(5)] = 1
    train = Panel(np.arange(5, dtype=np.uint64), train_labels)
    test = Panel(np.arange(5, 8, dtype=np.uint64), np.zeros((3, 64), dtype=np.uint8))

    def gate(meter: Meter) -> None:
        trace.append(('gate',))
        meter.reserve('real_blocks', 16)
        meter.complete('real_blocks', 16)

    def make_panels(meter: Meter, train_rows: dict[int, int],
                    test_rows: int) -> Callable[[int, str], Panel]:
        assert train_rows == {3: 5} and test_rows == 3
        trace.append(('panels',))

        def label(rounds: int, split: str) -> Panel:
            assert rounds == 3
            trace.append(('labels', split))
            panel = train if split == 'train' else test
            if split == 'test':
                assert [engine.restored for engine in engines.values()] == [True, True]
                snap: Any = read_saved(tmp_path, 'artificial')
                assert snap['summary']['phase'] == 'TEST'
                assert all(arm['best_reloaded']
                           for arm in snap['summary']['fit_progress']['arms'].values())
            meter.reserve('real_blocks', len(panel))
            meter.complete('real_blocks', len(panel))
            return panel

        return label

    def make(arm: str, device: object) -> _Engine:
        assert device == torch.device('cpu')
        trace.append(('make', arm))
        if failure == 'model' and arm == 'lstm':
            raise ValueError('fake model fault')
        result = engines[arm] = _Engine(arm, trace, failure)
        return result

    monkeypatch.setattr(cli, '_device', lambda: {'fake': True})
    monkeypatch.setattr(config, 'GPU_DEVICE', 'cpu')
    monkeypatch.setattr(engine, 'configure_runtime', dict)
    monkeypatch.setattr(preflight, 'gpu_peaks', dict)
    monkeypatch.setattr(data, 'gate', gate)
    monkeypatch.setattr(data, 'production_panels', make_panels)
    monkeypatch.setattr(runtime, 'make_engine', make)
    if failure == 'snapshot':
        write = RunStore._atomic

        def fail_second_prepared(store: RunStore, target: Path, content: bytes) -> None:
            if target.name == 'run.json':
                candidate = json.loads(content)['summary']
                if (candidate.get('phase') == 'ARM_PREPARED'
                        and candidate['fit_progress']['completed'] == 2):
                    raise OSError('fake snapshot write failure')
            write(store, target, content)

        monkeypatch.setattr(RunStore, '_atomic', fail_second_prepared)
    code = cli._run(tmp_path, 'artificial', config.recipe(), policy, clocks)
    saved: Any = read_saved(tmp_path, 'artificial')
    actual, summary = saved['counts'], saved['summary']
    progress = summary['fit_progress']
    assert trace[:4] == [('gate',), ('panels',), ('labels', 'train'), ('make', 'sharedm')]
    assert trace.index(('dump', 'sharedm')) < trace.index(('make', 'lstm'))
    assert progress['attempted'] == (1 if failure == 'model' else 2)
    assert progress['completed'] == (1 if failure in ('model', 'update', 'snapshot') else 2)
    if failure:
        assert code == 4 and saved['status'] == 'FAILED' and 'test' not in summary
        assert progress['basis'] == 'last_durable_snapshot'
        assert not (tmp_path / 'result/artificial/index.html').exists()
        if failure in ('model', 'update', 'snapshot', 'restore'):
            assert ('labels', 'test') not in trace
            assert not any(event[0] == 'predict' for event in trace)
            assert actual['completed_real_blocks'] == 21
        if failure == 'update':
            assert actual['attempted_optimizer_updates'] == 7
            assert actual['completed_optimizer_updates'] == 6
            assert actual['completed_forward_rows'] == 12
        if failure == 'snapshot':
            assert summary['reason'] == 'WRITE_FAILED'
            assert progress['arms']['lstm']['epochs_completed'] == 2
            assert 'prepared_counts' not in progress['arms']['lstm']
            assert 'model/lstm-final.pt' in saved['artifacts']
            assert actual['completed_optimizer_updates'] == 12
            assert actual['completed_forward_rows'] == 20
            assert not any(event[0] == 'restore' for event in trace)
        if failure == 'restore':
            assert progress['arms']['sharedm']['best_reloaded'] is True
            assert not progress['arms']['lstm'].get('best_reloaded')
            assert actual['completed_optimizer_updates'] == 12
        if failure == 'predict':
            assert actual['attempted_forward_rows'] == 24
            assert actual['completed_forward_rows'] == 22
        assert '未测' in report.report_files(saved)['report.md'].decode()
        return

    assert code == 0 and saved['status'] == 'SUCCEEDED' and summary['phase'] == 'COMPLETE'
    assert summary['panel_hashes'] == dict(train=train.digest(), test=test.digest())
    assert summary['test']['sharedm']['correct_blocks'] == 3
    for kind, count in caps.items():
        assert actual[f'attempted_{kind}'] == actual[f'completed_{kind}'] == count
    for kind, panel, epochs in [('train', train, 2), ('backward', train, 2), ('predict', test, 1)]:
        expected = []
        for epoch in range(epochs):
            at = (np.random.default_rng(np.random.SeedSequence([20261201, epoch]))
                  .permutation(len(panel)) if kind != 'predict' else np.arange(len(panel)))
            column = int(kind == 'backward')
            expected += [panel.batch(at[i:i + 2])[column].tobytes() for i in range(0, len(at), 2)]
        for arm in ('sharedm', 'lstm'):
            assert [event[2] for event in trace if event[:2] == (kind, arm)] == expected
    assert trace.count(('labels', 'test')) == 1
    assert trace.index(('restore', 'sharedm')) < trace.index(('restore', 'lstm'))
    assert trace.index(('restore', 'lstm')) < trace.index(('labels', 'test'))
    for arm in progress['arms'].values():
        assert arm['epochs_completed'] == 2
        assert len(arm['epoch_wall_seconds']) == 2
        assert 0 < sum(arm['epoch_wall_seconds']) <= arm['prepared_wall_seconds']
        assert arm['prepared_counts']['completed_optimizer_updates'] == 6
        assert arm['prepared_counts']['completed_forward_rows'] == 10
        assert [p['step'] for p in arm['train']] == [3, 6]
    events = [json.loads(line) for line in
              (tmp_path / 'data/artificial/events.jsonl').read_text().splitlines()]
    assert [e['summary']['slot'] for e in events if e['kind'] == 'epoch'] == [
        'sharedm-final', 'sharedm-final', 'lstm-final', 'lstm-final']
    assert [e['counts']['completed_optimizer_updates'] for e in events
            if e['kind'] == 'epoch'] == [3, 6, 9, 12]
    output = tmp_path / 'result/artificial'
    assert {p.name for p in output.iterdir()} == {'report.md', 'index.html', 'source.json'}
    markdown = (output / 'report.md').read_text(encoding='utf-8')
    html = (output / 'index.html').read_text(encoding='utf-8')
    for label in ('Shared-M', 'LSTM', 'MSB0', 'BCE', 'Hoeffding'):
        assert label in markdown and label in html
    assert '<meter' in html
    assert json.loads((output / 'source.json').read_bytes())['run_sha256'] == saved['run_sha256']
