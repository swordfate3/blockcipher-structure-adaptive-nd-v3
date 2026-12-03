"""Exercise the native one-fit lifecycle with invented words and checkpoint bytes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present64_frontier.data import _binary
from cipher_lab_plugins.direct_block.present_r3_multikey import config
from cipher_lab_plugins.direct_block.present_r45_transfer.data import Panel

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_ROOT = Path(__file__).resolve().parents[1]
_PLUGIN = 'cipher_lab_plugins.direct_block.present_r3_multikey.cli'
_CONFIG = _ROOT / 'configs/direct-block-present80-r3-multikey.json'


def test_fixed_budget() -> None:
    assert config.TRAIN_IDS == tuple(f'T{i:02d}' for i in range(1, 17))
    assert config.HOLDOUT_IDS == tuple(f'H{i:02d}' for i in range(1, 17))
    assert config.SLOTS == ('r3-mixed',)
    assert config.TRAIN_ROWS // len(config.TRAIN_IDS) == 32_768
    assert divmod(config.TRAIN_ROWS, config.BATCH_SIZE) == (2097, 38)
    assert config.CAPS == {'real_blocks': 786_448, 'null_words': 0,
                           'optimizer_updates': 209_800, 'forward_rows': 52_436_992}
    recipe = config.recipe()
    assert recipe['fits'] == 1 and recipe['test_rows'] == 8192
    assert recipe['wall_seconds'] == 7200 and recipe['train_presentations_cap'] == 52_428_800
    assert recipe['kat_real_blocks'] == 16
    assert recipe['dev_selections'] == recipe['retry_count'] == 0
    arm = {config.SLOT: {'fit_attempted': True, 'fit_completed': True}}
    counts = {'attempted_forward_rows': 52_436_992, 'completed_forward_rows': 52_436_992}
    assert config.work_summary(counts, arm) == {
        'attempted_fits': 1, 'completed_fits': 1, 'dev_selections': 0,
        'attempted_train_presentations': 52_428_800, 'completed_train_presentations': 52_428_800,
        'attempted_test_forward_rows': 8_192, 'completed_test_forward_rows': 8_192,
    }


def test_stdlib_check(tmp_path: Path) -> None:
    script = '''
import sys
from cipher_lab.cli import main
class BlockScience:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch', 'matplotlib', 'scipy', 'pynvml'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
raise SystemExit(main())
'''
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_ROOT / name)
                                                    for name in ('src', 'plugins'))}
    result = subprocess.run([sys.executable, '-B', '-S', '-c', script, '--plugin', _PLUGIN,
                             'check', '--config', str(_CONFIG)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == {'status': 'VALID', 'recipe': config.recipe()}
    assert not list(tmp_path.iterdir())


def test_source_closure() -> None:
    from cipher_lab_plugins.direct_block.present_r3_multikey import cli
    from cipher_lab_plugins.direct_block.present_r45_transfer.cli import source_identity as parent

    inherited = parent()
    identity = cli.source_identity()
    prefix = 'cipher_lab_plugins/direct_block/present_r3_multikey'
    modules = ('__init__', 'cli', 'config', 'training', 'data', 'score', 'report')
    assert identity == {**inherited, **{
        path: sha256((_ROOT / 'plugins' / path).read_bytes()).hexdigest()
        for name in modules for path in (f'{prefix}/{name}.py',)
    }}


@pytest.mark.parametrize('fault', [None, 'weights', 'activation', 'shape', 'nonfinite',
                                   'admission_before_snapshot', 'admission_after_snapshot',
                                   'forward_limit', 'undercharged_labels', 'score_returned_early',
                                   'before_report', 'during_report'])
def test_owned_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None) -> None:
    import torch
    from cipher_lab_plugins.direct_block.present64_frontier import data as frontier
    from cipher_lab_plugins.direct_block.present_r3_key_control import runtime as native
    from cipher_lab_plugins.direct_block.present_r3_multikey import (
        cli,
        data,
        report,
        score,
        training,
    )
    from cipher_lab_plugins.direct_block.present_r45_transfer import runtime as r45
    from cipher_lab_plugins.direct_block.routed_lstm import model

    monkeypatch.setattr(config, 'TRAIN_ROWS', 5)
    monkeypatch.setattr(config, 'TEST_ROWS', 3)
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    keys = config.TRAIN_IDS + config.HOLDOUT_IDS
    expected = config.counts(kat=True, train=True, fit=True, prediction=True, test_keys=len(keys))
    caps = expected.copy()
    if fault == 'forward_limit':
        caps['forward_rows'] -= 1
    policy = Policy(2, 600, 600, '2030-01-02T00:00:00Z', rss_stop_bytes=2**30,
                    output_bytes=2**20, **caps)
    wall = 0.
    clocks = Clocks(wall=lambda: wall, cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    train = Panel(np.arange(1, 6, dtype=np.uint64), np.ones((5, 64), dtype=np.uint8))
    test_points = np.array([0, 1 << 63, 2**64 - 1], dtype=np.uint64)
    train_metadata = {'rows': len(train), 'plaintext_sha256': train.plaintext_sha256,
                      'label_sha256': train.label_sha256, 'panel_sha256': train.panel_sha256}
    audit: dict[str, object] = {f'train_{key}': value for key, value in train_metadata.items()}
    audit.update(test_rows=len(test_points), train_key_count=len(config.TRAIN_IDS),
                 holdout_key_count=len(config.HOLDOUT_IDS),
                 test_plaintext_sha256=sha256(test_points.astype('<u8', copy=False)).hexdigest())
    events_path = tmp_path / 'data' / config.RUN_ID / 'events.jsonl'
    trace: list[str] = []
    train_batches: list[int] = []
    test_batches: list[Floats] = []
    reports: list[dict[str, object]] = []
    admission_snapshots: list[dict[str, object]] = []
    source = {'fixture/owned.py': 'a' * 64}
    write_snapshot = RunStore.write_snapshot

    def snapshot(store: RunStore, value: Mapping[str, object]) -> None:
        nonlocal wall
        summary = cast(dict[str, object], value['summary'])
        if summary['phase'] != 'TEST_ADMITTED':
            write_snapshot(store, value)
            return
        if fault == 'admission_before_snapshot':
            raise Stopped('WALL_LIMIT')
        write_snapshot(store, value)
        admission_snapshots.append(read_saved(tmp_path, config.RUN_ID))
        if fault == 'admission_after_snapshot':
            wall = float(policy.wall_seconds)

    def admission(phase: str) -> None:
        assert len(admission_snapshots) == 1
        saved = read_saved(tmp_path, config.RUN_ID)
        summary = cast(dict[str, object], saved['summary'])
        assert summary['phase'] == phase
        assert summary['test_admitted'] is True

    class FakeEngine:
        restored = False
        active = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            train_batches.append(len(inputs))
            assert inputs.dtype == np.float32 and inputs.shape == (len(inputs), 64)

            def backward(labels: Labels) -> float:
                assert labels.shape == inputs.shape and (labels == 1).all()
                return 0.5

            return backward

        def update(self) -> None:
            assert not self.restored

        def dump(self) -> bytes:
            trace.append('save')
            return b'broken weights' if fault == 'weights' else b'fake weights'

        def restore(self, raw: bytes) -> None:
            trace.append('reload')
            assert raw == (tmp_path / 'models' / config.RUN_ID / 'r3-mixed.pt').read_bytes()
            if raw != b'fake weights':
                raise ValueError('invalid fixture weights')
            self.restored = True

        def activate(self) -> None:
            trace.append('activate')
            assert self.restored
            if fault == 'activation':
                raise ValueError('artificial activation failure')
            self.active = True

        def predict(self, inputs: Floats) -> Floats:
            trace.append('forward')
            assert self.active
            admission('TEST_ADMITTED')
            test_batches.append(inputs.copy())
            if fault == 'shape':
                return np.zeros((len(inputs), 63), dtype=np.float32)
            return np.full(inputs.shape, np.nan if fault == 'nonfinite' else 2, np.float32)

    class FakePanels:
        def __init__(self, meter: Meter) -> None:
            self.meter = meter
            self.train = train
            self.test_points = test_points
            self.audit = audit

        def test(self) -> Iterator[tuple[str, Labels]]:
            trace.append('test')
            admission('TEST_SCORE')
            assert sum(map(len, test_batches)) == len(test_points)
            return self._labels()

        def _labels(self) -> Iterator[tuple[str, Labels]]:
            for key in keys:
                if fault != 'undercharged_labels':
                    self.meter.reserve('real_blocks', 3)
                    self.meter.complete('real_blocks', 3)
                yield key, np.zeros((3, 64), dtype=np.uint8)

    def gate(meter: Meter) -> None:
        trace.append('kat')
        meter.reserve('real_blocks', config.KAT_BLOCKS)
        meter.complete('real_blocks', config.KAT_BLOCKS)

    def make_panels(meter: Meter) -> FakePanels:
        trace.append('train')
        meter.reserve('real_blocks', len(train))
        meter.complete('real_blocks', len(train))
        return FakePanels(meter)

    def measure(labels: Labels, logits: Floats,
                tests: Iterator[tuple[str, Labels]]) -> dict[str, object]:
        assert np.array_equal(labels, train.labels)
        assert logits.shape == (3, 64) and logits.dtype == np.float32
        assert not logits.flags.writeable and (logits == 2).all()
        if fault == 'score_returned_early':
            next(tests)
            return {'incomplete': True}
        return measure_saved_labels(labels, logits, tests)

    model_sentinel = object()
    measure_saved_labels = score.measure

    def configure(device: torch.device) -> dict[str, object]:
        assert str(device) == 'cuda:0'
        return {'fixture': 'FP32 device contract'}

    def build(cipher: str, variant: str, seed: int, *, residual: bool) -> object:
        assert (cipher, variant, seed, residual) == ('present', 'routed', 73, True)
        return model_sentinel

    def factory(device: torch.device, **options: object) -> Callable[..., FakeEngine]:
        assert str(device) == 'cuda:0'
        assert options['arms'] == {'r3-mixed': (3, 'cold')}
        assert options['method'] == config.METHOD and options['width'] == 64
        assert options['parameters_by_round'] == {3: 3_998_464}
        assert options['optimizer_options'] == config.optimizer_options()
        assert options['checkpoint_bytes'] == config.CHECKPOINT_BYTES
        assert options['warm_source_sha256'] == ''
        build_model = cast(Callable[[int, None], object], options['build_model'])

        def make(slot: str, prefix: None, arm: dict[str, object]) -> FakeEngine:
            trace.append('make')
            assert slot == arm['slot'] == 'r3-mixed' and arm['init_seed'] == 73
            assert prefix is None and build_model(3, None) is model_sentinel
            return FakeEngine()

        return make

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.production(meter, store, summary)
        if fault == 'before_report':
            source['fixture/owned.py'] = 'b' * 64

    render = report.report_files

    def report_saved(saved: dict[str, object]) -> dict[str, bytes]:
        assert saved == read_saved(tmp_path, config.RUN_ID)
        reports.append(saved)
        files = render(saved)
        if fault == 'during_report':
            source['fixture/owned.py'] = 'b' * 64
        return files

    monkeypatch.setattr(RunStore, 'write_snapshot', snapshot)
    monkeypatch.setattr(frontier, 'gate', gate)
    monkeypatch.setattr(native, 'configure', configure)
    monkeypatch.setattr(data, 'production', make_panels)
    monkeypatch.setattr(score, 'measure', measure)
    monkeypatch.setattr(r45, '_engine_factory', factory)
    monkeypatch.setattr(model, 'build', build)
    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(report, 'report_files', report_saved)
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'fixture'})
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', source.copy)
    code = cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, clocks)
    saved = read_saved(tmp_path, config.RUN_ID)
    assert reports == ([] if fault == 'before_report' else [saved])
    result = tmp_path / 'result' / config.RUN_ID
    if fault in ('before_report', 'during_report'):
        assert list(result.iterdir()) == []
    else:
        assert json.loads((result / 'source.json').read_text())['run_sha256'] == saved['run_sha256']
    summary = cast(dict[str, object], saved['summary'])
    counts = cast(dict[str, object], saved['counts'])
    arm = cast(dict[str, dict[str, object]], summary['arms'])[config.SLOT]
    assert summary['data'] == {'audit': audit, 'train': train_metadata}
    assert summary['runtime'] == {'fixture': 'FP32 device contract'}
    assert summary['public_kat'] == 'PASSED'
    assert train_batches == [2, 2, 1, 2, 2, 1]
    assert arm['fit_attempted'] is arm['fit_completed'] is True
    assert arm['train'] == [{'epoch': 1, 'step': 3, 'train_bce': 0.5},
                            {'epoch': 2, 'step': 6, 'train_bce': 0.5}]

    if fault in (None, 'before_report', 'during_report'):
        assert code == (0 if fault is None else 4) and saved['status'] == 'SUCCEEDED'
        assert trace == ['kat', 'train', 'make', 'save', 'reload', 'activate',
                         'forward', 'forward', 'test']
        np.testing.assert_array_equal(np.concatenate(test_batches), _binary(test_points))
        test = cast(dict[str, object], summary['test'])
        rows = cast(list[dict[str, object]], test['keys'])
        assert [row['key_id'] for row in rows] == list(keys)
        for group in ('seen', 'held_out'):
            assert cast(dict[str, object], test[group])['rows'] == 48
        assert summary['work'] == {'attempted_fits': 1, 'completed_fits': 1,
                                   'attempted_train_presentations': 10,
                                   'completed_train_presentations': 10,
                                   'attempted_test_forward_rows': 3,
                                   'completed_test_forward_rows': 3, 'dev_selections': 0}
        assert all(counts[f'{stage}_{name}'] == value
                   for stage in ('attempted', 'completed') for name, value in expected.items())
    else:
        stopped = fault in ('forward_limit', 'admission_before_snapshot',
                            'admission_after_snapshot')
        assert code == (3 if stopped else 4)
        assert saved['status'] == ('STOPPED' if stopped else 'FAILED')
        assert 'test' not in summary
        work = cast(dict[str, object], summary['work'])
        for stage in ('attempted', 'completed'):
            forward_rows = cast(int, counts[f'{stage}_forward_rows'])
            assert work[f'{stage}_train_presentations'] == 10
            assert work[f'{stage}_test_forward_rows'] == forward_rows - 10
        if fault in ('weights', 'activation'):
            assert not test_batches and 'test' not in trace
            assert summary['test_admitted'] is arm['test_activated'] is False
            assert arm['best_reloaded'] is (fault == 'activation')
            assert counts['attempted_real_blocks'] == config.KAT_BLOCKS + len(train)
            assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 10
        if fault in ('admission_before_snapshot', 'admission_after_snapshot'):
            assert summary['phase'] == 'TEST_ADMITTED' and summary['reason'] == 'WALL_LIMIT'
            assert summary['test_admitted'] is arm['test_activated'] is (
                fault == 'admission_after_snapshot')
            assert arm['best_reloaded'] is True
            assert trace == ['kat', 'train', 'make', 'save', 'reload', 'activate']
            assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == (
                config.KAT_BLOCKS + len(train))
            assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 10
        if fault in ('shape', 'nonfinite'):
            assert 'test' not in trace and len(test_batches) == 1
            assert counts['attempted_forward_rows'] == 12
            assert counts['completed_forward_rows'] == 10
        if fault == 'forward_limit':
            assert summary['reason'] == 'FORWARD_ROWS_LIMIT'
            assert 'test' not in trace and len(test_batches) == 1
            assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 12
        if fault in ('undercharged_labels', 'score_returned_early'):
            assert trace.count('test') == 1
            assert counts['completed_real_blocks'] == config.KAT_BLOCKS + len(train) + (
                3 if fault == 'score_returned_early' else 0)

    assert summary['retry_count'] == summary['dev_selections'] == 0
    assert len(admission_snapshots) == (0 if fault in ('weights', 'activation',
                                                      'admission_before_snapshot') else 1)
    for snapshot_saved in admission_snapshots:
        admission_summary = cast(dict[str, object], snapshot_saved['summary'])
        admission_counts = cast(dict[str, object], snapshot_saved['counts'])
        admission_arm = cast(dict[str, dict[str, object]], admission_summary['arms'])[config.SLOT]
        assert snapshot_saved['status'] == 'RUNNING'
        assert admission_summary['phase'] == 'TEST_ADMITTED'
        assert admission_summary['test_admitted'] is admission_arm['test_activated'] is True
        fitted = config.counts(kat=True, train=True, fit=True)
        assert all(admission_counts[f'{stage}_{name}'] == value
                   for stage in ('attempted', 'completed') for name, value in fitted.items())
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [event['kind'] for event in events] == ['epoch', 'epoch']
