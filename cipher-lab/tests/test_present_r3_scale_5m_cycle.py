"""Artificial lifecycle and stdlib admission for the two scaled K01 recipes."""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from cipher_lab_plugins.direct_block.present_r3_group_diagnostic import cli as parent_cli
from cipher_lab_plugins.direct_block.present_r3_scale_5m import cli, config

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = 'cipher_lab_plugins.direct_block.present_r3_scale_5m'
_RUN_PREFIX = 'innovation2-present80-r3-scale-5m-20261202'
_PARENT = 'innovation2-present80-r3-group-diagnostic-20261202'
_NOW = datetime(2030, 1, 1, tzinfo=UTC)
_DEADLINE = '2030-01-01T02:15:00Z'


def _config(seed: int) -> Path:
    return _ROOT / 'configs' / f'direct-block-present80-r3-scale-5m-s{seed}.json'


@pytest.mark.parametrize('seed', [73, 71])
def test_stdlib_check(seed: int, tmp_path: Path) -> None:
    code = f'''
import runpy, sys
class BlockScience:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numpy', 'torch', 'ctypes') or fullname.endswith(
            ('.runtime', '.training', '.observe', '.panel', '.schedule', '.report',
             '.data', '.score', '.resources')
        ):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
sys.path[:0] = [{str(_ROOT / 'src')!r}, {str(_ROOT / 'plugins')!r}]
sys.argv = ['{_PACKAGE}.cli', 'check', '--config', {str(_config(seed))!r}]
runpy.run_module('{_PACKAGE}.cli', run_name='__main__')
'''
    checked = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', code],
                             cwd=tmp_path, capture_output=True, text=True, check=True)
    assert not checked.stderr and not list(tmp_path.iterdir())
    result = json.loads(checked.stdout)
    recipe = result['recipe']
    assert result['status'] == 'VALID'
    assert recipe['run_id'] == f'{_RUN_PREFIX}-s{seed}'
    assert recipe['parent_run_id'] == _PARENT
    assert recipe['slots'] == [f'k01-s{seed}']
    assert recipe['arms'] == {f'k01-s{seed}': {'key_id': 'K01', 'init_seed': seed}}
    assert recipe['wall_seconds'] == 8100 and recipe['epochs'] == 100
    assert recipe['window_rows'] == 524288 and recipe['train_rows'] == 5000000
    assert recipe['order_seed'] == 20261201 and recipe['batch_size'] == 250
    assert recipe['complete_passes'] == 10 and recipe['partial_pass_rows'] == 2428800
    assert recipe['count_caps'] == dict(optimizer_updates=209800, forward_rows=52494336,
                                        real_blocks=5065552, null_words=0)
    assert recipe['preflight']['init_seed'] == 71


def test_run_id_binds_recipe_and_shared_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    seen: list[tuple[str, Policy]] = []
    times = iter([_NOW, _NOW + timedelta(minutes=30), _NOW])
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(utc=lambda: next(times)))

    def runner(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
               clocks: Clocks) -> int:
        assert root == tmp_path and recipe['run_id'] == run_id
        seen.append((run_id, policy))
        return 0

    monkeypatch.setattr(cli, '_run', runner)

    def main(seed: int, run_id: str, deadline: str = _DEADLINE) -> int:
        return cli.main(['run', '--config', str(_config(seed)), '--root', str(tmp_path),
                         '--run-id', run_id, '--deadline-utc', deadline])

    run73, run71 = f'{_RUN_PREFIX}-s73', f'{_RUN_PREFIX}-s71'
    assert main(73, run71) == main(71, run73) == 2
    assert main(73, run73) == main(71, run71) == 0
    assert main(71, run71, '2030-01-01T02:15:01Z') == 2
    assert [run_id for run_id, _ in seen] == [run73, run71]
    assert seen[0][1] == seen[1][1] and seen[0][1].deadline_utc == _DEADLINE
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('fault', ['seed', 'deadline_key', 'duplicate', 'numeric_type'])
def test_static_check_rejects_modified_recipe(tmp_path: Path, fault: str) -> None:
    value = json.loads(_config(73).read_text(encoding='utf-8'))
    if fault == 'seed':
        value['arms']['k01-s73']['init_seed'] = 71
    elif fault == 'deadline_key':
        value['deadline_utc'] = _DEADLINE
    elif fault == 'numeric_type':
        value['window_rows'] = float(value['window_rows'])
    text = json.dumps(value)
    if fault == 'duplicate':
        text = text[:-1] + ', "epochs": 100}'
    path = tmp_path / 'invalid.json'
    path.write_text(text, encoding='utf-8')
    assert cli.main(['check', '--config', str(path)]) == 2


def test_source_extends_parent() -> None:
    parent = parent_cli.source_identity()
    assert len(parent) == 154
    prefix = _PACKAGE.replace('.', '/')
    path = _ROOT / 'plugins' / prefix
    modules = ('__init__', 'cli', 'config', 'training', 'panel', 'schedule', 'report')
    expected = {f'{prefix}/{name}.py': sha256((path / f'{name}.py').read_bytes()).hexdigest()
                for name in modules}
    source = cli.source_identity()
    assert source == {**parent, **expected}
    assert len(source) == 161


@pytest.mark.parametrize(('seed', 'fault'), [
    (73, None), (71, None), (73, 'metadata'), (71, 'prefix_label'), (73, 'prefix_panel'),
    (71, 'test_hash'), (73, 'replay'), (71, 'reload'), (73, 'mid_window'),
])
def test_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
               seed: int, fault: str | None) -> None:
    import numpy as np
    from cipher_lab_plugins.direct_block.cube_compare import resources
    from cipher_lab_plugins.direct_block.fit import Floats, Indices, Labels
    from cipher_lab_plugins.direct_block.present64_frontier.data import Panel
    from cipher_lab_plugins.direct_block.present_r3_key_control.training import PanelSource
    from cipher_lab_plugins.direct_block.present_r3_scale_5m import schedule, training

    trial = config.TRIALS[f'{_RUN_PREFIX}-s{seed}']
    now = _NOW
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: now)
    policy = Policy(2, 8100, 86400, _DEADLINE, rss_stop_bytes=2**20, output_bytes=2**20,
                    optimizer_updates=6, forward_rows=13, real_blocks=26, null_words=0)
    trace: list[tuple[object, ...]] = []
    points = np.arange(7, dtype=np.uint64)
    labels = (np.arange(7 * 64).reshape(7, 64) // 7 % 2).astype(np.uint8)
    prefix = Panel(points[:3], labels[:3])
    train = Panel(points, labels)
    test = Panel(np.arange(10, 13, dtype=np.uint64), np.ones((3, 64), dtype=np.uint8))
    panels = {'train': train, 'test': test}

    def pin(panel: Panel, corrupt: str | None = None) -> config.PanelPin:
        return config.PanelPin(len(panel),
                               '0' * 64 if corrupt == 'label' else sha256(panel.labels).hexdigest(),
                               '0' * 64 if corrupt == 'panel' else panel.digest())

    metadata = {'sha256': 'a' * 64, 'train_sha256': 'b' * 64, 'test_sha256': 'c' * 64,
                'prefix_sha256': 'd' * 64, 'train_rows': 7, 'test_rows': 3, 'prefix_rows': 3,
                'encoding': 'little-endian uint64', 'unique': True}
    monkeypatch.setattr(config, 'panel_metadata', lambda: metadata)
    monkeypatch.setattr(config, 'TRAIN_PREFIX', pin(prefix, {
        'prefix_label': 'label', 'prefix_panel': 'panel',
    }.get(fault or '')))
    monkeypatch.setattr(config, 'TEST', pin(test, 'label' if fault == 'test_hash' else None))
    for name, value in [('TRAIN_ROWS', 7), ('WINDOW_ROWS', 5), ('EPOCHS', 2), ('BATCH_SIZE', 2)]:
        monkeypatch.setattr(config, name, value)

    class FakeWindow:
        def __init__(self, panel: Panel, rows: int, order_seed: int) -> None:
            assert panel is train and rows == 5 and order_seed == 20261201
            self.window = -1

        def __len__(self) -> int:
            return 5

        def order(self, window: int) -> Indices:
            assert window == self.window + 1
            self.window = window
            return np.arange(5, dtype=np.intp)

        def batch(self, indices: Indices) -> tuple[Floats, Labels]:
            return train.batch((self.window * 5 + indices) % len(train))

    monkeypatch.setattr(schedule, 'WindowPanel', FakeWindow)

    class FakeEngine:
        def __init__(self, curve: list[dict[str, object]]) -> None:
            self.curve = curve
            self.rows = self.batch_rows = self.updates = 0
            self.reloaded = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            words = np.packbits(inputs.astype(np.uint8), axis=1)[:, -1]
            trace.append(('train', *map(int, words)))

            def backward(y: Labels) -> float:
                self.batch_rows = len(y)
                return 0.25

            return backward

        def update(self) -> None:
            nonlocal now
            self.rows += self.batch_rows
            self.updates += 1
            if self.rows == 5:
                self.curve.append({'epoch': len(self.curve) + 1, 'rows': self.rows,
                                   'groups': [{'bce': .25, 'bits': 80, 'correct_bits': 80,
                                               'accuracy': 1.}] * 4})
                self.rows = 0
            if fault == 'mid_window' and self.updates == 4:
                now = datetime.fromisoformat(_DEADLINE)

        def predict(self, inputs: Floats) -> Floats:
            assert self.reloaded
            trace.append(('predict', len(inputs)))
            return np.zeros(inputs.shape, dtype=np.float32)

        def dump(self) -> bytes:
            trace.append(('save',))
            return trial.slot.encode()

        def restore(self, raw: bytes) -> None:
            assert raw == trial.slot.encode()
            trace.append(('reload',))
            if fault == 'reload':
                raise ValueError('reload fixture')
            self.reloaded = True

    def execute(meter: Meter, store: RunStore, summary: dict[str, object],
                spec: config.Trial) -> None:
        def load(key: str, split: str) -> Panel:
            event = ('labels', key, split)
            assert key == 'K01' and event not in trace
            trace.append(event)
            if split == 'test':
                state: Any = read_saved(tmp_path, trial.run_id)
                arm = state['summary']['arms'][trial.slot]
                assert arm['best_reloaded'] is True
                assert [p['epoch'] for p in arm['train']] == [1, 2]
                assert [p['epoch'] for p in arm['group_train']] == [1, 2]
            panel = panels[split]
            meter.reserve('real_blocks', len(panel))
            meter.complete('real_blocks', len(panel))
            return panel

        def make_panels(ledger: Meter) -> PanelSource:
            assert ledger is meter
            actual = {**metadata, 'prefix_rows': 4} if fault == 'metadata' else metadata
            return actual, load, lambda key: trace.append(('verify', key))

        def make(bound: config.Trial, curve: list[dict[str, object]]) -> FakeEngine:
            assert bound == spec == trial
            trace.append(('make', trial.slot, seed))
            return FakeEngine(curve)

        def gate(ledger: Meter) -> None:
            trace.append(('kat',))
            ledger.reserve('real_blocks', 16)
            ledger.complete('real_blocks', 16)

        def preflight(ledger: Meter, evidence: dict[str, object]) -> None:
            trace.append(('replay',))
            assert ledger is meter
            evidence.update(config.PREFLIGHT)
            if fault == 'replay':
                evidence['completed_forward_rows'] = 750

        training.run(meter, store, summary, trial=spec, gate=gate, preflight=preflight,
                     make_panels=make_panels, make=make)

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        assert saved['status'] in ('SUCCEEDED', 'FAILED', 'STOPPED')
        source = {key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')}
        return {'index.html': b'fixture', 'report.md': b'fixture',
                'source.json': json.dumps({'schema': 1, **source}).encode()}

    monkeypatch.setattr(resources, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', lambda: {'fixture/source.py': 'a' * 64})
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'fixture'})
    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, '_report', report)
    code = cli._run(tmp_path, trial.run_id, {'window_rows': 5}, policy, clocks)
    saved: Any = read_saved(tmp_path, trial.run_id)
    source = json.loads((tmp_path / 'result' / trial.run_id / 'source.json').read_bytes())
    assert source == {'schema': 1, **{key: saved[key] for key in (
        'run_id', 'run_ref', 'run_sha256',
    )}}
    summary = saved['summary']
    arm = summary['arms'].get(trial.slot, {})
    if fault is not None:
        assert 'test' not in summary
        assert not any(event[0] == 'predict' for event in trace)
        assert (('labels', 'K01', 'test') in trace) == (fault == 'test_hash')
        if fault == 'mid_window':
            assert code == 3 and saved['status'] == 'STOPPED'
            assert arm['epochs_completed'] == 1
            assert [p['step'] for p in arm['train']] == [3]
            assert [p['rows'] for p in arm['group_train']] == [5]
            assert saved['counts']['completed_forward_rows'] == 7
        else:
            assert code == 4 and saved['status'] == 'FAILED'
        if fault in ('metadata', 'prefix_label', 'prefix_panel', 'replay'):
            assert not any(event[0] == 'make' for event in trace)
        return

    assert code == 0 and saved['status'] == 'SUCCEEDED' and summary['phase'] == 'COMPLETE'
    assert summary['parent_run_id'] == _PARENT and summary['panel'] == metadata
    assert list(summary['arms']) == [trial.slot] and arm['init_seed'] == seed
    assert arm['train_label_sha256'] == pin(train).label_sha256
    assert arm['train_panel_sha256'] == pin(train).panel_sha256
    assert arm['train_prefix_label_sha256'] == pin(prefix).label_sha256
    assert arm['train_prefix_panel_sha256'] == pin(prefix).panel_sha256
    assert arm['test_label_sha256'] == pin(test).label_sha256
    assert arm['test_panel_sha256'] == pin(test).panel_sha256
    assert arm['best_reloaded'] and arm['selected']['epoch'] == 2
    assert [point['step'] for point in arm['train']] == [3, 6]
    assert [point['rows'] for point in arm['group_train']] == [5, 5]
    assert trace == [
        ('kat',), ('replay',), ('labels', 'K01', 'train'), ('verify', 'K01'),
        ('make', trial.slot, seed), ('train', 0, 1), ('train', 2, 3), ('train', 4),
        ('train', 5, 6), ('train', 0, 1), ('train', 2), ('save',), ('reload',),
        ('labels', 'K01', 'test'), ('predict', 2), ('predict', 1),
    ]
    assert set(summary['test']) == {'model', 'constant'}
    for score in summary['test'].values():
        assert set(score['groups']) == {'group0', 'mod1', 'mod2', 'mod3'}
    for status in ('attempted', 'completed'):
        assert {kind: saved['counts'][f'{status}_{kind}'] for kind in config.CAPS} == dict(
            optimizer_updates=6, forward_rows=13, real_blocks=26, null_words=0)
