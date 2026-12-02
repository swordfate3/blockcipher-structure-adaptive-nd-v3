"""Artificial TRAIN-only lifecycle and stdlib admission for gate replay."""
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
from cipher_lab_plugins.direct_block.present_r3_gate_replay import cli, config
from cipher_lab_plugins.direct_block.present_r3_group_diagnostic import config as diagnostic
from cipher_lab_plugins.direct_block.present_r3_scale_5m import cli as parent_cli

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = 'cipher_lab_plugins.direct_block.present_r3_gate_replay'
_RUN_ID = 'innovation2-present80-r3-gate-replay-20261202'
_PARENT = 'innovation2-present80-r3-scale-5m-20261202'
_NOW = datetime(2030, 1, 1, tzinfo=UTC)
_DEADLINE = '2030-01-01T01:00:00Z'


def _config(seed: int) -> Path:
    return _ROOT / 'configs' / f'direct-block-present80-r3-gate-replay-s{seed}.json'


@pytest.mark.parametrize('seed', [73, 71])
def test_stdlib_check(seed: int, tmp_path: Path) -> None:
    code = f'''
import runpy, sys
class BlockScience:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numpy', 'torch', 'ctypes') or fullname.endswith(
            ('.runtime', '.training', '.observe', '.panel', '.schedule', '.report',
             '.data', '.score', '.resources', '.gates', '.ciphers')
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
    assert recipe['method'] == 'direct-block-present80-r3-gate-replay-v1'
    assert recipe['run_id'] == f'{_RUN_ID}-s{seed}' and recipe['parent_run_id'] == _PARENT
    assert recipe['slots'] == [f'k01-s{seed}']
    assert recipe['arms'] == {f'k01-s{seed}': {'key_id': 'K01', 'init_seed': seed}}
    assert recipe['wall_seconds'] == 3600 and recipe['epochs'] == 16
    assert recipe['window_rows'] == 524288 and recipe['train_rows'] == 5000000
    assert recipe['order_seed'] == 20261201 and recipe['batch_size'] == 250
    assert recipe['complete_passes'] == 1 and recipe['partial_pass_rows'] == 3388608
    assert recipe['updates_per_fit'] == 33568 and recipe['train_presentations_per_fit'] == 8388608
    assert recipe['count_caps'] == dict(optimizer_updates=33568, forward_rows=8388608,
                                        real_blocks=5000016, null_words=0)
    assert recipe['preflight']['init_seed'] == 71
    assert recipe['preflight']['attempted_optimizer_updates'] == 2
    assert recipe['preflight']['attempted_forward_rows'] == 1000
    assert recipe['test_admission'].startswith('disabled') and 'constant' not in recipe
    assert recipe['label_sha256'] == {
        'train_prefix': config.TRAIN_PREFIX.label_sha256,
        'train': 'c609282b94e44fb3516f3aea529441ebe9d6d796da3a78526ad305ebb7e72ef1',
    }
    assert recipe['labeled_panel_sha256'] == {
        'train_prefix': config.TRAIN_PREFIX.panel_sha256,
        'train': '0f68ba550c025d25f9508fb4ea0e3683ed8bdc5cb4eb771599ac5fd84b52d27c',
    }
    probes = sorted(set(range(0, 16 * 2098, 2098)) | {1, 4, 16, 64, 256, 1024, 33567}
                    | set(range(10 * 2098, 16 * 2098, 256)))
    assert recipe['probe_steps'] == probes == list(config.PROBE_STEPS)
    assert len(probes) == recipe['probe_batches'] == 72
    assert sum(38 if step % 2098 == 2097 else 250 for step in probes) == 17788
    assert recipe['probe_rows'] == 17788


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

    run73, run71 = f'{_RUN_ID}-s73', f'{_RUN_ID}-s71'
    assert main(73, run71) == main(71, run73) == 2
    assert main(73, run73) == main(71, run71) == 0
    assert main(71, run71, '2030-01-01T01:00:01Z') == 2
    assert [run_id for run_id, _ in seen] == list(config.TRIALS) == [run73, run71]
    policy = seen[0][1]
    assert policy == seen[1][1] and policy.deadline_utc == _DEADLINE
    assert policy.wall_seconds == 3600 and policy.cpu_seconds == diagnostic.CPU_SECONDS
    assert policy.rss_stop_bytes == diagnostic.RSS_BYTES
    assert policy.output_bytes == diagnostic.OUTPUT_BYTES
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('fault', ['seed', 'test_admission', 'probe_steps', 'duplicate', 'type'])
def test_check_rejects_modified_recipe(tmp_path: Path, fault: str) -> None:
    value = json.loads(_config(73).read_text(encoding='utf-8'))
    if fault == 'seed':
        value['arms']['k01-s73']['init_seed'] = 71
    elif fault == 'test_admission':
        value['test_admission'] = 'after strict reload'
    elif fault == 'probe_steps':
        value['probe_steps'] = value['probe_steps'][:-1]
    elif fault == 'type':
        value['window_rows'] = float(value['window_rows'])
    text = json.dumps(value)
    if fault == 'duplicate':
        text = text[:-1] + ', "epochs": 16}'
    path = tmp_path / 'invalid.json'
    path.write_text(text, encoding='utf-8')
    assert cli.main(['check', '--config', str(path)]) == 2


def test_source_extends_parent() -> None:
    parent = parent_cli.source_identity()
    assert len(parent) == 161
    prefix = _PACKAGE.replace('.', '/')
    path = _ROOT / 'plugins' / prefix
    modules = ('__init__', 'cli', 'config', 'training', 'gates', 'observe', 'report')
    expected = {f'{prefix}/{name}.py': sha256((path / f'{name}.py').read_bytes()).hexdigest()
                for name in modules}
    source = cli.source_identity()
    assert source == {**parent, **expected}
    assert len(source) == 168


@pytest.mark.parametrize(('seed', 'fault'), [
    (73, None), (71, None), (73, 'metadata'), (71, 'full_label'), (73, 'full_panel'),
    (71, 'prefix'), (73, 'preflight'), (71, 'restore'), (73, 'checkpoint'),
    (71, 'bad_probe_rows'), (73, 'missing_probe_field'), (71, 'mid_window'),
])
def test_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
               seed: int, fault: str | None) -> None:
    import numpy as np
    from cipher_lab_plugins.direct_block.cube_compare import resources
    from cipher_lab_plugins.direct_block.fit import Engine, Floats, Indices, Labels
    from cipher_lab_plugins.direct_block.present64_frontier.data import Panel
    from cipher_lab_plugins.direct_block.present_r3_gate_replay import training
    from cipher_lab_plugins.direct_block.present_r3_key_control.training import PanelSource
    from cipher_lab_plugins.direct_block.present_r3_scale_5m import config as scale_config
    from cipher_lab_plugins.direct_block.present_r3_scale_5m import schedule

    trial = config.TRIALS[f'{_RUN_ID}-s{seed}']
    now = _NOW
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: now)
    policy = Policy(2, 3600, 86400, _DEADLINE, rss_stop_bytes=2**20, output_bytes=2**20,
                    optimizer_updates=6, forward_rows=10, real_blocks=23, null_words=0)
    events: list[tuple[object, ...]] = []
    points = np.arange(7, dtype=np.uint64)
    labels = (np.arange(7 * 64).reshape(7, 64) // 7 % 2).astype(np.uint8)
    prefix, train = Panel(points[:3], labels[:3]), Panel(points, labels)
    probes = (0, 2, 3, 5)
    checkpoint = tmp_path / 'models' / trial.run_id / f'{trial.slot}.pt'

    def pin(panel: Panel) -> config.PanelPin:
        return config.PanelPin(len(panel), sha256(panel.labels).hexdigest(), panel.digest())

    metadata = {'sha256': 'a' * 64, 'train_sha256': 'b' * 64, 'test_sha256': 'c' * 64,
                'prefix_sha256': 'd' * 64, 'train_rows': 7, 'test_rows': 3, 'prefix_rows': 3,
                'encoding': 'little-endian uint64', 'unique': True}
    monkeypatch.setattr(config, 'panel_metadata', lambda: metadata)
    full_pin, prefix_pin = pin(train), pin(prefix)
    monkeypatch.setattr(config, 'TRAIN', config.PanelPin(
        7, '0' * 64 if fault == 'full_label' else full_pin.label_sha256,
        '0' * 64 if fault == 'full_panel' else full_pin.panel_sha256,
    ))
    monkeypatch.setattr(scale_config, 'TRAIN_PREFIX', config.PanelPin(
        3, '0' * 64 if fault == 'prefix' else prefix_pin.label_sha256, prefix_pin.panel_sha256,
    ))
    for name, value in [('TRAIN_ROWS', 7), ('WINDOW_ROWS', 5), ('EPOCHS', 2), ('BATCH_SIZE', 2),
                        ('PROBE_STEPS', probes)]:
        monkeypatch.setattr(config, name, value)

    def seeded_order(rows: int, seed_value: int) -> Callable[[int], Indices]:
        assert (rows, seed_value) == (7, 20261201)

        def order(pass_index: int) -> Indices:
            assert pass_index in (0, 1)
            events.append(('pass', pass_index))
            return np.arange(rows, dtype=np.intp)[::1 if pass_index == 0 else -1]

        return order

    monkeypatch.setattr(schedule, 'seeded_order', seeded_order)

    class FakeEngine:
        def __init__(self) -> None:
            self.curve: list[dict[str, object]] = []
            self.trace: list[dict[str, object]] = []
            self.rows = self.batch_rows = self.updates = 0
            self.probe: dict[str, object] | None = None

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            words = np.packbits(inputs.astype(np.uint8), axis=1)[:, -1]
            events.append(('train', *map(int, words)))
            self.probe = None
            if self.updates in probes:
                self.probe = {
                    'step': self.updates, 'rows': len(inputs),
                    'input_sha256': sha256(inputs.astype('<f4').tobytes()).hexdigest(),
                    'gates': {
                        'layers': [{gate: {'mean': .5, 'std': .01,
                                           'fraction_le_0_1': 0., 'fraction_ge_0_9': 0.}
                                    for gate in ('i', 'f', 'g', 'o')}] * 2,
                        'native_max_abs_error': {'output': 0., 'hidden': 0., 'cell': 0.},
                    },
                    'hidden_std_rms': .01, 'native_hidden_grad_rms': .01,
                    'grad_rms': [.012] * 4,
                    'groups': [{'weight_rms': .034, 'weight_grad_rms': .012,
                                'hidden_grad_contribution_rms': .002,
                                'label_hidden_cov_rms': .003}] * 4,
                }

            def backward(y: Labels) -> float:
                self.batch_rows = len(y)
                return 0.25

            return backward

        def update(self) -> None:
            nonlocal now
            if self.probe is not None:
                if fault == 'bad_probe_rows' and self.updates == 5:
                    self.probe['rows'] = 2
                if fault == 'missing_probe_field' and self.updates == 5:
                    del self.probe['gates']
                self.trace.append(self.probe)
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
            pytest.fail('replay must not score or predict')

        def dump(self) -> bytes:
            events.append(('save', self.updates))
            return trial.slot.encode()

        def restore(self, raw: bytes) -> None:
            assert raw == trial.slot.encode() and checkpoint.read_bytes() == raw
            events.append(('restore',))
            if fault == 'restore':
                raise ValueError('strict restore fixture')

    engine = FakeEngine()
    if fault == 'checkpoint':
        original_read = RunStore.read_model

        def read_model(store: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
            raw = checkpoint.read_bytes()
            try:
                checkpoint.write_bytes(b'corrupt')
                return original_read(store, ref, digest, max_bytes)
            finally:
                checkpoint.write_bytes(raw)

        monkeypatch.setattr(RunStore, 'read_model', read_model)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object],
                spec: config.Trial) -> None:
        def load(key: str, split: str) -> Panel:
            assert (key, split) == ('K01', 'train') and ('labels',) not in events
            events.append(('labels',))
            meter.reserve('real_blocks', len(train))
            meter.complete('real_blocks', len(train))
            return train

        def make_panels(ledger: Meter) -> PanelSource:
            assert ledger is meter
            actual = {**metadata, 'unique': 1} if fault == 'metadata' else metadata
            return actual, load, lambda key: events.append(('verify', key))

        def make(bound: config.Trial) -> Engine:
            assert bound == spec == trial
            events.append(('make', trial.slot, seed))
            return engine

        def wrap(native: Engine, rows: int, curve: list[dict[str, object]],
                 steps: tuple[int, ...], trace: list[dict[str, object]]) -> Engine:
            assert native is engine and rows == 5 and steps == probes
            engine.curve, engine.trace = curve, trace
            return engine

        def gate(ledger: Meter) -> None:
            assert ledger is meter
            events.append(('kat',))
            ledger.reserve('real_blocks', 16)
            ledger.complete('real_blocks', 16)

        def preflight(ledger: Meter, evidence: dict[str, object]) -> None:
            events.append(('preflight',))
            assert ledger is meter
            evidence.update(config.PREFLIGHT)
            if fault == 'preflight':
                evidence['completed_forward_rows'] = 750

        training.run(meter, store, summary, trial=spec, gate=gate, preflight=preflight,
                     make_panels=make_panels, make=make, wrap=wrap)

    monkeypatch.setattr(resources, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', lambda: {'fixture/source.py': 'a' * 64})
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'fixture'})
    monkeypatch.setattr(cli, '_execute', execute)
    recipe: dict[str, object] = {'window_rows': 5, 'batch_size': 2, 'epochs': 2}
    code = cli._run(tmp_path, trial.run_id, recipe, policy, clocks)
    saved: Any = read_saved(tmp_path, trial.run_id)
    result_dir = tmp_path / 'result' / trial.run_id
    source = json.loads((result_dir / 'source.json').read_bytes())
    assert source == {'schema': 1, **{key: saved[key] for key in (
        'run_id', 'run_ref', 'run_sha256',
    )}}
    summary = saved['summary']
    arm = summary['arms'].get(trial.slot, {})
    assert 'test' not in summary and not any(key.startswith('test_') for key in arm)
    if fault == 'mid_window':
        assert code == 3 and saved['status'] == 'STOPPED'
        assert arm['epochs_completed'] == 1 and not arm['best_reloaded']
        assert [p['step'] for p in arm['train']] == [3]
        assert [p['rows'] for p in arm['group_train']] == [5]
        assert [p['step'] for p in arm['trace']] == [0, 2]
        assert [p['step'] for p in engine.trace] == [0, 2, 3]
        assert saved['counts']['completed_forward_rows'] == 7
        return
    if fault is not None:
        assert code == 4 and saved['status'] == 'FAILED'
        if fault in ('metadata', 'full_label', 'full_panel', 'prefix', 'preflight'):
            assert not summary['arms'] and not any(event[0] == 'make' for event in events)
        else:
            assert arm['epochs_completed'] == 2 and not arm['best_reloaded']
            assert (('restore',) in events) == (fault == 'restore')
        return

    assert code == 0 and saved['status'] == 'SUCCEEDED' and summary['phase'] == 'COMPLETE'
    assert summary['parent_run_id'] == _PARENT and summary['panel'] == metadata
    assert summary['active_slot'] is None and summary['preflight'] == config.PREFLIGHT
    assert list(summary['arms']) == [trial.slot] and arm['init_seed'] == seed
    assert arm['train_label_sha256'] == full_pin.label_sha256
    assert arm['train_panel_sha256'] == full_pin.panel_sha256
    assert arm['train_prefix_label_sha256'] == prefix_pin.label_sha256
    assert arm['train_prefix_panel_sha256'] == prefix_pin.panel_sha256
    assert arm['best_reloaded'] and arm['selected']['epoch'] == 2
    assert arm['selected']['sha256'] == sha256(checkpoint.read_bytes()).hexdigest()
    assert [point['step'] for point in arm['train']] == [3, 6]
    assert [point['rows'] for point in arm['group_train']] == [5, 5]
    assert [point['step'] for point in arm['trace']] == list(probes)
    assert [point['rows'] for point in arm['trace']] == [2, 1, 2, 1]
    assert arm['trace'] == engine.trace
    markdown = (result_dir / 'report.md').read_text(encoding='utf-8')
    html = (result_dir / 'index.html').read_text(encoding='utf-8')
    assert f'| {trial.slot} | 4 | 6 |' in markdown
    assert '| 2 | 6 | 5 | 0.25 |' in markdown
    assert 'id="method-flow"' in html and 'id="step-aligned"' in html
    assert events == [
        ('kat',), ('preflight',), ('labels',), ('verify', 'K01'), ('make', trial.slot, seed),
        ('pass', 0), ('train', 0, 1), ('train', 2, 3), ('train', 4),
        ('pass', 1), ('train', 5, 6), ('train', 6, 5), ('train', 4), ('save', 6), ('restore',),
    ]
    for kind, value in {'optimizer_updates': 6, 'forward_rows': 10,
                        'real_blocks': 23, 'null_words': 0}.items():
        assert saved['counts'][f'attempted_{kind}'] == saved['counts'][f'completed_{kind}'] == value
