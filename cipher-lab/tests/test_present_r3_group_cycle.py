"""Artificial single-process cycles and stdlib-only admission for both frozen recipes."""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import FitSettings, Floats, Labels
from cipher_lab_plugins.direct_block.present64_frontier.data import Panel
from cipher_lab_plugins.direct_block.present_r3_group_diagnostic import cli, config, training
from cipher_lab_plugins.direct_block.present_r3_key_control.training import PanelSource

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_ROOT = Path(__file__).resolve().parents[1]
_NOW = datetime(2030, 1, 1, tzinfo=UTC)
_DEADLINE = '2030-01-01T01:55:00Z'
_MODULE = 'cipher_lab_plugins.direct_block.present_r3_group_diagnostic.cli'


def _config(seed: int) -> Path:
    return _ROOT / 'configs' / f'direct-block-present80-r3-group-diagnostic-s{seed}.json'


@pytest.mark.parametrize('seed', [73, 71])
def test_stdlib_check(seed: int, tmp_path: Path) -> None:
    code = f'''
import runpy, sys
from pathlib import Path
class BlockScience:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numpy', 'torch', 'ctypes') or fullname.endswith(
            ('.runtime', '.training', '.observe', '.report', '.data', '.score', '.resources')
        ):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
sys.path[:0] = [{str(_ROOT / 'src')!r}, {str(_ROOT / 'plugins')!r}]
sys.argv = ['{_MODULE}', 'check', '--config', {str(_config(seed))!r}]
runpy.run_module('{_MODULE}', run_name='__main__')
'''
    checked = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', code],
                             cwd=tmp_path, capture_output=True, text=True, check=True)
    assert not checked.stderr and not list(tmp_path.iterdir())
    result = json.loads(checked.stdout)
    recipe = result['recipe']
    assert result['status'] == 'VALID'
    assert recipe['run_id'] == f'innovation2-present80-r3-group-diagnostic-20261202-s{seed}'
    assert recipe['slots'] == [f'k01-s{seed}']
    assert recipe['arms'] == {f'k01-s{seed}': {'key_id': 'K01', 'init_seed': seed}}
    assert recipe['wall_seconds'] == 7200 and recipe['epochs'] == 100
    assert recipe['count_caps'] == dict(optimizer_updates=209800, forward_rows=52494336,
                                        real_blocks=589840, null_words=0)
    assert recipe['preflight']['init_seed'] == 71


def test_run_id_binds_recipe_and_same_absolute_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    seen: list[tuple[str, dict[str, object], Policy]] = []
    times = iter([_NOW, _NOW + timedelta(minutes=30), _NOW])
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(utc=lambda: next(times)))

    def runner(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
               clocks: Clocks) -> int:
        assert root == tmp_path
        seen.append((run_id, recipe, policy))
        return 0

    monkeypatch.setattr(cli, '_run', runner)

    def main(seed: int, run_id: str, deadline: str = _DEADLINE) -> int:
        return cli.main(['run', '--config', str(_config(seed)), '--root', str(tmp_path),
                         '--run-id', run_id, '--deadline-utc', deadline])

    run73 = 'innovation2-present80-r3-group-diagnostic-20261202-s73'
    run71 = 'innovation2-present80-r3-group-diagnostic-20261202-s71'
    assert main(73, run71) == main(71, run73) == 2
    assert main(73, run73) == main(71, run71) == 0
    assert main(71, run71, '2030-01-01T02:00:01Z') == 2
    assert [record[0] for record in seen] == [run73, run71]
    assert seen[0][2] == seen[1][2]
    assert seen[0][2].deadline_utc == _DEADLINE
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('fault', ['seed', 'deadline_key', 'duplicate', 'numeric_type'])
def test_static_check_rejects_modified_recipe(tmp_path: Path, fault: str) -> None:
    value = _config(73).read_text(encoding='utf-8')
    obj = json.loads(value)
    if fault == 'seed':
        obj['arms']['k01-s73']['init_seed'] = 71
    elif fault == 'deadline_key':
        obj['deadline_utc'] = _DEADLINE
    elif fault == 'numeric_type':
        obj['epochs'] = float(obj['epochs'])
    value = json.dumps(obj)
    if fault == 'duplicate':
        value = value[:-1] + ', "epochs": 100}'
    path = tmp_path / 'invalid.json'
    path.write_text(value, encoding='utf-8')
    assert cli.main(['check', '--config', str(path)]) == 2


@pytest.mark.parametrize('seed,fault', [(73, None), (71, None),
                                       (73, 'train_hash'), (71, 'test_hash'),
                                       (73, 'replay'), (71, 'reload'), (73, 'deadline')])
def test_cycle(tmp_path: Path, seed: int, fault: str | None) -> None:
    trial = config.TRIALS[f'innovation2-present80-r3-group-diagnostic-20261202-s{seed}']
    settings = FitSettings(epochs=2, batch_size=2, checkpoint_bytes=256, allow_partial_batch=True)
    policy = Policy(2, 7200, 86400, _DEADLINE, rss_stop_bytes=2**20, output_bytes=2**20,
                    optimizer_updates=6, forward_rows=13, real_blocks=24, null_words=0)
    now = _NOW
    meter = Meter(policy, Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: now), lambda: 1)
    store = RunStore.claim(tmp_path, trial.run_id, output_bytes=policy.output_bytes,
                           needs_models=True, model_slots=(trial.slot,),
                           source_supplier=lambda: {'fixture/source.py': 'a' * 64})
    trace: list[tuple[object, ...]] = []
    panels = {'train': Panel(np.arange(5, dtype=np.uint64), np.ones((5, 64), dtype=np.uint8)),
              'test': Panel(np.arange(7, 10, dtype=np.uint64), np.ones((3, 64), dtype=np.uint8))}

    def pin(split: str) -> config.PanelPin:
        panel = panels[split]
        digest = sha256(panel.labels.data).hexdigest() if fault != f'{split}_hash' else '0' * 64
        return config.PanelPin(len(panel), digest, panel.digest())

    class FakeEngine:
        def __init__(self, curve: list[dict[str, object]]) -> None:
            self.curve = curve
            self.rows = 0
            self.batch_rows = 0
            self.reloaded = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            trace.append(('train', len(inputs)))

            def backward(y: Labels) -> float:
                self.batch_rows = len(y)
                return 0.25

            return backward

        def update(self) -> None:
            self.rows += self.batch_rows
            if self.rows == 5:
                self.curve.append({'epoch': len(self.curve) + 1, 'rows': self.rows,
                                   'groups': [{'bce': .25, 'bits': 80, 'correct_bits': 80,
                                               'accuracy': 1.}] * 4})
                self.rows = 0

        def predict(self, inputs: Floats) -> Floats:
            assert self.reloaded
            trace.append(('predict', len(inputs)))
            return np.zeros(inputs.shape, dtype=np.float32)

        def dump(self) -> bytes:
            trace.append(('save',))
            return trial.slot.encode()

        def restore(self, raw: bytes) -> None:
            nonlocal now
            assert raw == trial.slot.encode()
            trace.append(('reload',))
            if fault == 'reload':
                raise ValueError('reload fixture')
            if fault == 'deadline':
                now = datetime.fromisoformat(_DEADLINE)
            self.reloaded = True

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

    def make_panels(ledger: Meter) -> PanelSource:
        assert ledger is meter
        return config.panel_metadata(), load, lambda key: trace.append(('verify', key))

    def load(key: str, split: str) -> Panel:
        event = ('labels', key, split)
        assert key == 'K01' and event not in trace
        trace.append(event)
        if split == 'test':
            saved: Any = read_saved(tmp_path, trial.run_id)
            arm = saved['summary']['arms'][trial.slot]
            assert arm['best_reloaded'] is True
            assert [p['epoch'] for p in arm['train']] == [1, 2]
            assert [p['epoch'] for p in arm['group_train']] == [1, 2]
        panel = panels[split]
        meter.reserve('real_blocks', len(panel))
        meter.complete('real_blocks', len(panel))
        return panel

    def make(spec: config.Trial, curve: list[dict[str, object]]) -> FakeEngine:
        assert spec == trial
        trace.append(('make', trial.slot, seed))
        return FakeEngine(curve)

    def execute() -> None:
        training.run(meter, store, {}, trial=trial, settings=settings,
                     train_pin=pin('train'), test_pin=pin('test'),
                     gate=gate, preflight=preflight, make_panels=make_panels, make=make)

    if fault is not None:
        if fault == 'deadline':
            with pytest.raises(Stopped, match='DEADLINE'):
                execute()
        else:
            with pytest.raises(ValueError):
                execute()
        saved = read_saved(tmp_path, trial.run_id)
        partial_summary = saved['summary']
        assert saved['status'] == 'RUNNING' and isinstance(partial_summary, dict)
        assert 'test' not in partial_summary
        assert ('labels', 'K01', 'test') not in trace or fault == 'test_hash'
        assert not any(kind[0] == 'predict' for kind in trace)
        if fault in ('train_hash', 'replay'):
            assert not any(kind[0] == 'make' for kind in trace)
        return

    execute()
    saved = read_saved(tmp_path, trial.run_id)
    summary: Any = saved['summary']
    assert saved['status'] == 'SUCCEEDED' and summary['phase'] == 'COMPLETE'
    assert list(summary['arms']) == [trial.slot]
    arm = summary['arms'][trial.slot]
    assert arm['init_seed'] == seed
    assert arm['train_label_sha256'] == pin('train').label_sha256
    assert arm['test_label_sha256'] == pin('test').label_sha256
    assert arm['best_reloaded'] and arm['selected']['epoch'] == 2
    before = [('kat',), ('replay',), ('labels', 'K01', 'train'), ('verify', 'K01'),
              ('make', trial.slot, seed)]
    batches = [('train', 2), ('train', 2), ('train', 1)] * 2
    after = [('save',), ('reload',), ('labels', 'K01', 'test'), ('predict', 2), ('predict', 1)]
    assert trace == before + batches + after
    assert set(summary['test']) == {'model', 'constant'}
    for score in summary['test'].values():
        assert set(score['groups']) == {'group0', 'mod1', 'mod2', 'mod3'}
    assert summary['preflight']['completed_optimizer_updates'] == 2
    assert summary['preflight']['completed_forward_rows'] == 1000
    counts: Any = saved['counts']
    for status in ('attempted', 'completed'):
        assert counts[f'{status}_optimizer_updates'] == 6
        assert counts[f'{status}_forward_rows'] == 13
        assert counts[f'{status}_real_blocks'] == 24
        assert counts[f'{status}_null_words'] == 0
