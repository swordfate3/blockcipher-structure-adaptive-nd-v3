"""Exercise the six-round recipe and shared owner against artificial panels."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.fit import Floats, Indices, Labels
from cipher_lab_plugins.direct_block.present64_frontier import data as public_kat
from cipher_lab_plugins.direct_block.present_r3_key_control import runtime as base_runtime
from cipher_lab_plugins.direct_block.present_r6_transfer import (
    cli,
    config,
    data,
    report,
    runtime,
    score,
)
from cipher_lab_plugins.direct_block.present_r45_transfer import cli as r45_cli
from cipher_lab_plugins.direct_block.present_r45_transfer import training
from cipher_lab_plugins.direct_block.present_r45_transfer.data import Panel

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_PLUGIN = 'cipher_lab_plugins.direct_block.present_r6_transfer.cli'
_CONFIG = _ROOT / 'configs/direct-block-present80-r6-transfer.json'
_SLOTS = ('r6-warm', 'r6-cold')


def test_frozen_stdlib_check(tmp_path: Path) -> None:
    code = '''
import sys
from cipher_lab.cli import main
class BlockScience:
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'numpy', 'scipy', 'torch'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
raise SystemExit(main())
'''
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_ROOT / path)
                                                      for path in ('src', 'plugins', 'tests'))}
    args = [sys.executable, '-S', '-c', code, '--plugin', _PLUGIN, 'check', '--config']
    checked = subprocess.run([*args, str(_CONFIG)], cwd=tmp_path, env=env,
                             capture_output=True, text=True, check=True)
    output = json.loads(checked.stdout)
    assert output == {'status': 'VALID', 'recipe': json.loads(_CONFIG.read_text(encoding='utf-8'))}
    assert not list(tmp_path.iterdir())
    recipe = output['recipe']
    assert recipe['method'] == 'direct-block-present80-r6-transfer-v1'
    assert recipe['run_id'] == 'innovation2-present80-r6-transfer-20261203'
    assert recipe['slots'] == list(_SLOTS) and recipe['rounds'] == [6]
    assert recipe['arms'] == {slot: {'rounds': 6, 'arm': kind, 'parameters': 8_332_864,
                                    'init_seed': 73}
                              for slot, kind in zip(_SLOTS, ('warm', 'cold'), strict=True)}
    assert recipe['count_caps'] == {'real_blocks': 655_376, 'null_words': 0,
                                    'optimizer_updates': 419_600, 'forward_rows': 105_119_744}
    assert recipe['train_presentations_cap'] == 104_857_600
    assert recipe['train_rows'] == 524_288 and recipe['test_rows'] == 131_072
    assert recipe['train_rows'] % recipe['batch_size'] == 38
    assert recipe['wall_seconds'] == 18_000 and recipe['physical_gpu_index'] == 1
    assert recipe['dev_selections'] == recipe['retry_count'] == 0
    assert recipe['test_panel']['domain'] == 'cipher-lab/present80/r6-transfer/test/v1'
    assert recipe['test_panel']['seed'] == 20261203
    assert recipe['test_panel']['r45_test_sha256'] == (
        '4ff3765c48e1335370560b88977960ecfd37f187981db742ea650de5a51a8a9a'
    )
    assert recipe['checkpoint_bytes'] - 4 * recipe['arms']['r6-warm']['parameters'] == 222_976
    assert recipe['warm_source']['sha256'] == (
        'd57ccc208fe8b5487b86ce50a95b8276b86320c82b3bc124c8f5b394a74ac9b4'
    )
    assert recipe['warm_source']['ref'] == (
        'work/models/innovation2-present80-r45-transfer-20261203/r5-warm.pt'
    )
    assert recipe['warm_source']['prefix_blocks'] == 5
    assert recipe['warm_source']['path_env'] == 'PRESENT_R6_R5_CHECKPOINT'

    altered = tmp_path / 'altered.json'
    recipe['epochs'] -= 1
    altered.write_text(json.dumps(recipe), encoding='utf-8')
    rejected = subprocess.run([*args, str(altered)], cwd=tmp_path, env=env,
                              capture_output=True, text=True, check=False)
    assert rejected.returncode == 2
    assert json.loads(rejected.stderr)['reason'] == 'INVALID_ARGUMENTS_OR_CONFIG'
    assert list(tmp_path.iterdir()) == [altered]


def test_source_inventory_extends_the_complete_r45_closure() -> None:
    prefix = 'cipher_lab_plugins/direct_block/present_r6_transfer'
    expected = r45_cli.source_identity()
    for module in ('__init__', 'cli', 'config', 'data', 'runtime', 'score', 'report'):
        name = f'{prefix}/{module}.py'
        expected[name] = sha256((_ROOT / 'plugins' / name).read_bytes()).hexdigest()
    assert cli.source_identity() == expected


@pytest.mark.parametrize('fault', [None, 'source-pin', 'prefix', 'reload', 'activate',
                                  'source-before-render', 'source-during-render'])
def test_owned_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                     capsys: pytest.CaptureFixture[str], fault: str | None) -> None:
    for name, value in dict(TRAIN_ROWS=5, TEST_ROWS=3, EPOCHS=2, BATCH_SIZE=2,
                            GPU_DEVICE='cpu').items():
        monkeypatch.setattr(config, name, value)
    caps = dict(real_blocks=24, null_words=0, optimizer_updates=12, forward_rows=26)
    policy = Policy(2, 600, 600, '2030-01-02T00:00:00Z', rss_stop_bytes=2**30,
                    output_bytes=2**20, **caps)
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    panels = {'train': Panel(np.arange(1, 6, dtype=np.uint64), np.zeros((5, 64), np.uint8)),
              'test': Panel(np.arange(10, 13, dtype=np.uint64), np.ones((3, 64), np.uint8))}
    trace: list[tuple[object, ...]] = []
    batches: dict[str, list[bytes]] = {slot: [] for slot in _SLOTS}
    reports: list[dict[str, object]] = []
    prefix = {'fixture': object()}

    def fixed_order(rows: int, seed: int) -> Callable[[int], Indices]:
        assert (rows, seed) == (5, config.ORDER_SEED)
        orders = [[4, 3, 2, 1, 0], [1, 0, 3, 4, 2]]
        return lambda epoch: np.asarray(orders[epoch], dtype=np.intp)

    class FakeEngine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.restored = self.active = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            batches[self.slot].append(inputs.tobytes())

            def backward(labels: Labels) -> float:
                assert (labels == 0).all()
                return .5

            return backward

        def update(self) -> None:
            pass

        def predict(self, inputs: Floats) -> Floats:
            assert self.active
            return np.full_like(inputs, 1 if self.slot == _SLOTS[0] else -1)

        def dump(self) -> bytes:
            trace.append(('save', self.slot))
            return self.slot.encode('ascii')

        def restore(self, raw: bytes) -> None:
            assert raw == self.slot.encode('ascii')
            trace.append(('reload', self.slot))
            if fault == 'reload' and self.slot == _SLOTS[-1]:
                raise ValueError('fixture restore failed')
            self.restored = True

        def activate(self) -> None:
            assert self.restored
            trace.append(('activate', self.slot))
            if fault == 'activate' and self.slot == _SLOTS[-1]:
                raise ValueError('fixture activation failed')
            self.active = True

    audits = 0
    source_changed = False

    def source_identity() -> dict[str, str]:
        nonlocal audits
        audits += 1
        # The admission fault is transient so the finalized failure can still be reported.
        changed = source_changed or (fault == 'source-pin' and audits == 2)
        return {'fixture/cycle.py': ('b' if changed else 'a') * 64}

    def device() -> dict[str, object]:
        trace.append(('device',))
        return {'device': 'fixture'}

    def load_prefix() -> dict[str, object]:
        trace.append(('prefix',))
        if fault == 'prefix':
            raise ValueError('fixture source failed')
        return prefix

    def gate(meter: Meter) -> None:
        trace.append(('kat',))
        meter.reserve('real_blocks', config.KAT_BLOCKS)
        meter.complete('real_blocks', config.KAT_BLOCKS)

    def make_panels(meter: Meter) -> Callable[[int, str], Panel]:
        trace.append(('open',))

        def label(rounds: int, split: str) -> Panel:
            assert rounds == 6
            trace.append((split,))
            panel = panels[split]
            meter.reserve('real_blocks', len(panel))
            meter.complete('real_blocks', len(panel))
            return panel

        return label

    def make(slot: str, warm: Mapping[str, object] | None, arm: dict[str, object]) -> FakeEngine:
        trace.append(('make', slot))
        assert arm['rounds'] == 6 and arm['init_seed'] == 73
        if slot == _SLOTS[0]:
            assert warm is prefix and arm['warm_source_sha256'] == config.WARM_SOURCE_SHA256
        else:
            assert slot == _SLOTS[-1] and warm is None and 'warm_source_sha256' not in arm
        return FakeEngine(slot)

    def configure_runtime(device: torch.device) -> dict[str, object]:
        assert device.type == 'cpu'
        trace.append(('configure',))
        return {'fixture': True}

    def engine_factory(device: torch.device) -> Callable[..., FakeEngine]:
        assert device.type == 'cpu'
        trace.append(('factory',))
        return make

    score_fixture = score.measure

    def measure(train: Labels, logits: Mapping[str, Floats], test: Labels) -> dict[str, object]:
        trace.append(('measure',))
        np.testing.assert_array_equal(train, panels['train'].labels)
        np.testing.assert_array_equal(test, panels['test'].labels)
        assert tuple(logits) == _SLOTS
        for slot, sign in zip(_SLOTS, (1, -1), strict=True):
            assert logits[slot].shape == (3, 64) and logits[slot].dtype == np.float32
            assert not logits[slot].flags.writeable and (logits[slot] == sign).all()
        return score_fixture(train, logits, test)

    execute_fixture, render_fixture = cli._execute, report.report_files

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        nonlocal source_changed
        execute_fixture(meter, store, summary)
        summary['uncommitted'] = True
        if fault == 'source-before-render':
            source_changed = True

    def render(saved: dict[str, object]) -> dict[str, bytes]:
        nonlocal source_changed
        assert saved == read_saved(tmp_path, config.RUN_ID)
        summary = saved['summary']
        assert isinstance(summary, dict) and 'uncommitted' not in summary
        files = render_fixture(saved)
        reports.append(saved)
        if fault == 'source-during-render':
            source_changed = True
        return files

    monkeypatch.setattr(training, 'seeded_order', fixed_order)
    monkeypatch.setattr(base_runtime, 'configure', configure_runtime)
    monkeypatch.setattr(runtime, 'load_prefix', load_prefix)
    monkeypatch.setattr(runtime, 'engine_factory', engine_factory)
    monkeypatch.setattr(public_kat, 'gate', gate)
    monkeypatch.setattr(data, 'production', make_panels)
    monkeypatch.setattr(score, 'measure', measure)
    monkeypatch.setattr(report, 'report_files', render)
    monkeypatch.setattr(cli, '_device', device)
    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', source_identity)
    assert cli._run(tmp_path, 'wrong-id', config.recipe(), policy, clocks) == 2
    assert not trace and not audits and not list(tmp_path.iterdir())
    capsys.readouterr()
    code = cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, clocks)
    saved = read_saved(tmp_path, config.RUN_ID)
    assert saved['source'] == {'fixture/cycle.py': 'a' * 64}
    result = tmp_path / 'result' / config.RUN_ID
    if fault in ('source-before-render', 'source-during-render'):
        assert (code, saved['status']) == (4, 'SUCCEEDED')
        output = capsys.readouterr()
        assert not output.out and json.loads(output.err)['reason'] == 'REPORT_FAILED'
        assert reports == ([saved] if fault == 'source-during-render' else [])
        assert not list(result.iterdir())
        return
    assert reports == [saved]
    html = (result / 'index.html').read_text(encoding='utf-8')
    summary, counts = saved['summary'], saved['counts']
    assert isinstance(summary, dict) and isinstance(counts, dict)
    assert summary['method'] == config.METHOD
    assert summary['retry_count'] == summary['work']['dev_selections'] == 0

    fits = [('device',), ('configure',), ('factory',), ('prefix',), ('kat',), ('open',), ('train',),
            ('make', 'r6-warm'), ('save', 'r6-warm'), ('make', 'r6-cold'), ('save', 'r6-cold')]
    reloads = [('reload', slot) for slot in _SLOTS]
    activations = [('activate', slot) for slot in _SLOTS]
    if fault is None:
        assert (code, saved['status']) == (0, 'SUCCEEDED')
        assert trace == [*fits, *reloads, *activations, ('test',), ('measure',)]
        assert batches[_SLOTS[0]] == batches[_SLOTS[1]]
        assert [len(batch) // (64 * 4) for batch in batches[_SLOTS[0]]] == [2, 2, 1, 2, 2, 1]
        assert summary['test_admitted'] is True and set(summary['test']) == {'6'}
        assert summary['test']['6']['boundary']['decision'] == 'INCONCLUSIVE'
        assert 'id="r6-results"' in html and 'INCONCLUSIVE' in html
        assert set(summary['arms']) == set(_SLOTS)
        for slot in _SLOTS:
            arm = summary['arms'][slot]
            assert arm['fit_completed'] is arm['best_reloaded'] is arm['test_activated'] is True
            assert arm['selected']['epoch'] == 2
            assert arm['selected']['sha256'] == sha256(slot.encode('ascii')).hexdigest()
        assert summary['panel_identities']['6']['test_panel_sha256'] == panels['test'].digest()
        assert summary['work']['completed_fits'] == 2
        assert summary['work']['completed_train_presentations'] == 20
        assert summary['work']['completed_test_forward_rows'] == 6
        for name, count in caps.items():
            assert counts[f'attempted_{name}'] == counts[f'completed_{name}'] == count
    else:
        assert (code, saved['status']) == (4, 'FAILED')
        assert summary['test_admitted'] is False and 'test' not in summary
        assert 'id="r6-results"' not in html and 'R6 TEST 未提交' in html
        assert summary['work']['attempted_test_forward_rows'] == 0
        if fault in ('source-pin', 'prefix'):
            assert trace == ([] if fault == 'source-pin' else fits[:4])
            assert summary['reason'] == ('SOURCE_CHANGED' if fault == 'source-pin' else
                                         'WARM_SOURCE_FAILED')
            assert counts['attempted_real_blocks'] == counts['attempted_optimizer_updates'] == 0
        else:
            assert trace == [*fits, *reloads, *(activations if fault == 'activate' else [])]
            assert summary['reason'] == ('BEST_RELOAD_FAILED' if fault == 'reload' else
                                         'TEST_ACTIVATE_FAILED')
            assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 21
            assert counts['completed_optimizer_updates'] == 12
