"""Artificial lifecycle exercises. No real cipher, labels, optimizer or device."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.routed_lstm import cli, config, data, score, training
from cipher_lab_plugins.direct_block.split8.data import Key as SimonKey
from cipher_lab_plugins.direct_block.split8.data import Words as SimonWords

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_LAB = Path(__file__).resolve().parents[1]
_PLUGIN = 'cipher_lab_plugins.direct_block.routed_lstm.cli'
_CONFIG = _LAB / 'configs/direct-block-routed-lstm.json'


def test_stdlib_check(tmp_path: Path) -> None:
    script = '''
import runpy, sys
from importlib.abc import MetaPathFinder
class BlockScience(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in ('torch', 'numpy')
                or fullname.startswith('cipher_lab.ciphers')
                or fullname.endswith(('.data', '.engine', '.geometry', '.model', '.training'))):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
runpy.run_module('cipher_lab.cli', run_name='__main__')
'''
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, 'check', '--plugin', _PLUGIN,
         '--config', str(_CONFIG)], cwd=tmp_path, check=True, capture_output=True, text=True,
        env={**os.environ, 'PYTHONPATH': os.pathsep.join(str(_LAB / name)
                                                        for name in ('src', 'plugins', 'tests'))},
    )
    assert list(tmp_path.iterdir()) == []
    recipe = json.loads(result.stdout)['recipe']
    assert recipe == json.loads(_CONFIG.read_bytes()) == config.recipe()
    assert recipe['slots'] == [f'{cipher}-{arm}' for cipher in ('present', 'simon')
                               for arm in ('baseline', 'routed', 'scrambled')]
    assert recipe['count_caps'] == dict(real_blocks=1179680, null_words=0,
                                        optimizer_updates=1258800, forward_rows=314966016)
    assert recipe['wall_seconds'] == 28800 and recipe['train_rows'] % recipe['batch_size'] == 38
    assert recipe['optimizer'] == dict(name='RMSprop', lr=.001, alpha=.9, eps=1e-7,
                                        momentum=0., centered=False, weight_decay=0., foreach=False)
    tampered = tmp_path / 'changed.json'
    tampered.write_text(json.dumps({**recipe, 'epochs': 1}), encoding='utf-8')
    assert cli.main(['check', '--config', str(tampered)]) == 2


def test_source_closure() -> None:
    identity = cli.source_identity()
    for rel in ('cipher_lab/ciphers/simon32.py',
                'cipher_lab_plugins/direct_block/split8/kat.py',
                'cipher_lab_plugins/direct_block/split8/data.py',
                'cipher_lab_plugins/direct_block/present_kimura/data.py',
                'cipher_lab_plugins/direct_block/present_r3_matched/runtime.py',
                *(f'cipher_lab_plugins/direct_block/routed_lstm/{name}.py' for name in
                  ('__init__', 'cli', 'config', 'data', 'training', 'model', 'geometry',
                   'report', 'score'))):
        assert identity[rel] == sha256((_LAB / ('src' if rel.startswith('cipher_lab/') else
                                               'plugins') / rel).read_bytes()).hexdigest()


def _clocks() -> Clocks:
    wall = iter(i / 10000 for i in range(100000))
    return Clocks(wall=lambda: next(wall), cpu=lambda: 0.,
                  utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))


def _policy() -> Policy:
    return Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, '2030-01-01T01:00:00Z',
                  rss_stop_bytes=config.RSS_BYTES, output_bytes=2**20, **config.counts(2))


class _Engine:
    def __init__(self, slot: str, events: list[tuple[Any, ...]], fault: str) -> None:
        self.slot, self.events, self.fault = slot, events, fault
        self.restored = False

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        self.events.append(('train', self.slot, inputs.tolist()))
        return lambda labels: float(len(labels))

    def update(self) -> None:
        if self.slot == 'simon-routed' and self.fault == 'stop':
            raise Stopped('WALL_LIMIT')

    def dump(self) -> bytes:
        return self.slot.encode()

    def restore(self, raw: bytes) -> None:
        self.events.append(('reload', self.slot))
        assert raw == self.slot.encode()
        if self.slot == 'simon-scrambled' and self.fault == 'reload':
            raise ValueError('fake reload failure')
        self.restored = True

    def predict(self, inputs: Floats) -> Floats:
        assert self.restored
        self.events.append(('test', self.slot, len(inputs)))
        if self.slot == 'simon-scrambled' and self.fault == 'forward':
            raise ValueError('fake TEST failure')
        return np.zeros_like(inputs)


@pytest.mark.parametrize(('fault', 'code', 'status', 'phase', 'active_slot'), [
    ('', 0, 'SUCCEEDED', 'COMPLETE', None),
    ('stop', 3, 'STOPPED', 'TRAIN', 'simon-routed'),
    ('reload', 4, 'FAILED', 'BEST_RELOAD', 'simon-scrambled'),
    ('forward', 4, 'FAILED', 'TEST_FORWARD', 'simon-scrambled'),
    ('read', 4, 'FAILED', None, None),
])
def test_saved_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, code: int,
                     status: str, phase: str | None, active_slot: str | None) -> None:
    monkeypatch.setattr(config, 'TRAIN_ROWS', 5)
    monkeypatch.setattr(config, 'TEST_ROWS', 3)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(cli, '_device', lambda: {'fake_device': True})
    monkeypatch.setattr(cli, 'source_identity', lambda: {'fake/module.py': '0' * 64})
    from cipher_lab_plugins.direct_block.cube_compare import resources

    monkeypatch.setattr(resources, 'working_set_bytes', lambda: 1)
    events: list[tuple[Any, ...]] = []
    rendered: list[dict[str, object]] = []
    panels_used: dict[str, list[str]] = {}

    def gate(cipher: str, meter: Meter) -> None:
        events.append(('gate', cipher))
        meter.reserve('real_blocks', 16)
        meter.complete('real_blocks', 16)

    def stage(cipher: str, meter: Meter) -> Callable[[str], data.Panel]:
        assert events[-1] == ('gate', cipher) and cipher not in panels_used
        events.append(('stage', cipher))
        panels_used[cipher] = []

        def label(split: str) -> data.Panel:
            panels_used[cipher].append(split)
            if split == 'test':
                assert [event[1] for event in events if event[0] == 'reload'
                        and event[1].startswith(cipher)] == [f'{cipher}-{a}' for a in config.ARMS]
            events.append(('label', cipher, split))
            n = config.TRAIN_ROWS if split == 'train' else config.TEST_ROWS
            meter.reserve('real_blocks', n)
            meter.complete('real_blocks', n)
            dtype = np.uint64 if cipher == 'present' else np.uint32
            from cipher_lab_plugins.direct_block.present64_frontier.data import Panel as Present

            rows = np.arange(n, dtype=dtype) + (0 if split == 'train' else 20)
            if cipher == 'present':
                return Present(rows.astype(np.uint64), np.zeros((n, 64), np.uint8))
            return data.SimonPanel(rows.astype(np.uint32), np.zeros((n, 32), np.uint8))

        return label

    def make(cipher: str, name: str, arm: dict[str, object]) -> _Engine:
        slot = f'{cipher}-{name}'
        arm.update(parameters=7, wiring_sha=None if name == 'baseline' else 'f' * 64)
        events.append(('model', slot))
        return _Engine(slot, events, fault)

    def measure(cipher: str, train: Labels, logits: dict[str, Floats], test: Labels) -> object:
        assert tuple(logits) == config.ARMS
        width = config.WIDTHS[cipher]
        assert train.shape == (5, width) and test.shape == (3, width)
        assert all(z.dtype == np.float32 and z.shape == test.shape for z in logits.values())
        return score.measure(cipher, train, logits, test)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(meter, store, summary, gate=gate, stage=stage, make=make, measure=measure)

    render_files = cli._report

    def render(saved: dict[str, object]) -> dict[str, bytes]:
        rendered.append(saved)
        return render_files(saved)

    if fault == 'read':
        # A real owner SHA failure seals the store before the CLI can finalize it.
        from cipher_lab import artifacts

        read = artifacts.read_binary

        def bad_read(root: Path, run_id: str, ref: str, sha: str, size: int) -> bytes:
            target_sha = '0' * 64 if ref.startswith('model/simon-') else sha
            return read(root, run_id, ref, target_sha, size)

        monkeypatch.setattr(artifacts, 'read_binary', bad_read)

    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, '_report', render)
    assert cli._run(tmp_path, 'fake-cycle', config.recipe(), _policy(), _clocks()) == code
    saved: Any = read_saved(tmp_path, 'fake-cycle')
    assert saved['status'] == status
    assert saved['summary'].get('phase') == phase
    assert saved['summary'].get('active_slot') == active_slot
    cells = saved['summary']['cells']
    assert set(cells) == ({'present', 'simon'} if not fault else {'present'})
    assert len(rendered) == 1 and rendered[0] == saved
    report_dir = tmp_path / 'result/fake-cycle'
    report_names = {file.name for file in report_dir.iterdir()}
    assert report_names == {'report.md', 'index.html', 'source.json'}
    report_md = (report_dir / 'report.md').read_text(encoding='utf-8')
    report_html = (report_dir / 'index.html').read_text(encoding='utf-8')
    assert '(method.svg)' in report_md and '(results.svg)' in report_md
    assert report_html.count('<svg ') == 2
    assert 'PRESENT-80 三轮 · TEST 未测' not in report_html
    assert ('SIMON32/64 四轮 · TEST 未测' in report_html) is bool(fault)
    source = json.loads((report_dir / 'source.json').read_bytes())
    assert source['run_sha256'] == saved['run_sha256']
    assert panels_used['present'] == ['train', 'test']
    assert panels_used['simon'] == (['train', 'test'] if fault in ('', 'forward') else ['train'])
    seen_models = [e[1] for e in events if e[0] == 'model']
    assert seen_models == list(config.SLOTS[:5] if fault == 'stop' else config.SLOTS)
    for cipher, cell in cells.items():
        assert set(cell['panel_hashes']) == {'train', 'test'}
        assert cell['test']['baseline']['rows'] == 3
        for name in config.ARMS:
            entry = cell['arms'][name]
            slot = entry['slot']
            assert slot == f'{cipher}-{name}' and entry['best_reloaded'] is True
            assert entry['epochs_completed'] == 2 and entry['parameters'] == 7
            assert entry['prepared_wall_seconds'] > 0
            assert entry['selected']['ref'] == f'model/{slot}.pt'
            assert entry['selected']['sha256'] == sha256(slot.encode()).hexdigest()
            assert (entry['selected']['epoch'], entry['selected']['step']) == (2, 6)
            assert [p['train_bce'] for p in entry['train']] == [1.8, 1.8]
            assert entry['prepared_counts']['completed_forward_rows'] == 10
        batches = [[e[2] for e in events if e[:2] == ('train', f'{cipher}-{arm}')]
                   for arm in config.ARMS]
        assert batches[0] == batches[1] == batches[2]
        assert list(map(len, batches[0])) == [2, 2, 1, 2, 2, 1]
    if not fault:
        for kind, count in config.counts(2).items():
            assert saved['counts'][f'completed_{kind}'] == count
            assert saved['counts'][f'attempted_{kind}'] == count
    if fault == 'stop':
        assert saved['counts']['attempted_optimizer_updates'] == 25
        assert saved['counts']['completed_optimizer_updates'] == 24
        progress = saved['summary']['fit_progress']
        assert progress['attempted'] == 5 and progress['completed'] == 4
        assert set(progress['arms']) == {'simon-baseline', 'simon-routed'}


def test_stage_refuses_before_public_gate() -> None:
    meter = Meter(_policy(), _clocks(), lambda: 1)
    for cipher in config.CIPHERS:
        with pytest.raises(ValueError, match='public gate required'):
            data.stage(cipher, meter)
    assert meter.snapshot()['attempted_real_blocks'] == 0


def test_simon_panel_and_kat_use_only_metered_fixture_calls() -> None:
    points = np.array([0x80000001, 0x12345678, 0x456789ab], dtype=np.uint32)
    trace: list[tuple[Any, ...]] = []
    meter = Meter(_policy(), _clocks(), lambda: 1)

    def scalar(point: int, key: SimonKey, rounds: int) -> int:
        trace.append(('scalar', point, key, rounds))
        return 0xc69be9bb if rounds == 32 else point ^ 0xFFFF0000

    def encrypt(rows: SimonWords, key: SimonKey, rounds: int) -> SimonWords:
        trace.append(('batch', rows.tolist(), key, rounds))
        if rounds == 32:
            return np.full(len(rows), 0xc69be9bb, np.uint32)
        return rows ^ np.uint32(0xFFFF0000)

    data.simon_gate(meter, scalar, encrypt)
    assert len(trace) == 16 and meter.snapshot()['completed_real_blocks'] == 16
    trace.clear()
    panels = data.make_simon_panels(meter, train_rows=2, test_rows=1,
                                   sample=lambda n, m: points, draw=lambda bits: 0x1234,
                                   encrypt=encrypt)
    points[0] = 0
    assert not trace
    train = panels('train')
    assert trace == [('batch', [0x80000001, 0x12345678], (0x1234, 0, 0, 0), 4)]
    x, y = train.batch(np.array([0], np.intp))
    assert x.dtype == np.float32 and x[0, [0, 31]].tolist() == [1., 1.]
    assert y[0, [0, 1, 15, 16, 31]].tolist() == [0, 1, 1, 0, 1]
    assert not train.labels.flags.writeable
    assert len(panels('test')) == 1
    with pytest.raises(ValueError):
        panels('test')
    assert meter.snapshot()['completed_real_blocks'] == 19
