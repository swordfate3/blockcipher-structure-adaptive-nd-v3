"""Run the frozen four-arm schedule against invented panels and trace-only engines."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare import checkpoint
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r45_transfer import (
    cli,
    config,
    model,
    runtime,
    training,
)
from cipher_lab_plugins.direct_block.present_r45_transfer.data import Panel
from cipher_lab_plugins.direct_block.present_r45_transfer.score import measure as score_measure
from cipher_lab_plugins.direct_block.routed_lstm import model as old_model
from test_present_r3_residual_observe import _ToyOptimizer
from torch import Tensor, nn

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_ROOT = Path(__file__).resolve().parents[1]
_PLUGIN = 'cipher_lab_plugins.direct_block.present_r45_transfer.cli'
_CONFIG = _ROOT / 'configs/direct-block-present80-r45-transfer.json'
_SLOTS = ('r4-warm', 'r4-cold', 'r5-warm', 'r5-cold')


def test_stdlib_check(tmp_path: Path) -> None:
    code = '''
import sys
from cipher_lab.cli import main
class BlockScience:
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
raise SystemExit(main())
'''
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_ROOT / name)
                                                    for name in ('src', 'plugins', 'tests'))}
    result = subprocess.run([sys.executable, '-c', code, '--plugin', _PLUGIN,
                             'check', '--config', str(_CONFIG)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, check=True)
    recipe = json.loads(result.stdout)['recipe']
    assert recipe['slots'] == list(_SLOTS)
    assert recipe['count_caps'] == {'real_blocks': 1_179_664, 'null_words': 0,
                                    'optimizer_updates': 839_200, 'forward_rows': 209_977_344}
    assert recipe['train_presentations_cap'] == 209_715_200
    assert recipe['order_seed'] == 20261201
    assert recipe['train_rows'] % recipe['batch_size'] == 38
    assert recipe['dev_selections'] == recipe['retry_count'] == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('fault', [
    None, 'source', 'update', 'reload', 'activate', 'score', 'score-stop',
])
def test_owned_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                     fault: str | None) -> None:
    for name, value in dict(TRAIN_ROWS=5, TEST_ROWS=3, EPOCHS=2, BATCH_SIZE=2).items():
        monkeypatch.setattr(config, name, value)
    caps = dict(real_blocks=config.KAT_BLOCKS + 16, null_words=0,
                optimizer_updates=24, forward_rows=52)
    policy = Policy(2, 600, 600, '2030-01-02T00:00:00Z', rss_stop_bytes=2**30,
                    output_bytes=2**20, **caps)
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    trace: list[tuple[object, ...]] = []
    batches: dict[str, list[bytes]] = {slot: [] for slot in _SLOTS}
    reports: list[dict[str, object]] = []
    scores: dict[str, object] = {}
    panels = {(depth, split): Panel(np.arange(start, start + rows, dtype=np.uint64),
                                   np.full((rows, 64), depth - 4, dtype=np.uint8))
              for depth in (4, 5) for split, start, rows in (('train', 1, 5), ('test', 20, 3))}
    prefix = {'artificial': object()}

    class FakeEngine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.active = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            batches[self.slot].append(inputs.tobytes())

            def backward(labels: Labels) -> float:
                assert (labels == int(self.slot[1]) - 4).all()
                return .5

            return backward

        def update(self) -> None:
            if fault == 'update' and self.slot == 'r5-cold':
                raise ValueError('artificial update failure')

        def predict(self, inputs: Floats) -> Floats:
            assert self.active
            return np.full(inputs.shape, _SLOTS.index(self.slot) + 1, np.float32)

        def dump(self) -> bytes:
            trace.append(('save', self.slot))
            return self.slot.encode('ascii')

        def restore(self, raw: bytes) -> None:
            assert raw == self.slot.encode('ascii')
            trace.append(('reload', self.slot))
            if fault == 'reload' and self.slot == 'r5-cold':
                raise ValueError('artificial reload failure')

        def activate(self) -> None:
            trace.append(('activate', self.slot))
            if fault == 'activate' and self.slot == 'r4-cold':
                raise ValueError('artificial activation failure')
            self.active = True

    def source() -> dict[str, object]:
        trace.append(('source',))
        if fault == 'source':
            raise ValueError('artificial source failure')
        return prefix

    def make(slot: str, warm: Mapping[str, object] | None, arm: dict[str, object]) -> FakeEngine:
        trace.append(('make', slot))
        assert warm is (prefix if slot.endswith('warm') else None)
        assert arm['rounds'] == int(slot[1])
        assert ('warm_source_sha256' in arm) == slot.endswith('warm')
        return FakeEngine(slot)

    def gate(meter: Meter) -> None:
        trace.append(('kat',))
        meter.reserve('real_blocks', config.KAT_BLOCKS)
        meter.complete('real_blocks', config.KAT_BLOCKS)

    def make_panels(meter: Meter) -> Callable[[int, str], Panel]:
        trace.append(('open',))

        def label(depth: int, split: str) -> Panel:
            trace.append((split, depth))
            panel = panels[depth, split]
            meter.reserve('real_blocks', len(panel))
            meter.complete('real_blocks', len(panel))
            return panel

        return label

    def measure(train: Labels, logits: Mapping[str, Floats], test: Labels) -> dict[str, object]:
        depth = int(train[0, 0]) + 4
        trace.append(('measure', depth))
        assert np.array_equal(train, panels[depth, 'train'].labels)
        assert np.array_equal(test, panels[depth, 'test'].labels)
        assert tuple(logits) == tuple(slot for slot in _SLOTS if int(slot[1]) == depth)
        for slot, value in logits.items():
            assert value.dtype == np.float32 and not value.flags.writeable
            assert value.shape == (3, 64) and (value == _SLOTS.index(slot) + 1).all()
        if depth == 5:
            if fault == 'score':
                raise ValueError('artificial score failure')
            if fault == 'score-stop':
                raise Stopped('WALL_LIMIT')
        result = score_measure(train, logits, test)
        scores[str(depth)] = result
        return result

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(meter, store, summary, gate=gate, load_prefix=source,
                     make_panels=make_panels, make=make, measure=measure)
        summary['uncommitted'] = True

    render = cli._report

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        assert saved == read_saved(tmp_path, config.RUN_ID)
        summary = saved['summary']
        assert isinstance(summary, dict) and 'uncommitted' not in summary
        reports.append(saved)
        return render(saved)

    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, '_report', report)
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'artificial'})
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', lambda: {'fixture/owned.py': 'b' * 64})
    code = cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, clocks)
    saved = read_saved(tmp_path, config.RUN_ID)
    assert reports == [saved]
    summary = saved['summary']
    counts = saved['counts']
    assert isinstance(summary, dict) and isinstance(counts, dict)
    work = summary['work']
    assert summary['retry_count'] == work['dev_selections'] == 0

    if fault is None:
        assert code == 0 and saved['status'] == 'SUCCEEDED'
        assert trace == [
            ('source',), ('kat',), ('open',),
            ('train', 4), ('make', 'r4-warm'), ('save', 'r4-warm'),
            ('make', 'r4-cold'), ('save', 'r4-cold'),
            ('train', 5), ('make', 'r5-warm'), ('save', 'r5-warm'),
            ('make', 'r5-cold'), ('save', 'r5-cold'),
            *(('reload', slot) for slot in _SLOTS),
            ('activate', 'r4-warm'), ('activate', 'r4-cold'), ('test', 4), ('measure', 4),
            ('activate', 'r5-warm'), ('activate', 'r5-cold'), ('test', 5), ('measure', 5),
        ]
        assert all(batches[slot] == batches[_SLOTS[0]] for slot in _SLOTS)
        assert tuple(len(batch) // 256 for batch in batches[_SLOTS[0]]) == (2, 2, 1, 2, 2, 1)
        assert list(summary['test']) == ['4', '5']
        for depth in (4, 5):
            panel = panels[depth, 'test']
            ids = summary['panel_identities'][str(depth)]
            assert ids['test_label_sha256'] == sha256(panel.labels.data).hexdigest()
            assert ids['test_panel_sha256'] == panel.digest()
            assert ids['test_plaintext_sha256'] == summary['test_plaintext_sha256']
            result = summary['test'][str(depth)]
            assert len(result[f'r{depth}-warm']['per_bit_correct']) == 64
            assert len(result[f'r{depth}-cold']['groups']) == 4
            assert result[f'r{depth}-warm']['correct_blocks'] == (3 if depth == 5 else 0)
            assert result['constant']['majority'] == [depth - 4] * 64
            assert len(result['constant']['jeffreys_frequency']) == 64
            assert result['paired']['warm-cold']['overall']['difference'] == 0.
        html = (tmp_path / 'result' / config.RUN_ID / 'index.html').read_text(encoding='utf-8')
        assert 'r4-results' in html and 'r5-results' in html
        for slot in _SLOTS:
            arm = summary['arms'][slot]
            assert arm['fit_completed'] and arm['best_reloaded']
            assert arm['selected']['epoch'] == 2
            assert arm['selected']['sha256'] == sha256(slot.encode('ascii')).hexdigest()
            assert [point['train_bce'] for point in arm['train']] == [.5, .5]
        assert work['attempted_fits'] == work['completed_fits'] == 4
        assert work['attempted_train_presentations'] == work['completed_train_presentations'] == 40
        for kind, count in caps.items():
            assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == count
    else:
        expected = (3, 'STOPPED') if fault == 'score-stop' else (4, 'FAILED')
        assert (code, saved['status']) == expected
        if fault in ('score', 'score-stop'):
            assert summary['reason'] == ('WALL_LIMIT' if fault == 'score-stop' else
                                         'TEST_SCORE_FAILED')
            assert trace[-1] == ('measure', 5)
            assert summary.get('test') == {'4': scores['4']}
            html = (tmp_path / 'result' / config.RUN_ID / 'index.html').read_text(encoding='utf-8')
            assert 'r4-results' in html and 'r5-results' not in html
            assert 'R5 TEST 未提交' in html
        else:
            assert 'test' not in summary
            assert not any(event[0] in ('test', 'measure') for event in trace)
        if fault == 'source':
            assert trace == [('source',)]
            assert work['attempted_fits'] == work['completed_fits'] == 0
        if fault == 'update':
            assert work['attempted_fits'] == 4 and work['completed_fits'] == 3
            completed = counts['completed_optimizer_updates']
            assert counts['attempted_optimizer_updates'] == completed + 1


def test_source_location_is_windows_archive_path() -> None:
    suffix = str(config.WARM_SOURCE_REF)
    accepted = runtime._source_location(f'G:/lxy/archived/{suffix}')
    assert accepted.as_posix() == f'G:/lxy/archived/{suffix}'
    for invalid in ('', suffix, f'G:/elsewhere/{suffix}', f'D:/lxy/{suffix}',
                    f'G:/lxy/../lxy/{suffix}', f'G:/lxy/{suffix}.bak'):
        with pytest.raises(ValueError):
            runtime._source_location(invalid)


def test_pinned_legacy_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Old(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
            self.head = nn.Linear(width, width)

    loaded = Old(2)

    def build(cipher: str, arm: str, seed: int, *, residual: bool) -> nn.Module:
        assert (cipher, arm, seed, residual) == ('present', 'routed', 73, True)
        return loaded

    monkeypatch.setattr(old_model, 'build', build)
    identity = 'direct-block-present80-r3-residual-stability-v1/k01-s73-residual'
    archive = checkpoint.dump(Old(2), identity=identity)
    path = tmp_path / 'artificial.pt'
    path.write_bytes(archive)
    monkeypatch.setattr(config, 'WARM_SOURCE_SHA256', sha256(archive).hexdigest())
    prefix = runtime._restore_prefix(runtime._read_source(path))
    assert len(prefix) == 6
    for name, tensor in prefix.items():
        actual = loaded.state_dict()[name]
        assert name.startswith('blocks.') and torch.equal(tensor, actual)
        assert tensor.data_ptr() != actual.data_ptr()
    path.write_bytes(archive + b'X')
    with pytest.raises(ValueError, match='SHA-256'):
        runtime._read_source(path)
    with pytest.raises(ValueError, match='identity'):
        runtime._restore_prefix(checkpoint.dump(Old(2), identity='another-experiment'))
    with pytest.raises(ValueError, match='tensor'):
        runtime._restore_prefix(checkpoint.dump(Old(3), identity=identity))


def test_weight_binding_and_fresh_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    class ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.eye(64))
            self.head = nn.Parameter(torch.ones(64))

        def forward(self, inputs: Tensor) -> Tensor:
            return inputs @ self.weight + self.head

    class CheckpointOptimizer(_ToyOptimizer):
        def __init__(self, params: Iterable[nn.Parameter]) -> None:
            super().__init__(params)
            self.state: dict[nn.Parameter, dict[str, Tensor]] = {}

    builders: list[tuple[int, int, Mapping[str, Tensor] | None]] = []
    optimizers: list[CheckpointOptimizer] = []

    def build(rounds: int, seed: int, *, prefix: Mapping[str, Tensor] | None) -> nn.Module:
        builders.append((rounds, seed, prefix))
        return ToyModel()

    def fake_rmsprop(params: Iterable[nn.Parameter], **options: object) -> CheckpointOptimizer:
        assert options == config.optimizer_options()
        optimizer = CheckpointOptimizer(params)
        optimizers.append(optimizer)
        return optimizer

    monkeypatch.setattr(config, 'PARAMETERS', {4: 4160, 5: 4160})
    monkeypatch.setattr(model, 'build', build)
    monkeypatch.setattr(torch.optim, 'RMSprop', fake_rmsprop)
    make = runtime.engine_factory(torch.device('cpu'))
    prefix = {'artificial': torch.zeros(1)}
    arms: dict[str, dict[str, object]] = {slot: {} for slot in _SLOTS}
    engines = {slot: make(slot, prefix if slot.endswith('warm') else None, arms[slot])
               for slot in _SLOTS}
    assert builders == [(4, 73, prefix), (4, 73, None), (5, 73, prefix), (5, 73, None)]
    assert len({id(optimizer) for optimizer in optimizers}) == 4
    assert len({param.data_ptr() for optimizer in optimizers for param in optimizer.params}) == 8
    assert all(not optimizer.state for optimizer in optimizers)
    for slot in _SLOTS:
        identity = f'{config.METHOD}/{slot}'
        if slot.endswith('warm'):
            identity += f'/{config.WARM_SOURCE_SHA256}'
        assert arms[slot]['checkpoint_identity'] == identity

    warm4 = engines['r4-warm']
    with pytest.raises(ValueError, match='restored'):
        warm4.activate()
    snapshot = warm4.dump()
    for slot in _SLOTS[1:]:
        with pytest.raises(ValueError, match='identity'):
            engines[slot].restore(snapshot)
    optimizer = optimizers[0]
    weight, head = optimizer.params
    optimizer.state[weight] = {'artificial': torch.ones(1)}
    with torch.no_grad():
        weight.zero_()
        head.zero_()
    warm4.restore(snapshot)
    assert not optimizer.state
    batch = np.ones((1, 64), dtype=np.float32)
    with pytest.raises(ValueError, match='activated'):
        warm4.predict(batch)
    warm4.activate()
    np.testing.assert_array_equal(warm4.predict(batch), np.full_like(batch, 2))


def test_source_inventory_includes_transfer_and_legacy_binding() -> None:
    source = cli.source_identity()
    package_path = 'cipher_lab_plugins/direct_block/present_r45_transfer'
    for module in ('__init__', 'cli', 'config', 'data', 'model', 'runtime', 'training', 'score',
                   'report'):
        name = f'{package_path}/{module}.py'
        assert source[name] == sha256((_ROOT / 'plugins' / name).read_bytes()).hexdigest()
    for name in ('cipher_lab_plugins/direct_block/present_r3_residual_stability/config.py',
                 'cipher_lab_plugins/direct_block/routed_lstm/model.py',
                 'cipher_lab_plugins/direct_block/cube_compare/checkpoint.py'):
        assert source[name] == sha256((_ROOT / 'plugins' / name).read_bytes()).hexdigest()
