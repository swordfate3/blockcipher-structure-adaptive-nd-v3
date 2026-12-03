"""Owned per-key lifecycle with invented panels, forwards and checkpoint bytes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r3_per_key import config
from cipher_lab_plugins.direct_block.present_r45_transfer.data import Panel

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = 'cipher_lab_plugins.direct_block.present_r3_per_key'
_CONFIG = _ROOT / 'configs/direct-block-present80-r3-per-key.json'


def test_fixed_budget() -> None:
    from cipher_lab_plugins.direct_block.present_r3_multikey import config as mixed

    assert config.METHOD == 'direct-block-present80-r3-per-key-v1'
    assert config.RUN_ID == 'innovation2-present80-r3-per-key-20261203'
    assert config.SLOTS == ('r3-k01', 'r3-k02')
    assert (config.ROUNDS, config.WIDTH) == (3, 64)
    assert (config.TRAIN_ROWS, config.TEST_ROWS) == (524_288, 65_536)
    assert (config.EPOCHS, config.BATCH_SIZE) == (100, 250)
    assert (config.INIT_SEED, config.ORDER_SEED) == (73, 20261201)
    assert divmod(config.TRAIN_ROWS, config.BATCH_SIZE) == (2097, 38)
    assert config.CAPS == {'real_blocks': 1_179_664, 'null_words': 0,
                           'optimizer_updates': 419_600, 'forward_rows': 104_988_672}
    recipe = config.recipe()
    assert recipe['fits'] == 2 and recipe['updates_per_fit'] == 209_800
    assert recipe['wall_seconds'] == 10_800 and recipe['train_presentations_cap'] == 104_857_600
    assert recipe['kat_real_blocks'] == 16
    assert recipe['dev_selections'] == recipe['retry_count'] == 0
    fields = ('gpu_device', 'gpu_uuid', 'physical_gpu_index', 'gpu_free_bytes_min', 'cpu_seconds',
              'rss_bytes', 'output_bytes', 'checkpoint_bytes', 'optimizer',
              'cublas_workspace_config')
    mixed_recipe = mixed.recipe()
    for field in fields:
        assert recipe[field] == mixed_recipe[field]
    assert config.GPU_PHYSICAL_INDEX == 1
    arms = {slot: {'fit_attempted': True, 'fit_completed': True} for slot in config.SLOTS}
    counts = {'attempted_forward_rows': 104_988_672, 'completed_forward_rows': 104_988_672}
    assert config.work_summary(counts, arms) == {
        'attempted_fits': 2, 'completed_fits': 2, 'dev_selections': 0,
        'attempted_train_presentations': 104_857_600, 'completed_train_presentations': 104_857_600,
        'attempted_test_forward_rows': 131_072, 'completed_test_forward_rows': 131_072,
    }


def test_stdlib_check(tmp_path: Path) -> None:
    script = '''
import sys
from cipher_lab.cli import main
class BlockScience:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch', 'matplotlib', 'scipy', 'pynvml'}:
            raise AssertionError(fullname)
        if fullname.startswith('cipher_lab_plugins.direct_block.present_r3_per_key.') and (
            fullname.rsplit('.', 1)[-1] not in {'cli', 'config'}
        ):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
raise SystemExit(main())
'''
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_ROOT / name)
                                                    for name in ('src', 'plugins', 'tests'))}
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, '--plugin', f'{_PACKAGE}.cli',
         'check', '--config', str(_CONFIG)], cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert json.loads(result.stdout) == {'status': 'VALID', 'recipe': config.recipe()}
    assert not list(tmp_path.iterdir())


def test_source_closure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.direct_block.present_r3_multikey import cli as mixed
    from cipher_lab_plugins.direct_block.present_r3_per_key import cli

    prefix = _PACKAGE.replace('.', '/')
    folder = tmp_path / prefix
    folder.mkdir(parents=True)
    monkeypatch.setattr(cli, '__file__', str(folder / 'cli.py'))
    new = {}
    for module in ('__init__', 'cli', 'config', 'training', 'data', 'score', 'report'):
        content = f'# fake {module}\n'.encode()
        name = f'{module}.py'
        (folder / name).write_bytes(content)
        new[f'{prefix}/{name}'] = sha256(content).hexdigest()
    assert cli.source_identity() == {**mixed.source_identity(), **new}
    (folder / 'data.py').unlink()
    with pytest.raises(ArtifactError, match='SOURCE_UNAVAILABLE'):
        cli.source_identity()


@pytest.mark.parametrize('fault', [None, 'reload-first', 'reload-second', 'test-second',
                                   'labels-second', 'write-second', 'shared-engine'])
def test_owned_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None) -> None:
    import torch
    from cipher_lab_plugins.direct_block.present64_frontier import data as frontier
    from cipher_lab_plugins.direct_block.present_r3_key_control import runtime as native
    from cipher_lab_plugins.direct_block.present_r3_per_key import cli, data, report, score
    from cipher_lab_plugins.direct_block.present_r45_transfer import runtime as r45
    from cipher_lab_plugins.direct_block.routed_lstm import model

    from cipher_lab.ciphers import present_prefix

    monkeypatch.setattr(config, 'TRAIN_ROWS', 5)
    monkeypatch.setattr(config, 'TEST_ROWS', 3)
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    first, second = config.SLOTS
    policy = Policy(2, 600, 600, '2030-01-02T00:00:00Z', rss_stop_bytes=2**30,
                    output_bytes=2**20, real_blocks=32, forward_rows=26, optimizer_updates=12,
                    null_words=0)
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    points = {'train': np.arange(1, 6, dtype=np.uint64),
              'test': np.array([0, 1 << 63, 2**64 - 1], dtype=np.uint64)}
    panels = {(slot, split): Panel(words, np.full((len(words), 64), i, dtype=np.uint8))
              for i, slot in enumerate(config.SLOTS) for split, words in points.items()}
    audit = {'key_batch_sha256': 'a' * 64}
    trace: list[tuple[str, str]] = []
    admission: list[dict[str, object]] = []
    reports: list[dict[str, object]] = []
    source = {'fixture/owned.py': 'b' * 64}
    model_path = tmp_path / 'models' / config.RUN_ID
    fit_order: dict[str, list[Floats]] = {slot: [] for slot in config.SLOTS}
    logit_values = {first: 2., second: 0.}
    measure_scores, aggregate_scores = score.measure, score.aggregate
    render = report.report_files
    metrics: dict[str, object] = {}

    def saved_summary() -> dict[str, object]:
        return cast(dict[str, object], read_saved(tmp_path, config.RUN_ID)['summary'])

    def scored_test(*slots: str) -> dict[str, object]:
        return {'keys': {slot: metrics[slot] for slot in slots},
                'activated': dict.fromkeys(slots, True)}

    write_snapshot = RunStore.write_snapshot

    def snapshot(store: RunStore, value: Mapping[str, object]) -> None:
        write_snapshot(store, value)
        summary = saved_summary()
        if summary['phase'] == 'TEST_ADMITTED':
            admission.append(summary)

    atomic = RunStore._atomic

    def write_file(store: RunStore, path: Path, content: bytes) -> None:
        if fault == 'write-second' and path.name == 'run.json':
            candidate = json.loads(content)
            summary = candidate['summary']
            if (candidate['status'] == 'RUNNING' and summary.get('phase') == 'TEST_LABELS'
                    and summary.get('active_slot') == second):
                raise OSError('artificial snapshot storage failure')
        atomic(store, path, content)

    class FakeEngine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.restored = False
            self.active = False
            self.updates = 0
            self.forwards = 0

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            assert inputs.dtype == np.float32 and inputs.shape == (len(inputs), 64)
            fit_order[self.slot].append(inputs.copy())

            def backward(labels: Labels) -> float:
                assert labels.shape == inputs.shape and (labels == (self.slot == second)).all()
                return 0.5

            return backward

        def update(self) -> None:
            assert not self.restored
            self.updates += 1

        def dump(self) -> bytes:
            trace.append(('save', self.slot))
            assert self.updates == 6
            damaged = (fault, self.slot) in (('reload-first', first), ('reload-second', second))
            return b'invalid' if damaged else self.slot.encode()

        def restore(self, raw: bytes) -> None:
            trace.append(('reload', self.slot))
            assert raw == (model_path / f'{self.slot}.pt').read_bytes()
            assert not admission
            if raw != self.slot.encode():
                raise ValueError('invalid artificial checkpoint')
            self.restored = True

        def activate(self) -> None:
            trace.append(('activate', self.slot))
            assert all(engine.restored for engine in engines.values())
            assert not self.active
            if self.slot == second:
                assert saved_summary()['test'] == scored_test(first)
            self.active = True

        def predict(self, inputs: Floats) -> Floats:
            trace.append(('forward', self.slot))
            assert len(admission) == 1 and self.active
            if self.slot == first:
                assert not engines[second].active
            at = self.forwards
            self.forwards += len(inputs)
            expected = frontier._binary(points['test'][at:self.forwards])
            np.testing.assert_array_equal(inputs, expected)
            if fault == 'test-second' and self.slot == second and at == 2:
                raise ValueError('artificial second TEST forward failure')
            return np.full_like(inputs, logit_values[self.slot])

    engines: dict[str, FakeEngine] = {}

    class FakePanels:
        def __init__(self, meter: Meter) -> None:
            self.meter = meter
            self.audit = audit

        def panel(self, slot: str, split: str) -> Panel:
            trace.append((split, slot))
            result = panels[slot, split]
            if split == 'test':
                assert len(admission) == 1 and engines[slot].active
                saved_arms = cast(dict[str, dict[str, object]], admission[0]['arms'])
                assert all(arm['best_reloaded'] is True for arm in saved_arms.values())
                assert saved_arms[first]['test_activated'] is True
                assert saved_arms[second]['test_activated'] is False
                if slot == second:
                    assert saved_summary()['test'] == scored_test(first)
                if slot == second and fault == 'labels-second':
                    return result  # Deliberately omit the required label charge.
            self.meter.reserve('real_blocks', len(result))
            self.meter.complete('real_blocks', len(result))
            return result

    def gate(meter: Meter) -> None:
        trace.append(('kat', ''))
        meter.reserve('real_blocks', 16)
        meter.complete('real_blocks', 16)

    def measure(train: Labels, logits: Floats, test: Labels) -> dict[str, object]:
        slot = first if (logits == 2).all() else second
        trace.append(('measure', slot))
        assert logits.shape == (3, 64) and logits.dtype == np.float32
        assert not logits.flags.writeable and (logits == logit_values[slot]).all()
        np.testing.assert_array_equal(train, panels[slot, 'train'].labels)
        np.testing.assert_array_equal(test, panels[slot, 'test'].labels)
        result = measure_scores(train, logits, test)
        model_metrics = cast(dict[str, object], result['model'])
        assert model_metrics['correct_blocks'] == (0 if slot == first else 3)
        assert model_metrics['correct_bits'] == (0 if slot == first else 192)
        assert cast(dict[str, object], result['constant'])['correct_blocks'] == 3
        metrics[slot] = result
        return result

    def aggregate(keys: Mapping[str, object]) -> dict[str, object]:
        trace.append(('aggregate', ''))
        assert keys == metrics and saved_summary()['test'] == scored_test(*config.SLOTS)
        return aggregate_scores(keys)

    def configure(device: torch.device) -> dict[str, object]:
        assert str(device) == 'cuda:0'
        return {'fixture': 'FP32 device contract'}

    built: list[object] = []

    def build(cipher: str, variant: str, seed: int, *, residual: bool) -> object:
        assert (cipher, variant, seed, residual) == ('present', 'routed', 73, True)
        network = object()
        built.append(network)
        return network

    def factory(device: torch.device, **options: object) -> Callable[..., FakeEngine]:
        assert str(device) == 'cuda:0'
        assert options['arms'] == dict.fromkeys(config.SLOTS, (3, 'cold'))
        assert options['method'] == config.METHOD and options['width'] == 64
        assert options['parameters_by_round'] == {3: 3_998_464}
        assert options['optimizer_options'] == config.optimizer_options()
        assert options['checkpoint_bytes'] == config.CHECKPOINT_BYTES
        assert options['warm_source_sha256'] == ''
        build_model = cast(Callable[[int, None], object], options['build_model'])

        def make(slot: str, prefix: None, arm: dict[str, object]) -> FakeEngine:
            trace.append(('make', slot))
            assert slot == arm['slot'] and arm['init_seed'] == 73 and prefix is None
            assert build_model(3, None) is built[-1]
            if fault == 'shared-engine' and slot == second:
                engine = engines[first]
            else:
                engine = FakeEngine(slot)
            engines[slot] = engine
            return engine

        return make

    def render_saved(saved: dict[str, object]) -> dict[str, bytes]:
        assert saved == read_saved(tmp_path, config.RUN_ID)
        reports.append(saved)
        return render(saved)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('production oracle, optimizer or GPU access')

    monkeypatch.setattr(data, 'production', FakePanels)
    monkeypatch.setattr(score, 'measure', measure)
    monkeypatch.setattr(score, 'aggregate', aggregate)
    monkeypatch.setattr(report, 'report_files', render_saved)
    for name in ('__init__', 'step', 'zero_grad'):
        monkeypatch.setattr(torch.optim.RMSprop, name, forbidden)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    monkeypatch.setattr(RunStore, 'write_snapshot', snapshot)
    monkeypatch.setattr(RunStore, '_atomic', write_file)
    monkeypatch.setattr(frontier, 'gate', gate)
    monkeypatch.setattr(native, 'configure', configure)
    monkeypatch.setattr(r45, '_engine_factory', factory)
    monkeypatch.setattr(model, 'build', build)
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'fixture'})
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', source.copy)

    code = cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, clocks)
    saved = read_saved(tmp_path, config.RUN_ID)
    assert reports == [saved]
    result = tmp_path / 'result' / config.RUN_ID
    assert json.loads((result / 'source.json').read_bytes())['run_sha256'] == saved['run_sha256']
    markdown = (result / 'report.md').read_text(encoding='utf-8')
    summary = saved_summary()
    counts = cast(dict[str, object], saved['counts'])
    arms = cast(dict[str, dict[str, object]], summary.get('arms', {}))
    assert code == (0 if fault is None else 4)
    assert saved['status'] == ('SUCCEEDED' if fault is None else 'FAILED')
    assert len(built) == 2 and built[0] is not built[1]
    assert trace[:6] == [('kat', ''), ('train', first), ('make', first), ('save', first),
                         ('train', second), ('make', second)]
    assert [len(batch) for batch in fit_order[first]] == [2, 2, 1, 2, 2, 1]
    if fault == 'shared-engine':
        assert not admission and len(trace) == 6
        assert counts['completed_optimizer_updates'] == 6
        assert counts['completed_forward_rows'] == 10
        return
    assert [len(batch) for batch in fit_order[second]] == [2, 2, 1, 2, 2, 1]
    for left, right in zip(fit_order[first], fit_order[second], strict=True):
        np.testing.assert_array_equal(left, right)
    assert trace[6:8] == [('save', second), ('reload', first)]
    assert {path.name for path in model_path.iterdir()} == {f'{slot}.pt' for slot in config.SLOTS}
    for slot, arm in arms.items():
        assert arm['epochs_completed'] == 2 and arm['fit_completed'] is True
        assert arm['train'] == [{'epoch': 1, 'step': 3, 'train_bce': 0.5},
                                {'epoch': 2, 'step': 6, 'train_bce': 0.5}]
        selected = cast(dict[str, object], arm['selected'])
        assert selected['ref'] == f'model/{slot}.pt'
        assert selected['sha256'] == sha256((model_path / f'{slot}.pt').read_bytes()).hexdigest()
    assert counts['attempted_null_words'] == counts['completed_null_words'] == 0
    assert counts['attempted_optimizer_updates'] == counts['completed_optimizer_updates'] == 12
    if fault in ('reload-first', 'reload-second'):
        assert summary['reason'] == 'BEST_RELOAD_FAILED'
        assert summary['test_admitted'] is False and 'test' not in summary and not admission
        assert arms[first]['best_reloaded'] is (fault == 'reload-second')
        assert arms[second]['best_reloaded'] is False
        assert all(arm['test_activated'] is False for arm in arms.values())
        assert trace[8:] == ([] if fault == 'reload-first' else [('reload', second)])
        assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 20
        assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 26
        assert cast(dict[str, object], summary['work'])['attempted_test_forward_rows'] == 0
        return

    assert len(admission) == 1
    assert trace[8:15] == [('reload', second), ('activate', first), ('test', first),
                           ('forward', first), ('forward', first), ('measure', first),
                           ('activate', second)]
    if fault == 'write-second':
        assert trace[15:] == []
        assert summary == {'reason': 'WRITE_FAILED', 'test': scored_test(first)}
    elif fault == 'labels-second':
        assert trace[15:] == [('test', second)]
    else:
        assert trace[15:18] == [('test', second), ('forward', second), ('forward', second)]
    if fault is None:
        test = cast(dict[str, object], summary['test'])
        assert test['keys'] == metrics
        assert test['activated'] == dict.fromkeys(config.SLOTS, True)
        mean = cast(dict[str, object], test['mean'])
        assert mean == aggregate_scores(metrics)
        assert cast(dict[str, object], mean['model'])['block_accuracy'] == 0.5
        assert '两钥等权均值' in markdown
        assert trace[18:] == [('measure', second), ('aggregate', '')]
        assert summary['active_slot'] is None and summary['active_panel'] is None
    else:
        assert summary['test'] == scored_test(first)
        assert f'| {first} | 模型 |' in markdown
        assert f'| {second} | 模型 |' not in markdown
        assert '两钥等权均值' not in markdown
        assert len(trace) <= 18
    attempted_rows = 23 if fault in ('labels-second', 'write-second') else 26
    completed_rows = attempted_rows - (fault == 'test-second')
    blocks = 29 if fault in ('labels-second', 'write-second') else 32
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == blocks
    assert counts['attempted_forward_rows'] == attempted_rows
    assert counts['completed_forward_rows'] == completed_rows
    if fault != 'write-second':
        assert summary['data'] == {'audit': audit}
        expected_panels: dict[str, dict[str, object]] = {slot: {} for slot in config.SLOTS}
        for (slot, split), panel in panels.items():
            if split == 'test' and slot == second and fault == 'labels-second':
                continue
            expected_panels[slot].update({
                f'{split}_rows': len(panel),
                f'{split}_plaintext_sha256': panel.plaintext_sha256,
                f'{split}_label_sha256': panel.label_sha256,
                f'{split}_panel_sha256': panel.panel_sha256,
            })
        assert summary['panel_identities'] == expected_panels
        assert summary['work'] == {
            'attempted_fits': 2, 'completed_fits': 2, 'dev_selections': 0,
            'attempted_train_presentations': 20, 'completed_train_presentations': 20,
            'attempted_test_forward_rows': attempted_rows - 20,
            'completed_test_forward_rows': completed_rows - 20,
        }
