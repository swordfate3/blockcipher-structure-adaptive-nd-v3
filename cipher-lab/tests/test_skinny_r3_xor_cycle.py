"""Synthetic execution of the SKINNY lifecycle through the retained owner."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r45_transfer.data import Panel
from cipher_lab_plugins.direct_block.routed64_frontier import config as old_config
from cipher_lab_plugins.direct_block.routed64_frontier import training as shared
from cipher_lab_plugins.innovation1.prefix_bridge.config import Counts

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = 'cipher_lab_plugins.direct_block.skinny_r3_xor'
_CONFIG = 'configs/direct-block-skinny-r3-fixed-xor.json'
_SLOTS = ('skinny-r3-k01', 'skinny-r3-k02')
_RUN = 'innovation2-skinny-r3-fixed-xor-20261207'
_METHOD = 'direct-block-skinny-r3-fixed-xor-v1'
_PIN_ENV = 'SKINNY_R3_XOR_SOURCE_SHA256'
_EPOCH = datetime(2026, 12, 7, tzinfo=UTC)


def _release_pin(identity: dict[str, str]) -> str:
    return sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _run_args(root: Path, config_path: Path = _ROOT / _CONFIG) -> list[str]:
    return ['run', '--config', str(config_path), '--root', str(root), '--run-id', _RUN,
            '--deadline-utc', '2026-12-07T00:00:30+00:00']


def _record(value: object) -> dict[str, object]:
    return cast(dict[str, object], value)


class FixtureRecipe:
    SLOTS: tuple[str, ...] = _SLOTS
    CELLS = {slot: ('skinny', 3, key) for key, slot in enumerate(_SLOTS, 1)}
    METHOD = _METHOD
    TRAIN_ROWS, TEST_ROWS, BATCH_SIZE, EPOCHS = 3, 1, 2, 100
    WIDTH, INIT_SEED, ORDER_SEED = 64, 73, 20261201
    CHECKPOINT_BYTES = 256
    PARAMETERS = {('skinny', 3): 3}

    @staticmethod
    def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
               test_panels: int = 0, predictions: int = 0) -> Counts:
        return Counts(real_blocks=int(kat) + 3 * train_panels + test_panels, null_words=0,
                      optimizer_updates=200 * fits, forward_rows=300 * fits + predictions)

    work_summary = staticmethod(old_config.work_summary)


def test_runtime_identity_and_observer_order(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.direct_block.routed64_frontier import runtime
    from torch import nn

    calls: list[str] = []

    def build(cipher: str, rounds: int, seed: int) -> nn.Module:
        assert (cipher, rounds, seed) == ('skinny', 3, 73)
        calls.append('build')
        return nn.Linear(2, 1, device='cpu', dtype=torch.float32)

    def observe(network: nn.Module, arm: dict[str, object]) -> None:
        assert isinstance(network, nn.Linear)
        assert arm['wiring_sha'] == 'a' * 64
        calls.append('observe')

    def optimizer(parameters: object, **options: object) -> object:
        assert options == old_config.optimizer_options()
        calls.append('optimizer')
        return parameters

    monkeypatch.setattr(torch.optim, 'RMSprop', optimizer)
    recipe = FixtureRecipe()
    recipe.CHECKPOINT_BYTES = 65536
    make = runtime.engine_factory(torch.device('cpu'), build=build, wiring_sha=lambda _: 'a' * 64,
                                  recipe=recipe, observe=observe)
    first: dict[str, object] = {}
    second: dict[str, object] = {}
    engine = make(_SLOTS[0], first)
    raw = engine.dump()
    with pytest.raises(ValueError, match='checkpoint identity'):
        make(_SLOTS[1], second).restore(raw)
    engine.restore(raw)
    engine.activate()
    assert calls == ['build', 'observe', 'optimizer'] * 2
    assert [arm['checkpoint_identity'] for arm in (first, second)] == [
        f'{_METHOD}/{slot}' for slot in _SLOTS
    ]


@pytest.mark.parametrize('fault', [None, 'reload', 'score', 'write-score', 'recheck',
                                   'report-source', 'deadline-score', 'deadline-stop',
                                   'deadline-render'])
def test_owned_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None,
                     capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.direct_block.cube_compare import resources
    from cipher_lab_plugins.direct_block.present_kimura import cli as device_cli
    from cipher_lab_plugins.direct_block.present_r3_key_control import runtime as base_runtime
    from cipher_lab_plugins.direct_block.routed64_frontier import runtime
    from cipher_lab_plugins.direct_block.skinny_r3_xor import (
        cli,
        config,
        data,
        model,
        observe,
        report,
        score,
    )

    recipe = FixtureRecipe()
    caps = recipe.counts(2, kat=True, train_panels=2, test_panels=2, predictions=2)
    for field in ('TRAIN_ROWS', 'TEST_ROWS', 'BATCH_SIZE', 'CHECKPOINT_BYTES'):
        monkeypatch.setattr(config, field, getattr(recipe, field))
    monkeypatch.setattr(config, 'GPU_DEVICE', 'cpu')
    monkeypatch.setattr(config, 'CAPS', caps)
    now = _EPOCH
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(
        wall=lambda: 0., cpu=lambda: 0., utc=lambda: now))
    monkeypatch.setattr(device_cli, '_device', lambda: {'device': 'fixture cpu'})
    monkeypatch.setattr(resources, 'working_set_bytes', lambda: 17)
    monkeypatch.setattr(base_runtime, 'configure', lambda device: {'device': str(device)})
    reads: list[str] = []
    scored: list[str] = []
    restored: list[str] = []
    predicted: list[str] = []
    aggregated: list[tuple[str, ...]] = []
    drift = False

    def source() -> dict[str, str]:
        return {'cipher_lab_plugins/fake.py': ('b' if drift else 'a') * 64}

    monkeypatch.setenv(_PIN_ENV, _release_pin(source()))
    monkeypatch.setattr(cli, 'source_identity', source)
    monkeypatch.setattr(shared, 'seeded_order', lambda rows, seed: lambda _: np.arange(rows))
    read_model = RunStore.read_model

    def read(store: RunStore, ref: str, digest: str, limit: int) -> bytes:
        reads.append(ref)
        if fault == 'recheck' and len(reads) == 6:
            raise ArtifactError('HASH_MISMATCH')
        return read_model(store, ref, digest, limit)

    monkeypatch.setattr(RunStore, 'read_model', read)
    atomic = RunStore._atomic

    def write(store: RunStore, path: Path, raw: bytes) -> None:
        if fault == 'write-score' and path.name == 'run.json':
            summary = _record(_record(json.loads(raw)).get('summary', {}))
            if summary.get('phase') == 'TEST_SCORED' and summary.get('active_slot') == _SLOTS[1]:
                raise OSError('fixture score commit failure')
        atomic(store, path, raw)

    monkeypatch.setattr(RunStore, '_atomic', write)

    def gate(meter: Meter) -> None:
        meter.reserve('real_blocks', 1)
        meter.complete('real_blocks', 1)

    class Panels:
        audit = {'key_archive_sha256': 'd' * 64}

        def __init__(self, meter: Meter) -> None:
            self.meter = meter

        def panel(self, slot: str, split: str) -> Panel:
            if slot == _SLOTS[1]:
                test = _record(_record(read_saved(tmp_path, _RUN)['summary'])['test'])
                assert tuple(_record(test['keys'])) == _SLOTS[:1]
                assert test['activated'] == {_SLOTS[0]: True}
                assert test['boundary'] is None
            if split == 'test':
                assert restored[-1] == slot
            rows = recipe.TRAIN_ROWS if split == 'train' else recipe.TEST_ROWS
            self.meter.reserve('real_blocks', rows)
            self.meter.complete('real_blocks', rows)
            return Panel(np.arange(rows, dtype=np.uint64) + (64 if split == 'test' else 0),
                         np.full((rows, 64), _SLOTS.index(slot), dtype=np.uint8))

    class Fake:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.updates = 0
            self.active = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            assert inputs.shape[1] == 64 and len(inputs) in (1, 2)
            return lambda _: .7

        def update(self) -> None:
            self.updates += 1

        def dump(self) -> bytes:
            assert self.updates == 200
            return f'{self.slot}/e100'.encode()

        def restore(self, raw: bytes) -> None:
            assert raw == self.dump()
            if fault == 'reload' and self.slot == _SLOTS[1]:
                raise ValueError('fake strict restore rejection')
            restored.append(self.slot)

        def activate(self) -> None:
            assert restored[-1] == self.slot
            self.active = True

        def predict(self, inputs: Floats) -> Floats:
            assert self.active
            predicted.append(self.slot)
            return np.zeros_like(inputs)

    def make(slot: str, arm: dict[str, object]) -> Fake:
        arm['checkpoint_identity'] = f'{_METHOD}/{slot}'
        return Fake(slot)

    def measure(slot: str, cipher: str, train: Labels, logits: Floats,
                test: Labels) -> dict[str, object]:
        nonlocal now
        assert cipher == 'skinny' and predicted[-1] == slot
        assert train.shape == (3, 64) and logits.shape == test.shape == (1, 64)
        assert not logits.flags.writeable
        assert np.all(test == _SLOTS.index(slot)) and np.all(train == test[0])
        scored.append(slot)
        if slot == _SLOTS[1]:
            if fault in ('deadline-score', 'deadline-stop'):
                now += timedelta(seconds=30)
            if fault in ('score', 'deadline-score', 'deadline-render'):
                raise RuntimeError('fixture scoring failure')
        metric = dict(rows=1, total_bits=64, correct_bits=64, correct_blocks=1,
                      accuracy=1., block_accuracy=1., bce=.7, ci_lo=0., ci_hi=1.)
        return {'model': metric, 'constant': metric, 'bce_gain': 0.}

    def aggregate(keys: Mapping[str, object]) -> dict[str, object]:
        aggregated.append(tuple(keys))
        assert tuple(reads[-2:]) == tuple(f'model/{slot}.pt' for slot in _SLOTS)
        return {'decision': 'INCONCLUSIVE'}

    def make_factory(device: object, **options: object) -> Callable[[str, dict[str, object]], Fake]:
        assert str(device) == 'cpu' and options['recipe'] is config
        assert options['build'] is model.build and options['wiring_sha'] is model.wiring_sha
        cast(Callable[[object, dict[str, object]], None], options['observe'])(None, {})
        return make

    def instrument(network: object, arm: dict[str, object], *, last_step: int) -> None:
        assert network is None and arm == {} and last_step == 200

    monkeypatch.setattr(observe, 'instrument', instrument)
    monkeypatch.setattr(runtime, 'engine_factory', make_factory)
    monkeypatch.setattr(data, 'production', Panels)
    monkeypatch.setattr(data, 'gate', gate)
    monkeypatch.setattr(score, 'measure_slot', measure)
    monkeypatch.setattr(score, 'aggregate', aggregate)
    render = report.report_files
    rendered: list[object] = []

    def render_report(saved: dict[str, object]) -> dict[str, bytes]:
        nonlocal drift, now
        rendered.append(saved['status'])
        files = render(saved)
        drift = fault == 'report-source'
        if fault == 'deadline-render':
            now += timedelta(seconds=30)
        return files

    monkeypatch.setattr(report, 'report_files', render_report)
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config.recipe()), encoding='utf-8')
    code = cli.main(_run_args(tmp_path, config_path))
    saved = read_saved(tmp_path, _RUN)
    summary = _record(saved['summary'])
    test = _record(summary['test'])
    assert saved['recipe'] == config.recipe()
    if fault == 'write-score':
        assert 'arms' not in summary and summary['reason'] == 'WRITE_FAILED'
    else:
        arms = _record(summary['arms'])
        assert [(_record(arms[slot])['checkpoint_identity'], _record(
            _record(arms[slot])['selected'])['epoch']) for slot in _SLOTS] == [
                (f'{_METHOD}/{slot}', 100) for slot in _SLOTS
            ]
    counts = _record(saved['counts'])
    success = fault in (None, 'report-source')
    status = 'SUCCEEDED' if success else 'STOPPED' if fault == 'deadline-stop' else 'FAILED'
    expected_code = 0 if fault is None else 3 if status == 'STOPPED' else 4
    assert (code, saved['status']) == (expected_code, status)
    assert counts['completed_optimizer_updates'] == 400
    assert counts['completed_forward_rows'] == (601 if fault == 'reload' else 602)
    assert test['boundary'] == ({'decision': 'INCONCLUSIVE'} if success else None)
    incomplete = ('reload', 'score', 'write-score', 'deadline-score', 'deadline-stop',
                  'deadline-render')
    committed = _SLOTS[:1] if fault in incomplete else _SLOTS
    assert tuple(_record(test['keys'])) == committed
    assert restored == predicted == list(_SLOTS[:1] if fault == 'reload' else _SLOTS)
    assert scored == predicted
    assert aggregated == ([] if fault in incomplete else [_SLOTS])
    models = [f'model/{slot}.pt' for slot in _SLOTS]
    assert reads == models * (3 if aggregated else 1)
    result = tmp_path / 'result' / _RUN
    if fault in ('deadline-score', 'deadline-stop', 'deadline-render'):
        reason = 'DEADLINE' if fault == 'deadline-stop' else 'TEST_SCORE_FAILED'
        terminal = json.loads(capsys.readouterr().err)
        assert (terminal['status'], terminal['reason']) == (status, reason)
        assert summary['reason'] == reason
        assert rendered == ([status] if fault == 'deadline-render' else [])
    if fault in ('report-source', 'deadline-score', 'deadline-stop', 'deadline-render'):
        assert list(result.iterdir()) == []
    else:
        assert {file.name for file in result.iterdir()} == {
            'report.md', 'index.html', 'source.json',
        }
        md = (result / 'report.md').read_text(encoding='utf-8')
        assert md.count('| 固定异或桥 |') == len(committed)
        pin = _record(json.loads((result / 'source.json').read_bytes()))
        assert pin['run_sha256'] == saved['run_sha256'] == sha256(
            (tmp_path / 'data' / _RUN / 'run.json').read_bytes()).hexdigest()


def test_source_inventory() -> None:
    from cipher_lab_plugins.direct_block.skinny_r3_xor import cli

    entries = cli.source_identity()
    new = ('__init__', 'cli', 'config', 'training', 'report', 'data', 'model', 'observe', 'score')
    paths = [f'direct_block/skinny_r3_xor/{name}.py' for name in new]
    paths += ['direct_block/fit.py', 'direct_block/cube_compare/checkpoint.py',
              'direct_block/routed64_frontier/runtime.py', 'direct_block/routed64_frontier/data.py',
              'direct_block/routed64_frontier/training.py',
              'direct_block/present_r45_transfer/cli.py',
              'direct_block/routed_lstm/cross_key_report.py', 'innovation1/prefix_bridge/cli.py']
    for root, names in (('plugins', [f'cipher_lab_plugins/{path}' for path in paths]),
                        ('src', ['cipher_lab/artifacts.py', 'cipher_lab/ciphers/skinny.py'])):
        for path in names:
            assert entries[path] == sha256((_ROOT / root / path).read_bytes()).hexdigest()


def test_release_source_sha256() -> None:
    from cipher_lab_plugins.direct_block.skinny_r3_xor import cli

    raw = br'{"a":"second","z":"\u00e9"}'
    expected = sha256(raw).hexdigest()
    assert cli.release_source_sha256({'z': 'é', 'a': 'second'}) == expected
    assert cli.release_source_sha256({'a': 'second', 'z': 'é'}) == expected


def test_startup_source_drift_before_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.direct_block.skinny_r3_xor import cli

    path = 'cipher_lab_plugins/direct_block/skinny_r3_xor/config.py'
    startup = {path: 'a' * 64}
    snapshots = iter((startup, {path: 'b' * 64}))
    monkeypatch.setenv(_PIN_ENV, _release_pin(startup))
    monkeypatch.setattr(cli, 'source_identity', lambda: next(snapshots))
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(utc=lambda: _EPOCH))
    assert cli.main(_run_args(tmp_path)) == 4
    assert json.loads(capsys.readouterr().err) == {'status': 'FAILED', 'reason': 'SOURCE_CHANGED'}
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(('fault', 'status', 'reason', 'scans'), [
    ('before-first-scan', 'FAILED', 'SOURCE_CHANGED', 1),
    ('missing', 'FAILED', 'SOURCE_PIN_MISSING', 0),
    ('malformed', 'FAILED', 'SOURCE_PIN_INVALID', 0),
    ('interrupt', 'STOPPED', 'INTERRUPTED', 1),
])
def test_release_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                           capsys: pytest.CaptureFixture[str], fault: str, status: str,
                           reason: str, scans: int) -> None:
    from cipher_lab_plugins.direct_block.present_kimura import cli as device_cli
    from cipher_lab_plugins.direct_block.skinny_r3_xor import cli

    # The inherited config is already imported. Model the on-disk copy changing
    # before the first scan, with the release inventory computed independently.
    assert old_config.METHOD
    archived = tmp_path / 'config.py'
    original = Path(old_config.__file__).read_bytes()
    path = 'cipher_lab_plugins/direct_block/routed64_frontier/config.py'
    monkeypatch.setenv(_PIN_ENV, _release_pin({path: sha256(original).hexdigest()}))
    archived.write_bytes(original + (b'\n# different revision\n' if fault == 'before-first-scan'
                                     else b''))
    if fault == 'missing':
        monkeypatch.delenv(_PIN_ENV)
    elif fault == 'malformed':
        monkeypatch.setenv(_PIN_ENV, 'x' * 64)
    scanned: list[str] = []
    touched: list[str] = []

    def scan() -> dict[str, str]:
        scanned.append(path)
        if fault == 'interrupt':
            raise KeyboardInterrupt
        return {path: sha256(archived.read_bytes()).hexdigest()}

    def reject(stage: str) -> Callable[..., object]:
        def unexpected(*args: object, **kwargs: object) -> object:
            touched.append(stage)
            raise AssertionError(stage)
        return unexpected

    monkeypatch.setattr(cli, 'source_identity', scan)
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(utc=lambda: _EPOCH))
    monkeypatch.setattr(RunStore, 'claim', reject('claim'))
    monkeypatch.setattr(device_cli, '_device', reject('device'))
    monkeypatch.setattr(cli, '_execute', reject('KAT/labels'))
    assert cli.main(_run_args(tmp_path)) == (3 if status == 'STOPPED' else 4)
    assert (scanned, touched) == ([path] * scans, [])
    assert json.loads(capsys.readouterr().err) == {'status': status, 'reason': reason}
    assert list(tmp_path.iterdir()) == [archived]


def test_stdlib_check(tmp_path: Path) -> None:
    script = '''
import sys
from cipher_lab.cli import main
class BlockScience:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch', 'matplotlib', 'scipy', 'pynvml'}:
            raise AssertionError(fullname)
        if fullname.startswith('cipher_lab.ciphers.'):
            raise AssertionError(fullname)
        if fullname.startswith(PACKAGE + '.') and (
            fullname.rsplit('.', 1)[-1] not in {'cli', 'config'}
        ):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
from cipher_lab_plugins.direct_block.skinny_r3_xor import cli

def unexpected_scan():
    raise AssertionError('check scanned the source inventory')
cli.source_identity = unexpected_scan
raise SystemExit(main())
'''.replace('PACKAGE', repr(_PACKAGE))
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_ROOT / n) for n in ('src', 'plugins'))}
    env.pop(_PIN_ENV, None)
    config_path = tmp_path / 'config.json'
    config_path.write_bytes((_ROOT / _CONFIG).read_bytes())
    command = [sys.executable, '-B', '-S', '-c', script, '--plugin', f'{_PACKAGE}.cli', 'check',
               '--config', str(config_path)]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True,
                            check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    output = _record(json.loads(result.stdout))
    parsed = _record(json.loads(config_path.read_bytes()))
    assert output == {'status': 'VALID', 'recipe': parsed}
    assert (parsed['run_id'], parsed['method'], parsed['slots']) == (_RUN, _METHOD, list(_SLOTS))
    parsed['epochs'] = 99
    config_path.write_text(json.dumps(parsed), encoding='utf-8')
    rejected = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True,
                              check=False)
    assert rejected.returncode == 2
    assert list(tmp_path.iterdir()) == [config_path]
