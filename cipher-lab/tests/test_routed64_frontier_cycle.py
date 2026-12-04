"""Synthetic lifecycle through the fixed recipe and retained RunStore."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import cast
from weakref import WeakValueDictionary

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Indices, Labels
from cipher_lab_plugins.direct_block.present_r45_transfer.data import Panel
from cipher_lab_plugins.direct_block.routed64_frontier import cli, config, training

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, ArtifactError, RunStore, _encode, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = 'cipher_lab_plugins.direct_block.routed64_frontier'
_CONFIG = 'configs/direct-block-routed64-frontier.json'


def test_fixed_recipe() -> None:
    assert config.SLOTS == tuple(f'{c}-r{r}-k{k:02d}' for c in ('simon', 'skinny', 'speck')
                                 for r in (2, 4, 6) for k in (1, 2))
    assert divmod(config.TRAIN_ROWS, config.BATCH_SIZE) == (2097, 38)
    assert config.CAPS == {'real_blocks': 10_616_835, 'null_words': 0,
                           'optimizer_updates': 3_776_400, 'forward_rows': 944_898_048}
    recipe = config.recipe()
    assert recipe['train_presentations_cap'] == 943_718_400
    assert recipe['test_forward_rows_cap'] == 1_179_648
    assert recipe['kat_real_blocks'] == 3
    assert recipe['wall_seconds'] == 36 * 3600
    assert recipe['cpu_seconds'] == 144 * 3600
    assert recipe['output_bytes'] == 2**30 and recipe['rss_bytes'] == 8 * 2**30
    assert recipe['checkpoint_bytes'] == 64 * 2**20
    assert recipe['fits'] == 18 and recipe['retry_count'] == recipe['dev_selections'] == 0
    assert json.loads((_ROOT / _CONFIG).read_bytes()) == recipe


def test_model_counts_match_recipe() -> None:
    model = pytest.importorskip(f'{_PACKAGE}.model')
    assert set(config.PARAMETERS) == {(c, r) for c in config.CIPHERS for r in config.ROUNDS}
    for (cipher, rounds), expected in config.PARAMETERS.items():
        network = model.build(cipher, rounds, config.INIT_SEED)
        assert {p.device.type for p in network.parameters()} == {'cpu'}
        assert sum(p.numel() for p in network.parameters() if p.requires_grad) == expected
        del network


def test_runtime_restores_cpu_weights_and_rejects_other_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from cipher_lab_plugins.direct_block.routed64_frontier import runtime
    from torch import nn

    first, second = config.SLOTS[:2]
    made: list[nn.Linear] = []

    def build(cipher: str, rounds: int, seed: int) -> nn.Module:
        assert (cipher, rounds, seed) == ('simon', 2, config.INIT_SEED)
        model = nn.Linear(2, 1, device='cpu', dtype=torch.float32)
        made.append(model)
        return model

    def optimizer(parameters: Iterable[nn.Parameter], **options: object) -> object:
        assert options == dict(config.optimizer_options())
        return tuple(parameters)

    monkeypatch.setattr(torch.optim, 'RMSprop', optimizer)
    monkeypatch.setitem(config.PARAMETERS, ('simon', 2), 3)
    make = runtime.engine_factory(torch.device('cpu'), build=build, wiring_sha=lambda _: 'a' * 64)
    arm: dict[str, object] = {}
    engine = make(first, arm)
    assert arm == {'parameters': 3, 'checkpoint_identity': f'{config.METHOD}/{first}',
                   'wiring_sha': 'a' * 64}
    with pytest.raises(ValueError, match='strictly restored CPU'):
        engine.activate()
    raw = engine.dump()
    saved_weights = made[0].weight.detach().clone()
    with torch.no_grad():
        made[0].weight.fill_(100.)
    with pytest.raises(ValueError, match='checkpoint identity'):
        make(second, {}).restore(raw)
    engine.restore(raw)
    assert not hasattr(engine, '_optimizer')
    assert torch.equal(made[0].weight, saved_weights)
    assert all(p.device.type == 'cpu' and not p.requires_grad for p in made[0].parameters())
    engine.activate()
    with pytest.raises(ValueError, match='strictly restored CPU'):
        engine.activate()


def _fixture_score() -> dict[str, object]:
    model = dict(rows=3, correct_bits=96, correct_blocks=0, total_bits=192, accuracy=.5,
                 block_accuracy=0., bce=.7, ci_lo=0., ci_hi=1.)
    constant = {**model, 'accuracy': 1., 'correct_bits': 192, 'correct_blocks': 3,
                'block_accuracy': 1., 'bce': .1}
    return {
        'model': model, 'constant': constant, 'bce_gain': -.6,
        'per_bit': dict(rows=3, train_rows=5, model_correct=[3, 0] * 32,
                        constant_correct=[3] * 64, train_ones=[0] * 64,
                        majority=[0] * 64, jeffreys_frequency=[.5 / 6.] * 64),
        'groups': {
            part: {'start': start, 'stop': start + 32,
                   'model': dict(correct_bits=48, total_bits=96, accuracy=.5),
                   'constant': dict(correct_bits=96, total_bits=96, accuracy=1.)}
            for part, start in (('high', 0), ('low', 32))
        },
    }


def test_full_matrix_fits_compact_test_evidence() -> None:
    score = pytest.importorskip(f'{_PACKAGE}.score')
    # Use wide numeric values to exercise the real schema at production denominators.
    bits = np.arange(64, dtype=np.intp)
    train = (np.arange(config.TRAIN_ROWS)[:, None] % 5003 < 2711 + bits).astype(np.uint8)
    test = (np.arange(config.TEST_ROWS)[:, None] % 719 < 331 + bits).astype(np.uint8)
    logits = np.broadcast_to(np.linspace(-3., 4., 64, dtype=np.float32), test.shape)
    by_cipher = {cipher: score.measure(cipher, train, logits, test) for cipher in config.CIPHERS}
    test_summary = {'keys': {slot: by_cipher[config.CELLS[slot][0]] for slot in config.SLOTS},
                    'activated': dict.fromkeys(config.SLOTS, True), 'boundary': None}
    assert len(_encode({'test': test_summary})) <= _MAX_FAILURE_EVIDENCE


def test_stdlib_validate(tmp_path: Path) -> None:
    for name in ('src', 'plugins'):
        shutil.copytree(_ROOT / name, tmp_path / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    config_path = tmp_path / _CONFIG
    config_path.parent.mkdir()
    shutil.copyfile(_ROOT / _CONFIG, config_path)
    script = '''
import sys
from cipher_lab.cli import main
class BlockScience:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch', 'matplotlib', 'scipy', 'pynvml'}:
            raise AssertionError(fullname)
        if fullname.startswith('cipher_lab.ciphers.'):
            raise AssertionError(fullname)
        if fullname.startswith('cipher_lab_plugins.direct_block.routed64_frontier.') and (
            fullname.rsplit('.', 1)[-1] not in {'cli', 'config'}
        ):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
raise SystemExit(main())
'''
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(tmp_path / name)
                                                    for name in ('src', 'plugins'))}
    command = [sys.executable, '-B', '-S', '-c', script, '--plugin', f'{_PACKAGE}.cli',
               'validate', '--config', _CONFIG]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True,
                            check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert json.loads(result.stdout) == {'status': 'VALID', 'recipe': config.recipe()}
    recipe = config.recipe()
    recipe['retry_count'] = 1
    config_path.write_text(json.dumps(recipe), encoding='utf-8')
    rejected = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True,
                              check=False)
    assert rejected.returncode == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ['configs', 'plugins', 'src']


def test_source_closure_with_independent_roots(tmp_path: Path) -> None:
    plugin_root = tmp_path / 'standalone/plugins/cipher_lab_plugins'
    core_root = tmp_path / 'elsewhere/src/cipher_lab'
    plugin_modules = ('__init__', 'cli', 'config', 'data', 'geometry', 'model', 'runtime',
                      'training', 'score', 'report')
    expected: dict[str, str] = {}
    plugin_files = tuple(f'direct_block/routed64_frontier/{mod}.py' for mod in plugin_modules)
    cipher_files = ('ciphers/simon.py', 'ciphers/skinny.py', 'ciphers/speck64.py')
    for root, names in ((plugin_root, plugin_files), (core_root, cipher_files)):
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = f'# fixture {name}\n'.encode()
            path.write_bytes(raw)
            expected[f'{root.name}/{name}'] = sha256(raw).hexdigest()
    shared = {'cipher_lab_plugins/direct_block/fit.py': '1' * 64}
    assert cli._pin_sources(shared, plugin_root, core_root) == {**shared, **expected}
    (core_root / 'ciphers/speck64.py').unlink()
    with pytest.raises(ArtifactError, match='SOURCE_UNAVAILABLE'):
        cli._pin_sources(shared, plugin_root, core_root)


@pytest.mark.parametrize('fault', [None, 'strict-last', 'corrupt-last', 'corrupt-prior',
                                   'source-last', 'source-score', 'score-second', 'write-second'])
def test_owned_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None) -> None:
    monkeypatch.setattr(config, 'TRAIN_ROWS', 5)
    monkeypatch.setattr(config, 'TEST_ROWS', 3)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    monkeypatch.setattr(config, 'EPOCHS', 2)

    def fixture_order(rows: int, seed: int) -> Callable[[int], Indices]:
        assert seed == config.ORDER_SEED
        return lambda epoch: (np.arange(rows, dtype=np.intp) + epoch) % rows

    monkeypatch.setattr(training, 'seeded_order', fixture_order)
    slots = config.SLOTS
    caps = config.counts(len(slots), kat=True, train_panels=len(slots), test_panels=len(slots),
                         predictions=len(slots))
    policy = Policy(2, 30, 30, '2026-12-04T03:45:00+00:00', rss_stop_bytes=1_000_000,
                    output_bytes=2**20, **caps)
    clocks = Clocks(utc=lambda: datetime(2026, 12, 4, tzinfo=UTC))
    restored: list[str] = []
    last_read_phases: list[object] = []
    activated: list[str] = []
    requested: list[tuple[str, str]] = []
    fake_rendered: list[dict[str, object]] = []
    updates: list[tuple[str, int]] = []
    train_batches: list[tuple[str, int]] = []
    test_batches: list[tuple[str, int]] = []
    scored: list[str] = []
    alive: WeakValueDictionary[str, Fake] = WeakValueDictionary()
    digest = 'a' * 64
    gate_calls = 0
    model_dir = tmp_path / 'models' / config.RUN_ID

    def saved() -> dict[str, object]:
        return read_saved(tmp_path, config.RUN_ID)

    def source() -> dict[str, str]:
        return {'cipher_lab_plugins/fake.py': digest}

    def gate(meter: Meter) -> None:
        nonlocal gate_calls
        gate_calls += 1
        for _ in range(3):
            meter.reserve('real_blocks', 1)
            meter.complete('real_blocks', 1)

    class Panels:
        audit = {'shared_splits': True}

        def __init__(self, meter: Meter) -> None:
            self.meter = meter

        def panel(self, slot: str, split: str) -> Panel:
            if split == 'test':
                assert restored == list(slots) and activated[-1] == slot
                assert all(item.state == ('active' if key == slot else 'cpu')
                           for key, item in alive.items())
                previous = slots[:slots.index(slot)]
                if previous:
                    committed = cast(dict[str, object], saved()['summary'])
                    test = cast(dict[str, dict[str, object]], committed['test'])
                    assert set(test['keys']) == set(test['activated']) == set(previous)
            else:
                assert not any(item.state != 'cpu' for item in alive.values())
            request = slot, split
            assert request not in requested
            requested.append(request)
            n = config.TRAIN_ROWS if split == 'train' else config.TEST_ROWS
            self.meter.reserve('real_blocks', n)
            self.meter.complete('real_blocks', n)
            points = np.arange(n, dtype=np.uint64) + (64 if split == 'test' else 0)
            labels = np.full((n, 64), slots.index(slot) % 2, dtype=np.uint8)
            return Panel(points, labels)

    class Fake:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.state = 'fit'
            self.steps = 0

        def train_forward(self, x: Floats) -> Callable[[Labels], float]:
            assert self.state == 'fit'
            train_batches.append((self.slot, len(x)))
            return lambda y: float(len(y))

        def update(self) -> None:
            assert self.state == 'fit'
            self.steps += 1
            updates.append((self.slot, self.steps))

        def dump(self) -> bytes:
            assert self.state == 'fit' and self.steps == 6
            return f'{self.slot}/e2'.encode()

        def restore(self, raw: bytes) -> None:
            nonlocal digest
            assert raw == self.dump()
            if self.slot == slots[-1]:
                if fault == 'strict-last':
                    raise ValueError('strict fixture mismatch')
                if fault == 'source-last':
                    digest = 'b' * 64
                if fault == 'corrupt-prior':
                    (model_dir / f'{slots[0]}.pt').write_bytes(b'tampered')
            self.state = 'cpu'
            restored.append(self.slot)

        def activate(self) -> None:
            assert self.state == 'cpu' and restored == list(slots)
            assert all(item.state == 'cpu' for item in alive.values())
            self.state = 'active'
            activated.append(self.slot)

        def predict(self, x: Floats) -> Floats:
            assert self.state == 'active'
            test_batches.append((self.slot, len(x)))
            return np.zeros_like(x)

    def make(slot: str, arm: dict[str, object]) -> Fake:
        assert all(item.state == 'cpu' for item in alive.values())
        assert slot not in alive
        engine = Fake(slot)
        alive[slot] = engine
        arm.update(parameters=17, wiring_sha='f' * 64,
                   checkpoint_identity=f'{config.METHOD}/{slot}')
        return engine

    def measure(cipher: str, train: Labels, logits: Floats, test: Labels) -> dict[str, object]:
        nonlocal digest
        slot = activated[-1]
        assert slot not in alive  # Dispose of the active engine before scoring.
        assert config.CELLS[slot][0] == cipher
        assert len(train) == 5 and len(logits) == len(test) == 3
        assert not logits.flags.writeable and np.array_equal(train[0], test[0])
        if slot == slots[1]:
            if fault == 'score-second':
                raise ValueError('synthetic scoring failure')
            if fault == 'source-score':
                digest = 'c' * 64
        scored.append(slot)
        return _fixture_score()

    def aggregate(keys: Mapping[str, object]) -> dict[str, object]:
        assert tuple(keys) == slots
        return {'fixture_complete': True}

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(meter, store, summary, gate=gate, make_panels=Panels, make=make,
                     measure=measure, aggregate=aggregate)

    def fake_report(record: dict[str, object]) -> dict[str, bytes]:
        assert record == saved()
        fake_rendered.append(record)
        source_file = {key: record[key] for key in ('run_id', 'run_ref', 'run_sha256')}
        return {'report.md': b'# Fixture\n', 'index.html': b'<p>Fixture</p>',
                'source.json': json.dumps({'schema': 1, **source_file}).encode()}

    if fault in ('strict-last', 'corrupt-last'):
        original_reload = RunStore.read_model

        def read_last(store: RunStore, ref: str, expected: str, limit: int) -> bytes:
            if ref == f'model/{slots[-1]}.pt':
                committed = cast(dict[str, object], saved()['summary'])
                last_read_phases.append(committed['phase'])
                if fault == 'corrupt-last':
                    (model_dir / f'{slots[-1]}.pt').write_bytes(b'tampered')
            return original_reload(store, ref, expected, limit)

        monkeypatch.setattr(RunStore, 'read_model', read_last)

    if fault == 'write-second':
        original_atomic = RunStore._atomic

        def fail_commit(store: RunStore, target: Path, data: bytes) -> None:
            if target.name == 'run.json' and len(scored) == 2 and b'"phase":"TEST_SCORED"' in data:
                raise OSError('fixture commit failure')
            original_atomic(store, target, data)

        monkeypatch.setattr(RunStore, '_atomic', fail_commit)

    code = cli._run_owned(tmp_path, config.RUN_ID, config.recipe(), policy, clocks,
                          expected_run_id=config.RUN_ID, method=config.METHOD, slots=slots,
                          source=source, rss=lambda: 10, device=lambda: {'fixture': True},
                          execute=execute, report=fake_report, work_summary=config.work_summary)
    assert code == (0 if fault is None else 4)
    assert gate_calls == 1
    assert [s for s, split in requested if split == 'train'] == list(slots)
    assert train_batches == [(s, n) for s in slots for n in (2, 2, 1, 2, 2, 1)]
    assert len(updates) == 18 * 6
    assert len(list(model_dir.glob('*.pt'))) == 18
    if fault in ('corrupt-last', 'corrupt-prior'):
        with pytest.raises(ArtifactError, match='(HASH_MISMATCH|SIZE_MISMATCH)'):
            saved()
        record = json.loads((tmp_path / 'data' / config.RUN_ID / 'run.json').read_bytes())
        assert record['status'] == 'FAILED' and not fake_rendered
    else:
        record = saved()
        # This assertion covers the injected renderer only, including source-score.
        assert fake_rendered == [record] and isinstance(record['run_sha256'], str)
    summary = record['summary']
    if fault in ('strict-last', 'corrupt-last', 'corrupt-prior', 'source-last'):
        assert not activated and not test_batches and not scored
        assert not [req for req in requested if req[1] == 'test']
        if fault == 'strict-last':
            assert record['status'] == 'FAILED' and summary['reason'] == 'BEST_RELOAD_FAILED'
            assert summary['phase'] == 'BEST_RELOAD' and summary['active_slot'] == slots[-1]
            assert summary['work']['completed_fits'] == 18
            assert restored == list(slots[:-1])
            assert summary['test_admitted'] is False
            assert summary['test'] == {'keys': {}, 'activated': {}, 'boundary': None}
            for slot in slots:
                arm = summary['arms'][slot]
                assert arm['fit_completed'] is True and arm['test_activated'] is False
                assert arm['best_reloaded'] is (slot != slots[-1])
            for stage in ('attempted', 'completed'):
                assert summary['work'][f'{stage}_fits'] == 18
                assert summary['work'][f'{stage}_train_presentations'] == 180
                assert summary['work'][f'{stage}_test_forward_rows'] == 0
                assert record['counts'][f'{stage}_real_blocks'] == 93
                assert record['counts'][f'{stage}_optimizer_updates'] == 108
                assert record['counts'][f'{stage}_forward_rows'] == 180
        if fault in ('strict-last', 'corrupt-last'):
            assert last_read_phases == ['FIT_COMPLETE']
    elif fault is None:
        assert record['status'] == 'SUCCEEDED' and summary['phase'] == 'COMPLETE'
        assert summary['test']['boundary'] == {'fixture_complete': True}
        assert summary['work']['completed_train_presentations'] == 180
        assert summary['work']['completed_test_forward_rows'] == 54
        assert set(summary['test']['keys']) == set(slots)
        assert test_batches == [(s, n) for s in slots for n in (2, 1)]
        assert summary['arms'][slots[0]]['train'] == [
            {'epoch': i, 'step': i*3, 'train_bce': 1.8} for i in (1, 2)]
    else:
        assert record['status'] == 'FAILED' and activated == list(slots[:2])
        assert summary['test'] == {'keys': {slots[0]: _fixture_score()},
                                   'activated': {slots[0]: True}, 'boundary': None}
        if fault == 'source-score':
            assert summary['reason'] == 'SOURCE_CHANGED'
        if fault == 'write-second':
            assert set(summary) == {'reason', 'test'}
            assert summary['reason'] == 'WRITE_FAILED'
