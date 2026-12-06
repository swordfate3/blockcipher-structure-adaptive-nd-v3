"""Synthetic lifecycle through the fixed recipe and retained RunStore."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast
from weakref import WeakValueDictionary

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Indices, Labels
from cipher_lab_plugins.direct_block.present_r45_transfer.data import Panel
from cipher_lab_plugins.direct_block.routed64_frontier import cli, config, score, training

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, ArtifactError, RunStore, _encode, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = 'cipher_lab_plugins.direct_block.routed64_frontier'
_CONFIG = 'configs/direct-block-routed64-frontier.json'
_ARCHIVE_SHA = 'd' * 64


def test_fixed_recipe() -> None:
    assert divmod(config.TRAIN_ROWS, config.BATCH_SIZE) == (2097, 38)
    assert config.CAPS == {'real_blocks': 3_538_947, 'null_words': 0,
                           'optimizer_updates': 1_258_800, 'forward_rows': 314_966_016}
    recipe = config.recipe()
    assert recipe['train_presentations_cap'] == 314_572_800
    assert recipe['test_forward_rows_cap'] == 393_216
    assert recipe['kat_real_blocks'] == 3
    assert recipe['run_id'] == 'innovation2-routed64-r3-20261206'
    assert recipe['method'] == 'direct-block-routed64-r3-v1'
    assert recipe['wall_seconds'] == 12 * 3600
    assert 'reuse the two synthetic keys per cipher from R4' in str(recipe['key_policy'])
    assert 'verify the archive and both plaintext panels before TRAIN' in str(recipe['key_policy'])
    assert recipe['test_admission'] == 'per-slot strict e100 checkpoint readback and CPU restore'
    assert recipe['label'] == 'same-key R3 absolute ciphertext, MSB0'
    assert recipe['panel'] == {
        'encoding': 'SHAKE_LE64', 'seed': 20261204, 'disjoint': True,
        'train_domain': 'cipher-lab/routed64-frontier/train/v1',
        'test_domain': 'cipher-lab/routed64-frontier/test/v1',
    }
    assert recipe['cpu_seconds'] == 144 * 3600
    assert recipe['output_bytes'] == 2**30 and recipe['rss_bytes'] == 8 * 2**30
    assert recipe['checkpoint_bytes'] == 64 * 2**20
    assert recipe['fits'] == 6 and recipe['retry_count'] == recipe['dev_selections'] == 0
    assert (recipe['train_rows'], recipe['test_rows'], recipe['epochs']) == (524_288, 65_536, 100)
    assert config.INIT_SEED == 73 and recipe['order_seed'] == 20261201
    assert recipe['optimizer'] == {
        'name': 'RMSprop', 'lr': .001, 'alpha': .9, 'eps': 1e-7, 'momentum': 0.,
        'centered': False, 'weight_decay': 0., 'foreach': False,
    }
    assert json.loads((_ROOT / _CONFIG).read_bytes()) == recipe


def test_recipe_pins_r4_match_metadata() -> None:
    archive = '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'
    train = 'e2fc03fa9bd4dfb5cbf0572977c039f52e9ae5ce376236491e9d23afd03255d8'
    test = 'f7f7390e1d8ae7716575f855ec8459f42f428d26f81d373da6266a022979dc1e'
    assert config.KEY_ARCHIVE_SHA256 == archive
    assert config.TRAIN_PLAINTEXT_SHA256 == train
    assert config.TEST_PLAINTEXT_SHA256 == test
    assert config.recipe()['matched_r4'] == {
        'run_id': 'innovation2-routed64-r4-20261206', 'key_archive_sha256': archive,
        'train_plaintext_sha256': train, 'test_plaintext_sha256': test,
    }


def test_recipe_has_only_three_round_slots() -> None:
    slots = tuple(f'{c}-r3-k{k:02d}' for c in ('simon', 'skinny', 'speck') for k in (1, 2))
    assert config.SLOTS == slots
    assert config.ROUNDS == (3,)
    assert config.recipe()['rounds'] == [3]
    assert config.PARAMETERS == {('simon', 3): 4_131_364, ('skinny', 3): 5_260_264,
                                 ('speck', 3): 4_402_264}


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
        assert (cipher, rounds, seed) == ('simon', 3, config.INIT_SEED)
        model = nn.Linear(2, 1, device='cpu', dtype=torch.float32)
        made.append(model)
        return model

    def optimizer(parameters: Iterable[nn.Parameter], **options: object) -> object:
        assert options == dict(config.optimizer_options())
        return tuple(parameters)

    monkeypatch.setattr(torch.optim, 'RMSprop', optimizer)
    monkeypatch.setitem(config.PARAMETERS, ('simon', 3), 3)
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
    # Use wide numeric values to exercise the real schema at production denominators.
    bits = np.arange(64, dtype=np.intp)
    train = (np.arange(config.TRAIN_ROWS)[:, None] % 5003 < 2711 + bits).astype(np.uint8)
    test = (np.arange(config.TEST_ROWS)[:, None] % 719 < 331 + bits).astype(np.uint8)
    logits = np.broadcast_to(np.linspace(-3., 4., 64, dtype=np.float32), test.shape)
    by_cipher = {cipher: score.measure(cipher, train, logits, test) for cipher in config.CIPHERS}
    counts = {f'{stage}_{unit}': value for unit, value in config.CAPS.items()
              for stage in ('attempted', 'completed')}
    arms = dict.fromkeys(config.SLOTS, {'fit_attempted': True, 'fit_completed': True})
    test_forwards = dict.fromkeys(('attempted', 'completed'), len(config.SLOTS) * config.TEST_ROWS)
    work = config.work_summary(counts, arms, test_forwards=test_forwards)
    test_summary = {'keys': {slot: by_cipher[config.CELLS[slot][0]] for slot in config.SLOTS},
                    'activated': dict.fromkeys(config.SLOTS, True), 'boundary': None,
                    'key_archive_sha256': _ARCHIVE_SHA, 'work': work}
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
    plugin_modules = ('__init__', 'cli', 'config', 'data', 'geometry', 'key_archive',
                      'model', 'runtime', 'training', 'score', 'report')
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
    (plugin_root / 'direct_block/routed64_frontier/key_archive.py').unlink()
    with pytest.raises(ArtifactError, match='SOURCE_UNAVAILABLE'):
        cli._pin_sources(shared, plugin_root, core_root)


def _expected_test(slots: tuple[str, ...], *, complete: bool = False,
                   forwarded: int | None = None) -> dict[str, object]:
    test: dict[str, object] = {'keys': {slot: _fixture_score() for slot in slots},
                              'activated': dict.fromkeys(slots, True), 'boundary': None,
                              'key_archive_sha256': _ARCHIVE_SHA}
    if complete:
        test['boundary'] = {
            'tested_rounds': [3],
            'ciphers': {name: {'rounds': {'3': 'INCONCLUSIVE'}, 'first_near_random_round': None}
                        for name in ('simon', 'skinny', 'speck')},
        }
    if forwarded is not None:
        work = {'dev_selections': 0}
        for stage in ('attempted', 'completed'):
            work[f'{stage}_fits'] = forwarded
            work[f'{stage}_train_presentations'] = 10 * forwarded
            work[f'{stage}_test_forward_rows'] = 3 * forwarded
        test['work'] = work
    return test


@pytest.mark.parametrize('fault', [None, 'strict-last', 'corrupt-last', 'source-last',
                                   'source-score', 'score-second', 'write-second', 'predict-second',
                                   'train-second', 'deadline-second', 'corrupt-prior',
                                   'corrupt-aggregate', 'write-finalize'])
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
    now = datetime(2026, 12, 4, tzinfo=UTC)
    clocks = Clocks(utc=lambda: now)
    restored: list[str] = []
    reads: list[str] = []
    final_reads: list[tuple[str, str]] = []
    forwarded_snapshots: list[dict[str, object]] = []
    activated: list[str] = []
    requested: list[tuple[str, str]] = []
    rendered: list[dict[str, object]] = []
    updates: list[tuple[str, int]] = []
    train_batches: list[tuple[str, int]] = []
    test_batches: list[tuple[str, int]] = []
    scored: list[str] = []
    alive: WeakValueDictionary[str, Fake] = WeakValueDictionary()
    digest = 'a' * 64
    gate_calls = 0
    model_dir = tmp_path / 'models' / config.RUN_ID
    report_path = tmp_path / 'result' / config.RUN_ID / 'report.md'

    raw_path = tmp_path / 'data' / config.RUN_ID / 'run.json'

    def saved() -> dict[str, object]:
        return read_saved(tmp_path, config.RUN_ID)

    def raw_record() -> dict[str, object]:
        return cast(dict[str, object], json.loads(raw_path.read_bytes()))

    def raw_summary() -> dict[str, object]:
        return cast(dict[str, object], raw_record()['summary'])

    def corrupt(slot: str) -> None:
        path = model_dir / f'{slot}.pt'
        raw = path.read_bytes()
        path.write_bytes(b'!' + raw[1:])  # Keep the size, require a digest mismatch.

    def source() -> dict[str, str]:
        return {'cipher_lab_plugins/fake.py': digest}

    def gate(meter: Meter) -> None:
        nonlocal gate_calls
        gate_calls += 1
        for _ in range(3):
            meter.reserve('real_blocks', 1)
            meter.complete('real_blocks', 1)

    class Panels:
        audit = {'shared_splits': True, 'key_archive_sha256': _ARCHIVE_SHA}

        def __init__(self, meter: Meter) -> None:
            self.meter = meter

        def panel(self, slot: str, split: str) -> Panel:
            index = slots.index(slot)
            committed = raw_summary()
            if split == 'test':
                assert restored == list(slots[:index + 1]) and activated[-1] == slot
                assert len(alive) == 1 and alive[slot].state == 'active'
                assert committed['phase'] == 'TEST_ACTIVATE'
            else:
                assert not alive and committed['phase'] == 'TRAIN_LABELS'
            assert committed['test'] == _expected_test(slots[:index])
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
            if fault == 'train-second' and self.slot == slots[1] and self.steps == 2:
                raise ValueError('fixture TRAIN tail failure')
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
            self.state = 'cpu'
            restored.append(self.slot)

        def activate(self) -> None:
            assert self.state == 'cpu' and restored[-1] == self.slot
            assert len(alive) == 1
            self.state = 'active'
            activated.append(self.slot)

        def predict(self, x: Floats) -> Floats:
            nonlocal now
            assert self.state == 'active'
            test_batches.append((self.slot, len(x)))
            if self.slot == slots[1]:
                if fault == 'predict-second' and len(x) == 1:
                    raise ValueError('fixture TEST tail failure')
                if fault == 'deadline-second' and len(x) == 2:
                    now += timedelta(days=1)
            return np.zeros_like(x)

    def make(slot: str, arm: dict[str, object]) -> Fake:
        assert not alive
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
        forwarded_snapshots.append(raw_summary())
        if slot == slots[1]:
            if fault == 'corrupt-prior':
                corrupt(slots[0])
            if fault == 'score-second':
                raise ValueError('synthetic scoring failure')
            if fault == 'source-score':
                digest = 'c' * 64
        scored.append(slot)
        return _fixture_score()

    aggregations: list[tuple[str, ...]] = []

    def aggregate(keys: Mapping[str, object]) -> dict[str, object]:
        assert tuple(keys) == slots
        committed = raw_summary()
        assert committed['phase'] == 'TEST_SCORED'
        aggregations.append(tuple(keys))
        if fault == 'corrupt-aggregate':
            corrupt(slots[0])
        return score.aggregate(keys)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object], *,
                test_forwards: dict[str, int]) -> None:
        training.run(meter, store, summary, gate=gate, make_panels=Panels, make=make,
                     measure=measure, aggregate=aggregate, test_forwards=test_forwards)

    report = cli._report

    def capture_report(record: dict[str, object]) -> dict[str, bytes]:
        assert record == saved()
        files = report(record)
        rendered.append(record)
        return files

    original_reload = RunStore.read_model

    def read_final(store: RunStore, ref: str, expected: str, limit: int) -> bytes:
        committed = raw_summary()
        if committed['phase'] == 'TEST_SCORED':
            slot = slots[len(final_reads) % len(slots)]
            assert committed['active_slot'] == slots[-1]
            final_reads.append(('finalize' if aggregations else 'aggregate', slot))
        else:
            slot = slots[len(reads)]
            assert (committed['phase'], committed['active_slot']) == ('FIT_COMPLETE', slot)
            reads.append(slot)
        assert ref == f'model/{slot}.pt'
        arms = cast(dict[str, dict[str, object]], committed['arms'])
        arm = arms[slot]
        assert arm['fit_completed'] is True
        assert arm['best_reloaded'] is (committed['phase'] == 'TEST_SCORED')
        assert arm['selected'] == {'epoch': 2, 'step': 6, 'train_bce': 1.8,
                                   'ref': ref, 'sha256': expected}
        if fault == 'corrupt-last' and slot == slots[-1]:
            corrupt(slot)
        return original_reload(store, ref, expected, limit)

    monkeypatch.setattr(RunStore, 'read_model', read_final)

    original_atomic = RunStore._atomic

    last_scored_test: object = None

    def check_commit_order(store: RunStore, target: Path, data: bytes) -> None:
        nonlocal last_scored_test
        if target.name == 'run.json':
            if requested and b'"phase":"TRAIN_LABELS"' in data:
                assert raw_summary()['phase'] == 'TEST_SCORED'
            if fault == 'write-second' and len(scored) == 2 and b'"phase":"TEST_SCORED"' in data:
                raise OSError('fixture score commit failure')
            if fault == 'write-finalize' and b'"status":"SUCCEEDED"' in data:
                raise OSError('fixture terminal commit failure')
        original_atomic(store, target, data)
        if target.name == 'run.json' and b'"phase":"TEST_SCORED"' in data:
            last_scored_test = raw_summary()['test']

    monkeypatch.setattr(RunStore, '_atomic', check_commit_order)

    monkeypatch.setattr(cli, 'source_identity', source)
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 10)
    monkeypatch.setattr(cli, '_device', lambda: {'fixture': True})
    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, '_report', capture_report)
    code = cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, clocks)
    assert code == (0 if fault is None else 3 if fault == 'deadline-second' else 4)
    assert gate_calls == 1
    late_reload = fault in ('strict-last', 'corrupt-last', 'source-last')
    full_matrix = fault in (None, 'corrupt-prior', 'corrupt-aggregate', 'write-finalize')
    compact = fault in ('write-second', 'corrupt-last', 'corrupt-prior', 'corrupt-aggregate',
                        'write-finalize')
    corrupt_model = fault in ('corrupt-last', 'corrupt-prior', 'corrupt-aggregate')
    if corrupt_model:
        with pytest.raises(ArtifactError, match='^HASH_MISMATCH$'):
            saved()
        record = raw_record()
        assert record['status'] == 'FAILED'
        if full_matrix:
            assert raw_summary()['test'] == last_scored_test
    else:
        record = saved()
        assert isinstance(record['run_sha256'], str)
    if fault == 'write-second':
        assert raw_summary()['test'] == _expected_test(slots[:1], forwarded=2)
    committed_slots = slots if full_matrix else slots[:-1] if late_reload else slots[:1]
    fit_slots = slots if full_matrix or late_reload else slots[:2]
    final_slots = fit_slots[:-1] if fault == 'train-second' else fit_slots
    restored_slots = final_slots[:-1] if fault in ('strict-last', 'corrupt-last') else final_slots
    tested_slots = committed_slots if late_reload or fault == 'train-second' else fit_slots
    assert requested == [(s, split) for s in fit_slots
                         for split in (('train', 'test') if s in tested_slots else ('train',))]
    assert restored == list(restored_slots) and reads == list(final_slots)
    assert activated == list(tested_slots)
    train_tail = (2, 2, 1)
    train_sizes = [(s, n) for s in final_slots for n in train_tail * 2]
    if fault == 'train-second':
        train_sizes.extend((slots[1], n) for n in train_tail)
    assert train_batches == train_sizes
    assert len(list(model_dir.glob('*.pt'))) == len(final_slots)
    assert test_batches == [(s, n) for s in tested_slots for n in (
        (2,) if fault == 'deadline-second' and s == slots[1] else (2, 1))]
    did_aggregate = full_matrix and fault != 'corrupt-prior'
    assert aggregations == ([slots] if did_aggregate else [])
    expected_reads: list[tuple[str, str]] = []
    if full_matrix:
        expected_reads.extend(('aggregate', s) for s in (slots[:1] if not did_aggregate else slots))
    if did_aggregate:
        expected_reads.extend(('finalize', s) for s in (slots[:1] if corrupt_model else slots))
    assert final_reads == expected_reads
    scored_slots = tested_slots if fault in ('write-second', 'source-score') else committed_slots
    assert scored == list(scored_slots)
    for index, snapshot in enumerate(forwarded_snapshots):
        assert snapshot['phase'] == 'TEST_FORWARDED' and snapshot['active_slot'] == slots[index]
        assert snapshot['test'] == _expected_test(slots[:index], forwarded=index + 1)

    if corrupt_model or fault in ('source-last', 'source-score'):
        assert not rendered and not report_path.exists()
    else:
        assert rendered == [record]
        markdown = report_path.read_text(encoding='utf-8')
        for slot in slots:
            assert (f'| {slot} | 模型 | 96/192 |' in markdown) is (slot in committed_slots)
            assert (f'| {slot} | 0 | 3/3 | 3/3 | 0/5 |' in markdown) is (slot in committed_slots)
        assert ('| 算法 | R3 判定 |' in markdown) is (fault is None)
        if fault == 'write-second':
            assert '| TEST 前向行 | 6 | 6 |' in markdown
            assert '| TRAIN 呈现 | 20 | 20 |' in markdown
    assert record['status'] == {0: 'SUCCEEDED', 3: 'STOPPED', 4: 'FAILED'}[code]
    summary = cast(dict[str, object], record['summary'])
    counts = cast(dict[str, object], record['counts'])
    forwarded = len(slots) if full_matrix else (
        2 if fault in ('score-second', 'source-score', 'write-second') else None)
    assert summary['test'] == _expected_test(committed_slots, complete=fault is None,
                                             forwarded=forwarded)
    if compact:
        # The retained store exposes committed TEST evidence even on a compact terminal.
        assert set(summary) == {'reason', 'test'}
        assert summary['reason'] == ('HASH_MISMATCH' if corrupt_model else 'WRITE_FAILED')
        if fault == 'write-finalize':
            assert summary['test'] == last_scored_test
    else:
        phase, reason = {
            None: ('COMPLETE', None), 'strict-last': ('BEST_RELOAD', 'BEST_RELOAD_FAILED'),
            'source-last': ('BEST_RELOAD', 'SOURCE_CHANGED'),
            'source-score': ('TEST_SCORE', 'SOURCE_CHANGED'),
            'score-second': ('TEST_SCORE', 'TEST_SCORE_FAILED'),
            'predict-second': ('TEST_FORWARD', 'TEST_FORWARD_FAILED'),
            'train-second': ('TRAIN', 'TRAIN_FAILED'),
            'deadline-second': ('TEST_FORWARD', 'DEADLINE'),
        }[fault]
        assert (summary['phase'], summary.get('reason')) == (phase, reason)
        assert summary['active_slot'] == (None if fault is None else fit_slots[-1])
        assert summary['test_admitted'] is True
        arms = cast(dict[str, dict[str, object]], summary['arms'])
        assert tuple(arms) == fit_slots
        for slot in fit_slots:
            arm = arms[slot]
            assert arm['fit_completed'] is (slot in final_slots)
            assert arm['best_reloaded'] is (slot in tested_slots)
            assert arm['test_activated'] is (slot in committed_slots)
        assert arms[slots[0]]['train'] == [
            {'epoch': i, 'step': i * 3, 'train_bce': 1.8} for i in (1, 2)]

    for stage in ('attempted', 'completed'):
        attempted = stage == 'attempted'
        train_rows = 10 * len(final_slots)
        if fault == 'train-second':
            train_rows += 5 if attempted else 4
        test_rows = sum(n for _, n in test_batches)
        if fault == 'predict-second' and not attempted:
            test_rows -= 1
        if not compact:
            work = cast(dict[str, object], summary['work'])
            assert work[f'{stage}_fits'] == len(fit_slots if attempted else final_slots)
            assert work[f'{stage}_train_presentations'] == train_rows
            assert work[f'{stage}_test_forward_rows'] == test_rows
        real_blocks = 3 + 5 * len(fit_slots) + 3 * len(tested_slots)
        assert counts[f'{stage}_real_blocks'] == real_blocks
        assert counts[f'{stage}_optimizer_updates'] == len(updates)
        assert counts[f'{stage}_forward_rows'] == train_rows + test_rows
