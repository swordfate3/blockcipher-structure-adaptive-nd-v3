from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import numpy as np
import pytest
from cipher_lab_plugins.innovation1 import present_card_heldout_keys as heldout
from cipher_lab_plugins.innovation1.present_card_heldout_keys import cli, config

from cipher_lab.artifacts import ArtifactError, read_saved
from cipher_lab.execution import Clocks, Kind, Meter, Stopped

_CONFIG = Path('configs/present-card-heldout-keys.json')
_SOURCE = {'fixture/heldout.py': 'a' * 64}


def test_fixed_recipe_and_caps(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert config.METHOD == 'innovation1-present-card-heldout-keys-v1'
    assert config.RUN_ID == 'innovation1-present-card-heldout-keys-20261202'
    assert config.TEST_KEYS == 64 and config.TEST_ROWS_PER_KEY == 2048
    assert (config.TRAIN_ROWS, config.DEV_ROWS, config.TEST_ROWS) == (500_000, 32_768, 131_072)
    assert config.DATA_SEED == 20261202 and config.SEEDS == (26111741, 26111743, 26111745)
    assert config.SLOTS == (
        's26111741-fixed-key', 's26111741-per-pair-key',
        's26111743-fixed-key', 's26111743-per-pair-key',
        's26111745-fixed-key', 's26111745-per-pair-key',
    )
    assert config.CAPS == dict(real_blocks=2_327_692, null_words=0,
                               optimizer_updates=18_000, forward_rows=96_684_672)
    assert config.counts((), test=False)['real_blocks'] == 2_065_548
    for invalid in ((30,) * 5, (30,) * 7, (True,) * 6):
        with pytest.raises(ValueError, match='INVALID_COMPLETED_EPOCHS'):
            config.counts(invalid)
    recipe = json.loads(_CONFIG.read_text(encoding='utf-8'))
    assert recipe == config.recipe()
    assert cli.main(['check', '--config', str(_CONFIG)]) == 0
    assert json.loads(capsys.readouterr().out) == {'status': 'VALID', 'recipe': recipe}
    recipe['slots'].reverse()
    bad = tmp_path / 'reordered.json'
    bad.write_text(json.dumps(recipe), encoding='utf-8')
    assert cli.main(['check', '--config', str(bad)]) == 2
    assert json.loads(capsys.readouterr().err)['reason'] == 'INVALID_ARGUMENTS_OR_CONFIG'


def test_source_includes_all_owners() -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys.source import source_identity
    from cipher_lab_plugins.innovation1.present_card_per_pair_key.source import (
        source_identity as parent_identity,
    )

    parent = parent_identity()
    actual = source_identity()
    prefix = 'cipher_lab_plugins/innovation1/present_card_heldout_keys/'
    paths = {f'{prefix}{module}.py' for module in (
        '__init__', 'cli', 'config', 'data', 'report', 'runtime', 'score', 'source', 'training')}
    assert parent.items() <= actual.items() and actual.keys() - parent.keys() == paths
    for path in paths:
        assert sha256((Path('plugins') / path).read_bytes()).hexdigest() == actual[path]


def test_stdlib_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PYTHONPATH', 'caller-only')
    probe = '''
import sys
class BlockScience:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'numpy', 'torch', 'scipy'}:
            raise AssertionError(name)
        if name.rsplit('.', 1)[-1] in {'data', 'runtime', 'training', 'source', 'score', 'report'}:
            raise AssertionError(name)
sys.meta_path.insert(0, BlockScience())
from cipher_lab_plugins.innovation1.present_card_heldout_keys.cli import main
raise SystemExit(main(['check', '--config', 'configs/present-card-heldout-keys.json']))
'''
    root = Path(__file__).resolve().parents[1]
    pythonpath = os.pathsep.join(str(root / name) for name in ('src', 'plugins'))
    result = subprocess.run([sys.executable, '-S', '-c', probe], cwd=root,
                            env={**os.environ, 'PYTHONPATH': pythonpath}, capture_output=True)
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(result.stdout)['status'] == 'VALID' and not result.stderr


def _never(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError('expected artificial boundary')


@pytest.mark.parametrize(
    'failure', [None, 'restore', 'corrupt-checkpoint', 'missing-checkpoint', 'activate',
                'within-seed', 'across-seed', 'panel-admission', 'train-dev-stop', 'fit-stop',
                'fit-batch-stop', 'test-data', 'test-stop', 'changed-labels', 'bad-hash',
                'aggregate'],
)
def test_owned_cycle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                     capsys: pytest.CaptureFixture[str], failure: str | None) -> None:
    from cipher_lab_plugins.direct_block.cube_compare import preflight, resources
    from cipher_lab_plugins.innovation1.prefix_bridge import runtime as bridge
    from cipher_lab_plugins.innovation1.present_card_fresh import config as pure
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data, runtime, source
    from cipher_lab_plugins.innovation1.present_card_heldout_keys.report import (
        report_files as render_saved,
    )
    from cipher_lab_plugins.innovation1.present_card_per_pair_key import gate

    for owner in (pure, config):
        for name, value in [('TRAIN_ROWS', 8), ('DEV_ROWS', 6), ('TEST_ROWS', 12)]:
            monkeypatch.setattr(owner, name, value)
    for name, value in [('BATCH_SIZE', 4), ('EPOCHS', 4), ('MIN_EPOCHS', 2),
                        ('WARMUP', 1), ('PATIENCE', 1)]:
        monkeypatch.setattr(pure, name, value)
    monkeypatch.setattr(config, 'TEST_KEYS', 3)
    monkeypatch.setattr(config, 'TEST_ROWS_PER_KEY', 4)
    monkeypatch.setattr(config, 'CAPS', config.counts((4,) * 6))
    recipe_path = tmp_path / 'fixture.json'
    recipe_path.write_text(json.dumps(config.recipe()), encoding='utf-8')
    monkeypatch.setattr(source, 'source_identity', lambda: _SOURCE)
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(lambda: 0., lambda: 0.,
                                                     lambda: datetime(2026, 12, 2, tzinfo=UTC)))
    monkeypatch.setattr(cli, '_device', lambda: {'fixture': True})
    monkeypatch.setattr(resources, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(preflight, 'gpu_peaks', lambda: {'fixture': 1})
    monkeypatch.setattr(bridge, 'configure', lambda: {'fixture': True})

    hashes = {key: f'{i + 1:064x}' for i, key in enumerate(sorted(config.TRAIN_DEV_HASHES))}
    entered: list[str] = []
    released: list[tuple[str, bool]] = []
    restored: list[str] = []
    activated: list[str] = []
    origins: list[int] = []
    orders: dict[str, list[int]] = {slot: [] for slot in config.SLOTS}
    events: list[str] = []
    slot_last = config.SLOTS[-1]
    slot_second = config.SLOTS[1]
    disk_fault = failure in ('corrupt-checkpoint', 'missing-checkpoint')
    run_record = tmp_path / 'data' / config.RUN_ID / 'run.json'
    sealed_at_cleanup: list[bytes] = []
    measured: dict[str, object] = {'fixture_scores': [1, 2, 3]}
    admission_audit: dict[str, object] = {
        'train': {'unique_keys': 9, 'sha256': '1' * 64},
        'dev': {'unique_keys': 6, 'sha256': '2' * 64},
        'test': None,
        'intersections': {'train_dev': 1, 'train_test': None, 'dev_test': None},
        'test_status': 'closed',
        'test_blocks': {'attempted': 0, 'completed': 0},
    }
    meter: Meter | None = None

    def charge(meter: Meter, kind: Kind, n: int) -> None:
        meter.reserve(kind, n)
        meter.complete(kind, n)

    class Panel:
        def __init__(self, marker: int, rows: int) -> None:
            self.marker, self.rows = marker, rows

        def __len__(self) -> int:
            return self.rows

        def batch(self, indices: Any) -> tuple[Any, Any]:
            x = np.column_stack((indices, np.full(len(indices), self.marker))).astype('f4')
            y = (indices % 2).astype('u1')[:, None]
            if self.marker == 4 and failure == 'changed-labels' and events.count('score-start'):
                # Only mutate labels after the first slot's full ordered pass.
                if events.count('score-start') == 1 and not indices[0]:
                    y = 1 - y
            return x, y

    class Panels:
        @property
        def hashes(self) -> dict[str, str]:
            return dict(hashes)

        @property
        def key_audit(self) -> dict[str, object]:
            test_status = ('failed' if 'test-failed' in events else 'admitted' if 'test' in hashes
                           else 'closed' if 'close' in events else 'pending')
            return {'train': 9, 'dev': 6, 'test_status': test_status,
                    **({'test': 3} if 'test' in hashes else {})}

        def view(self, split: str, condition: str) -> Panel:
            assert condition in ('fixed-key', 'per-pair-key')
            if split == 'train':
                return Panel(1 + int(condition == 'per-pair-key'), 8)
            if split == 'dev':
                return Panel(3, 6)
            assert split == 'test' and 'test' in events
            return Panel(4, 12)

        def test(self) -> None:
            assert meter is not None
            assert tuple(restored) == tuple(activated) == config.SLOTS and 'test' not in events
            events.append('test')
            if failure == 'test-data':
                events.append('test-failed')
                charge(meter, 'real_blocks', 8)
                raise ValueError('FIXTURE_TEST_DATA')
            charge(meter, 'real_blocks', 24)
            hashes['test'] = 'f' * 64
            if failure == 'bad-hash':
                hashes['train-fixed-key'] = 'e' * 64

        def close(self) -> None:
            events.append('close')

    class Engine:
        parameters = pure.PARAMETERS
        geometry = {'card': 'b' * 64}
        train_forward = update = _never

        def __init__(self, slot: str, arm: dict[str, object], fitting: bool, *,
                     source: dict[str, str], run_id: str, origin: int) -> None:
            assert source == _SOURCE and run_id == config.RUN_ID
            i = config.SLOTS.index(slot)
            assert arm['seed'] == config.SEEDS[i // 2] and arm['repeat'] == i // 2 + 1
            assert arm['condition'] == ('per-pair-key' if i % 2 else 'fixed-key')
            self.switched = bool(i % 2)
            self.slot, self.fitting = slot, fitting
            sha = 1 if failure == 'across-seed' else i // 2 + 1
            if failure == 'within-seed' and slot == slot_second:
                sha = 6
            self.initial_sha = self.classifier_initial_sha = f'{sha:064x}'
            self.updates = self.next_row = 0
            if fitting:
                entered.append(slot)
                origins.append(origin)
            elif disk_fault and slot == slot_last:
                target = tmp_path / 'models' / run_id / f'{slot}.pt'
                if failure == 'corrupt-checkpoint':
                    content = target.read_bytes()
                    target.write_bytes(bytes([content[0] ^ 1]) + content[1:])
                else:
                    target.unlink()

        def batch_update(self, x: Any, y: Any, active: Meter) -> float:
            assert active is meter and self.fitting
            assert (x[:, 1] == 1 + self.switched).all()
            assert np.array_equal(x[:, :1] % 2, y)
            orders[self.slot].extend(x[:, 0].astype(int))
            if self.slot == slot_last and ((failure, self.updates) in (
                    ('fit-stop', 2), ('fit-batch-stop', 3))):
                raise Stopped('WALL_LIMIT')
            self.updates += 1
            charge(active, 'forward_rows', len(x))
            return .5

        def predict(self, x: Any) -> Any:
            if not self.fitting:
                assert 'test' in events and self.slot in activated
                if self.next_row == 0:
                    events.append('score-start')
                if failure == 'test-stop' and self.slot == slot_last and self.next_row == 4:
                    raise Stopped('WALL_LIMIT')
            assert (x[:, 1] == (3 if self.fitting else 4)).all()
            assert np.array_equal(x[:, 0], np.arange(self.next_row, self.next_row + len(x)))
            self.next_row += len(x)
            if self.fitting and self.next_row == 6:
                self.next_row = 0
            scale = self.updates if self.switched and self.fitting else 1
            return (2 * (x[:, :1] % 2) - 1) * scale

        def dump(self) -> bytes:
            return f'{self.slot}:{self.updates}'.encode()

        def restore(self, raw: bytes) -> None:
            assert raw == f'{self.slot}:{8 if self.switched else 2}'.encode()
            if failure == 'restore' and self.slot == slot_last:
                raise ValueError('FIXTURE_RESTORE')
            restored.append(self.slot)

        def activate(self) -> None:
            assert tuple(restored) == config.SLOTS
            if failure == 'activate' and self.slot == slot_last:
                raise ValueError('FIXTURE_ACTIVATE')
            activated.append(self.slot)

        def release(self) -> None:
            if disk_fault and not self.fitting and self.slot == slot_last:
                sealed_at_cleanup.append(run_record.read_bytes())
            released.append((self.slot, self.fitting))

    def check_gate(active: Meter) -> None:
        nonlocal meter
        meter = active
        charge(meter, 'real_blocks', config.KAT_BLOCKS)

    def panels_for(active: Meter) -> Panels:
        assert active is meter and not events
        if failure in ('panel-admission', 'train-dev-stop'):
            charge(active, 'real_blocks', 32)
            if failure == 'panel-admission':
                raise data.PanelAdmissionError('DUPLICATE_PRIVATE_KEY', admission_audit)
            active.reserve('real_blocks', 4)
            raise Stopped('WALL_LIMIT')
        charge(active, 'real_blocks', 44)
        return Panels()

    def measure(logits: dict[str, Any], labels: Any) -> dict[str, object]:
        assert tuple(logits) == config.SLOTS and events.count('score-start') == 6
        assert labels.dtype == np.uint8 and labels.shape == (12, 1)
        assert labels[:, 0].tolist() == [0, 1] * 6
        for values in logits.values():
            assert values.dtype == np.float32 and values.shape == (12, 1)
            assert values[:, 0].tolist() == [-1., 1.] * 6
        events.append('measure')
        if failure == 'aggregate':
            raise ValueError('FIXTURE_AGGREGATE')
        return measured

    def report_files(saved: dict[str, Any]) -> dict[str, bytes]:
        assert saved['summary']['test'] == measured and saved['status'] == 'SUCCEEDED'
        events.append('report')
        provenance = {key: saved[key] for key in ('run_ref', 'run_sha256', 'run_id')}
        return {'report.md': b'fixture report', 'index.html': b'<p>Fixture</p>',
                'source.json': json.dumps({'schema': 1, **provenance}).encode()}

    def bind(name: str, **members: object) -> None:
        module = ModuleType(f'{heldout.__name__}.{name}')
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(heldout, name, module, raising=False)

    monkeypatch.setattr(data, 'production_panels', panels_for)
    bind('score', measure=measure)
    bind('report', report_files=report_files)
    monkeypatch.setattr(gate, 'production', check_gate)
    monkeypatch.setattr(runtime, 'FitRuntime', Engine)
    result = cli.main(['run', '--config', str(recipe_path), '--root', str(tmp_path),
                       '--run-id', config.RUN_ID, '--deadline-utc', '2026-12-02T01:00:00Z'])
    captured = capsys.readouterr()
    if disk_fault:
        raw = run_record.read_bytes()
        assert sealed_at_cleanup == [raw]
        rejected = json.loads(raw)
        assert result == 4 and rejected['status'] == 'FAILED'
        assert rejected['summary']['reason'] == 'HASH_MISMATCH'
        assert json.loads(captured.err)['reason'] == 'HASH_MISMATCH'
        assert 'test' not in rejected['summary']
        assert events == ['close'] and not activated and tuple(restored) == config.SLOTS[:-1]
        with pytest.raises(ArtifactError, match='^HASH_MISMATCH$'):
            read_saved(tmp_path, config.RUN_ID)
        failure_evidence = rejected['summary']['failure_evidence']
        assert failure_evidence['phase'] == 'BEST_RELOAD'
        assert failure_evidence['active_slot'] == slot_last
        assert failure_evidence['key_audit'] == dict(train=9, dev=6, test_status='pending')
        assert 'test' not in failure_evidence and 'test' not in failure_evidence['panel_hashes']
        assert failure_evidence['epochs_total'] == 18
        for slot in config.SLOTS:
            arm = failure_evidence['arms'][slot]
            assert len(arm['dev']) == arm['epochs_completed']
            assert arm['selected']['ref'] == f'model/{slot}.pt'
            assert arm['selected']['sha256'] == rejected['artifacts'][f'model/{slot}.pt']['sha256']
            assert arm.get('best_reloaded', False) == (slot != slot_last)
            assert 'best_activated' not in arm and 'test_prediction_rows' not in arm
        counts = rejected['counts']
        for kind, n in config.counts((2, 4) * 3, test=False).items():
            assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == n
        return
    saved: Any = read_saved(tmp_path, config.RUN_ID)
    summary = saved['summary']
    arms = summary['arms']
    assert sorted(slot for slot, fitting in released if fitting) == sorted(entered)
    assert saved['source'] == _SOURCE and saved['recipe'] == config.recipe()
    assert saved['run_id'] == config.RUN_ID and summary['method'] == config.METHOD
    if failure in ('panel-admission', 'train-dev-stop'):
        assert summary['phase'] == 'TRAIN_DEV_DATA' and 'test' not in summary
        assert not entered and not events and not arms and not saved['artifacts']
        counts = saved['counts']
        assert counts['completed_real_blocks'] == config.KAT_BLOCKS + 32
        assert counts['attempted_optimizer_updates'] == counts['attempted_forward_rows'] == 0
        if failure == 'panel-admission':
            assert result == 4 and saved['status'] == 'FAILED'
            assert summary['reason'] == 'TRAIN_DEV_DATA_FAILED'
            assert counts['attempted_real_blocks'] == counts['completed_real_blocks']
            assert summary['key_audit'] == admission_audit
            report_text = render_saved(saved)['report.md'].decode()
            assert '1' * 64 in report_text and '2' * 64 in report_text
            assert 'TRAIN∩DEV 1' in report_text and 'TEST 评分未保存' in report_text
        else:
            assert result == 3 and saved['status'] == 'STOPPED'
            assert summary['reason'] == 'WALL_LIMIT'
            assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] + 4
            assert 'key_audit' not in summary
        assert json.loads(captured.err)['reason'] == summary['reason']
        return
    assert events.count('close') == 1
    if failure:
        stopped = failure.endswith('-stop')
        assert result == (3 if stopped else 4)
        assert saved['status'] == ('STOPPED' if stopped else 'FAILED')
        assert json.loads(captured.err)['reason'] == summary['reason']
        assert 'test' not in summary and 'report' not in events
        assert ('measure' in events) == (failure == 'aggregate')
        attempted_test = failure in ('test-data', 'test-stop', 'changed-labels', 'bad-hash',
                                     'aggregate')
        assert ('test' in events) == attempted_test
        assert summary['key_audit']['train'] == 9 and summary['key_audit']['dev'] == 6
        assert summary['key_audit']['test_status'] == (
            'failed' if failure == 'test-data' else 'admitted' if attempted_test else 'closed')
        if failure == 'test-data':
            assert saved['counts']['completed_real_blocks'] == 64
        if failure in ('fit-stop', 'fit-batch-stop'):
            assert len(saved['artifacts']) == 6 and arms[slot_last]['epochs_completed'] == 1
            assert summary['epochs_total'] == sum(arm['epochs_completed'] for arm in arms.values())
            assert summary['epochs_total'] == 15 and summary['train_presentations'] == 120
            extra = int(failure == 'fit-batch-stop')
            assert summary['partial_epoch_updates'] == dict(attempted=extra + 1, completed=extra)
            assert saved['counts']['attempted_optimizer_updates'] == 31 + extra
            assert saved['counts']['completed_optimizer_updates'] == 30 + extra
        if failure == 'test-stop':
            assert arms[slot_last]['test_prediction_rows'] == 4
            assert saved['counts']['completed_forward_rows'] == 316
            assert saved['counts']['attempted_forward_rows'] == 320
        return

    assert result == 0 and saved['status'] == 'SUCCEEDED' and not captured.err
    assert summary['phase'] == 'COMPLETE' and summary['retry_count'] == 0
    assert tuple(entered) == config.SLOTS and origins == [0, 4, 12, 16, 24, 28]
    assert summary['panel_hashes'] == hashes
    assert summary['key_audit'] == dict(train=9, dev=6, test=3, test_status='admitted')
    assert summary['test'] == measured and events[-2:] == ['measure', 'report']
    assert summary['epochs_total'] == 18 and summary['train_presentations'] == 144
    assert summary['partial_epoch_updates'] == dict(attempted=0, completed=0)
    assert 'failure_evidence' not in summary
    assert set(saved['artifacts']) == {f'model/{slot}.pt' for slot in config.SLOTS}
    assert sorted(slot for slot, fitting in released if not fitting) == sorted(config.SLOTS)
    assert len({arms[slot]['initial_sha256'] for slot in config.SLOTS}) == 3
    for fixed, paired in zip(config.SLOTS[::2], config.SLOTS[1::2], strict=True):
        assert orders[fixed] == orders[paired][:len(orders[fixed])]
        assert arms[fixed]['initial_sha256'] == arms[paired]['initial_sha256']
        assert arms[fixed]['selected']['epoch'] == 1 and arms[fixed]['epochs_completed'] == 2
        assert arms[paired]['selected']['epoch'] == 4 and arms[paired]['epochs_completed'] == 4
        for slot in (fixed, paired):
            arm = arms[slot]
            assert arm['best_reloaded'] is True and arm['best_activated'] is True
            assert arm['test_prediction_rows'] == 12
    for kind, n in config.counts((2, 4) * 3).items():
        assert saved['counts'][f'attempted_{kind}'] == saved['counts'][f'completed_{kind}'] == n
    assert (tmp_path / 'result' / config.RUN_ID / 'report.md').read_bytes() == b'fixture report'
