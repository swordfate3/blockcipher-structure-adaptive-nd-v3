from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import cli, config, score, training
from cipher_lab_plugins.direct_block.fit import Engine, Floats, Indices, Labels

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.cli import main
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_PLUGIN = 'cipher_lab_plugins.direct_block.aes128_prediction_frontier.cli'
_PIN = {'fixtures/synthetic.py': '1' * 64}
_AUDIT = {'key_ids': ['K01', 'K02'], 'key_batch_sha256': 'a' * 64}


@pytest.fixture(autouse=True)
def no_science(monkeypatch: pytest.MonkeyPatch) -> None:
    import secrets

    import torch

    from cipher_lab.ciphers import aes128

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('scientific work is forbidden in integration tests')

    for owner, name in ((aes128, 'encrypt_prefixes'), (secrets, 'token_bytes'),
                        (torch.optim.RMSprop, '__init__'), (torch.Tensor, 'backward'),
                        (torch.cuda, 'init')):
        monkeypatch.setattr(owner, name, forbidden)


class _Panel:
    def __init__(self, split: str) -> None:
        self.labels = np.tile(np.arange(128, dtype=np.uint8) % 2, (4, 1))
        self.inputs = self.labels.astype(np.float32)
        self.plaintext_sha256 = {'train': '1', 'dev': '2', 'test': '3'}[split] * 64

    def __len__(self) -> int:
        return 4

    def batch(self, indices: Indices) -> tuple[Floats, Labels]:
        return self.inputs[indices], self.labels[indices]


class _Engine:
    def __init__(self, slot: str, calls: list[tuple[str, str]]) -> None:
        self.slot = slot
        self.calls = calls
        self.updates = 0
        self.restored = False

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        assert not self.restored and inputs.shape == (2, 128)

        def backward(labels: Labels) -> float:
            assert labels.shape == inputs.shape
            return 0.5

        return backward

    def update(self) -> None:
        self.updates += 1

    def predict(self, inputs: Floats) -> Floats:
        assert self.restored
        return inputs * np.float32(2) - np.float32(1)

    def dump(self) -> bytes:
        assert self.updates == 4
        return f'{self.slot}:{self.updates}'.encode('ascii')

    def restore(self, raw: bytes) -> None:
        assert not self.restored and raw == f'{self.slot}:4'.encode('ascii')
        self.calls.append((self.slot, 'restore'))
        self.restored = True


def _command(tmp_path: Path, payload: dict[str, object]) -> list[str]:
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return ['--plugin', _PLUGIN, '--config', str(path)]


@pytest.mark.parametrize('failure', [None, 'test_labels', 'test_score', 'checkpoint', 'deadline'])
def test_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None) -> None:
    slots = config.SLOTS if failure is None else config.SLOTS[:2]
    monkeypatch.setattr(config, 'SLOTS', slots)
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict.fromkeys(('train', 'dev', 'test'), 4))
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    monkeypatch.setattr(config, 'CAPS', config.count_caps())
    command = _command(tmp_path, config.recipe())
    identity = cli.source_identity() if failure is None else _PIN
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(identity))
    if failure is not None:
        monkeypatch.setattr(cli, 'source_identity', lambda: _PIN)
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'cpu'})
    monkeypatch.setattr(cli, '_rss', lambda: 0)
    calls: list[tuple[str, str]] = []
    root = tmp_path / 'output'
    active = ''

    class Panels:
        key_audit = _AUDIT

        def panel(self, key_slot: int, rounds: int, split: str) -> _Panel:
            nonlocal active
            active = f'r{rounds}-k{key_slot:02d}'
            done = self.meter.snapshot()['completed_real_blocks']
            assert isinstance(done, int) and done >= 1
            calls.append((active, f'panel:{split}'))
            if active == slots[1] and split == 'test':
                if failure == 'test_labels':
                    raise ValueError('private error detail')
                if failure == 'deadline':
                    raise Stopped('DEADLINE')
            self.meter.reserve('real_blocks', 4)
            self.meter.complete('real_blocks', 4)
            return _Panel(split)

        def __init__(self, meter: Meter) -> None:
            self.meter = meter

    def gate(meter: Meter) -> None:
        calls.append(('', 'kat'))
        meter.reserve('real_blocks', 1)
        meter.complete('real_blocks', 1)

    def measure(labels: Labels, logits: Floats, *, positive_counts: object,
                train_rows: int) -> dict[str, object]:
        assert isinstance(positive_counts, np.ndarray)
        assert np.array_equal(positive_counts, _Panel('train').labels.sum(axis=0))
        assert train_rows == 4
        split = 'test' if (active, 'panel:test') in calls else 'dev'
        calls.append((active, f'score:{split}'))
        if active == slots[1] and split == 'test' and failure == 'test_score':
            raise ValueError('private scorer detail')
        if active == slots[1] and split == 'dev' and failure == 'checkpoint':
            path = root / 'models' / config.RUN_ID / f'{active}.pt'
            original = path.read_bytes()
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        return score.measure(labels, logits, positive_counts=positive_counts, train_rows=train_rows)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        def make(slot: str, arm: dict[str, object]) -> Engine:
            calls.append((slot, 'model'))
            assert set(arm) == {'key_slot', 'rounds'}
            return _Engine(slot, calls)

        # Observe the durable reads independently of the restored engine.
        read_model = RunStore.read_model

        def read(owner: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
            calls.append((ref.removeprefix('model/').removesuffix('.pt'), 'sha'))
            return read_model(owner, ref, digest, max_bytes)

        monkeypatch.setattr(RunStore, 'read_model', read)
        if failure is None:
            from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data, runtime
            from cipher_lab_plugins.direct_block.cube_compare import engine

            monkeypatch.setattr(data, 'production', Panels)
            monkeypatch.setattr(engine, 'configure_runtime', lambda: {})
            monkeypatch.setattr(runtime, 'make_engine', lambda device, slot, arm: make(slot, arm))
            monkeypatch.setattr(training, 'public_kat', gate)
            training.production(meter, store, summary)
        else:
            training.run(meter, store, summary, gate=gate, make_panels=Panels, make=make,
                         measure=measure)

    monkeypatch.setattr(cli, '_execute', execute)
    deadline = (datetime.now(UTC) + timedelta(minutes=1)).isoformat()
    assert main(['run', *command, '--root', str(root), '--run-id', config.RUN_ID,
                 '--deadline-utc', deadline]) == (0 if failure is None else
                                                  3 if failure == 'deadline' else 4)
    if failure == 'checkpoint':
        with pytest.raises(ArtifactError, match='HASH_MISMATCH'):
            read_saved(root, config.RUN_ID)
        raw = root / 'data' / config.RUN_ID / 'run.json'
        saved = json.loads(raw.read_text(encoding='utf-8'))
    else:
        saved = read_saved(root, config.RUN_ID)
    assert saved['status'] == ('SUCCEEDED' if failure is None else
                               'STOPPED' if failure == 'deadline' else 'FAILED')
    assert saved['source'] == identity
    if failure != 'checkpoint':
        assert saved['summary']['key_audit'] == _AUDIT
        assert saved['policy']['real_blocks'] == (97 if failure is None else 25)
        assert saved['recipe']['count_caps']['real_blocks'] == (96 if failure is None else 24)
    assert calls[0] == ('', 'kat')
    cells = saved['summary']['cells']
    assert tuple(cells) == (tuple(sorted(slots)) if failure is None else slots[:1])
    assert set(cells[slots[0]]) == {'dev', 'test', 'panel_audit'}
    audits = cells[slots[0]]['panel_audit']
    assert set(audits) == {'train', 'dev', 'test'}
    for split, audit in audits.items():
        assert audit == {'rows': 4, 'plaintext_sha256': _Panel(split).plaintext_sha256}
    assert calls.count((slots[0], 'panel:test')) == 1
    first = [step for slot, step in calls if slot == slots[0]]
    expected_steps = ['panel:train', 'model', 'sha', 'restore', 'panel:dev', 'score:dev',
                      'sha', 'panel:test', 'score:test', 'sha']
    if failure is None:
        expected_steps = [step for step in expected_steps if not step.startswith('score:')]
    assert first == expected_steps
    assert calls.count((slots[1], 'panel:test')) == (0 if failure == 'checkpoint' else 1)
    assert saved['counts']['completed_optimizer_updates'] == (32 if failure is None else 8)
    assert saved['counts']['completed_forward_rows'] == (
        128 if failure is None else
        28 if failure in ('test_labels', 'checkpoint', 'deadline') else 32)
    if failure != 'checkpoint':
        selected = saved['summary']['arms'][slots[0]]['selected']
        assert selected['epoch'] == 2 and selected['step'] == 4
        assert selected['sha256'] == saved['artifacts'][selected['ref']]['sha256']
    report_dir = root / 'result' / config.RUN_ID
    if failure != 'checkpoint':
        assert (report_dir / 'index.html').is_file()
        provenance = json.loads((report_dir / 'source.json').read_text(encoding='utf-8'))
        assert provenance['run_sha256'] == saved['run_sha256']
    else:
        # Corrupt artifacts fail the saved reader: retain committed cells in
        # run.json, but never render a partial report by bypassing SHA checks.
        assert not list(report_dir.iterdir())
    assert {path.suffix for path in root.rglob('*') if path.is_file()} <= {
        '.json', '.jsonl', '.pt', '.md', '.html',
    }


def test_unified_check_is_stdlib_only(tmp_path: Path) -> None:
    original = Path(__file__).resolve().parents[1]
    repo = tmp_path / 'clean'
    for folder in ('src', 'plugins', 'configs'):
        shutil.copytree(original / folder, repo / folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(original / '.gitignore', repo / '.gitignore')
    working = tmp_path / 'working'
    working.mkdir()
    command = ['--plugin', _PLUGIN, '--config',
               str(repo / 'configs' / 'direct-block-aes128-prediction-frontier.json')]
    script = '''
import sys
from pathlib import Path
sys.path[:0] = [str(Path(sys.argv[1]) / folder) for folder in ('src', 'plugins')]

class Guard:
    def find_spec(self, fullname, *_):
        if fullname.split('.')[0] in {'numpy', 'torch'}:
            raise ImportError(fullname)

sys.meta_path.insert(0, Guard())
from cipher_lab.cli import main
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import cli
assert cli.source_identity()
assert not {'numpy', 'torch', 'cipher_lab.ciphers.aes128'}.intersection(sys.modules)
assert not any('cipher_lab_plugins.direct_block.aes128_prediction_frontier.' + name in
               sys.modules for name in ('data', 'model', 'runtime', 'training', 'score', 'report'))
assert main(['check', *sys.argv[2:]]) == 0
from cipher_lab.artifacts import ArtifactError
archive = Path(cli.__file__).with_name('key_archive.py')
archive.unlink()
try:
    cli.source_identity()
except ArtifactError:
    pass
else:
    raise AssertionError('missing archive implementation admitted')
'''
    completed = subprocess.run([sys.executable, '-B', '-S', '-c', script, str(repo), *command],
                               cwd=working, capture_output=True, text=True, timeout=10,
                               env={**os.environ, 'PYTHONPATH': ''}, check=True)
    result = json.loads(completed.stdout)
    assert result['status'] == 'VALID'
    assert result['recipe']['count_caps'] == {
        'real_blocks': 1_638_400, 'null_words': 0,
        'optimizer_updates': 81_920, 'forward_rows': 21_561_344,
    }
    assert result['recipe']['kat_blocks'] == 1
    assert list(working.iterdir()) == []
    assert not list(repo.rglob('__pycache__'))


def test_real_source_closure_hashes_aes_and_all_plugin_files() -> None:
    repo = Path(__file__).resolve().parents[1]
    identity = cli.source_identity()
    paths = [repo / 'src/cipher_lab/ciphers/aes128.py',
             *(repo / 'plugins' / _PLUGIN.removesuffix('.cli').replace('.', '/')).glob('*.py')]
    for path in paths:
        relative = path.relative_to(repo).as_posix().split('/', 1)[1]
        assert identity[relative] == sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('name', [
    'cipher_lab', 'cipher_lab.ciphers', 'cipher_lab.ciphers.aes128',
    'cipher_lab_plugins', 'cipher_lab_plugins.direct_block', _PLUGIN.removesuffix('.cli'),
    _PLUGIN.removesuffix('cli') + 'data', _PLUGIN.removesuffix('cli') + 'runtime',
    _PLUGIN.removesuffix('cli') + 'key_archive',
    'cipher_lab_plugins.direct_block.fit',
    'cipher_lab_plugins.direct_block.cube_compare.engine',
    'cipher_lab_plugins.direct_block.present_r3_matched.runtime',
    'cipher_lab_plugins.direct_block.present_r3_key_control.runtime',
    'cipher_lab_plugins.innovation1',
    'cipher_lab_plugins.innovation1.present_card_fresh.layout',
])
@pytest.mark.parametrize('shadow', ['loaded', 'finder'])
def test_source_rejects_actual_import_shadow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           name: str, shadow: str) -> None:
    assert cli.source_identity()
    path = tmp_path / 'wrong.py'
    path.write_text('raise AssertionError("must not execute shadow")\n')
    spec = cast(ModuleSpec, spec_from_file_location(name, path))
    if shadow == 'loaded':
        monkeypatch.setitem(sys.modules, name, module_from_spec(spec))
    else:
        monkeypatch.delitem(sys.modules, name, raising=False)

        class Finder:
            def find_spec(self, fullname: str, *args: object) -> ModuleSpec | None:
                return spec if fullname == name else None

        monkeypatch.setattr(sys, 'meta_path', [Finder(), *sys.meta_path])
    with pytest.raises(ArtifactError, match='SOURCE_CHANGED'):
        cli.source_identity()


@pytest.mark.parametrize('audit', [None, {}, {'key_ids': ['K02', 'K01'],
                                            'key_batch_sha256': 'a' * 64},
                                  {**_AUDIT, 'key_raw': 'never public'},
                                  {**_AUDIT, 'key_batch_sha256': 'z' * 64}])
def test_production_requires_exact_public_key_audit_before_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, audit: object,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data
    from cipher_lab_plugins.direct_block.cube_compare import engine

    class Panels:
        key_audit = audit

        def panel(self, *args: object) -> _Panel:
            pytest.fail('labels admitted without valid archive identity')

    monkeypatch.setattr(data, 'production', lambda meter: Panels())
    monkeypatch.setattr(engine, 'configure_runtime', lambda: {})

    def gate(meter: Meter) -> None:
        meter.reserve('real_blocks', 1)
        meter.complete('real_blocks', 1)

    monkeypatch.setattr(training, 'public_kat', gate)
    policy = Policy(2, 60., 60., (datetime.now(UTC) + timedelta(minutes=1)).isoformat(),
                    100, 0, 0, 2**20, 100, 100)
    meter = Meter(policy, Clocks(), lambda: 0)
    store = RunStore.claim(tmp_path, 'audit', output_bytes=2**20, source_supplier=lambda: _PIN)
    summary: dict[str, object] = {}
    with pytest.raises(ValueError, match='key audit'):
        training.production(meter, store, summary)
    assert 'key_audit' not in summary


@pytest.mark.parametrize('failure', ['empty', 'source_after_finalize', 'report_source',
                                   'snapshot', 'finalize'])
def test_owner_terminal_and_report_failures_are_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    command = _command(tmp_path, config.recipe())
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_PIN))
    current = dict(_PIN)
    monkeypatch.setattr(cli, 'source_identity', lambda: current)
    monkeypatch.setattr(cli, '_rss', lambda: 0)
    monkeypatch.setattr(cli, '_device', lambda: {})

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        if failure != 'empty':
            # Use a complete artificial saved matrix; no fitting or labels.
            from test_aes128_prediction_frontier_report import _complete

            fixture = _complete()
            summary.update(cast(dict[str, object], fixture['summary']))
            summary['source_sha256'] = cli.release_source_sha256(_PIN)
            for slot in config.SLOTS:
                store.write_model(slot, b'opaque')
            arms = cast(dict[str, dict[str, object]], summary['arms'])
            for arm in arms.values():
                cast(dict[str, object], arm['selected'])['sha256'] = sha256(b'opaque').hexdigest()
            caps = config.count_caps(kat_blocks=1)
            for kind in ('real_blocks', 'null_words', 'optimizer_updates', 'forward_rows'):
                meter.reserve(kind, caps[kind])
                meter.complete(kind, caps[kind])

    monkeypatch.setattr(cli, '_execute', execute)
    original = RunStore.finalize

    def finalize(store: RunStore, value: object) -> None:
        original(store, cast(dict[str, object], value))
        if failure == 'source_after_finalize':
            current['fixtures/synthetic.py'] = '2' * 64
        if failure == 'finalize':
            raise OSError('private filesystem detail')

    monkeypatch.setattr(RunStore, 'finalize', finalize)
    if failure == 'report_source':
        original_report = cli._report

        def report(saved: dict[str, object]) -> dict[str, bytes]:
            files = original_report(saved)
            current['fixtures/synthetic.py'] = '2' * 64
            return files

        monkeypatch.setattr(cli, '_report', report)
    if failure == 'snapshot':
        def broken(store: RunStore, value: object) -> None:
            raise OSError('private snapshot detail')

        monkeypatch.setattr(RunStore, 'write_snapshot', broken)
    root = tmp_path / 'out'
    code = main(['run', *command, '--root', str(root), '--run-id', config.RUN_ID,
                 '--deadline-utc', (datetime.now(UTC) + timedelta(minutes=1)).isoformat()])
    assert code == 4
    emitted = json.loads(capsys.readouterr().err)
    assert emitted['reason'] == ('SOURCE_CHANGED' if failure in
                                 ('source_after_finalize', 'report_source') else
                                 'WRITE_FAILED' if failure == 'finalize' else
                                 'ADMISSION_FAILED' if failure == 'snapshot' else 'RUNTIME_FAILED')
    saved = read_saved(root, config.RUN_ID)
    assert saved['source'] == _PIN
    assert saved['status'] == ('FAILED' if failure in ('empty', 'snapshot') else 'SUCCEEDED')
    if failure in ('empty', 'snapshot'):
        text = (root / 'result' / config.RUN_ID / 'report.md').read_text()
        assert 'FAILED' in text and '0 / 8' in text
    else:
        assert not list((root / 'result' / config.RUN_ID).iterdir())


@pytest.mark.parametrize('phase', ['ADMISSION', 'PANELS', 'TRAIN', 'FINAL_SAVE',
                                 'BEST_RELOAD', 'CELL_COMMIT'])
@pytest.mark.parametrize('fault', ['oserror', 'artifact', 'media'])
def test_snapshot_failures_never_escape_or_commit_proposed_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str, fault: str,
) -> None:
    monkeypatch.setattr(config, 'SLOTS', config.SLOTS[:1])
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict.fromkeys(('train', 'dev', 'test'), 4))
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    monkeypatch.setattr(config, 'CAPS', config.count_caps())
    command = _command(tmp_path, config.recipe())
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_PIN))
    monkeypatch.setattr(cli, 'source_identity', lambda: _PIN)
    monkeypatch.setattr(cli, '_device', lambda: {})
    monkeypatch.setattr(cli, '_rss', lambda: 0)
    snapshots = RunStore.write_snapshot
    atomic = RunStore._atomic
    triggered = False
    fail_media = False

    def snapshot(store: RunStore, value: object) -> None:
        nonlocal triggered, fail_media
        update = cast(dict[str, object], value)
        summary = cast(dict[str, object], update.get('summary', {}))
        if not triggered and summary.get('phase') == phase:
            triggered = True
            if fault == 'oserror':
                raise OSError('private storage detail')
            if fault == 'artifact':
                raise ArtifactError('WRITE_FAILED')
            fail_media = True
        snapshots(store, update)

    def write(store: RunStore, path: Path, raw: bytes) -> None:
        nonlocal fail_media
        if fail_media:
            fail_media = False
            raise OSError('private media detail')
        atomic(store, path, raw)

    monkeypatch.setattr(RunStore, 'write_snapshot', snapshot)
    monkeypatch.setattr(RunStore, '_atomic', write)

    class Panels:
        key_audit = _AUDIT

        def __init__(self, meter: Meter) -> None:
            self.meter = meter

        def panel(self, key: int, rounds: int, split: str) -> _Panel:
            self.meter.reserve('real_blocks', 4)
            self.meter.complete('real_blocks', 4)
            return _Panel(split)

    def gate(meter: Meter) -> None:
        meter.reserve('real_blocks', 1)
        meter.complete('real_blocks', 1)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(meter, store, summary, gate=gate, make_panels=Panels,
                     make=lambda slot, arm: _Engine(slot, []))

    monkeypatch.setattr(cli, '_execute', execute)
    root = tmp_path / 'out'
    assert main(['run', *command, '--root', str(root), '--run-id', config.RUN_ID,
                 '--deadline-utc', (datetime.now(UTC) + timedelta(minutes=1)).isoformat()]) == 4
    assert triggered
    saved = read_saved(root, config.RUN_ID)
    assert saved['status'] == 'FAILED' and saved['source'] == _PIN
    assert cast(dict[str, object], saved['summary']).get('cells', {}) == {}
