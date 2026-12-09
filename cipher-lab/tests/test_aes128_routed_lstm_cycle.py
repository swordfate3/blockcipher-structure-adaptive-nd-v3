"""Artificial lifecycle only: no cipher, private archive, or optimizer execution."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import cast

import pytest
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import cli as owner
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import config as original
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data, key_archive, training
from cipher_lab_plugins.direct_block.aes128_routed_lstm import cli, config, runtime
from cipher_lab_plugins.direct_block.cube_compare import engine
from cipher_lab_plugins.direct_block.fit import Engine, Floats
from test_aes128_prediction_frontier_cycle import _AUDIT, _PIN, _Engine, _Panel, no_science

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.cli import main
from cipher_lab.execution import Meter

# Reuse the old test-only scientific poison, not any production global substitution.
pytestmark = pytest.mark.usefixtures('no_science')
assert no_science
_PLUGIN = 'cipher_lab_plugins.direct_block.aes128_routed_lstm.cli'
_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_private_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('private archive access forbidden')

    monkeypatch.setattr(key_archive, 'read', forbidden)
    monkeypatch.setattr(key_archive, 'prepare', forbidden)


def test_clean_stdlib_check_and_exact_recipe(tmp_path: Path) -> None:
    repo = tmp_path / 'clean'
    for folder in ('src', 'plugins', 'configs'):
        shutil.copytree(_ROOT / folder, repo / folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(_ROOT / '.gitignore', repo / '.gitignore')
    working = tmp_path / 'working'
    working.mkdir()
    script = '''
import sys
from pathlib import Path
sys.path[:0] = [str(Path(sys.argv[1]) / name) for name in ('src', 'plugins')]
class Guard:
    def find_spec(self, name, *_):
        if name.split('.')[0] in {'numpy', 'torch'}:
            raise AssertionError(name)
sys.meta_path.insert(0, Guard())
from cipher_lab.cli import main
from cipher_lab_plugins.direct_block.aes128_routed_lstm import cli
identity = cli.source_identity()
for name in ('__init__', 'geometry', 'model', 'runtime', 'config', 'cli', 'report'):
    assert 'cipher_lab_plugins/direct_block/aes128_routed_lstm/' + name + '.py' in identity
assert 'cipher_lab_plugins/direct_block/routed_lstm/model.py' in identity
assert not {'numpy', 'torch', 'cipher_lab.ciphers.aes128'}.intersection(sys.modules)
assert not any('aes128_routed_lstm.' + name in key for key in sys.modules
               for name in ('model', 'runtime', 'report'))
assert main(['check', '--plugin', sys.argv[2], '--config', sys.argv[3]]) == 0
from cipher_lab.artifacts import ArtifactError
Path(cli.__file__).with_name('model.py').unlink()
try:
    cli.source_identity()
except ArtifactError:
    pass
else:
    raise AssertionError('missing required implementation admitted')
'''
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, str(repo), _PLUGIN,
         str(repo / 'configs/direct-block-aes128-routed-lstm.json')], cwd=working,
        env={**os.environ, 'PYTHONPATH': ''}, capture_output=True, text=True, timeout=15,
        check=True,
    )
    payload = json.loads(result.stdout)
    recipe = config.recipe()
    assert payload == {'status': 'VALID', 'recipe': recipe}
    path = _ROOT / 'configs/direct-block-aes128-routed-lstm.json'
    assert recipe == json.loads(path.read_text())
    assert recipe['run_id'] == 'innovation2-aes128-routed-lstm-20261209'
    assert recipe['method'] == 'direct-block-aes128-routed-lstm-v1'
    assert recipe['source_pin_env'] == 'AES128_ROUTED_LSTM_SOURCE_SHA256'
    assert recipe['checkpoint_bytes'] == 33_554_432
    assert recipe['model_identity'] == config.MODEL_IDENTITY
    wiring = recipe['wiring_sha256']
    assert isinstance(wiring, str) and wiring in config.MODEL_IDENTITY
    changed = {'run_id', 'method', 'source_pin_env', 'checkpoint_bytes', 'architecture',
               'model_identity', 'wiring_sha256', 'authorization'}
    assert {k: v for k, v in recipe.items() if k not in changed} == {
        k: v for k, v in original.recipe().items() if k not in changed}
    assert list(working.iterdir()) == []
    assert not list(repo.rglob('__pycache__'))


@pytest.mark.parametrize('name', [
    _PLUGIN, _PLUGIN.removesuffix('cli') + 'model',
    _PLUGIN.removesuffix('cli') + 'geometry',
    'cipher_lab_plugins.direct_block.routed_lstm.model',
])
@pytest.mark.parametrize('shadow', ['loaded', 'finder'])
def test_required_origins_checked_before_scanner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, shadow: str,
) -> None:
    from cipher_lab_plugins.direct_block import source

    identity = cli.source_identity()
    assert identity
    path = tmp_path / 'shadow.py'
    path.write_text('raise AssertionError("must not execute")\n')
    spec = cast(ModuleSpec, spec_from_file_location(name, path))
    if shadow == 'loaded':
        monkeypatch.setitem(sys.modules, name, module_from_spec(spec))
    else:
        monkeypatch.delitem(sys.modules, name, raising=False)

        class Finder:
            def find_spec(self, fullname: str, *args: object) -> ModuleSpec | None:
                return spec if fullname == name else None

        monkeypatch.setattr(sys, 'meta_path', [Finder(), *sys.meta_path])

    def forbidden() -> dict[str, str]:
        pytest.fail('scanner ran before required origin verification')

    monkeypatch.setattr(source, 'source_identity', forbidden)
    with pytest.raises(ArtifactError, match='SOURCE_CHANGED'):
        cli.source_identity()


@pytest.mark.parametrize('failure', [None, 'checkpoint', 'source', 'restore', 'dev',
                                   'test_labels', 'deadline', 'large_archive'])
def test_lstm_entry_reuses_artificial_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None,
) -> None:
    # The shared frozen science defaults change ONLY inside this fixture.
    slots = original.SLOTS[:2]
    monkeypatch.setattr(original, 'SLOTS', slots)
    monkeypatch.setattr(original, 'SPLIT_ROWS', dict.fromkeys(('train', 'dev', 'test'), 4))
    monkeypatch.setattr(original, 'EPOCHS', 2)
    monkeypatch.setattr(original, 'BATCH_SIZE', 2)
    monkeypatch.setattr(original, 'CAPS', original.count_caps())
    command = tmp_path / 'config.json'
    command.write_text(json.dumps(config.recipe()))
    current = dict(_PIN)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(current))
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_PIN))
    monkeypatch.setattr(owner, '_device', lambda: {'device': 'fixture'})
    monkeypatch.setattr(owner, '_rss', lambda: 0)
    monkeypatch.setattr(engine, 'configure_runtime', lambda: {'artificial': True})
    calls: list[tuple[str, str]] = []
    root = tmp_path / 'output'
    success = failure in (None, 'large_archive')
    opaque = b'\x5a' * (original.CHECKPOINT_BYTES + 1)
    assert original.CHECKPOINT_BYTES < len(opaque) <= config.CHECKPOINT_BYTES

    class Panels:
        key_audit = _AUDIT

        def __init__(self, meter: Meter) -> None:
            self.meter = meter

        def panel(self, key: int, rounds: int, split: str) -> _Panel:
            slot = f'r{rounds}-k{key:02d}'
            calls.append((slot, f'panel:{split}'))
            if slot == slots[1] and split == 'test':
                if failure == 'test_labels':
                    raise ValueError('private detail')
                if failure == 'deadline':
                    from cipher_lab.execution import Stopped

                    raise Stopped('DEADLINE')
            self.meter.reserve('real_blocks', 4)
            self.meter.complete('real_blocks', 4)
            return _Panel(split)

    def gate(meter: Meter) -> None:
        meter.reserve('real_blocks', 1)
        meter.complete('real_blocks', 1)

    class FakeEngine(_Engine):
        def dump(self) -> bytes:
            raw = super().dump()
            return opaque if failure == 'large_archive' else raw

        def restore(self, raw: bytes) -> None:
            if self.slot == slots[1] and failure == 'restore':
                raise ValueError('bad archive identity')
            if failure == 'large_archive':
                assert raw == opaque
                super().restore(f'{self.slot}:4'.encode('ascii'))
            else:
                super().restore(raw)

    def make(device: object, slot: str, arm: dict[str, object]) -> Engine:
        calls.append((slot, 'lstm-engine'))
        arm['checkpoint_identity'] = f'{config.METHOD}/{slot}/e20'
        return FakeEngine(slot, calls)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('old MLP production was selected')

    monkeypatch.setattr(training, 'production', forbidden)
    monkeypatch.setattr(training, 'public_kat', gate)
    monkeypatch.setattr(data, 'production', Panels)
    monkeypatch.setattr(runtime, 'make_engine', make)
    old_read = RunStore.read_model

    def read(store: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
        assert max_bytes == config.CHECKPOINT_BYTES
        calls.append((Path(ref).stem, 'sha'))
        return old_read(store, ref, digest, max_bytes)

    monkeypatch.setattr(RunStore, 'read_model', read)
    old_predict = training._predict

    def predict(panel: training.Panel, selected: Engine, batch: int, meter: Meter) -> Floats:
        fake = cast(FakeEngine, selected)
        split = 'test' if (fake.slot, 'panel:test') in calls else 'dev'
        calls.append((fake.slot, f'score:{split}'))
        if fake.slot == slots[1] and split == 'dev' and failure == 'dev':
            raise ValueError('invalid DEV')
        result = old_predict(panel, selected, batch, meter)
        if fake.slot == slots[1] and split == 'dev':
            if failure == 'checkpoint':
                path = root / 'models' / config.RUN_ID / f'{fake.slot}.pt'
                raw = path.read_bytes()
                path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
            if failure == 'source':
                current['fixtures/synthetic.py'] = '2' * 64
        return result

    monkeypatch.setattr(training, '_predict', predict)
    old_snapshot = RunStore.write_snapshot
    snapshots: list[str] = []

    def snapshot(store: RunStore, value: dict[str, object]) -> None:
        summary = cast(dict[str, object], value['summary'])
        assert summary['model_identity'] == config.MODEL_IDENTITY
        assert summary['method'] == config.METHOD
        snapshots.append(str(summary['phase']))
        old_snapshot(store, value)

    monkeypatch.setattr(RunStore, 'write_snapshot', snapshot)
    deadline = (datetime.now(UTC) + timedelta(minutes=1)).isoformat()
    code = main(['run', '--plugin', _PLUGIN, '--config', str(command), '--root', str(root),
                 '--run-id', config.RUN_ID, '--deadline-utc', deadline])
    assert code == (0 if success else 3 if failure == 'deadline' else 4)
    assert snapshots[0] == 'ADMISSION'
    if failure == 'checkpoint':
        with pytest.raises(ArtifactError, match='HASH_MISMATCH'):
            read_saved(root, config.RUN_ID)
        saved = json.loads((root / 'data' / config.RUN_ID / 'run.json').read_text())
    else:
        saved = read_saved(root, config.RUN_ID)
    summary = saved['summary']
    assert saved['source'] == _PIN
    assert saved['status'] == ('SUCCEEDED' if success else
                               'STOPPED' if failure == 'deadline' else 'FAILED')
    if failure == 'checkpoint':
        # RunStore's immutable fallback intentionally drops arbitrary identity fields.
        # The LSTM report must refuse it, never infer identity from the new path/title.
        from cipher_lab_plugins.direct_block.aes128_routed_lstm import report

        with pytest.raises(ValueError, match='identity'):
            report.report_files({**saved, 'run_ref': f'data/{config.RUN_ID}/run.json',
                                 'run_sha256': 'a' * 64})
    else:
        assert summary['model_identity'] == config.MODEL_IDENTITY
        assert summary['method'] == config.METHOD
    assert list(summary['cells']) == (list(slots) if success else list(slots[:1]))
    if failure == 'large_archive':
        from hashlib import sha256

        for slot in slots:
            ref = f'model/{slot}.pt'
            assert saved['artifacts'][ref]['bytes'] == len(opaque)
            assert saved['artifacts'][ref]['sha256'] == sha256(opaque).hexdigest()
            assert (root / 'models' / config.RUN_ID / f'{slot}.pt').read_bytes() == opaque
            assert summary['arms'][slot]['best_reloaded'] is True
            assert calls.count((slot, 'restore')) == 1
            assert calls.count((slot, 'sha')) == 3
    first = [step for slot, step in calls if slot == slots[0]]
    assert first == ['panel:train', 'lstm-engine', 'sha', 'restore', 'panel:dev', 'score:dev',
                     'sha', 'panel:test', 'score:test', 'sha']
    assert calls.count((slots[1], 'panel:test')) == (0 if failure in
                                                  ('checkpoint', 'source', 'restore', 'dev') else 1)
    reports = root / 'result' / config.RUN_ID
    if failure in ('checkpoint', 'source'):
        assert list(reports.iterdir()) == []
    else:
        text = (reports / 'report.md').read_text()
        assert 'LSTM' in text and 'MLP' not in text
        provenance = json.loads((reports / 'source.json').read_text())
        assert provenance['run_sha256'] == saved['run_sha256']


@pytest.mark.parametrize('failure', ['wrong_identity', 'empty', 'source_after_finalize',
                                   'report_source', 'snapshot', 'finalize'])
def test_lstm_owner_terminal_report_and_identity_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    from test_aes128_routed_lstm_report import _lstm_saved

    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.recipe()))
    current = dict(_PIN)
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_PIN))
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(current))
    monkeypatch.setattr(owner, '_rss', lambda: 0)
    monkeypatch.setattr(owner, '_device', lambda: {})

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        if failure == 'empty':
            return
        fixture = _lstm_saved()
        summary.update(cast(dict[str, object], fixture['summary']))
        summary['source_sha256'] = cli.release_source_sha256(_PIN)
        from hashlib import sha256

        arms = cast(dict[str, dict[str, object]], summary['arms'])
        digest = sha256(b'opaque fixture').hexdigest()
        for slot, arm in arms.items():
            store.write_model(slot, b'opaque fixture')
            cast(dict[str, object], arm['selected'])['sha256'] = digest
        caps = original.count_caps(kat_blocks=1)
        for kind in ('real_blocks', 'null_words', 'optimizer_updates', 'forward_rows'):
            # Meter evidence only, not real computations or optimizer steps.
            meter.reserve(kind, caps[kind])
            meter.complete(kind, caps[kind])
        if failure == 'wrong_identity':
            summary['model_identity'] = 'MLP'

    monkeypatch.setattr(cli, '_execute', execute)
    old_finalize = RunStore.finalize

    def finalize(store: RunStore, value: dict[str, object]) -> None:
        old_finalize(store, value)
        if failure == 'source_after_finalize':
            current['fixtures/synthetic.py'] = '2' * 64
        if failure == 'finalize':
            raise OSError('private filesystem detail')

    monkeypatch.setattr(RunStore, 'finalize', finalize)
    if failure == 'report_source':
        old_report = cli._report

        def report(saved: dict[str, object]) -> dict[str, bytes]:
            files = old_report(saved)
            current['fixtures/synthetic.py'] = '2' * 64
            return files

        monkeypatch.setattr(cli, '_report', report)
    if failure == 'snapshot':
        def broken(store: RunStore, value: dict[str, object]) -> None:
            raise OSError('private snapshot detail')

        monkeypatch.setattr(RunStore, 'write_snapshot', broken)
    root = tmp_path / 'out'
    assert main(['run', '--plugin', _PLUGIN, '--config', str(path), '--root', str(root),
                 '--run-id', config.RUN_ID, '--deadline-utc',
                 (datetime.now(UTC) + timedelta(minutes=1)).isoformat()]) == 4
    saved = read_saved(root, config.RUN_ID)
    summary = cast(dict[str, object], saved['summary'])
    assert saved['source'] == _PIN
    assert summary['model_identity'] == ('MLP' if failure == 'wrong_identity'
                                         else config.MODEL_IDENTITY)
    reports = root / 'result' / config.RUN_ID
    if failure in ('empty', 'snapshot'):
        assert saved['status'] == 'FAILED'
        assert '0 / 8' in (reports / 'report.md').read_text()
    else:
        assert list(reports.iterdir()) == []
        assert saved['status'] == ('FAILED' if failure == 'wrong_identity' else 'SUCCEEDED')


def test_lstm_production_rejects_missing_key_audit_before_any_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cipher_lab.config import Policy
    from cipher_lab.execution import Clocks

    class Panels:
        def panel(self, *args: object) -> _Panel:
            pytest.fail('labels admitted without public key identity')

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
    with pytest.raises(ValueError, match='key audit'):
        cli._execute(meter, store, {})
