"""Small opaque-engine lifecycle; real fit/RunStore, no scientific execution."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from aes128_stage_fixtures import OPAQUE
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import cli as owner
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import key_archive
from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import cli, config, score, training
from cipher_lab_plugins.direct_block.fit import Engine, Floats, Indices, Labels
from test_aes128_prediction_frontier_cycle import no_science

from cipher_lab.artifacts import ArtifactError, RunStore, _encode, read_saved
from cipher_lab.cli import main
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

pytestmark = pytest.mark.usefixtures('no_science')
assert no_science
_PLUGIN = 'cipher_lab_plugins.direct_block.aes128_stage_diagnostic.cli'
_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def private_poison(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab.ciphers import aes128

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('private archive/cipher access forbidden')

    for module, name in ((key_archive, 'read'), (key_archive, 'prepare'),
                         (aes128, 'initial_layers')):
        monkeypatch.setattr(module, name, forbidden)


class Panel:
    def __init__(self, split: str) -> None:
        self.split = split
        self.labels = np.tile(np.arange(128, dtype=np.uint8) % 2, (4, 1))
        self.inputs = self.labels.astype(np.float32)
        self.plaintext_sha256 = config.PLAINTEXT_SHA256[split]

    def __len__(self) -> int:
        return 4

    def batch(self, indices: Indices) -> tuple[Floats, Labels]:
        return self.inputs[indices], self.labels[indices]


@pytest.mark.parametrize('failure', [None, 'restore', 'identity', 'dev', 'checkpoint', 'source',
                                   'deadline', 'test_score', 'commit', 'oversize'])
def test_target_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict.fromkeys(('train', 'dev', 'test'), 4))
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    # Keep real e20 identities and final epoch, but only 40 artificial updates/fit.
    monkeypatch.setattr(config, 'CAPS', config.count_caps())
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.recipe()))
    identity = cli.source_identity()  # Real canonical source closure, never bypass validator.
    current = dict(identity)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(current))
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(identity))
    monkeypatch.setattr(owner, '_device', lambda: {'device': 'fixture'})
    monkeypatch.setattr(owner, '_rss', lambda: 0)
    calls: list[tuple[str, str]] = []
    active = ''
    phase = ''
    retained: dict[str, Panel] = {}
    root = tmp_path / 'output'
    raw = OPAQUE if failure != 'oversize' else bytes(config.CHECKPOINT_BYTES + 1)
    assert len(OPAQUE) > 2**20

    class Panels:
        key_audit: dict[str, object] = {
            'key_ids': ['K01'], 'key_batch_sha256': config.KEY_BATCH_SHA256}

        def __init__(self, meter: Meter) -> None:
            self.meter = meter

        def panel(self, target: str, split: str) -> Panel:
            nonlocal active, phase
            active, phase = target, split
            assert (target, f'panel:{split}') not in calls
            calls.append((target, f'panel:{split}'))
            if target == 'subbytes' and split == 'test' and failure == 'deadline':
                raise Stopped('DEADLINE')
            self.meter.reserve('real_blocks', 4)
            self.meter.complete('real_blocks', 4)
            panel = Panel(split)
            if split == 'train':
                retained[target] = panel
            return panel

    class FakeEngine:
        def __init__(self, target: str) -> None:
            self.target = target
            self.updates = 0
            self.restored = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            assert not self.restored
            return lambda labels: .5

        def update(self) -> None:
            self.updates += 1  # Artificial counter, NOT an optimizer.

        def dump(self) -> bytes:
            assert self.updates == 40
            return self.target.encode() + b'\0' + raw

        def restore(self, archive: bytes) -> None:
            calls.append((self.target, 'restore'))
            assert archive == self.target.encode() + b'\0' + raw
            if self.target == 'subbytes' and failure in ('restore', 'identity'):
                raise ValueError('bad target archive')
            self.restored = True

        def predict(self, inputs: Floats) -> Floats:
            assert self.restored
            return inputs * np.float32(2) - np.float32(1)

    def gate(meter: Meter) -> None:
        meter.reserve('real_blocks', 3)
        meter.complete('real_blocks', 3)

    def make(target: str, arm: dict[str, object]) -> Engine:
        calls.append((target, 'model'))
        arm.update(checkpoint_identity=f'{config.METHOD}/{target}/e20',
                   model_identity=config.MODEL_IDENTITY, input_bits=128, output_bits=128,
                   parameters=4_017_728, trainable_parameters=4_017_728)
        return FakeEngine(target)

    def measure(labels: Labels, logits: Floats, *, positive_counts: object,
                train_rows: int) -> dict[str, object]:
        calls.append((active, f'score:{phase}'))
        assert train_rows == 4
        if phase == 'train':
            assert labels is retained[active].labels
        if active == 'subbytes' and phase == 'dev':
            if failure == 'dev':
                return {}
            if failure == 'source':
                current['fixtures/source_changed.py'] = 'f' * 64
            if failure == 'checkpoint':
                model = root / 'models' / config.RUN_ID / 'subbytes.pt'
                model.write_bytes(b'corrupt archive')
        if active == 'subbytes' and phase == 'test' and failure == 'test_score':
            return {}
        return score.measure(labels, logits, positive_counts=positive_counts, train_rows=train_rows)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(meter, store, summary, gate=gate, make_panels=Panels,
                     make=make, measure=measure)

    if failure is None:
        from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import data, runtime
        from cipher_lab_plugins.direct_block.cube_compare import engine

        run = training.run

        def observed_run(meter: Meter, store: RunStore, summary: dict[str, object], *,
                         gate: Callable[[Meter], None],
                         make_panels: Callable[[Meter], training.Panels],
                         make: Callable[[str, dict[str, object]], Engine]) -> None:
            run(meter, store, summary, gate=gate, make_panels=make_panels,
                make=make, measure=measure)

        monkeypatch.setattr(training, 'run', observed_run)
        monkeypatch.setattr(training, 'public_kat', gate)
        monkeypatch.setattr(data, 'production', Panels)
        monkeypatch.setattr(runtime, 'make_engine', lambda device, target, arm: make(target, arm))
        monkeypatch.setattr(engine, 'configure_runtime', lambda: {'artificial': True})
    else:
        monkeypatch.setattr(cli, '_execute', execute)
    read = RunStore.read_model

    def read_model(store: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
        assert max_bytes == config.CHECKPOINT_BYTES
        calls.append((Path(ref).stem, 'sha'))
        return read(store, ref, digest, max_bytes)

    monkeypatch.setattr(RunStore, 'read_model', read_model)
    snapshot = RunStore.write_snapshot
    encoded: list[int] = []

    def save(store: RunStore, value: dict[str, object]) -> None:
        summary = cast(dict[str, object], value['summary'])
        assert summary['method'] == config.METHOD
        assert summary['model_identity'] == config.MODEL_IDENTITY
        if summary['phase'] == 'CELL_COMMIT':
            cells = cast(dict[str, object], summary['cells'])
            encoded.append(len(_encode({'cells': cells})))
            if failure == 'commit' and len(cells) == 2:
                raise OSError('fixture storage fault')
        snapshot(store, value)

    monkeypatch.setattr(RunStore, 'write_snapshot', save)
    command = ['run', '--plugin', _PLUGIN, '--config', str(path), '--root', str(root),
               '--run-id', config.RUN_ID, '--deadline-utc',
               (datetime.now(UTC) + timedelta(minutes=1)).isoformat()]
    assert main(command) == (0 if failure is None else 3 if failure == 'deadline' else 4)
    if failure == 'checkpoint':
        with pytest.raises(ArtifactError):
            read_saved(root, config.RUN_ID)
        saved = json.loads((root / 'data' / config.RUN_ID / 'run.json').read_text())
    else:
        saved = read_saved(root, config.RUN_ID)
    summary = cast(dict[str, object], saved['summary'])
    cells = cast(dict[str, object], summary['cells'])
    assert set(cells) == (set(config.TARGETS) if failure is None else
                          set() if failure == 'oversize' else {'initial_ark'})
    if failure != 'oversize':
        assert [name for target, name in calls if target == 'initial_ark'] == [
            'panel:train', 'model', 'sha', 'restore', 'score:train', 'panel:dev', 'score:dev',
            'sha', 'panel:test', 'score:test', 'sha']
    if failure in ('restore', 'identity', 'dev', 'checkpoint', 'source', 'oversize'):
        assert ('subbytes', 'panel:test') not in calls
    if failure is None:
        counts = cast(dict[str, object], saved['counts'])
        assert counts['completed_optimizer_updates'] == counts['attempted_optimizer_updates'] == 80
        assert counts['completed_forward_rows'] == counts['attempted_forward_rows'] == 184
        assert counts['completed_real_blocks'] == counts['attempted_real_blocks'] == 27
        assert max(encoded) < 131072
        for target in config.TARGETS:
            assert set(cast(dict[str, object], cells[target])) == {
                'train', 'dev', 'test', 'panel_audit'}
            assert len((root / 'models' / config.RUN_ID / f'{target}.pt').read_bytes()) > 2**20
    reports = root / 'result' / config.RUN_ID
    if failure not in ('checkpoint', 'source'):
        text = (reports / 'report.md').read_text()
        assert f'{len(cells)} / 2' in text
        provenance = json.loads((reports / 'source.json').read_text())
        assert provenance['run_sha256'] == saved['run_sha256']


def test_clean_stdlib_check_and_required_sources(tmp_path: Path) -> None:
    repo = tmp_path / 'clean'
    for folder in ('src', 'plugins', 'configs'):
        shutil.copytree(_ROOT / folder, repo / folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(_ROOT / '.gitignore', repo / '.gitignore')
    working = tmp_path / 'cwd'
    working.mkdir()
    script = '''
import sys
from pathlib import Path
sys.path[:0] = [str(Path(sys.argv[1]) / n) for n in ('src', 'plugins')]
class Guard:
    def find_spec(self, name, *_):
        if name.split('.')[0] in {'torch', 'numpy'}: raise AssertionError(name)
sys.meta_path.insert(0, Guard())
from cipher_lab.cli import main
from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import cli
identity = cli.source_identity()
for stem in ('runtime', 'training', 'cli', 'report', 'reference', 'data', 'score'):
    assert 'cipher_lab_plugins/direct_block/aes128_stage_diagnostic/' + stem + '.py' in identity
assert 'cipher_lab_plugins/direct_block/aes128_routed_lstm/model.py' in identity
assert not {'torch', 'numpy', 'cipher_lab.ciphers.aes128'}.intersection(sys.modules)
assert main(['check', '--plugin', sys.argv[2], '--config', sys.argv[3]]) == 0
from cipher_lab.artifacts import ArtifactError
Path(cli.__file__).with_name('training.py').unlink()
try: cli.source_identity()
except ArtifactError: pass
else: raise AssertionError('missing trainer admitted')
'''
    result = subprocess.run([sys.executable, '-B', '-S', '-c', script, str(repo), _PLUGIN,
                             str(repo / 'configs/direct-block-aes128-stage-diagnostic.json')],
                            cwd=working, env={**os.environ, 'PYTHONPATH': ''},
                            capture_output=True, text=True, timeout=20, check=True)
    assert json.loads(result.stdout) == {'status': 'VALID', 'recipe': config.recipe()}
    assert list(working.iterdir()) == []
    assert not list(repo.rglob('__pycache__'))


@pytest.mark.parametrize('stem', ['training', 'report', 'reference'])
@pytest.mark.parametrize('shadow', ['loaded', 'finder'])
def test_new_source_origins_checked_before_scanner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stem: str, shadow: str,
) -> None:
    from cipher_lab_plugins.direct_block import source

    assert cli.source_identity()
    name = _PLUGIN.removesuffix('cli') + stem
    path = tmp_path / 'shadow.py'
    path.write_text('raise AssertionError("never execute")\n')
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
        pytest.fail('source scanner executed before origin validation')

    monkeypatch.setattr(source, 'source_identity', forbidden)
    with pytest.raises(ArtifactError, match='SOURCE_CHANGED'):
        cli.source_identity()


def test_public_gate_three_blocks_using_only_public_fake_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cipher_lab.ciphers import aes128

    calls: list[str] = []

    def original(points: object, key: bytes, rounds: tuple[int, ...]) -> dict[int, object]:
        calls.append('original')
        answers = ('40bfabf406ee4d3042ca6b997a5c5816', 'f265e8d51fd2397bc3b9976d9076505c',
                   'fdf37cdb4b0c8c1bf7fcd8e94aa9bbf8', 'acd1ec9ca242e2c31f690f7ab704b90f',
                   'a2616e5f44a54d39c029e20092b764e9', '3ad77bb40d7a3660a89ecaf32466ef97')
        return {r: np.frombuffer(bytes.fromhex(v), dtype=np.uint8).reshape(1, 16)
                for r, v in zip(rounds, answers, strict=True)}

    def initial(points: object, key: bytes) -> dict[str, object]:
        calls.append('initial')
        return {t: np.frombuffer(bytes.fromhex(v), dtype=np.uint8).reshape(1, 16)
                for t, v in zip(config.TARGETS, ('40bfabf406ee4d3042ca6b997a5c5816',
                                               '090862bf6f28e3042c747feeda4a6a47'), strict=True)}

    monkeypatch.setattr(aes128, 'encrypt_prefixes', original)
    monkeypatch.setattr(aes128, 'initial_layers', initial)
    policy = Policy(2, 60., 60., (datetime.now(UTC) + timedelta(minutes=1)).isoformat(),
                    3, 0, 0, 2**20, 0, 0)
    meter = Meter(policy, Clocks(), lambda: 0)
    training.public_kat(meter)
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 3
    assert calls == ['original', 'initial', 'initial']
