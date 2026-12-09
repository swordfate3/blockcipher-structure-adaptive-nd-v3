"""Task B checks with synthetic Card inputs and a fake fitting cycle."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.fit import Floats, Indices, Labels
from cipher_lab_plugins.direct_block.present_r3_r7_screen_sharedm_1m import runtime as shared
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import cli as r7_cli
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import config as r7_config
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import report as r7_report
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import runtime as r7_runtime
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import score
from cipher_lab_plugins.direct_block.present_r3_state_pair_r10 import (
    cli,
    config,
    data,
    replay,
    runtime,
)
from cipher_lab_plugins.direct_block.present_r45_transfer import cli as owner
from cipher_lab_plugins.direct_block.skinny_r3_xor.cli import release_source_sha256
from cipher_lab_plugins.innovation1.present_card_fresh import model
from cipher_lab_plugins.innovation1.source import no_reparse
from torch import Tensor, nn

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / 'configs/direct-block-present-r3-state-pair-r10.json'
_PACKAGE = 'cipher_lab_plugins.direct_block.present_r3_state_pair_r10'
_SOURCE = {'fixture/owner.py': 'a' * 64}
_SIZES = {'train': 6, 'dev': 4, 'test': 8}


def test_frozen_recipe() -> None:
    recipe = config.recipe()
    assert json.loads(_CONFIG.read_text(encoding='utf-8')) == recipe
    assert config.METHOD == 'direct-block-present80-r3-state-pair-r10-v1'
    assert config.RUN_ID == 'innovation2-present-r3-state-pair-r10-20261209'
    assert config.SOURCE_PIN_ENV == 'PRESENT_R3_STATE_PAIR_R10_SOURCE_SHA256'
    assert config.ROUNDS == recipe['rounds'] == 10
    assert 'C10 bits' in str(recipe['classifier_input'])
    assert 'K11-whitened R10' in str(recipe['state_pairing'])
    assert config.CAPS == {'optimizer_updates': 78_160, 'forward_rows': 20_647_456,
                           'real_blocks': 2_721_208, 'null_words': 0}
    assert config.work_caps() == r7_config.work_caps()
    previous = r7_config.recipe()
    allowed = {'method', 'run_id', 'rounds', 'state_pairing', 'classifier_input', 'source_pin_env'}
    assert {k for k in previous if recipe[k] != previous[k]} == allowed
    assert recipe.keys() - previous.keys() == {'r7_reference'}
    reference = cast(dict[str, object], recipe['r7_reference'])
    assert set(reference) == {'run_id', 'run_sha256', 'test_state_pair_sha256', 'arms'}
    assert reference['run_id'] == r7_config.RUN_ID
    assert reference['run_sha256'] == (
        '388a9b2150036b45e37b2a3e650e51b8992070b7db9afa5b8563bfc06c778b09')
    assert reference['test_state_pair_sha256'] == (
        '71caac2f6b8f24cda7b39d9c190e63a3007e0e3f92d75f65e0ce5b66775649a5')
    arms = cast(dict[str, dict[str, object]], reference['arms'])
    assert set(arms) == set(config.SLOTS)
    for slot, correct, bce in (('true', 65075, .0322297589219578),
                               ('predicted', 65074, .031533523112124755)):
        metrics = arms[slot]
        assert score.valid_metrics(metrics, 65_536) == metrics
        assert (metrics['correct'], metrics['accuracy'], metrics['bce']) == (
            correct, correct / 65_536, bce)
    arms['true']['bce'] = 0
    fresh = cast(dict[str, dict[str, dict[str, object]]], config.recipe()['r7_reference'])
    assert fresh['arms']['true']['bce'] == .0322297589219578


def test_check_is_stdlib_only(tmp_path: Path) -> None:
    script = (
        'import sys\n'
        'from cipher_lab.plugin_cli import dispatch\n'
        'assert dispatch(sys.argv[1:]) == 0\n'
        f'from {_PACKAGE} import cli\n'
        'assert cli.source_identity()\n'
        "assert not {'numpy', 'torch', 'cipher_lab.ciphers.present_resume10'}.intersection(\n"
        '    sys.modules)\n'
        f"assert not any('{_PACKAGE}.' + name in sys.modules for name in "
        "('replay', 'data', 'runtime', 'report'))\n"
    )
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, '--plugin', f'{_PACKAGE}.cli',
         'check', '--config', str(_CONFIG)], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(
            (str(_ROOT / 'src'), str(_ROOT / 'plugins')))),
        capture_output=True, text=True, check=False, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['status'] == 'VALID'
    assert not list(tmp_path.iterdir())


def test_source_closure() -> None:
    plugin_root = _ROOT / 'plugins'
    folder = plugin_root / _PACKAGE.replace('.', '/')
    names = ('__init__', 'config', 'cli', 'replay', 'runtime', 'data', 'report')
    paths = [folder / f'{name}.py' for name in names]
    added = {path.relative_to(plugin_root).as_posix():
             sha256(no_reparse(path).read_bytes()).hexdigest() for path in paths}
    core = _ROOT / 'src/cipher_lab/ciphers/present_resume10.py'
    added[f'{_ROOT.name}/{core.relative_to(_ROOT).as_posix()}'] = (
        sha256(no_reparse(core).read_bytes()).hexdigest())
    inherited = r7_cli.source_identity()
    assert len(added) == 8 and not added.keys() & inherited.keys()
    assert cli.source_identity() == inherited | added


@pytest.mark.parametrize('shadow', [
    'core', 'ciphers', 'loaded-ciphers', 'leaf-finder', 'loaded-leaf', 'invalid-leaf-file',
    'invalid-leaf-spec', 'missing-leaf',
])
def test_run_rejects_shadowed_core_before_science(tmp_path: Path, shadow: str) -> None:
    package = tmp_path / 'ciphers'
    package.mkdir()
    for filename in ('__init__.py', 'present_resume10.py'):
        (package / filename).write_text('raise AssertionError("shadow imported")\n')
    script = f'''
import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import cipher_lab
from {_PACKAGE} import cli, config
os.environ[config.SOURCE_PIN_ENV] = cli.release_source_sha256(cli.source_identity())
leaf = 'cipher_lab.ciphers.present_resume10'
assert leaf not in sys.modules
shadow = sys.argv[1]
if shadow == 'core':
    cipher_lab.__file__ = str(Path.cwd() / 'ciphers/__init__.py')
elif shadow == 'ciphers':
    cipher_lab.__path__.insert(0, str(Path.cwd()))
elif shadow == 'loaded-ciphers':
    import cipher_lab.ciphers
    cipher_lab.ciphers.__path__.insert(0, str(Path.cwd() / 'ciphers'))
else:
    wrong = spec_from_file_location(leaf, Path.cwd() / 'ciphers/present_resume10.py')
    expected = Path(cipher_lab.__file__).parent / 'ciphers/present_resume10.py'
    correct = spec_from_file_location(leaf, expected)
    if shadow == 'leaf-finder':
        class ShadowLeaf:
            def find_spec(self, name, path=None, target=None):
                return wrong if name == leaf else None

        sys.meta_path.insert(0, ShadowLeaf())
    elif shadow == 'loaded-leaf':
        sys.modules[leaf] = module_from_spec(wrong)
    elif shadow == 'invalid-leaf-file':
        module = module_from_spec(correct)
        module.__file__ = object()
        sys.modules[leaf] = module
    elif shadow == 'invalid-leaf-spec':
        module = module_from_spec(correct)
        module.__spec__ = None
        sys.modules[leaf] = module
    else:
        assert shadow == 'missing-leaf'
        sys.modules[leaf] = None
assert cli.main(['run']) == 4
assert not {{'numpy', 'torch', '{_PACKAGE}.replay'}}.intersection(sys.modules)
'''
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, shadow], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(
            (str(_ROOT / 'src'), str(_ROOT / 'plugins')))),
        capture_output=True, text=True, check=False, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stderr) == {'status': 'FAILED', 'reason': 'SOURCE_CHANGED'}


@pytest.mark.parametrize(('pin', 'reason'), [
    (None, 'SOURCE_PIN_MISSING'), ('invalid', 'SOURCE_PIN_INVALID'), ('0' * 64, 'SOURCE_CHANGED'),
])
def test_source_pin_precedes_claim(monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str],
                                   pin: str | None, reason: str) -> None:
    if pin is None:
        monkeypatch.delenv(config.SOURCE_PIN_ENV, raising=False)
    else:
        monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(_SOURCE))
    monkeypatch.setattr(owner, '_run_owned', lambda *a, **kw: pytest.fail('unexpected claim'))
    assert cli.main(['run']) == 4
    assert json.loads(capsys.readouterr().err)['reason'] == reason


def test_card_uses_fixed_public_rounds(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    bits = torch.zeros((4, 1, 2, 64), dtype=torch.float32)

    def forward(self: model.CardM, inputs: Tensor, public: Tensor, *, rounds: int) -> Tensor:
        assert inputs is bits and public.shape == (13,)
        seen.append(rounds)
        return inputs.new_full((len(inputs), 1), rounds)

    monkeypatch.setattr(model.CardM, 'forward', forward)
    default = model.build(seed=73)
    explicit = model.build(seed=73, rounds=7)
    r10 = model.build(seed=73, rounds=10)
    assert torch.equal(default(bits), explicit(bits))
    assert r10(bits).eq(10).all()
    assert seen == [7, 7, 10]
    assert all(torch.equal(tensor, r10.state_dict()[name])
               for name, tensor in default.state_dict().items())
    with pytest.raises(AttributeError):
        setattr(r10, 'rounds', 7)
    with pytest.raises(ValueError, match='CARD_ROUNDS'):
        model.build(rounds=9)


def test_runtime_binds_checkpoint_identities(monkeypatch: pytest.MonkeyPatch) -> None:
    def optimizer(parameters: Iterable[nn.Parameter], **options: object) -> object:
        assert sum(p.numel() for p in parameters) == 1_087_234
        assert options == config.optimizer_options()
        return SimpleNamespace(state={})

    monkeypatch.setattr(torch.optim, 'RMSprop', optimizer)
    assert (runtime.device, runtime.configure, runtime.load_predictor) == (
        shared.device, shared.configure, shared.load_predictor)
    cpu = torch.device('cpu')
    true_arm: dict[str, object] = {}
    predicted_arm: dict[str, object] = {}
    true = runtime.make_engine(cpu, 'true', true_arm)
    predicted = runtime.make_engine(cpu, 'predicted', predicted_arm)
    previous = r7_runtime.make_engine(cpu, 'true', {})
    assert cast(model.Classifier, true._model).rounds == 10
    assert cast(model.Classifier, predicted._model).rounds == 10
    assert cast(model.Classifier, previous._model).rounds == 7
    assert true_arm['checkpoint_identity'] == f'{config.METHOD}/true/e20'
    assert predicted_arm['checkpoint_identity'] == f'{config.METHOD}/predicted/e20'
    parameters = zip(true._model.parameters(), predicted._model.parameters(), strict=True)
    assert all(torch.equal(a, b) and a.data_ptr() != b.data_ptr() for a, b in parameters)
    raw = true.dump()
    true.restore(raw)
    for other in (predicted, previous):
        with pytest.raises(ValueError, match='identity'):
            other.restore(raw)


class _Panel:
    def __init__(self, rows: int, marker: int) -> None:
        self.labels: Labels = (np.arange(rows, dtype=np.uint8) % 2).reshape(-1, 1)
        self.features: Floats = np.zeros((rows, 128), dtype=np.float32)
        self.features[:, 0] = marker & 1
        self.features[:, 1] = self.labels[:, 0]
        self.features[:, 2] = marker >> 1
        self.features.setflags(write=False)

    def __len__(self) -> int:
        return len(self.labels)

    def batch(self, at: Indices) -> tuple[Floats, Labels]:
        return self.features[at], self.labels[at]


class _PairingError(ValueError):
    audit = {'partial': True}


class _Engine:
    def __init__(self, slot: str, events: list[str]) -> None:
        self.slot, self.events, self.restored = slot, events, False

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        assert (inputs[:, 0] == int(self.slot == 'predicted')).all()
        return lambda _: .5

    def update(self) -> None:
        pass

    def dump(self) -> bytes:
        return self.slot.encode()

    def restore(self, raw: bytes) -> None:
        assert raw == self.slot.encode()
        self.events.append(f'restore:{self.slot}')
        self.restored = True

    def predict(self, inputs: Floats) -> Floats:
        assert self.restored
        marker = int(inputs[0, 0]) + 2 * int(inputs[0, 2])
        self.events.append(f'forward:{self.slot}:{marker}')
        signed = 2 * inputs[:, 1:2] - 1
        return signed if self.slot == 'true' else -signed


@pytest.mark.parametrize(('fault', 'reason'), [
    (None, None), ('actual-report', None), ('pairing', 'STATE_PAIRING_FAILED'),
    ('pretest', 'HASH_MISMATCH'),
])
def test_owned_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                     fault: str | None, reason: str | None) -> None:
    actual_report = fault == 'actual-report'
    sizes = dict(_SIZES)
    batch_size = 4
    if actual_report:
        fault = None
        # Keep the historical TEST denominator for the C7 comparison. The
        # current panel uses synthetic bits and both engines are test doubles.
        sizes['test'] = config.SPLIT_ROWS['test']
        batch_size = 256
    for module in (config, r7_config):
        monkeypatch.setattr(module, 'SPLIT_ROWS', sizes)
        monkeypatch.setattr(module, 'EPOCHS', 2)
        monkeypatch.setattr(module, 'BATCH_SIZE', batch_size)
    counts = config.count_caps()
    monkeypatch.setattr(config, 'CAPS', counts)
    monkeypatch.setattr(r7_config, 'CAPS', counts)
    events: list[str] = []
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    monkeypatch.setattr(cli, 'Clocks', lambda: clocks)
    if actual_report:
        for name, value in {
            '_SPLIT_ROWS': sizes, '_EPOCHS': config.EPOCHS,
            '_STEPS': config.steps_per_fit() // config.EPOCHS, '_COUNT_CAPS': dict(counts),
            '_WORK_CAPS': config.work_caps(), '_FIT_CAPS': {
                'forward_rows': config.EPOCHS * sizes['train'],
                'optimizer_updates': config.steps_per_fit(),
            },
        }.items():
            monkeypatch.setattr(r7_report, name, value)
    else:
        monkeypatch.setattr(cli, 'source_identity', lambda: dict(_SOURCE))
    startup = cli.source_identity()
    monkeypatch.setenv(config.SOURCE_PIN_ENV, release_source_sha256(startup))
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'fixture'})

    def gate(meter: Meter) -> None:
        events.append('r10-kat')
        meter.reserve('real_blocks', config.KAT_BLOCKS)
        meter.complete('real_blocks', config.KAT_BLOCKS)

    def production(meter: Meter, ledger: dict[str, int]) -> object:
        assert events == ['r10-kat', 'load_predictor']

        def charge(unit: str, count: int) -> None:
            kind: Literal['real_blocks', 'forward_rows'] = (
                'forward_rows' if unit == 'frozen_predictor_endpoints' else 'real_blocks')
            meter.reserve(kind, count)
            meter.complete(kind, count)
            for status in ('attempted', 'completed'):
                ledger[f'{status}_{unit}'] += count

        def train(predict: Callable[[Floats], Floats]) -> object:
            if fault == 'pairing':
                raise _PairingError
            assert predict(np.zeros((6, 64), dtype=np.float32)).shape == (6, 64)
            charge('frozen_predictor_endpoints', 6)
            charge('reference_r3_blocks', 6)
            charge('resumed_r7_blocks', 24)
            audit = {'rows': 6, 'correct_anchors': 5, 'consistent_r10_pairs': 5,
                     'positive_rows': 3, 'negative_rows': 3}
            return SimpleNamespace(audit=audit, panels={'true': _Panel(6, 0),
                                                       'predicted': _Panel(6, 1)})

        def panel(split: str) -> _Panel:
            events.append(split)
            rows = sizes[split]
            charge('reference_r3_blocks', rows)
            charge('resumed_r7_blocks', 2 * rows)
            return _Panel(rows, 2 if split == 'dev' else 3)

        audit = {
            'split_rows': sizes, 'key_id': config.KEY_ID,
            'key_batch_sha256': config.KEY_BATCH_SHA256, 'history': {'synthetic': True},
            'split_seed': config.SPLIT_SEED, 'split_domain': config.DOMAIN,
            'difference': config.DIFFERENCE, 'label_boundary': 'r3-state',
            'suffix_rounds': list(range(4, 11)),
            'anchor_sha256': dict(data._ANCHOR_SHA256),
            'mask_sha256': dict(data._MASK_SHA256),
            'state_pair_sha256': {split: dict(slots)
                                  for split, slots in data._STATE_PAIR_SHA256.items()},
        }
        return SimpleNamespace(audit=audit, train=train, panel=panel)

    def load_predictor(device: object) -> Callable[[Floats], Floats]:
        assert device == 'fixture'
        events.append('load_predictor')
        return np.zeros_like

    def make_engine(device: object, slot: str, arm: dict[str, object]) -> _Engine:
        assert device == 'fixture'
        arm.update(parameters=config.PARAMETERS, trainable_parameters=1_087_234,
                   checkpoint_identity=f'{config.METHOD}/{slot}/e{config.EPOCHS}')
        return _Engine(slot, events)

    def report_files(saved: dict[str, object]) -> dict[str, bytes]:
        events.append('report')
        assert saved['status'] == ('SUCCEEDED' if fault is None else 'FAILED')
        source = {'schema': 1, **{k: saved[k] for k in ('run_id', 'run_ref', 'run_sha256')}}
        return {'report.md': b'fixture', 'index.html': b'<p>fixture</p>',
                'source.json': json.dumps(source).encode()}

    monkeypatch.setattr(replay, 'data', SimpleNamespace(
        gate=gate, production=production, StatePairingError=_PairingError))
    monkeypatch.setattr(replay, 'runtime', SimpleNamespace(
        device=lambda: 'fixture', configure=lambda d: {'device': d},
        load_predictor=load_predictor, make_engine=make_engine))
    if not actual_report:
        fake_report = SimpleNamespace(report_files=report_files)
        monkeypatch.setitem(sys.modules, f'{_PACKAGE}.report', fake_report)

    if fault == 'pretest':
        read_model = RunStore.read_model

        def fail_test_verification(store: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
            if ref == 'model/true.pt' and 'forward:predicted:2' in events:
                raise ArtifactError('HASH_MISMATCH')
            return read_model(store, ref, digest, max_bytes)

        monkeypatch.setattr(RunStore, 'read_model', fail_test_verification)

    path = tmp_path / 'fixture.json'
    path.write_text(json.dumps(config.recipe()), encoding='utf-8')
    root = tmp_path / 'root'
    code = cli.main(['run', '--config', str(path), '--root', str(root), '--run-id', config.RUN_ID,
                     '--deadline-utc', '2030-01-01T00:01:00Z'])
    saved = read_saved(root, config.RUN_ID)
    summary = cast(dict[str, object], saved['summary'])
    assert code == (0 if fault is None else 4)
    assert saved['status'] == ('SUCCEEDED' if fault is None else 'FAILED')
    assert summary.get('reason') == reason
    assert summary['method'] == config.METHOD
    assert summary['public_kat'] == 'PASSED'
    assert summary['test_admitted'] is (fault is None)
    assert events.count('test') == (1 if fault is None else 0)
    result = root / 'result' / config.RUN_ID
    if actual_report:
        assert saved['source'] == startup
        names = {path.name for path in result.iterdir()}
        assert names == {'index.html', 'report.md', 'source.json'}
        source = json.loads((result / 'source.json').read_bytes())
        assert source == {'schema': 1, **{key: saved[key]
                                         for key in ('run_id', 'run_ref', 'run_sha256')}}
        assert source['run_sha256'] == sha256((root / source['run_ref']).read_bytes()).hexdigest()
        assert 'C10 − C7' in (result / 'report.md').read_text(encoding='utf-8')
        assert 'id="test-results"' in (result / 'index.html').read_text(encoding='utf-8')
    else:
        assert events[-1] == 'report'
        assert (result / 'report.md').read_bytes() == b'fixture'
    if fault == 'pairing':
        assert summary['state_pairing'] == _PairingError.audit
    if fault is None:
        assert all(events.index(f'restore:{slot}') < events.index('test') for slot in config.SLOTS)
        assert events.index('forward:predicted:2') < events.index('test')
        assert summary['phase'] == 'COMPLETE'
        aggregate = score.valid_test(summary['test'], sizes['test'])
        assert aggregate is not None
        arms = cast(dict[str, dict[str, object]], aggregate['arms'])
        assert arms['true']['accuracy'] == 1. and arms['predicted']['accuracy'] == 0.
        assert summary['work'] == {f'{status}_{unit}': cap for status in ('attempted', 'completed')
                                   for unit, cap in config.work_caps().items()}
        assert all(cast(dict[str, object], saved['counts'])[f'{status}_{kind}'] == value
                   for status in ('attempted', 'completed') for kind, value in counts.items())
