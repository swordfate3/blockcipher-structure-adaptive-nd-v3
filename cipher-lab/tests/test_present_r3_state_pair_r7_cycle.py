"""Exercise the state-pair owner with artificial panels, fits and scores."""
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
from cipher_lab_plugins.direct_block.present_r3_r7_screen import data as screen_data
from cipher_lab_plugins.direct_block.present_r3_r7_screen_sharedm_1m import cli as shared_cli
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import cli, config, report, score
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import runtime as state_runtime
from cipher_lab_plugins.direct_block.present_r45_transfer import cli as owner
from cipher_lab_plugins.direct_block.skinny_r3_xor.cli import release_source_sha256

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / 'configs/direct-block-present-r3-state-pair-r7.json'
_PACKAGE = 'cipher_lab_plugins.direct_block.present_r3_state_pair_r7'
_SOURCE = {'fixture/owner.py': 'a' * 64}
_SIZES = {'train': 6, 'dev': 4, 'test': 8}
_AUDIT = {'rows': 6, 'correct_anchors': 5, 'consistent_r7_pairs': 5,
          'positive_rows': 3, 'negative_rows': 3}


def test_frozen_recipe() -> None:
    recipe = config.recipe()
    assert json.loads(_CONFIG.read_text(encoding='utf-8')) == recipe
    assert config.METHOD == 'direct-block-present80-r3-state-pair-r7-v1'
    assert config.RUN_ID == 'innovation2-present-r3-state-pair-r7-20261209'
    assert config.SOURCE_PIN_ENV == 'PRESENT_R3_STATE_PAIR_R7_SOURCE_SHA256'
    assert config.SLOTS == ('true', 'predicted')
    assert config.SPLIT_ROWS == {'train': 500_000, 'dev': 8192, 'test': 65_536}
    assert (config.DOMAIN, config.SPLIT_SEED, config.DIFFERENCE) == (
        'cipher-lab/present80/r3-state-pair-r7/v1', 20261209, 0xD00000)
    assert (config.EPOCHS, config.BATCH_SIZE, config.INIT_SEED, config.ORDER_SEED) == (
        20, 256, 73, 20261201)
    assert config.work_caps() == {
        'fits': 2, 'train_presentations': 20_000_000, 'dev_forward_pairs': 16_384,
        'test_forward_pairs': 131_072, 'frozen_predictor_endpoints': 500_000,
        'reference_r3_blocks': 573_728, 'direct_r7_blocks': 0,
        'resumed_r7_blocks': 2_147_456, 'kat_blocks': 24,
    }
    assert config.CAPS == {'optimizer_updates': 78_160, 'forward_rows': 20_647_456,
                           'real_blocks': 2_721_208, 'null_words': 0}
    assert recipe['count_caps'] == config.CAPS and recipe['work_caps'] == config.work_caps()
    assert 'screening' not in recipe and 'train_candidates' not in recipe


def test_check_is_stdlib_only(tmp_path: Path) -> None:
    script = (
        'import sys\n'
        'from cipher_lab.plugin_cli import dispatch\n'
        'assert dispatch(sys.argv[1:]) == 0\n'
        "assert not {'numpy', 'torch'}.intersection(sys.modules)\n"
        f"assert not any('{_PACKAGE}.' + name in sys.modules for name in "
        "('replay', 'data', 'runtime', 'score', 'report'))\n"
    )
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, '--plugin', f'{_PACKAGE}.cli',
         'check', '--config', str(_CONFIG)], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(
            (str(_ROOT / 'src'), str(_ROOT / 'plugins')))),
        capture_output=True, text=True, check=False, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['status'] == 'VALID'


def test_source_closure(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.source import no_reparse

    plugin = _ROOT / 'plugins' / _PACKAGE.replace('.', '/')
    names = ('__init__', 'config', 'cli', 'runtime', 'replay', 'data', 'score', 'report')
    sibling_files = {plugin / f'{name}.py' for name in ('data', 'score', 'report')}

    def read(path: Path) -> bytes:
        if path in sibling_files and not path.exists():
            return path.name.encode()
        return no_reparse(path).read_bytes()

    monkeypatch.setattr(owner, 'no_reparse',
                        lambda path: SimpleNamespace(read_bytes=lambda: read(path)))
    inherited = shared_cli.source_identity()
    source = cli.source_identity()
    added = {}
    for name in names:
        path = plugin / f'{name}.py'
        added[path.relative_to(_ROOT / 'plugins').as_posix()] = sha256(read(path)).hexdigest()
    assert source == inherited | added and len(source) == len(inherited) + 8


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


class _Panel:
    def __init__(self, rows: int, marker: int, *, invert: bool = False) -> None:
        self.labels: Labels = ((np.arange(rows, dtype=np.uint8) + invert) % 2).reshape(-1, 1)
        self.features: Floats = np.zeros((rows, 128), dtype=np.float32)
        self.features[:, marker] = 1
        self.features[:, 10] = self.labels[:, 0]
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
        assert inputs[:, int(self.slot == 'predicted')].all()
        self.events.append(f'fit:{self.slot}:{len(inputs)}')

        def backward(labels: Labels) -> float:
            np.testing.assert_array_equal(labels[:, 0], inputs[:, 10])
            return .5

        return backward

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
        self.events.append(f'forward:{self.slot}:{int(inputs[:, 3].all())}')
        signed = 2 * inputs[:, 10:11] - 1
        return signed if self.slot == 'true' else -signed


@pytest.mark.parametrize(('fault', 'reason'), [
    (None, None), ('actual-report', None), ('caps', 'RUNTIME_FAILED'),
    ('pairing', 'STATE_PAIRING_FAILED'),
    ('labels', 'STATE_PAIRING_FAILED'), ('dev', 'DEV_predicted_SCORE_FAILED'),
    ('heldout', 'DEV_PANEL_FAILED'),
    ('pretest', 'HASH_MISMATCH'), ('prescore', 'HASH_MISMATCH'),
    ('work', 'PRE_TEST_SCORE_VERIFY_FAILED'), ('score', 'TEST_SCORE_FAILED'),
])
def test_owned_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                     fault: str | None, reason: str | None) -> None:
    actual_report = fault == 'actual-report'
    if actual_report:
        fault = None
    work_caps = config.work_caps
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict(_SIZES))
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 4)
    if fault == 'caps':
        monkeypatch.setattr(config, 'work_caps', lambda: {**work_caps(), 'direct_r7_blocks': 1})
    counts = config.count_caps()
    monkeypatch.setattr(config, 'CAPS', counts)
    events: list[str] = []
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 60, 60, '2030-01-01T00:01:00Z', rss_stop_bytes=2**30,
                    output_bytes=2**20, **counts)
    if actual_report:
        # Keep the real report validation, scaled to the artificial recipe.
        for name, value in {
            '_SPLIT_ROWS': dict(_SIZES), '_EPOCHS': config.EPOCHS,
            '_STEPS': config.steps_per_fit() // config.EPOCHS, '_COUNT_CAPS': dict(counts),
            '_WORK_CAPS': config.work_caps(), '_FIT_CAPS': {
                'forward_rows': config.EPOCHS * _SIZES['train'],
                'optimizer_updates': config.steps_per_fit(),
            },
        }.items():
            monkeypatch.setattr(report, name, value)
    else:
        monkeypatch.setattr(cli, 'source_identity', lambda: dict(_SOURCE))
    startup = cli.source_identity()
    monkeypatch.setenv(config.SOURCE_PIN_ENV, release_source_sha256(startup))
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'fixture'})

    def gate(meter: Meter) -> None:
        events.append('kat')
        meter.reserve('real_blocks', config.KAT_BLOCKS)
        meter.complete('real_blocks', config.KAT_BLOCKS)

    monkeypatch.setattr(screen_data, 'gate', gate)

    def production(meter: Meter, ledger: dict[str, int]) -> object:
        assert events == ['kat', 'load_predictor']
        states: dict[str, dict[str, str]] = {}
        panel_audit = {
            'split_rows': dict(_SIZES), 'key_id': config.KEY_ID,
            'key_batch_sha256': config.KEY_BATCH_SHA256, 'history': {'synthetic': True},
            'split_seed': config.SPLIT_SEED, 'split_domain': config.DOMAIN,
            'difference': config.DIFFERENCE, 'label_boundary': 'r3-state',
            'suffix_rounds': [4, 5, 6, 7],
            'anchor_sha256': {split: sha256(f'{split}-anchor'.encode()).hexdigest()
                              for split in _SIZES},
            'mask_sha256': {split: sha256(f'{split}-mask'.encode()).hexdigest()
                            for split in _SIZES},
            'state_pair_sha256': states,
        }

        def charge(unit: str, count: int, *, credit: int | None = None) -> None:
            kind: Literal['forward_rows', 'real_blocks'] = (
                'forward_rows' if unit == 'frozen_predictor_endpoints' else 'real_blocks')
            meter.reserve(kind, count)
            meter.complete(kind, count)
            for status in ('attempted', 'completed'):
                ledger[f'{status}_{unit}'] += count if credit is None else credit

        def train(predict: Callable[[Floats], Floats]) -> object:
            events.append('train')
            if fault == 'pairing':
                raise _PairingError
            assert predict(np.zeros((6, 64), dtype=np.float32)).shape == (6, 64)
            charge('frozen_predictor_endpoints', 6)
            charge('reference_r3_blocks', 6)
            charge('resumed_r7_blocks', 24)
            states['train'] = {slot: sha256(f'train-{slot}'.encode()).hexdigest()
                               for slot in config.SLOTS}
            return SimpleNamespace(audit=_AUDIT, panels={
                'true': _Panel(6, 0), 'predicted': _Panel(6, 1, invert=fault == 'labels'),
            })

        def panel(split: str) -> _Panel:
            events.append(split)
            rows = _SIZES[split]
            charge('reference_r3_blocks', rows)
            if fault == 'heldout':
                raise _PairingError
            charge('resumed_r7_blocks', 2 * rows,
                   credit=2 * rows - 1 if fault == 'work' and split == 'test' else None)
            states[split] = {'true': sha256(f'{split}-true'.encode()).hexdigest()}
            return _Panel(rows, 2 if split == 'dev' else 3)

        return SimpleNamespace(audit=panel_audit, train=train, panel=panel)

    def load_predictor(device: object) -> Callable[[Floats], Floats]:
        assert device == 'fixture'
        events.append('load_predictor')
        return np.zeros_like

    def make_engine(device: object, slot: str, arm: dict[str, object]) -> _Engine:
        assert device == 'fixture'
        arm.update(parameters=config.PARAMETERS, trainable_parameters=1_087_234,
                   checkpoint_identity=f'{config.METHOD}/{slot}/e{config.EPOCHS}')
        return _Engine(slot, events)

    def measure(labels: Labels, logits: Floats) -> dict[str, object]:
        events.append('dev_score')
        predicted = logits[:, 0] >= 0
        expected_correct = len(labels) if events.count('dev_score') == 1 else 0
        assert int(np.count_nonzero(predicted == labels[:, 0])) == expected_correct
        return {'rows': len(labels)} if fault != 'dev' or expected_correct else {}

    def valid(value: object, rows: int) -> dict[str, object] | None:
        return {'rows': rows} if value == {'rows': rows} else None

    def test(labels: Labels, true: Floats, predicted: Floats) -> dict[str, object]:
        events.append('test_score')
        np.testing.assert_array_equal(true[:, 0] >= 0, labels[:, 0])
        np.testing.assert_array_equal(predicted[:, 0] < 0, labels[:, 0])
        return {'rows': len(labels)} if fault != 'score' else {}

    def fixture_report(saved: dict[str, object]) -> dict[str, bytes]:
        summary = cast(dict[str, object], saved['summary'])
        events.append('report')
        assert saved['status'] == ('SUCCEEDED' if fault is None else 'FAILED')
        assert summary.get('reason') == reason
        source = {'schema': 1, **{k: saved[k] for k in ('run_id', 'run_ref', 'run_sha256')}}
        return {'report.md': b'fixture', 'index.html': b'<p>fixture</p>',
                'source.json': json.dumps(source).encode()}

    if fault in ('pretest', 'prescore'):
        original = RunStore.read_model

        def read_model(store: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
            if ref == 'model/true.pt' and events.count('dev_score') == 2:
                if ('test' in events) == (fault == 'prescore'):
                    raise ArtifactError('HASH_MISMATCH')
            return original(store, ref, digest, max_bytes)

        monkeypatch.setattr(RunStore, 'read_model', read_model)

    for name, fake in {
        'data': SimpleNamespace(production=production, StatePairingError=_PairingError),
        'runtime': SimpleNamespace(device=lambda: 'fixture', configure=lambda d: {'device': d},
                                   load_predictor=load_predictor, make_engine=make_engine),
    }.items():
        monkeypatch.setitem(sys.modules, f'{_PACKAGE}.{name}', fake)
    if not actual_report:
        monkeypatch.setitem(sys.modules, f'{_PACKAGE}.score', SimpleNamespace(
            measure=measure, valid_metrics=valid, test=test, valid_test=valid))
        monkeypatch.setitem(sys.modules, f'{_PACKAGE}.report', SimpleNamespace(
            report_files=fixture_report))

    root = tmp_path / 'root'
    if actual_report:
        recipe_path = tmp_path / 'fixture.json'
        recipe_path.write_text(json.dumps(config.recipe()), encoding='utf-8')
        monkeypatch.setattr(cli, 'Clocks', lambda: clocks)
        code = cli.main(['run', '--config', str(recipe_path), '--root', str(root),
                         '--run-id', config.RUN_ID, '--deadline-utc', policy.deadline_utc])
    else:
        code = cli._run(root, config.RUN_ID, config.recipe(), policy, clocks, startup=startup)
    saved = read_saved(root, config.RUN_ID)
    summary = cast(dict[str, object], saved['summary'])
    assert code == (0 if fault is None else 4)
    assert summary.get('reason') == reason
    assert summary['method'] == config.METHOD
    assert saved['status'] == ('SUCCEEDED' if fault is None else 'FAILED')
    result_path = root / 'result' / config.RUN_ID
    if actual_report:
        assert saved['source'] == startup
        assert {path.name for path in result_path.iterdir()} == {
            'report.md', 'index.html', 'source.json'}
        provenance = json.loads((result_path / 'source.json').read_bytes())
        assert provenance == {'schema': 1, **{key: saved[key]
                              for key in ('run_id', 'run_ref', 'run_sha256')}}
        assert provenance['run_sha256'] == sha256((root / provenance['run_ref']).read_bytes()
                                                   ).hexdigest()
        assert 'SUCCEEDED' in (result_path / 'report.md').read_text(encoding='utf-8')
        html = (result_path / 'index.html').read_text(encoding='utf-8')
        assert 'id="test-results"' in html and 'id="train-curves"' in html
        artifacts = cast(dict[str, dict[str, object]], saved['artifacts'])
        assert set(artifacts) == {f'model/{slot}.pt' for slot in config.SLOTS}
        for slot in config.SLOTS:
            model = root / 'models' / config.RUN_ID / f'{slot}.pt'
            raw = model.read_bytes()
            assert raw == slot.encode()
            assert artifacts[f'model/{slot}.pt']['sha256'] == sha256(raw).hexdigest()
    else:
        assert events[-1] == 'report'
        assert (result_path / 'report.md').read_bytes() == b'fixture'
        assert events.count('test_score') == (1 if fault in (None, 'score') else 0)
    admitted = fault in (None, 'prescore', 'work', 'score')
    assert ('test' in events) is admitted
    assert summary['test_admitted'] is admitted
    assert ('test' in summary) is (fault is None)
    assert 'screening' not in summary
    if fault == 'pairing':
        assert summary['state_pairing'] == {'partial': True}
    if fault == 'heldout':
        assert summary['state_pairing'] == _AUDIT
        assert summary['state_pairing_failure'] == {'partial': True}
        assert cast(dict[str, object], summary['work'])['completed_reference_r3_blocks'] == 10
    if fault in (None, 'prescore', 'work', 'score'):
        assert summary['state_pairing'] == _AUDIT
        assert events.index('restore:predicted') < events.index('dev') < events.index('test')
    if fault is None:
        assert summary['phase'] == 'COMPLETE'
        if actual_report:
            aggregate = score.valid_test(summary['test'], _SIZES['test'])
            assert aggregate is not None
            arms = cast(dict[str, dict[str, object]], aggregate['arms'])
            assert arms['true']['accuracy'] == 1. and arms['predicted']['accuracy'] == 0.
        else:
            assert summary['test'] == {'rows': 8}
        assert events.count('fit:true:2') == events.count('fit:predicted:2') == 2
        assert summary['work'] == {f'{status}_{unit}': cap for status in ('attempted', 'completed')
                                   for unit, cap in config.work_caps().items()}
        assert all(cast(dict[str, object], saved['counts'])[f'{status}_{kind}'] == value
                   for status in ('attempted', 'completed') for kind, value in counts.items())


def test_runtime_binds_distinct_checkpoint_identities(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.direct_block.present_r3_r7_screen_sharedm_1m import runtime as parent

    options_seen: list[dict[str, object]] = []

    def optimizer(parameters: Iterable[torch.nn.Parameter], **options: object) -> object:
        assert sum(p.numel() for p in parameters) == 1_087_234
        options_seen.append(options)
        return SimpleNamespace(state={})

    monkeypatch.setattr(torch.optim, 'RMSprop', optimizer)
    assert state_runtime.load_predictor is parent.load_predictor
    assert state_runtime.configure is parent.configure
    assert state_runtime.device is parent.device
    device = torch.device('cpu')
    true_arm: dict[str, object] = {}
    predicted_arm: dict[str, object] = {}
    true = state_runtime.make_engine(device, 'true', true_arm)
    predicted = state_runtime.make_engine(device, 'predicted', predicted_arm)
    assert true_arm['checkpoint_identity'] == f'{config.METHOD}/true/e20'
    assert predicted_arm['checkpoint_identity'] == f'{config.METHOD}/predicted/e20'
    assert options_seen == [dict(config.optimizer_options())] * 2
    parameter_pairs = zip(true._model.parameters(), predicted._model.parameters(), strict=True)
    assert all(torch.equal(a, b) and a.data_ptr() != b.data_ptr() for a, b in parameter_pairs)
    raw = true.dump()
    true.restore(raw)
    with pytest.raises(ValueError, match='identity'):
        predicted.restore(raw)
    with pytest.raises(ValueError, match='slot'):
        state_runtime.make_engine(device, 'baseline', {})
