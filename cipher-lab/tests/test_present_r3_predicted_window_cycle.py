"""Native lifecycle with invented inputs, trace engines and strict real archive checks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare import checkpoint
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r3_key_control import runtime as device_runtime
from cipher_lab_plugins.direct_block.present_r3_predicted_window import (
    cli,
    config,
    data,
    model,
    runtime,
    windows,
)
from cipher_lab_plugins.direct_block.present_r3_predicted_window import (
    score as scoring,
)
from cipher_lab_plugins.direct_block.present_r45_transfer import config as archive_config
from cipher_lab_plugins.direct_block.present_r45_transfer.runtime import _read_source
from cipher_lab_plugins.direct_block.routed_lstm import model as archived_model
from torch import Tensor, nn

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.cli import main as native
from cipher_lab.execution import Clocks, Meter, Stopped

_ROOT = Path(__file__).resolve().parents[1]
_PLUGIN = f'{cli.__package__}.cli'
_CONFIG = _ROOT / 'configs/direct-block-present-r3-predicted-window.json'
_SIZES = {'train': 6, 'dev': 4, 'test': 8}
_SOURCE = {'fixture/owner.py': 'a' * 64}


def test_stdlib_check(tmp_path: Path) -> None:
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_ROOT / name)
                                                    for name in ('src', 'plugins', 'tests'))}
    result = subprocess.run([sys.executable, '-B', '-S', '-m', 'cipher_lab', '--plugin', _PLUGIN,
                             'check', '--config', str(_CONFIG)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, check=True)
    recipe = json.loads(result.stdout)['recipe']
    assert recipe['slots'] == ['true', 'predicted']
    assert recipe['split_rows'] == {'train': 32768, 'dev': 8192, 'test': 65536}
    assert (recipe['epochs'], recipe['batch_size'], recipe['parameters']) == (20, 256, 20865)
    assert recipe['count_caps'] == {'real_blocks': 213008, 'null_words': 0,
                                    'optimizer_updates': 5120, 'forward_rows': 1736704}
    assert recipe['work_caps'] == {'fits': 2, 'train_presentations': 1310720,
                                  'dev_forward_pairs': 16384, 'test_forward_pairs': 196608,
                                  'frozen_predictor_endpoints': 212992, 'label_blocks': 213008}
    assert recipe['window_bits'] == 16 and recipe['split_seed'] == 20261207
    assert recipe['order_seed'] == 20261201 and recipe['retry_count'] == 0
    assert not list(tmp_path.iterdir())


def test_model_initialization() -> None:
    seed_before = torch.random.get_rng_state()
    a, b = model.build(), model.build()
    assert torch.equal(seed_before, torch.random.get_rng_state())
    assert a is not b and sum(p.numel() for p in a.parameters()) == 20865
    first, second = list(a.parameters()), list(b.parameters())
    assert [tuple(p.shape) for p in first] == [(128, 32), (128,), (128, 128), (128,),
                                               (1, 128), (1,)]
    assert all(x.dtype == torch.float32 and x.data_ptr() != y.data_ptr() and torch.equal(x, y)
               for x, y in zip(first, second, strict=True))


def test_complete_predictor_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class ArtificialPredictor(nn.Module):
        def __init__(self, width: int = 64) -> None:
            super().__init__()
            self.body = nn.Parameter(torch.full((width,), 2., dtype=torch.float32))
            self.head = nn.Parameter(torch.full((width,), -3., dtype=torch.float32))

        def forward(self, x: Tensor) -> Tensor:
            assert not self.training and not torch.is_grad_enabled()
            assert x.dtype == torch.float32 and x.device.type == 'cpu'
            return self.body * x + self.head

    original = ArtificialPredictor()
    restored = ArtificialPredictor()
    with torch.no_grad():
        restored.head.zero_()
        restored.body.zero_()

    def build(cipher: str, arm: str, seed: int, *, residual: bool) -> nn.Module:
        assert (cipher, arm, seed, residual) == ('present', 'routed', 73, True)
        return restored

    monkeypatch.setattr(archived_model, 'build', build)
    identity = archive_config.WARM_SOURCE_IDENTITY
    raw = checkpoint.dump(original, identity=identity)
    path = tmp_path / 'synthetic.pt'
    path.write_bytes(raw)
    monkeypatch.setattr(archive_config, 'WARM_SOURCE_SHA256', sha256(raw).hexdigest())
    cpu = torch.device('cpu')
    predict = runtime._restore_predictor(_read_source(path), cpu)
    x = np.zeros((2, 64), np.float32)
    x[1] = 1
    np.testing.assert_array_equal(predict(x), np.broadcast_to([[-3], [-1]], (2, 64)))
    assert all(not p.requires_grad for p in restored.parameters())
    with pytest.raises(ValueError, match='input'):
        predict(np.zeros((2, 32), np.float32))
    with pytest.raises(ValueError, match='identity'):
        runtime._restore_predictor(checkpoint.dump(original, identity='foreign'), cpu)
    with pytest.raises(ValueError, match='tensor'):
        runtime._restore_predictor(checkpoint.dump(ArtificialPredictor(32), identity=identity), cpu)
    path.write_bytes(raw + b'!')
    with pytest.raises(ValueError, match='SHA-256'):
        _read_source(path)


def test_source_closure() -> None:
    from cipher_lab_plugins.direct_block.present_r45_transfer.cli import source_identity as r45

    identity = cli.source_identity()
    assert r45().items() <= identity.items()
    for name in ('__init__', 'config', 'model', 'runtime', 'training', 'cli', 'data', 'windows',
                 'score', 'report'):
        key = f'cipher_lab_plugins/direct_block/present_r3_predicted_window/{name}.py'
        assert identity[key] == sha256((_ROOT / 'plugins' / key).read_bytes()).hexdigest()
    assert len(cli.release_source_sha256(identity)) == 64


def _args(tmp_path: Path, cfg: Path) -> list[str]:
    return ['--plugin', _PLUGIN, 'run', '--config', str(cfg), '--root', str(tmp_path),
            '--run-id', config.RUN_ID, '--deadline-utc', '2030-01-01T00:01:00Z']


def _clock() -> Clocks:
    return Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))


@pytest.mark.parametrize(('pin', 'reason'), [(None, 'SOURCE_PIN_MISSING'),
                         ('nonsense', 'SOURCE_PIN_INVALID'), ('b' * 64, 'SOURCE_CHANGED')])
def test_external_pin_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                capsys: pytest.CaptureFixture[str], pin: str | None,
                                reason: str) -> None:
    monkeypatch.delenv(config.SOURCE_PIN_ENV, raising=False)
    if pin is not None:
        monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
    monkeypatch.setattr(cli, 'source_identity', lambda: _SOURCE)
    assert native(_args(tmp_path, _CONFIG)) == 4
    assert json.loads(capsys.readouterr().err)['reason'] == reason
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('fault', [
    None, 'reload', 'fit', 'dev', 'dev-score', 'score', 'source', 'stop', 'corrupt-true',
    'corrupt-predicted', 'corrupt-dev', 'corrupt-dev-score', 'corrupt-test-score',
])
def test_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
               capsys: pytest.CaptureFixture[str], fault: str | None) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', _SIZES)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    monkeypatch.setattr(config, 'GPU_DEVICE', 'cpu')
    monkeypatch.setattr(config, 'CAPS', config.count_caps())
    cfg = tmp_path / 'fixture.json'
    cfg.write_text(json.dumps(config.recipe()), encoding='utf-8')
    trace: list[tuple[str, ...]] = []
    train_batches: dict[str, list[list[int]]] = {slot: [] for slot in config.SLOTS}
    reports: list[dict[str, object]] = []
    saved_score: dict[str, object] = {}
    expected_digests: dict[str, dict[str, str]] = {}
    model_reads: list[tuple[str, tuple[str, ...]]] = []
    failure_writes: list[str] = []
    drift = False
    elapsed = 0.
    run_meter: Meter | None = None
    dev_corruption = fault in ('corrupt-dev', 'corrupt-dev-score')
    corrupt_slot = {
        'corrupt-true': 'true', 'corrupt-predicted': 'predicted', 'corrupt-dev': 'predicted',
        'corrupt-dev-score': 'true', 'corrupt-test-score': 'predicted',
    }.get(fault or '')
    read_model = RunStore.read_model
    fail = RunStore._failed

    def record_read(store: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
        model_reads.append((ref, trace[-1]))
        return read_model(store, ref, digest, max_bytes)

    def record_failure(store: RunStore, reason: str) -> None:
        failure_writes.append(reason)
        fail(store, reason)

    def corrupt(slot: str) -> None:
        path = tmp_path / 'models' / config.RUN_ID / f'{slot}.pt'
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))

    def score_failure() -> None:
        nonlocal elapsed
        elapsed = 1.
        assert run_meter is not None
        run_meter.check()
        raise ValueError('artificial score failure')

    def source() -> dict[str, str]:
        return {'fixture/owner.py': 'b' * 64} if drift else _SOURCE

    pending_splits = iter(_SIZES)

    def make_panels(meter: Meter) -> data.Panels:
        offset = 0

        def label(split: str) -> data.EndpointPairs:
            nonlocal offset
            assert split == next(pending_splits)
            trace.append(('label', split))
            n = _SIZES[split]
            meter.reserve('real_blocks', n * 2)
            truth = ((np.arange(n)[:, None] >> np.arange(32)) & 1).astype(np.uint8)
            y = (np.arange(n, dtype=np.uint8)[:, None] % 2)
            # The synthetic predictor copies the plaintext bit pattern. Encode the
            # corresponding true windows plus one known error in each odd row.
            guessed = truth.copy()
            guessed[1::2, -1] = 1
            shifts = np.arange(63, 47, -1, dtype=np.uint64)
            points = (guessed.reshape(n, 2, 16).astype(np.uint64) << shifts).sum(
                axis=2, dtype=np.uint64)
            points |= np.arange(offset, offset + 2 * n, dtype=np.uint64).reshape(n, 2)
            offset += 2 * n
            meter.complete('real_blocks', n * 2)
            expected_digests[split] = {
                'real_features_sha256': sha256(truth.astype('<f4').tobytes()).hexdigest(),
                'predicted_features_sha256': sha256(guessed.astype('<f4').tobytes()).hexdigest(),
                'labels_sha256': sha256(y.tobytes()).hexdigest(),
            }
            return data.EndpointPairs(points, y, truth)

        return data.Panels({'fixture': True}, label)

    def gate(meter: Meter) -> None:
        nonlocal run_meter
        run_meter = meter
        trace.append(('kat',))
        meter.reserve('real_blocks', config.KAT_BLOCKS)
        meter.complete('real_blocks', config.KAT_BLOCKS)

    def predict(inputs: Floats) -> Floats:
        assert inputs.ndim == 2 and inputs.shape[1] == 64 and inputs.dtype == np.float32
        return inputs * np.float32(2) - np.float32(1)

    def load(device: torch.device) -> Callable[[Floats], Floats]:
        assert device.type == 'cpu'
        trace.append(('predictor',))
        return predict

    materialize_windows = windows.materialize

    def materialize(pairs: data.EndpointPairs, frozen: Callable[[Floats], Floats],
                    meter: Meter) -> tuple[windows.Panel, windows.Panel]:
        split = next(name for name in _SIZES if _SIZES[name] == len(pairs.points))
        trace.append(('window', split))
        return materialize_windows(pairs, frozen, meter)

    class Engine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.identity = f'{config.METHOD}/{slot}/e20'
            self.net = model.build()
            self.restored = False
            self.updates = 0

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            assert inputs.shape[1] == 32 and inputs.dtype == np.float32
            rows = (inputs[:, :4] @ np.array([1, 2, 4, 8])).astype(int).tolist()
            train_batches[self.slot].append(rows)
            assert (inputs[:, 31] == (inputs[:, 0] if self.slot == 'predicted' else 0)).all()

            def backward(labels: Labels) -> float:
                np.testing.assert_array_equal(labels[:, 0], np.array(rows) % 2)
                return 0.5

            return backward

        def update(self) -> None:
            if fault == 'fit' and self.slot == 'predicted':
                raise ValueError('artificial update failure')
            self.updates += 1

        def predict(self, inputs: Floats) -> Floats:
            assert self.restored
            trace.append(('classify', self.slot))
            if fault == 'dev' and self.slot == 'predicted':
                raise ValueError('artificial DEV forward failure')
            return inputs[:, :1] + inputs[:, -1:] + np.float32(
                2 if self.slot == 'predicted' else 1)

        def dump(self) -> bytes:
            assert self.updates == 60
            trace.append(('save', self.slot))
            identity = 'wrong' if fault == 'reload' and self.slot == 'predicted' else self.identity
            return checkpoint.dump(self.net, identity=identity)

        def restore(self, raw: bytes) -> None:
            trace.append(('restore', self.slot))
            checkpoint.restore(self.net, raw, identity=self.identity)
            self.restored = True

    def make(device: torch.device, slot: str, arm: dict[str, object]) -> Engine:
        assert device.type == 'cpu'
        trace.append(('make', slot))
        assert arm['slot'] == slot
        return Engine(slot)

    def measure(labels: Labels, logits: Floats) -> dict[str, object]:
        trace.append(('measure-dev',))
        assert labels.shape == logits.shape == (4, 1)
        if trace.count(('measure-dev',)) == 2:
            if dev_corruption:
                assert corrupt_slot is not None
                corrupt(corrupt_slot)
            if fault in ('dev-score', 'corrupt-dev-score'):
                score_failure()
        return {'fixture': True}

    measure_test = scoring.test

    def score(labels: Labels, a: Floats, b: Floats, c: Floats, real: Floats,
              guessed: Floats) -> dict[str, object]:
        nonlocal drift
        trace.append(('score',))
        assert a.shape == b.shape == c.shape == labels.shape == (8, 1)
        np.testing.assert_array_equal(a, real[:, :1] + 1)
        np.testing.assert_array_equal(c, a + guessed[:, -1:])
        np.testing.assert_array_equal(b, c + 1)
        np.testing.assert_array_equal(labels, real[:, :1])
        np.testing.assert_array_equal(real[:, :31], guessed[:, :31])
        if corrupt_slot is not None and not dev_corruption:
            corrupt(corrupt_slot)
        if fault in ('score', 'corrupt-test-score'):
            score_failure()
        if fault == 'stop':
            raise Stopped('WALL_LIMIT')
        if fault == 'source':
            drift = True
        saved_score.update(measure_test(labels, a, b, c, real, guessed))
        return saved_score

    render = cli._report

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        assert saved == read_saved(tmp_path, config.RUN_ID)
        reports.append(saved)
        return render(saved)

    monkeypatch.setattr(RunStore, 'read_model', record_read)
    monkeypatch.setattr(RunStore, '_failed', record_failure)
    monkeypatch.setattr(device_runtime, 'configure', lambda device: {'device': 'cpu'})
    monkeypatch.setattr(data, 'gate', gate)
    monkeypatch.setattr(data, 'production', make_panels)
    monkeypatch.setattr(runtime, 'load_predictor', load)
    monkeypatch.setattr(runtime, 'make_engine', make)
    monkeypatch.setattr(windows, 'materialize', materialize)
    monkeypatch.setattr(scoring, 'measure', measure)
    monkeypatch.setattr(scoring, 'test', score)
    monkeypatch.setattr(cli, '_report', report)
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'fixture'})
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', source)
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(wall=lambda: elapsed, cpu=lambda: 0.,
                                                     utc=_clock().utc))
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_SOURCE))
    code = native(_args(tmp_path, cfg))
    report_dir = tmp_path / 'result' / config.RUN_ID
    if corrupt_slot is not None:
        if dev_corruption:
            assert ('label', 'test') not in trace
        with pytest.raises(ArtifactError, match='HASH_MISMATCH'):
            read_saved(tmp_path, config.RUN_ID)
        # The normal reader rejects the corrupt artifact. Inspect the owner's
        # on-disk terminal directly to distinguish FAILED from a late CLI error.
        saved = json.loads((tmp_path / 'data' / config.RUN_ID / 'run.json').read_bytes())
        raw_summary = saved['summary']
        assert (code, saved['status'], raw_summary.get('reason')) == (4, 'FAILED', 'HASH_MISMATCH')
        assert set(raw_summary) == {'reason', 'verification_evidence'}
        emitted = json.loads(capsys.readouterr().err)
        assert (emitted['status'], emitted['reason']) == ('FAILED', 'HASH_MISMATCH')
        assert emitted['counts'] == saved['counts']
        assert saved['counts']['wall_elapsed_seconds'] == elapsed
        assert failure_writes == ['HASH_MISMATCH']
        evidence = raw_summary['verification_evidence']
        assert set(evidence) == {'arms', 'panel_digests', 'work'}
        assert evidence['panel_digests'] == expected_digests
        assert all(evidence['arms'][slot]['best_reloaded'] for slot in config.SLOTS)
        assert evidence['arms']['true']['dev'] == {'fixture': True}
        if fault == 'corrupt-dev-score':
            assert 'dev' not in evidence['arms']['predicted'] and len(model_reads) == 2
        else:
            assert evidence['arms']['predicted']['dev'] == {'fixture': True}
        work_caps = config.work_caps()
        count_caps = config.count_caps()
        if dev_corruption:
            endpoint_rows = 2 * _SIZES['test']
            work_caps['test_forward_pairs'] = 0
            work_caps['label_blocks'] -= endpoint_rows
            work_caps['frozen_predictor_endpoints'] -= endpoint_rows
            count_caps['real_blocks'] -= endpoint_rows
            count_caps['forward_rows'] -= endpoint_rows + 3 * _SIZES['test']
        assert evidence['work'] == {f'{stage}_{unit}': cap
                                    for stage in ('attempted', 'completed')
                                    for unit, cap in work_caps.items()}
        for stage in ('attempted', 'completed'):
            for unit, cap in count_caps.items():
                assert saved['counts'][f'{stage}_{unit}'] == cap
        if fault == 'corrupt-dev':
            assert model_reads[-1] == (f'model/{corrupt_slot}.pt', ('measure-dev',))
        elif fault == 'corrupt-test-score':
            assert len(model_reads) == 4 and model_reads[-1][1] == ('measure-dev',)
        elif not dev_corruption:
            assert saved_score and model_reads[-1] == (f'model/{corrupt_slot}.pt', ('score',))
        assert not reports and not list(report_dir.iterdir())
        return
    saved = read_saved(tmp_path, config.RUN_ID)
    assert reports == [saved]
    assert {path.name for path in report_dir.iterdir()} == (
        set() if fault == 'source' else {'index.html', 'report.md', 'source.json'})
    summary: Any = saved['summary']
    counts: Any = saved['counts']
    assert summary['retry_count'] == summary['dev_selections'] == 0
    assert summary['panel_digests'] == expected_digests
    assert trace[:4] == [('kat',), ('predictor',), ('label', 'train'), ('window', 'train')]
    if fault is None:
        assert (code, saved['status']) == (0, 'SUCCEEDED')
        assert train_batches['true'] == train_batches['predicted']
        assert trace[4:13] == [('make', 'true'), ('save', 'true'), ('make', 'predicted'),
                               ('save', 'predicted'), ('restore', 'true'), ('restore', 'predicted'),
                               ('label', 'dev'), ('window', 'dev'), ('classify', 'true')]
        assert trace[13:20] == [('classify', 'true'), ('measure-dev',), ('classify', 'predicted'),
                                ('classify', 'predicted'), ('measure-dev',), ('label', 'test'),
                                ('window', 'test')]
        assert trace[20:] == ([('classify', 'true')] * 4 + [('classify', 'predicted')] * 4
                              + [('classify', 'true')] * 4 + [('score',)])
        assert summary['test'] == saved_score and summary['test_admitted'] is True
        assert 'verification_evidence' not in summary
        assert [ref for ref, _ in model_reads] == [f'model/{slot}.pt' for slot in config.SLOTS] * 3
        assert [step for _, step in model_reads[2:]] == [('measure-dev',)] * 2 + [('score',)] * 2
        for slot in config.SLOTS:
            arm = summary['arms'][slot]
            assert arm['selected']['epoch'] == 20 and arm['best_reloaded'] is True
            assert arm['dev'] == {'fixture': True}
        for kind, expected in config.CAPS.items():
            assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == expected
        for stage in ('attempted', 'completed'):
            for kind, expected in config.work_caps().items():
                assert summary['work'][f'{stage}_{kind}'] == expected
    else:
        assert (code, saved['status']) == ((3, 'STOPPED') if fault == 'stop' else (4, 'FAILED'))
        assert 'test' not in summary
        if fault in ('reload', 'fit', 'dev', 'dev-score'):
            assert ('label', 'test') not in trace and summary['test_admitted'] is False
        if fault in ('dev-score', 'score'):
            reason = 'DEV_SCORE_FAILED' if fault == 'dev-score' else 'TEST_SCORE_FAILED'
            assert summary['reason'] == json.loads(capsys.readouterr().err)['reason'] == reason
            assert not failure_writes
        if fault == 'reload':
            assert trace[-1] == ('restore', 'predicted') and ('label', 'dev') not in trace
            assert summary['arms']['true']['best_reloaded'] is True
            assert summary['arms']['predicted']['best_reloaded'] is False
        elif fault == 'fit':
            assert (counts['attempted_optimizer_updates']
                    == counts['completed_optimizer_updates'] + 1)
            assert summary['work']['attempted_train_presentations'] == 122
            assert summary['work']['completed_fits'] == 1
        elif fault == 'dev':
            assert summary['arms']['true']['dev'] == {'fixture': True}
            assert 'dev' not in summary['arms']['predicted']
            assert summary['work']['attempted_dev_forward_pairs'] == 6
            assert summary['work']['completed_dev_forward_pairs'] == 4
        elif fault == 'source':
            assert summary['reason'] == 'SOURCE_CHANGED'
