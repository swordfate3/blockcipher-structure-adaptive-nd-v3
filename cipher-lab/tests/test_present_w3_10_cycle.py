"""Artificial lifecycle tests for the PRESENT W(3,10) owner.

No historical key, weight, ciphertext or scientific run is read here.  The
providers below only implement the public interfaces owned by Tasks A and B.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r3_matched import runtime as matched_runtime
from cipher_lab_plugins.direct_block.present_w3_10 import cli, config, model, runtime, training
from cipher_lab_plugins.direct_block.present_w3_10 import report as scoring_report
from cipher_lab_plugins.direct_block.present_w3_10 import score as scoring
from numpy.typing import NDArray

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.cli import main as native
from cipher_lab.execution import Clocks, Meter, Stopped

_ROOT = Path(__file__).resolve().parents[1]
_PLUGIN = f'{cli.__package__}.cli'
_CONFIG = _ROOT / 'configs/direct-block-present-w3-10.json'
_SOURCE = {'fixture/owner.py': 'a' * 64}
_SIZES = {'source_train': 6, 'train': 6, 'dev': 4, 'test': 8}


def _bits(points: NDArray[np.uint64]) -> NDArray[np.float32]:
    shifts = np.arange(63, -1, -1, dtype=np.uint64)
    return ((points[:, None] >> shifts) & 1).astype(np.float32)


def _prediction(inputs: NDArray[np.float32]) -> NDArray[np.float32]:
    assert inputs.dtype == np.float32 and inputs.ndim == 2 and inputs.shape[1] == 64
    assert ((inputs == 0) | (inputs == 1)).all()
    return np.tile(inputs[:, : config.WINDOW_BITS], (1, config.WIDTH // config.WINDOW_BITS))


@dataclass(frozen=True)
class FixtureRows:
    points: NDArray[np.uint64]
    labels: NDArray[np.uint8]
    diff10: NDArray[np.uint8] | None
    diff3_true: NDArray[np.uint8] | None
    endpoints_sha256: str


@dataclass(frozen=True, init=False, repr=False)
class FixturePanel:
    _features: bytes
    _labels: bytes
    _width: int

    def __init__(self, features: NDArray[np.float32], labels: NDArray[np.uint8]) -> None:
        if (features.dtype != np.dtype(np.float32) or features.ndim != 2
                or labels.dtype != np.dtype(np.uint8) or labels.shape != (len(features), 1)
                or not len(labels) or not np.isfinite(features).all()
                or not ((labels == 0) | (labels == 1)).all()):
            raise ValueError('invalid fixture panel')
        object.__setattr__(self, '_features', features.tobytes())
        object.__setattr__(self, '_labels', labels.tobytes())
        object.__setattr__(self, '_width', features.shape[1])

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def features(self) -> NDArray[np.float32]:
        return np.frombuffer(self._features, dtype=np.float32).reshape(len(self), self._width)

    @property
    def labels(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 1)

    def batch(self, indices: NDArray[np.intp]) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        return self.features[indices], self.labels[indices]


@dataclass(frozen=True, init=False, repr=False)
class FixtureScored:
    endpoints_sha256: str
    _logits: bytes

    def __init__(self, endpoints_sha256: str, logits: NDArray[np.float32]) -> None:
        if (not isinstance(endpoints_sha256, str) or len(endpoints_sha256) != 64
                or logits.dtype != np.dtype(np.float32) or logits.shape != (len(logits), 1)
                or not np.isfinite(logits).all()):
            raise ValueError('invalid fixture score rows')
        object.__setattr__(self, 'endpoints_sha256', endpoints_sha256)
        object.__setattr__(self, '_logits', logits.tobytes())

    @property
    def logits(self) -> NDArray[np.float32]:
        return np.frombuffer(self._logits, dtype=np.float32).reshape(-1, 1)


class FixturePanels:
    def __init__(self, trace: list[tuple[object, ...]], meter: Meter) -> None:
        self.audit: dict[str, object] = {'fixture': True}
        self._trace = trace
        self._meter = meter
        self._offset = 0

    def panel(self, split: str) -> FixtureRows:
        rows = _SIZES[split]
        self._trace.append(('panel', split))
        blocks = 0 if split == 'source_train' else (4 if split == 'test' else 2) * rows
        self._meter.reserve('real_blocks', blocks)
        points = np.arange(self._offset, self._offset + 2 * rows, dtype=np.uint64).reshape(-1, 2)
        self._offset += 2 * rows
        labels = (np.arange(rows, dtype=np.uint8) % 2).reshape(-1, 1)
        if split == 'source_train':
            diff10 = None
            true3 = None
        else:
            diff10 = ((np.arange(rows)[:, None] + np.arange(config.WIDTH)) % 2).astype(np.uint8)
            true3 = (((np.arange(rows)[:, None] + np.arange(config.WINDOW_BITS)) % 2)
                     .astype(np.uint8) if split == 'test' else None)
        self._meter.complete('real_blocks', blocks)
        return FixtureRows(points, labels, diff10, true3,
                           sha256(points.astype('<u8').tobytes()).hexdigest())


def _predicted_diff3(points: NDArray[np.uint64],
                     predict: Callable[[Floats], Floats], meter: Meter) -> Floats:
    rows = len(points)
    meter.reserve('forward_rows', 2 * rows)
    left = predict(_bits(points[:, 0]))
    right = predict(_bits(points[:, 1]))
    result = ((left[:, : config.WINDOW_BITS] >= 0)
              ^ (right[:, : config.WINDOW_BITS] >= 0)).astype(np.float32)
    meter.complete('forward_rows', 2 * rows)
    return result


def _downstream(pairs: FixtureRows, scored: FixtureScored) -> dict[str, FixturePanel]:
    assert pairs.diff10 is not None and pairs.diff10.shape == (len(pairs.points), config.WIDTH)
    assert scored.endpoints_sha256 == pairs.endpoints_sha256
    rows = len(pairs.points)
    zeros = np.zeros((rows, config.WIDTH), dtype=np.float32)
    diff10 = pairs.diff10.astype(np.float32)
    score3 = scored.logits
    return {
        'diff10': FixturePanel(np.concatenate((diff10, np.zeros((rows, 1), np.float32)), axis=1),
                               pairs.labels),
        'score3-only': FixturePanel(np.concatenate((zeros, score3), axis=1), pairs.labels),
        'joint': FixturePanel(np.concatenate((diff10, score3), axis=1), pairs.labels),
    }


def _measure(labels: Labels, logits: Floats) -> dict[str, object]:
    assert labels.dtype == np.dtype(np.uint8) and labels.shape == (len(labels), 1)
    assert logits.dtype == np.dtype(np.float32) and logits.shape == labels.shape
    return scoring.measure(labels, logits)


class FixtureEngine:
    def __init__(self, slot: str, width: int, trace: list[tuple[object, ...]],
                 fault: str | None) -> None:
        self.slot = slot
        self.width = width
        self.trace = trace
        self.fault = fault
        self.restored = False
        self.updates = 0

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        assert inputs.dtype == np.dtype(np.float32) and inputs.shape[1] == self.width
        self.trace.append(('train_forward', self.slot, len(inputs)))

        def backward(labels: Labels) -> float:
            assert labels.dtype == np.dtype(np.uint8) and labels.shape == (len(inputs), 1)
            return .5

        return backward

    def update(self) -> None:
        if self.fault == 'fit' and self.slot == config.SLOTS[-1]:
            raise ValueError('artificial update failure')
        self.updates += 1

    def predict(self, inputs: Floats) -> Floats:
        if not self.restored:
            raise ValueError('classifier requires strict checkpoint restore before evaluation')
        assert inputs.dtype == np.dtype(np.float32) and inputs.shape[1] == self.width
        self.trace.append(('predict', self.slot, len(inputs)))
        return inputs[:, :1].copy()

    def dump(self) -> bytes:
        self.trace.append(('save', self.slot))
        return f'{self.slot}:{self.width}'.encode('ascii')

    def restore(self, raw: bytes) -> None:
        self.trace.append(('restore', self.slot))
        if self.fault == 'score3-reload' and self.slot == 'score3':
            raise ValueError('artificial score3 restore failure')
        if self.fault == 'downstream-reload' and self.slot == config.SLOTS[-1]:
            raise ValueError('artificial downstream restore failure')
        if raw != f'{self.slot}:{self.width}'.encode('ascii'):
            raise ValueError('artificial damaged checkpoint')
        self.restored = True


def _args(tmp_path: Path, cfg: Path) -> list[str]:
    return ['--plugin', _PLUGIN, 'run', '--config', str(cfg), '--root', str(tmp_path),
            '--run-id', config.RUN_ID, '--deadline-utc', '2030-01-01T00:01:00Z']


def test_stdlib_check_and_frozen_counts(tmp_path: Path) -> None:
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_ROOT / name)
                                                       for name in ('src', 'plugins', 'tests'))}
    result = subprocess.run([sys.executable, '-B', '-S', '-m', 'cipher_lab', '--plugin', _PLUGIN,
                             'check', '--config', str(_CONFIG)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, check=True)
    recipe = json.loads(result.stdout)['recipe']
    assert recipe == json.loads(_CONFIG.read_text(encoding='utf-8'))
    assert recipe['split_rows'] == {'source_train': 32768, 'train': 32768,
                                    'dev': 8192, 'test': 65536}
    assert recipe['split_seed'] == 2026120710
    assert recipe['slots'] == ['score3', 'diff10', 'score3-only', 'joint']
    assert recipe['fits'] == 4
    assert recipe['updates_per_fit'] == 2560
    assert recipe['count_caps'] == {'real_blocks': 344082, 'null_words': 0,
                                    'optimizer_updates': 10240, 'forward_rows': 3293184}
    assert recipe['work_caps'] == {
        'fits': 4, 'train_presentations': 2621440, 'dev_forward_pairs': 24576,
        'test_forward_pairs': 196608, 'frozen_predictor_endpoints': 278528,
        'score3_predicted_pairs': 106496, 'score3_true_pairs': 65536,
        'label_blocks': 344082,
    }
    assert not list(tmp_path.iterdir())


def test_source_identity_pins_owner_and_frozen_predictor_closure() -> None:
    identity = cli.source_identity()
    prefix = cli.__package__.replace('.', '/')
    for module in ('__init__', 'config', 'data', 'features', 'model', 'runtime',
                   'training', 'cli', 'score', 'report'):
        key = f'{prefix}/{module}.py'
        assert identity[key] == sha256((_ROOT / 'plugins' / key).read_bytes()).hexdigest()
    predictor = 'cipher_lab_plugins/direct_block/present_r3_predicted_window/runtime.py'
    assert predictor in identity
    assert len(cli.release_source_sha256(identity)) == 64


def test_required_config_exports_and_model_order() -> None:
    assert config.SPLIT_ROWS == {'source_train': 32768, 'train': 32768,
                                 'dev': 8192, 'test': 65536}
    assert config.SPLIT_SEED == 2026120710
    assert config.DOMAIN == 'cipher-lab/present80/w3-10/v1'
    assert config.BATCH_SIZE == 256
    assert config.WINDOW_BITS == 16
    assert config.WIDTH == 64
    assert config.DOWNSTREAM_SLOTS == ('diff10', 'score3-only', 'joint')
    assert config.KAT_BLOCKS == 18
    assert config.SLOTS == ('score3', 'diff10', 'score3-only', 'joint')
    assert config.SOURCE_SLOT == 'score3'
    assert config.PARAMETERS == {'score3': 18817, 'diff10': 25089,
                                 'score3-only': 25089, 'joint': 25089}
    assert config.count_caps() == {'real_blocks': 344082, 'null_words': 0,
                                   'optimizer_updates': 10240, 'forward_rows': 3293184}
    assert config.work_caps()['label_blocks'] == 344082


def test_model_geometry_initialization_and_runtime_identity(
        monkeypatch: pytest.MonkeyPatch) -> None:
    seed = torch.random.get_rng_state()
    a, b = model.build(16, config.INIT_SEED), model.build(16, config.INIT_SEED)
    assert torch.equal(seed, torch.random.get_rng_state())
    assert a is not b and sum(p.numel() for p in a.parameters()) == 18817
    first, second = list(a.parameters()), list(b.parameters())
    assert [tuple(p.shape) for p in first] == [(128, 16), (128,), (128, 128), (128,),
                                               (1, 128), (1,)]
    assert all(x.dtype == torch.float32 and x.data_ptr() != y.data_ptr() and torch.equal(x, y)
               for x, y in zip(first, second, strict=True))
    wide = model.build(65, config.INIT_SEED)
    assert sum(p.numel() for p in wide.parameters()) == 25089
    with pytest.raises(ValueError):
        model.build(64, config.INIT_SEED)
    with pytest.raises(ValueError):
        model.build(16, -1)

    class _Optimizer:
        state: dict[str, object] = {}

    monkeypatch.setattr(torch.optim, 'RMSprop',
                        lambda parameters, **options: _Optimizer())
    arm: dict[str, object] = {}
    engine = runtime.make_engine(torch.device('cpu'), 'joint', arm)
    assert arm['parameters'] == 25089
    assert arm['checkpoint_identity'] == f'{config.METHOD}/joint/e{config.EPOCHS}'
    with pytest.raises(ValueError, match='strict checkpoint restore'):
        engine.predict(np.zeros((1, 65), np.float32))
    raw = engine.dump()
    engine.restore(raw)
    monkeypatch.setattr(matched_runtime._MatchedEngine, 'predict',
                        lambda self, inputs: np.zeros((len(inputs), 1), np.float32))
    np.testing.assert_array_equal(engine.predict(np.zeros((1, 65), np.float32)), [[0.]])
    with pytest.raises(ValueError, match='slot'):
        runtime.make_engine(torch.device('cpu'), 'foreign', {})


def _clock() -> Clocks:
    return Clocks(wall=lambda: 0., cpu=lambda: 0.,
                  utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))


@pytest.mark.parametrize('fault', [None, 'score3-reload', 'downstream-reload', 'fit',
                                  'dev', 'test', 'corrupt', 'source', 'stop'])
def test_owned_cycle_and_terminal_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           capsys: pytest.CaptureFixture[str],
                                           fault: str | None) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict(_SIZES))
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    monkeypatch.setattr(config, 'GPU_DEVICE', 'cpu')
    monkeypatch.setattr(config, 'CAPS', config.count_caps())
    cfg = tmp_path / 'fixture.json'
    cfg.write_text(json.dumps(config.recipe()), encoding='utf-8')
    trace: list[tuple[object, ...]] = []
    measured: list[str] = []
    saved_score: dict[str, object] = {}
    reports: list[dict[str, object]] = []
    drift = False
    read_counts: dict[str, int] = {}
    score_call: dict[str, Any] = {}

    def source() -> dict[str, str]:
        return {'fixture/owner.py': ('b' if drift else 'a') * 64}

    def load() -> Callable[[Floats], Floats]:
        trace.append(('predictor',))
        return _prediction

    def make(slot: str, arm: dict[str, object]) -> FixtureEngine:
        trace.append(('make', slot))
        width = config.WINDOW_BITS if slot == config.SOURCE_SLOT else config.WIDTH + 1
        arm['checkpoint_identity'] = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
        arm['parameters'] = config.PARAMETERS[slot]
        return FixtureEngine(slot, width, trace, fault)

    def gate(meter: Meter) -> None:
        trace.append(('kat',))
        meter.reserve('real_blocks', config.KAT_BLOCKS)
        meter.complete('real_blocks', config.KAT_BLOCKS)

    def measure(labels: Labels, logits: Floats) -> dict[str, object]:
        nonlocal drift
        measured.append('measure')
        trace.append(('measure',))
        if fault == 'dev' and len(measured) == 2:
            raise ValueError('artificial DEV failure')
        if fault == 'source' and len(measured) == 3:
            drift = True
        return _measure(labels, logits)

    def score(labels: Labels, downstream_logits: Mapping[str, Floats],
              predicted_diff3: Floats, true_diff3: Floats | NDArray[np.uint8],
              predicted_score3: Floats, true_score3: Floats) -> dict[str, object]:
        trace.append(('score',))
        if fault == 'test':
            raise ValueError('artificial TEST score failure')
        if fault == 'stop':
            raise Stopped('WALL_LIMIT')
        assert set(downstream_logits) == set(config.DOWNSTREAM_SLOTS)
        assert labels.shape == (len(labels), 1) and len(labels) == _SIZES['test']
        assert predicted_diff3.shape == (len(labels), config.WINDOW_BITS)
        assert true_diff3.shape == (len(labels), config.WINDOW_BITS)
        assert predicted_score3.shape == true_score3.shape == labels.shape
        assert all(logits.shape == labels.shape for logits in downstream_logits.values())
        expected = ((np.arange(len(labels))[:, None] + np.arange(config.WINDOW_BITS)) % 2)
        np.testing.assert_array_equal(true_diff3, expected)
        np.testing.assert_array_equal(predicted_score3, predicted_diff3[:, :1])
        np.testing.assert_array_equal(true_score3, expected[:, :1])
        np.testing.assert_array_equal(labels[:, 0], np.arange(len(labels)) % 2)
        score_call.update(labels=labels.copy(), predicted=predicted_diff3.copy(),
                          true=true_diff3.copy(), predicted_score=predicted_score3.copy(),
                          true_score=true_score3.copy(),
                          downstream={name: value.copy()
                                      for name, value in downstream_logits.items()})
        saved_score.update(scoring.test(labels, downstream_logits, predicted_diff3,
                                        true_diff3, predicted_score3, true_score3))
        return saved_score

    def execute(meter: Meter, store: RunStore, summary: dict[str, object], *,
                work: dict[str, int]) -> None:
        training.run(
            meter, store, summary, work=work, gate=gate, load_predictor=load,
            make_panels=lambda value: FixturePanels(trace, value), make_engine=make,
            make_scored=FixtureScored,
            predicted_diff3=_predicted_diff3,
            downstream=cast(Callable[[training.PairRows, training.Scored],
                                     dict[str, training.Panel]], _downstream),
            measure=measure, score_test=score,
        )

    original_read = RunStore.read_model

    def read(store: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
        read_counts[ref] = read_counts.get(ref, 0) + 1
        if fault == 'corrupt' and ref == f'model/{config.SLOTS[-1]}.pt' and read_counts[ref] == 2:
            raise ArtifactError('HASH_MISMATCH')
        return original_read(store, ref, digest, max_bytes)

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        reports.append(saved)
        return scoring_report.report_files(saved)

    monkeypatch.setattr(RunStore, 'read_model', read)
    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, '_report', report)
    monkeypatch.setattr(cli, '_device', lambda: {'device': 'fixture'})
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'Clocks', _clock)
    monkeypatch.setattr(cli, 'source_identity', source)
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_SOURCE))
    code = native(_args(tmp_path, cfg))
    saved = read_saved(tmp_path, config.RUN_ID)
    summary = cast(dict[str, Any], saved['summary'])
    counts = cast(dict[str, Any], saved['counts'])
    if fault is None:
        assert (code, saved['status']) == (0, 'SUCCEEDED')
        assert reports == [saved]
        assert summary['test'] == saved_score and summary['test_admitted'] is True
        assert summary['work'] == {f'{stage}_{unit}': cap for stage in ('attempted', 'completed')
                                   for unit, cap in config.work_caps().items()}
        for kind, cap in config.count_caps().items():
            assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == cap
        assert measured == ['measure'] * 3
        assert trace.count(('score',)) == 1
        assert trace.count(('kat',)) == 1
        assert sum(1 for item in trace if item[0] == 'save') == 4
        assert sum(1 for item in trace if item[0] == 'restore') == 4
        assert [item[1] for item in trace if item[0] == 'make'] == list(config.SLOTS)
        test_at = trace.index(('panel', 'test'))
        assert test_at > max(i for i, item in enumerate(trace)
                             if item[0] == 'restore')
        assert test_at > max(i for i, item in enumerate(trace)
                             if item[0] == 'measure')
        assert score_call['labels'].shape == (_SIZES['test'], 1)
        assert set(cast(dict[str, object], score_call['downstream'])) == set(
            config.DOWNSTREAM_SLOTS)
        result_dir = tmp_path / 'result' / config.RUN_ID
        assert {path.name for path in result_dir.iterdir()} == {
            'report.md', 'index.html', 'source.json'}
        for name in ('report.md', 'index.html'):
            text = (result_dir / name).read_text(encoding='utf-8')
            assert 'TEST 未提交' not in text and 'TEST 证据不一致' not in text
            assert 'TEST 留出配对分母：8' in text and '整窗一致率' in text
            assert re.search(r'\d+\.\d{4}%', text) is not None
        return
    assert saved['status'] == ('STOPPED' if fault == 'stop' else 'FAILED')
    assert 'test' not in summary
    if fault in ('score3-reload', 'downstream-reload', 'fit', 'dev', 'corrupt', 'source'):
        assert ('panel', 'test') not in trace
        assert summary['test_admitted'] is False
    if fault == 'score3-reload':
        assert ('panel', 'train') not in trace
        assert summary['arms']['score3']['best_reloaded'] is False
        assert summary['work']['attempted_fits'] == 1
        assert summary['work']['completed_fits'] == 1
    elif fault == 'downstream-reload':
        assert summary['arms']['joint']['best_reloaded'] is False
        assert ('panel', 'dev') not in trace
        assert summary['work']['completed_fits'] == 4
    elif fault == 'fit':
        assert summary['work']['attempted_fits'] == 4
        assert summary['work']['completed_fits'] == 3
        assert counts['attempted_optimizer_updates'] == counts['completed_optimizer_updates'] + 1
    elif fault == 'dev':
        assert len(measured) == 2
        assert summary['work']['attempted_dev_forward_pairs'] == 2 * _SIZES['dev']
        assert summary['work']['completed_dev_forward_pairs'] == 2 * _SIZES['dev']
    elif fault == 'corrupt':
        assert summary['reason'] == 'HASH_MISMATCH'
        assert set(summary['verification_evidence']) == {'arms', 'panel_digests', 'work'}
        assert all(summary['arms'][slot]['best_reloaded'] for slot in config.SLOTS)
    elif fault == 'source':
        assert summary['reason'] == 'SOURCE_CHANGED'
    elif fault == 'test':
        assert summary['reason'] == 'TEST_SCORE_FAILED'
        assert all('dev' in summary['arms'][slot] for slot in config.DOWNSTREAM_SLOTS)
    elif fault == 'stop':
        assert summary['reason'] == 'WALL_LIMIT'
        assert ('panel', 'test') in trace
    assert json.loads(capsys.readouterr().err)['status'] == saved['status']
