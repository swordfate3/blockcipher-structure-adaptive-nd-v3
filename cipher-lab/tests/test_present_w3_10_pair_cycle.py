"""Artificial lifecycle tests for the paired PRESENT W(3,10) owner.

No real key, ciphertext, historical weight or scientific run is read. The fake
providers below implement only the public interfaces owned by Tasks A and B.
"""
from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r45_transfer import cli as r45
from cipher_lab_plugins.direct_block.present_w3_10_pair import report, score, training
from numpy.typing import NDArray

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_SIZES = {'train': 6, 'dev': 4, 'test': 8}
_METHOD = 'direct-block-present80-w3-10-pair-v1'
_SOURCE = {'fixture/owner.py': 'a' * 64}


def _bits(points: NDArray[np.uint64]) -> NDArray[np.float32]:
    shifts = np.arange(63, -1, -1, dtype=np.uint64)
    return ((points[:, None] >> shifts) & 1).astype(np.float32)


def _source_predict(inputs: Floats) -> Floats:
    assert inputs.dtype == np.float32 and inputs.ndim == 2 and inputs.shape[1] == 64
    return (inputs - .5).astype(np.float32)


def _source_score3(inputs: Floats) -> Floats:
    assert inputs.dtype == np.float32 and inputs.shape[1] == 32
    return (inputs.sum(axis=1, keepdims=True) - 8).astype(np.float32)


@dataclass(frozen=True, init=False, repr=False)
class _Rows:
    _points: bytes
    _labels: bytes
    _cipher10: bytes
    endpoints_sha256: str

    def __init__(self, points: NDArray[np.uint64], labels: NDArray[np.uint8],
                 cipher10: NDArray[np.uint8]) -> None:
        object.__setattr__(self, '_points', points.tobytes())
        object.__setattr__(self, '_labels', labels.tobytes())
        object.__setattr__(self, '_cipher10', cipher10.tobytes())
        object.__setattr__(self, 'endpoints_sha256',
                           sha256(points.astype('<u8').tobytes()).hexdigest())

    def __len__(self) -> int:
        return len(self._labels) // 1

    @property
    def points(self) -> NDArray[np.uint64]:
        return np.frombuffer(self._points, dtype=np.uint64).reshape(-1, 2)

    @property
    def labels(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 1)

    @property
    def cipher10(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._cipher10, dtype=np.uint8).reshape(-1, 128)


@dataclass(frozen=True, init=False, repr=False)
class _Panel:
    _features: bytes
    _labels: bytes

    def __init__(self, features: NDArray[np.float32], labels: NDArray[np.uint8]) -> None:
        if (features.dtype != np.float32 or features.ndim != 2
                or labels.dtype != np.uint8 or labels.shape != (len(features), 1)
                or not np.isfinite(features).all()):
            raise ValueError('invalid fixture panel')
        object.__setattr__(self, '_features', features.tobytes())
        object.__setattr__(self, '_labels', labels.tobytes())

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def features(self) -> NDArray[np.float32]:
        return np.frombuffer(self._features, dtype=np.float32).reshape(len(self), 129)

    @property
    def labels(self) -> NDArray[np.uint8]:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 1)

    def batch(self, indices: NDArray[np.intp]) -> tuple[Floats, Labels]:
        return self.features[indices], self.labels[indices]


class _Panels:
    def __init__(self, trace: list[tuple[object, ...]], meter: Meter) -> None:
        self.audit: dict[str, object] = {
            'key_id': 'K01', 'key_batch_sha256': 'c' * 64,
            'split_rows': dict(_SIZES), 'split_seed': 1,
            'split_domain': 'fixture/pair', 'difference': 0xD00000,
            'window_bits': 16, 'width': 64, 'cipher_bits': 128, 'kat_blocks': 2,
        }
        self._trace, self._meter, self._offset = trace, meter, 0

    def panel(self, split: str) -> _Rows:
        rows = _SIZES[split]
        self._trace.append(('panel', split))
        self._meter.reserve('real_blocks', 2 * rows)
        points = np.arange(self._offset, self._offset + 2 * rows, dtype=np.uint64).reshape(-1, 2)
        self._offset += 2 * rows + 3
        labels = (np.arange(rows, dtype=np.uint8) % 2).reshape(-1, 1)
        cipher = ((np.arange(rows)[:, None] + np.arange(128)) % 2).astype(np.uint8)
        self._meter.complete('real_blocks', 2 * rows)
        return _Rows(points, labels, cipher)


class _Engine:
    def __init__(self, slot: str, trace: list[tuple[object, ...]]) -> None:
        self.slot, self.trace, self.restored = slot, trace, False

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        self.trace.append(('train', self.slot, inputs.copy()))

        def backward(labels: Labels) -> float:
            self.trace.append(('labels', self.slot, labels.copy()))
            return .5

        return backward

    def update(self) -> None:
        self.trace.append(('update', self.slot))

    def dump(self) -> bytes:
        self.trace.append(('dump', self.slot))
        return f'{self.slot}:129'.encode('ascii')

    def restore(self, raw: bytes) -> None:
        self.trace.append(('restore', self.slot))
        if raw != f'{self.slot}:129'.encode('ascii'):
            raise ValueError('damaged fixture checkpoint')
        self.restored = True

    def predict(self, inputs: Floats) -> Floats:
        if not self.restored:
            raise ValueError('predict requires strict restore')
        self.trace.append(('predict', self.slot, inputs.copy()))
        if self.slot == 'baseline':
            logits = np.where(inputs[:, :1] >= .5, 1., -1.).astype(np.float32)
        else:
            logits = np.where(inputs[:, -1:] >= 0, 1., -1.).astype(np.float32)
        self.trace.append(('logits', self.slot, logits.copy()))
        return logits


def _config_module() -> Any:
    module: Any = ModuleType('cipher_lab_plugins.direct_block.present_w3_10_pair.config')
    module.RUN_ID = 'fixture-present-w3-10-pair'
    module.METHOD = _METHOD
    module.SLOTS = ('baseline', 'assisted')
    module.SPLIT_ROWS = dict(_SIZES)
    module.SPLIT_SEED, module.DOMAIN = 1, 'fixture/pair'
    module.WIDTH, module.WINDOW_BITS = 64, 16
    module.INPUT_BITS = 2 * module.WIDTH + 1
    module.BATCH_SIZE, module.KAT_BLOCKS = 2, 2
    module.EPOCHS, module.INIT_SEED, module.ORDER_SEED = 2, 73, 20261201
    module.CHECKPOINT_BYTES, module.GPU_DEVICE = 16_384, 'cpu'
    module.source_binding = lambda: {
        'predictor': {'run_id': 'fixture/predictor', 'sha256': 'd' * 64},
        'score3': {'run_id': 'fixture/score3', 'sha256': 'e' * 64}}

    def work_caps() -> dict[str, int]:
        rows = sum(_SIZES.values())
        return {'fits': 2, 'train_presentations': module.EPOCHS * _SIZES['train'] * 2,
                'dev_forward_pairs': 2 * _SIZES['dev'],
                'test_forward_pairs': 2 * _SIZES['test'],
                'frozen_predictor_endpoints': 2 * rows,
                'frozen_score_pairs': rows,
                'label_blocks': module.KAT_BLOCKS + 2 * rows}

    module.work_caps = work_caps
    return module


def _install(monkeypatch: pytest.MonkeyPatch, trace: list[tuple[object, ...]],
             meter: Meter, config: Any) -> None:
    package = importlib.import_module('cipher_lab_plugins.direct_block.present_w3_10_pair')
    data: Any = ModuleType(f'{package.__name__}.data')
    features: Any = ModuleType(f'{package.__name__}.features')
    runtime: Any = ModuleType(f'{package.__name__}.runtime')

    def gate(active: Meter) -> None:
        trace.append(('kat',))
        active.reserve('real_blocks', config.KAT_BLOCKS)
        active.complete('real_blocks', config.KAT_BLOCKS)

    def production(active: Meter) -> _Panels:
        trace.append(('panels',))
        return _Panels(trace, active)

    def materialize(pairs: _Rows, predict: Callable[[Floats], Floats],
                    score3: Callable[[Floats], Floats], active: Meter
                    ) -> tuple[dict[str, _Panel], Floats]:
        rows = len(pairs)
        trace.append(('materialize', rows))
        active.reserve('forward_rows', 2 * rows)
        left = predict(_bits(pairs.points[:, 0]))
        right = predict(_bits(pairs.points[:, 1]))
        active.complete('forward_rows', 2 * rows)
        windows = np.concatenate((left[:, :16] >= 0, right[:, :16] >= 0),
                                 axis=1).astype(np.float32)
        active.reserve('forward_rows', rows)
        s3 = score3(windows)
        active.complete('forward_rows', rows)
        cipher = pairs.cipher10.astype(np.float32)
        baseline = np.concatenate((cipher, np.zeros((rows, 1), np.float32)), axis=1)
        assisted = np.concatenate((cipher, s3), axis=1)
        trace.append(('materialized', rows, s3.copy(), pairs.labels.copy(), cipher.copy()))
        return {'baseline': _Panel(baseline, pairs.labels),
                'assisted': _Panel(assisted, pairs.labels)}, s3

    def load_sources(device: object) -> tuple[Callable[[Floats], Floats],
                                               Callable[[Floats], Floats]]:
        trace.append(('sources', str(device)))
        return _source_predict, _source_score3

    def make_engine(device: object, slot: str, arm: dict[str, object]) -> _Engine:
        trace.append(('make', str(device), slot))
        arm['parameters'] = 33_281
        arm['checkpoint_identity'] = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
        return _Engine(slot, trace)

    data.gate, data.production = gate, production
    features.materialize = materialize
    runtime.load_sources, runtime.make_engine = load_sources, make_engine
    runtime.configure = lambda device: {'device': str(device), 'fixture': True}
    for name, module in (('config', config), ('data', data),
                         ('features', features), ('runtime', runtime)):
        monkeypatch.setitem(sys.modules, f'{package.__name__}.{name}', module)
        monkeypatch.setattr(package, name, module, raising=False)


def _policy(caps: Mapping[str, int]) -> Policy:
    return Policy(2, 600, 600, '2030-01-02T00:00:00Z', real_blocks=caps['real_blocks'],
                  null_words=0, rss_stop_bytes=2**30, output_bytes=2**20,
                  optimizer_updates=caps['optimizer_updates'],
                  forward_rows=caps['forward_rows'])


def _clocks() -> Clocks:
    return Clocks(wall=lambda: 0., cpu=lambda: 0.,
                  utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))


def _meter(caps: Mapping[str, int]) -> Meter:
    return Meter(_policy(caps), _clocks(), lambda: 1)


def _count_caps(config: Any) -> dict[str, int]:
    caps = config.work_caps()
    return {'real_blocks': caps['label_blocks'], 'null_words': 0,
            'optimizer_updates': caps['fits'] * config.EPOCHS * (
                (config.SPLIT_ROWS['train'] + config.BATCH_SIZE - 1) // config.BATCH_SIZE),
            'forward_rows': sum(caps[name] for name in (
                'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
                'frozen_predictor_endpoints', 'frozen_score_pairs'))}


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
         fault: str | None = None) -> tuple[dict[str, object], dict[str, object],
                                            list[tuple[object, ...]], Any, RunStore]:
    config = _config_module()
    trace: list[tuple[object, ...]] = []
    caps = _count_caps(config)
    meter = _meter(caps)
    _install(monkeypatch, trace, meter, config)
    root = tmp_path / 'root'
    store = RunStore.claim(root, config.RUN_ID, output_bytes=2**20, needs_models=True,
                           model_slots=('baseline', 'assisted'),
                           source_supplier=lambda: dict(_SOURCE))
    store.write_snapshot({'recipe': {'method': config.METHOD, 'slots': list(config.SLOTS),
                                     'split_rows': dict(config.SPLIT_ROWS)},
                          'policy': {'wall_seconds': 600, 'cpu_seconds': 600},
                          'counts': meter.snapshot(), 'summary': {}})
    work = {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
            for unit in config.work_caps()}
    summary: dict[str, object] = {}
    if fault == 'checkpoint':
        original = RunStore.read_model
        reads: dict[str, int] = {}

        def read(active: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
            reads[ref] = reads.get(ref, 0) + 1
            if ref == 'model/baseline.pt' and reads[ref] == 2:
                raise ArtifactError('HASH_MISMATCH')
            return original(active, ref, digest, max_bytes)

        monkeypatch.setattr(RunStore, 'read_model', read)
    if fault == 'score':
        def fail(labels: Labels, baseline: Floats, assisted: Floats,
                 s3: Floats) -> dict[str, object]:
            raise ValueError('artificial TEST score failure')

        monkeypatch.setattr(score, 'test', fail)
    if fault in ('dev-empty', 'dev-bad'):
        original_measure = score.measure

        def bad_measure(labels: Labels, logits: Floats) -> dict[str, object]:
            if fault == 'dev-empty':
                return {}
            metrics = original_measure(labels, logits)
            return {**metrics, 'accuracy': 9.}

        monkeypatch.setattr(score, 'measure', bad_measure)
    try:
        training.production(meter, store, summary, work=work)
    except Exception as error:
        reason = {'checkpoint': 'HASH_MISMATCH', 'score': 'TEST_SCORE_FAILED',
                  'dev-empty': 'DEV_FAILED', 'dev-bad': 'DEV_FAILED'}.get(fault or '',
                                                                          'RUN_FAILED')
        store.finalize({'status': 'FAILED',
                        'summary': {**summary, 'reason': reason,
                                    'error': type(error).__name__},
                        'counts': meter.snapshot()})
    return read_saved(root, config.RUN_ID), summary, trace, config, store


def test_score_paired_direction_radius_and_decision(
        monkeypatch: pytest.MonkeyPatch) -> None:
    rows = 100
    labels = (np.arange(rows) % 2).astype(np.uint8).reshape(-1, 1)
    baseline = np.where(labels == 1, -1., 1.).astype(np.float32)
    assisted = np.where(labels == 1, 1., -1.).astype(np.float32)
    s3 = assisted.copy()
    original = score._measure
    calls: list[int] = []

    def measured(positive: NDArray[np.bool_], logits: Floats
                 ) -> tuple[dict[str, object], NDArray[np.bool_]]:
        calls.append(1)
        return original(positive, logits)

    monkeypatch.setattr(score, '_measure', measured)
    result = score.test(labels, baseline, assisted, s3)
    assert len(calls) == len(score.ARMS)
    assert set(result) == {'arms', 'paired', 'decision'}
    assert set(cast(dict[str, object], result['arms'])) == set(score.ARMS)
    first_arm = cast(dict[str, object], cast(dict[str, object], result['arms'])['baseline'])
    assert {'ci_lo', 'ci_hi'}.isdisjoint(first_arm)
    assert score.valid_metrics(first_arm, rows) == first_arm
    paired = cast(dict[str, object], result['paired'])
    assert (paired['wins'], paired['losses'], paired['ties']) == (rows, 0, 0)
    assert paired['difference'] == 1.
    radius = sqrt(2 * log(40) / rows)
    assert paired['radius'] == pytest.approx(radius)
    assert paired['ci_lo'] == pytest.approx(max(-1., 1. - radius))
    assert paired['ci_hi'] == pytest.approx(1.)
    assert cast(dict[str, object], result['decision'])['supported'] is True
    reverse = score.test(labels, assisted, baseline, s3)
    assert cast(dict[str, object], reverse['paired'])['difference'] == -1.
    assert cast(dict[str, object], reverse['decision'])['supported'] is False
    with pytest.raises(ValueError):
        score.test(labels, baseline.astype(np.float64), assisted, s3)
    with pytest.raises(ValueError):
        score.test(labels[:-1], baseline[:-1], assisted[:-1], s3[:-1])


def test_success_fixture_saved_numeric_test_and_actual_report(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, summary, trace, config, store = _run(tmp_path, monkeypatch)
    assert saved['status'] == 'SUCCEEDED'
    casts = cast(dict[str, Any], saved['summary'])
    counts = cast(dict[str, Any], saved['counts'])
    assert casts['phase'] == 'COMPLETE' and casts['test_admitted'] is True
    assert casts['public_kat'] == 'PASSED'
    expected_work = {f'{status}_{unit}': cap for status in ('attempted', 'completed')
                     for unit, cap in config.work_caps().items()}
    assert casts['work'] == expected_work
    for kind, cap in _count_caps(config).items():
        assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == cap

    # Both arms saw exactly the same permuted training batches and labels.
    batches: dict[str, list[tuple[bytes, bytes]]] = {slot: [] for slot in config.SLOTS}
    pending: dict[str, NDArray[np.float32]] = {}
    for item in trace:
        if item[0] == 'train':
            pending[cast(str, item[1])] = cast(NDArray[np.float32], item[2])
        elif item[0] == 'labels':
            slot = cast(str, item[1])
            batches[slot].append((pending[slot][:, :128].tobytes(),
                                  cast(NDArray[np.uint8], item[2]).tobytes()))
    assert batches['baseline'] == batches['assisted']
    assert trace.count(('kat',)) == 1
    assert [item[1] for item in trace if item[0] == 'panel'] == ['train', 'dev', 'test']
    test_panel = trace.index(('panel', 'test'))
    assert test_panel > max(index for index, item in enumerate(trace)
                            if item[0] == 'restore')
    dev_predicts = [index for index, item in enumerate(trace)
                    if item[0] == 'predict' and index < test_panel]
    assert dev_predicts and test_panel > max(dev_predicts)
    assert sum(1 for item in trace if item[0] == 'dump') == 2
    assert sum(1 for item in trace if item[0] == 'restore') == 2

    materialized = [item for item in trace if item[0] == 'materialized']
    test_s3, test_labels, _ = cast(tuple[NDArray[np.float32], NDArray[np.uint8],
                                         NDArray[np.float32]], materialized[2][2:])
    test_start = trace.index(materialized[2])
    logits = {slot: np.concatenate([cast(NDArray[np.float32], item[2])
                                   for item in trace[test_start:]
                                   if item[0] == 'logits' and item[1] == slot], axis=0)
              for slot in config.SLOTS}
    expected = score.test(test_labels, logits['baseline'], logits['assisted'], test_s3)
    assert casts['test'] == expected
    assert casts['test']['paired']['rows'] == _SIZES['test']
    assert casts['test']['paired']['wins'] + casts['test']['paired']['losses'] \
        + casts['test']['paired']['ties'] == _SIZES['test']
    assert casts['arms']['baseline']['dev']['rows'] == _SIZES['dev']
    assert casts['arms']['assisted']['dev']['rows'] == _SIZES['dev']

    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    store.write_report_files(files)
    result_dir = tmp_path / 'root' / 'result' / config.RUN_ID
    assert {path.name for path in result_dir.iterdir()} == set(files)
    markdown = (result_dir / 'report.md').read_text(encoding='utf-8')
    page = (result_dir / 'index.html').read_text(encoding='utf-8')
    source = json.loads((result_dir / 'source.json').read_text(encoding='ascii'))
    assert source == {'schema': 1, 'run_id': config.RUN_ID,
                      'run_ref': f'data/{config.RUN_ID}/run.json',
                      'run_sha256': saved['run_sha256']}
    for text in (markdown, page):
        assert 'assisted − baseline' in text and '✓' not in text
        assert '不公开特征列、端点或样本数据' in text
    assert 'TEST 未提交' not in markdown and 'TEST 未提交' not in page
    assert '第 129 列（零基 128）' in markdown
    assert 'source.score3.sha256' in markdown and 'e' * 64 in markdown

    missing = deepcopy(saved)
    missing_arms = cast(dict[str, Any], missing['summary'])['arms']
    del missing_arms['baseline']['dev']
    empty = deepcopy(saved)
    cast(dict[str, Any], empty['summary'])['arms']['baseline']['dev'] = {}
    malformed = deepcopy(saved)
    cast(dict[str, Any], malformed['summary'])['arms']['assisted']['dev']['accuracy'] = .1
    for broken in (missing, empty, malformed):
        with pytest.raises(ValueError, match='complete paired PRESENT result required'):
            report.report_files(broken)


@pytest.mark.parametrize('fault', ['dev-empty', 'dev-bad'])
def test_invalid_dev_blocks_test_acquisition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             fault: str) -> None:
    saved, _, trace, _, _ = _run(tmp_path, monkeypatch, fault=fault)
    assert saved['status'] == 'FAILED'
    final = cast(dict[str, Any], saved['summary'])
    assert final['reason'] == 'DEV_FAILED'
    assert final['error'] == 'ValueError'
    assert final['test_admitted'] is False
    assert 'test' not in final
    assert ('panel', 'test') not in trace
    for slot in ('baseline', 'assisted'):
        assert 'dev' not in final['arms'][slot]
    files = report.report_files(saved)
    text = files['report.md'].decode('utf-8')
    assert 'TEST 未提交' in text and 'DEV_FAILED' in text


def test_on_disk_checkpoint_damage_after_dev_blocks_test(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config_module()
    trace: list[tuple[object, ...]] = []
    caps = _count_caps(config)
    _install(monkeypatch, trace, _meter(caps), config)
    root = tmp_path / 'owned'
    work: dict[str, int] = {}

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        work.update({f'{status}_{unit}': 0 for status in ('attempted', 'completed')
                     for unit in config.work_caps()})
        training.production(meter, store, summary, work=work)

    original = RunStore.read_model
    reads: dict[str, int] = {}

    def read(store: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
        reads[ref] = reads.get(ref, 0) + 1
        if ref == 'model/baseline.pt' and reads[ref] == 2:
            path = root / 'models' / config.RUN_ID / 'baseline.pt'
            path.write_bytes(path.read_bytes() + b'!')
        return original(store, ref, digest, max_bytes)

    monkeypatch.setattr(RunStore, 'read_model', read)
    code = r45._run_owned(
        root, config.RUN_ID, {'method': config.METHOD,
                              'split_rows': dict(config.SPLIT_ROWS)}, _policy(caps), _clocks(),
        expected_run_id=config.RUN_ID, method=config.METHOD, slots=config.SLOTS,
        source=lambda: dict(_SOURCE), rss=lambda: 1, device=lambda: {'device': 'cpu'},
        execute=execute, report=report.report_files,
        work_summary=lambda actual, arms: dict(work),
        enforce_failure_report_deadline=True, recover_unreadable_run=True)
    record = cast(dict[str, Any], json.loads(
        (root / 'data' / config.RUN_ID / 'run.json').read_text(encoding='utf-8')))
    final = cast(dict[str, Any], record['summary'])
    assert code == 4 and record['status'] == 'FAILED'
    assert final['reason'] == 'HASH_MISMATCH'
    assert final.get('test_admitted') is not True
    assert 'test' not in final
    assert ('panel', 'test') not in trace
    assert 'dev' in final['arms']['baseline'] and 'dev' in final['arms']['assisted']
    assert not (root / 'result' / config.RUN_ID / 'report.md').exists()


def test_bad_checkpoint_before_test_retains_no_test(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    saved, summary, trace, config, _ = _run(tmp_path, monkeypatch, fault='checkpoint')
    assert saved['status'] == 'FAILED'
    final = cast(dict[str, Any], saved['summary'])
    assert final['reason'] == 'HASH_MISMATCH'
    assert final['test_admitted'] is False
    assert 'test' not in final
    assert ('panel', 'test') not in trace
    assert final['arms']['baseline']['best_reloaded'] is True
    assert final['arms']['assisted']['best_reloaded'] is True
    # Both DEV diagnostics survive even though TEST is never acquired.
    assert 'dev' in final['arms']['baseline'] and 'dev' in final['arms']['assisted']
    files = report.report_files(saved)
    assert 'TEST 未提交' in files['report.md'].decode('utf-8')
    assert 'HASH_MISMATCH' in files['report.md'].decode('utf-8')


def test_score_failure_keeps_no_test_result(tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, _, _ = _run(tmp_path, monkeypatch, fault='score')
    assert saved['status'] == 'FAILED'
    final = cast(dict[str, Any], saved['summary'])
    assert final['reason'] == 'TEST_SCORE_FAILED'
    assert final['test_admitted'] is True
    assert 'test' not in final
    assert ('panel', 'test') in trace
    assert [item[1] for item in trace if item[0] == 'panel'] == ['train', 'dev', 'test']
    files = report.report_files(saved)
    text = files['report.md'].decode('utf-8')
    assert 'TEST 未提交' in text and 'TEST_SCORE_FAILED' in text
    assert 'assisted − baseline' not in text
