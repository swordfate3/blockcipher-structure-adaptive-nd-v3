"""Artificial lifecycle checks for the distilled PRESENT W(3,10) owner.

No real key, ciphertext, historical weight or scientific fit is read. The fake
providers below implement only the public interfaces owned by Tasks A and B.
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block import fit as fitting
from cipher_lab_plugins.direct_block.present_w3_10_distill import (
    cli,
    report,
    score,
    training,
)
from cipher_lab_plugins.direct_block.present_w3_10_distill import (
    data as distill_data,
)
from cipher_lab_plugins.direct_block.present_w3_10_distill import (
    teacher as distill_teacher,
)
from cipher_lab_plugins.direct_block.present_w3_10_pair.data import PairRows
from cipher_lab_plugins.direct_block.skinny_r3_xor.cli import release_source_sha256
from numpy.typing import NDArray

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_SIZES = {'train': 6, 'dev': 4, 'test': 8}
_METHOD = 'direct-block-present80-w3-10-distill-v1'
_RUN_ID = 'fixture-present-w3-10-distill'
_SOURCE = {'fixture/owner.py': 'a' * 64}
_CONFIG = Path(__file__).resolve().parents[1] / 'configs/direct-block-present-w3-10-distill.json'


def _bits(cipher: NDArray[np.uint8]) -> NDArray[np.float32]:
    return cipher.astype(np.float32)


def _split_rows(split: str, offset: int) -> PairRows:
    rows = _SIZES[split]
    points = (np.arange(offset, offset + 2 * rows, dtype=np.uint64).reshape(-1, 2)
              + np.uint64(10_000))
    labels = (np.arange(rows, dtype=np.uint8) % 2).reshape(-1, 1)
    cipher = np.zeros((rows, 128), dtype=np.uint8)
    cipher[:, 0] = 1 - labels[:, 0]
    cipher[:, 1] = labels[:, 0]
    positions = np.arange(2, 128, dtype=np.uint64)
    cipher[:, 2:] = (points[:, :1] >> (positions % 64)) & 1
    return PairRows(points, labels, cipher)


class _Panels:
    def __init__(self, trace: list[tuple[object, ...]], meter: Meter) -> None:
        offset = 0
        self.rows: dict[str, PairRows] = {}
        for split in ('train', 'dev', 'test'):
            self.rows[split] = _split_rows(split, offset)
            offset += 2 * _SIZES[split] + 1
        self.audit: dict[str, object] = {
            'key_id': 'K01', 'key_batch_sha256': 'c' * 64,
            'split_rows': dict(_SIZES), 'split_seed': 1,
            'split_domain': 'fixture/distill', 'difference': 0xD00000,
            'window_bits': 16, 'width': 64, 'cipher_bits': 128, 'kat_blocks': 2,
            'slots': ['baseline', 'distilled'],
            'split_endpoints_sha256': {
                name: rows.endpoints_sha256 for name, rows in self.rows.items()},
        }
        self._trace, self._meter = trace, meter

    def panel(self, split: str) -> PairRows:
        self._trace.append(('panel', split))
        rows = self.rows[split]
        self._meter.reserve('real_blocks', 2 * len(rows))
        self._meter.complete('real_blocks', 2 * len(rows))
        return rows


class _Engine:
    def __init__(self, slot: str, trace: list[tuple[object, ...]]) -> None:
        self.slot, self.trace, self.restored = slot, trace, False

    def train_forward(self, inputs: fitting.Floats) -> Callable[[fitting.Labels], float]:
        assert inputs.dtype == np.float32 and inputs.shape[1] == 128
        assert np.all((inputs == 0) | (inputs == 1))
        self.trace.append(('train', self.slot, inputs.copy()))

        def backward(labels: fitting.Labels) -> float:
            assert labels.dtype == np.uint8 and labels.ndim == 2 and labels.shape[1] == 1
            self.trace.append(('labels', self.slot, labels.copy()))
            return .5

        return backward

    def train_forward_soft(self, inputs: fitting.Floats) -> Callable[[fitting.Floats], float]:
        assert inputs.dtype == np.float32 and inputs.shape[1] == 128
        assert np.all((inputs == 0) | (inputs == 1))
        self.trace.append(('soft_train', self.slot, inputs.copy()))

        def backward(targets: fitting.Floats) -> float:
            assert targets.dtype == np.float32 and targets.shape == (len(inputs), 1)
            assert np.isfinite(targets).all() and np.all((targets >= 0) & (targets <= 1))
            self.trace.append(('soft_targets', self.slot, targets.copy()))
            return .5

        return backward

    def update(self) -> None:
        self.trace.append(('update', self.slot))

    def dump(self) -> bytes:
        self.trace.append(('dump', self.slot))
        return f'{self.slot}:128'.encode('ascii')

    def restore(self, raw: bytes) -> None:
        self.trace.append(('restore', self.slot))
        if raw != f'{self.slot}:128'.encode('ascii'):
            raise ValueError('damaged fixture checkpoint')
        self.restored = True

    def predict(self, inputs: fitting.Floats) -> fitting.Floats:
        if not self.restored:
            raise ValueError('predict requires strict restore')
        assert inputs.dtype == np.float32 and inputs.shape[1] == 128
        assert np.all((inputs == 0) | (inputs == 1))
        self.trace.append(('predict', self.slot, inputs.copy()))
        column = 0 if self.slot == 'baseline' else 1
        logits = np.where(inputs[:, column] >= .5, 1., -1.).astype(np.float32).reshape(-1, 1)
        self.trace.append(('logits', self.slot, logits.copy()))
        return logits


def _source_predict(inputs: fitting.Floats) -> fitting.Floats:
    return np.zeros((len(inputs), 64), dtype=np.float32)


def _source_score3(inputs: fitting.Floats) -> fitting.Floats:
    assert inputs.dtype == np.float32 and inputs.shape[1] == 32
    return (np.arange(len(inputs), dtype=np.float32) - 2.5).reshape(-1, 1)


def _config_module() -> Any:
    module: Any = ModuleType('cipher_lab_plugins.direct_block.present_w3_10_distill.config')
    module.RUN_ID = _RUN_ID
    module.METHOD = _METHOD
    module.SLOTS = ('baseline', 'distilled')
    module.SPLIT_ROWS = dict(_SIZES)
    module.SPLIT_SEED, module.DOMAIN = 1, 'fixture/distill'
    module.WIDTH, module.WINDOW_BITS = 64, 16
    module.INPUT_BITS = 2 * module.WIDTH
    module.BATCH_SIZE, module.KAT_BLOCKS = 2, 2
    module.EPOCHS, module.INIT_SEED, module.ORDER_SEED = 2, 73, 20261201
    module.CHECKPOINT_BYTES, module.GPU_DEVICE = 16_384, 'cpu'
    module.PARAMETERS = 33_153
    module.SOURCE_PIN_ENV = 'PRESENT_W3_10_DISTILL_SOURCE_SHA256'
    module.source_binding = lambda: {
        'predictor': {'run_id': 'fixture/predictor', 'sha256': 'd' * 64},
        'score3': {'run_id': 'fixture/score3', 'sha256': 'e' * 64}}

    def work_caps() -> dict[str, int]:
        rows = sum(_SIZES.values())
        return {'fits': 2, 'train_presentations': module.EPOCHS * _SIZES['train'] * 2,
                'dev_forward_pairs': 2 * _SIZES['dev'],
                'test_forward_pairs': 2 * _SIZES['test'],
                'frozen_predictor_endpoints': 2 * _SIZES['train'],
                'frozen_score_pairs': _SIZES['train'],
                'label_blocks': module.KAT_BLOCKS + 2 * rows}

    module.work_caps = work_caps
    module.recipe = lambda: {
        'method': module.METHOD, 'run_id': module.RUN_ID, 'slots': list(module.SLOTS),
        'split_rows': dict(module.SPLIT_ROWS), 'input_bits': module.INPUT_BITS,
        'architecture': [128, 128, 128, 1], 'parameters': module.PARAMETERS,
        'work_caps': work_caps(),
        'source_binding': module.source_binding(),
    }
    return module


def _install(monkeypatch: pytest.MonkeyPatch, trace: list[tuple[object, ...]],
             meter: Meter, config: Any,
             prepared: list[Any], source_fault: str | None = None) -> None:
    package = importlib.import_module('cipher_lab_plugins.direct_block.present_w3_10_distill')
    data: Any = ModuleType(f'{package.__name__}.data')
    runtime: Any = ModuleType(f'{package.__name__}.runtime')

    def gate(active: Meter) -> None:
        trace.append(('kat',))
        active.reserve('real_blocks', config.KAT_BLOCKS)
        active.complete('real_blocks', config.KAT_BLOCKS)

    def production(active: Meter) -> _Panels:
        trace.append(('panels',))
        return _Panels(trace, active)

    def load_sources(device: object) -> tuple[Callable[[fitting.Floats], fitting.Floats],
                                               Callable[[fitting.Floats], fitting.Floats]]:
        trace.append(('sources', str(device)))

        def predict(inputs: fitting.Floats) -> fitting.Floats:
            trace.append(('source_predict', inputs.copy()))
            value = _source_predict(inputs)
            if source_fault == 'predict-nan':
                value[0, 0] = np.nan
            return value

        def score3(inputs: fitting.Floats) -> fitting.Floats:
            trace.append(('source_score', inputs.copy()))
            value = _source_score3(inputs)
            if source_fault == 'score-flipped':
                value = -value
            if source_fault == 'score-nan':
                value[0, 0] = np.nan
            return value

        return predict, score3

    def make_engine(device: object, slot: str, arm: dict[str, object]) -> _Engine:
        trace.append(('make', str(device), slot))
        arm['parameters'] = 33_153
        arm['checkpoint_identity'] = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
        return _Engine(slot, trace)

    original_prepare = distill_teacher.prepare_train

    def prepare(pairs: PairRows, predict: Callable[[fitting.Floats], fitting.Floats],
                score3: Callable[[fitting.Floats], fitting.Floats],
                active: Meter) -> Any:
        trace.append(('prepare_train', pairs.endpoints_sha256))
        result = original_prepare(pairs, predict, score3, active)
        prepared.append(result)
        return result

    monkeypatch.setattr(distill_teacher, 'prepare_train', prepare)
    data.gate, data.production = gate, production
    data.student_panel = distill_data.student_panel
    runtime.load_sources, runtime.make_engine = load_sources, make_engine
    runtime.device = lambda: 'cpu'
    runtime.configure = lambda device: {'device': str(device), 'fixture': True}
    for name, module in (('config', config), ('data', data), ('runtime', runtime)):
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
                                            list[tuple[object, ...]], Any, list[Any], RunStore]:
    config = _config_module()
    trace: list[tuple[object, ...]] = []
    prepared: list[Any] = []
    caps = _count_caps(config)
    meter = _meter(caps)
    _install(monkeypatch, trace, meter, config, prepared, source_fault=fault)
    root = tmp_path / 'root'
    store = RunStore.claim(root, config.RUN_ID, output_bytes=2**20, needs_models=True,
                           model_slots=config.SLOTS,
                           source_supplier=lambda: dict(_SOURCE))
    store.write_snapshot({'recipe': config.recipe(),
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
        def fail(labels: fitting.Labels, baseline: fitting.Floats,
                 distilled: fitting.Floats) -> dict[str, object]:
            raise ValueError('artificial TEST score failure')

        monkeypatch.setattr(score, 'test', fail)
    if fault == 'score-empty':
        original_test = score.test

        def empty(labels: fitting.Labels, baseline: fitting.Floats,
                  distilled: fitting.Floats) -> dict[str, object]:
            original_test(labels, baseline, distilled)
            return {'arms': {}, 'paired': {}, 'decision': {}}

        monkeypatch.setattr(score, 'test', empty)
    if fault in ('dev-empty', 'dev-bad'):
        original_measure = score.measure

        def bad_measure(labels: fitting.Labels,
                        logits: fitting.Floats) -> dict[str, object]:
            if fault == 'dev-empty':
                return {}
            metrics = original_measure(labels, logits)
            return {**metrics, 'accuracy': 9.}

        monkeypatch.setattr(score, 'measure', bad_measure)
    try:
        training.production(meter, store, summary, work=work)
    except Exception as error:
        reason = {'checkpoint': 'HASH_MISMATCH', 'score': 'TEST_SCORE_FAILED',
                  'score-empty': 'TEST_SCORE_FAILED',
                  'dev-empty': 'DEV_FAILED', 'dev-bad': 'DEV_FAILED'}.get(fault or '',
                                                                          'RUN_FAILED')
        store.finalize({'status': 'FAILED',
                        'summary': {**summary, 'reason': reason,
                                    'error': type(error).__name__},
                        'counts': meter.snapshot()})
    return read_saved(root, config.RUN_ID), summary, trace, config, prepared, store


def test_score_two_arms_paired_direction_radius_and_lower_bound() -> None:
    rows = 100
    labels = (np.arange(rows) % 2).astype(np.uint8).reshape(-1, 1)
    baseline = np.where(labels == 1, -1., 1.).astype(np.float32)
    distilled = np.where(labels == 1, 1., -1.).astype(np.float32)
    result = score.test(labels, baseline, distilled)
    assert score.ARMS == ('baseline', 'distilled')
    assert set(result) == {'arms', 'paired', 'decision'}
    assert set(cast(dict[str, object], result['arms'])) == set(score.ARMS)
    for arm in cast(dict[str, dict[str, object]], result['arms']).values():
        assert score.valid_metrics(arm, rows) == arm
    paired = cast(dict[str, object], result['paired'])
    assert (paired['wins'], paired['losses'], paired['ties']) == (rows, 0, 0)
    assert paired['difference'] == 1.
    radius = sqrt(2 * log(40) / rows)
    assert paired['radius'] == pytest.approx(radius)
    assert paired['ci_lo'] == pytest.approx(max(-1., 1. - radius))
    assert paired['ci_hi'] == pytest.approx(1.)
    decision = cast(dict[str, object], result['decision'])
    assert decision['primary'] == 'distilled-baseline'
    assert decision['criterion'] == 'paired_lower_bound_gt_zero'
    assert decision['supported'] is True
    reverse = score.test(labels, distilled, baseline)
    assert cast(dict[str, object], reverse['paired'])['difference'] == -1.
    assert cast(dict[str, object], reverse['decision'])['supported'] is False
    with pytest.raises(ValueError):
        score.test(labels, baseline.astype(np.float64), distilled)
    with pytest.raises(ValueError):
        score.test(labels[:-1], baseline[:-1], distilled[:-1])


@pytest.mark.parametrize('sign', [1, -1])
def test_success_fixture_teacher_is_train_only_and_test_is_one_shared_comparison(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sign: int) -> None:
    fault = 'score-flipped' if sign == -1 else None
    saved, summary, trace, config, prepared, store = _run(tmp_path, monkeypatch, fault=fault)
    assert saved['status'] == 'SUCCEEDED'
    final = cast(dict[str, Any], saved['summary'])
    counts = cast(dict[str, Any], saved['counts'])
    assert final['phase'] == 'COMPLETE' and final['test_admitted'] is True
    assert final['public_kat'] == 'PASSED'
    expected_work = {f'{status}_{unit}': cap for status in ('attempted', 'completed')
                     for unit, cap in config.work_caps().items()}
    assert final['work'] == expected_work
    for kind, cap in _count_caps(config).items():
        assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == cap

    # Only one TRAIN teacher preparation, bound to the TRAIN endpoint order.
    assert len(prepared) == 1
    train_rows = _Panels(trace, _meter(_count_caps(config))).rows['train']
    train_digest = train_rows.endpoints_sha256
    assert [item for item in trace if item[0] == 'prepare_train'] == [
        ('prepare_train', train_digest)]
    assert [item[1] for item in trace if item[0] == 'panel'] == ['train', 'dev', 'test']
    source_positions = [index for index, item in enumerate(trace)
                        if item[0] in ('source_predict', 'source_score')]
    fit_positions = [index for index, item in enumerate(trace)
                     if item[0] in ('train', 'soft_train')]
    assert source_positions and fit_positions
    assert max(source_positions) < min(fit_positions)

    # Baseline backpropagates hard labels; distilled only the bound soft targets.
    baseline_labels = [cast(NDArray[np.uint8], item[2]) for item in trace
                       if item[0] == 'labels' and item[1] == 'baseline']
    distilled_hard = [item for item in trace if item[0] == 'labels' and item[1] == 'distilled']
    baseline_soft = [item for item in trace if item[0] == 'soft_targets'
                     and item[1] == 'baseline']
    distilled_soft = [cast(NDArray[np.float32], item[2]) for item in trace
                      if item[0] == 'soft_targets' and item[1] == 'distilled']
    assert not distilled_hard and not baseline_soft
    assert baseline_labels and distilled_soft

    # Both students see identical 128-bit ciphertext batches in the shared order.
    hard_inputs = [cast(NDArray[np.float32], item[2]) for item in trace
                   if item[0] == 'train']
    soft_inputs = [cast(NDArray[np.float32], item[2]) for item in trace
                   if item[0] == 'soft_train']
    assert len(hard_inputs) == len(soft_inputs) == config.EPOCHS * (
        _SIZES['train'] // config.BATCH_SIZE)
    for left, right in zip(hard_inputs, soft_inputs, strict=True):
        np.testing.assert_array_equal(left, right)
        assert left.shape[1] == 128

    targets = prepared[0].targets
    source = sign * (np.arange(_SIZES['train'], dtype=np.float64) - 2.5)
    expected_targets = (0.5 * train_rows.labels + 0.5 / (1. + np.exp(-source[:, None])))
    np.testing.assert_allclose(targets, expected_targets, rtol=0, atol=1e-7)
    order = fitting.seeded_order(_SIZES['train'], config.ORDER_SEED)
    expected_input: list[NDArray[np.float32]] = []
    expected_hard: list[NDArray[np.uint8]] = []
    expected_soft: list[NDArray[np.float32]] = []
    for epoch in range(config.EPOCHS):
        at = order(epoch)
        for start in range(0, len(at), config.BATCH_SIZE):
            indices = at[start:start + config.BATCH_SIZE]
            expected_input.append(train_rows.cipher10[indices].astype(np.float32))
            expected_hard.append(train_rows.labels[indices])
            expected_soft.append(targets[indices])
    np.testing.assert_array_equal(np.concatenate(hard_inputs), np.concatenate(expected_input))
    np.testing.assert_array_equal(np.concatenate(baseline_labels), np.concatenate(expected_hard))
    np.testing.assert_array_equal(np.concatenate(distilled_soft), np.concatenate(expected_soft))
    assert np.any(targets != train_rows.labels.astype(np.float32))

    # Both final weights are dumped once and strictly restored before DEV/TEST.
    assert sum(1 for item in trace if item[0] == 'dump') == 2
    assert sum(1 for item in trace if item[0] == 'restore') == 2
    test_panel = trace.index(('panel', 'test'))
    assert test_panel > max(index for index, item in enumerate(trace)
                            if item[0] == 'restore')

    # DEV and TEST expose only the 128 ciphertext bits and the original hard labels.
    test_cipher = _Panels(trace, _meter(_count_caps(config))).rows['test']
    dev_cipher = _Panels(trace, _meter(_count_caps(config))).rows['dev']
    for split, pairs in (('dev', dev_cipher), ('test', test_cipher)):
        start = trace.index(('panel', split))
        end = trace.index(('panel', 'test')) if split == 'dev' else len(trace)
        for slot in config.SLOTS:
            seen = np.concatenate(
                [cast(NDArray[np.float32], item[2]) for item in trace[start:end]
                 if item[0] == 'predict' and item[1] == slot], axis=0)
            np.testing.assert_array_equal(seen, pairs.cipher10.astype(np.float32))
    assert final['arms']['baseline']['dev']['rows'] == _SIZES['dev']
    assert final['arms']['distilled']['dev']['rows'] == _SIZES['dev']

    # The sole TEST comparison is computed from the same reloaded logits.
    start = trace.index(('panel', 'test'))
    test_logits = {
        slot: np.concatenate([cast(NDArray[np.float32], item[2]) for item in trace[start:]
                              if item[0] == 'logits' and item[1] == slot], axis=0)
        for slot in config.SLOTS
    }
    expected = score.test(test_cipher.labels, test_logits['baseline'],
                          test_logits['distilled'])
    assert final['test'] == expected
    assert final['test']['paired']['rows'] == _SIZES['test']
    assert final['test']['paired']['candidate'] == 'distilled'
    assert 'frozen-source' not in final['test']['arms']
    assert final['panel_digests']['train']['teacher_endpoints_sha256'] == train_digest
    assert final['panel_digests']['train']['teacher_targets_sha256'] == sha256(
        np.ascontiguousarray(targets).tobytes()).hexdigest()

    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    store.write_report_files(files)
    result_dir = tmp_path / 'root' / 'result' / config.RUN_ID
    markdown = (result_dir / 'report.md').read_text(encoding='utf-8')
    page = (result_dir / 'index.html').read_text(encoding='utf-8')
    assert 'distilled − baseline' in markdown and 'distilled − baseline' in page
    assert '0.5·y + 0.5·sigmoid(s3)' in markdown
    assert '教师不在 DEV 或 TEST 前向' in markdown
    assert 'source.predictor.sha256' in markdown and 'd' * 64 in markdown
    assert 'TEST 未提交' not in markdown and 'TEST 未提交' not in page

    for broken in (
        _without_dev(saved),
        _with_empty_dev(saved),
        _with_bad_paired(saved),
        _with_extra_arm(saved),
    ):
        with pytest.raises(ValueError, match='complete distilled PRESENT result required'):
            report.report_files(broken)


def _without_dev(saved: dict[str, object]) -> dict[str, object]:
    broken = deepcopy(saved)
    del cast(dict[str, Any], broken['summary'])['arms']['baseline']['dev']
    return broken


def _with_empty_dev(saved: dict[str, object]) -> dict[str, object]:
    broken = deepcopy(saved)
    cast(dict[str, Any], broken['summary'])['arms']['distilled']['dev'] = {}
    return broken


def _with_bad_paired(saved: dict[str, object]) -> dict[str, object]:
    broken = deepcopy(saved)
    test = cast(dict[str, Any], cast(dict[str, Any], broken['summary'])['test'])
    test['paired']['difference'] = .5
    return broken


def _with_extra_arm(saved: dict[str, object]) -> dict[str, object]:
    broken = deepcopy(saved)
    test = cast(dict[str, Any], cast(dict[str, Any], broken['summary'])['test'])
    test['arms']['frozen-source'] = test['arms']['baseline']
    return broken


@pytest.mark.parametrize('fault', ['dev-empty', 'dev-bad'])
def test_invalid_dev_blocks_test_acquisition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             fault: str) -> None:
    saved, _, trace, _, _, _ = _run(tmp_path, monkeypatch, fault=fault)
    assert saved['status'] == 'FAILED'
    final = cast(dict[str, Any], saved['summary'])
    assert final['reason'] == 'DEV_FAILED'
    assert final['error'] == 'ValueError'
    assert final['test_admitted'] is False
    assert 'test' not in final
    assert ('panel', 'test') not in trace
    for slot in ('baseline', 'distilled'):
        assert 'dev' not in final['arms'][slot]
    text = report.report_files(saved)['report.md'].decode('utf-8')
    assert 'TEST 未提交' in text and 'DEV_FAILED' in text


def test_on_disk_checkpoint_damage_blocks_test_and_keeps_dev(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, _, _, _ = _run(tmp_path, monkeypatch, fault='checkpoint')
    assert saved['status'] == 'FAILED'
    final = cast(dict[str, Any], saved['summary'])
    assert final['reason'] == 'HASH_MISMATCH'
    assert final['test_admitted'] is False
    assert 'test' not in final
    assert ('panel', 'test') not in trace
    assert final['arms']['baseline']['best_reloaded'] is True
    assert final['arms']['distilled']['best_reloaded'] is True
    assert 'dev' in final['arms']['baseline'] and 'dev' in final['arms']['distilled']
    text = report.report_files(saved)['report.md'].decode('utf-8')
    assert 'TEST 未提交' in text and 'HASH_MISMATCH' in text


def test_score_failure_never_saves_a_partial_test_result(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, _, _, _ = _run(tmp_path, monkeypatch, fault='score')
    assert saved['status'] == 'FAILED'
    final = cast(dict[str, Any], saved['summary'])
    assert final['reason'] == 'TEST_SCORE_FAILED'
    assert final['test_admitted'] is True
    assert 'test' not in final
    assert ('panel', 'test') in trace
    assert [item[1] for item in trace if item[0] == 'panel'] == ['train', 'dev', 'test']
    text = report.report_files(saved)['report.md'].decode('utf-8')
    assert 'TEST 未提交' in text and 'TEST_SCORE_FAILED' in text
    assert 'distilled − baseline' not in text


def test_malformed_inner_score_aggregates_fail_before_finalize(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, _, _, _ = _run(tmp_path, monkeypatch, fault='score-empty')
    assert saved['status'] == 'FAILED'
    final = cast(dict[str, Any], saved['summary'])
    assert final['reason'] == 'TEST_SCORE_FAILED'
    assert final['test_admitted'] is True
    assert final['phase'] == 'TEST_SCORE'
    assert 'test' not in final
    assert [item[1] for item in trace if item[0] == 'panel'] == ['train', 'dev', 'test']
    text = report.report_files(saved)['report.md'].decode('utf-8')
    assert 'TEST 未提交' in text and 'TEST_SCORE_FAILED' in text
    assert 'distilled − baseline' not in text


@pytest.mark.parametrize('fault', ['predict-nan', 'score-nan'])
def test_nonfinite_teacher_output_charges_only_attempts_and_skips_fits(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    saved, _, trace, config, prepared, _ = _run(tmp_path, monkeypatch, fault=fault)
    assert saved['status'] == 'FAILED'
    final = cast(dict[str, Any], saved['summary'])
    assert final['reason'] == 'RUN_FAILED'
    assert final['phase'] == 'TRAIN_TEACHER'
    assert final['test_admitted'] is False and 'test' not in final
    assert prepared == []
    work = cast(dict[str, int], final['work'])
    assert work['attempted_fits'] == work['completed_fits'] == 0
    # The fixture TRAIN panel fits inside one provider batch at the frozen recipe.
    rows = _SIZES['train']
    cap = rows
    if fault == 'predict-nan':
        assert work['attempted_frozen_predictor_endpoints'] == cap
        assert work['completed_frozen_predictor_endpoints'] == 0
        expected_attempted, expected_completed = cap, 0
    else:
        assert work['attempted_frozen_predictor_endpoints'] == 2 * rows
        assert work['completed_frozen_predictor_endpoints'] == 2 * rows
        assert work['attempted_frozen_score_pairs'] == cap
        assert work['completed_frozen_score_pairs'] == 0
        expected_attempted, expected_completed = 2 * rows + cap, 2 * rows
    counts = cast(dict[str, int], saved['counts'])
    assert counts['attempted_forward_rows'] == expected_attempted
    assert counts['completed_forward_rows'] == expected_completed
    assert counts['attempted_optimizer_updates'] == counts['completed_optimizer_updates'] == 0
    assert not [item for item in trace
                if item[0] in ('make', 'train', 'soft_train', 'update')]


def test_cli_source_identity_pins_all_owned_modules() -> None:
    identity = cli.source_identity()
    root = _CONFIG.parents[1]
    for name in ('__init__', 'config', 'data', 'teacher', 'runtime', 'training',
                 'cli', 'score', 'report'):
        key = f'cipher_lab_plugins/direct_block/present_w3_10_distill/{name}.py'
        assert identity[key] == sha256(
            (root / 'plugins' / key).read_bytes()).hexdigest()
    for name in ('config', 'data', 'runtime', 'score'):
        key = f'cipher_lab_plugins/direct_block/present_w3_10_pair/{name}.py'
        assert identity[key] == sha256(
            (root / 'plugins' / key).read_bytes()).hexdigest()
    assert len(release_source_sha256(identity)) == 64


def test_stdlib_check_has_frozen_recipe_and_caps(tmp_path: Path) -> None:
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(
        str(_CONFIG.parents[1] / name) for name in ('src', 'plugins', 'tests'))}
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-m', 'cipher_lab', '--plugin',
         'cipher_lab_plugins.direct_block.present_w3_10_distill.cli',
         'check', '--config', str(_CONFIG)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True, timeout=60)
    recipe = json.loads(result.stdout)['recipe']
    assert recipe['run_id'] == 'innovation2-present-w3-10-distill-20261208'
    assert recipe['method'] == _METHOD
    assert recipe['slots'] == ['baseline', 'distilled']
    assert recipe['split_rows'] == {'train': 32768, 'dev': 8192, 'test': 65536}
    assert (recipe['split_seed'], recipe['domain']) == (
        2026120811, 'cipher-lab/present80/w3-10-distill/v1')
    assert recipe['input_bits'] == 128 and recipe['architecture'] == [128, 128, 128, 1]
    assert recipe['parameters'] == 33153
    assert recipe['work_caps'] == {
        'fits': 2, 'train_presentations': 1310720, 'dev_forward_pairs': 16384,
        'test_forward_pairs': 131072, 'frozen_predictor_endpoints': 65536,
        'frozen_score_pairs': 32768, 'label_blocks': 213010,
    }
    assert recipe['count_caps'] == {
        'real_blocks': 213010, 'null_words': 0,
        'optimizer_updates': 5120, 'forward_rows': 1556480,
    }
    assert not list(tmp_path.iterdir())
