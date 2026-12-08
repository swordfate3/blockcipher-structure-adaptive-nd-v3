"""Artificial lifecycle checks for the paired PRESENT R3->R7 screening owner.

No real key, ciphertext, historical weight or scientific fit is read. The fake
providers below implement only the public interfaces owned by Tasks B and D.
"""
from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from math import isclose, log, sqrt
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block import fit as fitting
from cipher_lab_plugins.direct_block.present_r3_r7_screen import cli, training
from cipher_lab_plugins.direct_block.present_r45_transfer import cli as r45
from cipher_lab_plugins.direct_block.skinny_r3_xor.cli import release_source_sha256
from numpy.typing import NDArray

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_SIZES = {'train': 6, 'dev': 4, 'test': 8}
_CANDIDATES = 8
_EPOCHS = 2
_BATCH = 2
_KAT = 2
_METHOD = 'direct-block-present80-r3-r7-screen-v1'
_RUN_ID = 'fixture-present-r3-r7-screen'
_SOURCE = {'fixture/owner.py': 'a' * 64}
_PIN_ENV = 'PRESENT_R3_R7_SCREEN_SOURCE_SHA256'
_PACKAGE = 'cipher_lab_plugins.direct_block.present_r3_r7_screen'

type Floats = NDArray[np.float32]
type Labels = NDArray[np.uint8]


class _ScreeningError(Exception):
    def __init__(self, audit: dict[str, object]) -> None:
        super().__init__('fixture screening shortfall')
        self.audit = audit


class _StudentPanel:
    def __init__(self, features: NDArray[np.float32], labels: NDArray[np.uint8]) -> None:
        stored = np.array(features, dtype=np.float32, order='C', copy=True)
        stored.setflags(write=False)
        self._features = stored
        self._labels = np.array(labels, dtype=np.uint8, order='C', copy=True)

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def features(self) -> NDArray[np.float32]:
        return self._features

    @property
    def labels(self) -> NDArray[np.uint8]:
        return self._labels

    def batch(self, indices: NDArray[np.intp]) -> tuple[NDArray[np.float32],
                                                        NDArray[np.uint8]]:
        selected = np.asarray(indices)
        return self.features[selected], self.labels[selected]


class _Batch:
    def __init__(self, panels: dict[str, _StudentPanel],
                 audit: dict[str, object]) -> None:
        self.panels = panels
        self.audit = audit


class _Engine:
    def __init__(self, slot: str, trace: list[tuple[object, ...]]) -> None:
        self.slot, self.trace, self.restored = slot, trace, False

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        assert inputs.dtype == np.float32 and inputs.shape[1] == 128
        assert np.all((inputs == 0) | (inputs == 1))
        self.trace.append(('train', self.slot, inputs.copy()))

        def backward(labels: Labels) -> float:
            assert labels.dtype == np.uint8 and labels.ndim == 2 and labels.shape[1] == 1
            self.trace.append(('labels', self.slot, labels.copy()))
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

    def predict(self, inputs: Floats) -> Floats:
        if not self.restored:
            raise ValueError('predict requires strict restore')
        assert inputs.dtype == np.float32 and inputs.shape[1] == 128
        assert np.all((inputs == 0) | (inputs == 1))
        self.trace.append(('predict_student', self.slot, inputs.copy()))
        column = 0 if self.slot == 'screened' else 1
        logits = np.where(inputs[:, column] >= .5, 1., -1.).astype(np.float32).reshape(-1, 1)
        self.trace.append(('logits', self.slot, logits.copy()))
        return logits


def _labels(rows: int) -> Labels:
    return (np.arange(rows, dtype=np.uint8) % 2).reshape(-1, 1)


def _features(split: str, rows: int, arm: str, labels: Labels) -> Floats:
    values = np.zeros((rows, 128), dtype=np.float32)
    index = np.arange(rows, dtype=np.uint64)
    marker = np.uint64({'train': 1, 'dev': 2, 'test': 3}[split])
    word = index * np.uint64(0x9E37) | (marker << np.uint64(56))
    for bit in range(64):
        values[:, bit] = ((word >> np.uint64(bit)) & np.uint64(1)).astype(np.float32)
    values[:, 0] = labels[:, 0]
    values[:, 1] = 1 - labels[:, 0]
    values[:, 18] = 1. if arm == 'screened' else 0.
    values[:, 64:] = values[:, :64]
    return values


class _Panels:
    def __init__(self, trace: list[tuple[object, ...]], meter: Meter,
                 work: dict[str, int], config: Any, fault: str | None) -> None:
        self.trace, self.meter, self.work = trace, meter, work
        self.config, self.fault = config, fault
        self.audit: dict[str, object] = {
            'key_id': 'K01', 'split_rows': dict(_SIZES),
            'split_endpoints_sha256': {'train': 'd' * 64, 'dev': 'f' * 64,
                                      'test': 'a' * 64},
            'slots': list(config.SLOTS), 'kat_blocks': _KAT,
            'train_candidates': _CANDIDATES,
        }
        classes = {
            name: {
                'candidates': _CANDIDATES // 2,
                'correct_endpoints': _CANDIDATES,
                'correct_pairs': _CANDIDATES // 2,
                'consistent_r7_pairs': _CANDIDATES // 2,
                'baseline_selected': _SIZES['train'] // 2,
                'screened_selected': _SIZES['train'] // 2,
                'selected_overlap': _SIZES['train'] // 2,
            }
            for name in ('positive', 'negative')
        }
        self.screening: dict[str, object] = {
            'classes': classes,
            'train_endpoints_sha256': {'baseline': 'b' * 64, 'screened': 'c' * 64},
            'candidate_endpoints_sha256': 'd' * 64,
        }
        self.train_panels: dict[str, _StudentPanel] = {}
        self.returned: dict[str, _StudentPanel] = {}

    def _charge_forward(self, amount: int, unit: str) -> None:
        self.meter.reserve('forward_rows', amount)
        self.meter.complete('forward_rows', amount)
        self.work[f'attempted_{unit}'] += amount
        self.work[f'completed_{unit}'] += amount

    def _charge_blocks(self, amount: int, unit: str, credited: int | None = None) -> None:
        self.meter.reserve('real_blocks', amount)
        self.meter.complete('real_blocks', amount)
        value = amount if credited is None else credited
        self.work[f'attempted_{unit}'] += value
        self.work[f'completed_{unit}'] += value

    def train(self, predict: Callable[[Floats], Floats]) -> _Batch:
        self.trace.append(('train_panels',))
        if self.fault == 'screen':
            raise _ScreeningError(self.screening)
        endpoints = 2 * _CANDIDATES
        inputs = np.zeros((endpoints, 64), dtype=np.float32)
        result = predict(inputs)
        if result.shape != (endpoints, 64):
            raise ValueError('invalid fixture predictor response')
        self._charge_forward(endpoints, 'frozen_predictor_endpoints')
        self._charge_blocks(endpoints, 'reference_r3_blocks')
        self._charge_blocks(endpoints, 'resumed_r7_blocks')
        self._charge_blocks(2 * _CANDIDATES, 'direct_r7_blocks')
        rows = _SIZES['train']
        labels = _labels(rows)
        self.train_panels = {
            'baseline': _StudentPanel(
                _features('train', rows, 'baseline', labels), labels),
            'screened': _StudentPanel(
                _features('train', rows, 'screened', labels), labels),
        }
        return _Batch(self.train_panels, self.screening)

    def panel(self, split: str) -> _StudentPanel:
        self.trace.append(('panel', split))
        rows = _SIZES[split]
        credited = rows * 2 - 1 if self.fault == 'work-short' and split == 'test' else rows * 2
        self._charge_blocks(rows * 2, 'direct_r7_blocks', credited)
        labels = _labels(rows)
        if self.fault == 'test-bad' and split == 'test':
            labels = np.zeros((rows, 1), dtype=np.uint8)
        panel = _StudentPanel(_features(split, rows, 'shared', labels), labels)
        self.returned[split] = panel
        return panel


def _measure(labels: Labels, logits: Floats) -> dict[str, object]:
    rows = len(labels)
    if (type(logits) is not np.ndarray or logits.dtype != np.float32
            or logits.shape != (rows, 1) or not np.isfinite(logits).all()):
        raise ValueError('fixture logits must be finite FP32 [N,1]')
    actual = labels[:, 0] == 1
    predicted = logits[:, 0] >= 0
    correct = int(np.count_nonzero(predicted == actual))
    positive = actual
    negative = ~actual
    return {
        'rows': rows, 'correct': correct, 'accuracy': correct / rows,
        'positive_recall': (int(np.count_nonzero(predicted & positive))
                            / int(np.count_nonzero(positive))),
        'negative_recall': (int(np.count_nonzero(~predicted & negative))
                            / int(np.count_nonzero(negative))),
    }


def _valid_metrics(value: object, rows: int) -> dict[str, object] | None:
    if (not isinstance(value, dict) or set(value) != {
            'rows', 'correct', 'accuracy', 'positive_recall', 'negative_recall'}
            or value.get('rows') != rows
            or type(value.get('correct')) is not int):
        return None
    correct = cast(int, value['correct'])
    if not 0 <= correct <= rows or value.get('accuracy') != correct / rows:
        return None
    for name in ('positive_recall', 'negative_recall'):
        recall = value.get(name)
        if type(recall) is not float or not 0 <= recall <= 1:
            return None
    return value


def _score_test(labels: Labels, baseline: Floats, screened: Floats) -> dict[str, object]:
    rows = len(labels)
    arms = {'baseline': _measure(labels, baseline), 'screened': _measure(labels, screened)}
    actual = labels[:, 0] == 1
    base_ok = (baseline[:, 0] >= 0) == actual
    cand_ok = (screened[:, 0] >= 0) == actual
    wins = int(np.count_nonzero(cand_ok & ~base_ok))
    losses = int(np.count_nonzero(~cand_ok & base_ok))
    ties = rows - wins - losses
    difference = (wins - losses) / rows
    radius = sqrt(2 * log(40) / rows)
    paired = {
        'candidate': 'screened', 'baseline': 'baseline', 'rows': rows,
        'wins': wins, 'losses': losses, 'ties': ties, 'difference': difference,
        'radius': radius, 'ci_lo': max(-1., difference - radius),
        'ci_hi': min(1., difference + radius),
    }
    decision = {
        'criterion': 'paired_lower_bound_gt_zero', 'primary': 'screened-baseline',
        'supported': cast(float, paired['ci_lo']) > 0,
    }
    return {'arms': arms, 'paired': paired, 'decision': decision}


def _valid_test(value: object, rows: int) -> dict[str, object] | None:
    if (not isinstance(value, dict) or set(value) != {'arms', 'paired', 'decision'}
            or type(rows) is not int or rows <= 0):
        return None
    arms = value.get('arms')
    paired = value.get('paired')
    decision = value.get('decision')
    if (not isinstance(arms, dict) or set(arms) != {'baseline', 'screened'}
            or not isinstance(paired, dict) or not isinstance(decision, dict)):
        return None
    valid = {name: _valid_metrics(arms.get(name), rows) for name in ('baseline', 'screened')}
    if any(entry is None for entry in valid.values()):
        return None
    counts = [paired.get(name) for name in ('rows', 'wins', 'losses', 'ties')]
    if any(type(count) is not int for count in counts):
        return None
    paired_rows, wins, losses, ties = cast(list[int], counts)
    difference, lo = paired.get('difference'), paired.get('ci_lo')
    if (paired.get('candidate') != 'screened' or paired.get('baseline') != 'baseline'
            or paired_rows != rows or wins + losses + ties != rows
            or type(difference) is not float or type(lo) is not float
            or difference != (wins - losses) / rows
            or not isclose(cast(float, paired['radius']), sqrt(2 * log(40) / rows),
                           rel_tol=1e-12, abs_tol=1e-15)
            or decision.get('criterion') != 'paired_lower_bound_gt_zero'
            or decision.get('primary') != 'screened-baseline'
            or decision.get('supported') is not (lo > 0)):
        return None
    return value


def _config_module() -> Any:
    module: Any = ModuleType(f'{_PACKAGE}.config')
    module.RUN_ID = _RUN_ID
    module.METHOD = _METHOD
    module.SLOTS = ('baseline', 'screened')
    module.SPLIT_ROWS = dict(_SIZES)
    module.WIDTH, module.HIDDEN = 64, 128
    module.INPUT_BITS = 2 * module.WIDTH
    module.BATCH_SIZE, module.KAT_BLOCKS = _BATCH, _KAT
    module.EPOCHS, module.INIT_SEED, module.ORDER_SEED = _EPOCHS, 73, 20261201
    module.PARAMETERS = 33_153
    module.CHECKPOINT_BYTES = 16_384
    module.GPU_DEVICE = 'cpu'
    module.SOURCE_PIN_ENV = _PIN_ENV
    module.WALL_SECONDS, module.CPU_SECONDS = 600, 600
    module.RSS_BYTES, module.OUTPUT_BYTES = 2**30, 2**20

    def work_caps() -> dict[str, int]:
        return {
            'fits': 2, 'train_presentations': _EPOCHS * 2 * _SIZES['train'],
            'dev_forward_pairs': 2 * _SIZES['dev'],
            'test_forward_pairs': 2 * _SIZES['test'],
            'frozen_predictor_endpoints': 2 * _CANDIDATES,
            'reference_r3_blocks': 2 * _CANDIDATES,
            'direct_r7_blocks': 2 * (_CANDIDATES + _SIZES['dev'] + _SIZES['test']),
            'resumed_r7_blocks': 2 * _CANDIDATES,
            'kat_blocks': _KAT,
        }

    module.work_caps = work_caps
    module.CAPS = _count_caps(module)
    module.recipe = lambda: {
        'method': module.METHOD, 'run_id': module.RUN_ID, 'slots': list(module.SLOTS),
        'split_rows': dict(module.SPLIT_ROWS), 'train_candidates': _CANDIDATES,
        'source_binding': {'predictor': {
            'run_id': 'fixture-absolute-r3', 'ref': 'model/fixture-r3.pt',
            'sha256': '9' * 64, 'checkpoint_identity': 'fixture/r3/e100',
            'rounds': 3, 'slot': 'predicted', 'path_env': 'FIXTURE_R3',
        }},
        'input_bits': module.INPUT_BITS,
        'architecture': [128, 128, 128, 1], 'parameters': module.PARAMETERS,
        'work_caps': work_caps(), 'count_caps': dict(module.CAPS),
    }
    return module


def _count_caps(config: Any) -> dict[str, int]:
    caps = config.work_caps()
    return {
        'real_blocks': (caps['kat_blocks'] + caps['reference_r3_blocks']
                        + caps['direct_r7_blocks'] + caps['resumed_r7_blocks']),
        'null_words': 0,
        'optimizer_updates': caps['fits'] * config.EPOCHS * (
            (_SIZES['train'] + config.BATCH_SIZE - 1) // config.BATCH_SIZE),
        'forward_rows': sum(caps[name] for name in (
            'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
            'frozen_predictor_endpoints')),
    }


def _policy(caps: Mapping[str, int], forward_limit: int | None = None) -> Policy:
    return Policy(2, 600, 600, '2030-01-02T00:00:00Z', real_blocks=caps['real_blocks'],
                  null_words=0, rss_stop_bytes=2**30, output_bytes=2**20,
                  optimizer_updates=caps['optimizer_updates'],
                  forward_rows=caps['forward_rows'] if forward_limit is None else forward_limit)


def _clocks() -> Clocks:
    return Clocks(wall=lambda: 0., cpu=lambda: 0.,
                  utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))


def _install(monkeypatch: pytest.MonkeyPatch, trace: list[tuple[object, ...]],
             meter: Meter, config: Any, work: dict[str, int],
             fault: str | None, *, real_score: bool = False) -> tuple[_Panels, Any]:
    package = importlib.import_module(_PACKAGE)
    data: Any = ModuleType(f'{_PACKAGE}.data')
    runtime: Any = ModuleType(f'{_PACKAGE}.runtime')
    scoring: Any = (importlib.import_module(f'{_PACKAGE}.score') if real_score
                    else ModuleType(f'{_PACKAGE}.score'))
    panels = _Panels(trace, meter, work, config, fault)

    def gate(active: Meter) -> None:
        trace.append(('kat',))
        active.reserve('real_blocks', config.KAT_BLOCKS)
        active.complete('real_blocks', config.KAT_BLOCKS)

    def production(active: Meter, shared: dict[str, int]) -> _Panels:
        trace.append(('panels',))
        assert active is meter and shared is work
        return panels

    def load_predictor(device: object) -> Callable[[Floats], Floats]:
        trace.append(('load_predictor', str(device)))

        def predict(inputs: Floats) -> Floats:
            assert inputs.dtype == np.float32 and inputs.shape[1] == 64
            assert np.all((inputs == 0) | (inputs == 1))
            trace.append(('predict_source', inputs.copy()))
            return np.zeros((len(inputs), 64), dtype=np.float32)

        return predict

    def make_engine(device: object, slot: str, arm: dict[str, object]) -> _Engine:
        trace.append(('make', str(device), slot))
        arm.update(parameters=33_153, input_bits=config.INPUT_BITS,
                   checkpoint_identity=f'{config.METHOD}/{slot}/e{config.EPOCHS}')
        return _Engine(slot, trace)

    def configure(device: object) -> dict[str, object]:
        return {'device': str(device), 'fixture': True}

    data.gate, data.production = gate, production
    data.ScreeningError = _ScreeningError
    runtime.load_predictor, runtime.make_engine = load_predictor, make_engine
    runtime.device, runtime.configure = lambda: 'cpu', configure
    if not real_score:
        scoring.measure, scoring.valid_metrics = _measure, _valid_metrics
        scoring.test, scoring.valid_test = _score_test, _valid_test
    if fault in ('dev-empty', 'dev-bad'):
        original_measure = scoring.measure

        def bad_measure(labels: Labels, logits: Floats) -> dict[str, object]:
            if fault == 'dev-empty':
                return {}
            metrics = original_measure(labels, logits)
            return {**metrics, 'accuracy': 9.}

        scoring.measure = bad_measure
    if fault == 'dev-second':
        original_second = scoring.measure
        calls = {'count': 0}

        def second_measure(labels: Labels, logits: Floats) -> dict[str, object]:
            calls['count'] += 1
            metrics = original_second(labels, logits)
            return metrics if calls['count'] != 2 else {**metrics, 'accuracy': 9.}

        scoring.measure = second_measure
    if fault == 'score':
        def fail_test(labels: Labels, baseline: Floats,
                      screened: Floats) -> dict[str, object]:
            raise ValueError('artificial TEST score failure')

        scoring.test = fail_test
    if fault == 'score-empty':
        original_test = scoring.test

        def empty_test(labels: Labels, baseline: Floats,
                       screened: Floats) -> dict[str, object]:
            original_test(labels, baseline, screened)
            return {'arms': {}, 'paired': {}, 'decision': {}}

        scoring.test = empty_test
    for name, module in (('config', config), ('data', data), ('runtime', runtime),
                         ('score', scoring)):
        monkeypatch.setitem(sys.modules, f'{_PACKAGE}.{name}', module)
        monkeypatch.setattr(package, name, module, raising=False)
    return panels, scoring


_REASONS = {
    'dev-empty': 'DEV_FAILED', 'dev-bad': 'DEV_FAILED', 'dev-second': 'DEV_FAILED',
    'score': 'TEST_SCORE_FAILED', 'score-empty': 'TEST_SCORE_FAILED',
    'work-short': 'FINALIZE_FAILED', 'test-bad': 'TEST_PANEL_FAILED',
    'screen': 'SCREEN_FAILED',
}


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
         fault: str | None = None,
         real_score: bool = False) -> tuple[dict[str, object], dict[str, object],
                                            list[tuple[object, ...]], Any, _Panels, RunStore]:
    config = _config_module()
    trace: list[tuple[object, ...]] = []
    caps = _count_caps(config)
    forward_limit = caps['forward_rows'] - 1 if fault == 'quota' else None
    meter = Meter(_policy(caps, forward_limit), _clocks(), lambda: 1)
    work = {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
            for unit in config.work_caps()}
    panels, _ = _install(monkeypatch, trace, meter, config, work, fault,
                         real_score=real_score)
    root = tmp_path / 'root'
    store = RunStore.claim(root, config.RUN_ID, output_bytes=2**20, needs_models=True,
                           model_slots=config.SLOTS,
                           source_supplier=lambda: dict(_SOURCE))
    store.write_snapshot({'recipe': config.recipe(),
                          'policy': {'wall_seconds': 600, 'cpu_seconds': 600},
                          'counts': meter.snapshot(), 'summary': {}})
    summary: dict[str, object] = {}
    if fault == 'checkpoint':
        original_read = RunStore.read_model
        reads: dict[str, int] = {}

        def read(active: RunStore, ref: str, digest: str, max_bytes: int) -> bytes:
            reads[ref] = reads.get(ref, 0) + 1
            if ref == 'model/baseline.pt' and reads[ref] == 2:
                raise ArtifactError('HASH_MISMATCH')
            return original_read(active, ref, digest, max_bytes)

        monkeypatch.setattr(RunStore, 'read_model', read)
    if fault == 'source':
        original_assert = training.assert_source

        def guarded(owner: RunStore) -> None:
            if summary.get('phase') == 'PRE_TEST_VERIFY':
                raise ArtifactError('SOURCE_CHANGED')
            original_assert(owner)

        monkeypatch.setattr(training, 'assert_source', guarded)
    status, reason = 'FAILED', 'RUN_FAILED'
    try:
        training.production(meter, store, summary, work=work)
    except Stopped as error:
        status, reason = 'STOPPED', error.reason
    except ArtifactError as error:
        status, reason = 'FAILED', str(error)
    except Exception:
        status, reason = 'FAILED', _REASONS.get(fault or '', 'RUN_FAILED')
    else:
        status, reason = 'SUCCEEDED', 'COMPLETE'
    if status != 'SUCCEEDED':
        store.finalize({'status': status, 'counts': meter.snapshot(),
                        'summary': {**summary, 'reason': reason}})
    return read_saved(root, config.RUN_ID), summary, trace, config, panels, store


def _collect(trace: list[tuple[object, ...]], kind: str, slot: str | None = None) -> list[Any]:
    return [item[2] for item in trace
            if item[0] == kind and (slot is None or item[1] == slot)]


def test_success_two_fits_shared_dev_and_one_shared_test(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, summary, trace, config, panels, _ = _run(tmp_path, monkeypatch)
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'SUCCEEDED'
    assert final['phase'] == 'COMPLETE' and final['public_kat'] == 'PASSED'
    assert final['test_admitted'] is True and final['dev_selections'] == 0
    assert final['runtime'] == {'device': 'cpu', 'fixture': True}
    assert final['panel_audit'] == panels.audit
    assert final['screening'] == panels.screening

    # The frozen predictor is bound once and consumed only by Panels.train.
    assert trace[0] == ('kat',) and trace[1] == ('load_predictor', 'cpu')
    assert trace[2] == ('panels',)
    assert trace[3] == ('train_panels',) and trace[4][0] == 'predict_source'
    first_make = next(index for index, item in enumerate(trace) if item[0] == 'make')
    assert sum(1 for item in trace if item[0] == 'predict_source') == 1
    assert all(item[0] != 'predict_source' for item in trace[first_make:])

    # Both arms fit in the shared seeded order and strictly restore before DEV.
    order = fitting.seeded_order(_SIZES['train'], config.ORDER_SEED)
    expected_order = [order(epoch)[start:start + _BATCH]
                      for epoch in range(config.EPOCHS)
                      for start in range(0, _SIZES['train'], _BATCH)]
    for slot in config.SLOTS:
        inputs = np.concatenate(_collect(trace, 'train', slot))
        labels = np.concatenate(_collect(trace, 'labels', slot))
        expected_inputs = np.concatenate(
            [panels.train_panels[slot].features[at] for at in expected_order])
        expected_labels = np.concatenate(
            [panels.train_panels[slot].labels[at] for at in expected_order])
        np.testing.assert_array_equal(inputs, expected_inputs)
        np.testing.assert_array_equal(labels, expected_labels)
        arm = cast(dict[str, object], final['arms'][slot])
        assert arm['fit_completed'] is True and arm['best_reloaded'] is True
        assert arm['checkpoint_identity'] == f'{config.METHOD}/{slot}/e{config.EPOCHS}'
        assert arm['epochs_completed'] == config.EPOCHS
        assert cast(dict[str, object], arm['selected'])['epoch'] == config.EPOCHS
        assert cast(dict[str, object], arm['dev'])['rows'] == _SIZES['dev']
    np.testing.assert_array_equal(
        np.concatenate(_collect(trace, 'labels', 'baseline')),
        np.concatenate(_collect(trace, 'labels', 'screened')))

    restores = [index for index, item in enumerate(trace) if item[0] == 'restore']
    dev_panel = trace.index(('panel', 'dev'))
    test_panel = trace.index(('panel', 'test'))
    assert len(restores) == 2 and max(restores) < dev_panel < test_panel
    assert [item[1] for item in trace if item[0] == 'panel'] == ['dev', 'test']
    assert sum(1 for item in trace if item[0] == 'dump') == 2

    # DEV and TEST expose only the identifiable shared 128-bit rows.
    for split in ('dev', 'test'):
        start = trace.index(('panel', split))
        end = test_panel if split == 'dev' else len(trace)
        expected = panels.returned[split].features
        for slot in config.SLOTS:
            seen = np.concatenate([item[2] for item in trace[start:end]
                                   if item[0] == 'predict_student' and item[1] == slot])
            np.testing.assert_array_equal(seen, expected)

    test_logits = {
        slot: np.concatenate([item[2] for item in trace[test_panel:]
                              if item[0] == 'logits' and item[1] == slot])
        for slot in config.SLOTS}
    expected_test = _score_test(panels.returned['test'].labels,
                                test_logits['baseline'], test_logits['screened'])
    assert final['test'] == expected_test
    result = cast(dict[str, Any], final['test'])
    paired = cast(dict[str, object], result['paired'])
    assert paired['wins'] == _SIZES['test']
    assert paired['losses'] == 0
    assert paired['difference'] == 1.
    assert cast(dict[str, object], result['decision'])['supported'] is True

    caps = config.work_caps()
    assert final['work'] == {f'{status}_{unit}': cap
                             for status in ('attempted', 'completed')
                             for unit, cap in caps.items()}
    expected_counts = _count_caps(config)
    counts = cast(dict[str, int], saved['counts'])
    for kind, value in expected_counts.items():
        assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == value


@pytest.mark.parametrize('fault', ['dev-empty', 'dev-bad'])
def test_invalid_dev_never_acquires_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         fault: str) -> None:
    saved, _, trace, config, _, _ = _run(tmp_path, monkeypatch, fault=fault)
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'FAILED' and final['reason'] == 'DEV_FAILED'
    assert final['test_admitted'] is False and 'test' not in final
    assert ('panel', 'test') not in trace
    assert all('dev' not in cast(dict[str, object], final['arms'][slot])
               for slot in config.SLOTS)
    work = cast(dict[str, int], final['work'])
    assert work['completed_fits'] == 2 and work['completed_dev_forward_pairs'] == _SIZES['dev']


def test_one_invalid_dev_arm_blocks_test(tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, config, _, _ = _run(tmp_path, monkeypatch, fault='dev-second')
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'FAILED' and final['reason'] == 'DEV_FAILED'
    assert final['test_admitted'] is False and 'test' not in final
    assert ('panel', 'test') not in trace
    assert 'dev' in cast(dict[str, object], final['arms']['baseline'])
    assert 'dev' not in cast(dict[str, object], final['arms']['screened'])
    work = cast(dict[str, int], final['work'])
    assert work['completed_dev_forward_pairs'] == 2 * _SIZES['dev']


def test_damaged_checkpoint_blocks_test_but_keeps_both_dev(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, config, _, _ = _run(tmp_path, monkeypatch, fault='checkpoint')
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'FAILED' and final['reason'] == 'HASH_MISMATCH'
    assert final['test_admitted'] is False and 'test' not in final
    assert ('panel', 'test') not in trace
    for slot in config.SLOTS:
        arm = cast(dict[str, object], final['arms'][slot])
        assert arm['best_reloaded'] is True and 'dev' in arm


def test_changed_source_before_test_blocks_acquisition(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, _, _, _ = _run(tmp_path, monkeypatch, fault='source')
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'FAILED' and final['reason'] == 'SOURCE_CHANGED'
    assert final['test_admitted'] is False and ('panel', 'test') not in trace


@pytest.mark.parametrize('fault', ['score', 'score-empty'])
def test_malformed_or_failed_test_score_never_succeeds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    saved, _, trace, _, _, _ = _run(tmp_path, monkeypatch, fault=fault)
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'FAILED' and final['reason'] == 'TEST_SCORE_FAILED'
    assert final['test_admitted'] is True and 'test' not in final
    assert ('panel', 'test') in trace


def test_malformed_test_panel_never_succeeds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, _, _, _ = _run(tmp_path, monkeypatch, fault='test-bad')
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'FAILED' and final['reason'] == 'TEST_PANEL_FAILED'
    assert final['test_admitted'] is True and 'test' not in final
    assert ('panel', 'test') in trace
    start = trace.index(('panel', 'test'))
    assert not any(item[0] == 'predict_student' for item in trace[start:])


def test_incomplete_work_aggregate_is_rejected_before_success(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, _, _, _, _ = _run(tmp_path, monkeypatch, fault='work-short')
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'FAILED' and final['reason'] == 'FINALIZE_FAILED'
    assert 'test' not in final
    assert cast(dict[str, int], final['work'])['completed_direct_r7_blocks'] == (
        2 * (_CANDIDATES + _SIZES['dev'] + _SIZES['test']) - 1)
    counts = cast(dict[str, int], saved['counts'])
    assert counts['completed_real_blocks'] == _count_caps(_config_module())['real_blocks']


def test_screening_shortfall_keeps_audit_and_partial_work(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, _, panels, _ = _run(tmp_path, monkeypatch, fault='screen')
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'FAILED' and final['reason'] == 'SCREEN_FAILED'
    assert final['screening'] == panels.screening
    work = cast(dict[str, int], final['work'])
    assert work['attempted_fits'] == work['completed_fits'] == 0
    assert not [item for item in trace if item[0] in ('make', 'train', 'dump')]


def test_quota_stop_preserves_partial_test_work(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _, trace, _, _, _ = _run(tmp_path, monkeypatch, fault='quota')
    final = cast(dict[str, Any], saved['summary'])
    assert saved['status'] == 'STOPPED' and final['reason'] == 'FORWARD_ROWS_LIMIT'
    assert final['test_admitted'] is True and 'test' not in final
    assert ('panel', 'test') in trace
    work = cast(dict[str, int], final['work'])
    assert work['completed_test_forward_pairs'] == 14
    assert work['completed_fits'] == 2


class _FakeOptimizer:
    def __init__(self, params: Any, **options: object) -> None:
        assert options
        self.param_groups = [{'params': tuple(params)}]
        self.state: dict[object, object] = {}

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        assert set_to_none


def test_runtime_builds_two_fresh_identically_seeded_e20_students(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.direct_block.present_r3_key_control.runtime import configure
    from cipher_lab_plugins.direct_block.present_r3_predicted_window import runtime as absolute

    config = _config_module()
    package = importlib.import_module(_PACKAGE)
    monkeypatch.setitem(sys.modules, f'{_PACKAGE}.config', config)
    monkeypatch.setattr(package, 'config', config, raising=False)
    monkeypatch.setattr(torch.optim, 'RMSprop', _FakeOptimizer)
    sys.modules.pop(f'{_PACKAGE}.runtime', None)
    runtime: Any = importlib.import_module(f'{_PACKAGE}.runtime')
    try:
        assert runtime.load_predictor is absolute.load_predictor
        assert runtime.configure is configure
        first_arm: dict[str, object] = {}
        second_arm: dict[str, object] = {}
        first = runtime.make_engine(torch.device('cpu'), 'baseline', first_arm)
        second = runtime.make_engine(torch.device('cpu'), 'screened', second_arm)
        assert first is not second
        for arm, slot in ((first_arm, 'baseline'), (second_arm, 'screened')):
            assert arm == {
                'parameters': 33_153, 'input_bits': 128,
                'checkpoint_identity': f'{config.METHOD}/{slot}/e{config.EPOCHS}',
            }
        assert sum(parameter.numel() for parameter in first._model.parameters()) == 33_153
        left, right = first._model.state_dict(), second._model.state_dict()
        assert left.keys() == right.keys()
        assert all(torch.equal(left[name], right[name]) for name in left)
        with pytest.raises(ValueError, match='restore'):
            first.predict(np.zeros((1, 128), dtype=np.float32))
    finally:
        sys.modules.pop(f'{_PACKAGE}.runtime', None)


def test_cli_source_identity_pins_owned_modules_and_resume(
        monkeypatch: pytest.MonkeyPatch) -> None:
    real = getattr(r45, 'no_reparse')

    def fake(path: Path) -> Any:
        if path.exists():
            return real(path)
        return SimpleNamespace(read_bytes=lambda: f'fixture:{path.name}'.encode())

    monkeypatch.setattr(r45, 'no_reparse', fake)
    identity = cli.source_identity()
    root = Path(__file__).resolve().parents[1]
    for name in cli._MODULES:
        key = f'cipher_lab_plugins/direct_block/present_r3_r7_screen/{name}.py'
        path = root / 'plugins' / key
        expected = (sha256(path.read_bytes()).hexdigest() if path.exists()
                    else sha256(f'fixture:{name}.py'.encode()).hexdigest())
        assert identity[key] == expected
    for name in ('__init__', 'config', 'data'):
        key = f'cipher_lab_plugins/direct_block/present_w3_10/{name}.py'
        path = root / 'plugins' / key
        assert identity[key] == sha256(path.read_bytes()).hexdigest()
    resume = root / 'src/cipher_lab/ciphers/present_resume.py'
    assert identity['cipher-lab/src/cipher_lab/ciphers/present_resume.py'] == sha256(
        resume.read_bytes()).hexdigest()
    assert 'cipher_lab_plugins/direct_block/present_w3_10_distill/config.py' in identity
    assert len(release_source_sha256(identity)) == 64


def test_cli_check_admits_only_the_fake_frozen_recipe(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    config = _config_module()
    monkeypatch.setattr(cli, '_config', lambda: config)
    path = tmp_path / 'recipe.json'
    path.write_text(json.dumps(config.recipe(), sort_keys=True), encoding='utf-8')
    assert cli.main(['check', '--config', str(path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output['status'] == 'VALID'
    assert output['recipe']['run_id'] == _RUN_ID
    assert output['recipe']['architecture'] == [128, 128, 128, 1]
    assert output['recipe']['count_caps'] == dict(config.CAPS)
    path.write_text(json.dumps({**config.recipe(), 'fits': 3}), encoding='utf-8')
    assert cli.main(['check', '--config', str(path)]) == 2


def test_cli_run_requires_the_release_pin(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config_module()
    monkeypatch.setattr(cli, '_config', lambda: config)
    monkeypatch.delenv(_PIN_ENV, raising=False)
    argv = ['run', '--config', str(tmp_path / 'recipe.json'), '--root', str(tmp_path),
            '--run-id', _RUN_ID, '--deadline-utc', '2030-01-02T00:00:00Z']
    assert cli.main(argv) == 4
    monkeypatch.setenv(_PIN_ENV, 'not-a-sha256')
    assert cli.main(argv) == 4


def test_work_ledger_rejects_wrong_screening_caps(
        monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config_module()
    caps = config.work_caps()
    caps['resumed_r7_blocks'] += 1
    monkeypatch.setattr(config, 'work_caps', lambda: dict(caps))
    work = {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
            for unit in caps}
    with pytest.raises(ValueError, match='screening work recipe'):
        training.run(
            cast(Meter, None), cast(RunStore, None), {}, config=config, work=work,
            gate=lambda meter: None, make_panels=lambda meter, work: cast(Any, None),
            make_engine=lambda slot, arm: cast(Any, None),
            load_predictor=lambda: (lambda inputs: inputs),
            measure=_measure, score_test=_score_test, validate_metrics=_valid_metrics,
            validate_test=_valid_test)


def test_saved_success_renders_with_the_real_pair_score_and_report(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip(f'{_PACKAGE}.score')
    real_report = pytest.importorskip(f'{_PACKAGE}.report')
    saved, _, _, _, _, store = _run(tmp_path, monkeypatch, real_score=True)
    assert saved['status'] == 'SUCCEEDED'
    files = real_report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    markdown = files['report.md'].decode('utf-8')
    page = files['index.html'].decode('utf-8')
    assert 'screened−baseline' in markdown and 'screened−baseline' in page
    assert 'TEST 未提交' not in markdown
    assert 'source_binding.predictor.sha256' in markdown and '9' * 64 in markdown
    assert 'TRAIN 候选' in markdown and '8' in markdown
    store.write_report_files(files)
    result = tmp_path / 'root' / 'result' / _RUN_ID
    assert (result / 'report.md').read_text(encoding='utf-8') == markdown
