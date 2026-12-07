"""Fixed-XOR score contracts using artificial labels and logits."""
from __future__ import annotations

import importlib
import json
from math import ceil, floor, log, sqrt
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.routed64_frontier import score as legacy

_NAMESPACE = 'cipher_lab_plugins.direct_block.skinny_r3_xor'
_SLOTS = ('skinny-r3-k01', 'skinny-r3-k02')
_ROWS = 65_536
_BITS = 64 * _ROWS
_SHA = '59330c45caa6a1b18f03cab126d2beed75db7c663484a94240adf3812ad3de46'


@pytest.fixture
def score() -> ModuleType:
    return importlib.import_module(f'{_NAMESPACE}.score')


@pytest.mark.parametrize(('slot', 'old_hits', 'old_bce'), [
    (_SLOTS[0], 2_096_234, 0.7478595497158382),
    (_SLOTS[1], 2_096_197, 0.6931597878063962),
])
def test_saved_comparison_uses_plaintexts_and_six_intervals(
    score: ModuleType, slot: str, old_hits: int, old_bce: float,
) -> None:
    train = np.zeros((3, 64), dtype=np.uint8)
    test = np.zeros((_ROWS, 64), dtype=np.uint8)
    test[:_ROWS // 2] = 1
    logits = np.full(test.shape, 1., dtype=np.float32)
    measured = json.loads(json.dumps(score.measure_slot(slot, 'skinny', train, logits, test),
                                     allow_nan=False))
    assert list(measured['groups']) == ['row0', 'row1', 'row2', 'row3']
    for series in ('model', 'constant'):
        metric = measured[series]
        assert metric['correct_bits'] == _BITS // 2
        assert metric['correct_blocks'] == _ROWS // 2
        assert metric['ci_lo'] == pytest.approx(.5 - .0064663712)
        assert metric['ci_hi'] == pytest.approx(.5 + .0064663712)
    delta = .5 - old_hits / _BITS
    assert measured['comparison'] == {
        'run_id': 'innovation2-routed64-r3-20261206', 'run_sha256': _SHA,
        'rows': _ROWS, 'total_bits': _BITS, 'correct_bits': old_hits, 'correct_blocks': 0,
        'accuracy': old_hits / _BITS, 'block_accuracy': 0., 'bce': old_bce,
        'accuracy_delta': delta, 'delta_ci_lo': pytest.approx(delta - .0129327424),
        'delta_ci_hi': pytest.approx(delta + .0129327424),
    }


@pytest.mark.parametrize('family_size', [True, 0, -1, 6.0])
def test_shared_measure_rejects_invalid_explicit_interval_family(family_size: Any) -> None:
    labels = np.zeros((2, 64), dtype=np.uint8)
    logits = np.ones(labels.shape, dtype=np.float32)
    with pytest.raises(ValueError, match='interval family'):
        legacy.measure('skinny', labels, logits, labels, ci_family_size=family_size)


@pytest.mark.parametrize(('slot', 'cipher', 'rows'), [
    (_SLOTS[0], 'simon', _ROWS), ('simon-r3-k01', 'skinny', _ROWS), (_SLOTS[0], 'skinny', 2),
])
def test_refuses_unmatched_cells_and_test_denominators(
    score: ModuleType, slot: str, cipher: str, rows: int,
) -> None:
    labels = np.zeros((rows, 64), dtype=np.uint8)
    logits = np.zeros(labels.shape, dtype=np.float32)
    with pytest.raises(ValueError):
        score.measure_slot(slot, cipher, labels[:2], logits, labels)


@pytest.mark.parametrize(('field', 'bad'), [
    ('rows', True), ('total_bits', _BITS - 1), ('correct_bits', True),
    ('correct_bits', -1), ('correct_bits', _BITS), ('correct_blocks', False),
    ('correct_blocks', _ROWS + 1), ('bce', True), ('bce', float('nan')), ('bce', -1.),
])
def test_invalid_reference_is_rejected_before_scoring(
    score: ModuleType, monkeypatch: pytest.MonkeyPatch, field: str, bad: object,
) -> None:
    slot = _SLOTS[0]
    monkeypatch.setitem(score._BASELINE[slot], field, bad)
    labels = np.zeros((_ROWS, 64), dtype=np.uint8)
    logits = np.zeros(labels.shape, dtype=np.float32)
    with pytest.raises(ValueError, match='invalid baseline'):
        score.measure_slot(slot, 'skinny', labels[:2], logits, labels)


def _radius(family: int = 6) -> float:
    return sqrt(log(2 * family / .05) / (2 * _ROWS))


def _absolute_interval(metric: dict[str, Any], family: int = 6) -> None:
    accuracy = metric['accuracy']
    metric.update(ci_lo=max(0., accuracy - _radius(family)),
                  ci_hi=min(1., accuracy + _radius(family)))


def _metrics(hits: int, bce: float) -> dict[str, Any]:
    blocks = hits // 64
    metric = dict(rows=_ROWS, total_bits=_BITS, correct_bits=hits, accuracy=hits / _BITS,
                  correct_blocks=blocks, block_accuracy=blocks / _ROWS, bce=bce)
    _absolute_interval(metric)
    return metric


def _entry(hits: int, gain: float, slot: str) -> dict[str, Any]:
    old_hits, old_bce = ((2_096_234, 0.7478595497158382) if slot == _SLOTS[0]
                         else (2_096_197, 0.6931597878063962))
    model, constant = _metrics(hits, .75 - gain), _metrics(_BITS // 2, .75)
    delta = model['accuracy'] - old_hits / _BITS
    return {
        'model': model, 'constant': constant, 'bce_gain': constant['bce'] - model['bce'],
        'comparison': dict(run_id='innovation2-routed64-r3-20261206', run_sha256=_SHA,
                           rows=_ROWS, total_bits=_BITS, correct_bits=old_hits, correct_blocks=0,
                           accuracy=old_hits / _BITS, block_accuracy=0., bce=old_bce,
                           accuracy_delta=delta, delta_ci_lo=delta - 2 * _radius(),
                           delta_ci_hi=delta + 2 * _radius()),
    }


_IMPROVED = (floor((.51 + _radius()) * _BITS) + 1, .001)
_NEAR = (_BITS // 2, .0049)
_NEAR_LO = ceil((.49 + _radius()) * _BITS)
_NEAR_HI = floor((.51 - _radius()) * _BITS)


@pytest.mark.parametrize(('first', 'second', 'decision'), [
    (_IMPROVED, _IMPROVED, 'IMPROVED'),
    (_NEAR, _NEAR, 'NEAR_RANDOM'),
    (_IMPROVED, _NEAR, 'INCONCLUSIVE'),
    (_IMPROVED, (_IMPROVED[0] - 1, .001), 'INCONCLUSIVE'),
    (_IMPROVED, (_IMPROVED[0], 0.), 'INCONCLUSIVE'),
    (_NEAR, (_NEAR_LO, .0049), 'NEAR_RANDOM'),
    (_NEAR, (_NEAR_HI, .0049), 'NEAR_RANDOM'),
    (_NEAR, (_NEAR_LO - 1, .0049), 'INCONCLUSIVE'),
    (_NEAR, (_NEAR_HI + 1, .0049), 'INCONCLUSIVE'),
    (_NEAR, (_NEAR[0], .0051), 'INCONCLUSIVE'),
])
def test_both_slots_must_pass_the_same_decision_gate(
    score: ModuleType, first: tuple[int, float], second: tuple[int, float], decision: str,
) -> None:
    keys = {
        slot: _entry(*bounds, slot)
        for slot, bounds in zip(_SLOTS, (first, second), strict=True)
    }
    assert score.aggregate(keys) == {'decision': decision}


@pytest.mark.parametrize('bad', ['missing', 'extra', 'bool_gain', 'bool_delta', 'foreign_baseline'])
def test_aggregate_rejects_invalid_saved_scores(score: ModuleType, bad: str) -> None:
    keys = {slot: _entry(*_NEAR, slot) for slot in _SLOTS}
    if bad == 'missing':
        del keys[_SLOTS[0]]
    elif bad == 'extra':
        keys['simon-r3-k01'] = keys[_SLOTS[0]]
    elif bad == 'bool_gain':
        keys[_SLOTS[0]]['bce_gain'] = True
    elif bad == 'bool_delta':
        keys[_SLOTS[0]]['comparison']['delta_ci_lo'] = False
    else:
        keys[_SLOTS[0]]['comparison']['run_sha256'] = '0' * 64
    with pytest.raises(ValueError):
        score.aggregate(keys)


def test_aggregate_rejects_inconsistent_bce_gain(score: ModuleType) -> None:
    keys = {slot: _entry(*_IMPROVED, slot) for slot in _SLOTS}
    keys[_SLOTS[0]]['bce_gain'] = .002
    with pytest.raises(ValueError):
        score.aggregate(keys)


@pytest.mark.parametrize('series', ['model', 'constant', 'comparison'])
@pytest.mark.parametrize('field', ['accuracy', 'block_accuracy'])
def test_aggregate_rejects_rates_inconsistent_with_counts(
    score: ModuleType, series: str, field: str,
) -> None:
    keys = {slot: _entry(*_NEAR, slot) for slot in _SLOTS}
    entry = keys[_SLOTS[0]]
    entry[series][field] += .001
    if field == 'accuracy':
        if series != 'comparison':
            _absolute_interval(entry[series])
        if series in ('model', 'comparison'):
            delta = entry['model']['accuracy'] - entry['comparison']['accuracy']
            entry['comparison'].update(accuracy_delta=delta, delta_ci_lo=delta - 2 * _radius(),
                                       delta_ci_hi=delta + 2 * _radius())
    with pytest.raises(ValueError):
        score.aggregate(keys)


def test_aggregate_rejects_paired_interval_centered_on_wrong_delta(score: ModuleType) -> None:
    keys = {slot: _entry(*_NEAR, slot) for slot in _SLOTS}
    comparison = keys[_SLOTS[0]]['comparison']
    for field in ('accuracy_delta', 'delta_ci_lo', 'delta_ci_hi'):
        comparison[field] += .001
    with pytest.raises(ValueError):
        score.aggregate(keys)


@pytest.mark.parametrize(('series', 'field'), [
    ('model', 'ci_lo'), ('model', 'ci_hi'), ('constant', 'ci_lo'), ('constant', 'ci_hi'),
    ('comparison', 'delta_ci_lo'), ('comparison', 'delta_ci_hi'),
])
def test_aggregate_rejects_each_endpoint_from_wrong_family(
    score: ModuleType, series: str, field: str,
) -> None:
    keys = {slot: _entry(*_NEAR, slot) for slot in _SLOTS}
    metric = keys[_SLOTS[0]][series]
    radius_change = _radius(4) - _radius()
    if series == 'comparison':
        radius_change *= 2
    metric[field] += -radius_change if field.endswith('_lo') else radius_change
    with pytest.raises(ValueError):
        score.aggregate(keys)


def test_aggregate_accepts_json_round_trip_with_clipped_intervals(score: ModuleType) -> None:
    test = np.zeros((_ROWS, 64), dtype=np.uint8)
    keys = {
        slot: score.measure_slot(slot, 'skinny', test[:2],
                                 np.full(test.shape, logit, dtype=np.float32), test)
        for slot, logit in zip(_SLOTS, (-1., 1.), strict=True)
    }
    saved = json.loads(json.dumps(keys, allow_nan=False))
    assert saved[_SLOTS[0]]['model']['ci_hi'] == 1.
    assert saved[_SLOTS[1]]['model']['ci_lo'] == 0.
    assert score.aggregate(saved) == {'decision': 'INCONCLUSIVE'}
