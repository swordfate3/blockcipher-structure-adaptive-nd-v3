"""Exercise the R6 scoring rules on artificial binary labels and logits."""
from __future__ import annotations

import json
from math import log, log1p, sqrt
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r6_transfer import score
from cipher_lab_plugins.direct_block.present_r34_transfer.score import _model
from cipher_lab_plugins.direct_block.present_r45_transfer.score import _constant

_WARM, _COLD = 'r6-warm', 'r6-cold'
_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')


def _panels() -> tuple[Labels, Floats, Floats, Labels]:
    train = np.tile(np.array([[0, 1, 1, 0], [0, 1, 0, 0]], dtype=np.uint8), (1, 16))
    test = np.tile(np.array([[0, 1, 1, 0], [1, 1, 0, 0]], dtype=np.uint8), (1, 16))
    warm = np.tile(np.array([[-2, -0., 2, -2], [0, 2, -2, -2]], dtype=np.float32), (1, 16))
    cold = np.tile(np.array([[0, 2, -2, -2], [0, -2, -2, -2]], dtype=np.float32), (1, 16))
    for panel in (train, warm, cold, test):
        panel.setflags(write=False)
    return train, warm, cold, test


def _measure(train: Labels, warm: Floats, cold: Floats, test: Labels) -> dict[str, Any]:
    return score.measure(train, {_COLD: cold, _WARM: warm}, test)


def test_accuracy_schema_ties_and_train_frequency_baseline() -> None:
    result = _measure(*_panels())
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert set(result) == {_WARM, _COLD, 'constant', 'paired', 'boundary'}
    w, c, baseline = (result[name] for name in (_WARM, _COLD, 'constant'))
    assert [entry['correct_bits'] for entry in (w, c, baseline)] == [128, 80, 96]
    assert [entry['correct_blocks'] for entry in (w, c, baseline)] == [2, 0, 0]
    assert all(entry['total_bits'] == 128 and entry['rows'] == 2 for entry in (w, c, baseline))
    assert c['per_bit_correct'] == [1, 1, 1, 2] * 16
    assert baseline['per_bit_correct'] == [1, 2, 1, 2] * 16
    assert tuple(c['groups']) == _GROUPS
    assert [g['correct_bits'] for g in c['groups'].values()] == [16, 16, 16, 32]
    assert all(g['total_bits'] == 32 for g in c['groups'].values())
    assert baseline['train_rows'] == 2
    assert baseline['train_ones'] == [0, 2, 1, 0] * 16
    assert baseline['majority'] == [0, 1, 0, 0] * 16
    assert baseline['jeffreys_frequency'] == pytest.approx([1 / 6, 5 / 6, 1 / 2, 1 / 6] * 16)
    assert w['bce'] == pytest.approx((6 * log1p(np.exp(-2)) + 2 * log(2)) / 8)
    assert c['bce'] == pytest.approx((4 * log1p(np.exp(-2)) + 2 * log1p(np.exp(2))
                                      + 2 * log(2)) / 8)
    assert baseline['bce'] == pytest.approx(-(5 * log(5 / 6) + log(1 / 6) + 2 * log(.5)) / 8)
    assert result['paired']['warm-cold']['bce_difference'] == pytest.approx(w['bce'] - c['bce'])
    assert result['paired']['warm-cold']['overall'] == {
        'difference': .375, 'ci_lo': -1., 'ci_hi': 1.,
    }
    assert (w['ci_lo'], w['ci_hi']) == (0., 1.)
    assert result['boundary']['decision'] == 'INCONCLUSIVE'


def test_four_intervals_use_actual_plaintext_row_count() -> None:
    train, warm, cold, test = _panels()
    n = 512
    result = _measure(train, np.tile(warm, (n // 2, 1)), np.tile(cold, (n // 2, 1)),
                      np.tile(test, (n // 2, 1)))
    radius = sqrt(log(160) / (2 * n))
    boundary = result['boundary']
    assert boundary['test_rows'] == n
    assert (boundary['alpha'], boundary['ci_family']) == (.05, 4)
    assert boundary['absolute_radius'] == pytest.approx(radius)
    assert boundary['paired_radius'] == pytest.approx(2 * radius)
    for name, point in ((_WARM, 1.), (_COLD, .625), ('constant', .75)):
        assert result[name]['accuracy'] == point
        assert result[name]['ci_lo'] == pytest.approx(point - radius)
        assert result[name]['ci_hi'] == pytest.approx(min(1., point + radius))
    assert result['paired']['warm-cold']['overall'] == pytest.approx({
        'difference': .375, 'ci_lo': .375 - 2 * radius, 'ci_hi': .375 + 2 * radius,
    })
    assert boundary['decision'] == 'PREDICTABLE'
    assert boundary['predictable_by_slot'] == {_WARM: True, _COLD: False}
    assert boundary['bce_gain_point_estimates'] == pytest.approx({
        name: result['constant']['bce'] - result[name]['bce'] for name in (_WARM, _COLD)
    })


def test_bce_is_stable_for_large_and_very_confident_logits() -> None:
    train, _, _, test = _panels()
    warm = np.where(test == 1, 40., -40.).astype(np.float32)
    cold = np.where(test == 1, -1e38, 1e38).astype(np.float32)
    result = _measure(train, warm, cold, test)
    assert result[_WARM]['bce'] > 0
    assert result[_WARM]['bce'] == pytest.approx(log1p(np.exp(-40)), rel=1e-14, abs=0)
    assert result[_COLD]['bce'] == pytest.approx(float(np.float32(1e38)))


def test_near_random_with_real_intervals_and_train_baseline() -> None:
    train = np.repeat(np.array([[0], [1]], dtype=np.uint8), 64, axis=1)
    test = np.tile(train, (16_384, 1))
    warm = np.zeros_like(test, dtype=np.float32)
    boundary = _measure(train, warm, warm, test)['boundary']
    assert boundary['decision'] == 'NEAR_RANDOM'
    assert boundary['interval_in_band'] == {_WARM: True, _COLD: True, 'constant': True}
    assert boundary['bce_gain_within_limit'] == {_WARM: True, _COLD: True}


@pytest.mark.parametrize(('accuracies', 'baseline_bce', 'warm_bce', 'decision'), [
    ((.49, .51, .50), .005, 0., 'NEAR_RANDOM'),
    ((.49, .51, .50), .0050001, 0., 'INCONCLUSIVE'),
    ((.49, .51, .489999), .005, 0., 'INCONCLUSIVE'),
    ((.51, .51, .50), .005, 0., 'INCONCLUSIVE'),
    ((.51 + 1e-9, .51, .50), .005, .005, 'INCONCLUSIVE'),
    ((.51 + 1e-9, .51, .50), .005, .004, 'PREDICTABLE'),
])
def test_boundary_uses_full_intervals_and_exact_inequalities(
    monkeypatch: pytest.MonkeyPatch, accuracies: tuple[float, float, float],
    baseline_bce: float, warm_bce: float, decision: str,
) -> None:
    train, warm, cold, test = _panels()
    # Substitute exact dyadic radii and point scores to hit the boundary endpoints.
    radius = 2**-7
    warm_value, cold_value, baseline_value = accuracies
    warm_point, cold_point = warm_value + radius, cold_value - radius
    baseline_point = baseline_value + radius if baseline_value < .50 else baseline_value

    def model_fixture(logits: Floats, labels: Labels) -> dict[str, object]:
        return {**_model(logits, labels), 'accuracy': warm_point if logits is warm else cold_point,
                'bce': warm_bce if logits is warm else baseline_bce}

    def constant_fixture(train: Labels, test: Labels) -> dict[str, object]:
        return {**_constant(train, test), 'accuracy': baseline_point, 'bce': baseline_bce}

    monkeypatch.setattr(score, 'sqrt', lambda _: radius)
    monkeypatch.setattr(score, '_model', model_fixture)
    monkeypatch.setattr(score, '_constant', constant_fixture)
    assert _measure(train, warm, cold, test)['boundary']['decision'] == decision


@pytest.mark.parametrize('defect', ['slots', 'empty-train', 'empty-test', 'non-binary',
                                    'dtype', 'inf', 'rows', 'width'])
def test_reject_malformed_input(defect: str) -> None:
    train, warm, cold, test = _panels()
    slots = {_WARM: warm, _COLD: cold}
    if defect == 'slots':
        slots['r5-cold'] = slots.pop(_COLD)
    elif defect == 'empty-train':
        train = train[:0]
    elif defect == 'empty-test':
        test = test[:0]
    elif defect == 'non-binary':
        test = test.copy()
        test[0, 0] = 2
    elif defect == 'dtype':
        slots[_WARM] = cast(Floats, warm.astype(np.float64))
    elif defect == 'inf':
        slots[_WARM] = warm.copy()
        slots[_WARM][0, 0] = np.inf
    elif defect == 'rows':
        slots[_WARM] = warm[:1]
    else:
        train = train[:, :63]
    with pytest.raises(ValueError):
        score.measure(train, slots, test)
