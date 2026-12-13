"""Artificial-only checks for the paired d-scan scoring contract."""
from __future__ import annotations

import json
from math import log, sqrt
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import config, score
from numpy.typing import NDArray

Floats = NDArray[np.float32]


def _labels(rows: int = 8) -> NDArray[np.uint8]:
    return np.tile(np.array([[0], [1]], dtype=np.uint8), (rows // 2, 1))


def _logits(rows: int, sign: int = 1) -> Floats:
    return np.full((rows, 1), float(sign), dtype=np.float32)


def _scan(rows: int = 8) -> tuple[NDArray[np.uint8], dict[int, dict[str, Floats]]]:
    labels = _labels(rows)
    perfect = 2 * labels.astype(np.float32) - 1
    anchors = {d: {'true': perfect, 'predicted': -perfect} for d in config.D_ROUNDS}
    return labels, anchors


def _controls(rows: int = 8,
              perfect: Floats | None = None) -> dict[int, dict[str, Floats]]:
    if perfect is None:
        perfect = _logits(rows)
    return {d: {'plaintext': perfect, 'shuffled': perfect} for d in config.CONTROL_D}


def _value(rows: int = 8) -> dict[str, Any]:
    labels, anchors = _scan(rows)
    return score.test(labels, anchors, _controls(rows))


def _by_round(entries: object, rounds: int) -> dict[str, Any]:
    for entry in cast(list[dict[str, Any]], entries):
        if entry['d'] == rounds:
            return entry
    raise AssertionError(f'missing d={rounds}')


def test_family_is_both_keys_together() -> None:
    # Per key: 16 anchor accuracies + 4 control accuracies + 8 paired differences.
    assert config.CI_FAMILY_PER_KEY == 28
    assert config.CI_FAMILY == 56
    paired = cast(dict[str, Any], config.recipe()['paired'])
    family = (paired['family'], paired['ci_family_per_key'], paired['ci_family_total'])
    assert family == (56, 28, 56)


def test_baseline_rows_and_json_roundtrip() -> None:
    labels = _labels()
    zero = np.zeros_like(labels, dtype=np.float32)
    assert score.measure(labels, zero) == {
        'rows': 8, 'correct': 4, 'accuracy': 0.5, 'bce': log(2),
        'tp': 4, 'tn': 0, 'fp': 4, 'fn': 0, 'positive_recall': 1., 'negative_recall': 0.,
    }
    value = score.test(labels, {d: {'true': zero, 'predicted': zero} for d in config.D_ROUNDS},
                       {d: {'plaintext': zero, 'shuffled': zero} for d in config.CONTROL_D})
    assert score.valid_test(json.loads(json.dumps(value)), 8) is True
    assert score.valid_test(value, 16) is False
    assert score.valid_test(value, True) is False
    assert score.valid_test(value, 0) is False
    assert score.valid_metrics(score.measure(labels, zero), 8) is True
    assert score.valid_metrics(score.measure(labels, zero), 6) is False


def test_saved_scan_requires_every_endpoint_exactly_once() -> None:
    """A scan is the frozen endpoint list, not any self-consistent subset."""
    value = _value()
    assert score.valid_test(value, 8) is True

    def broken(mutate: Any) -> dict[str, Any]:
        clone = json.loads(json.dumps(value))
        mutate(clone)
        return cast(dict[str, Any], clone)

    def drop_anchor(clone: dict[str, Any]) -> None:
        del clone['anchor'][-1]

    def duplicate_anchor(clone: dict[str, Any]) -> None:
        clone['anchor'][-1] = clone['anchor'][0]

    def reorder_anchor(clone: dict[str, Any]) -> None:
        clone['anchor'][0], clone['anchor'][1] = clone['anchor'][1], clone['anchor'][0]

    def drop_control(clone: dict[str, Any]) -> None:
        del clone['controls'][-1]

    def duplicate_control(clone: dict[str, Any]) -> None:
        clone['controls'][-1] = clone['controls'][0]

    def extra_control(clone: dict[str, Any]) -> None:
        clone['controls'].append({**clone['controls'][0], 'd': 10,
                                  'arms': clone['controls'][0]['arms'],
                                  'accuracy_intervals': clone['controls'][0]['accuracy_intervals']})

    def float_rows(clone: dict[str, Any]) -> None:
        clone['rows'] = 8.0

    for mutate in (drop_anchor, duplicate_anchor, reorder_anchor, drop_control,
                   duplicate_control, extra_control, float_rows):
        assert score.valid_test(broken(mutate), 8) is False
    assert score.valid_test(value, 8.0) is False


def test_family_radius_and_prediction_cost_direction() -> None:
    rows = 65_536
    labels = _labels(rows)
    perfect = 2 * labels.astype(np.float32) - 1
    anchors = {d: {'true': perfect, 'predicted': -perfect} for d in config.D_ROUNDS}
    controls = {d: {'plaintext': perfect, 'shuffled': -perfect} for d in config.CONTROL_D}
    value = score.test(labels, anchors, controls)
    radius = sqrt(log(2 * 56 / .05) / (2 * rows))
    assert value['decision'] == {
        'alpha': .05, 'ci_family': 56, 'chance': .5, 'paired_width': 2,
        'criterion': 'paired_two_sided_hoeffding', 'primary': 'predicted-true',
    }
    entry = cast(dict[str, Any], cast(list[Any], value['anchor'])[-1])
    assert entry['d'] == 16
    assert entry['accuracy_intervals'] == {
        'true': {'radius': radius, 'ci_lo': 1. - radius, 'ci_hi': 1.},
        'predicted': {'radius': radius, 'ci_lo': 0., 'ci_hi': radius},
    }
    assert entry['paired'] == {
        'candidate': 'predicted', 'baseline': 'true', 'rows': rows, 'wins': 0, 'losses': rows,
        'ties': 0, 'difference': -1., 'radius': 2 * radius, 'ci_lo': -1.,
        'ci_hi': -1. + 2 * radius,
    }
    assert entry['decision'] == {
        'accuracy_advantage_supported': {'true': True, 'predicted': False},
        'predicted_decline_supported': True, 'predicted_benefit_supported': False,
    }
    assert score.valid_test(value, rows) is True
    control = _by_round(value['controls'], 16)
    assert 'paired' not in control
    assert set(cast(dict[str, Any], control['arms'])) == {'plaintext', 'shuffled'}
    assert cast(dict[str, Any], control['arms'])['plaintext'] == \
        cast(dict[str, Any], entry['arms'])['true']


def test_pairing_uses_ordered_rows_and_class_feasibility() -> None:
    labels = _labels()
    true = np.array([[1.], [1.], [1.], [-1.], [-1.], [-1.], [-1.], [-1.]], dtype=np.float32)
    predicted = np.array([[-1.], [-1.], [1.], [-1.], [-1.], [-1.], [1.], [-1.]],
                         dtype=np.float32)
    zero = np.zeros((8, 1), dtype=np.float32)
    anchors = {d: {'true': true, 'predicted': predicted} for d in config.D_ROUNDS}
    controls = {d: {'plaintext': zero, 'shuffled': zero} for d in config.CONTROL_D}
    value = score.test(labels, anchors, controls)
    paired = cast(dict[str, Any], _by_round(value['anchor'], 2)['paired'])
    assert (paired['wins'], paired['losses'], paired['ties']) == (1, 2, 5)
    assert score.valid_test(value, 8) is True
    # Endpoint completeness is a separate gate from the pairing counts.
    del anchors[16]
    assert score.valid_test(score.test(labels, anchors, controls), 8) is False


def test_tampered_aggregates_are_rejected() -> None:
    value = _value()
    entry = cast(dict[str, Any], value['anchor'][0])
    arms = cast(dict[str, Any], entry['arms'])

    def broken(mutate: Any) -> dict[str, Any]:
        clone = json.loads(json.dumps(value))
        mutate(clone)
        return cast(dict[str, Any], clone)

    def set_accuracy(clone: dict[str, Any]) -> None:
        clone['anchor'][0]['arms']['true']['accuracy'] = .75

    def set_correct(clone: dict[str, Any]) -> None:
        clone['anchor'][0]['arms']['predicted']['correct'] = 4

    def set_bce(clone: dict[str, Any]) -> None:
        # The predicted arm is half wrong, so its loss cannot drop to zero.
        clone['anchor'][0]['arms']['predicted']['bce'] = 0.

    def set_wins(clone: dict[str, Any]) -> None:
        clone['anchor'][0]['paired']['wins'] = 7

    def set_radius(clone: dict[str, Any]) -> None:
        clone['anchor'][0]['accuracy_intervals']['true']['radius'] = .1

    def set_difference(clone: dict[str, Any]) -> None:
        clone['anchor'][0]['paired']['difference'] = .5

    def set_flag(clone: dict[str, Any]) -> None:
        clone['anchor'][0]['decision']['accuracy_advantage_supported']['true'] = True

    def drop_arm(clone: dict[str, Any]) -> None:
        del clone['anchor'][0]['arms']['true']

    def drop_control(clone: dict[str, Any]) -> None:
        clone['controls'] = []

    def add_field(clone: dict[str, Any]) -> None:
        clone['extra'] = 1

    for mutate in (set_accuracy, set_correct, set_bce, set_wins, set_radius, set_difference,
                   set_flag, drop_arm, drop_control, add_field):
        assert score.valid_test(broken(mutate), 8) is False
    assert score.valid_metrics({**arms['true'], 'correct': 3}, 8) is False


def test_inputs_are_validated() -> None:
    labels = _labels()
    zero = _logits(8, 0)
    with pytest.raises(ValueError):
        score.test(labels, {2: {'true': zero}}, {8: {'plaintext': zero, 'shuffled': zero}})
    with pytest.raises(ValueError):
        score.test(labels, {2: {'true': zero, 'predicted': zero}},
                    {8: {'plaintext': zero}})
    with pytest.raises(ValueError):
        score.test(labels, {2: {'true': zero, 'predicted': zero, 'plaintext': zero}},
                    {8: {'plaintext': zero, 'shuffled': zero}})
    with pytest.raises(ValueError):
        score.test(labels, {}, {})
    with pytest.raises(ValueError):
        score.measure(labels, np.zeros((8, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        score.measure(np.zeros((8, 1), dtype=np.uint8), zero)
    with pytest.raises(ValueError):
        score.measure(np.tile(np.array([[0], [1]], dtype=np.uint8), (4, 1)),
                      np.zeros((8, 1), dtype=np.float32).astype(np.float64))
