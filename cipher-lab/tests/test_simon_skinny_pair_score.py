"""Artificial schema-2 three-arm scoring contract with global 24-member family."""
from __future__ import annotations

import json
from math import log, sqrt
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.simon_skinny_pair import config, score


def test_ci_family_is_global_two_ciphers_two_keys_three_arms_three_pairs() -> None:
    assert config.CI_FAMILY == 2 * 2 * (3 + 3) == 24
    paired = cast(dict[str, Any], config.recipe()['paired'])
    assert paired['family'] == 24 and paired['aggregate_schema'] == 2
    assert paired['contrasts'] == [['predicted', 'true'],
                                   ['predicted-correct', 'predicted'],
                                   ['predicted-correct', 'true']]


def test_baseline_rows_and_json_roundtrip() -> None:
    labels = np.tile(np.array([[0], [1]], dtype=np.uint8), (4, 1))
    zero = np.zeros_like(labels, dtype=np.float32)
    assert score.measure(labels, zero) == {
        'rows': 8, 'correct': 4, 'accuracy': 0.5, 'bce': log(2),
        'tp': 4, 'tn': 0, 'fp': 4, 'fn': 0, 'positive_recall': 1., 'negative_recall': 0.,
    }
    outcome = score.test(labels, {12: dict.fromkeys(config.ANCHOR_ARMS, zero)})
    assert score.valid_test(json.loads(json.dumps(outcome)), 8, 12)
    assert not score.valid_test(outcome, 16, 12)
    assert not score.valid_test(outcome, True, 12)
    assert not score.valid_test(outcome, 0, 12)
    assert not score.valid_test(outcome, 8, 7)
    assert score.valid_metrics(score.measure(labels, zero), 8)
    assert not score.valid_metrics(score.measure(labels, zero), 6)


def test_test_scores_are_paired_on_the_same_labels_and_schema2() -> None:
    labels = np.array([[0], [1]] * 4, dtype=np.uint8)
    signed = 2. * labels.astype(np.float32) - 1.
    hits = {'true': [1, 0, 0, 1, 0, 1, 1, 1],
            'predicted': [0, 1, 0, 1, 1, 0, 1, 0],
            'predicted-correct': [1, 1, 1, 1, 0, 0, 1, 0]}
    arms = {arm: np.where(np.array(rows)[:, None], signed, -signed)
            for arm, rows in hits.items()}
    outcome = score.test(labels, {7: arms})
    assert score.valid_test(outcome, len(labels), 7)
    assert outcome['schema'] == 2 and outcome['rows'] == 8
    endpoints = cast(list[dict[str, Any]], outcome['endpoints'])
    assert [endpoint['d'] for endpoint in endpoints] == [7]
    pairs = endpoints[0]['paired']
    assert {contrast: (entry['wins'], entry['losses'], entry['difference'])
            for contrast, entry in pairs.items()} == {
        'predicted-vs-true': (2, 3, -1 / 8),
        'predicted-correct-vs-predicted': (2, 1, 1 / 8),
        'predicted-correct-vs-true': (2, 2, 0.),
    }
    joint = endpoints[0]['joint_correctness']
    expected = [[0] * 8 for _ in range(2)]
    for row, label in enumerate(labels[:, 0]):
        cell = sum(hits[arm][row] << (2 - index)
                   for index, arm in enumerate(config.ANCHOR_ARMS))
        expected[int(label)][cell] += 1
    assert joint == expected
    radius = sqrt(log(2 * 24 / .05) / (2 * len(labels)))
    endpoint_ci = endpoints[0]['accuracy_intervals']['true']
    assert endpoint_ci['radius'] == radius
    pair_ci = pairs['predicted-correct-vs-true']
    assert pair_ci['radius'] == 2 * radius


@pytest.mark.parametrize('bad', ['missing', 'negative', 'bool', 'float', 'shape', 'total',
                                 'class-marginal', 'pair-marginal'])
def test_joint_correctness_schema_is_strict(bad: str) -> None:
    from copy import deepcopy

    bits = np.tile(np.arange(8, dtype=np.uint8), 2)
    labels = np.repeat(np.array([[0], [1]], dtype=np.uint8), 8, axis=0)
    signed = 2. * labels.astype(np.float32) - 1.
    logits = {arm: np.where(((bits >> (2 - index)) & 1)[:, None], signed, -signed)
              for index, arm in enumerate(config.ANCHOR_ARMS)}
    outcome = score.test(labels, {12: logits})
    assert score.valid_test(outcome, 16, 12)
    endpoints = cast(list[dict[str, object]], deepcopy(outcome['endpoints']))
    endpoint = endpoints[0]
    joint = cast(list[list[int]], endpoint['joint_correctness'])
    assert joint == [[1] * 8, [1] * 8]
    if bad == 'missing':
        del endpoint['joint_correctness']
    elif bad in ('negative', 'bool', 'float'):
        joint[0][0] = cast(int, {'negative': -1, 'bool': True, 'float': 1.}[bad])
    elif bad == 'shape':
        joint[0].pop()
    elif bad == 'total':
        joint[0][0] += 1
    elif bad == 'class-marginal':
        joint[0][0] -= 1
        joint[0][7] += 1
    else:
        joint[0][0] -= 1
        joint[0][7] -= 1
        joint[0][1] += 1
        joint[0][6] += 1
    outcome['endpoints'] = endpoints
    assert not score.valid_test(outcome, 16, 12)


def test_report_rejects_incompatible_paired_counts() -> None:
    labels = np.array([[0], [1]] * 4, dtype=np.uint8)
    logits = np.array([[-1.], [1.], [1.], [-1.]] * 2, dtype=np.float32)
    arms = dict.fromkeys(config.ANCHOR_ARMS, logits)
    outcome = score.test(labels, {12: arms})
    assert score.valid_test(outcome, 8, 12)
    endpoint = cast(dict[str, Any], cast(list[Any], outcome['endpoints'])[0])
    endpoint['paired']['predicted-correct-vs-true'].update(wins=1, losses=1, ties=6)
    assert not score.valid_test(outcome, 8, 12)


@pytest.mark.parametrize('bad', ['endpoint', 'missing-arm', 'logit-shape', 'labels'])
def test_inputs_are_validated(bad: str) -> None:
    labels = np.tile(np.array([[0], [1]], dtype=np.uint8), (4, 1))
    zero = np.zeros_like(labels, dtype=np.float32)
    logits: dict[int, dict[str, Any]] = {12: dict.fromkeys(config.ANCHOR_ARMS, zero)}
    check_labels = labels
    if bad == 'endpoint':
        logits = {13: dict.fromkeys(config.ANCHOR_ARMS, zero)}
    elif bad == 'missing-arm':
        del logits[12]['predicted']
    elif bad == 'logit-shape':
        logits[12]['true'] = np.zeros((8, 2), dtype=np.float32)
    else:
        check_labels = labels[:7]
    with pytest.raises(ValueError):
        score.test(check_labels, logits)
