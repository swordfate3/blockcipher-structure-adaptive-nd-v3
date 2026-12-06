from __future__ import annotations

import json
from math import log, sqrt
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.routed64_frontier import config


def test_score_preserves_both_denominators_and_train_only_baseline() -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier.score import measure

    train = np.zeros((4, 64), dtype=np.uint8)
    train[:2, 0] = 1
    train[:2, 16:32] = 1
    train[:, 32:48] = 1
    test = np.zeros((2, 64), dtype=np.uint8)
    test[0] = 1
    logits = np.where(test == 1, 1000, -1000).astype(np.float32)
    logits[1, :17] = 0

    measured = measure('skinny', train, logits, test)
    result = cast(dict[str, object], json.loads(json.dumps(measured, allow_nan=False)))
    model = cast(dict[str, object], result['model'])
    constant = cast(dict[str, object], result['constant'])
    assert model == {
        'rows': 2, 'correct_bits': 111, 'total_bits': 128, 'accuracy': 111 / 128,
        'correct_blocks': 1, 'block_accuracy': .5, 'bce': pytest.approx(17 * log(2) / 128),
        'ci_lo': 0., 'ci_hi': 1.,
    }
    constant_bce = (34 * log(2) - 47 * log(.1 * .9)) / 128
    assert constant == {
        'rows': 2, 'correct_bits': 64, 'total_bits': 128, 'accuracy': .5,
        'correct_blocks': 0, 'block_accuracy': 0., 'bce': pytest.approx(constant_bce),
        'ci_lo': 0., 'ci_hi': 1.,
    }
    assert result['bce_gain'] == pytest.approx(constant_bce - 17 * log(2) / 128)
    assert result['per_bit'] == {
        'rows': 2, 'train_rows': 4,
        'train_ones': [2] + [0] * 15 + [2] * 16 + [4] * 16 + [0] * 16,
        'majority': [0] * 32 + [1] * 16 + [0] * 16,
        'jeffreys_frequency': [.5] + [.1] * 15 + [.5] * 16 + [.9] * 16 + [.1] * 16,
        'model_correct': [1] * 17 + [2] * 47, 'constant_correct': [1] * 64,
    }
    assert result['groups'] == {
        f'row{i}': {
            'start': i * 16, 'stop': (i + 1) * 16,
            'model': {'correct_bits': hits, 'total_bits': 32, 'accuracy': hits / 32},
            'constant': {'correct_bits': 16, 'total_bits': 32, 'accuracy': .5},
        }
        for i, hits in enumerate((16, 31, 32, 32))
    }


@pytest.mark.parametrize('cipher', ['simon', 'speck'])
def test_word_diagnostics_and_ci_use_plaintexts_and_all_12_intervals(cipher: str) -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier.score import measure

    train = np.ones((3, 64), dtype=np.uint8)
    test = np.zeros((256, 64), dtype=np.uint8)
    test[:32] = 1
    logits = np.full(test.shape, -1000, dtype=np.float32)
    logits[:, :32] = 1000
    result = measure(cipher, train, logits, test)
    model = cast(dict[str, object], result['model'])
    constant = cast(dict[str, object], result['constant'])
    radius = sqrt(log(2 * 12 / .05) / (2 * len(test)))
    assert (model['ci_lo'], model['ci_hi']) == pytest.approx((.5 - radius, .5 + radius))
    assert (constant['ci_lo'], constant['ci_hi']) == pytest.approx((.125 - radius, .125 + radius))
    assert model['bce'] == pytest.approx(500.)
    assert constant['correct_blocks'] == 32
    assert constant['rows'] == 256
    groups = cast(dict[str, dict[str, object]], result['groups'])
    assert list(groups) == ['high', 'low']
    assert groups['high'] == {
        'start': 0, 'stop': 32,
        'model': {'correct_bits': 1024, 'total_bits': 8192, 'accuracy': .125},
        'constant': {'correct_bits': 1024, 'total_bits': 8192, 'accuracy': .125},
    }
    assert groups['low']['start'] == 32
    assert groups['low']['stop'] == 64
    assert groups['low']['model'] == {'correct_bits': 7168, 'total_bits': 8192, 'accuracy': .875}


@pytest.mark.parametrize('bad', ['cipher', 'train', 'test', 'shape', 'nonfinite', 'dtype'])
def test_score_rejects_invalid_panels(bad: str) -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier.score import measure

    train = np.zeros((3, 64), dtype=np.uint8)
    test = np.ones((2, 64), dtype=np.uint8)
    logits = np.zeros(test.shape, dtype=np.float32)
    cipher = 'present' if bad == 'cipher' else 'simon'
    if bad == 'train':
        train[0, 0] = 2
    if bad == 'test':
        test = test[:0]
    if bad == 'shape':
        logits = logits[:, :-1]
    if bad == 'nonfinite':
        logits[0, 0] = np.inf
    if bad == 'dtype':
        logits = logits.astype(np.float64)
    with pytest.raises(ValueError):
        measure(cipher, train, logits, test)


def test_near_full_failure_evidence_fits_runstore_cap() -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier.score import measure

    from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, _encode

    train = np.zeros((524_288, 64), dtype=np.uint8)
    test = np.zeros((65_536, 64), dtype=np.uint8)
    logits = np.empty(test.shape, dtype=np.float32)
    for bit in range(64):
        train[:100_001 + 101 * bit, bit] = 1
        test[:50_001 + 101 * bit, bit] = 1
        logits[:, bit] = (-1.) ** bit / 3
    scores = {cipher: measure(cipher, train, logits, test) for cipher in config.CIPHERS}
    committed = config.SLOTS[:-1]
    evidence = {'test': {
        'keys': {slot: scores[config.CELLS[slot][0]] for slot in committed},
        'activated': dict.fromkeys(committed, True), 'boundary': None,
    }}
    assert len(committed) == 5
    assert len(_encode(evidence)) <= _MAX_FAILURE_EVIDENCE == 128 * 1024


def _gate_score(lo: float, hi: float, gain: float) -> dict[str, object]:
    rows = config.TEST_ROWS
    bits = rows * 64
    hits = round((lo + hi) / 2 * bits)
    return {
        'model': dict(rows=rows, correct_bits=hits, total_bits=bits, correct_blocks=0,
                      accuracy=hits / bits, bce=.7, block_accuracy=0., ci_lo=lo, ci_hi=hi),
        'constant': dict(rows=rows, correct_bits=bits // 2, total_bits=bits, correct_blocks=0,
                         accuracy=.5, bce=.7 + gain, block_accuracy=0., ci_lo=.49, ci_hi=.51),
        'bce_gain': gain,
    }


def test_aggregate_records_only_r3_dispositions() -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier.score import aggregate

    keys: dict[str, object] = {slot: _gate_score(.510001, .53, .00001) for slot in config.SLOTS}
    for slot in ('simon-r3-k01', 'simon-r3-k02', 'skinny-r3-k01'):
        keys[slot] = _gate_score(.49, .51, .005)

    actual = aggregate(keys)
    assert actual == {
        'tested_rounds': [3],
        'ciphers': {
            'simon': {'rounds': {'3': 'NEAR_RANDOM'}, 'first_near_random_round': 3},
            'skinny': {'rounds': {'3': 'INCONCLUSIVE'}, 'first_near_random_round': None},
            'speck': {'rounds': {'3': 'PREDICTABLE'}, 'first_near_random_round': None},
        },
    }
    assert json.loads(json.dumps(actual)) == actual


@pytest.mark.parametrize(('passing', 'failing'), [
    ((.510001, .53, .01), (.51, .53, .01)),  # Strict accuracy threshold.
    ((.510001, .53, .01), (.52, .54, 0.)),  # Strict BCE improvement.
    ((.49, .51, .005), (.49, .51, .005001)),  # Inclusive BCE limit.
    ((.49, .51, .005), (.489999, .51, 0.)),  # Entire interval must fit.
    ((.49, .51, .005), (.49, .510001, 0.)),
])
def test_r3_requires_both_keys_to_pass_the_same_gate(
    passing: tuple[float, float, float], failing: tuple[float, float, float],
) -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier.score import aggregate

    keys = {slot: _gate_score(*passing) for slot in config.SLOTS}
    for slot in ('simon-r3-k01', 'skinny-r3-k02'):
        keys[slot] = _gate_score(*failing)
    decisions = cast(dict[str, object], aggregate(keys)['ciphers'])
    for cipher in ('simon', 'skinny'):
        assert decisions[cipher] == {
            'rounds': {'3': 'INCONCLUSIVE'}, 'first_near_random_round': None,
        }


@pytest.mark.parametrize('bad', ['missing', 'extra', 'missing_ci', 'bool_gain', 'denominator'])
def test_aggregate_rejects_missing_foreign_and_invalid_scores(bad: str) -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier.score import aggregate

    scores: dict[str, object] = {slot: _gate_score(.49, .51, .001) for slot in config.SLOTS}
    slot = config.SLOTS[0]
    entry = cast(dict[str, object], scores[slot])
    model = cast(dict[str, object], entry['model'])
    if bad == 'missing':
        del scores[slot]
    elif bad == 'extra':
        scores['speck-r6-k01'] = entry
    elif bad == 'missing_ci':
        del model['ci_hi']
    elif bad == 'bool_gain':
        entry['bce_gain'] = True
    else:
        model['total_bits'] = model['rows']
    with pytest.raises(ValueError):
        aggregate(scores)
