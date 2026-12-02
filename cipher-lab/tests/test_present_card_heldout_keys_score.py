from __future__ import annotations

import json
import math

import numpy as np
import pytest
from cipher_lab_plugins.innovation1.present_card_heldout_keys import config, report, score
from numpy.typing import NDArray

SEEDS = (26111741, 26111743, 26111745)
SLOTS = tuple(f's{seed}-{arm}' for seed in SEEDS for arm in ('fixed-key', 'per-pair-key'))
KEYS, ROWS = 64, 2048


def test_frozen_recipe() -> None:
    assert (config.TEST_KEYS, config.TEST_ROWS_PER_KEY, config.SEEDS, config.SLOTS) == (
        KEYS, ROWS, SEEDS, SLOTS)


@pytest.fixture
def panel() -> tuple[dict[str, NDArray[np.float32]], NDArray[np.uint8]]:
    labels = np.tile(np.array([0, 1, 0, 1], dtype=np.uint8), KEYS * ROWS // 4).reshape(-1, 1)
    fixed = np.tile(np.array([0, 2, -2, -2], dtype=np.float32), KEYS * ROWS // 4).reshape(-1, 1)
    varied = np.repeat(np.array([[-2, 2, 2, -2], [-2, 2, -2, 2]], dtype=np.float32),
                       KEYS // 2, axis=0)
    varied = np.tile(varied, (1, ROWS // 4)).reshape(-1, 1)
    tie = np.zeros_like(fixed)
    return dict(zip(SLOTS, (fixed, varied, varied, fixed, tie, tie), strict=True)), labels


def test_saved_metrics_pairing_and_cluster_intervals(
    panel: tuple[dict[str, NDArray[np.float32]], NDArray[np.uint8]],
) -> None:
    logits, labels = panel
    before = {slot: array.tobytes() for slot, array in logits.items()}
    labels_before = labels.tobytes()
    result = score.measure(dict(reversed(tuple(logits.items()))), labels)
    assert {slot: array.tobytes() for slot, array in logits.items()} == before
    assert labels.tobytes() == labels_before
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result['schema'] == 1
    assert list(result['arms']) == list(SLOTS)
    first, second, third = map(str, SEEDS)
    assert list(result['paired']) == [first, second, third]
    assert result['test_keys'] == KEYS
    assert result['rows_per_key'] == ROWS

    fixed = result['arms'][SLOTS[0]]
    assert fixed['pairs'] == KEYS * ROWS
    assert fixed['correct_pairs'] == KEYS * ROWS // 2
    assert fixed['accuracy'] == 0.5
    assert fixed['accuracy_ci95'] == {'lower': 0.5, 'upper': 0.5}
    assert fixed['recall'] == {'0': 0.5, '1': 0.5}
    assert fixed['confusion'] == dict.fromkeys(('tn', 'fp', 'fn', 'tp'), KEYS * ROWS // 4)
    easy = math.log1p(math.exp(-2))
    wrong = math.log1p(math.exp(2))
    fixed_bce = (math.log(2) + 2 * easy + wrong) / 4
    varied_first_bce = (easy + wrong) / 2
    assert fixed['bce'] == pytest.approx(fixed_bce)
    varied = result['arms'][SLOTS[1]]
    assert varied['accuracy'] == 0.75
    assert len(varied['by_key']) == KEYS
    assert [row['group'] for row in varied['by_key']] == list(range(KEYS))
    assert varied['by_key'][31] == pytest.approx({
        'group': 31, 'correct_pairs': ROWS // 2, 'accuracy': 0.5, 'bce': varied_first_bce})
    assert varied['by_key'][32] == pytest.approx({
        'group': 32, 'correct_pairs': ROWS, 'accuracy': 1, 'bce': easy})
    assert varied['bce'] == pytest.approx((varied_first_bce + easy) / 2)
    assert varied['accuracy'] == sum(key['accuracy'] for key in varied['by_key']) / KEYS
    assert result['arms'][SLOTS[4]]['recall'] == {'0': 0.0, '1': 1.0}
    assert result['arms'][SLOTS[4]]['bce'] == pytest.approx(math.log(2))

    positive, negative, zero = (result['paired'][seed] for seed in (first, second, third))
    assert (positive['both_correct'], positive['per_pair_only_correct'],
            positive['fixed_only_correct'], positive['both_wrong']) == (49152, 49152, 16384, 16384)
    assert (negative['both_correct'], negative['per_pair_only_correct'],
            negative['fixed_only_correct'], negative['both_wrong']) == (49152, 16384, 49152, 16384)
    assert positive['accuracy_delta'] == 0.25
    assert negative['accuracy_delta'] == -0.25
    assert zero['accuracy_delta_ci95_simultaneous'] == {'lower': 0.0, 'upper': 0.0}
    assert [row['accuracy_delta'] for row in positive['by_key']] == [0.0] * 32 + [0.5] * 32
    assert positive['by_key'][0]['bce_delta'] == pytest.approx(varied_first_bce - fixed_bce)
    assert positive['by_key'][-1]['bce_delta'] == pytest.approx(easy - fixed_bce)
    assert negative['bce_delta'] == pytest.approx(-positive['bce_delta'])
    assert result['inference']['df'] == 63
    # Here exactly half the key means lie 0.25 on either side of their mean.
    se = 0.25 / math.sqrt(63)
    width = 2.459584073854 * se
    assert positive['accuracy_delta_ci95_simultaneous'] == pytest.approx({
        'lower': 0.25 - width, 'upper': 0.25 + width})
    assert negative['accuracy_delta_ci95_simultaneous'] == pytest.approx({
        'lower': -0.25 - width, 'upper': -0.25 + width})
    assert varied['accuracy_ci95'] == pytest.approx({
        'lower': 0.75 - 1.998340542521 * se, 'upper': 0.75 + 1.998340542521 * se})
    cross = result['acceptance']['cross_key']
    assert not cross['all_pass']
    assert cross['by_seed'][first]['lower'] == pytest.approx(0.75 - 2.175742481602 * se)
    assert cross['by_seed'][first]['passed']
    assert cross['by_seed'][second] == cross['by_seed'][third] == {'lower': 0.5, 'passed': False}
    assert result['acceptance']['training_advantage'] == {
        'all_pass': False, 'by_seed': {first: True, second: False, third: False}}
    assert result['seed_ranges'] == {
        'fixed_key_accuracy': {'min': 0.5, 'max': 0.75},
        'per_pair_key_accuracy': {'min': 0.5, 'max': 0.75},
        'accuracy_delta': {'min': -0.25, 'max': 0.25},
    }


def test_acceptance_families_and_stable_extreme_bce(
    panel: tuple[dict[str, NDArray[np.float32]], NDArray[np.uint8]],
) -> None:
    logits, labels = panel
    magnitude = np.finfo(np.float32).max
    perfect = np.where(labels == 1, magnitude, -magnitude)
    mixed = {slot: perfect if i % 2 else -perfect for i, slot in enumerate(SLOTS)}
    passed = score.measure(mixed, labels)
    assert passed['acceptance']['cross_key']['all_pass']
    assert passed['acceptance']['training_advantage']['all_pass']
    assert passed['arms'][SLOTS[0]]['bce'] == float(magnitude)
    assert passed['arms'][SLOTS[1]]['bce'] == 0.0
    assert passed['paired'][str(SEEDS[0])]['accuracy_delta_ci95_simultaneous'] == {
        'lower': 1.0, 'upper': 1.0}
    mixed[SLOTS[-2]] = perfect
    equality = score.measure(mixed, labels)
    assert equality['acceptance']['cross_key']['all_pass']
    assert not equality['acceptance']['training_advantage']['all_pass']


def test_positive_point_estimates_do_not_replace_simultaneous_lower_bounds(
    panel: tuple[dict[str, NDArray[np.float32]], NDArray[np.uint8]],
) -> None:
    logits, labels = panel
    fixed = logits[SLOTS[0]]
    per_pair = fixed.copy()
    per_pair[-ROWS:] = np.where(labels[-ROWS:] == 1, np.float32(2), np.float32(-2))
    result = score.measure(dict(zip(SLOTS, [fixed, per_pair] * 3, strict=True)), labels)
    cross = result['acceptance']['cross_key']
    training = result['acceptance']['training_advantage']
    assert not cross['all_pass'] and not training['all_pass']
    for seed, slot in zip(SEEDS, SLOTS[1::2], strict=True):
        assert result['arms'][slot]['accuracy'] > 0.5 > cross['by_seed'][str(seed)]['lower']
        paired = result['paired'][str(seed)]
        assert paired['accuracy_delta'] > 0 > paired['accuracy_delta_ci95_simultaneous']['lower']
        assert not cross['by_seed'][str(seed)]['passed'] and not training['by_seed'][str(seed)]
    files = report.report_files({
        'summary': {'test': json.loads(json.dumps(result, sort_keys=True))},
        'status': 'SUCCEEDED', 'run_id': 'artificial-linked',
        'run_ref': 'data/artificial-linked/run.json', 'run_sha256': '0' * 64,
    })
    markdown = files['report.md'].decode()
    assert '50.7812%' in markdown and '逐对换钥训练优势 **未定**' in markdown


@pytest.mark.parametrize('issue', [
    'missing', 'extra', 'short-logits', 'wrong-axis', 'fp64', 'nan', 'infinity',
    'short-panel', 'label-flat', 'label-int', 'label-not-binary', 'key-imbalance',
])
def test_rejects_unaligned_or_invalid_arrays(
    panel: tuple[dict[str, NDArray[np.float32]], NDArray[np.uint8]], issue: str,
) -> None:
    logits, labels = panel
    slot = SLOTS[-1]
    if issue == 'missing':
        del logits[slot]
    elif issue == 'extra':
        logits['extra'] = logits[slot]
    elif issue == 'short-logits':
        logits[slot] = logits[slot][:-1]
    elif issue == 'wrong-axis':
        logits[slot] = logits[slot].reshape(-1, 2)
    elif issue == 'fp64':
        logits[slot] = logits[slot].astype(np.float64)
    elif issue in ('nan', 'infinity'):
        logits[slot][-1, 0] = np.nan if issue == 'nan' else np.inf
    elif issue == 'short-panel':
        labels = labels[:-ROWS]
        logits = {name: z[:-ROWS] for name, z in logits.items()}
    elif issue == 'label-flat':
        labels = labels.ravel()
    elif issue == 'label-int':
        labels = labels.astype(np.int64)
    elif issue == 'label-not-binary':
        labels[-1, 0] = 2
    else:
        # Preserve global balance but shift a positive from key 0 to key 1.
        labels[1, 0], labels[ROWS, 0] = 0, 1
    with pytest.raises(ValueError, match='INVALID_TEST_'):
        score.measure(logits, labels)
