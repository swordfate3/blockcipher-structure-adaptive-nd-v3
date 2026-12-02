"""Fixed reversal cases, thresholds and scoring on artificial arrays."""
from math import log

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_residual_stability import config, score


@pytest.mark.parametrize(('bces', 'expected'), [
    ((.05, .05, .05, .05), 'RESCUED'),
    ((.05, .05, .05, .06), 'PARTIAL_IMPROVEMENT'),
    ((.05, .06, .05, .06), 'NO_IMPROVEMENT'),
    ((.06, .05, .05, .05), 'REGRESSION'),
])
def test_verdict(bces: tuple[float, ...], expected: str) -> None:
    train = {slot: .05 if config.ARMS[slot][2] == 'residual'
             or config.ARMS[slot][0] == ('K01' if config.ARMS[slot][1] == 71 else 'K02')
             else log(2) for slot in config.SLOTS}
    test = {slot: (1., .01) if train[slot] == .05 else (.50, log(2))
            for slot in config.SLOTS}
    for pair, bce in zip(config.PAIRS, bces, strict=True):
        test[f'{pair}-residual'] = (.99, bce)
    evaluation = score.verdict(train, test)
    assert evaluation['outcome'] == expected
    assert evaluation['baseline_reproduced'] is True
    assert evaluation['passed_fraction']['residual'] == sum(bce <= .05 for bce in bces) / 4
    test['k02-s71-original'] = (.50, .70)
    evaluation = score.verdict(train, test)
    assert evaluation['outcome'] == 'UNDETERMINED'
    assert evaluation['baseline_mismatches'] == ['k02-s71-original']


def test_hard_ties_groups_constant_and_paired() -> None:
    train = np.repeat(np.arange(2, dtype=np.uint8)[:, None], 64, axis=1)
    test = np.zeros((2, 64), dtype=np.uint8)
    test[0, ::4] = 1
    test[1] = 1
    original = np.zeros((2, 64), dtype=np.float32)
    residual = np.where(test, 7., -7.).astype(np.float32)
    keys = {'K01': train, 'K02': train}
    labels = {'K01': test, 'K02': test}
    logits = {slot: residual if slot.endswith('-residual') else original
              for slot in config.SLOTS}
    result = score.measure(keys, logits, labels, dict.fromkeys(config.SLOTS, .02))
    arm = result['arms']['k01-s71-original']
    assert (arm['correct_bits'], arm['correct_blocks']) == (80, 1)
    assert [group['accuracy'] for group in arm['groups'].values()] == [1., .5, .5, .5]
    assert result['constant']['K01']['correct_bits'] == 48
    assert result['constant']['K01']['bce'] == pytest.approx(log(2))
    pair = result['paired']['k01-s71']
    assert pair['accuracy_difference'] == .375
    assert pair['bce_difference'] < 0
