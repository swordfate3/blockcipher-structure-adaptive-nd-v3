"""Score artificial 64-bit panels and check unweighted two-key aggregation."""
from __future__ import annotations

from math import log, log1p
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_per_key import score

_SLOTS = ('r3-k01', 'r3-k02')
_FIELDS = {'rows', 'accuracy', 'bce', 'correct_bits', 'total_bits', 'correct_blocks',
           'block_accuracy'}


def test_measure_uses_signed_logits_and_own_train_majorities() -> None:
    train = np.ones((2, 64), dtype=np.uint8)
    train[0, 0] = 0  # Tie: hard prediction 0, Jeffreys probability 1/2.
    train[:, 1] = 0  # Hard prediction 0, Jeffreys probability 1/6.
    test = np.ones((2, 64), dtype=np.uint8)
    test[0, :2] = 0
    logits = np.zeros(test.shape, dtype=np.float32)
    logits[0, :2] = -1
    logits[1, 3] = -1000  # Large incorrect logit still has a finite BCE.
    actual = score.measure(train_labels=train, logits=logits, test_labels=test)
    assert actual == {
        'model': dict(rows=2, correct_bits=127, total_bits=128, correct_blocks=1,
                      accuracy=127 / 128, block_accuracy=.5,
                      bce=pytest.approx((2 * log1p(np.exp(-1)) + 125 * log(2) + 1000) / 128)),
        'constant': dict(rows=2, correct_bits=126, total_bits=128, correct_blocks=1,
                         accuracy=126 / 128, block_accuracy=.5,
                         bce=pytest.approx((2 * log(2) - log(5 / 6) - log(1 / 6)
                                            - 124 * log(5 / 6)) / 128)),
    }
    other = score.measure(1 - train, logits, test)
    assert other['model'] == actual['model']
    assert other['constant'] == {
        'rows': 2, 'correct_bits': 2, 'total_bits': 128, 'correct_blocks': 0,
        'accuracy': 2 / 128, 'block_accuracy': 0,
        'bce': pytest.approx((2 * log(2) - log(1 / 6) - log(5 / 6) - 124 * log(1 / 6)) / 128),
    }


@pytest.mark.parametrize('invalid', ['empty-train', 'nonbinary-test', 'wrong-width',
                                   'nonfinite-logit', 'wrong-logit-dtype', 'mismatched-rows'])
def test_measure_rejects_invalid_panels(invalid: str) -> None:
    train = np.zeros((2, 64), dtype=np.uint8)
    test = train.copy()
    logits = np.zeros(test.shape, dtype=np.float32)
    if invalid == 'empty-train':
        train = train[:0]
    elif invalid == 'nonbinary-test':
        test[0, 0] = 2
    elif invalid == 'wrong-width':
        train = train[:, :-1]
    elif invalid == 'nonfinite-logit':
        logits[0, 0] = np.nan
    elif invalid == 'wrong-logit-dtype':
        logits = logits.astype(np.float64)
    else:
        logits = logits[:1]
    with pytest.raises(ValueError):
        score.measure(train, logits, test)


@pytest.fixture
def per_key() -> dict[str, Any]:
    return {
        _SLOTS[1]: {
            'model': dict(rows=3, correct_bits=128, total_bits=192, correct_blocks=1,
                          accuracy=2 / 3, block_accuracy=1 / 3, bce=.75),
            'constant': dict(rows=3, correct_bits=192, total_bits=192, correct_blocks=3,
                             accuracy=1., block_accuracy=1., bce=.25),
        },
        _SLOTS[0]: {
            'model': dict(rows=1, correct_bits=64, total_bits=64, correct_blocks=1,
                          accuracy=1., block_accuracy=1., bce=.25),
            'constant': dict(rows=1, correct_bits=32, total_bits=64, correct_blocks=0,
                             accuracy=.5, block_accuracy=0., bce=.75),
        },
    }


def test_aggregate_averages_rates_and_sums_counts(per_key: dict[str, Any]) -> None:
    result = score.aggregate(MappingProxyType(per_key))
    assert set(result) == {'model', 'constant', 'key_count'}
    assert result['key_count'] == 2
    assert result['model'] == dict(rows=4, correct_bits=192, total_bits=256, correct_blocks=2,
                                   accuracy=pytest.approx(5 / 6),
                                   block_accuracy=pytest.approx(2 / 3), bce=.5)
    assert result['constant'] == dict(rows=4, correct_bits=224, total_bits=256, correct_blocks=3,
                                      accuracy=.75, block_accuracy=.5, bce=.5)
    assert all(set(per_key[slot][branch]) == _FIELDS for slot in _SLOTS
               for branch in ('model', 'constant'))


@pytest.mark.parametrize('invalid', ['missing', 'extra', 'wrong-slot', 'missing-branch',
                                   'missing-metric', 'nan', 'boolean-count'])
def test_aggregate_rejects_incomplete_scores(per_key: dict[str, Any], invalid: str) -> None:
    first, second = _SLOTS
    if invalid == 'missing':
        per_key.pop(second)
    elif invalid == 'extra':
        per_key['r3-k03'] = per_key[second]
    elif invalid == 'wrong-slot':
        per_key['r3-k03'] = per_key.pop(second)
    elif invalid == 'missing-branch':
        per_key[first].pop('constant')
    elif invalid == 'missing-metric':
        per_key[first]['constant'].pop('block_accuracy')
    elif invalid == 'nan':
        per_key[first]['constant']['bce'] = float('nan')
    else:
        per_key[first]['model']['correct_blocks'] = True
    with pytest.raises(ValueError):
        score.aggregate(per_key)
