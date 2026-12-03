"""Score hand-authored binary panels without generating ciphertext or logits."""
from __future__ import annotations

from collections.abc import Iterator
from math import exp, log, log1p, sqrt
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_multikey import config, score
from numpy.typing import NDArray

_IDS = tuple(f'{group}{i:02d}' for group in 'TH' for i in range(1, 17))
type Panels = tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.uint8]]


@pytest.fixture
def panels(monkeypatch: pytest.MonkeyPatch) -> Panels:
    monkeypatch.setattr(config, 'TRAIN_ROWS', 4)
    monkeypatch.setattr(config, 'TEST_ROWS', 2)
    train = np.zeros((4, 64), dtype=np.uint8)
    train[:, 1] = 1
    train[:2, 2] = 1
    train[:3, 3] = 1
    logits = np.full((2, 64), -2, dtype=np.float32)
    logits[:, 1:4] = [2, 0, 2]
    test = np.zeros((2, 64), dtype=np.uint8)
    test[:, 1:4] = 1
    return train, logits, test


def test_bit_counts_block_hits_pooled_jeffreys_and_paired_interval(panels: Panels) -> None:
    train, logits, test = panels
    requested: list[str] = []

    def stream() -> Iterator[tuple[str, NDArray[np.uint8]]]:
        # Reuse the producer's buffer to check that each panel is scored on arrival.
        labels = test.copy()
        for i, key in enumerate(_IDS):
            labels[:] = test
            if i == 0:
                labels[1, -1] = 1
            if i >= 28:
                labels[:, 2] = 0
            requested.append(key)
            yield key, labels

    result = score.measure(train, logits, stream())
    assert set(result) == {'keys', 'seen', 'held_out'}
    keys = cast(list[dict[str, Any]], result['keys'])
    assert requested == [key['key_id'] for key in keys] == list(_IDS)
    assert set(keys[0]) == {'key_id', 'model', 'constant'}
    model, constant = keys[0]['model'], keys[0]['constant']
    assert model['per_bit_correct'] == [2] * 63 + [1]
    assert constant['per_bit_correct'] == [2, 2, 0] + [2] * 60 + [1]
    assert (model['correct_bits'], model['total_bits'], model['correct_blocks']) == (127, 128, 1)
    assert (constant['correct_bits'], constant['total_bits'], constant['correct_blocks']) == (
        125, 128, 0,
    )
    assert model['bce'] == pytest.approx((125 * log1p(exp(-2)) + log1p(exp(2)) + 2*log(2)) / 128)
    expected = -(123 * log(.9) + log(.1) + 2 * log(.5) + 2 * log(.7)) / 128
    assert constant['bce'] == pytest.approx(expected)

    seen = cast(dict[str, float], result['seen'])
    held_out = cast(dict[str, float], result['held_out'])
    assert seen == pytest.approx({
        'mean_accuracy': 1 - 1/(16*128), 'mean_constant_accuracy': (126 - 1/16)/128,
        'mean_bce': (model['bce'] + 15 * keys[1]['model']['bce']) / 16,
        'mean_constant_bce': (expected + 15 * keys[1]['constant']['bce']) / 16,
        'correct_blocks': 31, 'constant_correct_blocks': 0, 'rows': 32,
        'mean_accuracy_difference': 1/64,
    })
    # Twelve +1/64 and four -1/64 differences, paired on each key.
    mean = .5 / 64
    radius = 2.131449545559323 * sqrt((12*(.5/64)**2 + 4*(1.5/64)**2) / 15) / 4
    assert held_out == pytest.approx({
        'mean_accuracy': 1 - .25/64, 'mean_constant_accuracy': 1 - .75/64,
        'mean_bce': keys[16]['model']['bce'],
        'mean_constant_bce': .75 * keys[16]['constant']['bce'] + .25 * keys[28]['constant']['bce'],
        'correct_blocks': 24, 'constant_correct_blocks': 8, 'rows': 32,
        'mean_accuracy_difference': mean, 'difference_ci_lo': mean - radius,
        'difference_ci_hi': mean + radius,
    })


@pytest.mark.parametrize('ids', [
    _IDS[:-1], _IDS + ('H17',), _IDS[:15] + (_IDS[16], _IDS[15]) + _IDS[17:],
    ('T02', 'T01') + _IDS[2:], _IDS[:-1] + ('H15',), _IDS[:-1] + ('unknown',),
], ids=['missing', 'extra', 'cross-group', 'reordered', 'duplicate', 'unknown'])
def test_rejects_bad_key_stream(panels: Panels, ids: tuple[str, ...]) -> None:
    train, logits, labels = panels
    with pytest.raises(ValueError):
        score.measure(train, logits, ((key, labels) for key in ids))


@pytest.mark.parametrize(('panel', 'change'), [
    ('train', 'dtype'), ('train', 'rows'), ('train', 'width'), ('train', 'binary'),
    ('test', 'dtype'), ('test', 'rows'), ('test', 'width'), ('test', 'binary'),
    ('logits', 'dtype'), ('logits', 'rows'), ('logits', 'width'), ('logits', 'rank'),
    ('logits', 'nan'), ('logits', 'inf'), ('logits', 'minus-inf'),
])
def test_rejects_invalid_panels(panels: Panels, panel: str, change: str) -> None:
    train, logits, labels = panels
    inputs: dict[str, NDArray[Any]] = {'train': train, 'logits': logits, 'test': labels}
    value = inputs[panel]
    if change == 'dtype':
        inputs[panel] = value.astype(np.float64)
    elif change == 'rows':
        inputs[panel] = value[:-1]
    elif change == 'width':
        inputs[panel] = value[:, :-1]
    elif change == 'rank':
        inputs[panel] = value.ravel()
    else:
        value[0, 0] = {'binary': 2, 'nan': np.nan, 'inf': np.inf, 'minus-inf': -np.inf}[change]
    with pytest.raises(ValueError):
        score.measure(cast(NDArray[np.uint8], inputs['train']),
                      cast(NDArray[np.float32], inputs['logits']),
                      ((key, cast(NDArray[np.uint8], inputs['test'])) for key in _IDS))


def test_bad_common_inputs_do_not_start_labels_and_finite_extremes_score(panels: Panels) -> None:
    train, logits, labels = panels

    def forbidden() -> Iterator[tuple[str, NDArray[np.uint8]]]:
        pytest.fail('invalid common inputs must be rejected before opening the key stream')
        yield 'T01', labels

    with pytest.raises(ValueError):
        score.measure(train, logits.ravel(), forbidden())
    with pytest.raises(ValueError):
        score.measure(train[:0], logits, forbidden())
    logits.fill(np.finfo(np.float32).max)
    result = score.measure(train, logits, ((key, labels) for key in _IDS))
    held_out = cast(dict[str, float], result['held_out'])
    assert held_out['mean_bce'] == pytest.approx(float(np.finfo(np.float32).max) * 61/64)
    assert held_out['difference_ci_lo'] == held_out['difference_ci_hi']
