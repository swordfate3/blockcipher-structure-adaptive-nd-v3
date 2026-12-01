from __future__ import annotations

import json
from math import log, sqrt
from typing import Any, cast
from xml.etree import ElementTree

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.routed_lstm import report, score
from numpy.typing import NDArray

Labels = NDArray[np.uint8]
Logits = dict[str, NDArray[np.float32]]
ARM_KEYS = {
    'rows', 'total_bits', 'correct_bits', 'accuracy', 'correct_blocks',
    'block_accuracy', 'bce', 'per_bit_correct', 'groups',
}


def _panel(width: int) -> tuple[Labels, Logits, Labels]:
    train = np.zeros((2, width), dtype=np.uint8)
    train[0, 1] = 1  # A majority tie predicts zero.
    train[:, 2] = 1
    target = np.zeros((200, width), dtype=np.uint8)
    target[:, 2] = 1
    target[::2, 0] = 1
    routed = np.where(target == 1, 2., -2.).astype(np.float32)
    baseline = routed.copy()
    baseline[:, 0] *= -1  # Exactly one bit wrong on every block.
    scrambled = routed.copy()
    scrambled[::2, -1] = -0.  # Logit ties predict one, even for negative zero.
    return train, {'baseline': baseline, 'routed': routed, 'scrambled': scrambled}, target


@pytest.mark.parametrize(('cipher', 'width', 'groups', 'first', 'second'), [
    ('present', 64, {'group0': 16, 'other48': 48, 'mod1': 16, 'mod2': 16, 'mod3': 16},
     'group0', 'other48'),
    ('simon', 32, {'high': 16, 'low': 16}, 'high', 'low'),
])
def test_measure_schema_counts_and_paired(
    cipher: str, width: int, groups: dict[str, int], first: str, second: str,
) -> None:
    train, logits, target = _panel(width)
    result = cast(dict[str, Any], score.measure(cipher, train, logits, target))
    assert set(result) == {'baseline', 'routed', 'scrambled', 'constant', 'paired'}
    json.dumps(result, allow_nan=False)
    n = len(target)
    for arm in ('baseline', 'routed', 'scrambled', 'constant'):
        metrics = result[arm]
        assert set(metrics) == ARM_KEYS
        assert metrics['rows'] == n and metrics['total_bits'] == n * width
        assert set(metrics['groups']) == set(groups)
        for group, bits in groups.items():
            entry = metrics['groups'][group]
            assert set(entry) == {'correct_bits', 'total_bits', 'accuracy'}
            assert entry['total_bits'] == n * bits
            assert entry['accuracy'] == entry['correct_bits'] / (n * bits)
    assert result['baseline']['per_bit_correct'] == [0] + [n] * (width - 1)
    assert result['baseline']['correct_bits'] == n * (width - 1)
    assert result['baseline']['correct_blocks'] == result['baseline']['block_accuracy'] == 0
    assert result['routed']['correct_blocks'] == n and result['routed']['block_accuracy'] == 1
    assert result['scrambled']['correct_blocks'] == n // 2
    assert result['constant']['per_bit_correct'] == [n // 2] + [n] * (width - 1)
    if cipher == 'present':
        assert result['scrambled']['groups']['mod3']['correct_bits'] == n * 16 - n // 2
        assert result['scrambled']['groups']['mod1']['accuracy'] == 1
        assert result['scrambled']['groups']['mod2']['accuracy'] == 1

    paired = result['paired']
    radius = sqrt(2 * log(480) / n)
    assert paired['rows'] == n and paired['radius'] == pytest.approx(radius)
    assert set(paired) == {'rows', 'radius', 'routed-baseline', 'routed-scrambled'}
    for other, expected in [
        ('baseline', {'overall': 1 / width, first: 1 / groups[first], second: 0.}),
        ('scrambled', {'overall': .5 / width, first: 0., second: .5 / groups[second]}),
    ]:
        contrast = paired[f'routed-{other}']
        assert set(contrast) == {'overall', first, second, 'bce_difference'}
        for group, difference in expected.items():
            assert contrast[group] == pytest.approx(dict(
                difference=difference, ci_lo=difference - radius, ci_hi=difference + radius,
            ))
        assert contrast['bce_difference'] == result['routed']['bce'] - result[other]['bce']
    assert result['routed']['bce'] == pytest.approx(np.logaddexp(0., -2.))
    assert result['baseline']['bce'] == pytest.approx(result['routed']['bce'] + 2 / width)
    constant_loss = (-.5 * log(1 / 6) - .5 * log(5 / 6) - log(.5)
                     - (width - 2) * log(5 / 6)) / width
    assert result['constant']['bce'] == pytest.approx(constant_loss)


def test_extreme_logits_clipped_intervals_and_sign() -> None:
    labels = np.ones((1, 32), dtype=np.uint8)
    large = np.full(labels.shape, np.finfo(np.float32).max, dtype=np.float32)
    zero = np.zeros_like(large)
    for sign in (1, -1):
        value = cast(dict[str, Any], score.measure(
            'simon', labels, {'routed': sign * large, 'baseline': -sign * large,
                              'scrambled': zero}, labels,
        ))
        losses = [value['baseline']['bce'], value['routed']['bce']]
        assert sorted(losses) == [0., float(large[0, 0])]
        assert value['scrambled']['bce'] == pytest.approx(log(2))
        assert value['paired']['routed-baseline']['overall'] == {
            'difference': sign, 'ci_lo': -1., 'ci_hi': 1.,
        }


def test_reject_invalid_panels() -> None:
    train, logits, target = _panel(64)
    bad = target.copy()
    bad[0, 0] = 2
    invalid = (('other', train, logits, target), ('simon', train, logits, target),
               ('present', train[:0], logits, target), ('present', train, logits, bad),
               ('present', train.astype(bool), logits, target),
               ('present', train, {'baseline': logits['baseline']}, target),
               ('present', train, {**logits, 'routed': logits['routed'].astype('f8')}, target),
               ('present', train, {**logits, 'routed': logits['routed'][:-1]}, target),
               ('present', train, {**logits, 'routed': logits['routed'] * np.nan}, target))
    for args in invalid:
        with pytest.raises(ValueError):
            score.measure(*args)


def _saved(status: str, cells: dict[str, object]) -> dict[str, object]:
    return dict(run_id='fixture', run_ref='data/fixture/run.json', run_sha256='1' * 64,
                status=status, summary={'cells': cells, 'reason': '<fixture>'})


def _cell(cipher: str, width: int) -> dict[str, object]:
    return {'arms': {}, 'test': score.measure(cipher, *_panel(width))}


def test_report_full_and_saved_prefix() -> None:
    present, simon = _cell('present', 64), _cell('simon', 32)
    files = report.report_files(_saved('SUCCEEDED', {'present': present, 'simon': simon}))
    assert set(files) == {'report.md', 'index.html', 'source.json', 'method.svg', 'results.svg'}
    assert json.loads(files['source.json']) == {
        'schema': 1, 'run_id': 'fixture', 'run_ref': 'data/fixture/run.json',
        'run_sha256': '1' * 64,
    }
    for name in ('method.svg', 'results.svg'):
        assert ElementTree.fromstring(files[name]).tag == '{http://www.w3.org/2000/svg}svg'
        assert b'data/fixture/run.json' in files[name]
        assert files[name] in files['index.html']
    markdown = files['report.md'].decode()
    assert '未测' not in markdown
    assert '同时 95%' in markdown
    assert '整块' in markdown and 'BCE' in markdown
    assert '0/200' in markdown and '+1.5625' in markdown and '+3.1250' in markdown
    assert '正确接线 − 普通 LSTM' in markdown and '正确接线 − 打乱接线' in markdown

    partial = report.report_files(_saved('FAILED', {'present': present, 'simon': {'arms': {}}}))
    markdown = partial['report.md'].decode()
    assert 'FAILED' in markdown and '<fixture>' not in partial['index.html'].decode()
    assert 'SIMON32/64 四轮 · TEST 未测' in markdown
    assert '+1.5625' in markdown and '+3.1250' not in markdown
    assert 'SIMON32/64 四轮 · TEST 未测' in partial['results.svg'].decode()

    empty = report.report_files(_saved('FAILED', {}))
    assert empty['results.svg'].decode().count('未测') == 2
    assert '+1.5625' not in empty['report.md'].decode()
