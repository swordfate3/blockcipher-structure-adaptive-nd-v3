"""Render complete and partial saved R6 evidence with no scientific I/O."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any, NoReturn
from xml.etree import ElementTree

import pytest
from cipher_lab_plugins.direct_block.present_r6_transfer import report

_NS = {'s': 'http://www.w3.org/2000/svg'}
_WARM, _COLD = 'r6-warm', 'r6-cold'


@pytest.fixture
def saved() -> dict[str, Any]:
    row = {'rows': 10, 'correct_bits': 320, 'total_bits': 640, 'accuracy': .5,
           'ci_lo': .486789123456789, 'ci_hi': .513210876543211,
           'bce': .69, 'correct_blocks': 4, 'block_accuracy': .4,
           'per_bit_correct': list(range(1, 9)) * 8,
           'groups': {group: {'correct_bits': hits, 'total_bits': 160, 'accuracy': hits / 160}
                      for group, hits in zip(('group0', 'mod1', 'mod2', 'mod3'), (61, 62, 63, 64),
                                             strict=True)}}

    def arm(seed: float) -> dict[str, object]:
        return {'fit_completed': True, 'best_reloaded': True, 'test_activated': True,
                'epochs_completed': 3, 'init_seed': 73, 'selected': {'sha256': 'f' * 64},
                'train': [{'epoch': 1, 'step': 2, 'train_bce': .69},
                          {'epoch': 3, 'step': 6, 'train_bce': seed}]}

    return {
        'run_id': 'fixture', 'run_ref': 'data/fixture/run.json', 'run_sha256': 'a' * 64,
        'status': 'SUCCEEDED',
        'counts': {'attempted_forward_rows': 99, 'completed_forward_rows': 98},
        'summary': {
            'method': 'direct-block-present80-r6-transfer-v1', 'phase': 'COMPLETE',
            'public_kat': 'PASSED', 'test_admitted': True, 'key_id': 'K01',
            'work': {'attempted_fits': 2, 'completed_fits': 2},
            'arms': {_WARM: arm(.42), _COLD: arm(.51)},
            'warm_source': {'slot': 'r5-warm', 'verified': True, 'sha256': 'b' * 64},
            'panel_identities': {'6': {
                'test_rows': 10, 'test_plaintext_sha256': 'c' * 64,
                'test_label_sha256': 'd' * 64, 'test_panel_sha256': 'e' * 64,
            }},
            'test': {'6': {
                _WARM: row, _COLD: dict(row), 'constant': {
                    **row, 'train_rows': 16, 'train_ones': [3] * 64,
                    'majority': [0] * 64, 'jeffreys_frequency': [.20588235] * 64,
                },
                'paired': {'warm-cold': {'overall': {'difference': 0., 'ci_lo': -.07, 'ci_hi': .07},
                                         'bce_difference': -.001}},
                'boundary': {'decision': 'PREDICTABLE', 'test_rows': 10, 'alpha': .05,
                             'ci_family': 4, 'absolute_radius': .01321, 'paired_radius': .02642,
                             'equiv_low': .49, 'equiv_high': .51, 'max_bce_gain': .005,
                             'bce_gain_point_estimates': {_WARM: .003, _COLD: .002},
                             'interval_in_band': dict.fromkeys((_WARM, _COLD, 'constant'), False),
                             'predictable_by_slot': {_WARM: True, _COLD: False},
                             'bce_gain_within_limit': {_WARM: True, _COLD: True}},
            }},
        },
    }


def _figures(page: str) -> dict[str, ElementTree.Element]:
    return {chart.attrib['id']: chart for chart in map(
        ElementTree.fromstring, re.findall(r'<svg\b.*?</svg>', page, re.DOTALL),
    )}


def test_saved_only_outputs_show_intervals_counts_and_provenance(
    saved: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail('render only the supplied snapshot')

    snapshot = deepcopy(saved)
    with monkeypatch.context() as guard:
        guard.setattr('builtins.open', forbidden)
        guard.setattr('io.open', forbidden)
        files = report.report_files(saved)
    assert saved == snapshot
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    md, html = (files[name].decode() for name in ('report.md', 'index.html'))
    for text in (md, html):
        # Rendering a deliberately inconsistent fixture must preserve the saved verdict.
        for value in ('PREDICTABLE', 'K01', 'R6 TEST', '95%', 'Hoeffding', '49%', '51%',
                      'BCE 改善（点估计）', 'BCE 差（点估计）', '0.003', '.005',
                      '[0.486789123456789, 0.513210876543211]', '[-0.07, 0.07]',
                      '4/10', '61/160', '64/160', *(ch * 64 for ch in 'abcdef')):
            assert value in text
    assert '| 前向行 | 99 | 98 |' in md
    assert '| 拟合 | 2 | 2 |' in md
    assert 'MSB0 逐位命中计数' in html and '<th scope="row">63</th>' in html
    assert '8/10' in html and '3/16' in html
    figures = _figures(html)
    assert set(figures) == {'method-flow', 'train-curves', 'r6-results'}
    accuracy = figures['r6-results']
    assert accuracy.find('.//s:rect[@id="near-random-band"]', _NS) is not None
    intervals = accuracy.findall('.//s:line[@data-arm]', _NS)
    assert [segment.attrib['data-arm'] for segment in intervals] == [_WARM, _COLD, 'constant']
    assert all(float(segment.attrib['x1']) < float(segment.attrib['x2']) for segment in intervals)
    circles = figures['train-curves'].findall('.//s:circle[@data-arm]', _NS)
    assert [circle.attrib['data-arm'] for circle in circles] == [_WARM, _WARM, _COLD, _COLD]
    assert 'epoch 3 · BCE 0.42' in html
    assert 'epoch 2' not in html


def test_stopped_before_scoring_ignores_noncanonical_test_keys(saved: dict[str, Any]) -> None:
    saved['status'] = 'STOPPED'
    summary = saved['summary']
    summary.update(phase='TEST_LABELS', reason='WALL_LIMIT', active_slot=_WARM,
                   active_panel={'rounds': 6, 'split': 'test'}, test_admitted=True)
    summary['test'] = {'4': summary['test']['6'], 'r6': summary['test']['6']}
    summary['arms'] = {_WARM: {'train_status': 'INTERRUPTED', 'best_reloaded': False,
                              'train': [{'epoch': 1, 'train_bce': .69}]}}
    summary.pop('panel_identities')
    summary.pop('warm_source')
    saved['recipe'] = {'warm_source': {'sha256': '2' * 64}}
    files = report.report_files(saved)
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for value in ('STOPPED', 'TEST_LABELS', 'WALL_LIMIT', 'INTERRUPTED', '准入 是',
                      'R6 TEST 未提交', 'R5 源权重（配方）', '2' * 64):
            assert value in text
        for value in ('PREDICTABLE', 'INCONCLUSIVE', '320/640', 'near-random-band', 'epoch 2'):
            assert value not in text
    assert set(_figures(files['index.html'].decode())) == {'method-flow', 'train-curves'}
    assert '| r6-cold | — | — |' in files['report.md'].decode()


def test_partial_nested_scores_preserve_missing_evidence(saved: dict[str, Any]) -> None:
    saved['status'] = 'FAILED'
    test = saved['summary']['test']['6']
    test.pop('paired')
    test.pop('boundary')
    test.pop(_COLD)
    test.pop('constant')
    test[_WARM].pop('ci_lo')
    html = report.report_files(saved)['index.html'].decode()
    assert '320/640' in html and 'FAILED' in html
    assert '未保存边界判定' in html
    assert 'near-random-band' not in html
    assert 'PREDICTABLE' not in html and 'INCONCLUSIVE' not in html
    chart = _figures(html)['r6-results']
    assert chart.findall('.//s:line[@data-arm]', _NS) == []
    assert chart.find('.//s:circle[@data-arm="r6-warm"]', _NS) is not None


def test_cli_report_adapter_renders_serialized_scorer_output(saved: dict[str, Any]) -> None:
    import numpy as np
    from cipher_lab_plugins.direct_block.present_r6_transfer import cli, score

    labels = np.zeros((2, 64), dtype=np.uint8)
    warm = np.zeros_like(labels, dtype=np.float32)
    saved['summary']['test']['6'] = score.measure(labels, {_WARM: warm, _COLD: warm - 1}, labels)
    saved['source'] = cli.source_identity()
    files = cli._report(json.loads(json.dumps(saved, allow_nan=False)))
    md = files['report.md'].decode()
    assert 'INCONCLUSIVE' in md
    assert '[0.0, 1.0]' in md and '[-1.0, 1.0]' in md
    assert '| r6-warm | 0.0000% | 0/128 |' in md
    assert '| r6-cold | 100.0000% | 128/128 |' in md
