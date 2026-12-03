"""Exercise only saved artificial per-key evidence and the public report files."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from cipher_lab_plugins.direct_block.present_r3_per_key.report import report_files

from cipher_lab.artifacts import RunStore, read_saved

_FIRST, _SECOND = 'r3-k01', 'r3-k02'
_SOURCE = {'run_id': 'r3-per-key-fixture', 'run_ref': 'data/r3-per-key-fixture/run.json',
           'run_sha256': 'a' * 64}
_RAW_KEY = '10' * 10
_RAW_SAMPLE = '<script>private sample</script>'
_PRIVATE_PATH = r'G:\private\sentinel.bin'
_SVG = {'svg': 'http://www.w3.org/2000/svg'}


@pytest.fixture
def saved() -> dict[str, Any]:
    first = {
        'model': dict(rows=2, correct_bits=81, total_bits=128, correct_blocks=1,
                      accuracy=81 / 128, block_accuracy=.5, bce=.74123456),
        'constant': dict(rows=2, correct_bits=69, total_bits=128, correct_blocks=0,
                         accuracy=69 / 128, block_accuracy=0., bce=.68123456),
    }
    second = {
        'model': dict(rows=4, correct_bits=226, total_bits=256, correct_blocks=3,
                      accuracy=226 / 256, block_accuracy=.75, bce=.66123456),
        'constant': dict(rows=4, correct_bits=135, total_bits=256, correct_blocks=1,
                         accuracy=135 / 256, block_accuracy=.25, bce=.70123456),
    }
    # Different from recomputed means/sums so rendering must use the saved record.
    mean = {
        'key_count': 2,
        'model': dict(rows=6, correct_bits=300, total_bits=384, correct_blocks=4,
                      accuracy=.773456, block_accuracy=.612345, bce=.71123456),
        'constant': dict(rows=6, correct_bits=200, total_bits=384, correct_blocks=1,
                         accuracy=.521234, block_accuracy=.123456, bce=.69123456),
    }
    return {**_SOURCE, 'status': 'SUCCEEDED', 'recipe': {'raw_key': _RAW_KEY},
            'payloads': {'raw_samples': [_RAW_SAMPLE], 'checkpoint': _PRIVATE_PATH},
            'summary': {
                'phase': 'COMPLETE', 'audit': {'raw_key': _RAW_KEY, 'labels': [_RAW_SAMPLE]},
                'arms': {
                    _FIRST: {'test_activated': True, 'train': [
                        {'epoch': 1, 'step': 5, 'train_bce': .71827364, 'sample': _RAW_SAMPLE},
                        {'epoch': 2, 'step': 10, 'train_bce': .61234567},
                    ]},
                    _SECOND: {'test_activated': True, 'train': [
                        {'epoch': 1, 'step': 5, 'train_bce': .68912345},
                    ]},
                },
                'test': {'keys': {_SECOND: second, _FIRST: {**first, 'raw_key': _RAW_KEY}},
                         'mean': mean},
            }}


def _plots(page: str) -> dict[str, ElementTree.Element]:
    plots = map(ElementTree.fromstring, re.findall(r'<svg\b.*?</svg>', page, re.DOTALL))
    return {plot.attrib['id']: plot for plot in plots}


def test_render_saved_metrics_curves_and_source_without_io(
    saved: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = deepcopy(saved)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail('I/O while rendering a saved record')

    with monkeypatch.context() as guard:
        guard.setattr('builtins.open', unexpected)
        guard.setattr(Path, 'open', unexpected)
        files = report_files(saved)
        assert files == report_files(saved)
    assert saved == original
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {'schema': 1, **_SOURCE}
    text, page = (files[name].decode() for name in ('report.md', 'index.html'))
    for doc in (text, page):
        for value in ('SUCCEEDED', 'COMPLETE', _FIRST, _SECOND, '两钥等权均值', 'TRAIN 常数',
                      '63.2812%', '75.0000%', '61.2345%', '77.3456%', '12.3456%', '52.1234%',
                      '81/128', '226/256', '300/384', '200/384', '4/6', '0.74123456',
                      '0.66123456', '0.71123456', '0.69123456',
                      '0.71827364', '0.61234567', '0.68912345', 'Jeffreys',
                      '524,288', '65,536', '100', _SOURCE['run_ref'], _SOURCE['run_sha256']):
            assert value in doc
    assert text.index('63.2812%') < text.index('75.0000%') < text.index('61.2345%')
    plots = _plots(page)
    assert set(plots) == {'method-flow', 'train-bce', 'accuracy-plot'}
    assert len(plots['train-bce'].findall('.//svg:circle/svg:title', _SVG)) == 3
    assert len(plots['accuracy-plot'].findall('.//svg:circle/svg:title', _SVG)) == 6
    assert all(private.encode() not in content for content in files.values()
               for private in (_RAW_KEY, _RAW_SAMPLE, _PRIVATE_PATH))


@pytest.mark.parametrize('keep_mean', [False, True])
def test_partial_run_keeps_first_scored_key(saved: dict[str, Any], keep_mean: bool) -> None:
    saved['status'] = 'FAILED'
    summary = saved['summary']
    summary.update(phase='TEST_SCORE', reason='TEST_SCORE_FAILED')
    summary['test']['keys'].pop(_SECOND)
    if not keep_mean:
        summary['test'].pop('mean')
    files = report_files(saved)
    for name in ('report.md', 'index.html'):
        doc = files[name].decode()
        for value in ('FAILED', '63.2812%', '0.68912345'):
            assert value in doc
        for value in ('0.66123456', '61.2345%', '77.3456%', '两钥等权均值'):
            assert value not in doc
    chart = _plots(files['index.html'].decode())['accuracy-plot']
    assert len(chart.findall('.//svg:circle/svg:title', _SVG)) == 2


@pytest.mark.parametrize('reason', ['WRITE_FAILED', 'OUTPUT_LIMIT'])
def test_compact_failure_uses_only_matching_scored_activation(
    saved: dict[str, Any], reason: str,
) -> None:
    test = saved['summary']['test']
    test['activated'] = {_FIRST: True}
    saved.update(status='FAILED', summary={'reason': reason, 'test': test})
    files = report_files(saved)
    for name in ('report.md', 'index.html'):
        doc = files[name].decode()
        assert '63.2812%' in doc
        assert _SECOND not in doc and '两钥等权均值' not in doc
    chart = _plots(files['index.html'].decode())['accuracy-plot']
    assert len(chart.findall('.//svg:circle/svg:title', _SVG)) == 2


@pytest.mark.parametrize(('activation', 'complete_score'), [
    (None, True),
    (True, True),
    ({_FIRST: False}, True),
    ({_FIRST: 1}, True),
    ({_FIRST: 'True'}, True),
    ({_SECOND: True}, True),
    ({_FIRST: True}, False),
])
def test_compact_failure_requires_activation_and_complete_score(
    saved: dict[str, Any], activation: object, complete_score: bool,
) -> None:
    test = saved['summary']['test']
    test['keys'].pop(_SECOND)
    if not complete_score:
        test['keys'][_FIRST]['constant'].pop('bce')
    if activation is not None:
        test['activated'] = activation
    saved.update(status='FAILED', summary={'reason': 'WRITE_FAILED', 'test': test})
    files = report_files(saved)
    assert '63.2812%' not in files['report.md'].decode()
    assert 'accuracy-plot' not in files['index.html'].decode()


@pytest.mark.parametrize(('status', 'fields'), [
    ('FAILED', {'phase': 'TEST_SCORE'}),
    ('FAILED', {'arms': {}}),
    ('FAILED', {'arms': None}),
    ('FAILED', {'reason': 'TEST_SCORE_FAILED'}),
    ('RUNNING', {}),
    ('STOPPED', {}),
    ('SUCCEEDED', {'phase': 'COMPLETE'}),
])
def test_scored_activation_cannot_replace_arms_outside_compact_write_failure(
    saved: dict[str, Any], status: str, fields: dict[str, object],
) -> None:
    test = saved['summary']['test']
    test['activated'] = {_FIRST: True, _SECOND: True}
    saved.update(status=status, summary={'reason': 'WRITE_FAILED', 'test': test, **fields})
    files = report_files(saved)
    assert '63.2812%' not in files['report.md'].decode()
    assert 'accuracy-plot' not in files['index.html'].decode()


@pytest.mark.parametrize('activation', [None, False, 1, 'True'])
def test_each_arm_requires_its_own_literal_true_activation(
    saved: dict[str, Any], activation: object,
) -> None:
    saved['summary']['test']['activated'] = {_FIRST: True}
    if activation is None:
        saved['summary']['arms'][_FIRST].pop('test_activated')
    else:
        saved['summary']['arms'][_FIRST]['test_activated'] = activation
    for name, data in report_files(saved).items():
        if name != 'source.json':
            doc = data.decode()
            assert '63.2812%' not in doc and '77.3456%' not in doc
            assert '0.66123456' in doc and '0.71827364' in doc


@pytest.mark.parametrize('invalid', ['status', 'phase', 'missing-slot', 'extra-slot',
                                   'incomplete-score', 'bad-mean', 'missing-mean'])
def test_group_mean_requires_complete_state_and_exact_full_scores(
    saved: dict[str, Any], invalid: str,
) -> None:
    summary = saved['summary']
    test = summary['test']
    if invalid == 'status':
        saved['status'] = 'STOPPED'
    elif invalid == 'phase':
        summary['phase'] = 'TEST_SCORE'
    elif invalid == 'missing-slot':
        test['keys'].pop(_SECOND)
    elif invalid == 'extra-slot':
        test['keys'][_RAW_KEY] = test['keys'][_SECOND]
    elif invalid == 'incomplete-score':
        test['keys'][_SECOND]['constant'].pop('bce')
    elif invalid == 'bad-mean':
        test['mean']['key_count'] = True
    else:
        test.pop('mean')
    files = report_files(saved)
    for name in ('report.md', 'index.html'):
        doc = files[name].decode()
        assert '63.2812%' in doc
        assert '77.3456%' not in doc and '两钥等权均值' not in doc and _RAW_KEY not in doc
        if invalid == 'incomplete-score':
            assert '0.66123456' not in doc


def test_original_terminal_owner_accepts_standard_artifacts(tmp_path: Path) -> None:
    run_id = 'r3-per-key-terminal-fixture'
    store = RunStore.claim(tmp_path, run_id, output_bytes=1_000_000)
    store.finalize({'status': 'FAILED', 'summary': {'phase': 'BEST_RELOAD'}})
    snapshot = read_saved(tmp_path, run_id)
    files = report_files(snapshot)
    store.write_report_files(files)
    assert 'accuracy-plot' not in files['index.html'].decode()
    assert 'train-bce' not in files['index.html'].decode()
    assert read_saved(tmp_path, run_id) == snapshot
    for name, data in files.items():
        assert (tmp_path / 'result' / run_id / name).read_bytes() == data
    with pytest.raises(ValueError, match='provenance'):
        report_files({**snapshot, 'run_ref': _PRIVATE_PATH})
