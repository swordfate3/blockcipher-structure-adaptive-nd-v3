from __future__ import annotations

import json
from xml.etree import ElementTree

import pytest
from cipher_lab_plugins.direct_block.present_r3_group_diagnostic.report import report_files

_RUN_ID = 'innovation2-present80-r3-group-diagnostic-20261202-s73'
_SLOT = 'k01-s73'
_NS = {'svg': 'http://www.w3.org/2000/svg'}


def _group(bce: float) -> dict[str, object]:
    return {'bce': bce, 'accuracy': .625, 'correct_bits': 30, 'bits': 48}


def _epoch(epoch: int, *bces: float) -> dict[str, object]:
    return {'epoch': epoch, 'rows': 3, 'groups': [_group(bce) for bce in bces]}


def _test_score(bce: float, *, constant: bool = False) -> dict[str, object]:
    groups = ('group0', 'mod1', 'mod2', 'mod3')
    hits = (24, 24, 24, 24) if constant else (41, 39, 34, 30)
    return {'rows': 3, 'total_bits': 192, 'correct_bits': sum(hits), 'bce': bce,
            'accuracy': sum(hits) / 192, 'correct_blocks': int(not constant),
            'block_accuracy': 0.0 if constant else 1 / 3,
            'groups': {name: {'total_bits': 48, 'correct_bits': hit, 'accuracy': hit / 48}
                       for name, hit in zip(groups, hits, strict=True)}}


def _saved(summary: dict[str, object], *, status: str = 'SUCCEEDED') -> dict[str, object]:
    return {'run_id': _RUN_ID, 'run_ref': f'data/{_RUN_ID}/run.json', 'run_sha256': 'a' * 64,
            'status': status, 'summary': summary,
            'counts': {'attempted_forward_rows': 12345, 'completed_forward_rows': 12344,
                       'attempted_null_words': 0, 'completed_null_words': 0,
                       'attempted_optimizer_updates': 37, 'completed_optimizer_updates': 36,
                       'attempted_real_blocks': 257, 'completed_real_blocks': 256}}


def _svg(html: str, name: str) -> ElementTree.Element:
    for chunk in html.split('<svg ')[1:]:
        if f'id="{name}"' in chunk.split('>', 1)[0]:
            return ElementTree.fromstring(f'<svg {chunk.split("</svg>", 1)[0]}</svg>')
    raise AssertionError(f'missing SVG {name}')


def test_saved_evidence_and_four_group_plots() -> None:
    arm = {'key_id': 'K01', 'init_seed': 73, 'key_verification': 'PASSED',
           'best_reloaded': True, 'epochs_completed': 26, 'wiring_sha': 'b' * 64,
           'train_label_sha256': 'c' * 64, 'test_label_sha256': 'd' * 64,
           'selected': {'ref': f'model/{_SLOT}.pt', 'sha256': 'e' * 64, 'epoch': 26},
           'train': [{'epoch': 20, 'train_bce': .67713}, {'epoch': 26, 'train_bce': .62111}],
           'group_train': [_epoch(20, .65, .64999, .64, .65), _epoch(23, .60, .64, .68, .65),
                           _epoch(24, .59, .60, .64, .65), _epoch(26, .55, .57, .62, .64)]}
    saved = _saved({'arms': {_SLOT: arm}, 'phase': 'COMPLETE', 'public_kat': 'PASSED',
                    'preflight': {'status': 'PASSED', 'state_equal': True},
                    'panel': {'sha256': 'f' * 64},
                    'test': {'model': _test_score(.48123), 'constant': _test_score(.69321,
                                                                                 constant=True)}})
    before = json.dumps(saved)
    files = report_files(saved)
    assert json.dumps(saved) == before
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert all(type(value) is bytes for value in files.values())
    assert json.loads(files['source.json']) == {
        'schema': 1, 'run_id': _RUN_ID, 'run_ref': saved['run_ref'], 'run_sha256': 'a' * 64,
    }
    md, html = (files[name].decode() for name in ('report.md', 'index.html'))
    for document in (md, html):
        for value in (_SLOT, 'COMPLETE', 'PASSED', f'model/{_SLOT}.pt', '12,345', '12,344',
                      '0.67713', '0.62111', '0.48123', '0.69321', '144/192', '30/48',
                      '全轮', '时间先后', '未达标', '第 20 至 60 轮'):
            assert value in document
        for marker in 'bcdef':
            assert marker * 64 in document
    assert '| 余 0 | 23 | 0 |' in md
    assert '| 余 1 | 23 | 0 |' in md
    assert '| 余 2 | 未达标 | — |' in md
    assert '| 余 3 | 未达标 | — |' in md
    assert '12,345 | 12,344' in md
    assert '| 空标签 | 0 | 0 |' in md
    assert _svg(html, 'method-flow').find('svg:desc', _NS) is not None
    for name in ('group-bce', 'group-accuracy'):
        plot = _svg(html, name)
        for group in range(4):
            series = plot.find(f"svg:g[@data-group='{group}']", _NS)
            assert series is not None
            assert len(series.findall('svg:circle', _NS)) == 4
            lines = series.findall('svg:polyline', _NS)
            assert len(lines) == 1
            assert len(lines[0].attrib['points'].split()) == 2  # only epochs 23 and 24 join
    assert _svg(html, 'group-bce').find("svg:line[@id='bce-threshold']", _NS) is not None


def test_partial_points_and_unrecorded_test() -> None:
    arm = {'best_reloaded': False,
           'train': [{'epoch': 5, 'train_bce': .73117}, {'epoch': 3, 'train_bce': float('inf')}],
           'group_train': [_epoch(6, .59), _epoch(5, .65),
                           {'epoch': 4, 'rows': 3, 'groups': [None, _group(.61)]},
                           {'epoch': 7, 'rows': 3, 'groups': [{'accuracy': .71}]},
                           {'epoch': 8, 'rows': 3, 'groups': [{'bce': .60, 'accuracy': True}]},
                           {'epoch': True, 'rows': True, 'groups': [_group(.22)]}]}
    files = report_files(_saved({'arms': {_SLOT: arm}, 'reason': 'DEADLINE'}, status='STOPPED'))
    md, html = (files[name].decode() for name in ('report.md', 'index.html'))
    assert 'TEST 未记录' in md and 'DEADLINE' in html
    assert '0.73117' in md and '0.22' not in md
    assert '| 余 0 | 未达标 | — |' in md  # equality and a missing BCE both break streaks
    assert '| 末轮权重严格回读 | 否 |' in md
    for name in ('group-bce', 'group-accuracy'):
        plot = _svg(html, name)
        series = plot.find("svg:g[@data-group='0']", _NS)
        assert series is not None and len(series.findall('svg:circle', _NS)) == 3
        titles = [title.text for title in series.findall('svg:circle/svg:title', _NS)]
        assert any('5' in title for title in titles if title is not None)


def test_empty_run_and_untrusted_public_values() -> None:
    unsafe = '<script>alert(1)</script>|\n[伪造](https://invalid.example)'
    saved = _saved({'phase': unsafe, 'panel': {'sha256': unsafe}, 'device': {'name': unsafe},
                    'arms': {unsafe: {'key_id': unsafe}}}, status='FAILED')
    files = report_files(saved)
    for name in ('report.md', 'index.html'):
        doc = files[name].decode()
        assert 'FAILED' in doc and 'TEST 未记录' in doc
        assert '分组曲线未记录' in doc
        assert 'alert(1)' not in doc and 'invalid.example' not in doc
    for bad in ({'run_id': unsafe}, {'run_ref': '../../run.json'}, {'run_sha256': unsafe}):
        with pytest.raises(ValueError):
            report_files({**saved, **bad})
