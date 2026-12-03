"""PRESENT R4/R5 scoring and public reporting with artificial panels only."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from copy import deepcopy
from math import log, sqrt
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present_r45_transfer import report, score

from cipher_lab.artifacts import RunStore, read_saved

_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')
_NS = {'s': 'http://www.w3.org/2000/svg'}


def _panels() -> tuple[Labels, Floats, Floats, Labels]:
    train = np.tile(np.array([[0, 1, 1, 0], [0, 1, 0, 0]], dtype=np.uint8), (1, 16))
    test = np.tile(np.array([[0, 1, 1, 0], [1, 1, 0, 0]], dtype=np.uint8), (1, 16))
    warm = np.tile(np.array([[-2, 0, 2, -2], [0, 2, -2, -2]], dtype=np.float32), (1, 16))
    cold = np.tile(np.array([[0, 2, -2, -2], [0, -2, -2, -2]], dtype=np.float32), (1, 16))
    for array in (train, warm, cold, test):
        array.setflags(write=False)
    return train, warm, cold, test


@pytest.mark.parametrize('depth', [4, 5])
def test_exact_counts_bce_and_train_constant(depth: int) -> None:
    train, warm, cold, test = _panels()
    slots = f'r{depth}-warm', f'r{depth}-cold'
    result = cast(dict[str, Any], score.measure(train, dict(zip(slots, (warm, cold), strict=True)),
                                                test))
    assert set(result) == {*slots, 'constant', 'paired'}
    w, c, baseline = result[slots[0]], result[slots[1]], result['constant']
    assert (w['correct_bits'], c['correct_bits'], baseline['correct_bits']) == (128, 80, 96)
    assert all(r['total_bits'] == 128 and r['rows'] == 2 for r in (w, c, baseline))
    assert (w['correct_blocks'], c['correct_blocks'], baseline['correct_blocks']) == (2, 0, 0)
    assert c['per_bit_correct'] == [1, 1, 1, 2] * 16
    assert baseline['per_bit_correct'] == [1, 2, 1, 2] * 16
    assert tuple(c['groups']) == _GROUPS
    assert [c['groups'][group]['correct_bits'] for group in _GROUPS] == [16, 16, 16, 32]
    assert all(g['total_bits'] == 32 for g in c['groups'].values())
    assert baseline['train_rows'] == 2
    assert baseline['train_ones'] == [0, 2, 1, 0] * 16
    assert baseline['majority'] == [0, 1, 0, 0] * 16
    assert baseline['jeffreys_frequency'] == pytest.approx([1 / 6, 5 / 6, 1 / 2, 1 / 6] * 16)
    good_loss, bad_loss = log(1 + np.exp(-2)), log(1 + np.exp(2))
    assert w['bce'] == pytest.approx((6 * good_loss + 2 * log(2)) / 8)
    assert c['bce'] == pytest.approx((4 * good_loss + 2 * bad_loss + 2 * log(2)) / 8)
    assert baseline['bce'] == pytest.approx(-(5 * log(5 / 6) + log(1 / 6) + 2 * log(.5)) / 8)
    assert result['paired']['warm-cold']['bce_difference'] == pytest.approx(w['bce'] - c['bce'])


def test_two_contrasts_use_simultaneous_plaintext_bounds() -> None:
    train, warm, cold, test = _panels()
    for depth in (4, 5):
        result = cast(dict[str, Any], score.measure(train, {
            f'r{depth}-cold': np.tile(cold, (256, 1)),
            f'r{depth}-warm': np.tile(warm, (256, 1)),
        }, np.tile(test, (256, 1))))
        radius = sqrt(2 * log(80) / 512)
        assert result['paired']['warm-cold']['overall'] == pytest.approx({
            'difference': .375, 'ci_lo': .375 - radius, 'ci_hi': .375 + radius,
        })
    for w, c in ((warm, cold), (warm, warm)):
        result = cast(dict[str, Any], score.measure(train, {'r4-warm': w, 'r4-cold': c}, test))
        bounds = result['paired']['warm-cold']['overall']
        assert (bounds['ci_lo'], bounds['ci_hi']) == (-1., 1.)
        if w is c:
            assert bounds['difference'] == 0.


@pytest.mark.parametrize('slots', [(), ('r4-warm',), ('r4-warm', 'r5-cold'), ('warm', 'cold'),
                                   ('r3-warm', 'r3-cold'),
                                   ('r4-warm', 'r4-cold', 'r5-warm', 'r5-cold')])
def test_reject_slots_other_than_one_round_pair(slots: tuple[str, ...]) -> None:
    train, warm, _, test = _panels()
    with pytest.raises(ValueError):
        score.measure(train, dict.fromkeys(slots, warm), test)


@pytest.mark.parametrize('defect', ['empty_train', 'non_binary', 'dtype', 'nan', 'rows', 'width'])
def test_reject_invalid_panels(defect: str) -> None:
    train, warm, cold, test = _panels()
    if defect == 'empty_train':
        train = train[:0]
    elif defect == 'non_binary':
        test = test.copy()
        test[0, 0] = 2
    elif defect == 'dtype':
        warm = warm.astype(np.float64)
    elif defect == 'nan':
        warm = warm.copy()
        warm[0, 0] = np.nan
    elif defect == 'rows':
        warm = warm[:1]
    else:
        train = train[:, :63]
    with pytest.raises(ValueError):
        score.measure(train, {'r5-warm': warm, 'r5-cold': cold}, test)


@pytest.fixture
def saved() -> dict[str, Any]:
    train, warm, cold, test = _panels()
    slots = ('r4-warm', 'r4-cold', 'r5-warm', 'r5-cold')
    return {
        'run_id': 'fixture', 'run_ref': 'data/fixture/run.json', 'run_sha256': 'a' * 64,
        'status': 'SUCCEEDED',
        'counts': {'attempted_forward_rows': 91, 'completed_forward_rows': 90},
        'summary': {
            'phase': 'COMPLETE', 'public_kat': 'PASSED', 'key_id': 'K01',
            'work': {'attempted_fits': 4, 'completed_fits': 4},
            'test': {
                '4': score.measure(train, {'r4-warm': warm, 'r4-cold': cold}, test),
                '5': score.measure(train, {'r5-warm': cold, 'r5-cold': cold}, test),
            },
            'arms': {
                slot: {'epochs_completed': 3, 'best_reloaded': True, 'fit_completed': True,
                       'prepared_counts': {'attempted_optimizer_updates': 7 + i,
                                           'completed_optimizer_updates': 6 + i,
                                           'completed_forward_rows': 18 + i},
                       'train': [{'epoch': 1, 'step': 2, 'train_bce': .7},
                                 {'epoch': 3, 'step': 6, 'train_bce': .21 + .01 * i}]}
                for i, slot in enumerate(slots)
            },
        },
    }


def _charts(files: Mapping[str, bytes]) -> dict[str, ElementTree.Element]:
    raw = re.findall(r'<svg\b.*?</svg>', files['index.html'].decode(), re.DOTALL)
    return {chart.attrib['id']: chart for chart in map(ElementTree.fromstring, raw)}


def test_saved_only_report_with_counts_and_visuals(
    saved: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    stats = saved['summary']['test']['4']['paired']['warm-cold']['overall']
    stats.update(ci_lo=.012345678901234567, ci_hi=.8012345678901234)
    snapshot = deepcopy(saved)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('report must only read the saved mapping')

    with monkeypatch.context() as guard:
        guard.setattr(Path, 'open', forbidden)
        guard.setattr('builtins.open', forbidden)
        guard.setattr(np, 'load', forbidden)
        guard.setattr(score, 'measure', forbidden)
        files = report.report_files(saved)
    assert snapshot == saved
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    for name in ('report.md', 'index.html'):
        doc = files[name].decode()
        for text in ('K01', 'R4 TEST', 'R5 TEST', '128/128', '80/128', '16/32', '2/2',
                     '0.012345678901234567', '0.8012345678901234', '[-1.0, 1.0]',
                     '95%', 'Hoeffding', 'ln(80)', '91', '90'):
            assert text in doc
    md = files['report.md'].decode()
    assert '| 前向行 | 91 | 90 |' in md
    assert '| 拟合 | 4 | 4 |' in md
    charts = _charts(files)
    assert set(charts) == {'method-flow', 'train-curves', 'r4-results', 'r5-results'}
    for depth in ('4', '5'):
        bars = charts[f'r{depth}-results'].findall('.//s:rect[@data-arm]', _NS)
        assert len(bars) == 15
        for bar in bars:
            group, arm = bar.attrib['data-group'], bar.attrib['data-arm']
            entry = saved['summary']['test'][depth][arm]
            value = entry['accuracy'] if group == 'overall' else entry['groups'][group]['accuracy']
            assert float(bar.attrib['width']) == pytest.approx(500 * value)
    curves = charts['train-curves'].findall('.//s:polyline[@data-arm]', _NS)
    assert [curve.attrib['data-arm'] for curve in curves] == list(saved['summary']['arms'])
    assert all(len(curve.attrib['points'].split()) == 2 for curve in curves)
    assert 'BCE 0.24' in files['index.html'].decode()
    assert '区间含 0' in md.split('## R5 TEST')[1]
    assert '区间支持' not in md.split('## R5 TEST')[1]


@pytest.mark.parametrize('with_test', [False, True])
def test_partial_and_older_metadata(saved: dict[str, Any], with_test: bool) -> None:
    summary = saved['summary']
    arm = summary['arms']['r5-warm']
    arm.update(epochs_completed=0, train=[], best_reloaded=False, train_status='INTERRUPTED',
               test_status='NOT_ADMITTED')
    del arm['fit_completed']
    arm['prepared_counts'] = None
    summary.update(phase='TRAIN', reason='WALL_LIMIT', active_slot='r5-warm',
                   public_kat='NOT_RUN', arms={'r5-warm': arm, 'r5-cold': None})
    test = summary['test']['4']
    test['warm'], test['cold'] = test.pop('r4-warm'), test.pop('r4-cold')
    summary['test'] = {'4': test} if with_test else None
    saved['status'] = 'STOPPED'
    files = report.report_files(saved)
    for name in ('report.md', 'index.html'):
        doc = files[name].decode()
        for text in ('STOPPED', 'TRAIN', 'WALL_LIMIT', 'r5-warm', 'NOT_RUN', 'INTERRUPTED',
                     'NOT_ADMITTED', 'R5 TEST 未提交'):
            assert text in doc
        assert ('R4 TEST 未提交' in doc) is not with_test
        assert ('128/128' in doc) is with_test
    assert set(_charts(files)) == ({'method-flow', 'r4-results'} if with_test else {'method-flow'})


def test_known_producer_metadata_on_interruption(saved: dict[str, Any]) -> None:
    summary = saved['summary']
    summary.update(phase='TEST_FORWARD', reason='WALL_LIMIT', active_slot='r5-warm',
                   test_admitted=True, test={'r4': summary['test']['4']},
                   warm_source={'verified': True, 'sha256': 'b' * 64},
                   panel_identities={'r4': {'test_rows': 2, 'test_plaintext_sha256': 'c' * 64,
                                            'test_label_sha256': 'd' * 64,
                                            'test_panel_sha256': 'e' * 64}})
    warm = summary['arms']['r5-warm']
    del warm['prepared_counts']
    warm.update(test_activated=True)
    summary['arms']['r5-cold'].update(test_activated=False)
    saved['status'] = 'STOPPED'
    files = report.report_files(saved)
    md = files['report.md'].decode()
    assert 'TEST 准入 是' in md
    assert 'R5 TEST 未提交' in md and 'R4 TEST 未提交' not in md
    assert '| r5-warm | 完成 | 已激活 |' in md
    assert '| r5-cold | 完成 | 未激活 |' in md
    assert '| r4 TEST | 2 | ' + ' | '.join(ch * 64 for ch in 'cde') + ' |' in md
    assert 'R3 源权重（已核验） SHA-256 ' + 'b' * 64 in md
    assert '末次保存更新' in md


def test_runstore_roundtrip(saved: dict[str, Any], tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, 'fixture', output_bytes=100_000,
                           source_supplier=lambda: {'fake/source.py': 'a' * 64})
    store.finalize({key: saved[key] for key in ('status', 'summary', 'counts')})
    record = read_saved(tmp_path, 'fixture')
    files = report.report_files(record)
    store.write_report_files(files)
    assert {p.name: p.read_bytes() for p in (tmp_path / 'result' / 'fixture').iterdir()} == files
    assert read_saved(tmp_path, 'fixture') == record
