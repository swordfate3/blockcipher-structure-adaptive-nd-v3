"""Artificial arrays and saved records for the R3/R4 transfer score and report."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from math import log, sqrt
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r34_transfer import report, score

from cipher_lab.artifacts import RunStore, read_saved

_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')
_NS = {'s': 'http://www.w3.org/2000/svg'}


def test_r3_train_only_baseline_zero_logit_and_four_msb0_groups() -> None:
    train = np.zeros((2, 64), dtype=np.uint8)
    train[:, 1::4] = 1
    train[0, 2::4] = 1
    test = np.tile(np.array([0, 1, 1, 0], dtype=np.uint8), (2, 16))
    logits = np.zeros(test.shape, dtype=np.float32)
    result = cast(dict[str, Any], score.round3(train, logits, test))

    assert set(result) == {'pretrain', 'constant'}
    model, constant = result['pretrain'], result['constant']
    assert model['correct_bits'] == 64 and model['total_bits'] == 128
    assert model['accuracy'] == .5 and model['bce'] == pytest.approx(log(2))
    assert model['correct_blocks'] == 0 and model['rows'] == 2
    assert model['per_bit_correct'] == [0, 2, 2, 0] * 16
    assert tuple(model['groups']) == _GROUPS
    assert [model['groups'][group]['accuracy'] for group in _GROUPS] == [0., 1., 1., 0.]
    assert constant['per_bit_correct'] == [2, 2, 0, 2] * 16
    assert constant['accuracy'] == .75
    assert constant['bce'] == pytest.approx(-(3 * log(5 / 6) + log(.5)) / 4)


def test_r4_common_row_contrast_and_reused_direct_logits() -> None:
    test = np.ones((256, 64), dtype=np.uint8)
    train = np.zeros((1, 64), dtype=np.uint8)
    direct = np.zeros(test.shape, dtype=np.float32)
    warm = np.full_like(direct, 2)
    warm[:64] = -2
    cold = np.full_like(direct, -1)
    cold[-128:] = 1
    direct.setflags(write=False)
    result = cast(dict[str, Any], score.round4(train, {
        'direct': direct, 'warm': warm, 'cold': cold,
    }, test))
    assert set(result) == {'direct', 'warm', 'cold', 'constant', 'paired'}
    assert result['direct']['correct_blocks'] == 256
    assert result['warm']['correct_blocks'] == 192 and result['cold']['correct_blocks'] == 128
    assert result['constant']['accuracy'] == 0.
    assert set(result['paired']) == {'warm-cold'}
    contrast = result['paired']['warm-cold']
    assert set(contrast) == {'overall', 'bce_difference'}
    radius = sqrt(2 * log(40) / 256)
    assert contrast['overall'] == pytest.approx({
        'difference': .25, 'ci_lo': .25 - radius, 'ci_hi': .25 + radius,
    })
    assert contrast['bce_difference'] == pytest.approx(log(1 + np.exp(-2)) - log(1 + np.exp(-1)))
    assert not direct.any()


@pytest.mark.parametrize('defect', ['empty_train', 'non_binary', 'dtype', 'nan', 'rows', 'missing'])
def test_reject_invalid_panels(defect: str) -> None:
    labels = np.zeros((2, 64), dtype=np.uint8)
    train = labels.copy()
    logits = np.zeros(labels.shape, dtype=np.float32)
    if defect == 'empty_train':
        train = train[:0]
    elif defect == 'non_binary':
        labels[0, 0] = 2
    elif defect == 'dtype':
        logits = logits.astype(np.float64)
    elif defect == 'nan':
        logits[0, 0] = np.nan
    elif defect == 'rows':
        logits = logits[:1]
    arms = dict.fromkeys(('direct', 'warm', 'cold'), logits)
    if defect == 'missing':
        del arms['direct']
    with pytest.raises(ValueError):
        score.round4(train, arms, labels)


def _score(accuracy: float) -> dict[str, object]:
    return {'rows': 15, 'correct_blocks': 3, 'block_accuracy': .2,
            'accuracy': accuracy, 'correct_bits': 801, 'total_bits': 960, 'bce': .156789,
            'per_bit_correct': [12] * 64,
            'groups': {group: {'accuracy': accuracy - offset / 10}
                       for offset, group in enumerate(_GROUPS)}}


@pytest.fixture
def saved() -> dict[str, Any]:
    return {'run_id': 'fixture', 'run_ref': 'data/fixture/run.json', 'run_sha256': 'a' * 64,
            'status': 'SUCCEEDED',
            'counts': {'completed_forward_rows': 42, 'attempted_forward_rows': 42},
            'summary': {'phase': 'COMPLETE', 'public_kat': 'PASSED', 'key_id': 'K01',
                        'cells': {
                            'r3': {'test': {'pretrain': _score(.8), 'constant': _score(.5)}},
                            'r4': {'test': {'direct': _score(.6), 'warm': _score(.9),
                                            'cold': _score(.7), 'constant': _score(.5),
                                            'paired': {'warm-cold': {
                                                'overall': {'difference': .123, 'ci_lo': .01,
                                                            'ci_hi': .3},
                                                'bce_difference': -.0123,
                                            }}}},
                        }}}


def test_report_reads_saved_scores_and_charts(
    saved: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved['summary']['arms'] = {
        slot: {'epochs_completed': 7, 'best_reloaded': True,
               'prepared_counts': {'completed_optimizer_updates': 11 + index,
                                   'completed_forward_rows': 81 + index}}
        for index, slot in enumerate(('r3-pretrain', 'r4-warm', 'r4-cold'))
    }
    snapshot = deepcopy(saved)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('report must only read the saved mapping')

    with monkeypatch.context() as guard:
        guard.setattr(Path, 'open', forbidden)
        guard.setattr('builtins.open', forbidden)
        guard.setattr(score, 'round3', forbidden)
        guard.setattr(score, 'round4', forbidden)
        files = report.report_files(saved)
    assert saved == snapshot
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    for name in ('report.md', 'index.html'):
        doc = files[name].decode()
        for text in ('K01', 'TRAIN', '801/960', '3/15', '0.156789', '90.0000%',
                     '12.3000', '−0.0123', '95%', 'Hoeffding', '42'):
            assert text in doc
        assert '四轮微调优势' in doc
    md = files['report.md'].decode()
    assert '| R3 额外预训练 | 7 | 11 | 81 | 通过 |' in md
    assert '| R4 微调 | 7 | 12 | 82 | 通过 |' in md
    assert '| R4 随机初始化 | 7 | 13 | 83 | 通过 |' in md
    page = files['index.html'].decode()
    assert '<ol' in page
    r3, r4 = map(ElementTree.fromstring, re.findall(r'<svg\b.*?</svg>', page, re.DOTALL))
    charts = ((r3, ('pretrain', 'constant')), (r4, ('direct', 'warm', 'cold', 'constant')))
    for chart, arms in charts:
        round_name = chart.attrib['id'].split('-')[0]
        test = saved['summary']['cells'][round_name]['test']
        bars = chart.findall('.//s:rect[@data-arm]', _NS)
        assert len(bars) == len(arms) * len(_GROUPS)
        for bar, (group, arm) in zip(bars, ((g, a) for g in _GROUPS for a in arms), strict=True):
            value = test[arm]['groups'][group]['accuracy']
            assert bar.attrib['data-arm'] == arm and bar.attrib['data-group'] == group
            assert float(bar.attrib['width']) == pytest.approx(500 * value)
            assert f'{value:.4%}' in (bar.findtext('s:title', namespaces=_NS) or '')


@pytest.mark.parametrize('status', ['FAILED', 'STOPPED'])
def test_partial_r3_survives_without_arm_metadata(saved: dict[str, Any], status: str) -> None:
    saved['status'] = status
    saved['summary'] = {'cells': {'r3': saved['summary']['cells']['r3']}, 'reason': 'WALL_LIMIT'}
    files = report.report_files(saved)
    for name in ('report.md', 'index.html'):
        doc = files[name].decode()
        assert status in doc and '80.0000%' in doc and 'R4 TEST 未提交' in doc
        assert '90.0000%' not in doc and '12.3000' not in doc
    assert 'r3-groups' in files['index.html'].decode()
    assert 'r4-groups' not in files['index.html'].decode()


@pytest.mark.parametrize(('lo', 'hi', 'text'), [
    (0., .2, '四轮迁移优势尚未建立'),
    (-.2, -.01, '四轮随机初始化的逐位准确率较高'),
])
def test_conclusion_uses_saved_interval(
    saved: dict[str, Any], lo: float, hi: float, text: str,
) -> None:
    stats = saved['summary']['cells']['r4']['test']['paired']['warm-cold']['overall']
    stats.update(ci_lo=lo, ci_hi=hi)
    assert text in report.report_files(saved)['report.md'].decode()


def test_three_file_runstore_roundtrip(saved: dict[str, Any], tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, 'fixture', output_bytes=100_000,
                           source_supplier=lambda: {'fake/source.py': 'a' * 64})
    store.finalize({key: saved[key] for key in ('status', 'summary', 'counts')})
    record = read_saved(tmp_path, 'fixture')
    files = report.report_files(record)
    store.write_report_files(files)
    assert {p.name: p.read_bytes() for p in (tmp_path / 'result' / 'fixture').iterdir()} == files
    assert read_saved(tmp_path, 'fixture') == record
