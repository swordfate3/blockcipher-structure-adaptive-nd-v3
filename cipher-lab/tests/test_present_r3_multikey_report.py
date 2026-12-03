"""Render artificial saved evidence without reopening a model or label stream."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from cipher_lab_plugins.direct_block.present_r3_multikey.report import report_files

from cipher_lab.artifacts import RunStore, read_saved

_SOURCE = {'run_id': 'multikey-fixture', 'run_ref': 'data/multikey-fixture/run.json',
           'run_sha256': '1' * 64}
_RAW = '8' * 20
_INJECT = '<script>private</script>'
_PATH = r'G:\private\sentinel.bin'
_NS = {'svg': 'http://www.w3.org/2000/svg'}
_MISSING = object()


class _StringSubclass(str):
    pass


@pytest.fixture
def saved() -> dict[str, Any]:
    model = {'accuracy': .541231, 'bce': .74123456, 'correct_bits': 69, 'total_bits': 128,
             'correct_blocks': 1, 'rows': 2, 'per_bit_correct': [_RAW]}
    constant = {'accuracy': .482345, 'bce': .68432198, 'correct_bits': 62, 'total_bits': 128,
                'correct_blocks': 0, 'rows': 2}
    keys = [{'key_id': f'{group}{i:02d}', 'model': model, 'constant': constant, 'raw_key': _RAW}
            for group in 'TH' for i in range(1, 17)]
    # Deliberately use different values from the per-key rows to detect recalculation.
    seen = {'mean_accuracy': .554321, 'mean_constant_accuracy': .497654,
            'mean_bce': .78111111, 'mean_constant_bce': .69222222, 'correct_blocks': 7,
            'constant_correct_blocks': 3, 'rows': 32, 'mean_accuracy_difference': .061234}
    held = {**seen, 'mean_accuracy': .567891, 'mean_accuracy_difference': .071234,
            'difference_ci_lo': -.012345, 'difference_ci_hi': .095678}
    return {**_SOURCE, 'status': 'SUCCEEDED', 'source': {_PATH: 'e' * 64},
            'payloads': {'logits': [_PATH]}, 'recipe': {'key_file': _PATH},
            'counts': {'attempted_real_blocks': 93, 'completed_real_blocks': 91},
            'summary': {
                'phase': 'COMPLETE', 'public_kat': 'PASSED', 'test_admitted': True,
                'test': {'keys': keys, 'seen': seen, 'held_out': held},
                'arms': {'r3-mixed': {'best_reloaded': True, 'train': [
                    {'epoch': 1, 'step': 4, 'train_bce': .71827364},
                    {'epoch': 2, 'step': 8, 'train_bce': .61234567, 'labels': [_RAW]},
                ]}},
                'work': {'attempted_fits': 1, 'completed_fits': 1, 'completed_test_forward_rows': 2,
                         'completed_train_presentations': 14, 'dev_selections': 0, _INJECT: _PATH},
                'audit': {'raw_key': _RAW, 'plaintext': [_PATH]},
            }}


def _svg(page: str) -> dict[str, ElementTree.Element]:
    plots = map(ElementTree.fromstring, re.findall(r'<svg\b.*?</svg>', page, re.DOTALL))
    return {plot.attrib['id']: plot for plot in plots}


def test_saved_only_metrics_curves_and_public_provenance(
    saved: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = deepcopy(saved)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail('filesystem I/O from the report renderer')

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
        for value in ('SUCCEEDED', 'COMPLETE', 'T01', 'T16', 'H01', 'H16', '50% 参照',
                      '54.1231%', '48.2345%', '55.4321%', '56.7891%', '49.7654%',
                      '0.74123456', '0.68432198', '0.78111111', '0.69222222',
                      '69/128', '62/128', '1/2', '0/2', '7/32', '3/32',
                      '0.71827364', '0.61234567', '93', '91', '14',
                      '-1.2345', '+9.5678', '+7.1234', '95%', '共同明文', '固定模型',
                      'Jeffreys', _SOURCE['run_sha256']):
            assert value in doc
    charts = _svg(page)
    assert set(charts) == {'method-flow', 'train-bce', 'accuracy-plot'}
    plot = charts['accuracy-plot']
    assert plot.find(".//svg:line[@id='chance-line']", _NS) is not None
    points = plot.findall('.//svg:circle/svg:title', _NS)
    assert len(points) == 2 * (32 + 2)
    assert points[0].text == '训练钥均值 · 模型 · 55.4321%'
    assert points[-1].text == 'H16 · TRAIN 常数 · 48.2345%'
    assert len(charts['train-bce'].findall('.//svg:circle', _NS)) == 2
    assert all(secret.encode() not in content for content in files.values()
               for secret in (_PATH, _RAW, _INJECT))


@pytest.mark.parametrize(('status', 'phase', 'reason', 'admitted'), [
    ('FAILED', 'BEST_RELOAD', 'BEST_RELOAD_FAILED', False),
    ('STOPPED', 'TEST_SCORE', 'WALL_LIMIT', True),
    ('FAILED', _RAW, _INJECT, False),
    ('SUCCEEDED', 'COMPLETE', None, True),
])
def test_partial_or_unexecuted_test_shows_saved_evidence_only(
    saved: dict[str, Any], status: str, phase: str, reason: str | None, admitted: bool,
) -> None:
    saved['status'] = status
    summary = saved['summary']
    summary.update(phase=phase, reason=reason, test_admitted=admitted, work={},
                   public_kat=_RAW)
    if status == 'SUCCEEDED':
        summary.pop('test')
    saved['counts'] = {'attempted_optimizer_updates': 5}
    summary['arms']['r3-mixed']['train'].append({'epoch': 3, 'train_bce': _RAW})
    files = report_files(saved)
    text, page = (files[name].decode() for name in ('report.md', 'index.html'))
    assert set(_svg(page)) == {'method-flow', 'train-bce'}
    assert '| 优化器更新 | 5 | — |' in text
    for doc in (text, page):
        assert status in doc and '0.61234567' in doc
        assert 'TEST 未发布评分' in doc
        if reason in ('BEST_RELOAD_FAILED', 'WALL_LIMIT'):
            assert reason in doc
        for value in ('54.1231%', '49.7654%', 'T01', '0/2', _RAW, _INJECT, _PATH):
            assert value not in doc


@pytest.mark.parametrize(('field', 'value'), [
    pytest.param('test_admitted', _MISSING, id='missing-admission'),
    pytest.param('test_admitted', None, id='null-admission'),
    pytest.param('test_admitted', False, id='false-admission'),
    pytest.param('test_admitted', 1, id='integer-admission'),
    pytest.param('test_admitted', 'True', id='string-admission'),
    pytest.param('phase', _MISSING, id='missing-phase'),
    pytest.param('phase', 'TEST_SCORE', id='unfinished-phase'),
    pytest.param('phase', _StringSubclass('COMPLETE'), id='wrong-phase-type'),
    pytest.param('status', _StringSubclass('SUCCEEDED'), id='wrong-status-type'),
])
def test_test_requires_complete_admission(
    saved: dict[str, Any], field: str, value: object,
) -> None:
    record = saved if field == 'status' else saved['summary']
    if value is _MISSING:
        record.pop(field)
    else:
        record[field] = value
    files = report_files(saved)
    text, page = (files[name].decode() for name in ('report.md', 'index.html'))
    assert set(_svg(page)) == {'method-flow', 'train-bce'}
    for doc in (text, page):
        assert 'TEST 未发布评分' in doc
        assert '0.61234567' in doc
        for metric in ('54.1231%', '55.4321%', '0.74123456', 'T01', '95%'):
            assert metric not in doc
        if field == 'status':
            assert 'UNKNOWN' in doc


def test_original_terminal_owner_accepts_report_and_preserves_run(tmp_path: Path) -> None:
    run_id = 'multikey-terminal-fixture'
    store = RunStore.claim(tmp_path, run_id, output_bytes=1_000_000)
    store.finalize({'status': 'FAILED', 'summary': {'phase': 'TRAIN', 'reason': 'TRAIN_FAILED'}})
    snapshot = read_saved(tmp_path, run_id)
    files = report_files(snapshot)
    store.write_report_files(files)
    assert read_saved(tmp_path, run_id) == snapshot
    for name, data in files.items():
        assert (tmp_path / 'result' / run_id / name).read_bytes() == data
    with pytest.raises(ValueError, match='provenance'):
        report_files({**snapshot, 'run_ref': _PATH})
