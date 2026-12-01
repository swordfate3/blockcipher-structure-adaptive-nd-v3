"""Exercise the report with artificial aggregate counters, without cipher labels."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from cipher_lab_plugins.direct_block.routed_lstm.cross_key_report import report_files

from cipher_lab.artifacts import RunStore, read_saved

_ROWS = 65_536
_EVAL_BLOCKS = 4_194_304
_NS = {'svg': 'http://www.w3.org/2000/svg'}
_SOURCE = {'run_id': 'cross-key-fixture', 'run_ref': 'data/cross-key-fixture/run.json',
           'run_sha256': '1' * 64}
_PRIVATE = (r'G:\private\sentinel.bin', 'f' * 64, '8' * 20, '<script>private</script>')


def _score(ordinal: int) -> dict[str, Any]:
    # Construct saved metrics from artificial counts only. Neither ciphertext nor
    # model predictions are materialized by this fixture.
    positions = [32_768 + 32 * (ordinal - 32) + 100 * (bit % 4) for bit in range(64)]
    groups = {}
    for offset, name in enumerate(('group0', 'mod1', 'mod2', 'mod3')):
        hits = sum(positions[offset::4])
        groups[name] = {'correct_bits': hits, 'total_bits': _ROWS * 16,
                        'accuracy': hits / (_ROWS * 16)}
    return {'key_id': f'K{ordinal:02d}', 'rows': _ROWS, 'correct_blocks': ordinal,
            'block_accuracy': ordinal / _ROWS, 'bce': 0.75 + ordinal / 1000,
            'correct_bits': sum(positions), 'total_bits': _ROWS * 64,
            'accuracy': sum(positions) / (_ROWS * 64), 'per_bit_correct': positions,
            'groups': groups, 'raw_key': _PRIVATE[2]}


@pytest.fixture
def saved() -> dict[str, Any]:
    keys = [_score(ordinal) for ordinal in range(1, 65)]
    aggregate = {}
    for metric in ('accuracy', 'block_accuracy', 'bce'):
        scores = [key[metric] for key in keys]
        aggregate[metric] = {'mean': sum(scores) / len(scores),
                             'min': min(scores), 'max': max(scores)}
    aggregate['accuracy'].update(ci_lo=0.497111, ci_hi=0.507999)
    return {**_SOURCE, 'status': 'SUCCEEDED', 'source': {_PRIVATE[0]: _PRIVATE[1]},
            'recipe': {'key_file': _PRIVATE[0], 'key_batch_sha256': _PRIVATE[1]},
            'payloads': {'secret': _PRIVATE[2]},
            'counts': {'attempted_forward_rows': _ROWS, 'completed_forward_rows': _ROWS,
                       'attempted_optimizer_updates': 0, 'completed_optimizer_updates': 0,
                       'attempted_real_blocks': _EVAL_BLOCKS + 16,
                       'completed_real_blocks': _EVAL_BLOCKS + 16},
            'summary': {'phase': 'COMPLETE', 'public_kat': 'PASSED', 'keys': keys,
                        'aggregate': aggregate, 'key_batch_id': 'public-synthetic-batch',
                        'plaintext_sha256': '2' * 64, 'checkpoint_sha256': '3' * 64,
                        'key_batch_sha256': _PRIVATE[1], 'key_file': _PRIVATE[0]}}


def _svgs(page: str) -> dict[str, ElementTree.Element]:
    plots = map(ElementTree.fromstring, re.findall(r'<svg\b.*?</svg>', page, re.DOTALL))
    return {plot.attrib['id']: plot for plot in plots}


def test_complete_report_uses_saved_scores_and_public_provenance(
    saved: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = deepcopy(saved)

    def unexpected_io(*args: object, **kwargs: object) -> None:
        pytest.fail('report renderer touched the filesystem')

    with monkeypatch.context() as guard:
        guard.setattr('builtins.open', unexpected_io)
        guard.setattr(Path, 'open', unexpected_io)
        guard.setattr(Path, 'mkdir', unexpected_io)
        files = report_files(saved)
        assert files == report_files(saved)
    assert saved == snapshot
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert all(type(content) is bytes for content in files.values())
    assert json.loads(files['source.json']) == {'schema': 1, **_SOURCE}

    markdown, page = (files[name].decode() for name in ('report.md', 'index.html'))
    for doc in (markdown, page):
        for value in ('SUCCEEDED', 'COMPLETE', 'PASSED', '65,536', '2,080/4,194,304',
                      '4,194,320', '49.7111%', '50.7999%', '95%', 't 区间',
                      'ln(2)', 'logit ≥ 0', 'public-synthetic-batch', '2' * 64, '3' * 64):
            assert value in doc
        for metric, stats in saved['summary']['aggregate'].items():
            for kind in ('mean', 'min', 'max'):
                assert format(stats[kind], '.8f' if metric == 'bce' else '.4%') in doc
        assert doc.count('99.9979%') == 1
        assert 'innovation2-routed-lstm-20261201' in doc
        assert _SOURCE['run_ref'] not in doc
    assert '| 优化器更新 | 0 | 0 |' in markdown
    rows = {line.split(' | ', 1)[0][2:]: line for line in markdown.splitlines()
            if line.startswith('| K')}
    assert list(rows) == [key['key_id'] for key in saved['summary']['keys']]
    assert re.findall(r'<th scope="row">(K\d{2})</th>', page) == [
        key['key_id'] for key in saved['summary']['keys']
    ]
    for key in saved['summary']['keys']:
        row = rows[key['key_id']]
        assert f"{key['accuracy']:.4%}" in row
        assert f"{key['correct_blocks']:,}/{_ROWS:,}" in row
        assert f"{key['bce']:.8f}" in row
        for group in key['groups'].values():
            assert f"{group['accuracy']:.4%}" in row
    assert 'index.html#accuracy-plot' in markdown
    assert all(secret.encode() not in content for content in files.values() for secret in _PRIVATE)


def test_svg_plots_every_key_at_its_saved_accuracy(saved: dict[str, Any]) -> None:
    page = report_files(saved)['index.html'].decode()
    svg = _svgs(page)
    assert set(svg) == {'method-flow', 'accuracy-plot'}
    plot = svg['accuracy-plot']
    reference = plot.find(".//svg:line[@id='chance-line']", _NS)
    assert reference is not None
    assert reference.attrib['y1'] == reference.attrib['y2']
    assert '50%' in ''.join(plot.itertext())
    points = plot.findall('.//svg:circle', _NS)
    keys = saved['summary']['keys']
    assert [p.findtext('svg:title', namespaces=_NS) for p in points] == [
        f"{key['key_id']} · {key['accuracy']:.4%}" for key in keys
    ]
    x = [float(p.attrib['cx']) for p in points]
    assert all(a < b for a, b in zip(x, x[1:]))
    chance_y = float(reference.attrib['y1'])
    y = [float(p.attrib['cy']) for p in points]
    scale = (chance_y - y[0]) / (keys[0]['accuracy'] - 0.50)
    assert scale > 0
    for point, key in zip(y, keys, strict=True):
        assert chance_y - point == pytest.approx(scale * (key['accuracy'] - 0.50), abs=0.01)


@pytest.mark.parametrize(('status', 'phase', 'reason'), [
    ('STOPPED', 'FORWARD', 'WALL_LIMIT'),
    ('FAILED', 'FORWARD', 'FORWARD_FAILED'),
    ('FAILED', _PRIVATE[2], f'{_PRIVATE[0]} {_PRIVATE[3]}'),
    ('RUNNING', 'ADMISSION', None),
])
def test_non_success_renders_execution_only(
    saved: dict[str, Any], status: str, phase: str, reason: str | None,
) -> None:
    saved['status'] = status
    saved['summary'].update(phase=phase, reason=reason)
    saved['counts'] = {'attempted_forward_rows': 12, 'completed_forward_rows': 8,
                       'attempted_real_blocks': _PRIVATE[2]}
    files = report_files(saved)
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        assert status in text and '未发布评分' in text
        assert '12' in text and '8' in text
        assert 'K01' not in text and '99.9979%' not in text and '49.7111%' not in text
        assert '0/65,536' not in text and 'accuracy-plot' not in text
        if reason in ('WALL_LIMIT', 'FORWARD_FAILED'):
            assert reason in text and phase in text
    assert 'accuracy-plot' not in _svgs(files['index.html'].decode())
    assert all(secret.encode() not in content for content in files.values() for secret in _PRIVATE)


@pytest.mark.parametrize('defect', ['partial', 'misordered', 'phase', 'kat'])
def test_incomplete_success_is_rejected(saved: dict[str, Any], defect: str) -> None:
    summary = saved['summary']
    if defect == 'partial':
        summary['keys'].pop()
    elif defect == 'misordered':
        summary['keys'].reverse()
    elif defect == 'phase':
        summary['phase'] = 'SCORE'
    else:
        summary['public_kat'] = 'FAILED'
    with pytest.raises(ValueError, match='complete'):
        report_files(saved)


def test_runstore_accepts_all_three_files(saved: dict[str, Any], tmp_path: Path) -> None:
    run_id = 'cross-key-fixture'
    store = RunStore.claim(tmp_path, run_id, output_bytes=1_000_000,
                           source_supplier=lambda: {'fake/source.py': 'a' * 64})
    store.finalize({field: saved[field] for field in ('status', 'summary', 'counts')})
    record = read_saved(tmp_path, run_id)
    files = report_files(record)
    store.write_report_files(files)
    result = tmp_path / 'result' / run_id
    assert {path.name: path.read_bytes() for path in result.iterdir()} == files
    assert read_saved(tmp_path, run_id) == record


def test_private_path_cannot_be_used_as_source_reference(saved: dict[str, Any]) -> None:
    saved['run_ref'] = _PRIVATE[0]
    with pytest.raises(ValueError, match='provenance'):
        report_files(saved)
