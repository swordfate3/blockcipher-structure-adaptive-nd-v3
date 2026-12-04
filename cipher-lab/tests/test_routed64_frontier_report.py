from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from cipher_lab_plugins.direct_block.routed64_frontier import config

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved

type Record = dict[str, object]


def _metric(hits: int, blocks: int, bce: float) -> Record:
    return dict(rows=2, correct_bits=hits, total_bits=128, correct_blocks=blocks,
                accuracy=hits / 128, block_accuracy=blocks / 2, bce=bce, ci_lo=0., ci_hi=1.)


def _score(cipher: str) -> Record:
    groups = ('row0', 'row1', 'row2', 'row3') if cipher == 'skinny' else ('high', 'low')
    width = 64 // len(groups)
    return {
        'model': _metric(64, 0, .72123456), 'constant': _metric(128, 2, .12345678),
        'bce_gain': -.59777778,
        'groups': {
            name: {
                'start': index * width, 'stop': (index + 1) * width,
                'model': dict(correct_bits=width, total_bits=2 * width, accuracy=.5),
                'constant': dict(correct_bits=2 * width, total_bits=2 * width, accuracy=1.),
            }
            for index, name in enumerate(groups)
        },
        'per_bit': dict(rows=2, train_rows=3, train_ones=[3] * 64, majority=[1] * 64,
                        jeffreys_frequency=[.875] * 64, model_correct=[1] * 64,
                        constant_correct=[2] * 64),
    }


def _boundary() -> Record:
    return {
        'tested_rounds': list(config.ROUNDS),
        'ciphers': {
            'simon': {'rounds': {'2': 'PREDICTABLE', '4': 'NEAR_RANDOM', '6': 'INCONCLUSIVE'},
                      'first_near_random_round': 4},
            'skinny': {'rounds': {str(r): 'INCONCLUSIVE' for r in config.ROUNDS},
                       'first_near_random_round': None},
            'speck': {'rounds': {str(r): 'PREDICTABLE' for r in config.ROUNDS},
                      'first_near_random_round': None},
        },
    }


def _saved(summary: Record, status: str = 'FAILED') -> Record:
    return cast(Record, json.loads(json.dumps({
        'status': status, 'run_id': config.RUN_ID, 'run_sha256': 'a' * 64,
        'run_ref': f'data/{config.RUN_ID}/run.json', 'summary': summary,
    })))


def _render(saved: Record) -> tuple[str, str, Record]:
    from cipher_lab_plugins.direct_block.routed64_frontier.report import report_files

    files = report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    return (files['report.md'].decode(), files['index.html'].decode(),
            cast(Record, json.loads(files['source.json'])))


@pytest.mark.parametrize('drift_on', [1, 2])
def test_production_report_rejects_source_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift_on: int,
) -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier import cli, report

    name = 'cipher_lab_plugins/fixture.py'
    pinned = {name: 'a' * 64}
    store = RunStore.claim(tmp_path, config.RUN_ID, output_bytes=2**20,
                           source_supplier=lambda: pinned)
    slot = config.SLOTS[0]
    test = {'keys': {slot: _score('simon')}, 'activated': {slot: True}, 'boundary': None}
    store.finalize({'status': 'FAILED', 'summary': {'reason': 'SOURCE_CHANGED', 'test': test}})
    saved = read_saved(tmp_path, config.RUN_ID)
    checks = 0

    def source_identity() -> dict[str, str]:
        nonlocal checks
        checks += 1
        return pinned if checks < drift_on else {name: 'b' * 64}

    def forbidden_render(record: Record) -> dict[str, bytes]:
        pytest.fail('source drift must prevent the renderer from being called')

    monkeypatch.setattr(cli, 'source_identity', source_identity)
    monkeypatch.setattr(report, 'report_files', forbidden_render)
    with pytest.raises(ArtifactError, match='^SOURCE_CHANGED$'):
        cli._report(saved)
    assert checks == drift_on
    assert read_saved(tmp_path, config.RUN_ID) == saved
    assert cast(Record, saved['summary'])['test'] == test


def test_complete_report_uses_saved_decisions_metrics_diagnostics_and_curves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier import score

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('report must consume JSON only')

    monkeypatch.setattr(score, 'measure', forbidden)
    monkeypatch.setattr(score, 'aggregate', forbidden)
    # Save a decision that the synthetic score estimates would not produce.
    saved = _saved({
        'phase': 'COMPLETE', 'method': config.METHOD,
        'test': {'keys': {s: _score(config.CELLS[s][0]) for s in config.SLOTS},
                 'activated': dict.fromkeys(config.SLOTS, True), 'boundary': _boundary()},
        'arms': {config.SLOTS[0]: {'train': [
            {'epoch': 1, 'train_bce': .72345678, 'step': 7},
            {'epoch': 3, 'train_bce': .45678912, 'step': 21},
        ]}},
        'work': {'attempted_real_blocks': 12_345, 'completed_real_blocks': 12_300},
        'private': '<script>do-not-render</script>',
    }, 'SUCCEEDED')
    before = json.dumps(saved)
    md, page, source = _render(saved)
    assert json.dumps(saved) == before
    assert source == {'schema': 1, 'run_id': config.RUN_ID, 'run_ref': saved['run_ref'],
                      'run_sha256': 'a' * 64}
    assert config.METHOD in md
    assert '| SIMON | PREDICTABLE | NEAR_RANDOM | INCONCLUSIVE | 4 |' in md
    assert '| SKINNY | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE | — |' in md
    assert '| SPECK | PREDICTABLE | PREDICTABLE | PREDICTABLE | — |' in md
    assert '| 2 | 4 | 6 |' not in md  # Round identifiers are scoped to the matrix headings.
    assert '| simon-r2-k01 | 模型 | 64/128 | 50.0000% | 0/2 | 0.0000% | 0.72123456 |' in md
    assert '| simon-r2-k01 | TRAIN 常数 | 128/128 | 100.0000% | 2/2 | 100.0000% |' in md
    assert '[0.0000%, 100.0000%]' in md and '-0.59777778' in md
    assert 'row0' in md and 'row3' in md and 'high' in md and 'low' in md
    assert '| simon-r2-k01 | 63 | 1/2 | 2/2 | 3/3 | 1 | 0.875' in md
    assert '12,345' in md and '12,300' in md
    assert 'do-not-render' not in md and 'do-not-render' not in page
    assert 'id="method-flow"' in page and 'id="test-accuracy"' in page
    assert 'id="train-curves"' in page and '.72345678' in page and '.45678912' in page
    assert '| simon-r2-k01 | 3 | 21 | 0.45678912 |' in md


@pytest.mark.parametrize('status, phase', [
    ('FAILED', 'COMPLETE'), ('STOPPED', 'TEST_SCORED'), ('RUNNING', 'TEST_SCORED'),
    ('SUCCEEDED', 'TEST_SCORED'),
])
def test_partial_status_preserves_committed_diagnostics_only(status: str, phase: str) -> None:
    slot, other = config.SLOTS[:2]
    md, page, _ = _render(_saved({
        'phase': phase,
        'test': {'keys': {slot: _score('simon'), other: _score('simon')},
                 'activated': {slot: True, other: False}, 'boundary': _boundary()},
        'arms': {other: {'test_activated': True}},
    }, status))
    assert status in md and phase in md
    assert f'| {slot} | 模型 |' in md
    assert f'| {other} | 模型 |' not in md
    assert 'id="test-accuracy"' in page
    assert '| SIMON | PREDICTABLE' not in md


@pytest.mark.parametrize('incomplete', ['scores', 'activated', 'boundary', 'unmeasured', 'extra'])
def test_success_requires_complete_configured_matrix(incomplete: str) -> None:
    keys = {s: _score(config.CELLS[s][0]) for s in config.SLOTS}
    activated: Record = dict.fromkeys(config.SLOTS, True)
    boundary: object = _boundary()
    slot = config.SLOTS[-1]
    if incomplete == 'scores':
        del keys[slot]
    elif incomplete == 'activated':
        activated[slot] = 1
    elif incomplete == 'boundary':
        boundary = None
    elif incomplete == 'unmeasured':
        assert isinstance(boundary, dict)
        boundary['tested_rounds'] = [2, 3, 4, 6]
    else:
        keys['simon-r8-k01'] = _score('simon')
    md, _, _ = _render(_saved({'phase': 'COMPLETE', 'test': {
        'keys': keys, 'activated': activated, 'boundary': boundary,
    }}, 'SUCCEEDED'))
    assert '| SIMON | PREDICTABLE' not in md
    assert '| simon-r2-k01 | 模型 |' in md
    assert 'simon-r8-k01' not in md


@pytest.mark.parametrize('decisions, first', [
    (('PREDICTABLE', 'NEAR_RANDOM', 'INCONCLUSIVE'), None),
    (('PREDICTABLE', 'NEAR_RANDOM', 'INCONCLUSIVE'), 2),
    (('NEAR_RANDOM', 'PREDICTABLE', 'NEAR_RANDOM'), 6),
    (('PREDICTABLE', 'INCONCLUSIVE', 'PREDICTABLE'), 4),
])
def test_inconsistent_first_near_random_preserves_complete_scores(
    decisions: tuple[str, ...], first: int | None,
) -> None:
    boundary = _boundary()
    simon = cast(dict[str, Record], boundary['ciphers'])['simon']
    simon['rounds'] = dict(zip(map(str, config.ROUNDS), decisions, strict=True))
    simon['first_near_random_round'] = first
    md, page, _ = _render(_saved({'phase': 'COMPLETE', 'test': {
        'keys': {s: _score(config.CELLS[s][0]) for s in config.SLOTS},
        'activated': dict.fromkeys(config.SLOTS, True), 'boundary': boundary,
    }}, 'SUCCEEDED'))
    assert '未记录完整成功矩阵的边界。' in md and '未记录完整成功矩阵的边界。' in page
    for slot in config.SLOTS:
        for label in ('模型', 'TRAIN 常数'):
            assert f'| {slot} | {label} |' in md
            assert f'<th scope="row">{slot}</th><td>{label}</td>' in page


def test_minimal_write_failure_accepts_only_literal_same_slot_activation() -> None:
    first, integer, truthy, absent, activated_only = config.SLOTS[:5]
    md, page, _ = _render(_saved({'reason': 'WRITE_FAILED', 'test': {
        'keys': {s: _score('simon') for s in (first, integer, truthy, absent)},
        'activated': {first: True, integer: 1, truthy: 'true', activated_only: True},
        'boundary': _boundary(),
    }}))
    assert 'FAILED / WRITE_FAILED' in md
    assert f'| {first} | 模型 |' in md
    for slot in (integer, truthy, absent, activated_only):
        assert f'| {slot} | 模型 |' not in md
    assert '| SIMON | PREDICTABLE' not in md
    assert 'id="train-curves"' not in page
