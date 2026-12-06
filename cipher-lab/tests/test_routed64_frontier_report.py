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
        'tested_rounds': [3],
        'ciphers': {
            'simon': {'rounds': {'3': 'NEAR_RANDOM'}, 'first_near_random_round': 3},
            'skinny': {'rounds': {'3': 'INCONCLUSIVE'}, 'first_near_random_round': None},
            'speck': {'rounds': {'3': 'PREDICTABLE'}, 'first_near_random_round': None},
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
    assert '| 算法 | R3 判定 |' in md and '<th scope="col">R3 判定</th>' in page
    assert '| SIMON | NEAR_RANDOM |' in md
    assert '| SKINNY | INCONCLUSIVE |' in md
    assert '| SPECK | PREDICTABLE |' in md
    assert '# Routed64 三算法 R3 密文预测' in md
    for text in (md, page):
        assert '本次仅评估 R3（三轮）' in text
        assert f'上一批 R4（{config.R4_RUN_ID}）' in text
        assert '同钥、同明文面板的探索性对照' in text
        assert '共 12 个' in text
        assert all(old not in text for old in ('-r2-', '-r4-k', '-r6-', '首个达标轮',
                                               '首个已测近随机轮', 'R4 判定',
                                               'first_near_random_round'))
    assert '| simon-r3-k01 | 模型 | 64/128 | 50.0000% | 0/2 | 0.0000% | 0.72123456 |' in md
    assert '| simon-r3-k01 | TRAIN 常数 | 128/128 | 100.0000% | 2/2 | 100.0000% |' in md
    assert '[0.0000%, 100.0000%]' in md and '-0.59777778' in md
    assert 'row0' in md and 'row3' in md and 'high' in md and 'low' in md
    assert '| simon-r3-k01 | 63 | 1/2 | 2/2 | 3/3 | 1 | 0.875' in md
    assert '12,345' in md and '12,300' in md
    assert 'do-not-render' not in md and 'do-not-render' not in page
    assert 'id="method-flow"' in page and 'id="test-accuracy"' in page
    assert 'id="train-curves"' in page and '.72345678' in page and '.45678912' in page
    assert '| simon-r3-k01 | 3 | 21 | 0.45678912 |' in md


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
    assert '| 算法 | R3 判定 |' not in md


@pytest.mark.parametrize('status, phase, reason', [
    ('FAILED', 'BEST_RELOAD', 'BEST_RELOAD_FAILED'), ('STOPPED', 'FIT', 'WALL_LIMIT'),
])
def test_later_slot_fault_keeps_earlier_commit(status: str, phase: str, reason: str) -> None:
    scored, interrupted = config.SLOTS[:2]
    md, page, _ = _render(_saved({
        'phase': phase, 'reason': reason, 'active_slot': interrupted,
        'arms': {interrupted: {'train': [{'epoch': 1, 'step': 7, 'train_bce': .625}]}},
        'test': {'keys': {scored: _score('simon')}, 'activated': {scored: True},
                 'boundary': None},
    }, status))
    flow = (
        '只读重开上一批 R4 的私有合成钥档并验证固定 SHA-256。',
        '核对分域且互不重叠的 TRAIN、TEST 明文 SHA-256 后，才开放标签。',
        '每槽独立拟合，保存并严格回读 e100 检查点后激活该槽。',
        '本槽同钥 TEST 评分与激活证据原子提交后，才开始下一槽。',
        '6 槽全部成功才汇总 R3 的双钥判定。',
    )
    for text in (md, page):
        positions = [text.index(step) for step in flow]
        assert positions == sorted(positions)
        assert '全体回读通过后' not in text
        assert f'{status} / {phase} / {reason}' in text
        assert '中止或失败时，仅展示已提交的逐槽 TEST 评分。' in text
        assert '未记录完整成功矩阵的 R3 判定。' in text
    assert f'| {scored} | 模型 |' in md
    assert f'| {interrupted} | 模型 |' not in md
    assert f'<th scope="row">{scored}</th><td>模型</td>' in page
    assert f'<th scope="row">{interrupted}</th><td>模型</td>' not in page
    assert f'| {interrupted} | 1 | 7 | 0.62500000 |' in md
    assert '| 算法 | R3 判定 |' not in md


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
        boundary['tested_rounds'] = [2, 4, 6]
    else:
        keys['simon-r2-k01'] = _score('simon')
    md, _, _ = _render(_saved({'phase': 'COMPLETE', 'test': {
        'keys': keys, 'activated': activated, 'boundary': boundary,
    }}, 'SUCCEEDED'))
    assert '| 算法 | R3 判定 |' not in md
    assert '| simon-r3-k01 | 模型 |' in md
    assert 'simon-r2-k01' not in md


@pytest.mark.parametrize('decision, first', [
    ('NEAR_RANDOM', None), ('NEAR_RANDOM', 2), ('NEAR_RANDOM', 6), ('INCONCLUSIVE', 3),
])
def test_inconsistent_first_near_random_preserves_complete_scores(
    decision: str, first: int | None,
) -> None:
    boundary = _boundary()
    simon = cast(dict[str, Record], boundary['ciphers'])['simon']
    simon['rounds'] = {'3': decision}
    simon['first_near_random_round'] = first
    md, page, _ = _render(_saved({'phase': 'COMPLETE', 'test': {
        'keys': {s: _score(config.CELLS[s][0]) for s in config.SLOTS},
        'activated': dict.fromkeys(config.SLOTS, True), 'boundary': boundary,
    }}, 'SUCCEEDED'))
    assert all('未记录完整成功矩阵的 R3 判定。' in text for text in (md, page))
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
    assert '| 算法 | R3 判定 |' not in md
    assert 'id="train-curves"' not in page


@pytest.mark.parametrize('stage', ['compact', 'earlier', 'terminal'])
def test_report_uses_exact_saved_forward_split(stage: str) -> None:
    counts = {'attempted_forward_rows': 28, 'completed_forward_rows': 26,
              'attempted_real_blocks': 19, 'completed_real_blocks': 19}
    test_work = {'attempted_test_forward_rows': 6, 'completed_test_forward_rows': 6,
                 'attempted_train_presentations': 20, 'completed_train_presentations': 20}
    summary: Record = {'reason': 'WRITE_FAILED', 'test': {
        'work': {} if stage == 'earlier' else test_work,
    }}
    if stage == 'compact':
        counts.update(attempted_forward_rows=26)
    elif stage == 'terminal':
        summary['work'] = {**test_work, 'attempted_test_forward_rows': 8}
    md, page, _ = _render({**_saved(summary), 'counts': counts})
    train = '— | —' if stage == 'earlier' else '20 | 20'
    test = {'compact': '6 | 6', 'earlier': '— | —', 'terminal': '8 | 6'}[stage]
    assert f'| TRAIN 呈现 | {train} |' in md
    assert f'| TEST 前向行 | {test} |' in md
    assert f'| 总前向行 | {counts["attempted_forward_rows"]} | 26 |' in md
    assert '| 标签与公开 KAT 块 | 19 | 19 |' in md
    first, second = test.split(' | ')
    assert f'<th scope="row">TEST 前向行</th><td>{first}</td><td>{second}</td>' in page
