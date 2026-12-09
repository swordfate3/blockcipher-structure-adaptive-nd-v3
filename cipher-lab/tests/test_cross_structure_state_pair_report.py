"""Synthetic terminal summaries for the saved-only renderer."""
from __future__ import annotations

import copy
import json
import re
from datetime import UTC, datetime
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
from typing import Any

import pytest
from cipher_lab_plugins.direct_block.cross_structure_state_pair import cli, config, report

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Clocks, Meter

_RUN_SHA = 'a' * 64
_SOURCE = {'plugins/cipher_lab_plugins/direct_block/cross_structure_state_pair/' + name: 'b' * 64
           for name in ('config.py', 'score.py', 'report.py')}
_PHASES = ('attempted', 'completed')


def _saved() -> dict[str, Any]:
    return {
        'schema': 2, 'run_id': config.RUN_ID, 'run_sha256': _RUN_SHA,
        'run_ref': f'data/{config.RUN_ID}/run.json', 'status': 'FAILED',
        'recipe': config.recipe(), 'artifacts': {}, 'payloads': {}, 'source': dict(_SOURCE),
        'summary': {'method': config.METHOD, 'run_id': config.RUN_ID,
                    'phase': 'KAT', 'reason': 'KAT_FAILED', 'ciphers': {}, 'arms': {},
                    'active_cipher': 'simon', 'active_slot': None, 'active_panel': None,
                    'test_admitted': False, 'retry_count': 0, 'dev_selections': 0,
                    'panel_audit': {},
                    'kat': {'simon': {'expected_blocks': 15, 'verified_blocks': None}},
                    'work': {f'{phase}_{name}': 0 for name in config.work_caps()
                             for phase in ('attempted', 'completed')}},
        'counts': {f'{phase}_{name}': 0 for name in config.count_caps()
                   for phase in ('attempted', 'completed')},
    }


def _put(saved: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    parent = saved
    for name in path[:-1]:
        parent = parent[name]
    parent[path[-1]] = value


def test_early_terminal_report_is_bound_and_deterministic() -> None:
    saved = _saved()
    before = copy.deepcopy(saved)
    files = report.report_files(saved)
    assert saved == before
    assert files == report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    markdown, html = (files[name].decode('utf-8') for name in ('report.md', 'index.html'))
    for text in (markdown, html):
        for phrase in ('PRESENT-80', 'Shared-M', '历史参照', 'FAILED', 'C10 − C7', _RUN_SHA):
            assert phrase in text
    assert '(index.html#method-flow)' in markdown and 'id="method-flow"' in html
    assert 'id="test-results"' not in html and 'id="train-curves"' not in html


def test_device_failure_renders_without_test_results() -> None:
    saved = _saved()
    saved['summary'].update(phase='DEVICE', reason='DEVICE_FAILED', active_cipher=None, kat={})
    html = report.report_files(saved)['index.html']
    assert b'FAILED / DEVICE / DEVICE_FAILED' in html
    assert b'id="test-results"' not in html


@pytest.mark.parametrize('expired', [False, True], ids=['interrupted', 'expired_at_admission'])
def test_reports_after_real_cli_terminal_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expired: bool,
) -> None:
    def interrupt(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        assert not expired
        raise KeyboardInterrupt

    now = datetime(2026, 12, 9, 6 if expired else 0, tzinfo=UTC)
    monkeypatch.setattr(cli, '_execute', interrupt)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(_SOURCE))
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(lambda: 0., lambda: 0., lambda: now))
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_SOURCE))
    recipe = tmp_path / 'config.json'
    recipe.write_text(json.dumps(config.recipe()), encoding='utf-8')
    assert cli.main(['run', '--config', str(recipe), '--root', str(tmp_path),
                     '--run-id', config.RUN_ID, '--deadline-utc', '2026-12-09T05:59:59+00:00']) == 3
    run = tmp_path / 'data' / config.RUN_ID / 'run.json'
    dest = tmp_path / 'result' / config.RUN_ID
    generated = {path.name: path.read_bytes() for path in dest.iterdir()}
    assert set(generated) == {'report.md', 'index.html', 'source.json'}
    binding = json.loads(generated['source.json'])
    assert binding['run_sha256'] == sha256(run.read_bytes()).hexdigest()
    status = b'STOPPED / ADMISSION / DEADLINE' if expired else b'STOPPED / RUNTIME / INTERRUPTED'
    assert status in generated['report.md']


@pytest.mark.parametrize(('path', 'value'), [
    (('schema',), 2.0),
    (('status',), 'RUNNING'),
    (('status',), 'SUCCEEDED'),
    (('run_id',), 'wrong'),
    (('run_ref',), '../run.json'),
    (('run_sha256',), 'F' * 64),
    (('source',), {}),
    (('summary', 'active_slot'), 'cham-c7'),
    (('summary', 'active_panel'), '<script>'),
    (('summary', 'test_admitted'), 1),
    (('summary', 'method'), '<b>forged</b>'),
    (('summary', 'ciphers'), []),
    (('recipe', 'epochs'), 20.0),
    (('recipe', 'count_caps', 'null_words'), False),
    (('counts', 'completed_null_words'), 1),
    (('summary', 'work', 'attempted_fits'), 11),
    (('summary', 'work', 'completed_fits'), 1),
])
def test_rejects_malformed_terminal_binding(path: tuple[str, ...], value: object) -> None:
    saved = _saved()
    _put(saved, path, value)
    with pytest.raises(ValueError):
        report.report_files(saved)


def _metrics(rows: int, correct: int) -> dict[str, object]:
    half = rows // 2
    tp, tn = correct // 2, correct - correct // 2
    return dict(rows=rows, correct=correct, tp=tp, tn=tn, fp=half - tn, fn=half - tp,
                accuracy=correct / rows, positive_recall=tp / half, negative_recall=tn / half,
                bce=.625)


def _results() -> dict[str, object]:
    n = config.SPLIT_ROWS['test']
    radius = sqrt(log(2 * config.CI_FAMILY / .05) / (2 * n))
    c7, c10 = .75, .5
    return {
        'arms': {'c7': _metrics(n, 3 * n // 4), 'c10': _metrics(n, n // 2)},
        'accuracy_intervals': {arm: {'ci_lo': point - radius, 'ci_hi': point + radius,
                                     'radius': radius}
                               for arm, point in (('c7', c7), ('c10', c10))},
        'paired': dict(candidate='c10', baseline='c7', rows=n, wins=0, losses=n // 4,
                       ties=3 * n // 4, difference=c10-c7, radius=2 * radius,
                       ci_lo=c10-c7-2 * radius, ci_hi=c10-c7+2 * radius),
        'decision': dict(alpha=.05, ci_family=config.CI_FAMILY, chance=.5, paired_width=2,
                         criterion='paired_upper_bound_lt_zero', primary='c10-c7',
                         accuracy_advantage_supported={'c7': True, 'c10': False},
                         decline_supported=True),
    }


def _panel(*splits: str) -> dict[str, object]:
    sizes = {s: config.SPLIT_ROWS[s] for s in splits}
    return dict(rows=sum(sizes.values()), split_rows=sizes, state_pair_sha256='c' * 64,
                label_sha256='d' * 64, **{
        split: dict(rows=rows, state_pair_sha256='c' * 64, label_sha256='d' * 64,
                    output_sha256={'c7': 'e' * 64, 'c10': 'f' * 64}, coverage=dict(
                        positive_rows=rows // 2, negative_rows=rows // 2, candidate_rows=rows,
                        prior_endpoint_rejections=0, mask_rejections=0,
                        within_split_endpoint_rejections=0))
        for split, rows in sizes.items()
    })


def _fixture(completed: int) -> dict[str, Any]:
    saved = _saved()
    summary = saved['summary']
    # Public gate receipts in this fixture have a small, artificial denominator.
    kat_blocks = 15
    summary['kat'] = {}
    steps = config.steps_per_fit() // config.EPOCHS
    for cipher in config.CIPHERS[:completed]:
        panel = _panel(*config.SPLIT_ROWS)
        summary['panel_audit'][cipher] = copy.deepcopy(panel)
        summary['ciphers'][cipher] = {'panel_audit': panel, 'test': _results()}
        summary['kat'][cipher] = dict(expected_blocks=kat_blocks, verified_blocks=kat_blocks)
        for rounds in config.ROUNDS:
            slot = f'{cipher}-c{rounds}'
            ref = f'model/{slot}.pt'
            digest = str(rounds)[0] * 64
            curve = [dict(epoch=e, step=e * steps, train_bce=.71 / e)
                     for e in range(1, config.EPOCHS + 1)]
            summary['arms'][slot] = dict(
                parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
                checkpoint_identity=f'{config.METHOD}/{slot}/e20', input_bits=config.INPUT_BITS,
                epochs_completed=config.EPOCHS, train=curve, best_reloaded=True,
                dev=_metrics(config.SPLIT_ROWS['dev'], config.SPLIT_ROWS['dev'] // 2),
                selected=dict(curve[-1], ref=ref, sha256=digest))
            saved['artifacts'][ref] = dict(kind='model', sha256=digest, bytes=400_000)

    if completed == len(config.CIPHERS):
        saved['status'] = 'SUCCEEDED'
        summary.update(phase='COMPLETE', reason='COMPLETE', active_cipher=None, test_admitted=True)
    else:
        active = config.CIPHERS[completed]
        summary['kat'][active] = dict(expected_blocks=kat_blocks, verified_blocks=None)
        summary['active_cipher'] = active
    work = {unit: cap * completed // len(config.CIPHERS)
            for unit, cap in config.work_caps().items()}
    work['kat_blocks'] = kat_blocks * completed
    counts = dict(real_blocks=work['kat_blocks'] + work['suffix_endpoints'], null_words=0,
                  optimizer_updates=completed * 2 * config.steps_per_fit(),
                  forward_rows=sum(work[name] for name in (
                      'train_presentations', 'dev_forward_pairs', 'test_forward_pairs')))
    for phase in _PHASES:
        summary['work'].update({f'{phase}_{unit}': value for unit, value in work.items()})
        saved['counts'].update({f'{phase}_{unit}': value for unit, value in counts.items()})
    return saved


def test_complete_reports_accuracy_intervals_curves_and_checkpoints() -> None:
    saved = _fixture(len(config.CIPHERS))
    before = copy.deepcopy(saved)
    files = report.report_files(saved)
    assert saved == before
    md, html = (files[name].decode('utf-8') for name in ('report.md', 'index.html'))
    for text in (md, html):
        for phrase in ('SIMON64/128', 'SKINNY-64/64', 'SIMECK64/128', 'SPECK64/128', 'CHAM64/128',
                       '75.0000%', '74.3014%', '75.6986%', '-25.0000', '-26.3972', '65,536',
                       '390,800', '7' * 64, '1' * 64, '同一算法'):
            assert phrase in text
    for chart in ('method-flow', 'test-results', 'train-curves'):
        assert f'(index.html#{chart})' in md
        assert f'id="{chart}"' in html
    svg = re.search(r'<svg[^>]+id="test-results".*?</svg>', html, re.DOTALL)
    assert svg is not None
    assert svg[0].count('data-series=') == 10
    assert 'epoch 20 · BCE 0.0355' in html


@pytest.mark.parametrize('status', ['FAILED', 'STOPPED'])
def test_later_interruption_keeps_completed_test_and_partial_curves(status: str) -> None:
    saved = _fixture(1)
    saved['status'] = status
    summary = saved['summary']
    summary.update(phase='TRAIN', reason='INTERRUPTED' if status == 'STOPPED' else 'TRAIN_FAILED',
                   active_slot='skinny-c7', active_panel='train')
    summary['arms']['skinny-c7'] = dict(epochs_completed=1, train=[dict(
        epoch=1, step=config.steps_per_fit() // config.EPOCHS, train_bce=.8125)])
    summary['kat']['skinny']['verified_blocks'] = 15
    summary['panel_audit']['skinny'] = _panel('train', 'dev')
    for phase in _PHASES:
        for field, n in (('kat_blocks', 15), ('suffix_endpoints', 4 * (
                config.SPLIT_ROWS['train'] + config.SPLIT_ROWS['dev'])),
                         ('train_presentations', config.SPLIT_ROWS['train'])):
            summary['work'][f'{phase}_{field}'] += n
        saved['counts'][f'{phase}_real_blocks'] += 15 + 4 * (
            config.SPLIT_ROWS['train'] + config.SPLIT_ROWS['dev'])
        saved['counts'][f'{phase}_optimizer_updates'] += config.steps_per_fit() // config.EPOCHS
        saved['counts'][f'{phase}_forward_rows'] += config.SPLIT_ROWS['train']
    summary['work']['attempted_fits'] += 1
    files = report.report_files(saved)
    md, html = (files[name].decode('utf-8') for name in ('report.md', 'index.html'))
    assert f'{status} / TRAIN / ' in md
    assert '75.0000%' in md and 'TEST 未提交' in md
    assert 'data-series="simon-c7"' in html and 'data-series="skinny-c7"' not in html
    assert 'skinny-c7 · epoch 1 · BCE 0.8125' in html


def test_storage_failure_preserves_only_durable_test_evidence() -> None:
    saved = _fixture(1)
    saved['summary'] = {'reason': 'WRITE_FAILED', 'ciphers': saved['summary']['ciphers']}
    files = report.report_files(saved)
    md, html = (files[name].decode('utf-8') for name in ('report.md', 'index.html'))
    assert '存储失败回退记录保留已提交的 TEST' in md
    assert 'e20 选择与回读记录缺失' in md
    assert '75.0000%' in md and 'data-series="simon-c7"' in html
    assert 'id="train-curves"' not in html
    del saved['artifacts']['model/simon-c7.pt']
    with pytest.raises(ValueError, match='algorithm slots'):
        report.report_files(saved)


def test_partial_test_panel_may_have_only_first_output_digest() -> None:
    saved = _fixture(1)
    summary = saved['summary']
    summary.update(phase='TEST_PANEL', reason='TEST_PANEL_FAILED', active_panel='test',
                   test_admitted=True)
    audit = _panel(*config.SPLIT_ROWS)
    summary['panel_audit']['skinny'] = audit
    _put({'audit': audit}, ('audit', 'test', 'output_sha256'), {'c7': 'e' * 64})
    assert b'data-series="simon-c7"' in report.report_files(saved)['index.html']
    _put({'audit': audit}, ('audit', 'test', 'output_sha256'), {'c10': 'e' * 64})
    with pytest.raises(ValueError, match='panel output slots'):
        report.report_files(saved)


@pytest.mark.parametrize(('path', 'value'), [
    (('summary', 'arms', 'simon-c7', 'checkpoint_identity'), f'{config.METHOD}/simon-c10/e20'),
    (('summary', 'arms', 'simon-c7', 'epochs_completed'), True),
    (('summary', 'arms', 'simon-c7', 'train'), []),
    (('summary', 'arms', 'simon-c7', 'selected', 'sha256'), 'e' * 64),
    (('summary', 'arms', 'simon-c7', 'selected', 'epoch'), 19),
    (('summary', 'arms', 'simon-c7', 'best_reloaded'), 1),
    (('summary', 'arms', 'simon-c7', 'dev', 'bce'), float('inf')),
    (('artifacts', 'model/simon-c10.pt', 'bytes'), config.CHECKPOINT_BYTES + 1),
    (('summary', 'ciphers', 'simon', 'panel_audit', 'rows'), 1),
    (('summary', 'ciphers', 'simon', 'panel_audit', 'train', 'state_pair_sha256'), '8' * 64),
    (('summary', 'ciphers', 'simon', 'test', 'arms', 'c7', 'rows'), 2),
    (('summary', 'ciphers', 'simon', 'test', 'arms', 'c7', 'bce'), float('nan')),
    (('summary', 'ciphers', 'simon', 'test', 'paired', 'wins'), 1),
    (('summary', 'work', 'completed_fits'), 9),
])
def test_rejects_inconsistent_complete_evidence(path: tuple[str, ...], value: object) -> None:
    saved = _fixture(len(config.CIPHERS))
    _put(saved, path, value)
    with pytest.raises(ValueError):
        report.report_files(saved)
