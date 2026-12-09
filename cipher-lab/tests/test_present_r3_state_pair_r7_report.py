"""Synthetic contracts for R3 state-pair scoring and saved-evidence reports."""
from __future__ import annotations

import copy
import json
import re
from math import log, sqrt
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import config, report, score


def _aligned(rows: int = 8) -> tuple[score.Bits, score.Floats, score.Floats]:
    labels = np.tile(np.array([[1], [0], [1], [0], [1], [0], [1], [0]], dtype=np.uint8),
                     (rows // 8, 1))
    true = np.tile(np.array([[0], [-1], [-1], [1], [1], [1], [-1], [-1]], dtype=np.float32),
                   (rows // 8, 1))
    predicted = np.tile(np.array([[1], [1], [1], [-1], [1], [1], [1], [-1]], dtype=np.float32),
                        (rows // 8, 1))
    return labels, true, predicted


def _set(record: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    for field in path[:-1]:
        record = record[field]
    record[path[-1]] = value


def test_three_simultaneous_intervals_and_pair_direction() -> None:
    rows = 800
    labels, true, predicted = _aligned(rows)
    actual = score.test(labels, true, predicted)
    r = sqrt(log(120) / (2 * rows))
    assert actual['arms'] == {'true': score.measure(labels, true),
                              'predicted': score.measure(labels, predicted)}
    assert actual['accuracy_intervals'] == {
        'true': {'radius': r, 'ci_lo': .5 - r, 'ci_hi': .5 + r},
        'predicted': {'radius': r, 'ci_lo': .75 - r, 'ci_hi': .75 + r},
    }
    assert actual['paired'] == {
        'baseline': 'true', 'candidate': 'predicted', 'rows': rows,
        'wins': 300, 'losses': 100, 'ties': 400, 'difference': .25,
        'radius': 2 * r, 'ci_lo': .25 - 2 * r, 'ci_hi': .25 + 2 * r,
    }
    assert actual['decision'] == {
        'alpha': .05, 'ci_family': 3, 'chance': .5, 'paired_width': 2,
        'criterion': 'paired_lower_bound_gt_zero', 'primary': 'predicted-true',
        'accuracy_advantage_supported': {'true': False, 'predicted': True},
        'predicted_benefit_supported': True,
    }
    assert score.valid_test(json.loads(json.dumps(actual)), rows) == actual
    assert score.valid_test(actual, rows + 2) is None
    swapped: dict[str, Any] = score.test(labels, predicted, true)
    assert swapped['paired']['wins'] == 100 and swapped['paired']['difference'] == -.25
    assert swapped['decision']['predicted_benefit_supported'] is False
    assert swapped['decision']['accuracy_advantage_supported'] == {'true': True, 'predicted': False}


def test_clipped_intervals_and_inconclusive_positive_difference() -> None:
    labels = np.array([[1], [0]], dtype=np.uint8)
    true = np.array([[-1], [1]], dtype=np.float32)
    predicted = -true
    actual: dict[str, Any] = score.test(labels, true, predicted)
    assert actual['paired']['difference'] == 1.
    assert actual['paired']['ci_hi'] == 1. and actual['paired']['ci_lo'] == -1.
    assert actual['accuracy_intervals']['true']['ci_lo'] == 0.
    assert actual['accuracy_intervals']['predicted']['ci_hi'] == 1.
    assert actual['decision']['predicted_benefit_supported'] is False
    assert actual['decision']['accuracy_advantage_supported']['predicted'] is False
    assert score.valid_test(actual, 2) == actual


def test_rejects_classwise_impossible_discordance_with_plausible_total_counts() -> None:
    # Both models get all positives right and all negatives wrong. Equal aggregate
    # accuracies alone would also permit one win and one loss, but class counts rule it out.
    labels = np.array([[1], [0], [1], [0]], dtype=np.uint8)
    logits = np.ones((4, 1), dtype=np.float32)
    result: dict[str, Any] = score.test(labels, logits, logits)
    result['paired'].update(wins=1, losses=1, ties=2)
    assert score.valid_test(result, 4) is None


@pytest.mark.parametrize(('path', 'bad'), [
    (('extra',), {}),
    (('arms', 'baseline'), {}),
    (('arms', 'true', 'positive_recall'), .1),
    (('arms', 'true', 'bce'), float('nan')),
    (('accuracy_intervals', 'predicted', 'ci_lo'), .75),
    (('accuracy_intervals', 'true', 'ci_hi'), float('inf')),
    (('accuracy_intervals', 'true', 'radius'), .123),
    (('accuracy_intervals', 'true', 'extra'), 1),
    (('paired', 'candidate'), 'true'),
    (('paired', 'rows'), 800.),
    (('paired', 'wins'), 299),
    (('paired', 'losses'), -1),
    (('paired', 'ties'), 401),
    (('paired', 'difference'), .26),
    (('paired', 'ci_lo'), 0.),
    (('decision', 'ci_family'), 3.),
    (('decision', 'paired_width'), True),
    (('decision', 'predicted_benefit_supported'), 1),
    (('decision', 'accuracy_advantage_supported', 'predicted'), False),
])
def test_valid_test_fails_closed(path: tuple[str, ...], bad: object) -> None:
    value: dict[str, Any] = score.test(*_aligned(800))
    _set(value, path, bad)
    assert score.valid_test(value, 800) is None


def test_test_inputs_require_balanced_aligned_binary_columns_and_fp32_logits() -> None:
    labels, true, predicted = _aligned()
    with pytest.raises(ValueError, match='balanced binary'):
        score.test(np.zeros_like(labels), true, predicted)
    with pytest.raises(ValueError, match='FP32'):
        score.test(labels, true.astype(np.float64), predicted)
    with pytest.raises(ValueError, match='FP32'):
        score.test(labels, true, predicted[:-1])
    predicted[0, 0] = np.inf
    with pytest.raises(ValueError, match='FP32'):
        score.test(labels, true, predicted)


def _saved() -> dict[str, Any]:
    split_rows = {'train': 500_000, 'dev': 8_192, 'test': 65_536}
    work_caps = {
        'fits': 2, 'train_presentations': 20_000_000, 'dev_forward_pairs': 16_384,
        'test_forward_pairs': 131_072, 'frozen_predictor_endpoints': 500_000,
        'reference_r3_blocks': 573_728, 'direct_r7_blocks': 0,
        'resumed_r7_blocks': 2_147_456, 'kat_blocks': 24,
    }
    count_caps = {'real_blocks': 2_721_208, 'null_words': 0, 'optimizer_updates': 78_160,
                  'forward_rows': 20_647_456}

    def complete(caps: dict[str, int]) -> dict[str, int]:
        return {f'{phase}_{unit}': amount for phase in ('attempted', 'completed')
                for unit, amount in caps.items()}

    labels, true, predicted = _aligned(split_rows['dev'])
    arms: dict[str, dict[str, Any]] = {}
    for name, logits, start in (('true', true, .7), ('predicted', predicted, .625)):
        train = [{'epoch': epoch, 'step': epoch * 1954, 'train_bce': start / epoch}
                 for epoch in range(1, 21)]
        arms[name] = {
            'slot': name, 'parameters': 1_087_509, 'trainable_parameters': 1_087_234,
            'checkpoint_identity': f'{config.METHOD}/{name}/e20',
            'input_bits': 128, 'epochs_completed': 20, 'fit_attempted': True,
            'fit_completed': True, 'best_reloaded': True, 'train': train,
            'selected': {**train[-1], 'ref': f'model/{name}.pt',
                         'sha256': ('9' if name == 'true' else '8') * 64},
            'dev': score.measure(labels, logits),
            'meter': complete({'optimizer_updates': 39_080, 'forward_rows': 10_000_000}),
        }
    return {
        'status': 'SUCCEEDED', 'run_id': config.RUN_ID,
        'run_ref': f'data/{config.RUN_ID}/run.json', 'run_sha256': 'a' * 64,
        'artifacts': {f'model/{name}.pt': {
            'kind': 'model', 'sha256': arm['selected']['sha256'], 'bytes': 1_000,
        } for name, arm in arms.items()},
        'recipe': {'run_id': config.RUN_ID, 'method': config.METHOD, 'slots': list(score.ARMS),
                   'split_rows': split_rows.copy(), 'work_caps': work_caps,
                   'count_caps': count_caps, 'batch_size': 256, 'epochs': 20,
                   'init_seed': 73, 'order_seed': 20261201, 'dtype': 'FP32',
                   'optimizer': {'name': 'RMSprop'}, 'parameters': 1_087_509},
        'counts': complete(count_caps),
        'summary': {
            'run_id': config.RUN_ID, 'method': config.METHOD,
            'phase': 'COMPLETE', 'public_kat': 'PASSED', 'test_admitted': True,
            'panel_audit': {
                'split_rows': split_rows, 'key_id': 'K01', 'split_seed': 20261209,
                'split_domain': 'fixture/r3-state-pair', 'difference': '0x0000000000d00000',
                'label_boundary': 'r3-state', 'suffix_rounds': [4, 5, 6, 7],
                'anchor_sha256': dict(zip(split_rows, ('1' * 64, '2' * 64, '3' * 64),
                                          strict=True)),
                'mask_sha256': dict(zip(split_rows, ('4' * 64, '5' * 64, '6' * 64), strict=True)),
                'state_pair_sha256': {'train': {'true': '7' * 64, 'predicted': 'c' * 64},
                                      'dev': {'true': 'd' * 64}, 'test': {'true': 'e' * 64}},
            },
            'state_pairing': {'rows': 500_000, 'correct_anchors': 490_000,
                              'consistent_r7_pairs': 490_000, 'positive_rows': 250_000,
                              'negative_rows': 250_000},
            'arms': arms, 'work': complete(work_caps),
            'test': score.test(*_aligned(split_rows['test'])),
        },
    }


def test_reports_actual_evidence_and_exact_public_source_keys() -> None:
    saved = _saved()
    before = copy.deepcopy(saved)
    files = report.report_files(saved)
    assert saved == before
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    for file in ('report.md', 'index.html'):
        text = files[file].decode()
        for evidence in ('a' * 64, '3' * 64, '6' * 64, '7' * 64, '9' * 64,
                         'r3-state', 'fixture/r3-state-pair', 'Shared-M', 'K01', 'RMSprop',
                         'FP32', 'e20', '完整七轮密文对', '500,000', '8,192', '65,536',
                         '490,000', '98.0000%', '250,000', '1,087,509', '1,087,234',
                         '78,160', '2,721,208', '20,647,456', 'TRAIN BCE', '50.0000%',
                         '75.0000%', '24,576', '32,768', '+25.0000', '正类召回', '负类召回'):
            assert evidence in text
        for field in ('bce', 'positive_recall', 'negative_recall'):
            value = saved['summary']['test']['arms']['predicted'][field]
            assert (f'{value:.8g}' if field == 'bce' else f'{value:.4%}') in text
    md, html = files['report.md'].decode(), files['index.html'].decode()
    for name in ('method-flow', 'test-results', 'train-curves'):
        assert f'id="{name}"' in html and f'(index.html#{name})' in md
    assert 'epoch 20 · BCE 0.03125' in html
    assert 'epoch 1 · BCE 0.625' in html
    # The figure itself must show all three actual intervals and move their marks with the data.
    chart = re.search(r'<svg[^>]+id="test-results".*?</svg>', html)
    assert chart is not None
    test = saved['summary']['test']
    for interval in test['accuracy_intervals'].values():
        assert f"[{interval['ci_lo']:.4%}, {interval['ci_hi']:.4%}]" in chart[0]
    paired = test['paired']
    assert f"[{paired['ci_lo'] * 100:+.4f}, {paired['ci_hi'] * 100:+.4f}]" in chart[0]
    assert re.findall(r'<circle[^>]+cx="([\d.]+)"', chart[0]) == ['530.000', '675.000', '602.500']
    labels, true, predicted = _aligned(65_536)
    saved['summary']['test'] = score.test(labels, predicted, true)
    modified_html = report.report_files(saved)['index.html'].decode()
    swapped = re.search(r'<svg[^>]+id="test-results".*?</svg>', modified_html)
    assert swapped is not None
    assert re.findall(r'<circle[^>]+cx="([\d.]+)"', swapped[0]) == [
        '675.000', '530.000', '457.500',
    ]


@pytest.mark.parametrize(('path', 'bad'), [
    (('run_sha256',), 'bad'),
    (('run_ref',), 'data/another/run.json'),
    (('recipe', 'split_rows', 'train'), 100),
    (('recipe', 'method'), 'other-method'),
    (('recipe', 'run_id'), 'other-run'),
    (('recipe', 'slots'), ['predicted', 'true']),
    (('summary', 'method'), 'other-method'),
    (('summary', 'run_id'), 'other-run'),
    (('summary', 'arms', 'predicted', 'checkpoint_identity'), f'{config.METHOD}/true/e20'),
    (('summary', 'arms', 'predicted', 'selected', 'sha256'), 'd' * 64),
    (('artifacts', 'model/predicted.pt', 'sha256'), 'e' * 64),
    (('artifacts', 'model/predicted.pt', 'kind'), 'payload'),
    (('summary', 'test_admitted'), False),
    (('summary', 'public_kat'), 'STARTED'),
    (('summary', 'panel_audit', 'split_rows', 'test'), 8192),
    (('summary', 'panel_audit', 'mask_sha256', 'test'), 'invalid'),
    (('summary', 'panel_audit', 'state_pair_sha256', 'train', 'predicted'), 'invalid'),
    (('summary', 'panel_audit', 'state_pair_sha256', 'train'), {'true': '7' * 64}),
    (('summary', 'panel_audit', 'state_pair_sha256', 'dev'), {'predicted': 'd' * 64}),
    (('summary', 'panel_audit', 'state_pair_sha256', 'test'), 'e' * 64),
    (('summary', 'panel_audit', 'key_id'), 'K02'),
    (('summary', 'panel_audit', 'label_boundary'), 'plaintext'),
    (('summary', 'panel_audit', 'suffix_rounds'), [3, 4, 5, 6]),
    (('summary', 'panel_audit', 'difference'), '0x1'),
    (('summary', 'state_pairing', 'consistent_r7_pairs'), 490_001),
    (('summary', 'state_pairing', 'positive_rows'), 249_999),
    (('summary', 'arms', 'predicted', 'best_reloaded'), False),
    (('summary', 'arms', 'predicted', 'dev', 'accuracy'), .8),
    (('summary', 'arms', 'predicted', 'train'), []),
    (('summary', 'arms', 'predicted', 'selected', 'epoch'), 19),
    (('summary', 'arms', 'predicted', 'trainable_parameters'), 1_200_000),
    (('summary', 'test', 'paired', 'ties'), 1),
    (('summary', 'work', 'completed_kat_blocks'), 23),
    (('counts', 'completed_optimizer_updates'), 78_159),
])
def test_success_rejects_inconsistent_evidence(path: tuple[str, ...], bad: object) -> None:
    saved = _saved()
    _set(saved, path, bad)
    with pytest.raises(ValueError):
        report.report_files(saved)


def test_success_allows_no_optional_state_pair_digest() -> None:
    saved = _saved()
    del saved['summary']['panel_audit']['state_pair_sha256']
    assert b'id="test-results"' in report.report_files(saved)['index.html']


def test_failed_fit_reports_only_saved_partial_evidence() -> None:
    saved = _saved()
    saved['status'] = 'FAILED'
    saved['summary'].update(phase='FIT', reason='FIT_FAILED', test_admitted=False)
    del saved['summary']['panel_audit']
    del saved['summary']['arms']['predicted']
    arm = saved['summary']['arms']['true']
    arm.update(epochs_completed=1, train=arm['train'][:1], fit_completed=False,
               best_reloaded=False)
    del arm['selected'], arm['dev']
    saved['summary']['work']['attempted_fits'] = 1
    saved['summary']['work']['completed_fits'] = 0
    files = report.report_files(saved)
    md, html = files['report.md'].decode(), files['index.html'].decode()
    assert 'FAILED / FIT / FIT_FAILED' in md
    assert 'TEST 未提交或未形成完整结果' in md
    assert '490,000' in md and 'epoch 1 · BCE 0.7' in html
    assert 'epoch 20 · BCE' not in html and 'id="test-results"' not in html
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }


@pytest.mark.parametrize('field', ('state_pairing', 'state_pairing_failure'))
def test_failed_panel_preserves_valid_collision_evidence_and_audit_digests(field: str) -> None:
    saved = _saved()
    saved['status'] = 'FAILED'
    summary = saved['summary']
    summary.update(phase='DEV_PANEL', reason='STATE_COLLISION', test_admitted=False, arms={})
    summary['panel_audit']['state_pair_sha256'] = {'dev': {'true': 'd' * 64}}
    summary[field] = {'state_endpoint_failure': {
        'split': 'dev', 'slot': 'true', 'rows': 8192, 'unique_endpoints': 16_384,
        'prior_split': 'train', 'prior_slot': 'predicted', 'overlapping_endpoints': 3,
        'state_pair_sha256': 'd' * 64, 'private': '<script>do not render</script>',
    }}
    files = report.report_files(saved)
    md = files['report.md'].decode()
    assert '| overlapping_endpoints | 3 |' in md and '| prior_slot | predicted |' in md
    assert 'd' * 64 in md and 'do not render' not in md
    assert b'id="test-results"' not in files['index.html']
    summary[field]['state_endpoint_failure'].update(overlapping_endpoints=16_385,
                                                    prior_slot='<b>bad</b>')
    md = report.report_files(saved)['report.md'].decode()
    assert 'overlapping_endpoints' not in md and '<b>bad</b>' not in md


def test_empty_failure_does_not_invent_metrics() -> None:
    files = report.report_files({
        'status': 'FAILED', 'run_id': 'no-evidence', 'run_ref': 'data/no-evidence/run.json',
        'run_sha256': 'b' * 64,
    })
    assert 'TEST 未提交或未形成完整结果' in files['report.md'].decode()
    assert b'id="test-results"' not in files['index.html']
    assert b'id="train-curves"' not in files['index.html']