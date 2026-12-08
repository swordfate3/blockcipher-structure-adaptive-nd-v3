"""Artificial scoring and saved-report checks for the R3-screen to R7 benchmark.

No real key, ciphertext, historical weight or scientific fit is read. The report
fixture only imitates the public aggregate snapshot that the owner saves.
"""
from __future__ import annotations

import ast
import copy
import json
from math import log, sqrt
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_r7_screen import report, score
from numpy.typing import NDArray

_ARMS = ('baseline', 'screened')


def _labels(rows: int = 64) -> NDArray[np.uint8]:
    return (np.arange(rows, dtype=np.uint32) % 2).astype(np.uint8).reshape(-1, 1)


def _class_logits(labels: NDArray[np.uint8], correct: bool | NDArray[np.bool_]
                  ) -> NDArray[np.float32]:
    expected = np.broadcast_to(np.asarray(correct, dtype=np.bool_), (len(labels),))
    positive = labels[:, 0] == 1
    sign = np.where(expected == positive, 1., -1.)
    return sign.astype(np.float32).reshape(-1, 1)


def _radius(rows: int) -> float:
    return sqrt(2 * log(40) / rows)


def _result() -> dict[str, object]:
    labels = _labels()
    baseline_correct = np.array([True] * 32 + [False] * 32, dtype=np.bool_)
    return score.test(
        labels,
        _class_logits(labels, baseline_correct),
        _class_logits(labels, True),
    )


def _screening() -> dict[str, object]:
    return {
        'classes': {
            'positive': {'candidates': 17_408, 'correct_endpoints': 34_200,
                         'correct_pairs': 17_000, 'consistent_r7_pairs': 17_000,
                         'baseline_selected': 16_384, 'screened_selected': 16_384,
                         'selected_overlap': 16_200},
            'negative': {'candidates': 17_408, 'correct_endpoints': 34_600,
                         'correct_pairs': 17_200, 'consistent_r7_pairs': 17_200,
                         'baseline_selected': 16_384, 'screened_selected': 16_384,
                         'selected_overlap': 16_250},
        },
        'train_endpoints_sha256': {'baseline': 'b' * 64, 'screened': 'c' * 64},
        'candidate_endpoints_sha256': 'd' * 64,
    }


def _panel_audit() -> dict[str, object]:
    return {
        'key_id': 'K01', 'key_batch_sha256': 'e' * 64, 'split_seed': 2026120812,
        'split_domain': 'cipher-lab/present80/r3-r7-screen/v1',
        'split_rows': {'train': 32_768, 'dev': 64, 'test': 64},
        'train_candidates': 34_816, 'difference': 0xD00000,
        'rounds': 7, 'cipher_bits': 128, 'kat_blocks': 24,
        'split_endpoints_sha256': {'train': 'd' * 64, 'dev': '2' * 64, 'test': '3' * 64},
    }


def _metrics(rows: int = 64) -> dict[str, object]:
    labels = _labels(rows)
    return score.measure(labels, _class_logits(labels, True))


def _work() -> dict[str, int]:
    units = ('fits', 'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
             'frozen_predictor_endpoints', 'reference_r3_blocks', 'direct_r7_blocks',
             'resumed_r7_blocks', 'kat_blocks')
    values: dict[str, int] = {}
    for unit in units:
        values[f'attempted_{unit}'] = 3
        values[f'completed_{unit}'] = 2
    return values


def _arm(*, fitted: bool = True, dev: bool = True) -> dict[str, object]:
    arm: dict[str, object] = {
        'slot': 'baseline', 'epochs_completed': 20 if fitted else 3,
        'fit_attempted': True, 'fit_completed': fitted, 'best_reloaded': fitted,
        'selected': {'epoch': 20, 'step': 2560, 'train_bce': .4,
                     'ref': 'model/baseline.pt', 'sha256': 'f' * 64},
        'train': [{'epoch': 1, 'step': 128, 'train_bce': .7},
                  {'epoch': 20, 'step': 2560, 'train_bce': .4}],
    }
    if dev:
        arm['dev'] = _metrics()
    return arm


def _saved(test: dict[str, object] | None = None, *, status: str = 'SUCCEEDED',
           phase: str = 'COMPLETE', screening: dict[str, object] | None = None,
           panel_audit: dict[str, object] | None = None,
           arms: dict[str, object] | None = None,
           recipe: dict[str, object] | None = None) -> dict[str, Any]:
    baseline, screened = _arm(), _arm()
    screened['slot'] = 'screened'
    fits = {'baseline': baseline, 'screened': screened}
    saved: dict[str, Any] = {
        'schema': 2,
        'run_id': 'fixture-present-r3-r7-screen',
        'run_ref': 'data/fixture-present-r3-r7-screen/run.json',
        'run_sha256': 'a' * 64,
        'status': status,
        'summary': {
            'phase': phase,
            'reason': None if status == 'SUCCEEDED' else 'FIT_FAILED',
            'test_admitted': status == 'SUCCEEDED' and phase == 'COMPLETE',
            'public_kat': 'PASSED',
            'screening': screening if screening is not None else _screening(),
            'panel_audit': panel_audit if panel_audit is not None else _panel_audit(),
            'arms': arms if arms is not None else fits,
            'work': _work(),
        },
        'recipe': recipe if recipe is not None else {
            'method': 'direct-block-present80-r3-r7-screen-v1',
            'cipher': 'PRESENT-80',
            'rounds': 7,
            'key_id': 'K01',
            'epochs': 20,
            'train_candidates': 34_816,
            'split_rows': {'train': 32_768, 'dev': 64, 'test': 64},
            'source_binding': {'predictor': {
                'run_id': 'fixture-absolute-r3', 'ref': 'model/fixture-r3.pt',
                'sha256': '9' * 64, 'checkpoint_identity': 'fixture/r3/e100',
                'rounds': 3, 'slot': 'predicted', 'path_env': 'FIXTURE_R3',
            }},
        },
        'counts': {'completed_forward_rows': 1234, 'attempted_forward_rows': 1300,
                   'completed_real_blocks': 2000, 'attempted_real_blocks': 2100,
                   'completed_optimizer_updates': 5120,
                   'attempted_optimizer_updates': 5120,
                   'completed_null_words': 0, 'attempted_null_words': 0,
                   'wall_elapsed_seconds': 1.5, 'cpu_elapsed_seconds': 1.25},
    }
    if test is not None:
        cast(dict[str, object], saved['summary'])['test'] = test
    return saved


def _set(record: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    target: dict[str, Any] = record
    for field in path[:-1]:
        target = cast(dict[str, Any], target[field])
    target[path[-1]] = value


def test_measure_returns_exact_pair_counts_bce_and_recalls() -> None:
    labels = np.array([[0], [0], [0], [0], [1], [1], [1], [1]], dtype=np.uint8)
    logits = np.array([[-3.], [-1.], [2.], [1.], [-1.], [1.], [2.], [3.]],
                      dtype=np.float32)
    values = score.measure(labels, logits)
    assert set(values) == {'rows', 'correct', 'accuracy', 'bce', 'tp', 'tn', 'fp', 'fn',
                           'positive_recall', 'negative_recall'}
    assert {key: values[key] for key in ('rows', 'correct', 'tp', 'tn', 'fp', 'fn')} == {
        'rows': 8, 'correct': 5, 'tp': 3, 'tn': 2, 'fp': 2, 'fn': 1,
    }
    assert values['accuracy'] == 5 / 8
    assert values['positive_recall'] == 3 / 4
    assert values['negative_recall'] == 2 / 4
    signed = np.where(labels[:, 0] == 1, -logits[:, 0], logits[:, 0])
    assert values['bce'] == pytest.approx(float(np.logaddexp(0., signed).mean()))


@pytest.mark.parametrize(('labels', 'logits'), [
    (np.array([[0], [0], [0]], dtype=np.uint8), np.zeros((3, 1), dtype=np.float32)),
    (np.array([0, 0, 1, 1], dtype=np.uint8), np.zeros((4, 1), dtype=np.float32)),
    (np.array([[0.], [0.], [1.], [1.]], dtype=np.float32),
     np.zeros((4, 1), dtype=np.float32)),
    (np.array([[0], [0], [1], [2]], dtype=np.uint8), np.zeros((4, 1), dtype=np.float32)),
    (np.array([[0], [0], [1], [1]], dtype=np.uint8), np.zeros((4, 1), dtype=np.float64)),
    (np.array([[0], [0], [1], [1]], dtype=np.uint8), np.zeros((3, 1), dtype=np.float32)),
    (np.array([[0], [0], [1], [1]], dtype=np.uint8),
     np.array([[0.], [np.nan], [1.], [2.]], dtype=np.float32)),
    (np.array([[0], [0], [1], [1]], dtype=np.uint8),
     np.array([[0.], [np.inf], [1.], [2.]], dtype=np.float32)),
])
def test_measure_rejects_mismatched_unbalanced_or_nonfinite_rows(
    labels: NDArray[Any], logits: NDArray[Any],
) -> None:
    with pytest.raises(ValueError):
        score.measure(labels, logits)


def test_test_returns_two_arms_and_one_paired_interval() -> None:
    labels = _labels()
    baseline = _class_logits(labels, np.array([True] * 32 + [False] * 32, dtype=np.bool_))
    screened = _class_logits(labels, True)
    frozen = [labels.copy(), baseline.copy(), screened.copy()]
    for array in (labels, baseline, screened):
        array.flags.writeable = False
    values = cast(dict[str, Any], score.test(labels, baseline, screened))
    assert set(values) == {'arms', 'paired', 'decision'}
    assert tuple(values['arms']) == _ARMS
    assert values['arms']['baseline']['correct'] == 32
    assert values['arms']['screened']['correct'] == 64
    paired = values['paired']
    assert set(paired) == {'candidate', 'baseline', 'rows', 'wins', 'losses', 'ties',
                           'difference', 'radius', 'ci_lo', 'ci_hi'}
    assert (paired['candidate'], paired['baseline']) == ('screened', 'baseline')
    assert (paired['rows'], paired['wins'], paired['losses'], paired['ties']) == (64, 32, 0, 32)
    assert paired['difference'] == .5
    assert paired['radius'] == pytest.approx(_radius(64))
    assert paired['ci_lo'] == pytest.approx(max(-1., .5 - _radius(64)))
    assert paired['ci_hi'] == pytest.approx(min(1., .5 + _radius(64)))
    decision = values['decision']
    assert set(decision) == {'alpha', 'ci_family', 'chance', 'paired_width', 'criterion',
                             'primary', 'supported', 'screened_benefit_supported'}
    assert decision['primary'] == 'screened-baseline'
    assert decision['alpha'] == .05
    assert decision['ci_family'] == 1
    assert decision['chance'] == .5
    assert decision['paired_width'] == 2
    assert decision['criterion'] == 'paired_lower_bound_gt_zero'
    assert decision['supported'] is True
    assert decision['screened_benefit_supported'] is True
    assert json.loads(json.dumps(values, allow_nan=False)) == values
    for actual, expected in zip((labels, baseline, screened), frozen, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_paired_rows_offset_exactly_with_one_win_and_one_loss() -> None:
    labels = np.array([[0], [0], [1], [1]], dtype=np.uint8)
    screened = _class_logits(labels, np.array([True, True, False, False]))
    baseline = _class_logits(labels, np.array([True, False, True, False]))
    values = cast(dict[str, Any], score.test(labels, baseline, screened))
    paired = values['paired']
    assert (paired['wins'], paired['losses'], paired['ties']) == (1, 1, 2)
    assert paired['difference'] == 0.
    assert paired['ci_lo'] < 0 < paired['ci_hi']
    assert values['decision']['supported'] is False


@pytest.mark.parametrize(('labels', 'baseline', 'screened'), [
    (_labels(), np.zeros((64, 1), dtype=np.float32), np.zeros((63, 1), dtype=np.float32)),
    (_labels(), np.zeros((64, 1), dtype=np.float64), np.zeros((64, 1), dtype=np.float32)),
    (_labels(), np.zeros((64, 2), dtype=np.float32), np.zeros((64, 1), dtype=np.float32)),
    (np.array([[0], [0], [0]], dtype=np.uint8),
     np.zeros((3, 1), dtype=np.float32), np.zeros((3, 1), dtype=np.float32)),
    (_labels(), np.full((64, 1), np.nan, dtype=np.float32),
     np.zeros((64, 1), dtype=np.float32)),
    (_labels(), np.zeros((64, 1), dtype=np.float32),
     np.full((64, 1), np.inf, dtype=np.float32)),
])
def test_test_rejects_malformed_or_unaligned_columns(
    labels: NDArray[Any], baseline: NDArray[Any], screened: NDArray[Any],
) -> None:
    with pytest.raises(ValueError):
        score.test(labels, baseline, screened)


def test_valid_test_accepts_the_exact_aggregate_and_rejects_conflicts() -> None:
    result = _result()
    assert score.valid_test(result, 64) == result
    assert score.valid_test(result, 32) is None
    assert score.valid_test(result, 0) is None
    assert score.valid_test({**result, 'extra': 1}, 64) is None
    assert score.valid_test({'arms': result['arms']}, 64) is None


def test_valid_test_rejects_paired_counts_impossible_from_class_confusions() -> None:
    both_correct = copy.deepcopy(_result())
    _set(both_correct, ('paired', 'wins'), 1)
    _set(both_correct, ('paired', 'losses'), 1)
    _set(both_correct, ('paired', 'ties'), 62)
    _set(both_correct, ('paired', 'difference'), 0.)
    assert score.valid_test(both_correct, 64) is None

    too_many_wins = copy.deepcopy(_result())
    _set(too_many_wins, ('paired', 'wins'), 33)
    _set(too_many_wins, ('paired', 'losses'), 1)
    _set(too_many_wins, ('paired', 'ties'), 30)
    assert score.valid_test(too_many_wins, 64) is None


@pytest.mark.parametrize(('path', 'bad'), [
    (('arms', 'baseline', 'correct'), 31),
    (('arms', 'screened', 'accuracy'), .5),
    (('arms', 'screened', 'bce'), 'missing'),
    (('paired', 'candidate'), 'baseline'),
    (('paired', 'baseline'), 'screened'),
    (('paired', 'rows'), 63),
    (('paired', 'wins'), 31),
    (('paired', 'ties'), 31),
    (('paired', 'difference'), .25),
    (('paired', 'radius'), .5),
    (('paired', 'ci_lo'), .5),
    (('paired', 'ci_hi'), .5),
    (('decision', 'supported'), False),
    (('decision', 'screened_benefit_supported'), False),
    (('decision', 'criterion'), 'other'),
    (('decision', 'alpha'), .1),
])
def test_valid_test_rejects_tampered_evidence(path: tuple[str, ...], bad: object) -> None:
    result = copy.deepcopy(_result())
    _set(result, path, bad)
    assert score.valid_test(result, 64) is None


def test_full_report_binds_method_screening_digests_and_shared_test() -> None:
    saved = _saved(_result())
    before = copy.deepcopy(saved)
    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert all(type(content) is bytes for content in files.values())
    assert json.loads(files['source.json']) == {
        'schema': 1, 'run_id': saved['run_id'], 'run_ref': saved['run_ref'],
        'run_sha256': saved['run_sha256'],
    }
    radius = _radius(64)
    difference, lo = .5, .5 - radius
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for expected in ('128 位', 'C7 ‖ C7′', '第 4–7 轮', '筛选仅在 TRAIN',
                         '直接七轮', '未筛选', 'K01', '33,153', 'Hoeffding',
                         'screened − baseline', 'screened-baseline',
                         '50.0000%', '100.0000%', f'{difference:+.4%}', f'{lo:+.4%}',
                         '正类（固定差分）', '负类（排除该差分）',
                         '17,408', '34,200', '17,000', '34,600', '17,200',
                         '16,384', '16,200', '16,250', '32,768', '34,816',
                         'b' * 64, 'c' * 64, 'd' * 64, '2' * 64, '3' * 64,
                         'source_binding.predictor.run_id', 'fixture-absolute-r3',
                         'source_binding.predictor.sha256', '9' * 64,
                         'source_binding.predictor.checkpoint_identity', 'fixture/r3/e100',
                         str(saved['run_ref']), str(saved['run_sha256']), 'PASSED', 'DEV',
                         'TEST', '三轮双端全对端点', '七轮一致配对', '重合'):
            assert expected in text, (name, expected)
        assert 'TEST 未提交' not in text
        assert 'TEST 证据不一致' not in text
    markdown = files['report.md'].decode()
    candidate = next(line for line in markdown.splitlines() if 'TRAIN 候选' in line)
    assert '34,816' in candidate and 'd' * 64 in candidate
    assert '32,768' not in candidate
    for label, digest in (('不筛错 TRAIN 选中行', 'b' * 64),
                          ('筛错 TRAIN 选中行', 'c' * 64)):
        selected = [line for line in markdown.splitlines()
                    if line.startswith(f'| {label} |')]
        assert len(selected) == 1
        assert '32,768' in selected[0] and digest in selected[0]
        assert '34,816' not in selected[0]
    html = files['index.html'].decode()
    assert 'id="method-flow"' in html
    assert 'id="screening-coverage"' in html
    assert 'id="test-results"' in html
    assert 'data-arm="baseline"' in html
    assert 'data-arm="screened"' in html
    assert 'data-class="positive"' in html
    assert 'data-class="negative"' in html
    assert saved == before


@pytest.mark.parametrize('status', ['FAILED', 'STOPPED', 'ALARM'])
def test_partial_report_shows_stage_and_available_evidence_without_test_results(
    status: str,
) -> None:
    stale = _result()
    cast(dict[str, object], stale['decision'])['supported'] = 'STALE_SENTINEL'
    saved = _saved(stale, status=status, phase='FIT')
    files = report.report_files(saved)
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for expected in (status, 'FIT', 'FIT_FAILED', '筛选', '正类（固定差分）',
                         'd' * 64, 'DEV', '执行计量', '33,153'):
            assert expected in text, (name, expected)
        for absent in ('STALE_SENTINEL', 'id="test-results"', 'TEST 结果图',
                       'screened − baseline'):
            assert absent not in text
    assert 'TEST 未提交' in files['report.md'].decode()


@pytest.mark.parametrize('fault', ['overlap', 'class_quota'])
def test_success_rejects_infeasible_selection_evidence(fault: str) -> None:
    saved = _saved(_result())
    classes = ('summary', 'screening', 'classes')
    if fault == 'overlap':
        _set(saved, (*classes, 'positive', 'selected_overlap'), 12_000)
    else:
        _set(saved, (*classes, 'positive', 'baseline_selected'), 16_383)
        _set(saved, (*classes, 'negative', 'baseline_selected'), 16_385)
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(saved)


def test_success_requires_test_dev_screening_and_direct_panel_digests() -> None:
    missing_test = _saved(None)
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(missing_test)

    bad_screening = _saved(_result())
    _set(bad_screening, ('summary', 'screening', 'classes', 'positive',
                         'screened_selected'), 99)
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(bad_screening)

    bad_digest = _saved(_result())
    _set(bad_digest, ('summary', 'panel_audit', 'split_endpoints_sha256', 'dev'), 'short')
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(bad_digest)

    bad_dev = _saved(_result())
    del cast(dict[str, Any], cast(dict[str, Any], bad_dev['summary'])['arms']['screened'])['dev']
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(bad_dev)

    bad_rows = _saved(_result())
    _set(bad_rows, ('recipe', 'split_rows', 'test'), 128)
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(bad_rows)

    bad_budget = _saved(_result())
    _set(bad_budget, ('summary', 'screening', 'classes', 'positive',
                      'screened_selected'), 11)
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(bad_budget)

    bad_phase = _saved(_result(), phase='SCORE')
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(bad_phase)


def test_success_with_conflicting_aggregate_is_required_to_be_consistent() -> None:
    test = copy.deepcopy(_result())
    _set(test, ('paired', 'ci_lo'), .75)
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(_saved(test))


def test_success_requires_the_candidate_digest_to_cross_bind_the_panel_audit() -> None:
    saved = _saved(_result())
    _set(saved, ('summary', 'panel_audit', 'split_endpoints_sha256', 'train'), '4' * 64)
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(saved)


def test_success_requires_candidate_rows_to_match_the_class_audit() -> None:
    saved = _saved(_result())
    _set(saved, ('summary', 'panel_audit', 'train_candidates'), 34_817)
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(saved)


@pytest.mark.parametrize(('path', 'bad'), [
    (('classes', 'positive', 'correct_endpoints'), 33_999),
    (('classes', 'positive', 'correct_endpoints'), 34_409),
    (('classes', 'positive', 'consistent_r7_pairs'), 16_999),
    (('classes', 'negative', 'correct_endpoints'), 34_399),
    (('classes', 'negative', 'consistent_r7_pairs'), 17_201),
])
def test_success_rejects_infeasible_endpoint_or_consistency_counts(
    path: tuple[str, ...], bad: int,
) -> None:
    saved = _saved(_result())
    _set(saved, ('summary', 'screening', *path), bad)
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(saved)


def test_success_requires_recipe_fixed_production_counts_when_available() -> None:
    saved = _saved(_result())
    recipe = cast(dict[str, Any], saved['recipe'])
    summary = cast(dict[str, Any], saved['summary'])
    caps = {name.removeprefix('attempted_'): 7 for name in _work()
            if name.startswith('attempted_')}
    recipe['work_caps'] = dict(caps)
    summary['work'] = {f'{status}_{unit}': cap for status in ('attempted', 'completed')
                       for unit, cap in caps.items()}
    files = report.report_files(saved)
    markdown = files['report.md'].decode()
    assert '配方固定' in markdown
    summary['work']['completed_fits'] = 6
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(saved)

    summary['work']['completed_fits'] = caps['fits']
    count_caps = {'real_blocks': 2000, 'null_words': 0, 'optimizer_updates': 5120,
                  'forward_rows': 1234}
    recipe['count_caps'] = dict(count_caps)
    counts = cast(dict[str, Any], saved['counts'])
    for status in ('attempted', 'completed'):
        for kind, cap in count_caps.items():
            counts[f'{status}_{kind}'] = cap
    report.report_files(saved)
    counts['completed_real_blocks'] = 1999
    with pytest.raises(ValueError, match='complete screened PRESENT result required'):
        report.report_files(saved)


@pytest.mark.parametrize(('field', 'bad'), [
    ('run_id', '../private/path'),
    ('run_ref', 'data/fixture-present-r3-r7-screen/run.json\n../private/path'),
    ('run_sha256', {'path': '../private/path'}),
])
def test_report_rejects_malformed_source_without_echoing_it(field: str, bad: object) -> None:
    saved = _saved(_result())
    saved[field] = bad
    with pytest.raises(ValueError, match='^invalid public report provenance$'):
        report.report_files(saved)


def test_scoring_and_report_do_not_import_private_or_model_owners() -> None:
    forbidden = ('torch', 'cipher_lab', 'cipher_lab_plugins.direct_block.data',
                 'cipher_lab_plugins.direct_block.model')
    for module in (score, report):
        assert module.__file__ is not None
        tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or '')
        assert not any(name == item or name.startswith(f'{item}.')
                       for name in imports for item in forbidden)
