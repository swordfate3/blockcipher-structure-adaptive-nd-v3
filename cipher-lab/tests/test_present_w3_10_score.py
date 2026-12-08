"""Artificial scoring and saved-report checks for the aligned W(3,10) comparison."""
from __future__ import annotations

import ast
import copy
import json
from math import log, sqrt
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_w3_10 import report, score
from numpy.typing import NDArray

_ARMS = ('diff10', 'score3-only', 'joint')
_SLOTS = ('score3', *_ARMS)
_PAIRS = ('joint-score3-only', 'joint-diff10')
_FAMILY = 6


def _labels(rows: int = 64) -> NDArray[np.uint8]:
    return (np.arange(rows, dtype=np.uint32) % 2).astype(np.uint8).reshape(-1, 1)


def _class_logits(labels: NDArray[np.uint8], correct: bool | NDArray[np.bool_]
                  ) -> NDArray[np.float32]:
    expected = np.broadcast_to(np.asarray(correct, dtype=np.bool_), (len(labels),))
    positive = labels[:, 0] == 1
    sign = np.where(expected == positive, 1., -1.)
    return sign.astype(np.float32).reshape(-1, 1)


def _windows() -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    rows = 64
    predicted = np.zeros((rows, 16), dtype=np.uint8)
    actual = predicted.copy()
    actual[0, :2] = 1       # two wrong bits in one wrong window
    actual[1, 5] = 1        # one wrong bit in another window
    actual[2, :] = 1        # all sixteen bits wrong
    return predicted, actual


def _score3_columns() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    labels = _labels()
    predicted = _class_logits(labels, True)
    actual = _class_logits(labels, True)
    actual[0] = _class_logits(labels, False)[0]  # fixed model wins on row 0
    predicted[1] = _class_logits(labels, False)[1]  # fixed model loses on row 1
    return predicted, actual


def _result() -> dict[str, object]:
    labels = _labels()
    predicted, actual = _windows()
    predicted_score3, true_score3 = _score3_columns()
    return score.test(
        labels,
        {
            'diff10': _class_logits(labels, False),
            'score3-only': _class_logits(labels, False),
            'joint': _class_logits(labels, True),
        },
        predicted,
        actual,
        predicted_score3,
        true_score3,
    )


def _radius(rows: int) -> float:
    return sqrt(log(2 * _FAMILY / .05) / (2 * rows))


def _set(record: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    target: dict[str, Any] = record
    for field in path[:-1]:
        target = cast(dict[str, Any], target[field])
    target[path[-1]] = value


def _arms(saved: dict[str, Any]) -> dict[str, Any]:
    return cast(dict[str, Any], cast(dict[str, Any], saved['summary'])['arms'])


def _artifact(slot: str, sha: str) -> tuple[str, dict[str, object]]:
    return f'model/{slot}.pt', {'kind': 'model', 'sha256': sha, 'bytes': 1024}


def _metrics(rows: int = 64) -> dict[str, object]:
    labels = _labels(rows)
    return score.measure(labels, _class_logits(labels, True))


def _saved(test: dict[str, object] | None = None, *, status: str = 'SUCCEEDED',
           phase: str = 'COMPLETE', arms: dict[str, object] | None = None,
           recipe: dict[str, object] | None = None) -> dict[str, Any]:
    shas = {slot: chr(ord('b') + i) * 64 for i, slot in enumerate(_SLOTS)}
    artifacts: dict[str, object] = {}
    fits: dict[str, object] = {}
    for slot in _SLOTS:
        ref, artifact = _artifact(slot, shas[slot])
        artifacts[ref] = artifact
        fit: dict[str, object] = {
            'slot': slot,
            'epochs_completed': 20,
            'fit_attempted': True,
            'fit_completed': True,
            'best_reloaded': True,
            'selected': {'epoch': 20, 'step': 2560, 'train_bce': .4,
                         'ref': ref, 'sha256': shas[slot]},
            'train': [{'epoch': 1, 'step': 128, 'train_bce': .7},
                      {'epoch': 20, 'step': 2560, 'train_bce': .4}],
        }
        if slot in _ARMS:
            fit['dev'] = _metrics()
        fits[slot] = fit
    saved: dict[str, Any] = {
        'schema': 2,
        'run_id': 'synthetic-w3-10',
        'run_ref': 'data/synthetic-w3-10/run.json',
        'run_sha256': 'a' * 64,
        'status': status,
        'summary': {
            'phase': phase,
            'reason': None if status == 'SUCCEEDED' else 'RELOAD_FAILED',
            'test_admitted': status == 'SUCCEEDED' and phase == 'COMPLETE',
            'public_kat': 'PASSED',
            'predictor_source': {'verified': True, 'epoch': 100},
            'arms': arms if arms is not None else fits,
        },
        'recipe': recipe if recipe is not None else {
            'method': 'direct-block-present80-w3-10-v1',
            'cipher': 'PRESENT-80',
            'rounds': 10,
            'key_id': 'K01',
            'epochs': 20,
            'split_rows': {'source_train': 32768, 'train': 32768, 'dev': 8192, 'test': 64},
        },
        'counts': {'completed_forward_rows': 1234},
        'artifacts': artifacts,
    }
    if test is not None:
        cast(dict[str, object], saved['summary'])['test'] = test
    return saved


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


@pytest.mark.parametrize('dtype', [np.uint8, np.float32])
def test_test_returns_three_arms_two_pairs_and_one_window_interval(
    dtype: type[np.uint8] | type[np.float32],
) -> None:
    labels = _labels()
    predicted, actual = _windows()
    predicted_score3, true_score3 = _score3_columns()
    logits = {
        'diff10': _class_logits(labels, False),
        'score3-only': _class_logits(labels, False),
        'joint': _class_logits(labels, True),
    }
    arrays: list[NDArray[Any]] = [labels, *logits.values(),
                                  predicted.astype(dtype), actual.astype(dtype),
                                  predicted_score3, true_score3]
    frozen = [array.copy() for array in arrays]
    for array in arrays:
        array.flags.writeable = False
    values = cast(dict[str, Any], score.test(
        labels, logits, cast(Any, predicted.astype(dtype)),
        cast(Any, actual.astype(dtype)),
        predicted_score3, true_score3,
    ))
    assert set(values) == {'arms', 'paired', 'window', 'decision'}
    assert tuple(values['arms']) == _ARMS
    assert tuple(values['paired']) == _PAIRS
    radius = _radius(64)
    for name in _ARMS:
        arm = values['arms'][name]
        accuracy = arm['accuracy']
        assert arm['ci_lo'] == pytest.approx(max(0., accuracy - radius))
        assert arm['ci_hi'] == pytest.approx(min(1., accuracy + radius))
    for name in _PAIRS:
        pair = values['paired'][name]
        assert set(pair) == {'wins', 'losses', 'ties', 'difference', 'ci_lo', 'ci_hi'}
        assert (pair['wins'], pair['losses'], pair['ties']) == (64, 0, 0)
        assert pair['difference'] == 1.
        assert pair['ci_lo'] == pytest.approx(1. - 2 * radius)
        assert pair['ci_hi'] == 1.
    window = values['window']
    assert window['rows'] == 64
    assert window['total_bits'] == 64 * 16
    assert window['wrong_bits'] == 19
    assert window['wrong_windows'] == 3
    assert window['agreement'] == 61 / 64
    assert window['ci_lo'] == pytest.approx(max(0., 61 / 64 - radius))
    assert window['ci_hi'] == pytest.approx(min(1., 61 / 64 + radius))
    assert len(window['per_bit_correct']) == 16
    assert sum(window['per_bit_correct']) == window['correct_bits']
    assert window['wrong_windows'] <= window['wrong_bits'] <= 16 * window['wrong_windows']
    assert window['groups']['positive']['rows'] == 32
    assert window['groups']['negative']['rows'] == 32
    assert window['groups']['negative']['wrong_bits'] == 18
    assert window['groups']['negative']['wrong_windows'] == 2
    assert window['groups']['positive']['wrong_bits'] == 1
    assert window['groups']['positive']['wrong_windows'] == 1
    raw = window['raw_score3']
    assert raw['predicted']['correct'] == 63
    assert raw['true']['correct'] == 63
    assert raw['comparison'] == {'wins': 1, 'losses': 1, 'ties': 62}
    assert raw['comparison']['wins'] + raw['comparison']['losses'] \
        <= window['wrong_windows']
    decision = values['decision']
    assert decision['alpha'] == .05
    assert decision['ci_family'] == _FAMILY
    assert decision['chance'] == .5
    assert decision['primary_positive'] is True
    assert decision['secondary_positive'] is True
    assert decision['joint_inputs_supported'] is True
    assert decision['score3_benefit_supported'] is True
    assert decision['diff10_benefit_supported'] is True
    assert decision['classification'] == 'JOINT_INPUTS'
    assert json.loads(json.dumps(values, allow_nan=False)) == values
    for actual_array, expected in zip(arrays, frozen, strict=True):
        np.testing.assert_array_equal(actual_array, expected)


def test_paired_rows_offset_exactly_with_one_win_and_one_loss() -> None:
    labels = np.array([[0], [0], [1], [1]], dtype=np.uint8)
    predicted, actual = np.zeros((4, 16), dtype=np.uint8), np.zeros((4, 16), dtype=np.uint8)
    source = _class_logits(labels, True)
    joint = _class_logits(labels, np.array([True, True, False, False]))
    baseline = _class_logits(labels, np.array([True, False, True, False]))
    values = cast(dict[str, Any], score.test(
        labels,
        {'diff10': baseline, 'score3-only': baseline, 'joint': joint},
        predicted, actual, source, source,
    ))
    pair = values['paired']['joint-score3-only']
    assert (pair['wins'], pair['losses'], pair['ties']) == (1, 1, 2)
    assert pair['difference'] == 0.
    assert pair['ci_lo'] < 0 < pair['ci_hi']


def test_decision_separates_primary_secondary_and_joint_evidence() -> None:
    labels = _labels()
    predicted, actual = _windows()
    source = _class_logits(labels, True)

    def result(diff10: bool, score3_only: bool, joint: bool) -> dict[str, object]:
        return score.test(
            labels,
            {'diff10': _class_logits(labels, diff10),
             'score3-only': _class_logits(labels, score3_only),
             'joint': _class_logits(labels, joint)},
            predicted, actual, source, source,
        )

    both = cast(dict[str, Any], result(False, False, True))
    assert both['decision']['classification'] == 'JOINT_INPUTS'
    score3_only = cast(dict[str, Any], result(False, True, True))
    assert score3_only['paired']['joint-score3-only']['ci_lo'] <= 0
    assert score3_only['paired']['joint-diff10']['ci_lo'] > 0
    assert score3_only['decision']['classification'] == 'SCORE3_ONLY'
    assert score3_only['decision']['score3_benefit_supported'] is True
    assert score3_only['decision']['diff10_benefit_supported'] is False
    diff10_only = cast(dict[str, Any], result(True, False, True))
    assert diff10_only['paired']['joint-score3-only']['ci_lo'] > 0
    assert diff10_only['paired']['joint-diff10']['ci_lo'] <= 0
    assert diff10_only['decision']['classification'] == 'DIFF10_ONLY'
    assert diff10_only['decision']['diff10_benefit_supported'] is True
    assert diff10_only['decision']['score3_benefit_supported'] is False
    neither = cast(dict[str, Any], result(True, True, True))
    assert neither['decision']['classification'] == 'INCONCLUSIVE'


def test_identical_score_features_cannot_flip_fixed_hard_decisions() -> None:
    labels = _labels()
    windows = np.zeros((64, 16), dtype=np.uint8)
    correct = _class_logits(labels, True)
    flipped = _class_logits(labels, False)
    with pytest.raises(ValueError, match='identical'):
        score.test(
            labels,
            {'diff10': flipped, 'score3-only': flipped, 'joint': correct},
            windows, windows, correct, flipped,
        )
    # A different finite logit magnitude with the same hard decision is allowed.
    accepted = score.test(
        labels,
        {'diff10': flipped, 'score3-only': flipped, 'joint': correct},
        windows, windows, correct, correct * np.float32(2.) + np.float32(1.),
    )
    accepted_values = cast(dict[str, Any], accepted)
    assert accepted_values['window']['raw_score3']['comparison']['wins'] == 0


@pytest.mark.parametrize('bad', [
    {},
    {'diff10': np.zeros((64, 1), dtype=np.float32),
     'score3-only': np.zeros((64, 1), dtype=np.float32)},
    {'diff10': np.zeros((64, 1), dtype=np.float32),
     'score3-only': np.zeros((64, 1), dtype=np.float32),
     'joint': np.zeros((64, 1), dtype=np.float32),
     'raw-r3': np.zeros((64, 1), dtype=np.float32)},
])
def test_test_rejects_missing_or_extra_downstream_arms(bad: dict[str, NDArray[np.float32]]) -> None:
    labels = _labels()
    windows = np.zeros((64, 16), dtype=np.uint8)
    source = _class_logits(labels, True)
    with pytest.raises(ValueError):
        score.test(labels, bad, windows, windows, source, source)


@pytest.mark.parametrize(('labels', 'windows', 'predicted_score3', 'true_score3'), [
    (np.array([[0], [0], [0]], dtype=np.uint8), np.zeros((3, 16), np.uint8),
     np.zeros((3, 1), np.float32), np.zeros((3, 1), np.float32)),
    (_labels(), np.zeros((64, 15), np.uint8),
     np.zeros((64, 1), np.float32), np.zeros((64, 1), np.float32)),
    (_labels(), np.zeros((64, 16), np.float64),
     np.zeros((64, 1), np.float32), np.zeros((64, 1), np.float32)),
    (_labels(), np.full((64, 16), 2, np.uint8),
     np.zeros((64, 1), np.float32), np.zeros((64, 1), np.float32)),
    (_labels(), np.zeros((64, 16), np.uint8),
     np.zeros((64, 1), np.float64), np.zeros((64, 1), np.float32)),
    (_labels(), np.zeros((64, 16), np.uint8),
     np.zeros((64, 1), np.float32), np.zeros((63, 1), np.float32)),
    (_labels(), np.zeros((64, 16), np.uint8),
     np.full((64, 1), np.nan, np.float32), np.zeros((64, 1), np.float32)),
])
def test_test_rejects_malformed_hard_windows_or_source_columns(
    labels: NDArray[Any], windows: NDArray[Any], predicted_score3: NDArray[Any],
    true_score3: NDArray[Any],
) -> None:
    logits = {'diff10': np.zeros((len(labels), 1), np.float32),
              'score3-only': np.zeros((len(labels), 1), np.float32),
              'joint': np.zeros((len(labels), 1), np.float32)}
    with pytest.raises(ValueError):
        score.test(labels, logits, windows, windows, predicted_score3, true_score3)


def test_full_report_binds_source_denominator_methods_and_six_intervals() -> None:
    saved = _saved(_result())
    before = copy.deepcopy(saved)
    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert all(type(content) is bytes for content in files.values())
    assert json.loads(files['source.json']) == {
        'schema': 1, 'run_id': saved['run_id'], 'run_ref': saved['run_ref'],
        'run_sha256': saved['run_sha256'],
    }
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for expected in ('64', 'TEST 留出配对分母', 'source_train', '绝对预测器',
                         '冻结', '55.6290%', '55.8144%', '不是仅密文协议', 'PASSED',
                         '预测源身份 通过',
                         'Hoeffding', '6 项', 'joint-score3-only', 'joint-diff10',
                         'score3-only', 'diff10', '整窗', '误位', '误窗',
                         '正向联合证据', '100.0000%', str(saved['run_ref']),
                         str(saved['run_sha256']), '0.40000000'):
            assert expected in text, (name, expected)
        assert '未提交' not in text
        assert '证据不一致' not in text
    html = files['index.html'].decode()
    assert 'id="method-flow"' in html
    assert 'id="test-intervals"' in html
    assert html.count('class="interval-row"') == 6
    assert saved == before


@pytest.mark.parametrize('status', ['FAILED', 'STOPPED'])
def test_partial_report_shows_stored_epochs_without_scores(status: str) -> None:
    stale = _result()
    decision = cast(dict[str, object], stale['decision'])
    decision['classification'] = 'STALE_SENTINEL'
    saved = _saved(stale, status=status, phase='FIT')
    files = report.report_files(saved)
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for expected in (status, 'FIT', 'score3', '20', '拟合完成'):
            assert expected in text
        for absent in ('STALE_SENTINEL', 'TEST 留出配对分母', 'id="test-intervals"',
                       '正向联合证据'):
            assert absent not in text


def test_success_without_test_is_missing_not_invalid() -> None:
    saved = _saved(None)
    text = report.report_files(saved)['report.md'].decode()
    assert 'TEST 未提交' in text
    assert 'TEST 证据不一致' not in text
    assert 'id="test-intervals"' not in text


@pytest.mark.parametrize(('path', 'bad'), [
    (('arms', 'joint', 'ci_hi'), .75),
    (('arms', 'joint', 'bce'), 'missing'),
    (('paired', 'joint-score3-only', 'ties'), 63),
    (('paired', 'joint-diff10', 'difference'), .5),
    (('paired', 'joint-score3-only', 'ci_lo'), .5),
    (('decision', 'primary_positive'), False),
    (('decision', 'classification'), 'STALE_SENTINEL'),
    (('window', 'wrong_bits'), 2),
    (('window', 'per_bit_correct'), [0] * 16),
    (('window', 'groups', 'negative', 'rows'), 31),
    (('window', 'raw_score3', 'comparison', 'wins'), 4),
    (('window', 'raw_score3', 'comparison', 'losses'), 3),
])
def test_success_with_internally_conflicting_test_evidence_is_invalid(
    path: tuple[str, ...], bad: object,
) -> None:
    test = copy.deepcopy(_result())
    _set(test, path, bad)
    text = report.report_files(_saved(test))['report.md'].decode()
    assert 'TEST 证据不一致' in text
    assert 'TEST 未提交' not in text
    assert 'TEST 留出配对分母' not in text
    assert 'id="test-intervals"' not in text


def test_mandatory_test_denominator_and_durable_training_evidence_are_required() -> None:
    saved = _saved(_result())
    recipe = cast(dict[str, object], saved['recipe'])
    cast(dict[str, object], recipe['split_rows'])['test'] = 65_536
    assert 'TEST 证据不一致' in report.report_files(saved)['report.md'].decode()

    missing_fit = _saved(_result())
    cast(dict[str, Any], _arms(missing_fit)['score3'])['fit_completed'] = False
    assert 'TEST 证据不一致' in report.report_files(missing_fit)['report.md'].decode()

    missing_reload = _saved(_result())
    cast(dict[str, Any], _arms(missing_reload)['joint'])['best_reloaded'] = False
    assert 'TEST 证据不一致' in report.report_files(missing_reload)['report.md'].decode()

    missing_checkpoint = _saved(_result())
    selected = cast(dict[str, Any], cast(dict[str, Any], _arms(missing_checkpoint)['diff10'])[
        'selected'])
    selected['ref'] = 'model/not-persisted.pt'
    assert 'TEST 证据不一致' in report.report_files(missing_checkpoint)['report.md'].decode()

    missing_dev = _saved(_result())
    del cast(dict[str, Any], _arms(missing_dev)['score3-only'])['dev']
    assert 'TEST 证据不一致' in report.report_files(missing_dev)['report.md'].decode()


def test_missing_optional_metadata_is_not_invented() -> None:
    saved = _saved(_result(), arms={})
    del saved['recipe']
    files = report.report_files(saved)
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        assert 'TEST 证据不一致' in text
        assert '未记录在线 TRAIN BCE' in text
        assert '0.40000000' not in text


@pytest.mark.parametrize(('field', 'bad'), [
    ('run_id', '../private/path'),
    ('run_ref', 'data/synthetic-w3-10/run.json\n../private/path'),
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
