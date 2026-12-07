"""Synthetic paired scores and saved-only report fixtures."""
from __future__ import annotations

import json
from math import log, sqrt
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_predicted_window import report, score
from numpy.typing import NDArray


def _logits(bits: list[int]) -> NDArray[np.float32]:
    return (np.array(bits, dtype=np.float32)[:, None] * 2) - 1


def _fixture() -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32],
                        NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
    labels = np.array([[0], [1], [0], [1], [0], [1]], dtype=np.uint8)
    a, b, c = (_logits(bits) for bits in
               ([0, 1, 1, 0, 0, 1], [1, 1, 0, 1, 0, 0], [0, 0, 0, 0, 1, 1]))
    real = np.zeros((6, 32), dtype=np.float32)
    pred = np.zeros((6, 32), dtype=np.uint8)
    pred[1, 0] = pred[2, 0] = pred[2, 16] = pred[4, 31] = 1
    return labels, a, b, c, real, pred


def test_pair_counts_and_window_errors() -> None:
    inputs = _fixture()
    original = [array.copy() for array in inputs]
    for array in inputs:
        array.flags.writeable = False
    values = cast(dict[str, Any], score.test(*inputs))
    assert set(values) == {'arms', 'paired', 'window', 'decision'}
    assert json.loads(json.dumps(values, allow_nan=False)) == values
    arm = values['arms']['A']
    assert {key: arm[key] for key in ('rows', 'correct', 'tp', 'tn', 'fp', 'fn')} == {
        'rows': 6, 'correct': 4, 'tp': 2, 'tn': 2, 'fp': 1, 'fn': 1,
    }
    assert arm['accuracy'] == arm['positive_recall'] == arm['negative_recall'] == 4 / 6
    assert arm['bce'] == pytest.approx(log(1 + np.exp(-1.)) + 1 / 3)
    ba, ca = (values['paired'][name] for name in ('B-A', 'C-A'))
    for pair in (ba, ca):
        assert set(pair) == {'wins', 'losses', 'ties', 'difference', 'ci_lo', 'ci_hi'}
    assert (ba['wins'], ba['losses'], ba['ties'], ba['difference']) == (2, 2, 2, 0)
    assert (ca['wins'], ca['losses'], ca['ties'], ca['difference']) == (1, 2, 3, -1 / 6)
    window = values['window']
    assert (window['correct_bits'], window['total_bits']) == (188, 192)
    assert (window['correct_ends'], window['total_ends']) == (8, 12)
    assert (window['correct_pairs'], window['rows'], window['pair_accuracy']) == (3, 6, .5)
    assert ca['wins'] + ca['losses'] == window['rows'] - window['correct_pairs']
    assert window['per_bit_correct'] == [4, *([6] * 15), 5, *([6] * 14), 5]
    assert window['groups'] == {
        'positive': {'rows': 3, 'bit_errors': 1, 'end_errors': 1, 'pair_errors': 1},
        'negative': {'rows': 3, 'bit_errors': 3, 'end_errors': 3, 'pair_errors': 2},
    }
    assert values['decision']['within_band'] == {'B-A': None, 'C-A': None}
    for actual, expected in zip(inputs, original, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_extreme_finite_fp32_bce_and_hard_ties() -> None:
    maximum = np.finfo(np.float32).max
    labels = np.array([[1.], [0.], [1.], [0.]], dtype=np.float32)
    logits = np.array([[-maximum], [maximum], [-0.], [0.]], dtype=np.float32)
    metrics = score.measure(labels, logits)
    assert metrics['bce'] == pytest.approx((float(maximum) + log(2)) / 2)
    assert (metrics['correct'], metrics['tp'], metrics['tn'], metrics['fp'], metrics['fn']) == (
        1, 1, 0, 2, 1,
    )
    single_class = score.measure(labels[:1], -logits[:1])
    assert single_class['negative_recall'] is None
    assert single_class['bce'] == 0.


def test_refuses_same_window_decision_changes_even_if_they_cancel() -> None:
    labels, a, b, _, real, pred = _fixture()
    c = a.copy()
    c[[0, 3]] *= -1
    assert score.measure(labels, c)['correct'] == score.measure(labels, a)['correct']
    with pytest.raises(ValueError, match='identical windows'):
        score.test(labels, a, b, c, real, pred)
    # Different scores with the same hard decisions on identical inputs are valid.
    score.test(labels, a, b, 2 * a, real, real)


def test_six_hoeffding_bonferroni_intervals_and_band_decision() -> None:
    rows = 65_536
    labels = (np.arange(rows, dtype=np.uint32) % 2).astype(np.uint8).reshape(-1, 1)
    a = labels.astype(np.float32) * 2 - 1
    b = a.copy()
    b[:1024] *= -1
    windows = np.broadcast_to(np.zeros((1, 32), dtype=np.float32), (rows, 32))
    result = cast(dict[str, Any], score.test(labels, a, b, a, windows, windows))
    assert len(json.dumps(result, allow_nan=False).encode()) < 128 * 1024
    radius = sqrt(log(240) / (2 * rows))
    arms, paired, window = result['arms'], result['paired'], result['window']
    entries = [*(arms[name] for name in ('A', 'B', 'C')), paired['B-A'], paired['C-A'], window]
    means = [1., 1. - 1024 / rows, 1., -1024 / rows, 0., 1.]
    for i, (entry, mean) in enumerate(zip(entries, means, strict=True)):
        width = 2 if i in (3, 4) else 1
        assert entry['ci_lo'] == pytest.approx(max(1 - width, mean - width * radius))
        assert entry['ci_hi'] == pytest.approx(min(1., mean + width * radius))
    assert result['decision']['a_above_chance'] is True
    assert result['decision']['within_band'] == {'B-A': False, 'C-A': True}


@pytest.mark.parametrize(('index', 'invalid'), [
    (0, np.zeros((6,), dtype=np.uint8)),
    (0, np.full((6, 1), 2, dtype=np.uint8)),
    (1, np.full((6, 1), np.nan, dtype=np.float32)),
    (2, np.full((6, 1), np.inf, dtype=np.float32)),
    (3, np.zeros((6, 1), dtype=np.float64)),
    (3, np.zeros((5, 1), dtype=np.float32)),
    (4, np.zeros((6, 31), dtype=np.float32)),
    (4, np.full((6, 32), .5, dtype=np.float32)),
    (5, np.full((6, 32), np.nan, dtype=np.float32)),
    (5, np.full((6, 32), 255, dtype=np.uint8)),
])
def test_rejects_invalid_panel(index: int, invalid: NDArray[Any]) -> None:
    inputs: list[NDArray[Any]] = list(_fixture())
    inputs[index] = invalid
    with pytest.raises(ValueError):
        score.test(*inputs)


def test_empty_measure_is_invalid() -> None:
    with pytest.raises(ValueError):
        score.measure(np.empty((0, 1), dtype=np.uint8), np.empty((0, 1), dtype=np.float32))


def _saved(summary: dict[str, object], status: str) -> dict[str, object]:
    return {
        'run_id': 'synthetic-window', 'run_ref': 'data/synthetic-window/run.json',
        'run_sha256': 'e' * 64, 'status': status, 'summary': summary,
        'recipe': {'split_rows': {'train': 34, 'dev': 10, 'test': 6}},
        'counts': {'completed_forward_rows': 123},
    }


def test_report_uses_saved_values_and_binds_source() -> None:
    test = cast(dict[str, Any], score.test(*_fixture()))
    test['arms']['A']['ci_lo'] = .12345  # Distinct from the score function's interval.
    saved = _saved({'phase': 'COMPLETE', 'test_admitted': True, 'test': test,
                    'arms': {'true': {'epochs_completed': 17}}}, 'SUCCEEDED')
    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for expected in ('12.3450%', '188/192', 'B-A', 'C-A', '95%', '17', '34', '123',
                         '探索性判据', '等效带判定不适用',
                         str(saved['run_ref']), str(saved['run_sha256'])):
            assert expected in text
    assert 'id="method-flow"' in files['index.html'].decode()
    assert 'id="test-intervals"' in files['index.html'].decode()
    with pytest.raises(ValueError):
        report.report_files({**saved, 'run_ref': '../other/run.json'})


def test_partial_report_displays_saved_state_and_does_not_fill_missing_test() -> None:
    saved = _saved({'phase': 'DEV', 'reason': 'RELOAD_FAILED', 'test': {},
                    'arms': {'true': {'epochs_completed': 4, 'best_reloaded': True},
                             'predicted': {'train_status': '<script>inject</script>'}},
                    'recovery': {'test': {'arms': {'A': {'accuracy': .99999}}}}}, 'FAILED')
    files = report.report_files(saved)
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for expected in ('FAILED', 'DEV', 'RELOAD_FAILED', 'TEST 未提交', '123'):
            assert expected in text
        for absent in ('99.9999%', '<script>', 'inject', '66.6667%'):
            assert absent not in text
    assert 'id="test-intervals"' not in files['index.html'].decode()


def test_report_ignores_orphan_test_decision() -> None:
    saved = _saved({'phase': 'TEST_SCORE', 'test_admitted': True,
                    'test': {'decision': {'a_above_chance': True}}}, 'FAILED')
    for name, data in report.report_files(saved).items():
        if name != 'source.json':
            text = data.decode()
            assert 'TEST 未提交' in text
            assert '50% 参考条件已满足' not in text
            assert '区间完全位于等效带内' not in text


def _positive_saved() -> dict[str, Any]:
    labels, _, _, _, real, pred = _fixture()
    labels = np.tile(labels, (64, 1))
    logits = labels.astype(np.float32) * 2 - 1
    test = score.test(labels, logits, logits, logits, np.tile(real, (64, 1)),
                      np.tile(pred, (64, 1)))
    saved = _saved({'phase': 'COMPLETE', 'test_admitted': True, 'test': test}, 'SUCCEEDED')
    cast(dict[str, Any], saved['recipe'])['split_rows']['test'] = len(labels)
    return saved


def test_report_shows_valid_positive_decision_and_compact_paired_results() -> None:
    files = report.report_files(_positive_saved())
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for expected in ('50% 参考条件已满足', '区间完全位于等效带内', 'B-A', 'C-A',
                         '+0.0000%', '384', '16.8953%'):
            assert expected in text
        assert 'TEST 未提交' not in text
        assert len(files[name]) < 16 * 1024


@pytest.mark.parametrize(('path', 'bad'), [
    (('status',), 'FAILED'),
    (('summary', 'phase'), 'TEST_SCORE'),
    (('summary', 'test_admitted'), False),
    (('recipe', 'split_rows'), {}),
    (('recipe', 'split_rows', 'test'), 386),
    (('summary', 'test', 'arms', 'B'), {}),
    (('summary', 'test', 'arms', 'C', 'bce'), 'missing'),
    (('summary', 'test', 'arms', 'A', 'ci_lo'), .49),
    (('summary', 'test', 'paired', 'B-A', 'ci_hi'), None),
    (('summary', 'test', 'paired', 'C-A', 'ties'), 383),
    (('summary', 'test', 'window', 'ci_lo'), float('nan')),
    (('summary', 'test', 'decision', 'within_band'), {'B-A': False, 'C-A': True}),
])
def test_report_withholds_test_with_incomplete_or_invalid_evidence(
    path: tuple[str, ...], bad: object,
) -> None:
    saved = _positive_saved()
    target = saved
    for field in path[:-1]:
        target = target[field]
    target[path[-1]] = bad
    files = report.report_files(saved)
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        assert 'TEST 未提交' in text
        assert '50% 参考条件已满足' not in text
        assert '区间完全位于等效带内' not in text
        assert 'id="test-intervals"' not in text


@pytest.mark.parametrize('reason', ['PRIVATE_FIELD_123', '../private/path', {'raw': 'private'}])
def test_report_omits_unrecognized_reason_and_recipe_paths(reason: object) -> None:
    saved = _saved({'phase': 'DEV', 'reason': reason}, 'FAILED')
    cast(dict[str, object], saved['recipe'])['predictor_source'] = {'path': '../private/path'}
    for data in report.report_files(saved).values():
        assert b'PRIVATE_FIELD_123' not in data
        assert b'private' not in data


@pytest.mark.parametrize(('field', 'bad'), [
    ('run_id', '../private/path'),
    ('run_ref', 'data/synthetic-window/run.json\n../private/path'),
    ('run_sha256', {'path': '../private/path'}),
])
def test_report_rejects_malformed_source_without_echoing_it(field: str, bad: object) -> None:
    with pytest.raises(ValueError, match='^invalid public report provenance$'):
        report.report_files({**_positive_saved(), field: bad})
