"""Synthetic saved-snapshot checks for the Shared-M expansion report."""
from __future__ import annotations

import copy
import json
from hashlib import sha256
from typing import Any

import pytest
import test_present_r3_r7_screen_resnet_report as resnet_fixture
import test_present_r3_r7_screen_score_report as mlp_fixture
from cipher_lab_plugins.direct_block.present_r3_r7_screen_sharedm_1m import report


def _saved() -> dict[str, Any]:
    saved = mlp_fixture._saved(mlp_fixture._result())
    recipe, summary = saved['recipe'], saved['summary']
    recipe['train_candidates'] = 512_000
    recipe['split_rows']['train'] = 500_000
    recipe['architecture'] = {'model_reference': 'b' * 40, 'nibble_sha256': 'a' * 64}
    for arm in summary['arms'].values():
        arm.update(parameters=1_087_509, trainable_parameters=1_087_234)
    panel = summary['panel_audit']
    panel['train_candidates'] = 512_000
    panel['split_rows']['train'] = 500_000
    old_splits = {'train': '1' * 64, 'dev': '2' * 64, 'test': '3' * 64}
    old_train = {'baseline': '5' * 64, 'screened': '9' * 64}
    recipe['expansion'] = {
        'candidates': 512_000, 'select_per_class': 250_000,
        'append_candidates': 477_184, 'domain': 'fixture/append',
        'panel_sha256': old_splits.copy(), 'train_sha256': old_train.copy(),
    }
    panel['expansion'] = {
        'append_candidates': 477_184, 'append_domain': 'fixture/append',
        'append_endpoints_sha256': '4' * 64, 'old_split_endpoints_sha256': old_splits,
    }
    summary['screening']['expansion'] = {'old_train_endpoints_sha256': old_train}
    for counts in summary['screening']['classes'].values():
        counts.update(candidates=256_000, correct_endpoints=510_000,
                      correct_pairs=254_000, consistent_r7_pairs=254_000,
                      baseline_selected=250_000, screened_selected=250_000,
                      selected_overlap=248_000)
    for model, bce in (('mlp', .8125), ('resnet', .65625)):
        reference = resnet_fixture._reference()
        reference['run_id'] = f'fixture-{model}'
        reference['run_sha256'] = ('6' if model == 'mlp' else '7') * 64
        recipe[f'{model}_reference'] = reference
        reference_arms = recipe[f'{model}_reference']['arms']
        reference_arms['baseline']['bce'] = bce
        reference_arms['screened']['bce'] = bce + .125
    recipe['resnet_reference']['arms']['baseline'] = {
        **summary['test']['arms']['screened'], 'bce': .65625,
    }
    return saved


def test_sharedm_reports_comparisons_coverage_curve_and_provenance() -> None:
    saved = _saved()
    before = copy.deepcopy(saved)
    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for excerpt in ('Shared-M', 'present_card_fresh.model', '一个 logit', 'e20',
                        '完整七轮密文对', '500,000', '512,000', '254,000', '248,000', '477,184',
                        '描述性', '模型结构与 TRAIN', '复用', 'TRAIN BCE', 'fixture-mlp',
                        'fixture-resnet', 'Shared-M BCE', '1,087,509', '1,087,234',
                        '+3.1250 百分点', '-50.0000 百分点', '+37.5000 百分点',
                        '0.8125', '0.9375', '0.65625', '0.78125', '6' * 64, '7' * 64,
                        '1' * 64, '5' * 64, '3' * 64, 'f' * 64, 'b' * 40, 'fixture/append'):
            assert excerpt in text
    assert 'id="train-curves"' in files['index.html'].decode()
    assert 'epoch 20 · BCE 0.4' in files['index.html'].decode()
    assert '](index.html#train-curves)' in files['report.md'].decode()
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    assert saved == before


@pytest.mark.parametrize('key', ['mlp_reference', 'resnet_reference'])
@pytest.mark.parametrize(('path', 'bad'), [
    ((), None),
    (('extra',), 1),
    (('run_id',), 'bad/id'),
    (('run_sha256',), 'bad'),
    (('test_endpoints_sha256',), '8' * 64),
    (('arms', 'extra'), {}),
    (('arms', 'screened', 'rows'), 32),
    (('arms', 'screened', 'accuracy'), .2),
])
def test_success_rejects_invalid_historical_references(
    key: str, path: tuple[str, ...], bad: object,
) -> None:
    saved = _saved()
    mlp_fixture._set(saved, ('recipe', key, *path), bad)
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize('key', ['mlp_reference', 'resnet_reference'])
def test_success_requires_both_references(key: str) -> None:
    saved = _saved()
    del saved['recipe'][key]
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize('path', [
    ('test', 'paired', 'rows'), ('panel_audit', 'split_rows', 'test'),
])
def test_success_rejects_disagreement_with_actual_test_rows(path: tuple[str, ...]) -> None:
    saved = _saved()
    mlp_fixture._set(saved, ('summary', *path), 32)
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize(('path', 'bad'), [
    (('panel_audit', 'expansion', 'old_split_endpoints_sha256', 'train'), '8' * 64),
    (('panel_audit', 'expansion', 'old_split_endpoints_sha256', 'test'), '8' * 64),
    (('panel_audit', 'expansion', 'append_domain'), 'fixture/forged'),
    (('panel_audit', 'expansion', 'append_candidates'), 477_182),
    (('panel_audit', 'expansion', 'append_endpoints_sha256'), 'invalid'),
    (('panel_audit', 'expansion', 'extra'), '8' * 64),
    (('panel_audit', 'split_endpoints_sha256', 'dev'), '8' * 64),
    (('screening', 'expansion', 'old_train_endpoints_sha256', 'baseline'), '8' * 64),
    (('screening', 'expansion', 'old_train_endpoints_sha256', 'screened'), '8' * 64),
])
def test_success_rejects_inconsistent_expansion(path: tuple[str, ...], bad: object) -> None:
    saved = _saved()
    mlp_fixture._set(saved, ('summary', *path), bad)
    with pytest.raises(ValueError, match='expansion'):
        report.report_files(saved)


@pytest.mark.parametrize('path', [
    ('recipe',), ('summary', 'panel_audit'), ('summary', 'screening'),
])
def test_success_requires_expansion(path: tuple[str, ...]) -> None:
    saved = _saved()
    record = saved
    for key in path:
        record = record[key]
    del record['expansion']
    with pytest.raises(ValueError, match='expansion'):
        report.report_files(saved)


def test_success_binds_expansion_to_actual_test() -> None:
    saved = _saved()
    digest = '8' * 64
    saved['summary']['panel_audit']['split_endpoints_sha256']['test'] = digest
    for name in ('mlp_reference', 'resnet_reference'):
        saved['recipe'][name]['test_endpoints_sha256'] = digest
    with pytest.raises(ValueError, match='expansion'):
        report.report_files(saved)


def test_success_rejects_impossible_prefix_overlap() -> None:
    saved = _saved()
    saved['summary']['screening']['classes']['negative']['selected_overlap'] = 247_999
    with pytest.raises(ValueError, match='overlap'):
        report.report_files(saved)


@pytest.mark.parametrize('status', ['FAILED', 'STOPPED', 'ALARM'])
def test_partial_report_keeps_saved_evidence_without_test_comparisons(status: str) -> None:
    saved = _saved()
    saved.update(status=status, recipe={'mlp_reference': {'arms': 'invalid'}})
    saved['summary'].update(phase='FIT', reason='FIT_FAILED', test_admitted=False)
    del saved['summary']['screening']['expansion']
    del saved['summary']['panel_audit']
    del saved['summary']['arms']['screened']
    fit = saved['summary']['arms']['baseline']
    fit.update(epochs_completed=1, fit_completed=False, best_reloaded=False)
    fit['train'] = [fit['train'][0]]
    files = report.report_files(saved)
    md, html = (files[name].decode() for name in ('report.md', 'index.html'))
    assert f'{status} / FIT / FIT_FAILED' in md
    assert 'TEST 未提交或未形成完整结果' in md
    assert '248,000' in md
    assert 'epoch 1 · BCE 0.7' in html
    assert 'epoch 20 · BCE' not in html
    assert 'id="test-results"' not in html
    assert '历史 MLP' not in md and '历史 ResNet' not in md


def test_failure_without_any_summary_still_renders() -> None:
    saved = _saved()
    saved['status'] = 'FAILED'
    del saved['summary']
    del saved['recipe']
    files = report.report_files(saved)
    assert 'TEST 未提交或未形成完整结果' in files['report.md'].decode()
    assert 'id="train-curves"' not in files['index.html'].decode()


@pytest.mark.parametrize(('fixture', 'ok', 'failed', 'source'), [
    (mlp_fixture, (
        '823b408ec521a5fa7d1ac241382414c5dd36a970fb51930358f759a5a20e14de',
        '4d7c99e046643add7ef6b26290441f5adb680766175586923e00900815e58110',
    ), (
        '79799f7651c3b73d949622bae3cbaea79c0768815395cc4b1a273988a8f4ffc3',
        'c2648f93e546cca53cec08ef63e0830370caec4798ef0d42064f4de483dbec41',
    ), 'dd6d80e199749a2485b73f78e42666025269e67a699a72b8a9f5e1b0347d66c1'),
    (resnet_fixture, (
        'dfccf07ff7ad58877411047e3101ff8778d643930ea191344dc8698fc586c856',
        'f817a6ea4f137ef8045d845e1093675eda7aa603730ba7c82664150f98274977',
    ), (
        '3a61acf6151031522b483cf9bbd165d317eba18f2d37f29f8680d84cdecee73f',
        '4e35185e6ed5b2f4ace50335b5469b97b68bb30d707cfbd3a7e52fda27162ea6',
    ), 'c64184baf0f705deb9db8629b5d35368f406a8cc80519dbe02a3aeeb5d73f241'),
])
def test_existing_report_bytes(
    fixture: Any, ok: tuple[str, str], failed: tuple[str, str], source: str,
) -> None:
    options = {'reference': resnet_fixture._reference()} if fixture is resnet_fixture else {}
    for saved, expected in ((fixture._saved(fixture._result(), **options), ok),
                            (fixture._saved(status='FAILED', phase='FIT', **options), failed)):
        files = fixture.report.report_files(saved)
        assert {name: sha256(raw).hexdigest() for name, raw in files.items()} == {
            'report.md': expected[0], 'index.html': expected[1], 'source.json': source,
        }
