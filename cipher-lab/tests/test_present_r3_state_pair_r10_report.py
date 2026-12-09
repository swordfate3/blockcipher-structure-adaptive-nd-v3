"""Saved-evidence contracts for the ten-round report and its R7 reference."""
from __future__ import annotations

import copy
import json
import re
from hashlib import sha256
from typing import Any

import pytest
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import report as r7_report
from cipher_lab_plugins.direct_block.present_r3_state_pair_r10 import config, data, report
from test_present_r3_state_pair_r7_report import _saved as r7_saved
from test_present_r3_state_pair_r7_report import _set

_RUN_ID = 'innovation2-present-r3-state-pair-r10-20261209'
_METHOD = 'direct-block-present80-r3-state-pair-r10-v1'
_R7_SHA = '388a9b2150036b45e37b2a3e650e51b8992070b7db9afa5b8563bfc06c778b09'
_R3_TEST_SHA = '71caac2f6b8f24cda7b39d9c190e63a3007e0e3f92d75f65e0ce5b66775649a5'


def _saved() -> dict[str, Any]:
    saved = r7_saved()
    saved['recipe'] = config.recipe()
    summary = saved['summary']
    saved.update(run_id=_RUN_ID, run_ref=f'data/{_RUN_ID}/run.json')
    summary.update(run_id=_RUN_ID, method=_METHOD)
    audit = summary['panel_audit']
    audit.update(suffix_rounds=[4, 5, 6, 7, 8, 9, 10], split_domain=config.DOMAIN,
                 key_batch_sha256=config.KEY_BATCH_SHA256,
                 history={'private_field': '<script>discard</script>'},
                 anchor_sha256=dict(data._ANCHOR_SHA256), mask_sha256=dict(data._MASK_SHA256),
                 state_pair_sha256={split: dict(slots)
                                    for split, slots in data._STATE_PAIR_SHA256.items()})
    pairing = summary['state_pairing']
    pairing['consistent_r10_pairs'] = pairing.pop('consistent_r7_pairs')
    for name, arm in summary['arms'].items():
        arm['checkpoint_identity'] = f'{_METHOD}/{name}/e20'
    return saved


def test_r10_reports_bound_comparison_and_all_three_intervals() -> None:
    saved = _saved()
    before = copy.deepcopy(saved)
    files = report.report_files(saved)
    assert saved == before
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for expected in (_METHOD, 'C10 ‖ C10′', '[4, 5, 6, 7, 8, 9, 10]', '第 4–10 轮',
                         '十轮一致对', '直接十轮块', '78,160', '20,647,456', '2,721,208',
                         '9' * 64, '8' * 64, _R7_SHA, _R3_TEST_SHA, '99.2966%', '99.2950%',
                         '0.032229759', '0.031533523', '-49.2966', '-24.2950', 'C10 − C7',
                         '探索'):
            assert expected in text
        for legacy in ('C7 ‖ C7′', '第 4–7 轮', '七轮一致对', 'resumed_r7_blocks', 'discard'):
            assert legacy not in text
    md, html = files['report.md'].decode(), files['index.html'].decode()
    for name in ('method-flow', 'train-curves', 'test-results'):
        assert f'(index.html#{name})' in md and f'id="{name}"' in html
    assert 'epoch 20 · BCE 0.03125' in html
    chart = re.search(r'<svg[^>]+id="test-results".*?</svg>', html)
    assert chart is not None
    result = saved['summary']['test']
    for name, interval in result['accuracy_intervals'].items():
        assert f'data-series="{name}"' in chart[0]
        assert f"[{interval['ci_lo']:.4%}, {interval['ci_hi']:.4%}]" in chart[0]
        current, old = result['arms'][name], saved['recipe']['r7_reference']['arms'][name]
        assert f"{current['bce'] - old['bce']:+.8g}" in md
    paired = result['paired']
    assert f"[{100 * paired['ci_lo']:+.4f}, {100 * paired['ci_hi']:+.4f}]" in chart[0]


@pytest.mark.parametrize(('path', 'value'), [
    (('recipe', 'rounds'), 7),
    (('summary', 'method'), 'direct-block-present80-r3-state-pair-r7-v1'),
    (('summary', 'panel_audit', 'suffix_rounds'), [4, 5, 6, 7]),
    (('summary', 'panel_audit', 'state_pair_sha256'), {}),
    (('summary', 'state_pairing', 'consistent_r10_pairs'), 490_001),
    (('recipe', 'r7_reference', 'run_id'), _RUN_ID),
    (('recipe', 'r7_reference', 'run_sha256'), 'f' * 64),
    (('recipe', 'r7_reference', 'arms', 'true', 'accuracy'), .99),
    (('recipe', 'r7_reference', 'arms', 'predicted', 'bce'), float('nan')),
    (('recipe', 'r7_reference', 'arms', 'predicted', 'bce'), .032),
    (('recipe', 'r7_reference', 'extra'), 'invalid'),
    (('recipe', 'work_caps', 'resumed_r7_blocks'), 2_147_456.),
    (('summary', 'work', 'completed_resumed_r7_blocks'), 2_147_455),
    (('counts', 'completed_real_blocks'), 2_721_207),
    (('summary', 'arms', 'predicted', 'checkpoint_identity'), f'{_METHOD}/true/e20'),
    (('artifacts', 'model/predicted.pt', 'sha256'), 'd' * 64),
    (('summary', 'test', 'paired', 'wins'), 1),
])
def test_r10_rejects_inconsistent_success(path: tuple[str, ...], value: object) -> None:
    saved = _saved()
    _set(saved, path, value)
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize('path', [
    (field, split) for field in ('anchor_sha256', 'mask_sha256')
    for split in ('train', 'dev', 'test')
] + [
    ('state_pair_sha256', 'train', 'true'), ('state_pair_sha256', 'train', 'predicted'),
    ('state_pair_sha256', 'dev', 'true'), ('state_pair_sha256', 'test', 'true'),
])
def test_r10_rejects_forged_panel_digest(path: tuple[str, ...]) -> None:
    saved = _saved()
    _set(saved, ('summary', 'panel_audit', *path), 'f' * 64)
    with pytest.raises(ValueError):
        report.report_files(saved)


def test_matching_forged_test_digests_do_not_bypass_reference_pin() -> None:
    saved = _saved()
    saved['recipe']['r7_reference']['test_state_pair_sha256'] = 'f' * 64
    saved['summary']['panel_audit']['state_pair_sha256']['test']['true'] = 'f' * 64
    with pytest.raises(ValueError):
        report.report_files(saved)


def test_r10_failed_report_preserves_partial_fit_without_test_comparison() -> None:
    saved = _saved()
    saved['status'] = 'FAILED'
    summary = saved['summary']
    summary.update(phase='FIT', reason='FIT_FAILED', test_admitted=False)
    del saved['recipe']['r7_reference'], summary['arms']['predicted']
    del summary['panel_audit']['anchor_sha256'], summary['panel_audit']['mask_sha256']['dev']
    del summary['panel_audit']['state_pair_sha256']['test']
    arm = summary['arms']['true']
    arm.update(epochs_completed=1, train=arm['train'][:1], fit_completed=False, best_reloaded=False)
    del arm['selected'], arm['dev']
    files = report.report_files(saved)
    md, html = files['report.md'].decode(), files['index.html'].decode()
    assert 'FAILED / FIT / FIT_FAILED' in md and '第 4–10 轮续算块' in md
    assert 'TEST 未提交或未形成完整结果' in md and '十轮一致对' in md
    assert 'epoch 1 · BCE 0.7' in html and 'epoch 20 · BCE' not in html
    assert 'id="test-results"' not in html and _R7_SHA not in md


@pytest.mark.parametrize('failure_key', ('state_pairing', 'state_pairing_failure'))
def test_r10_replay_failure_shows_saved_digest_mismatch(failure_key: str) -> None:
    saved = _saved()
    saved['status'] = 'FAILED'
    summary = saved['summary']
    summary.update(phase='TEST_PANEL', test_admitted=True)
    summary[failure_key] = {'replay_digest_failure': {
        'split': 'test', 'slot': 'true', 'field': 'state_pair_sha256',
        'expected_sha256': _R3_TEST_SHA, 'actual_sha256': 'f' * 64, 'private': '<b>discard</b>',
    }}
    files = report.report_files(saved)
    md = files['report.md'].decode()
    assert f'| expected_sha256 | {_R3_TEST_SHA} |' in md
    assert f'| actual_sha256 | {"f" * 64} |' in md
    assert 'discard' not in md and b'id="test-results"' not in files['index.html']


def test_r7_default_output_bytes() -> None:
    files = r7_report.report_files(r7_saved())
    assert {name: sha256(value).hexdigest() for name, value in files.items()} == {
        'report.md': 'e9c56706437463b4ce88582dd666d6dcdef219ef54592835f60b7ffc286fadf6',
        'index.html': '0c1ccbcc04ed2d17044219f8dabea51e683515dc0e77a7f91a260ba9925c149b',
        'source.json': 'db30ac3d45c8279d5959a8c9c5f5095230e1a2da9492e9769fdf0f9a2ef0faa4',
    }
