from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from cipher_lab_plugins.innovation1.present_card_heldout_keys import report

from cipher_lab.artifacts import RunStore, read_saved


@pytest.fixture
def summary() -> dict[str, object]:
    seeds = [26111741, 26111743, 26111745]
    slots = [f's{seed}-{arm}' for seed in seeds for arm in ('fixed-key', 'per-pair-key')]
    sample = {
        'pairs': 131072, 'correct_pairs': 77824, 'accuracy': 0.59375,
        'accuracy_ci95': {'lower': 0.56789, 'upper': 0.62345}, 'bce': 0.69,
        'recall': {'0': 0.625, '1': 0.5625},
        'confusion': {'tn': 40960, 'fp': 24576, 'fn': 28672, 'tp': 36864},
        'by_key': [{'group': i, 'correct_pairs': 1216, 'accuracy': 0.59375, 'bce': 0.69}
                   for i in range(64)],
    }
    pair = {
        'both_correct': 65536, 'per_pair_only_correct': 12288,
        'fixed_only_correct': 12288, 'both_wrong': 40960,
        'accuracy_delta': 0.0, 'accuracy_delta_ci95_simultaneous': {'lower': -0.018, 'upper': 0.02},
        'bce_delta': -0.000321,
        'by_key': [{'group': i, 'accuracy_delta': 0.0, 'bce_delta': -0.000321} for i in range(64)],
    }
    return {
        'arms': {slot: {'selected': {'epoch': 7}, 'epochs_completed': 16,
                       'fit_elapsed_seconds': 1.25} for slot in slots},
        'key_audit': {
            'train': {'unique_keys': 500001, 'sha256': 'a' * 64},
            'dev': {'unique_keys': 32768, 'sha256': 'b' * 64},
            'test': {'unique_keys': 64, 'sha256': 'c' * 64},
            'intersections': {'train_dev': 0, 'train_test': 0, 'dev_test': 0},
        },
        'test': {
            'schema': 1, 'seeds': seeds, 'slots': slots, 'test_keys': 64, 'rows_per_key': 2048,
            'arms': dict.fromkeys(slots, sample), 'paired': dict.fromkeys(map(str, seeds), pair),
            'inference': {'method': 'student-t-key-means-v1', 'df': 63, 'family_alpha': 0.05,
                          'family_size': 3, 'critical_values': {
                              'arm_two_sided': 1.998340542521,
                              'cross_key_one_sided': 2.175742481602,
                              'paired_two_sided': 2.459584073854},
                          'source': 'mpmath 1.3.0 with 70 decimal digits', 'decimal_places': 12},
            'acceptance': {
                'cross_key': {'all_pass': True, 'by_seed': dict.fromkeys(map(str, seeds),
                                                                       {'lower': 0.53,
                                                                        'passed': True})},
                'training_advantage': {'all_pass': False, 'by_seed': dict.fromkeys(
                    map(str, seeds), False)},
            },
            'seed_ranges': dict.fromkeys(('fixed_key_accuracy', 'per_pair_key_accuracy'),
                                        {'min': 0.59375, 'max': 0.59375})
                           | {'accuracy_delta': {'min': 0.0, 'max': 0.0}},
        },
        'private_unrelated_field': 'DO-NOT-RENDER',
    }


def _forbid_io(*args: object, **kwargs: object) -> bytes:
    raise AssertionError('saved report renderer attempted file I/O')


def test_report_is_read_only_and_accepted_by_original_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, summary: dict[str, object],
) -> None:
    run_id = 'artificial-heldout'
    store = RunStore.claim(tmp_path, run_id, output_bytes=2**20,
                           source_supplier=lambda: {'src/example.py': '0' * 64})
    store.finalize({'status': 'SUCCEEDED', 'summary': summary,
                    'counts': {'completed_forward_rows': 786432}})
    saved = read_saved(tmp_path, run_id)
    before = deepcopy(saved)
    with monkeypatch.context() as scoped:
        scoped.setattr(Path, 'open', _forbid_io)
        scoped.setattr('builtins.open', _forbid_io)
        files = report.report_files(saved)
        assert files == report.report_files(saved)
    assert saved == before
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    md, page = (files[key].decode() for key in ('report.md', 'index.html'))
    for text in ('131,072', '56.7890%', '62.3450%', '53.0000%', '59.3750%', '500,001',
                 'a' * 64, '7 / 16', '786,432', '跨钥优势', '未定', '−1.8000', '0.000321',
                 '2.459584073854', 'mpmath 1.3.0', '匿名组', 'ln 2'):
        assert text in md
    assert md.count('| 63 |') == 9  # one row per arm and one per paired comparison
    assert 'DO-NOT-RENDER' not in md + page
    assert '<figure id="flow">' in page
    assert '<figure id="results">' in page
    assert '53.0000%' in page
    assert 'index.html#results' in md
    store.write_report_files(files)
    assert read_saved(tmp_path, run_id) == before


@pytest.mark.parametrize(('audit_status', 'registered'), [
    ('closed', False), ('failed', False), ('failed', True),
])
def test_partial_report_preserves_failed_or_unregistered_audit(
    audit_status: str, registered: bool,
) -> None:
    status = 'STOPPED' if audit_status == 'closed' else 'FAILED'
    reason = 'BEST_RELOAD_REQUIRED' if audit_status == 'closed' else 'TEST_DATA_FAILED'
    saved: dict[str, object] = {
        'run_id': '<script>alert(1)</script>', 'run_ref': 'data/fake/run.json',
        'run_sha256': 'd' * 64, 'status': status,
        'summary': {
            'reason': reason,
            'key_audit': {
                'schema_version': 1, 'data_seed': 20261202,
                'train': {'unique_keys': 500001, 'sha256': 'a' * 64},
                'dev': {'unique_keys': 32768, 'sha256': 'b' * 64},
                'test': {'unique_keys': 64, 'sha256': 'c' * 64} if registered else None,
                'test_status': audit_status,
                'test_groups': {'count': 64, 'rows_per_key': 2048, 'positives_per_key': 1024},
                'intersections': {
                    'train_dev': 0, 'train_test': 0 if registered else None,
                    'dev_test': 0 if registered else None,
                },
                'test_blocks': {'attempted': 24 if registered else 0,
                                'completed': 16 if registered else 0},
            },
        },
    }
    files = report.report_files(saved)
    md, page = (files[key].decode() for key in ('report.md', 'index.html'))
    assert status in md and reason in md
    assert 'TEST 评分未保存' in md
    assert 'TRAIN∩DEV 0' in md
    expected = '0' if registered else '未登记'
    for document in (md, page):
        assert f'TRAIN∩TEST {expected}' in document
        assert f'DEV∩TEST {expected}' in document
        assert f'TEST 面板状态为 `{audit_status}`' in document
    if registered:
        assert '| TEST | 64 |' in md and 'c' * 64 in md
        assert 'TEST 标签块完成 16，尝试 24' in md
    else:
        assert '| TEST | — | — |' in md and 'c' * 64 not in md
        assert 'TEST 标签块完成 0，尝试 0' in md
    assert '<script>' not in page
    assert '&lt;script&gt;' in page
    assert '<figure id="results">' not in page
    assert '## 验收' not in md
