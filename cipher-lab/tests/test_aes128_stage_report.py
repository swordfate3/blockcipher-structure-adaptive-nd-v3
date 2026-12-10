"""Saved-only contracts, including pre-finalize RUNNING and invalid partial evidence."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from aes128_stage_fixtures import metrics, saved_fixture
from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config, report

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, RunStore, _encode, read_saved


def record(value: object) -> dict[str, object]:
    return cast(dict[str, object], value)


def test_complete_running_and_saved_rendering() -> None:
    saved = saved_fixture()
    report.validate_complete(saved)
    saved['status'] = 'SUCCEEDED'
    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    text = files['report.md'].decode()
    html = files['index.html'].decode()
    assert '2 / 2' in text and 'LSTM' in text
    assert 'e20 TRAIN' in text and '在线 TRAIN' in text and '未保存' in text
    assert 'family=2' in text and 'family=256' in text
    for split in ('train', 'dev', 'test'):
        assert f'id="positions-initial_ark-{split}"' in html
        assert 'bit 0' in text and 'bit 127' in text
    assert '96be2c6432e34420254b1f3ea564f32363de4b480fc4903cde771cfe13488ce9' in text
    assert json.loads(files['source.json'])['run_sha256'] == saved['run_sha256']
    private_fields = ('positive_counts', 'label_sha256', 'AES128_KEY_ARCHIVE')
    assert not any(word in text for word in private_fields)


@pytest.mark.parametrize('fault', ['method', 'identity', 'source', 'recipe', 'counts', 'kat',
                                 'key', 'panel', 'target', 'sha', 'size', 'epoch', 'step',
                                 'curve', 'aggregate', 'bce', 'positions', 'old_fields'])
def test_complete_rejects_tampered_evidence(fault: str) -> None:
    saved = saved_fixture()
    summary = record(saved['summary'])
    arm = record(record(summary['arms'])['initial_ark'])
    cell = record(record(summary['cells'])['initial_ark'])
    selected = record(arm['selected'])
    if fault == 'method':
        summary['method'] = 'old'
    elif fault == 'identity':
        summary['model_identity'] = 'old'
    elif fault == 'source':
        summary['source_sha256'] = '0' * 64
    elif fault == 'recipe':
        record(saved['recipe'])['optimizer'] = {}
    elif fault == 'counts':
        record(saved['counts'])['attempted_forward_rows'] = 0
    elif fault == 'kat':
        summary['kat_blocks'] = True
    elif fault == 'key':
        record(summary['key_audit'])['key_batch_sha256'] = '0' * 64
    elif fault == 'panel':
        record(record(cell['panel_audit'])['train'])['plaintext_sha256'] = '0' * 64
    elif fault == 'target':
        arm['checkpoint_identity'] = f'{config.METHOD}/subbytes/e20'
    elif fault == 'sha':
        selected['sha256'] = '0' * 64
    elif fault == 'size':
        record(record(saved['artifacts'])['model/initial_ark.pt'])['bytes'] = 2**25 + 1
    elif fault == 'epoch':
        selected['epoch'] = 19
    elif fault == 'step':
        selected['step'] = 1
    elif fault == 'curve':
        cast(list[object], arm['train']).pop()
    elif fault == 'aggregate':
        record(record(cell['test'])['model'])['correct_bits'] = 0
    elif fault == 'bce':
        value = record(cell['dev'])
        record(value['model'])['bce'] = 0.
        value['bce_gain'] = record(value['constant'])['bce']
    elif fault == 'positions':
        record(record(cell['train'])['model']).pop('positions')
    elif fault == 'old_fields':
        cell.pop('train')
    with pytest.raises(ValueError):
        report.validate_complete(saved)


@pytest.mark.parametrize('status', ['FAILED', 'STOPPED', 'RUNNING', 'SUCCEEDED'])
def test_identity_never_inferred_for_any_status(status: str) -> None:
    saved = saved_fixture()
    saved['status'] = status
    record(saved['summary']).pop('method')
    with pytest.raises(ValueError, match='identity'):
        report.report_files(saved)


def test_partial_only_valid_committed_cells_no_fabrication() -> None:
    saved = saved_fixture()
    saved['status'] = 'STOPPED'
    summary = record(saved['summary'])
    cells = record(summary['cells'])
    cells.pop('subbytes')
    text = report.report_files(saved)['report.md'].decode()
    assert '1 / 2' in text and '未保存' in text
    record(record(cells['initial_ark'])['test'])['bce_gain'] = 100.
    text = report.report_files(saved)['report.md'].decode()
    assert '0 / 2' in text and '证据无效' in text
    assert '0.0000%' not in text


@pytest.mark.parametrize('field,value', [
    ('wall_seconds', 7200), ('cpu_seconds', 7200), ('deadline_utc', None),
    ('deadline_utc', ''), ('deadline_utc', '2026-12-10T12:00:00+08:00'),
    ('rss_stop_bytes', 0), ('output_bytes', 0), ('schema', 1), ('extra', 1),
])
def test_full_policy_rejects_tamper(field: str, value: object) -> None:
    saved = saved_fixture()
    policy = record(saved['policy'])
    if value is None:
        policy.pop(field)
    else:
        policy[field] = value
    with pytest.raises(ValueError):
        report.validate_complete(saved)


def test_same_checkpoint_bytes_for_two_targets_rejected() -> None:
    saved = saved_fixture()
    artifacts = record(saved['artifacts'])
    digest = record(artifacts['model/initial_ark.pt'])['sha256']
    record(artifacts['model/subbytes.pt'])['sha256'] = digest
    arm = record(record(record(saved['summary'])['arms'])['subbytes'])
    record(arm['selected'])['sha256'] = digest
    with pytest.raises(ValueError):
        report.validate_complete(saved)


def test_partial_cell_requires_key_binding_but_empty_admission_does_not() -> None:
    saved = saved_fixture()
    saved['status'] = 'FAILED'
    summary = record(saved['summary'])
    summary.pop('key_audit')
    with pytest.raises(ValueError):
        report.report_files(saved)
    summary['cells'] = {}
    assert '0 / 2' in report.report_files(saved)['report.md'].decode()


def test_real_full_cells_encode_under_original_ceiling(tmp_path: Path) -> None:
    saved = saved_fixture()
    cells = record(saved['summary'])['cells']
    encoded = _encode({'cells': cells})
    assert len(encoded) < _MAX_FAILURE_EVIDENCE == 131072
    for split, rows in config.SPLIT_ROWS.items():
        from cipher_lab_plugins.direct_block.aes128_stage_diagnostic.score import valid_metrics
        assert valid_metrics(metrics(rows), rows), split
    assert deepcopy(json.loads(encoded)) == {'cells': cells}
    from aes128_stage_fixtures import OPAQUE, PIN

    store = RunStore.claim(tmp_path, config.RUN_ID, output_bytes=16 * 2**20,
                           needs_models=True, source_supplier=lambda: dict(PIN))
    for target in config.TARGETS:
        store.write_model(target, target.encode() + b'\0' + OPAQUE)
    summary = record(saved['summary'])
    complete_cells = record(summary['cells'])
    for amount in (1, 2):
        proposed = {t: complete_cells[t] for t in config.TARGETS[:amount]}
        assert len(_encode({'cells': proposed})) < 131072
        store.write_snapshot({**{k: record(saved[k]) for k in ('recipe', 'policy', 'counts')},
                              'summary': {**summary, 'cells': proposed}})
    actual = read_saved(tmp_path, config.RUN_ID)
    assert actual['status'] == 'RUNNING'
    report.validate_complete(actual)
    store.finalize({'status': 'SUCCEEDED'})
    actual = read_saved(tmp_path, config.RUN_ID)
    files = report.report_files(actual)
    store.write_report_files(files)
    assert actual['summary'] == saved['summary']
    assert (tmp_path / 'result' / config.RUN_ID / 'index.html').is_file()
    print(f'full_cells_encoded_bytes={len(encoded)}; ceiling=131072; durable_two_cells=PASS')
