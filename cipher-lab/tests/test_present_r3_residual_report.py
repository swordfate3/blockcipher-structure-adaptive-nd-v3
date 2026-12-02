"""Historical aggregation and report binding to the saved terminal."""
import json
from pathlib import Path

import pytest
from cipher_lab_plugins.direct_block.present_r3_residual_stability import config, report


def test_archival_extract() -> None:
    root = next((p / 'runs' / 'received' / config.BASELINE_RUN_ID
                 for p in Path(__file__).resolve().parents if (p / 'runs' / 'received').is_dir()),
                None)
    if root is None:
        pytest.skip('local accepted archive is not mounted')
    run = (root / 'data' / config.BASELINE_RUN_ID / 'run.json').read_bytes()
    receipt = (root / 'verification.json').read_bytes()
    assert config.extract_baseline(run, receipt) == config.baseline()
    with pytest.raises(ValueError, match='digest'):
        config.extract_baseline(run + b' ', receipt)
    with pytest.raises(ValueError, match='digest'):
        config.extract_baseline(run, receipt + b' ')


def test_saved_report() -> None:
    slot = config.SLOTS[0]
    run_id = config.RUN_ID
    ref = f'payload/{slot}.json'
    saved: dict[str, object] = {
        'run_id': run_id, 'run_ref': f'data/{run_id}/run.json', 'run_sha256': '7' * 64,
        'status': 'FAILED', 'recipe': config.recipe(), 'source': {'src/a.py': '8' * 64},
        'summary': {'reason': 'BEST_RELOAD_FAILED', 'arms': {slot: {'fit_ref': ref}}},
        'counts': {'attempted_optimizer_updates': 3, 'completed_optimizer_updates': 2},
        'artifacts': {ref: {'kind': 'payload', 'sha256': '9' * 64, 'bytes': 100}},
        'payloads': {ref: {
            'train': [{'epoch': 1, 'step': 2, 'train_bce': 0.314159}],
            'probes': [{'step': 0, 'rows': 250, 'input_sha256': '1' * 64,
                        'status': 'INVALID', 'reason': 'INVALID_PROBE_NUMERICS',
                        'branches': None, 'grad_rms': None}]}},
    }
    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    page = files['index.html'].decode()
    assert 'method-flow' in page and 'train-bce' in page and '0.314159' in page
    assert 'test-accuracy' not in page
    text = files['report.md'].decode()
    assert 'BEST_RELOAD_FAILED' in text and '原生退出记录 UNKNOWN' in text
    assert 'INVALID_PROBE_NUMERICS' in text and 'INVALID_PROBE_NUMERICS' in page
    assert config.BASELINE_RUN_SHA256 in text and config.BASELINE_RECEIPT_SHA256 in page
    assert 'src/a.py' in page and '9' * 64 in text
    assert json.loads(files['source.json']) == {
        'schema': 1, 'run_id': run_id, 'run_ref': saved['run_ref'],
        'run_sha256': saved['run_sha256'],
    }
    with_exit = report.report_files(saved, native_record=b'4\r\n')
    assert '原生退出记录 RECORDED 4' in with_exit['report.md'].decode()
    assert with_exit['source.json'] == files['source.json']
