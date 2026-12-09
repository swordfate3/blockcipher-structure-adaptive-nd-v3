"""Saved aggregates only; never decode checkpoints or generate labels."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import config as original_config
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import report as original
from cipher_lab_plugins.direct_block.aes128_routed_lstm import config, report
from test_aes128_prediction_frontier_report import _complete, _record

from cipher_lab.artifacts import read_saved


def _lstm_saved(status: str = 'SUCCEEDED') -> dict[str, object]:
    saved = _complete()
    saved['status'] = status
    saved['recipe'] = config.recipe()
    summary = _record(saved['summary'])
    summary.update(method=config.METHOD, model_identity=config.MODEL_IDENTITY)
    for slot, arm in _record(summary['arms']).items():
        _record(arm)['checkpoint_identity'] = f'{config.METHOD}/{slot}/e20'
        _record(_record(saved['artifacts'])[f'model/{slot}.pt'])['bytes'] = 16_102_979
    return saved


@pytest.mark.parametrize('status', [
    'SUCCEEDED', 'STOPPED', 'FAILED', 'ALARM', 'RUNNING', 'UNKNOWN',
])
@pytest.mark.parametrize('field', ['method', 'model_identity'])
@pytest.mark.parametrize('bad', [None, 'MLP'])
def test_all_statuses_refuse_missing_or_wrong_summary_identity(
    status: str, field: str, bad: object,
) -> None:
    saved = _lstm_saved(status)
    _record(saved['summary'])[field] = bad
    for render in (report.report_files, report.validate_complete):
        with pytest.raises(ValueError, match='identity'):
            render(saved)


@pytest.mark.parametrize('status', ['STOPPED', 'SUCCEEDED'])
@pytest.mark.parametrize('bad', [None, 'direct-block-aes128-prediction-frontier-v1/r1-k01/e20',
                                 f'{config.METHOD}/r1-k02/e20', f'{config.METHOD}/r1-k01/e19'])
def test_checkpoint_identity_required_even_for_partial_cells(status: str, bad: object) -> None:
    saved = _lstm_saved(status)
    _record(_record(_record(saved['summary'])['arms'])['r1-k01'])['checkpoint_identity'] = bad
    if status == 'SUCCEEDED':
        with pytest.raises(ValueError, match='eight'):
            report.report_files(saved)
    else:
        text = report.report_files(saved)['report.md'].decode()
        assert 'r1-k01 | 证据无效' in text and '7 / 8' in text


def test_partial_without_arms_cannot_relabel_old_cells() -> None:
    saved = _lstm_saved('FAILED')
    _record(saved['summary'])['arms'] = {}
    text = report.report_files(saved)['report.md'].decode()
    assert '0 / 8' in text and '证据无效' in text
    with pytest.raises(ValueError, match='identity'):
        report.report_files(_complete())


def test_lstm_text_identity_and_actual_size_are_not_the_cap() -> None:
    saved = _lstm_saved()
    before = deepcopy(saved)
    files = report.report_files(saved)
    assert saved == before
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for token in ('LSTM', '32', 'nibble', '300', '4,017,728', '两次', 'hidden',
                      'GF(2)', '末 token', '16,102,979', '33,554,432', config.MODEL_IDENTITY):
            assert token in text
        assert 'MLP' not in text and 'PRESENT 权重' in text
        assert '12 / 65,536' in text and '8 / 8' in text


@pytest.mark.parametrize('size', [0, True, 33_554_433])
def test_model_artifact_limit_is_checked_in_partial(size: object) -> None:
    saved = _lstm_saved('STOPPED')
    _record(_record(saved['artifacts'])['model/r1-k01.pt'])['bytes'] = size
    assert 'r1-k01 | 证据无效' in report.report_files(saved)['report.md'].decode()


@pytest.mark.parametrize('cap', [None, 2**20, True, 33_554_433])
def test_success_recipe_cap_must_match(cap: object) -> None:
    saved = _lstm_saved()
    _record(saved['recipe'])['checkpoint_bytes'] = cap
    with pytest.raises(ValueError, match='checkpoint'):
        report.report_files(saved)


@pytest.mark.parametrize('status', ['STOPPED', 'FAILED'])
@pytest.mark.parametrize('identity', ['both', 'method_only', 'model_only'])
def test_old_default_refuses_explicit_lstm_partial_identity(status: str, identity: str) -> None:
    saved = _lstm_saved(status)
    summary = _record(saved['summary'])
    if status == 'STOPPED':
        slot = 'r1-k01'
        summary['cells'] = {slot: _record(summary['cells'])[slot]}
        summary['arms'] = {slot: _record(summary['arms'])[slot]}
        saved['artifacts'] = {f'model/{slot}.pt': _record(saved['artifacts'])[f'model/{slot}.pt']}
    else:
        summary.update(cells={}, arms={})
        saved.pop('artifacts')
    text = report.report_files(saved)['report.md'].decode()
    assert 'LSTM' in text and ('1 / 8' if status == 'STOPPED' else '0 / 8') in text
    if identity == 'method_only':
        summary.pop('model_identity')
    elif identity == 'model_only':
        summary.pop('method')
    with pytest.raises(ValueError, match='identity'):
        original.report_files(saved)


@pytest.mark.parametrize('summary', [
    {'cells': {}}, {'cells': {}, 'method': original_config.METHOD},
    {'cells': {}, 'model_identity': None},
])
def test_old_default_keeps_legacy_missing_identity_compatible(summary: dict[str, object]) -> None:
    saved = _complete()
    saved.update(status='FAILED', summary=summary)
    saved.pop('artifacts')
    assert '相同轻量字节接线 MLP' in original.report_files(saved)['report.md'].decode()


def test_old_default_and_explicit_defaults_remain_byte_identical() -> None:
    saved = _complete()
    assert original.report_files(saved) == original.report_files(
        saved, title=original._TITLE, flow=original._FLOW,
        model_description='相同轻量字节接线 MLP',
        checkpoint_bytes=original_config.CHECKPOINT_BYTES,
    )


def test_actual_received_old_report_bytes_unchanged() -> None:
    # External historical evidence is read only; no keys, checkpoint decoding, or science.
    workspace = Path('/workspace/blockcipher-structure-adaptive-nd-v3')
    root = workspace / 'runs/received' / original_config.RUN_ID / 'work'
    if not root.is_dir():
        pytest.skip('received historical run unavailable')
    saved = read_saved(root, original_config.RUN_ID)
    rendered = original.report_files(saved)
    for name, raw in rendered.items():
        assert raw == (root / 'result' / original_config.RUN_ID / name).read_bytes()
        assert raw == (Path('/workspace/result') / original_config.RUN_ID / name).read_bytes()
    with pytest.raises(ValueError, match='identity'):
        report.report_files(saved)
