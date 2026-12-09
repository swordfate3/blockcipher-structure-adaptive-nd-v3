"""Bind the ten-round report to its saved aggregates and frozen C7 reference."""
from __future__ import annotations

from ..present_r3_r7_screen.report import _public_digest, _record
from ..present_r3_state_pair_r7.report import _R7Reference, _report_files
from ..present_r3_state_pair_r7.score import ARMS, valid_metrics
from . import config


def _reference(saved: dict[str, object]) -> _R7Reference:
    from . import data

    expected = _record(config.recipe()['r7_reference'])
    reference = _record(_record(saved.get('recipe')).get('r7_reference'))
    summary = _record(saved.get('summary'))
    audit = _record(summary.get('panel_audit'))
    for field, pinned in (('anchor_sha256', data._ANCHOR_SHA256),
                          ('mask_sha256', data._MASK_SHA256),
                          ('state_pair_sha256', data._STATE_PAIR_SHA256)):
        if _record(audit.get(field)) != pinned:
            raise ValueError(f'saved R3 {field} does not match the R7 pin')
    test_digest = _public_digest(expected.get('test_state_pair_sha256'))
    run_sha = _public_digest(expected.get('run_sha256'))
    run_id = str(expected['run_id'])
    if (reference != expected or run_sha is None or test_digest is None
            or data._STATE_PAIR_SHA256['test']['true'] != test_digest):
        raise ValueError('saved R7 reference or true TEST R3 digest does not match the pin')
    arms: dict[str, dict[str, object]] = {}
    for name in ARMS:
        metrics = valid_metrics(_record(reference.get('arms')).get(name), config.SPLIT_ROWS['test'])
        if metrics is None:
            raise ValueError('invalid saved R7 TEST aggregate')
        arms[name] = metrics
    return _R7Reference((('run_id', run_id), ('run.json SHA-256', run_sha),
                         ('TEST 真 R3 状态对 SHA-256', test_digest)), arms)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Render only saved and validated public aggregate evidence."""
    reference = _reference(saved) if saved.get('status') == 'SUCCEEDED' else None
    return _report_files(saved, run_id=config.RUN_ID, method=config.METHOD, output_round=10,
                         r7_reference=reference)
