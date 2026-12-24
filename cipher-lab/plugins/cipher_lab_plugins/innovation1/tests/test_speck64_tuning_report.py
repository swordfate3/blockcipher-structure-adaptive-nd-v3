from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from cipher_lab_plugins.innovation1.four_single.speck_tuning_config import TUNING
from cipher_lab_plugins.innovation1.four_single.speck_tuning_report import render


def owner(status: str, summary: dict[str, Any]) -> dict[str, Any]:
    run_id = TUNING.run_id
    return dict(status=status, summary=summary, recipe=TUNING.to_dict(), policy={}, counts={},
                run_id=run_id, run_ref=f'data/{run_id}/run.json', run_sha256='a' * 64)


@pytest.mark.parametrize(('status', 'display'), [('FAILED', 'FAILED'), ('STOPPED', 'STOPPED'),
                                                 ('RUNNING', 'UNKNOWN'), ('UNKNOWN', 'UNKNOWN')])
def test_missing_data_stays_unknown_and_escaped(status: str, display: str) -> None:
    saved = owner(status, {'reason': '<script>alert(1)</script>'})
    frozen = deepcopy(saved)
    files = render(saved)
    assert saved == frozen and set(files) == {'report.md', 'index.html', 'source.json'}
    for key in ('report.md', 'index.html'):
        assert display.encode() in files[key]
        assert b'<script>' not in files[key]
        assert b'&lt;script&gt;' in files[key]
        assert b'TEST result unavailable' in files[key]
    assert b'alert' not in files['source.json']


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_anywhere_rejected(value: float) -> None:
    saved = owner('FAILED', {'pending': [{'lr': value}]})
    with pytest.raises(ValueError):
        render(saved)


def test_success_cannot_invent_missing_saved_data() -> None:
    with pytest.raises(ValueError):
        render(owner('SUCCEEDED', {}))


def test_saved_full_flow_and_partial_curve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from cipher_lab_plugins.innovation1.tests.test_speck64_tuning import KEYS, Harness

    complete = Harness(monkeypatch, tmp_path / 'complete').run()
    assert complete['status'] == 'SUCCEEDED'
    complete.update(run_ref=f'data/{TUNING.run_id}/run.json', run_sha256='a' * 64)
    html = render(complete)['index.html']
    assert html.count(b'<polyline') == 7
    for key in KEYS:
        assert key.encode() in html
    assert b'actual optimizer' in html.lower() and b'AdamW' in html
    assert b'TEST result unavailable' not in html
    partial = Harness(monkeypatch, tmp_path / 'partial', 'registration').run()
    partial.update(run_ref=complete['run_ref'], run_sha256='b' * 64)
    html = render(partial)['index.html']
    assert html.count(b'<polyline') == 1 and b'TEST result unavailable' in html
