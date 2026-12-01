"""Artificial keyed targets, saved reports and CLI lifecycle checks."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.cube_compare import resources
from cipher_lab_plugins.direct_block.present_r3_key_control import (
    cli,
    config,
    report,
    score,
    training,
)
from cipher_lab_plugins.direct_block.present_r34_transfer import cli as transfer_cli
from cipher_lab_plugins.direct_block.routed_lstm.score import Labels, Logits

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_NS = {'s': 'http://www.w3.org/2000/svg'}
_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')


def _panels() -> tuple[dict[str, Labels], dict[str, Logits], dict[str, Labels]]:
    k01: Labels = np.tile(np.array([0, 1, 1, 0], dtype=np.uint8), (256, 16))
    k02: Labels = 1 - k01
    test = {'K01': k01, 'K02': k02}
    train = {'K01': k01[:2].copy(), 'K02': k02[:2].copy()}
    train['K01'][0, 2::4] = 0  # TRAIN tie goes to zero.
    logits: dict[str, Logits] = {}
    misses = {'k01-s71': 128, 'k02-s71': 64, 'k02-s73': 128, 'k01-s73': 0}
    for slot, (key, _) in config.ARMS.items():
        panel = np.where(test[key], np.float32(2), np.float32(-2))
        panel[:misses[slot]] *= -1
        panel.setflags(write=False)
        logits[slot] = panel
    return train, logits, test


def test_keyed_scoring_and_paired_family() -> None:
    result = cast(dict[str, Any], score.measure(*_panels()))
    assert set(result) == {'arms', 'constant', 'paired'}
    arms, constant, paired = result['arms'], result['constant'], result['paired']
    assert tuple(arms) == config.SLOTS
    assert set(constant) == {'K01', 'K02'}
    assert [arm['accuracy'] for arm in arms.values()] == [.5, .75, .5, 1.]
    assert arms['k02-s71']['correct_blocks'] == 192
    assert arms['k02-s71']['per_bit_correct'] == [192] * 64
    assert tuple(arms['k02-s71']['groups']) == _GROUPS
    assert constant['K01']['per_bit_correct'] == [256, 256, 0, 256] * 16
    assert constant['K01']['train_ones'] == [0, 2, 1, 0] * 16
    assert constant['K01']['train_rows'] == 2
    assert constant['K01']['bce'] == pytest.approx(-(3 * log(5 / 6) + log(.5)) / 4)
    assert constant['K02']['accuracy'] == 1.
    assert set(paired) == {'s71', 's73'}
    radius = sqrt(2 * log(80) / 256)
    for name, delta in (('s71', .25), ('s73', -.5)):
        assert paired[name]['overall'] == pytest.approx({
            'difference': delta, 'ci_lo': delta - radius, 'ci_hi': delta + radius,
        })
        assert paired[name]['bce_difference'] == pytest.approx(-2 * delta)


@pytest.mark.parametrize('defect', ['missing_key', 'extra_key', 'missing_slot', 'test_rows',
                                    'nonbinary', 'uint8', 'fp32', 'nonfinite', 'empty'])
def test_invalid_score_inputs(defect: str) -> None:
    train, logits, test = _panels()
    if defect == 'missing_key':
        del train['K01']
    elif defect == 'extra_key':
        test['K03'] = test['K01']
    elif defect == 'missing_slot':
        del logits['k02-s73']
    elif defect == 'test_rows':
        test['K02'] = test['K02'][:-1]
        for slot in ('k02-s71', 'k02-s73'):
            logits[slot] = logits[slot][:-1]
    elif defect == 'nonbinary':
        test['K02'][0, 0] = 2
    elif defect == 'uint8':
        train['K02'] = train['K02'].astype(np.int8)
    elif defect == 'fp32':
        logits['k01-s73'] = logits['k01-s73'].astype(np.float64)
    elif defect == 'nonfinite':
        logits['k01-s73'] = logits['k01-s73'].copy()
        logits['k01-s73'][0, 0] = np.inf
    elif defect == 'empty':
        train['K01'] = train['K01'][:0]
    with pytest.raises(ValueError):
        score.measure(train, logits, test)


@pytest.fixture
def saved() -> dict[str, Any]:
    return {
        'run_id': 'fixture', 'run_ref': 'data/fixture/run.json', 'run_sha256': 'a' * 64,
        'status': 'SUCCEEDED', 'counts': {'completed_forward_rows': 42},
        'summary': {'method': config.METHOD, 'phase': 'COMPLETE', 'public_kat': 'PASSED',
                    'key_batch_id': config.KEY_BATCH_ID, 'key_batch_sha256': 'b' * 64,
                    'panel': {}, 'runtime': {}, 'preflight': {}, 'arms': {
                        slot: {'epochs_completed': 2, 'best_reloaded': True,
                               'train': [{'epoch': 1, 'train_bce': .75 + .1 * i},
                                         {'epoch': 2, 'train_bce': .137 + .1 * i}]}
                        for i, slot in enumerate(config.SLOTS)
                    }, 'test': score.measure(*_panels())},
    }


def test_saved_report(saved: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    original = deepcopy(saved)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('report must render saved aggregates only')

    with monkeypatch.context() as guard:
        guard.setattr(Path, 'open', forbidden)
        guard.setattr('builtins.open', forbidden)
        guard.setattr(score, 'measure', forbidden)
        files = report.report_files(saved)
    assert saved == original
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
    }
    for name in ('report.md', 'index.html'):
        doc = files[name].decode()
        for text in ('25.0000', '50.0000', 'Hoeffding', '192/256', 'MSB0', '0.137', 'K02', '95%'):
            assert text in doc
        assert '0.50000000' in doc  # TRAIN Jeffreys frequency on the tied K01 bit.
    html = files['index.html'].decode()
    charts = {chart.attrib['id']: chart for chart in map(
        ElementTree.fromstring, re.findall(r'<svg\b.*?</svg>', html, flags=re.DOTALL),
    )}
    curves = charts['train-curves']
    lines = curves.findall('.//s:polyline[@data-arm]', _NS)
    assert [line.attrib['data-arm'] for line in lines] == list(config.SLOTS)
    assert all(len(line.attrib['points'].split()) == 2 for line in lines)
    bars = charts['test-accuracy'].findall('.//s:rect[@data-arm]', _NS)
    assert [bar.attrib['data-arm'] for bar in bars] == [*config.SLOTS, 'K01', 'K02']
    assert [float(bar.attrib['width']) for bar in bars] == [300., 450., 300., 600., 450., 600.]


def test_partial_report_drops_draft_test(saved: dict[str, Any]) -> None:
    saved['status'] = 'STOPPED'
    saved['summary'].update(phase='TEST_FORWARD', reason='WALL_LIMIT')
    del saved['summary']['arms']['k01-s73']
    page = report.report_files(saved)['index.html'].decode()
    assert 'WALL_LIMIT' in page and 'TEST 未提交' in page
    assert 'id="train-curves"' in page and 'id="test-accuracy"' not in page
    assert 'data-arm="k01-s73"' not in page


def test_source_identity_extends_transfer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = transfer_cli.source_identity()
    monkeypatch.setattr(cli, '__file__', str(tmp_path / 'cli.py'))
    expected = dict(original)
    prefix = 'cipher_lab_plugins/direct_block/present_r3_key_control'
    for name in ('__init__', 'cli', 'config', 'data', 'runtime', 'training', 'score', 'report'):
        file = f'{name}.py'
        raw = f'# fixture {name}\n'.encode()
        (tmp_path / file).write_bytes(raw)
        expected[f'{prefix}/{file}'] = sha256(raw).hexdigest()
    assert cli.source_identity() == expected
    assert transfer_cli.source_identity() == original
    (tmp_path / 'runtime.py').unlink()
    with pytest.raises(ArtifactError, match='^SOURCE_UNAVAILABLE$'):
        cli.source_identity()


@pytest.mark.parametrize('stop', [False, True])
def test_native_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                          saved: dict[str, Any], stop: bool) -> None:
    identity = {'fixture/source.py': 'a' * 64}
    monkeypatch.setattr(cli, 'source_identity', lambda: identity)
    monkeypatch.setattr(cli, '_device', lambda: {'fixture': True})
    monkeypatch.setattr(resources, 'working_set_bytes', lambda: 1)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        assert store.source_snapshot() == identity
        assert store._model_slots == frozenset(config.SLOTS)
        assert summary['device'] == {'fixture': True}
        summary.update(saved['summary'])
        if stop:
            arms = summary['arms'] = {config.SLOTS[0]: {'train': [{'epoch': 1, 'train_bce': .2}]}}
            summary.pop('test')
            store.write_snapshot({'counts': meter.snapshot(), 'summary': summary})
            arms[config.SLOTS[0]]['train'].append({'epoch': 2, 'train_bce': .3})
            summary.update(phase='TEST_SCORE', test={'draft': True})
            raise Stopped('WALL_LIMIT')
        store.finalize({'status': 'SUCCEEDED', 'summary': summary, 'counts': meter.snapshot()})

    monkeypatch.setattr(training, 'production', execute)
    clocks = Clocks(wall=lambda: 1., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 100, 100, '2030-01-01T00:01:00+00:00', rss_stop_bytes=1024,
                    output_bytes=2_000_000, real_blocks=1, null_words=0, optimizer_updates=1,
                    forward_rows=1)
    assert cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, clocks) == (3 if stop else 0)
    actual = read_saved(tmp_path, config.RUN_ID)
    assert actual['status'] == ('STOPPED' if stop else 'SUCCEEDED')
    if stop:
        expected_summary = {key: value for key, value in saved['summary'].items()
                            if key not in ('test', 'arms')}
        assert actual['summary'] == {
            **expected_summary, 'phase': 'TEST_SCORE', 'reason': 'WALL_LIMIT', 'retry_count': 0,
            'device': {'fixture': True},
            'arms': {config.SLOTS[0]: {'train': [{'epoch': 1, 'train_bce': .2}]}},
        }
    assert {path.name for path in (tmp_path / 'result' / config.RUN_ID).iterdir()} == {
        'report.md', 'index.html', 'source.json',
    }
