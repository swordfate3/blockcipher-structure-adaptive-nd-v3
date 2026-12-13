"""Artificial-only lifecycle: forty slots, strict readback, and deferred TEST admission."""
from __future__ import annotations

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest
import simeck_r3_predicted_pair_fakes as fakes
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import cli, config, score, training

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.execution import Clocks, Meter

_DEADLINE = fakes.DEADLINE.isoformat()
_FLAGGED = f'{config.KEY_IDS[1]}-d4-true'


def _engine(slot: str, updates: list[str], fault: str, root: Path,
            restored: list[str]) -> fakes.FakeEngine:
    corrupt = (lambda: fakes.corrupt_model(root, slot)) if fault == 'tamper' else None
    return fakes.FakeEngine(slot, updates, fault, corrupt, restored)


@pytest.mark.parametrize(
    'fault', ['', 'kat', 'restore', 'tamper', 'dev', 'test'])
def test_owned_fake_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    fakes.install_config(monkeypatch)
    events: dict[str, list[str]] = {}
    log: list[str] = []
    updates: list[str] = []
    restored: list[str] = []
    gates: list[int] = []
    predictors: dict[str, fakes.FakePredictor] = {}
    root = tmp_path

    seen: list[dict[str, object]] = []

    def on_test(provider: fakes.FakePanels) -> None:
        # Record what the gate looks like at the moment a key claims TEST.
        summary = fakes.saved_summary(root)
        arms = cast(dict[str, object], summary['arms'])
        seen.append({'key': provider.key_id, 'admitted': summary['test_admitted'],
                     'active_key': summary['active_key'], 'active_panel': summary['active_panel'],
                     'arms': len(arms), 'updates': len(updates), 'restored': len(restored),
                     'predictors': len(predictors),
                     'test_events': len([item for item in events[provider.key_id]
                                         if item.startswith('test-')])})

    def make_panels(key_id: str, meter: Meter,
                    predict: Callable[[fakes.Floats], fakes.Floats]) -> fakes.FakePanels:
        provider = fakes.FakePanels(key_id, meter, predict, events, fault, log)
        provider.on_test = on_test
        return provider

    def make_predictor(key_id: str) -> fakes.FakePredictor:
        predictor = fakes.FakePredictor()
        predictors[key_id] = predictor
        return predictor

    def make_engine(slot: str, arm: dict[str, object]) -> fakes.FakeEngine:
        engine = _engine(slot, updates, fault if slot == _FLAGGED else '', root, restored)
        arm.update(parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
                   input_bits=config.INPUT_BITS,
                   checkpoint_identity=f'{config.METHOD}/{slot}/e{config.EPOCHS}')
        return engine

    def gate(meter: Meter) -> int:
        snapshot = cast(dict[str, int], meter.snapshot())
        gates.append(snapshot['completed_real_blocks'])
        meter.reserve('real_blocks', config.KAT_BLOCK_LIMIT)
        meter.complete('real_blocks', config.KAT_BLOCK_LIMIT)
        return config.KAT_BLOCK_LIMIT - 1 if fault == 'kat' else config.KAT_BLOCK_LIMIT

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(
            meter, store, summary, kat_blocks=config.KAT_BLOCK_LIMIT, gate=gate,
            make_panels=make_panels, make_predictor=make_predictor, make_engine=make_engine,
            measure=score.measure, score_test=score.test,
            valid_metrics=score.valid_metrics, valid_test=score.valid_test,
        )

    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', fakes.source_identity)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.recipe()), encoding='utf-8')
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(fakes.SOURCE))
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(lambda: 0., lambda: 0., lambda: fakes.NOW))
    args = ['run', '--config', str(path), '--root', str(tmp_path), '--run-id', config.RUN_ID,
            '--deadline-utc', _DEADLINE]
    assert cli.main(args) == (0 if not fault else 4)

    saved = read_saved(tmp_path, config.RUN_ID)
    summary = cast(dict[str, object], saved['summary'])
    counts = cast(dict[str, int], saved['counts'])
    # A sealed failure record is rewritten from the last committed snapshot, so the
    # training-only blocks may be absent there; the success branch below requires them.
    keys = cast(dict[str, object], summary.get('keys', {}))
    arms = cast(dict[str, object], summary.get('arms', {}))
    kat = cast(dict[str, object], summary.get('kat', {}))
    assert 'private provider detail' not in json.dumps(saved)
    report_root = tmp_path / 'result' / config.RUN_ID
    report_source = json.loads((report_root / 'source.json').read_text(encoding='utf-8'))
    raw = (tmp_path / 'data' / config.RUN_ID / 'run.json').read_bytes()
    assert report_source['run_sha256'] == saved['run_sha256'] == sha256(raw).hexdigest()
    html = (report_root / 'index.html').read_text(encoding='utf-8')
    assert 'data-series=' not in html

    # TEST is one global claim: both keys finish their twenty fits, all forty saved
    # weights are strictly restored and all forty DEV aggregates are valid before the
    # first TEST pair is drawn. No per-key run may open this gate on its own.
    expected_claims = 1 if fault == 'test' else (0 if fault else len(config.KEY_IDS))
    assert len(seen) == expected_claims, seen
    for claim in seen:
        assert claim['admitted'] is True
        assert claim['active_key'] == claim['key'] and claim['active_panel'] == 'test'
        assert claim['arms'] == len(config.SLOTS) == 40
        assert claim['updates'] == config.CAPS['optimizer_updates']
        assert claim['restored'] == len(config.SLOTS) == 40
        assert claim['predictors'] == len(config.KEY_IDS)
        assert claim['test_events'] == 0
    arms_by_slot = cast(dict[str, dict[str, object]], summary.get('arms', {}))
    for claim in seen:
        for slot in config.SLOTS:
            assert arms_by_slot[slot]['best_reloaded'] is True
            assert score.valid_metrics(arms_by_slot[slot]['dev'], fakes.ROWS['dev'])

    if not fault:
        assert saved['status'] == 'SUCCEEDED' and summary['phase'] == 'COMPLETE'
        # The success page carries the d-scan and its limits; the FAILED page does not.
        assert 'd-scan' in html and 'r+d 不是 r+d 轮密码的区分' in html
        assert '同钥是硬前提' in html and '预测误差不剔除、不补值' in html
        assert set(arms) == set(config.SLOTS) and len(config.SLOTS) == 40
        assert set(keys) == set(config.KEY_IDS)
        work = cast(dict[str, int], summary['work'])
        assert updates, 'the fake engine must own every update'
        assert len(updates) == config.CAPS['optimizer_updates']
        for prefix in ('attempted', 'completed'):
            for unit, cap in config.work_caps().items():
                assert work[f'{prefix}_{unit}'] == cap, unit
            for unit, expected in config.count_caps().items():
                observed = counts[f'{prefix}_{unit}']
                assert observed == expected, unit
        assert counts['completed_optimizer_updates'] == config.CAPS['optimizer_updates']
        assert counts['completed_forward_rows'] == config.CAPS['forward_rows']
        # One public gate for the whole run, not one per key.
        assert gates == [0]
        assert kat == {'expected_blocks': 22, 'verified_blocks': 22}
        assert work['completed_kat_blocks'] == config.KAT_BLOCK_LIMIT == 22
        assert counts['completed_real_blocks'] == config.CAPS['real_blocks']
        # Every TEST claim happens after both keys' DEV evidence; no per-key early claim.
        first_test = log.index(f'{config.KEY_IDS[0]}:prepare-test')
        last_dev = max(index for index, item in enumerate(log)
                       if item.startswith(f'{config.KEY_IDS[1]}:dev-'))
        assert first_test > last_dev
        # The interval family is the two-key family, never a per-key subset.
        assert '双钥合计 56 项' in html
        # No previous batch's hit counts leak into this batch's wording.
        assert '65494' not in html and '65409' not in html
        assert 'innovation2-routed64-prediction-completion-20261211' in html
        return

    assert saved['status'] == 'FAILED'
    # A record sealed by a corrupt artifact is rewritten from the last committed snapshot, so
    # it may carry no phase at all; only success would set the terminal phase.
    assert summary.get('phase') != 'COMPLETE'
    if fault == 'kat':
        assert keys == {} and arms == {}
        assert len(gates) == 1 and kat['verified_blocks'] is None
        # The gate fails before any provider exists, so no split is ever prepared.
        assert events.get(config.KEY_IDS[0], []) == []
        assert 'test-' not in json.dumps(events)
    else:
        # Whatever the locus, the invariant is the same: the run dies before key 2 admits
        # any TEST pair, so only key 1 can carry test-panel events. A sealed record drops
        # the training blocks, so the admission order is read from the events.
        tested = {key for key, items in events.items()
                  if any(item.startswith('test-') for item in items)}
        assert tested <= {config.KEY_IDS[0]}, tested
        assert 'test-' not in json.dumps(events.get(config.KEY_IDS[1], []))
        if fault == 'test':
            assert 'prepare-test' in events[config.KEY_IDS[0]]
    report = (tmp_path / 'result' / config.RUN_ID / 'report.md').read_text(encoding='utf-8')
    assert 'FAILED' in report
