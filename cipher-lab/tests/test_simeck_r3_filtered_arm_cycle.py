"""Lifecycle over the normal owner with artificial keys, predictor, cipher and engine."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from math import ceil
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import simeck_r3_filtered_arm_fakes as fakes
import torch
from cipher_lab_plugins.direct_block.fit import seeded_order
from cipher_lab_plugins.direct_block.simeck_r3_filtered_arm import (
    audit,
    cli,
    config,
    data,
    report,
    score,
    training,
)
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import data as base
from plugin_isolation import forbidden
from simeck_r3_predicted_pair_fakes import DEADLINE

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.execution import Meter

_FLAGGED = 'k02-d16-predicted-correct'
_SOURCE = {f'plugins/{cli.__package__.replace(".", "/")}/report.py': 'a' * 64}


class FakeEngine:
    def __init__(self, slot: str, arm: dict[str, object], fault: str, restored: list[str]) -> None:
        self.slot, self.fault, self.restored = slot, fault, restored
        arm.update(parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
                   input_bits=config.INPUT_BITS,
                   checkpoint_identity=f'{config.METHOD}/{slot}/e{config.EPOCHS}')
        self.payload = f'fake weights for {slot}'.encode('ascii')
        self.batches: list[int] = []
        self.train_words: list[base.Words] = []
        self.updates = 0

    def train_forward(self, inputs: base.Floats) -> Callable[[base.Labels], float]:
        self.batches.append(len(inputs))
        self.train_words.append(base._unpack(inputs[:, :64]))
        return lambda labels: .6

    def update(self) -> None:
        self.updates += 1

    def predict(self, inputs: base.Floats) -> base.Floats:
        assert self.slot in self.restored
        if self.slot == _FLAGGED and self.fault == 'dev':
            raise ValueError('private fixture detail')
        return np.zeros((len(inputs), 1), dtype=np.float32)

    def dump(self) -> bytes:
        return self.payload

    def restore(self, raw: bytes) -> None:
        assert raw == self.payload
        if self.slot == _FLAGGED and self.fault == 'restore':
            raise ValueError('private fixture detail')
        self.restored.append(self.slot)


def _cycle_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    fakes.artificial_archive(tmp_path, monkeypatch)
    for name in ('__init__', 'step', 'zero_grad'):
        monkeypatch.setattr(torch.optim.RMSprop, name, forbidden)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(_SOURCE))
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'Clocks', fakes.clocks)
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_SOURCE))
    settings = tmp_path / 'recipe.json'
    settings.write_text(json.dumps(config.recipe()), encoding='utf-8')
    return ['run', '--config', str(settings), '--root', str(tmp_path), '--run-id', config.RUN_ID,
            '--deadline-utc', DEADLINE.isoformat()]


@pytest.fixture
def run_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
             ) -> Callable[[str], dict[str, Any]]:
    fakes.tiny_config(monkeypatch)
    args = _cycle_cli(tmp_path, monkeypatch)

    def run(fault: str) -> dict[str, Any]:
        admissions: dict[str, list[str]] = defaultdict(list)
        restored: list[str] = []
        opens: list[str] = []
        engines: dict[str, FakeEngine] = {}
        reads: list[str] = []
        real_read = RunStore.read_model

        def read(store: RunStore, ref: str, digest: str, limit: int) -> bytes:
            reads.append(ref)
            if fault == 'readback' and len(reads) == len(config.SLOTS) + 1:
                raise ValueError('private fixture detail')
            return real_read(store, ref, digest, limit)

        def make_panels(key: str, meter: Meter, predict: base.Predict) -> data.Panels:
            provider = data._production(meter, key, predict, seams=fakes.seams())

            def prepare(split: str) -> None:
                admissions[key].append(split)
                if split == 'test':
                    committed = cast(dict[str, Any], read_saved(tmp_path, config.RUN_ID)['summary'])
                    assert committed['test_admitted'] is True
                    assert set(restored) == set(config.SLOTS)
                    refs = [f'model/{slot}.pt' for slot in config.SLOTS]
                    assert sorted(reads) == sorted(refs * 2)
                    assert all(arm['best_reloaded'] is True and score.valid_metrics(arm['dev'], 6)
                               for arm in committed['arms'].values())
                    opens.append(key)
                provider.prepare(split)
                if split == 'train' and key == 'k02' and fault == 'rows':
                    rows = cast(dict[str, int], provider.audit['filtered_train_rows'])
                    rows['predicted-correct'] += 1
                    # Even a rehashed receipt must match the admitted TRAIN panel length.
                    provider.audit['filtered_train_rows_sha256'] = audit.filtered_rows_digest(
                        provider.audit)

            return replace(provider, _prepare=prepare)

        def make_engine(slot: str, arm: dict[str, object], train_rows: int) -> FakeEngine:
            key, _, name = slot.split('-', 2)
            assert train_rows == (fakes.KEPT[key] if name == 'predicted-correct' else 10)
            engines[slot] = FakeEngine(slot, arm, fault, restored)
            return engines[slot]

        def gate(meter: Meter) -> int:
            assert meter.snapshot()['attempted_real_blocks'] == 0
            meter.reserve('real_blocks', 22)
            meter.complete('real_blocks', 22)
            return 21 if fault == 'kat' else 22

        def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
            training.run(meter, store, summary, kat_blocks=22, gate=gate,
                         make_panels=make_panels, make_predictor=fakes.predictor,
                         make_engine=make_engine)

        monkeypatch.setattr(RunStore, 'read_model', read)
        monkeypatch.setattr(cli, '_execute', execute)
        assert cli.main(args) == (4 if fault else 0)
        saved = cast(dict[str, Any], read_saved(tmp_path, config.RUN_ID))
        record = (tmp_path / 'data' / config.RUN_ID / 'run.json').read_bytes()
        folder = tmp_path / 'result' / config.RUN_ID
        assert saved['run_sha256'] == sha256(record).hexdigest()
        assert json.loads((folder / 'source.json').read_text())['run_sha256'] == saved['run_sha256']
        markdown = (folder / 'report.md').read_text(encoding='utf-8')
        assert 'private fixture detail' not in markdown
        assert 'private fixture detail' not in str(saved)
        if fault:
            assert saved['status'] == 'FAILED' and saved['summary']['test_admitted'] is False
            assert opens == [] and all('test' not in splits for splits in admissions.values())
            assert saved['summary']['keys'] == {}
            assert '# SIMECK' in markdown
        else:
            assert opens == ['k01', 'k02'] and len(saved['artifacts']) == 6
            assert saved['status'] == 'SUCCEEDED'
            assert set(engines) == set(config.SLOTS)
            for slot, engine in engines.items():
                key, _, name = slot.split('-', 2)
                epoch_batches = (([4, 3] if key == 'k01' else [3])
                                 if name == 'predicted-correct' else [4, 4, 2])
                assert engine.batches == epoch_batches * 2
                assert engine.updates == len(epoch_batches) * 2
            for field in ('predicted-correct', '选择偏差', '预测正确子集', '仅包含 d=16，每钥 3 槽',
                          '区间族共 12 项'):
                assert field in markdown
            html = (folder / 'index.html').read_text(encoding='utf-8')
            assert 'accuracy-chart' in html
            assert all('d=12' not in page for page in (markdown, html))
        return saved

    return run


def test_cycle_counts_from_saved_receipts(run_cycle: Callable[[str], dict[str, Any]]) -> None:
    saved = run_cycle('')
    summary, counts = saved['summary'], saved['counts']
    work = summary['work']
    expected_work = {'fits': 6, 'train_presentations': 100, 'dev_forward_pairs': 36,
                     'test_forward_pairs': 48, 'anchor_blocks': 48, 'predictor_rows': 48,
                     'suffix_blocks': 268, 'kat_blocks': 22}
    expected_counts = {'real_blocks': 338, 'null_words': 0,
                       'optimizer_updates': 30, 'forward_rows': 232}
    for status in ('attempted', 'completed'):
        assert {unit: work[f'{status}_{unit}'] for unit in expected_work} == expected_work
        assert {unit: counts[f'{status}_{unit}'] for unit in expected_counts} == expected_counts
    for key, kept in fakes.KEPT.items():
        panel = summary['panel_audit'][key]
        assert panel is not summary['keys'][key]['panel_audit']
        assert panel == summary['keys'][key]['panel_audit']
        assert panel['filtered_train_rows'] == {
            'true': 10, 'predicted': 10, 'predicted-correct': kept}
        test = summary['keys'][key]['test']
        assert test['rows'] == 8 and score.valid_test(test, 8)
        assert all(arm['rows'] == 8 for endpoint in test['endpoints']
                   for arm in endpoint['arms'].values())

    def mutate_rows(record: dict[str, Any], *, redigest: bool) -> None:
        for panel in (record['summary']['panel_audit']['k01'],
                      record['summary']['keys']['k01']['panel_audit']):
            panel['filtered_train_rows']['predicted-correct'] = 6
            if redigest:
                panel['filtered_train_rows_sha256'] = audit.filtered_rows_digest(panel)

    for redigest, expected in ((False, 'digest mismatch'), (True, 'train_presentations work')):
        tampered = deepcopy(saved)
        mutate_rows(tampered, redigest=redigest)
        with pytest.raises(ValueError, match=expected):
            report.report_files(tampered)
    tampered = deepcopy(saved)
    tampered['counts']['completed_optimizer_updates'] += 1
    tampered['counts']['attempted_optimizer_updates'] += 1
    with pytest.raises(ValueError, match='update accounting'):
        report.report_files(tampered)


@pytest.mark.parametrize('fault', ['kat', 'rows', 'restore', 'dev', 'readback'])
def test_faults_stop_before_test(run_cycle: Callable[[str], dict[str, Any]], fault: str) -> None:
    run_cycle(fault)


@pytest.mark.parametrize(
    ('base_rows', 'retained', 'base_batches', 'filtered_batches', 'updates', 'presentations'),
    [pytest.param(516, 513, [256, 256, 4], [256, 255, 2], 36, 6_180, id='singleton-tail'),
     pytest.param(332, 321, [256, 76], [256, 65], 24, 3_940, id='ordinary-tail-65'),
     pytest.param(516, 1, [], [], 0, 0, id='singleton-panel')],
)
def test_train_batch_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                base_rows: int, retained: int, base_batches: list[int],
                                filtered_batches: list[int], updates: int,
                                presentations: int) -> None:
    fakes.tiny_config(monkeypatch)
    monkeypatch.setattr(config, 'SPLIT_ROWS', {**fakes.ROWS, 'train': base_rows})
    monkeypatch.setattr(config, 'BATCH_SIZE', 256)
    monkeypatch.setattr(config, 'CAPS', config.count_caps())
    args = _cycle_cli(tmp_path, monkeypatch)
    points = fakes.sample('train')[0]
    restored: list[str] = []
    engines: dict[str, FakeEngine] = {}

    def predict(inputs: base.Floats) -> base.Floats:
        misses = np.isin(base._unpack(inputs), points[retained:])
        logits = inputs - np.float32(1.)
        logits[misses, 63] = -1. - logits[misses, 63]
        return logits

    def make_panels(key: str, meter: Meter, predictor: base.Predict) -> data.Panels:
        return data._production(meter, key, predictor, seams=fakes.seams())

    def make_engine(slot: str, arm: dict[str, object], rows: int) -> FakeEngine:
        assert rows == (retained if slot.endswith(f'-{config.FILTER_ARM}') else base_rows)
        engines[slot] = FakeEngine(slot, arm, '', restored)
        return engines[slot]

    def gate(meter: Meter) -> int:
        meter.reserve('real_blocks', 22)
        meter.complete('real_blocks', 22)
        return 22

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(meter, store, summary, kat_blocks=22, gate=gate, make_panels=make_panels,
                     make_predictor=lambda key: predict, make_engine=make_engine)

    monkeypatch.setattr(cli, '_execute', execute)
    code = cli.main(args)
    saved = cast(dict[str, Any], read_saved(tmp_path, config.RUN_ID))
    summary, counts = saved['summary'], saved['counts']
    if retained == 1:
        assert summary['reason'] == 'FILTERED_TRAIN_SINGLETON'
        assert code == 4 and saved['status'] == 'FAILED' and not summary['test_admitted']
        assert not engines and not saved['artifacts']
        for status in ('attempted', 'completed'):
            assert counts[f'{status}_optimizer_updates'] == updates
            assert summary['work'][f'{status}_train_presentations'] == presentations
        return

    assert code == 0 and saved['status'] == 'SUCCEEDED'
    order = seeded_order(len(points), config.ORDER_SEED)
    epoch_orders = [order(epoch) for epoch in range(2)]
    predicted = points.copy()
    predicted[retained:] ^= np.uint64(1)
    assert set(engines) == set(config.SLOTS)
    for slot, engine in engines.items():
        _, endpoint, name = slot.split('-', 2)
        filtered = name == config.FILTER_ARM
        epoch_batches = filtered_batches if filtered else base_batches
        updates_per_epoch = ceil((retained if filtered else base_rows) / 256)
        assert engine.batches == epoch_batches * 2
        assert engine.updates == 2 * updates_per_epoch
        arm = summary['arms'][slot]
        epoch_steps = [entry['step'] for entry in arm['train']]
        assert epoch_steps == [updates_per_epoch, 2 * updates_per_epoch]
        assert arm['selected']['step'] == 2 * updates_per_epoch
        indices = np.concatenate([at[at < retained] if filtered else at for at in epoch_orders])
        anchors = points if name == 'true' else predicted
        expected = anchors[indices] ^ np.uint64(config.ANCHOR_ROUND + int(endpoint[1:]))
        np.testing.assert_array_equal(np.concatenate(engine.train_words), expected)
    for status in ('attempted', 'completed'):
        assert counts[f'{status}_optimizer_updates'] == updates
        assert summary['work'][f'{status}_train_presentations'] == presentations


def test_report_rejects_incompatible_paired_counts(
        run_cycle: Callable[[str], dict[str, Any]]) -> None:
    saved = run_cycle('')
    labels = np.array([[0], [1]] * 4, dtype=np.uint8)
    logits = np.array([[-1.], [1.], [1.], [-1.]] * 2, dtype=np.float32)
    arms = dict.fromkeys(config.ANCHOR_ARMS, logits)
    test = score.test(labels, {d: arms for d in config.D_ROUNDS})
    assert score.valid_test(test, 8)
    endpoints = test['endpoints']
    assert isinstance(endpoints, list)
    # All arms have the same confusion counts. Only this pair claims disagreements,
    # preserving its net accuracy difference and interval while fixing the tie count.
    endpoints[0]['paired'][f'{config.FILTER_ARM}-vs-true'].update(wins=1, losses=1, ties=6)
    saved['summary']['keys']['k01']['test'] = test
    with pytest.raises(ValueError, match='invalid saved TEST aggregate'):
        report.report_files(saved)
    assert not score.valid_test(test, 8)
