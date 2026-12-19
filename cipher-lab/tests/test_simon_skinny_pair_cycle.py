"""Lifecycle over the normal owner with artificial keys, predictors, cipher and engine."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import simon_skinny_pair_fakes as fakes
import torch
from cipher_lab_plugins.direct_block.simon_skinny_pair import (
    audit,
    cli,
    config,
    data,
    report,
    score,
    training,
)
from cipher_lab_plugins.direct_block.simon_skinny_pair import data as base
from plugin_isolation import forbidden

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.execution import Meter

_FLAGGED = 'skinny-r7-k02-predicted-correct'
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


def _slot_parts(slot: str) -> tuple[str, str]:
    for arm in sorted(config.ANCHOR_ARMS, key=len, reverse=True):
        if slot.endswith(f'-{arm}'):
            return slot[: -len(arm) - 1], arm
    raise AssertionError(f'invalid slot in test: {slot}')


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
            '--deadline-utc', fakes.DEADLINE.isoformat()]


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
        sampled: list[str] = []
        real_sample = data._sample
        predictors = {cell: fakes.predictor(cell) for cell in config.CELL_IDS}

        def sample(cipher: str, split: str, rows: int, seed: int, domain: str
                   ) -> tuple[base.Words, base.Words, base.Labels]:
            if split == 'test':
                assert locked
                assert set(restored) == set(config.SLOTS)
                assert len(reads) == 2 * len(config.SLOTS)
            sampled.append(split)
            return real_sample(cipher, split, rows, seed, domain)

        real_read = RunStore.read_model
        real_metadata = training._model_metadata
        locked = False

        @contextmanager
        def hold(store: RunStore, refs: tuple[str, ...], meter: Meter) -> Iterator[None]:
            nonlocal locked
            assert set(refs) == {f'model/{slot}.pt' for slot in config.SLOTS}
            assert set(restored) == set(config.SLOTS)
            assert not locked
            locked = True
            try:
                yield
            finally:
                locked = False

        def read(store: RunStore, ref: str, digest: str, limit: int) -> bytes:
            reads.append(ref)
            if len(reads) > len(config.SLOTS):
                assert locked
            if fault == 'readback-owner' and len(reads) == len(config.SLOTS) + 1:
                return real_read(store, ref, '0' * 64, limit)
            if fault == 'readback' and len(reads) == len(config.SLOTS) + 1:
                raise ValueError('private fixture detail')
            return real_read(store, ref, digest, limit)

        def metadata(store: RunStore, ref: str) -> tuple[int, int, int, int, int]:
            assert locked
            value = real_metadata(store, ref)
            if fault == 'tamper' and len(reads) == 2 * len(config.SLOTS):
                return (*value[:4], value[4] + 1)
            return value

        def make_panels(cell: str, meter: Meter, predict: base.Predict) -> data.Panels:
            provider = data._production(meter, cell, predict, seams=fakes.seams())

            def prepare(split: str) -> None:
                admissions[cell].append(split)
                if split == 'test':
                    assert locked
                    committed = cast(dict[str, Any], read_saved(tmp_path, config.RUN_ID)['summary'])
                    assert committed['test_admitted'] is True
                    assert set(restored) == set(config.SLOTS)
                    refs = [f'model/{slot}.pt' for slot in config.SLOTS]
                    assert sorted(reads) == sorted(refs * 2)
                    assert all(arm['best_reloaded'] is True and score.valid_metrics(arm['dev'], 6)
                               for arm in committed['arms'].values())
                    opens.append(cell)
                provider.prepare(split)
                if split == 'train' and cell == 'simon-r12-k02' and fault == 'rows':
                    rows = cast(dict[str, int], provider.audit['filtered_train_rows'])
                    rows['predicted-correct'] += 1
                    provider.audit['filtered_train_rows_sha256'] = audit.filtered_rows_digest(
                        provider.audit)

            return replace(provider, _prepare=prepare)

        def make_engine(slot: str, arm: dict[str, object], train_rows: int) -> FakeEngine:
            cell, name = _slot_parts(slot)
            expected = fakes.KEPT[cell] if name == config.FILTER_ARM else 10
            assert train_rows == expected
            engines[slot] = FakeEngine(slot, arm, fault, restored)
            return engines[slot]

        def gate(meter: Meter) -> int:
            assert meter.snapshot()['attempted_real_blocks'] == 0
            actual = 27 if fault == 'kat-delta' else 28
            meter.reserve('real_blocks', actual)
            meter.complete('real_blocks', 27 if fault == 'kat-incomplete' else actual)
            return 27 if fault == 'kat' else 28

        def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
            training.run(meter, store, summary, kat_blocks=28, gate=gate,
                         make_panels=make_panels, make_predictor=predictors.__getitem__,
                         make_engine=make_engine)

        monkeypatch.setattr(data, '_sample', sample)
        monkeypatch.setattr(RunStore, 'read_model', read)
        monkeypatch.setattr(training, '_hold_model_reads', hold)
        monkeypatch.setattr(training, '_model_metadata', metadata)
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
            assert saved['status'] == 'FAILED'
            assert saved['summary'].get('test_admitted', False) is False
            assert opens == [] and 'test' not in sampled
            assert all('test' not in splits for splits in admissions.values())
            assert saved['summary'].get('keys', {}) == {}
            if fault == 'readback-owner':
                assert set(saved['summary']['panel_audit']) == set(config.CELL_IDS)
                assert all(saved['summary']['panel_audit'][cell]['filtered_train_rows']
                           for cell in config.CELL_IDS)
                assert saved['summary']['reason'] == 'HASH_MISMATCH'
            if fault != 'readback-owner':
                assert '# SIMON' in markdown
        else:
            assert opens == list(config.CELL_IDS) and len(saved['artifacts']) == 12
            assert sampled == ['train', 'dev'] * 4 + ['test'] * 4
            assert saved['status'] == 'SUCCEEDED'
            assert set(engines) == set(config.SLOTS)
            for slot, engine in engines.items():
                cell, name = _slot_parts(slot)
                filtered = name == config.FILTER_ARM
                rows = fakes.KEPT[cell] if filtered else 10
                batches = [4] * (rows // 4) + ([rows % 4] if rows % 4 else [])
                if filtered and rows % 4 == 1:
                    batches = [256] * 0
                    batches = [rows - 2, 2]
                if not filtered:
                    batches = [4, 4, 2]
                elif rows == 7:
                    batches = [4, 3]
                elif rows in (3, 4):
                    batches = [rows]
                assert engine.batches == batches * 2
                assert engine.updates == len(batches) * 2
            for field in ('predicted-correct', '选择偏差', '预测正确子集', '区间族共 24 项',
                          '不作跨批逐行配对', '边界扫描尚未正式夹住', 'SIMON', 'SKINNY',
                          'TEST 聚合 schema=2', '| 000 | 001 |'):
                assert field in markdown
            html = (folder / 'index.html').read_text(encoding='utf-8')
            assert 'accuracy-chart' in html
            assert '命中数' in markdown and 'd=12' in markdown and 'd=7' in markdown
        return saved

    return run


def test_cycle_counts_from_saved_receipts(run_cycle: Callable[[str], dict[str, Any]]) -> None:
    saved = run_cycle('')
    summary, counts = saved['summary'], saved['counts']
    work = summary['work']
    expected_work = {'fits': 12, 'train_presentations': 202, 'dev_forward_pairs': 72,
                     'test_forward_pairs': 96, 'anchor_blocks': 96, 'predictor_rows': 96,
                     'suffix_blocks': 538, 'kat_blocks': 28}
    expected_counts = {'real_blocks': 662, 'null_words': 0,
                       'optimizer_updates': 60, 'forward_rows': 466}
    for status in ('attempted', 'completed'):
        assert {unit: work[f'{status}_{unit}'] for unit in expected_work} == expected_work
        assert {unit: counts[f'{status}_{unit}'] for unit in expected_counts} == expected_counts
    for cell, kept in fakes.KEPT.items():
        panel = summary['panel_audit'][cell]
        assert panel is not summary['keys'][cell]['panel_audit']
        assert panel == summary['keys'][cell]['panel_audit']
        assert panel['filtered_train_rows'] == {
            'true': 10, 'predicted': 10, 'predicted-correct': kept}
        test = summary['keys'][cell]['test']
        assert test['schema'] == 2 and test['rows'] == 8
        d = config.CELL_SPECS[cell]['d']
        assert score.valid_test(test, 8, d)
        assert test['endpoints'][0]['joint_correctness'] == [[4, 0, 0, 0, 0, 0, 0, 0],
                                                          [0, 0, 0, 0, 0, 0, 0, 4]]
        assert all(arm['rows'] == 8 for endpoint in test['endpoints']
                   for arm in endpoint['arms'].values())

    def mutate_rows(record: dict[str, Any], *, redigest: bool) -> None:
        for panel in (record['summary']['panel_audit']['simon-r12-k01'],
                      record['summary']['keys']['simon-r12-k01']['panel_audit']):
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


@pytest.mark.parametrize('fault', ['kat', 'kat-delta', 'kat-incomplete', 'rows', 'restore', 'dev',
                                   'readback', 'readback-owner', 'tamper'])
def test_faults_stop_before_test(run_cycle: Callable[[str], dict[str, Any]], fault: str) -> None:
    run_cycle(fault)


@pytest.mark.parametrize('hours', [48.5, 71.999, 72., 73.])
def test_report_uses_local_72h_caps(run_cycle: Callable[[str], dict[str, Any]],
                                   hours: float) -> None:
    saved = run_cycle('')
    if hours < 72.:
        saved['counts'].update(wall_elapsed_seconds=hours * 3600, cpu_elapsed_seconds=hours * 3600)
        assert report.report_files(saved)
    for field in ('wall_elapsed_seconds', 'cpu_elapsed_seconds'):
        record = deepcopy(saved)
        record['counts'][field] = hours * 3600
        if hours < 72.:
            assert report.report_files(record)
        else:
            with pytest.raises(ValueError, match=f'{field} cap'):
                report.report_files(record)


@pytest.mark.parametrize('receipt', [{'expected_blocks': 27, 'verified_blocks': 27},
                                     {'expected_blocks': 28, 'verified_blocks': None},
                                     {'expected_blocks': 28, 'verified_blocks': 27}])
def test_report_rejects_non28_success_receipt(
        run_cycle: Callable[[str], dict[str, Any]], receipt: dict[str, int | None]) -> None:
    saved = run_cycle('')
    saved['summary']['kat'] = receipt
    if receipt['expected_blocks'] == 27:
        for status in ('attempted', 'completed'):
            saved['summary']['work'][f'{status}_kat_blocks'] = 27
            saved['counts'][f'{status}_real_blocks'] -= 1
    with pytest.raises(ValueError, match='KAT'):
        report.report_files(saved)


@pytest.mark.parametrize('cell', ['simon-r12-k02', 'skinny-r7-k02'])
@pytest.mark.parametrize('retained', [0, 1])
def test_small_train_failure_persists_key_receipt(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch,
                                                 cell: str, retained: int) -> None:
    fakes.tiny_config(monkeypatch)
    args = _cycle_cli(tmp_path, monkeypatch)
    cipher = config.CELL_SPECS[cell]['cipher']
    points = fakes.sample(cipher, 'train')[0]
    target = points[:retained]
    restored: list[str] = []
    engines: dict[str, FakeEngine] = {}
    sampled: dict[str, list[str]] = defaultdict(list)
    raw_snapshots: list[dict[str, Any]] = []
    write_snapshot = RunStore.write_snapshot

    def snapshot(store: RunStore, value: dict[str, object]) -> None:
        raw_snapshots.append(deepcopy(value))
        write_snapshot(store, value)

    def predictor(target_cell: str) -> base.Predict:
        def predict(inputs: base.Floats) -> base.Floats:
            logits = inputs - np.float32(1.)
            if target_cell == cell:
                wrong = ~np.isin(base._unpack(inputs), target)
                logits[wrong, 0] = -1. - logits[wrong, 0]
            return logits
        return predict

    def panels(target_cell: str, meter: Meter, predict: base.Predict) -> data.Panels:
        provider = data._production(meter, target_cell, predict, seams=fakes.seams())

        def prepare(split: str) -> None:
            sampled[target_cell].append(split)
            assert split != 'test'
            provider.prepare(split)

        return replace(provider, _prepare=prepare)

    def engine(slot: str, arm: dict[str, object], rows: int) -> FakeEngine:
        assert not slot.startswith(f'{cell}-')
        engines[slot] = FakeEngine(slot, arm, '', restored)
        return engines[slot]

    def gate(meter: Meter) -> int:
        meter.reserve('real_blocks', 28)
        meter.complete('real_blocks', 28)
        return 28

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(meter, store, summary, kat_blocks=28, gate=gate,
                     make_panels=panels, make_predictor=predictor, make_engine=engine)

    monkeypatch.setattr(RunStore, 'write_snapshot', snapshot)
    monkeypatch.setattr(cli, '_execute', execute)
    assert cli.main(args) == 4
    saved = cast(dict[str, Any], read_saved(tmp_path, config.RUN_ID))
    summary = saved['summary']
    reason = 'FILTERED_TRAIN_EMPTY' if retained == 0 else 'FILTERED_TRAIN_SINGLETON'
    assert summary['reason'] == reason
    assert summary['active_key'] == cell and summary['active_panel'] == 'train'
    assert not summary['test_admitted'] and summary['keys'] == {}
    assert sampled[cell] == ['train']
    prior_cells = config.CELL_IDS[:config.CELL_IDS.index(cell)]
    expected_slots = {slot for prior in prior_cells for slot in config.SLOTS
                      if slot.startswith(f'{prior}-')}
    assert set(engines) == expected_slots
    receipt = summary['panel_audit'][cell]
    assert receipt['filtered_train_rows'] == {
        'true': 10, 'predicted': 10, 'predicted-correct': retained}
    assert receipt['filtered_train_rows_sha256'] == audit.filtered_rows_digest(receipt)
    assert receipt['split_rows'] == {'train': 10} and receipt['rows'] == 10
    assert any(value.get('summary', {}).get('panel_audit', {}).get(cell) == receipt
               for value in raw_snapshots)
    for status in ('attempted', 'completed'):
        work = summary['work']
        prior_count = len(prior_cells)
        assert work[f'{status}_fits'] == prior_count * 3
        assert work[f'{status}_anchor_blocks'] == prior_count * 16 + 10
        assert work[f'{status}_predictor_rows'] == prior_count * 16 + 10
    markdown = (tmp_path / 'result' / config.RUN_ID / 'report.md').read_text(encoding='utf-8')
    assert reason in markdown and f'| {cell} | 10 | 10 | {retained} |' in markdown
    assert report.report_files(saved)


@pytest.mark.parametrize('retained', [0, 1])
def test_failed_report_rejects_inadmissible_key_fits(
        run_cycle: Callable[[str], dict[str, Any]], retained: int) -> None:
    saved = run_cycle('restore')
    assert report.report_files(saved)
    prior_arms = {slot: deepcopy(arm) for slot, arm in saved['summary']['arms'].items()
                  if slot.startswith('simon-r12-k01-')}
    prior_archives = {ref: deepcopy(entry) for ref, entry in saved['artifacts'].items()
                      if ref.startswith('model/simon-r12-k01-')}
    panel = saved['summary']['panel_audit']['skinny-r7-k02']
    assert panel['filtered_train_rows'][config.FILTER_ARM] == fakes.KEPT['skinny-r7-k02']
    panel['filtered_train_rows'][config.FILTER_ARM] = retained
    panel['filtered_train_rows_sha256'] = audit.filtered_rows_digest(panel)
    with pytest.raises(ValueError, match='inadmissible key artifacts'):
        report.report_files(saved)
    assert prior_arms == {slot: arm for slot, arm in saved['summary']['arms'].items()
                          if slot.startswith('simon-r12-k01-')}
    assert prior_archives == {ref: entry for ref, entry in saved['artifacts'].items()
                              if ref.startswith('model/simon-r12-k01-')}


def test_report_rejects_jointly_impossible_three_pairs(
        run_cycle: Callable[[str], dict[str, Any]]) -> None:
    saved = run_cycle('')
    labels = np.array([[0]] * 4 + [[1]] * 4, dtype=np.uint8)
    logits = np.array([[1.]] * 6 + [[-1.]] * 2, dtype=np.float32)
    outcome = score.test(labels, {12: dict.fromkeys(config.ANCHOR_ARMS, logits)})
    endpoint = cast(dict[str, Any], cast(list[Any], outcome['endpoints'])[0])
    for pair in endpoint['paired'].values():
        pair.update(wins=2, losses=2, ties=4)
    assert not score.valid_test(outcome, 8, 12)
    saved['summary']['keys']['simon-r12-k01']['test'] = outcome
    with pytest.raises(ValueError, match='TEST aggregate'):
        report.report_files(saved)


def test_fit_snapshot_work_tracks_current_meter() -> None:
    class Meter:
        def __init__(self) -> None:
            self.state = {'attempted_forward_rows': 0, 'completed_forward_rows': 0}

        def snapshot(self) -> dict[str, int]:
            return dict(self.state)

    class Store:
        def __init__(self) -> None:
            self.snapshots: list[dict[str, int]] = []

        def write_snapshot(self, value: dict[str, object]) -> None:
            summary = cast(dict[str, object], value['summary'])
            self.snapshots.append(dict(cast(dict[str, int], summary['work'])))

    meter = Meter()
    store = Store()
    work = training.empty_work()
    with training._track(cast(Any, meter), work, 'train_presentations', 'forward_rows',
                         store=cast(Any, store)):
        meter.state['attempted_forward_rows'] = 4
        meter.state['completed_forward_rows'] = 4
        store.write_snapshot({'counts': meter.snapshot(), 'summary': {'work': work}})
        assert store.snapshots[-1]['attempted_train_presentations'] == 4
        assert store.snapshots[-1]['completed_train_presentations'] == 4
        meter.state['attempted_forward_rows'] = 8
        meter.state['completed_forward_rows'] = 6
        store.write_snapshot({'counts': meter.snapshot(), 'summary': {'work': work}})
        assert store.snapshots[-1]['attempted_train_presentations'] == 8
        assert store.snapshots[-1]['completed_train_presentations'] == 6
    assert work['attempted_train_presentations'] == 8
    assert work['completed_train_presentations'] == 6
