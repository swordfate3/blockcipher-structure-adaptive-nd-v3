from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.innovation1.config import canonical
from cipher_lab_plugins.innovation1.four_single import speck_tuning as tuning
from cipher_lab_plugins.innovation1.four_single import speck_tuning_data as tuning_data
from cipher_lab_plugins.innovation1.four_single.config import SLOT, make_policy
from cipher_lab_plugins.innovation1.four_single.speck_config import expected_tables
from cipher_lab_plugins.innovation1.four_single.speck_tuning_config import (
    SLOTS,
    TUNING,
    FitSpec,
    SpeckTuningRecipe,
    TuningFitRecipe,
    estimate,
    learning_rate,
)
from cipher_lab_plugins.innovation1.four_single.speck_tuning_weights import (
    SourceWeights,
    WeightSourceError,
)
from cipher_lab_plugins.innovation1.resources import Resources
from cipher_lab_plugins.innovation1.single_train.data import PairBatch

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.execution import Clocks, Meter

SOURCE = {'fixture/owner.py': '1' * 64}
RAW = b'artificial r6 initialization'
NOW = datetime(2026, 12, 2, tzinfo=UTC)
KEYS = ('adam-lr1e4', 'adam-lr3e4', 'adam-lr1e3', 'amsgrad', 'adamw-mild', 'adamw-strong', 'final')
RECIPE = replace(TUNING, training=replace(TUNING.training, batches_per_epoch=18,
    batch_groups=4, dev_groups=8, test_groups=8, eval_batch_groups=4))
DEV_STRENGTHS = (
    (1, 3, 1, 1, 1, 2),  # First Adam LR.
    (1, 5, 5, 3, 2, 1),  # Earlier fit wins the exact tie at the minimum.
    (2, 2, 5, 2, 3, 4),  # Last DEV would select this fit instead.
    (2, 6, 2, 2, 2, 3),
    (1, 8, 8, 2, 2, 1),  # Earliest epoch and fit at minimum.
    (1, 1, 8, 2, 2, 7),
    (1, 5, 5, *([1] * 13)),
)


def panel(split: str, groups: int, index: int, namespace: str) -> PairBatch:
    return PairBatch(np.zeros((groups, 1, 2, 8), np.uint8),
                     np.tile(np.array([[0], [1]], np.uint8), (groups // 2, 1)),
                     split, index, namespace)


class Harness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path, fault: str = '', *,
                 inherited: float = 0., wall: float = 0.) -> None:
        self.wall, self.utc = wall, wall
        self.fault, self.source, self.loads = fault, SOURCE, 0
        self.readers: list[Reader] = []
        self.runtimes: list[Runtime] = []
        self.gates: list[tuning_data.FinalTest] = []
        self.tests = 0
        self.writes = 0
        self.dev_strengths = DEV_STRENGTHS
        policy = make_policy(RECIPE, Clocks(utc=lambda: NOW), started_at=NOW - timedelta(seconds=inherited))
        clocks = Clocks(lambda: self.wall, lambda: self.wall / 2, lambda: NOW + timedelta(seconds=self.utc))
        self.res = Resources(Meter(policy, clocks, lambda: 32))
        self.store = RunStore.claim(root, RECIPE.run_id, output_bytes=policy.output_bytes,
            needs_models=True, model_slots=SLOTS, source_supplier=lambda: self.source)
        self.store.write_snapshot(dict(recipe=RECIPE.to_dict(), policy=dict(deadline_utc=policy.deadline_utc)))
        self.install(monkeypatch)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(tuning, 'official', lambda recipe, run_id: None)
        monkeypatch.setattr(tuning, 'load_weight_source', self.load)
        monkeypatch.setattr(tuning, 'fit_reader', partial(Reader, self))
        monkeypatch.setattr(tuning, 'TuningRuntime', partial(Runtime, self))
        monkeypatch.setattr(tuning, '_test_gate', self.gate)
        monkeypatch.setattr(tuning_data, 'Provider', partial(TestProvider, self))
        read_model, write_model = self.store.read_model, self.store.write_model
        write_dataset = self.store.write_dataset

        def read(ref: str, digest: str, size: int) -> bytes:
            assert ref == 'model/M-final-best.pt' and len(self.runtimes) == 7
            return read_model(ref, digest, size)

        def write(name: str, raw: bytes, *, replace: bool = False) -> str:
            self.writes += 1
            if replace:
                saved = self.saved()
                assert saved['summary']['fits'][-1]['best'] is None
            ref = write_model(name, raw, replace=replace)
            if replace and self.fault == 'registration':
                return 'model/wrong.pt'
            return ref

        def dataset(name: str, raw: bytes) -> str:
            ref = write_dataset(name, raw)
            if self.fault == 'test-save-time':
                self.wall += 9600
            return ref

        monkeypatch.setattr(self.store, 'read_model', read)
        monkeypatch.setattr(self.store, 'write_model', write)
        monkeypatch.setattr(self.store, 'write_dataset', dataset)
        if self.fault == 'nan-lr':
            monkeypatch.setattr(tuning, 'learning_rate', lambda *a, **kw: math.nan)

    def load(self, check: Callable[[], None]) -> SourceWeights:
        self.loads += 1
        assert all(runtime.released for runtime in self.runtimes)
        assert all(reader.released for reader in self.readers)
        if self.fault == 'weight':
            raise WeightSourceError('WEIGHT_SOURCE_INVALID')
        if self.fault == 'fit-time':
            self.wall += 3300
        if self.fault == 'final-fit-time' and self.loads == 7:
            self.wall += 9600
        if self.fault == 'global-time':
            self.utc += 28800
        check()
        return SourceWeights(RAW, {'schema': 2}, {'checkpoint': {'sha256': sha256(RAW).hexdigest()}})

    def gate(self, recipe: SpeckTuningRecipe, res: Resources) -> tuning_data.FinalTest:
        def poison(*args: object) -> Any:
            pytest.fail('fixture attempted a cipher or private entropy call')

        gate = tuning_data.FinalTest(recipe, poison, poison, res)
        self.gates.append(gate)
        return gate

    def saved(self) -> dict[str, Any]:
        return read_saved(self.store._root, RECIPE.run_id)

    def run(self) -> dict[str, Any]:
        tuning.execute(RECIPE, self.store, self.res, launch={'device': 'fixture'})
        return self.saved()


class Reader:
    def __init__(self, h: Harness, view: TuningFitRecipe, check: Callable[[], None]) -> None:
        self.h, self.view, self.check = h, view, check
        self.cycles: list[int] = []
        self.active, self.released = False, False
        self.pools = {'SPECK': {'train': {'origin': 'reused'}, 'dev': {'origin': 'reused'}}}
        h.readers.append(self)

    def bind(self, visit: Callable[[str], None]) -> tuple[dict[str, PairBatch], dict[str, Any]]:
        for phase in ('record', 'train', 'dev'):
            visit(phase)
        return {'SPECK': panel('dev', self.view.training.dev_groups, 0, self.view.namespace)}, self.pools

    def activate(self) -> None:
        self.active = True

    def train(self, task: Any, cycle: int) -> PairBatch:
        assert self.active and not self.released and cycle == len(self.cycles)
        self.cycles.append(cycle)
        return panel('train', self.view.training.batch_groups, cycle, self.view.namespace)

    def release_train(self) -> None:
        assert not self.released
        self.released = True

    def test(self, *args: object) -> None:
        pytest.fail('a fit reader touched TEST')


class Runtime:
    def __init__(self, h: Harness, recipe: SpeckTuningRecipe, fit: FitSpec, check: Callable[[], None], *,
                 source_raw: bytes, source_metadata: dict[str, Any], source_evidence: dict[str, Any],
                 owner_source: dict[str, str], pools: dict[str, Any], replay_view: TuningFitRecipe) -> None:
        assert recipe is RECIPE and source_raw is RAW and source_metadata == {'schema': 2}
        assert source_evidence['checkpoint']['sha256'] == sha256(RAW).hexdigest()
        assert owner_source == SOURCE and pools is h.readers[-1].pools
        assert replay_view is h.readers[-1].view and replay_view.fit is fit
        check()
        if h.fault == 'construct':
            raise RuntimeError('artificial constructor failure')
        h.runtimes.append(self)
        self.h, self.fit, self.recipe, self.index = h, fit, recipe, len(h.runtimes) - 1
        self.updates: list[float] = []
        self.dev_calls = 0
        self.released, self.reloaded = False, False

    def metadata(self) -> dict[str, Any]:
        return {SLOT: {'parameters': 1087509, 'geometry': {'artificial': True}}}

    def optimizer_evidence(self) -> dict[str, Any]:
        return dict(class_name=self.fit.optimizer.name, defaults=self.fit.to_dict()['optimizer'],
                    initial_state_entries=0, initial_step=0, groups=[])

    def prepare(self, batch: PairBatch) -> tuple[PairBatch, Any]:
        assert not self.released
        if batch.split == 'test':
            assert self.fit.key == 'final' and self.reloaded and self.h.tests == 1
        return batch, batch.labels

    def update(self, slot: str, task: Any, batch: PairBatch, y: Any, lr: float, res: Resources) -> float:
        assert slot == SLOT and batch.index == len(self.updates) and res is self.h.res
        self.updates.append(lr)
        res.reserve('forward_rows', batch.groups)
        res.complete('forward_rows', batch.groups)
        return math.nan if self.h.fault == 'nan-loss' else 0.5

    def predict(self, slot: str, task: Any, batch: PairBatch) -> Any:
        if batch.split == 'dev':
            self.dev_calls += 1
            if self.h.fault == 'dev-short' and self.dev_calls == 2:
                return np.zeros((1, 1))
            if self.h.fault == 'dev-nan' and self.dev_calls == 2:
                return np.full(batch.labels.shape, math.nan)
            if self.h.fault == 'source' and self.dev_calls == 2:
                self.h.source = {'fixture/owner.py': '2' * 64}
        if batch.split == 'dev':
            # Two chunks per full DEV epoch. Both chunks get the same margin.
            strength = self.h.dev_strengths[self.index][(self.dev_calls - 1) // 2]
            if self.h.fault in ('registration', 'owner'):
                strength = (self.dev_calls - 1) // 2 + 1
        else:
            strength = 1
        return strength * (2 * batch.labels.astype(float) - 1)

    def routes(self) -> dict[str, Any]:
        return {'SPECK': {'word': .5, 'nibble': .5}}

    def read_tables(self) -> dict[str, Any]:
        return expected_tables()

    def checkpoint_identity(self, source: dict[str, str], pools: dict[str, Any], *,
                            epoch: int, score: float) -> dict[str, Any]:
        assert source == SOURCE and pools is self.h.readers[-1].pools
        return dict(fit=self.fit.to_dict(), epoch=epoch, score=score)

    def checkpoint(self, slot: str, meta: dict[str, Any]) -> bytes:
        assert slot == SLOT
        return canonical(meta).encode('ascii')

    def reload_live(self, slot: str, raw: bytes, meta: dict[str, Any]) -> dict[str, Any]:
        assert self.fit.key == 'final' and self.h.readers[-1].released
        assert slot == SLOT and raw == self.checkpoint(slot, meta)
        if self.h.fault == 'reload':
            raise ValueError('artificial strict reload failure')
        self.reloaded = True
        return dict(fit=self.fit.to_dict(), checkpoint_slot=self.fit.checkpoint_slot,
            checkpoint_sha256=sha256(raw).hexdigest(), checkpoint_bytes=len(raw),
            epoch=meta['epoch'], dev_bce=meta['score'], model_preserved=True, optimizer_preserved=True,
            parameter_bindings_preserved=True, optimizer_rebuilt=False, optimizer_rewound=False,
            optimizer_signature_before='a' * 64, optimizer_signature_after='a' * 64,
            parameters_with_state=2, parameters_without_state=0)

    def release(self) -> None:
        assert not self.released
        self.released = True


class TestProvider:
    __test__ = False

    def __init__(self, h: Harness, recipe: SpeckTuningRecipe, oracle: Any, private: Any,
                 meter: Resources, *, streams: Any, task: Any, progress: Callable[[int], None]) -> None:
        assert len(h.runtimes) == 7 and h.runtimes[-1].reloaded and h.gates[0].consumed
        assert h.tests == 0 and meter is h.res
        h.tests += 1
        self.h, self.recipe, self.meter, self.progress = h, recipe, meter, progress

    def panel(self, split: str) -> PairBatch:
        assert split == 'test'
        n = self.recipe.training.test_groups
        self.meter.reserve('real_blocks', 2 * n)
        if self.h.fault == 'test-provider':
            raise RuntimeError('artificial generation failure')
        self.meter.complete('real_blocks', 2 * n)
        self.progress(1)
        return panel(split, n, 0, self.recipe.namespace)


@pytest.mark.parametrize(('lr_winner', 'peak', 'mild', 'strong'), [
    ('adam-lr3e4', 0.0003, 0.004166666666666667, 0.03333333333333333),
    ('adam-lr1e3', 0.001, 0.00125, 0.01),
])
def test_fixed_matrix_and_real_meter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                     lr_winner: str, peak: float, mild: float, strong: float) -> None:
    h = Harness(monkeypatch, tmp_path)
    best_strengths = (3, 5, 5, 6, 8, 8, 5)
    if lr_winner == 'adam-lr1e3':
        h.dev_strengths = (DEV_STRENGTHS[0], (1, 5, 5, 3, 2, 4),
            (2, 2, 6, 2, 3, 1), *DEV_STRENGTHS[3:])
        best_strengths = (3, 5, 6, 6, 8, 8, 5)
    saved = h.run()
    assert saved['status'] == 'SUCCEEDED', saved['summary']
    summary = saved['summary']
    fits = summary['fits']
    assert tuple(f['id'] for f in fits) == KEYS
    selections = summary['selections']
    assert [e['winner'] for e in selections] == [lr_winner, 'adamw-mild']
    for selected, size in zip(selections, (3, 6), strict=True):
        assert selected['tie_rule'] == 'strict-less-than; earliest in execution order'
        assert selected['eligible'] == [dict(id=f['id'], best=f['best']) for f in fits[:size]]
    assert fits[4]['best']['dev_bce'] == fits[5]['best']['dev_bce']
    assert min(fits[:3], key=lambda f: f['curves'][-1]['macro_dev_bce'])['id'] != lr_winner
    assert min(fits[:6], key=lambda f: f['curves'][-1]['macro_dev_bce'])['id'] == 'adamw-strong'
    for spec, runtime, saved_fit in zip((('Adam', True, 0.), ('AdamW', False, mild),
            ('AdamW', False, strong)), h.runtimes[3:6], fits[3:6], strict=True):
        name, amsgrad, decay = spec
        assert (runtime.fit.optimizer.name, runtime.fit.optimizer.amsgrad,
                runtime.fit.optimizer.weight_decay, runtime.fit.optimizer.lr_max) == (name, amsgrad, decay, peak)
        actual = saved_fit['optimizer']['defaults']
        assert (actual['name'], actual['amsgrad'], actual['weight_decay'], actual['lr_max']) == (
            name, amsgrad, decay, peak)
    assert fits[-1]['recipe']['optimizer'] == fits[4]['recipe']['optimizer'] == summary['final_recipe']['optimizer']
    assert [len(f['curves']) for f in fits] == [6] * 6 + [16]
    for fit, best_epoch, margin in zip(fits, (2, 2, 3, 2, 2, 3, 2), best_strengths, strict=True):
        assert fit['status'] == 'COMPLETE' and fit['best']['epoch'] == best_epoch
        assert fit['best']['dev_bce'] == pytest.approx(math.log1p(math.exp(-margin)))
        assert fit['best']['dev_bce'] == fit['curves'][best_epoch - 1]['macro_dev_bce']
    assert fits[1]['curves'][1]['macro_dev_bce'] == fits[1]['curves'][2]['macro_dev_bce']
    assert fits[4]['curves'][1]['macro_dev_bce'] == fits[4]['curves'][2]['macro_dev_bce']
    if lr_winner == 'adam-lr3e4':
        assert fits[1]['best']['dev_bce'] == fits[2]['best']['dev_bce']
    assert all(f['persisted_reload'] is None and 'test' not in f for f in fits[:-1])
    assert summary['final_reload'] == fits[-1]['persisted_reload']
    assert len(summary['models']) == 1 and h.loads == 7 and h.writes == 14
    assert len(h.gates) == h.tests == 1
    for runtime, reader, fit in zip(h.runtimes, h.readers, fits, strict=True):
        assert runtime.released and reader.released
        batches = RECIPE.training.batches_per_epoch
        assert reader.cycles == list(range(runtime.fit.epochs * batches))
        assert runtime.updates == [learning_rate(runtime.fit, u, batches_per_epoch=batches) for u in reader.cycles]
        assert fit['optimizer']['initial_state_entries'] == 0
    assert len(summary['batch_refs']) == 52 and len(saved['artifacts']) == 60
    totals = estimate(RECIPE)
    for unit in ('optimizer_updates', 'forward_rows', 'real_blocks', 'null_words'):
        for kind in ('attempted', 'completed'):
            assert saved['counts'][f'{kind}_{unit}'] == totals[unit]
    native = estimate(TUNING)
    assert (native['epochs'], native['optimizer_updates'], native['train_rows'], native['dev_rows'],
            native['forward_rows'], native['test_rows'], native['real_blocks'], native['expected_payloads']) == (
        52, 93600, 468000000, 52000000, 520262144, 262144, 524288, 424)


@pytest.mark.parametrize(('fault', 'reason', 'status', 'started', 'tested'), [
    ('weight', 'WEIGHT_SOURCE_INVALID', 'FAILED', 1, 0),
    ('construct', 'EXECUTION_FAILED', 'FAILED', 1, 0),
    ('dev-short', 'EXECUTION_FAILED', 'FAILED', 1, 0),
    ('dev-nan', 'EXECUTION_FAILED', 'FAILED', 1, 0),
    ('nan-loss', 'EXECUTION_FAILED', 'FAILED', 1, 0),
    ('nan-lr', 'TUNING_SUMMARY_INVALID', 'FAILED', 1, 0),
    ('registration', 'EXECUTION_FAILED', 'FAILED', 1, 0),
    ('source', 'SOURCE_CHANGED', 'STOPPED', 1, 0),
    ('fit-time', 'ARM_WALL_LIMIT', 'STOPPED', 1, 0),
    ('global-time', 'DEADLINE', 'STOPPED', 1, 0),
    ('final-fit-time', 'ARM_WALL_LIMIT', 'STOPPED', 7, 0),
    ('reload', 'EXECUTION_FAILED', 'FAILED', 7, 0),
    ('test-provider', 'EXECUTION_FAILED', 'FAILED', 7, 1),
    ('test-save-time', 'ARM_WALL_LIMIT', 'STOPPED', 7, 1),
])
def test_failure_stops_at_paid_prefix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str,
        reason: str, status: str, started: int, tested: int) -> None:
    h = Harness(monkeypatch, tmp_path, fault)
    saved = h.run()
    summary = saved['summary']
    assert (saved['status'], summary['reason']) == (status, reason)
    assert len(summary['fits']) == h.loads == started and h.tests == tested
    assert summary['test'] is None and h.gates[0].consumed == bool(tested)
    fit = summary['fits'][-1]
    if fault == 'weight':
        assert fit['construction']['source_load'] == dict(attempted=1, completed=0)
    if fault in ('dev-short', 'dev-nan', 'source'):
        assert fit['curves'] == [] and fit['completed_dev_epochs'] == 0 and h.writes == 0
        train_rows = RECIPE.training.batches_per_epoch * RECIPE.training.batch_groups
        assert saved['counts']['attempted_forward_rows'] == train_rows + 8
        assert saved['counts']['completed_forward_rows'] == train_rows + (8 if fault == 'source' else 4)
    if fault in ('nan-loss', 'nan-lr'):
        assert saved['counts']['completed_optimizer_updates'] == 1
        assert saved['counts']['completed_forward_rows'] == RECIPE.training.batch_groups
        assert fit['curves'] == []
    if fault == 'nan-lr':
        assert fit['updates'] == {'attempted': 0, 'completed': 0}
        assert summary['pending'] == [] and summary['location']['phase'] == 'train'
        assert summary['progress']['scope'] == 'LAST_COMMITTED_BEFORE_INVALID'
    if fault == 'construct':
        assert fit['construction']['model'] == fit['construction']['optimizer'] == dict(attempted=None, completed=None)
        assert fit['construction']['source_load'] == dict(attempted=1, completed=1)
    if fault == 'registration':
        assert fit['best'] is None and h.writes == 2
    if fault == 'test-provider':
        assert saved['counts']['attempted_real_blocks'] == 16
        assert saved['counts']['completed_real_blocks'] == 0


def test_r6_preparation_postwrite_stop_has_no_load_attempt(monkeypatch: pytest.MonkeyPatch,
                                                          tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    write_snapshot = h.store.write_snapshot
    preparation = []

    def advance_after_snapshot(value: dict[str, Any]) -> None:
        write_snapshot(value)
        summary = value['summary']
        if summary['location']['phase'] == 'r6-source':
            preparation.append(h.saved()['summary']['fits'][0]['construction']['source_load'])
            h.wall += 3300

    monkeypatch.setattr(h.store, 'write_snapshot', advance_after_snapshot)
    saved = h.run()
    assert (saved['status'], saved['summary']['reason']) == ('STOPPED', 'ARM_WALL_LIMIT')
    assert h.loads == 0
    expected = dict(attempted=0, completed=0)
    assert preparation == [expected]
    assert saved['summary']['fits'][0]['construction']['source_load'] == expected


def test_owner_write_failure_after_replacement_is_final(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path, 'owner')
    atomic = h.store._atomic
    fail_next_record = False
    failed = 0

    def fail_registration(target: Path, raw: bytes) -> None:
        nonlocal fail_next_record, failed
        if fail_next_record:
            assert target.name == 'run.json'
            fail_next_record = False
            failed += 1
            raise OSError('artificial registration write failure')
        atomic(target, raw)
        if target.suffix == '.pt' and h.writes == 2:
            fail_next_record = True

    def forbid_finalizing(*args: object) -> None:
        pytest.fail('attempted another owner write after storage seal')

    monkeypatch.setattr(h.store, '_atomic', fail_registration)
    monkeypatch.setattr(h.store, 'finalize', forbid_finalizing)
    saved = h.run()
    assert saved['status'] == 'FAILED' and saved['summary']['reason'] == 'WRITE_FAILED'
    assert h.loads == 1 and h.writes == 2 and failed == 1 and h.tests == 0
    assert h.runtimes[0].released and h.readers[0].released
    assert saved['summary']['progress']['location']['phase'] == 'best-save'
    assert 'fits' not in saved['summary'] and 'best' not in saved['summary']['progress']
    ref = 'model/M-adam-lr1e4-best.pt'
    raw = (tmp_path / 'models' / RECIPE.run_id / 'M-adam-lr1e4-best.pt').read_bytes()
    assert saved['artifacts'][ref]['sha256'] == sha256(raw).hexdigest()


@pytest.mark.parametrize(('remaining', 'fits'), [(13200, 7), (13199.999, 0)])
def test_screen_remaining_checks_inherited_deadline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                     remaining: float, fits: int) -> None:
    saved = Harness(monkeypatch, tmp_path, inherited=28800 - remaining).run()
    assert len(saved['summary']['fits']) == fits
    assert saved['summary']['reason'] == ('COMPLETE' if fits else 'INSUFFICIENT_REMAINING')


@pytest.mark.parametrize(('remaining', 'fits'), [(9900, 7), (9899.999, 6)])
def test_final_remaining_is_inclusive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                      remaining: float, fits: int) -> None:
    h = Harness(monkeypatch, tmp_path, inherited=15600)
    release = Runtime.release

    def advance(runtime: Runtime) -> None:
        release(runtime)
        if runtime.index == 5:
            h.utc += 13200 - remaining

    monkeypatch.setattr(Runtime, 'release', advance)
    saved = h.run()
    assert len(saved['summary']['fits']) == fits
    assert saved['summary']['reason'] == ('COMPLETE' if fits == 7 else 'INSUFFICIENT_REMAINING')
