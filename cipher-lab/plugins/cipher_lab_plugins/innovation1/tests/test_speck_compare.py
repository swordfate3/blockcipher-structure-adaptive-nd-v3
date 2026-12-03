"""Real stage/score/store orchestration over inert arithmetic and temporary artifacts."""
from __future__ import annotations

import io
import json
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
from cipher_lab_plugins.innovation1.four_single.config import SLOT, make_policy
from cipher_lab_plugins.innovation1.resources import Resources
from cipher_lab_plugins.innovation1.single_train.data import PairBatch
from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE, SLOTS, estimate

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.execution import Clocks, Meter

SOURCE = {'fixture/owner.py': '1' * 64}
NOW = datetime(2026, 12, 3, tzinfo=UTC)
RECIPE = replace(COMPARE, training=replace(COMPARE.training, batches_per_epoch=18,
    batch_groups=4, dev_groups=8, test_groups=8, eval_batch_groups=4))


def panel(split: str, groups: int, index: int, namespace: str) -> PairBatch:
    x = np.zeros((groups, 1, 2, 8), np.uint8)
    x[:, 0, 0, 0] = np.arange(groups, dtype=np.uint8)
    return PairBatch(x, np.tile(np.array([[0], [1]], np.uint8), (groups // 2, 1)),
                     split, index, namespace)


class Harness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path, fault: str = '') -> None:
        self.wall = self.utc = 0.
        self.fault, self.source = fault, SOURCE
        self.readers: list[Reader] = []
        self.runtimes: list[Runtime] = []
        self.test_panels: list[PairBatch] = []
        self.gates: list[Any] = []
        self.providers = self.writes = 0
        clocks = Clocks(lambda: self.wall, lambda: 0., lambda: NOW + timedelta(seconds=self.utc))
        policy = make_policy(RECIPE, clocks, started_at=NOW)
        self.res = Resources(Meter(policy, clocks, lambda: 32))
        self.store = RunStore.claim(root, RECIPE.run_id, output_bytes=policy.output_bytes,
            needs_models=True, model_slots=SLOTS, source_supplier=lambda: self.source)
        self.store.write_snapshot(dict(recipe=RECIPE.to_dict(),
                                       policy=dict(deadline_utc=policy.deadline_utc)))
        self.install(monkeypatch)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cipher_lab_plugins.innovation1.speck_compare import data, training

        # Only production admission (not behavior under test) is scaled to artificial rows.
        monkeypatch.setattr(training, 'official', lambda *args: None)
        monkeypatch.setattr(training, 'fit_reader', partial(Reader, self))
        monkeypatch.setattr(training, 'CompareRuntime', partial(Runtime, self))
        monkeypatch.setattr(training, '_test_gate', self.gate)
        monkeypatch.setattr(data, 'Provider', partial(ArtificialProvider, self))
        read, write = self.store.read_model, self.store.write_model

        def read_best(ref: str, digest: str, size: int) -> bytes:
            assert len(self.runtimes) == 2 and all(len(r.lrs) == 180 for r in self.runtimes)
            assert all(r.released for r in self.readers)
            if self.fault == 'read-best':
                raise ValueError('artificial read failure')
            return read(ref, digest, size)

        def write_best(name: str, raw: bytes, *, replace: bool = False) -> str:
            self.writes += 1
            ref = write(name, raw, replace=replace)
            if self.fault == 'registration':
                return 'model/wrong.pt'
            if self.fault == 'save-wall':
                self.wall += 10800
            return ref

        monkeypatch.setattr(self.store, 'read_model', read_best)
        monkeypatch.setattr(self.store, 'write_model', write_best)

    def gate(self, recipe: Any, res: Resources) -> Any:
        from cipher_lab_plugins.innovation1.speck_compare.data import SharedTest

        assert len(self.runtimes) == 2 and all(r.reloaded for r in self.runtimes)
        assert all(not r.released for r in self.runtimes)

        def poison(*args: Any) -> Any:
            pytest.fail('cipher/private entropy boundary reached')

        gate = SharedTest(recipe, poison, poison, res)
        self.gates.append(gate)
        return gate

    def saved(self) -> dict[str, Any]:
        return read_saved(self.store._root, RECIPE.run_id)

    def run(self) -> dict[str, Any]:
        from cipher_lab_plugins.innovation1.speck_compare import training

        training.execute(RECIPE, self.store, self.res, launch={'device': 'fixture'})
        return self.saved()


class Reader:
    def __init__(self, h: Harness, view: Any, check: Callable[[], None]) -> None:
        self.h, self.view, self.check = h, view, check
        self.cycles: list[int] = []
        self.active = self.released = False
        self.pools = {'SPECK': {'train': {'origin': 'reused'}, 'dev': {'origin': 'reused'}}}
        h.readers.append(self)

    def bind(self, visit: Callable[[str], None]) -> tuple[dict[str, PairBatch], dict[str, Any]]:
        visit('SPECK')
        if self.h.fault == 'fit-wall':
            self.h.wall += 10800
        elif self.h.fault == 'global-wall':
            self.h.wall += 28800
        elif self.h.fault == 'global-utc':
            self.h.utc += 28800
        self.check()
        return {'SPECK': panel('dev', 8, 0, self.view.namespace)}, self.pools

    def activate(self) -> None:
        self.active = True

    def train(self, task: Any, cycle: int) -> PairBatch:
        assert self.active and not self.released and cycle == len(self.cycles)
        self.cycles.append(cycle)
        return panel('train', 4, cycle, self.view.namespace)

    def release_train(self) -> None:
        assert not self.released
        self.released = True


class Runtime:
    def __init__(self, h: Harness, recipe: Any, arm: str, check: Callable[[], None], *,
                 construction: dict[str, Any] | None = None) -> None:
        self.released: bool = False
        assert recipe is RECIPE
        if construction is not None:
            construction['model']['attempted'] += 1
        if h.fault == 'construct':
            raise ValueError('artificial construction failure')
        if arm == 'ResNet':
            assert len(h.runtimes[0].lrs) == 180 and not h.runtimes[0].released
        if construction is not None:
            construction['model']['completed'] += 1
            construction['optimizer'].update(attempted=1, completed=1)
        h.runtimes.append(self)
        self.h, self.arm = h, arm
        self.lrs: list[float] = []
        self.dev_calls = 0
        self.reloaded = self.released = False

    def metadata(self) -> dict[str, Any]:
        return {SLOT: {'parameters': 1087509 if self.arm == 'M' else 85025, 'geometry': {}}}

    def optimizer_evidence(self) -> dict[str, Any]:
        return dict(class_name='Adam', initial_state_entries=0, initial_step=0)

    def observation(self) -> dict[str, Any]:
        return {'arm': self.arm}

    def prepare(self, batch: PairBatch) -> tuple[PairBatch, Any]:
        assert not self.released
        if batch.split == 'test':
            assert self.reloaded and all(r.reloaded for r in self.h.runtimes)
            self.h.test_panels.append(batch)
        return batch, batch.labels

    def update(self, slot: str, task: Any, batch: PairBatch, y: Any, lr: float,
               res: Resources) -> float:
        assert slot == SLOT and batch.index == len(self.lrs)
        self.lrs.append(lr)
        res.reserve('forward_rows', batch.groups)
        if self.h.fault == 'update':
            raise ValueError('artificial update failure')
        res.complete('forward_rows', batch.groups)
        return .5

    def predict(self, slot: str, task: Any, batch: PairBatch) -> Any:
        assert slot == SLOT
        if batch.split == 'dev':
            self.dev_calls += 1
            if self.h.fault == 'dev-short' and self.dev_calls == 2:
                return np.zeros((1, 1))
            if self.h.fault == 'dev-nan' and self.dev_calls == 2:
                return np.full(batch.labels.shape, math.nan)
            if self.h.fault == 'source' and self.dev_calls == 2:
                self.h.source = {'fixture/owner.py': '2' * 64}
            # Lowest BCE epochs 2 and 3 tie. Last epoch must not replace the best.
            epoch = (self.dev_calls - 1) // 2
            strength = (1, 5, 5, 3, 2, 1, 2, 2, 2, 1)[epoch]
        else:
            strength = 2 if self.arm == 'ResNet' else 1
            if self.h.fault == 'second-test' and self.arm == 'ResNet':
                raise ValueError('artificial score failure')
            if self.h.fault == 'shared-wall':
                self.h.wall += 28800
        return strength * (2 * batch.labels.astype(float) - 1)

    def checkpoint_identity(self, source: Any, pools: Any, *, epoch: int, score: float) -> Any:
        assert source == SOURCE and pools == self.h.readers[-1].pools
        return dict(arm=self.arm, epoch=epoch, score=score)

    def checkpoint(self, slot: str, meta: Any) -> bytes:
        assert slot == SLOT
        return canonical(meta).encode('ascii')

    def reload_live(self, raw: bytes, meta: Any) -> dict[str, Any]:
        assert raw == self.checkpoint(SLOT, meta) and not self.released
        if self.h.fault == f'reload-{self.arm}':
            raise ValueError('artificial strict reload failure')
        self.reloaded = True
        return dict(arm=self.arm, checkpoint_slot=f'{self.arm}-best',
            checkpoint_sha256=sha256(raw).hexdigest(), checkpoint_bytes=len(raw),
            epoch=meta['epoch'], dev_bce=meta['score'], model_preserved=True,
            parameter_bindings_preserved=True, optimizer_preserved=True,
            optimizer_rebuilt=False, optimizer_rewound=False,
            optimizer_signature_before='a' * 64, optimizer_signature_after='a' * 64)

    def release(self) -> None:
        assert not self.released
        self.released = True


class ArtificialProvider:
    def __init__(self, h: Harness, recipe: Any, oracle: Any, private: Any,
                 meter: Resources, **kwargs: Any) -> None:
        assert all(r.reloaded for r in h.runtimes) and h.providers == 0
        assert kwargs['streams'].namespace == recipe.namespace and kwargs['task'] == recipe.tasks[0]
        h.providers += 1
        self.h, self.recipe, self.meter = h, recipe, meter

    def panel(self, split: str) -> PairBatch:
        assert split == 'test'
        self.meter.reserve('real_blocks', 16)
        if self.h.fault == 'provider':
            raise ValueError('artificial provider failure')
        self.meter.complete('real_blocks', 16)
        namespace = 'wrong' if self.h.fault == 'test-identity' else self.recipe.namespace
        return panel(split, 8, 0, namespace)


def test_two_full_fits_earliest_bests_and_one_shared_saved_test(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    saved = h.run()
    assert saved['status'] == 'SUCCEEDED', saved['summary']
    summary = saved['summary']
    assert summary['reason'] == 'COMPLETE'
    assert [f['arm'] for f in summary['fits']] == ['M', 'ResNet']
    for f in summary['fits']:
        assert f['status'] == 'COMPLETE' and f['completed_dev_epochs'] == len(f['curves']) == 10
        assert f['updates'] == {'attempted': 180, 'completed': 180}
        assert f['work'] == dict(attempted_optimizer_updates=180, completed_optimizer_updates=180,
                                attempted_forward_rows=800, completed_forward_rows=800)
        assert f['construction'] == dict(model=dict(attempted=1, completed=1),
                                         optimizer=dict(attempted=1, completed=1))
        assert f['best']['epoch'] == 2
        assert f['best']['dev_bce'] == pytest.approx(math.log1p(math.exp(-5)))
        assert f['persisted_reload']['checkpoint_sha256'] == f['best']['sha256']
    assert len(h.gates) == h.providers == 1
    assert len(h.runtimes) == 2 and all(r.reloaded and r.released for r in h.runtimes)
    assert h.runtimes[0].lrs == h.runtimes[1].lrs
    assert h.runtimes[0].lrs[0] == .001 and h.runtimes[0].lrs[-1] == .0001
    assert all(r.cycles == list(range(180)) and r.released for r in h.readers)
    assert len(summary['batch_refs']) == 20
    ledgers: dict[str, list[Any]] = {'M': [], 'ResNet': []}
    base = h.store._root / 'data' / RECIPE.run_id
    for ref in summary['batch_refs']:
        for row in json.loads((base / ref).read_bytes()):
            ledgers[row['arm']].append((row['cycle'], row['digest']))
    assert ledgers['M'] == ledgers['ResNet'] and len(ledgers['M']) == 180
    test = summary['test']
    assert set(test['scores']) == {'M', 'ResNet'}
    assert len([ref for ref in saved['artifacts'] if ref.startswith('dataset/')]) == 1
    raw = (base / test['panel']['ref']).read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        assert set(data.files) == {'metadata', 'ciphertext', 'labels', 'logits_M', 'logits_ResNet'}
        meta = json.loads(data['metadata'].tobytes())
        assert set(meta['best']) == {'M', 'ResNet'} and meta['namespace'] == RECIPE.namespace
        assert data['logits_M'][1, 0] == 1. and data['logits_ResNet'][1, 0] == 2.
    for unit in ('optimizer_updates', 'forward_rows', 'real_blocks', 'null_words'):
        assert (saved['counts'][f'attempted_{unit}']
                == saved['counts'][f'completed_{unit}'] == estimate(RECIPE)[unit])


@pytest.mark.parametrize(('fault', 'status', 'reason', 'fits', 'providers'), [
    ('construct', 'FAILED', 'EXECUTION_FAILED', 1, 0),
    ('update', 'FAILED', 'EXECUTION_FAILED', 1, 0),
    ('dev-short', 'FAILED', 'EXECUTION_FAILED', 1, 0),
    ('dev-nan', 'FAILED', 'EXECUTION_FAILED', 1, 0),
    ('registration', 'FAILED', 'EXECUTION_FAILED', 1, 0),
    ('read-best', 'FAILED', 'EXECUTION_FAILED', 2, 0),
    ('reload-M', 'FAILED', 'EXECUTION_FAILED', 2, 0),
    ('reload-ResNet', 'FAILED', 'EXECUTION_FAILED', 2, 0),
    ('source', 'STOPPED', 'SOURCE_CHANGED', 1, 0),
    ('fit-wall', 'STOPPED', 'ARM_WALL_LIMIT', 1, 0),
    ('save-wall', 'STOPPED', 'ARM_WALL_LIMIT', 1, 0),
    ('global-wall', 'STOPPED', 'ARM_WALL_LIMIT', 1, 0),
    ('global-utc', 'STOPPED', 'DEADLINE', 1, 0),
    ('provider', 'FAILED', 'EXECUTION_FAILED', 2, 1),
    ('second-test', 'FAILED', 'EXECUTION_FAILED', 2, 1),
    ('test-identity', 'FAILED', 'EXECUTION_FAILED', 2, 1),
    ('shared-wall', 'STOPPED', 'WALL_LIMIT', 2, 1),
])
def test_failure_keeps_paid_prefix_and_never_publishes_partial_comparison(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str, status: str,
        reason: str, fits: int, providers: int) -> None:
    h = Harness(monkeypatch, tmp_path, fault)
    saved = h.run()
    summary = saved['summary']
    assert (saved['status'], summary['reason']) == (status, reason), summary
    assert len(summary['fits']) == fits and h.providers == providers
    assert summary['test'] is None
    assert all(r.released for r in h.readers) and all(r.released for r in h.runtimes)
    if fault == 'construct':
        assert summary['fits'][0]['construction'] == dict(
            model=dict(attempted=1, completed=0), optimizer=dict(attempted=0, completed=0))
    if fault == 'update':
        assert summary['fits'][0]['updates'] == {'attempted': 1, 'completed': 0}
        assert summary['pending'][0]['attempted'] and not summary['pending'][0]['completed']
        assert saved['counts']['attempted_forward_rows'] == 4
        assert saved['counts']['completed_forward_rows'] == 0
        assert summary['fits'][0]['work'] == dict(attempted_optimizer_updates=1,
            completed_optimizer_updates=0, attempted_forward_rows=4, completed_forward_rows=0)
    if fault == 'test-identity':
        assert not h.test_panels
        assert saved['counts']['completed_forward_rows'] == 1600
    if fault in ('dev-short', 'dev-nan'):
        assert summary['fits'][0]['curves'] == []
        assert saved['counts']['attempted_forward_rows'] == 80
        assert saved['counts']['completed_forward_rows'] == 76


def test_both_real_readers_start_cycle0_and_use_identical_historical_shuffle(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from cipher_lab_plugins.innovation1.speck_compare.config import fit_recipe
    from cipher_lab_plugins.innovation1.speck_compare.data import fit_reader
    from cipher_lab_plugins.innovation1.tests.test_speck64_r7_40epoch import ArtificialRng, _archive

    old, original, _ = _archive(tmp_path)
    recipe = replace(COMPARE, training=replace(old.training, epochs=10))
    monkeypatch.setattr(np.random, 'default_rng', ArtificialRng)
    sequences = []
    original_open = Path.open

    def only_fixture(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path in original  # excludes every old model/TEST path
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', only_fixture)
    for arm in ('M', 'ResNet'):
        view = replace(fit_recipe(recipe, arm), pool_source=old.pool_source)
        reader = fit_reader(view, lambda: None)
        dev, _ = reader.bind(lambda _: None)
        assert dev['SPECK'].namespace == view.namespace
        reader.activate()
        sequences.append([reader.train(view.tasks[0], u).digest for u in range(90)])
        reader.release_train()
    assert sequences[0] == sequences[1] and len(set(sequences[0])) == 90


def test_partial_or_bad_reload_cannot_construct_a_test_provider(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from copy import deepcopy

    from cipher_lab_plugins.innovation1.speck_compare import data

    h = Harness(monkeypatch, tmp_path)
    summary = h.run()['summary']
    reloads = {f['arm']: f['persisted_reload'] for f in summary['fits']}
    for fault in ('partial', 'missing-arm', 'proof', 'digest'):
        fits, proofs = deepcopy(summary['fits']), deepcopy(reloads)
        if fault == 'partial':
            fits[1]['completed_dev_epochs'] = 9
        elif fault == 'missing-arm':
            proofs.pop('M')
        elif fault == 'proof':
            proofs['M']['model_preserved'] = False
        else:
            proofs['M']['checkpoint_sha256'] = 'f' * 64
        gate = data.SharedTest(RECIPE, lambda *a: (0, 0), lambda size: bytes(size), h.res)
        with pytest.raises(ValueError):
            gate.test(fits, proofs, lambda _: None)
        assert not gate.consumed
    assert h.providers == 1


def test_owner_storage_failure_after_best_replacement_is_not_complete(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    atomic, fail_next = h.store._atomic, False

    def fail_registration(target: Path, raw: bytes) -> None:
        nonlocal fail_next
        if fail_next:
            assert target.name == 'run.json'
            fail_next = False
            raise OSError('artificial registration failure')
        atomic(target, raw)
        if target.suffix == '.pt' and h.writes == 2:
            fail_next = True

    def no_second_seal(*args: Any) -> None:
        pytest.fail('controller attempted finalize after owner storage seal')

    monkeypatch.setattr(h.store, '_atomic', fail_registration)
    monkeypatch.setattr(h.store, 'finalize', no_second_seal)
    saved = h.run()
    assert saved['status'] == 'FAILED' and saved['summary']['reason'] == 'WRITE_FAILED'
    assert h.providers == 0 and len(h.runtimes) == 1 and h.runtimes[0].released
    assert saved['summary']['progress']['location']['phase'] == 'best-save'
    assert 'test' not in saved['summary']
    assert 'fits' not in saved['summary']  # RunStore's bounded failure seal trims the main list.
    progress = saved['summary']['progress']
    assert len(canonical({'progress': progress}).encode('ascii')) < 128 * 1024
    assert len(progress['fits']) == 1
    fit = progress['fits'][0]
    assert fit['arm'] == 'M' and fit['status'] == 'TRAINING'
    assert fit['completed_dev_epochs'] == len(fit['curves']) == 2
    assert [point['epoch'] for point in fit['curves']] == [1, 2]
    assert fit['updates'] == dict(attempted=36, completed=36) and fit['best'] is None
    assert 'optimizer' not in fit and 'pending' not in fit
    from cipher_lab_plugins.innovation1.speck_compare.report import render

    def forbid_read(*args: Any, **kwargs: Any) -> Any:
        pytest.fail('saved-only failure report attempted file IO')

    monkeypatch.setattr(Path, 'open', forbid_read)
    files = render(saved)
    for name in ('index.html', 'report.md'):
        text = files[name].decode()
        assert '2 个完整 DEV 点' in text and 'fit 未启动' not in text
        assert text.count('<circle ') == 4  # two retained BCE and two retained ACC points


def test_invalid_numeric_summary_seals_last_valid_prefix_not_running(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    original = Runtime.observation

    def invalid(runtime: Runtime) -> dict[str, Any]:
        return dict(original(runtime), invalid=float('nan'))

    monkeypatch.setattr(Runtime, 'observation', invalid)
    saved = h.run()
    assert saved['status'] == 'FAILED'
    assert saved['summary']['reason'] == 'COMPARE_SUMMARY_INVALID'
    assert saved['summary']['progress']['scope'] == 'LAST_COMMITTED_BEFORE_INVALID'
    assert h.providers == 0 and h.runtimes[0].released


@pytest.mark.parametrize(('corruption', 'providers'), [('ledger', 0), ('test', 1)])
def test_owner_verifies_opaque_bytes_before_test_and_before_complete(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, corruption: str, providers: int) -> None:
    from cipher_lab_plugins.innovation1.speck_compare import training

    h = Harness(monkeypatch, tmp_path)
    write_payload, write_dataset = h.store.write_payload, h.store.write_dataset
    changed: list[tuple[Path, bytes]] = []

    def corrupt(ref: str) -> None:
        path = tmp_path / 'data' / RECIPE.run_id / ref
        raw = path.read_bytes()
        bad = bytes([raw[0] ^ 1]) + raw[1:]  # same length, different bytes, unchanged registration
        path.write_bytes(bad)
        changed.append((path, bad))

    def payload(name: str, value: Any) -> str:
        ref = write_payload(name, value)
        if corruption == 'ledger' and not changed:
            corrupt(ref)
        return ref

    def dataset(name: str, raw: bytes) -> str:
        ref = write_dataset(name, raw)
        if corruption == 'test':
            corrupt(ref)
        return ref

    monkeypatch.setattr(h.store, 'write_payload', payload)
    monkeypatch.setattr(h.store, 'write_dataset', dataset)
    # read_saved correctly rejects corrupt artifacts; inspect only the owner's
    # sealed JSON to determine whether it falsely declared scientific completion.
    training.execute(RECIPE, h.store, h.res, launch={'device': 'fixture'})
    saved = json.loads((tmp_path / 'data' / RECIPE.run_id / 'run.json').read_bytes())
    assert saved['status'] == 'FAILED'
    assert saved['summary']['reason'] == 'SAVED_ARTIFACT_INTEGRITY_FAILED'
    assert saved['summary']['test'] is None
    assert len(saved['summary']['fits']) == 2 and h.providers == providers
    assert all(r.reloaded and r.released for r in h.runtimes)
    assert len(changed) == 1 and changed[0][0].read_bytes() == changed[0][1]
    if corruption == 'ledger':
        assert not h.gates
        assert saved['counts']['attempted_real_blocks'] == 0
    else:
        assert saved['counts']['completed_forward_rows'] == 1616
