"""Owner over inert stage/score seams and real temporary RunStore bytes; science=0."""
from __future__ import annotations

import io
import json
import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.innovation1.config import canonical
from cipher_lab_plugins.innovation1.four_single import training as common
from cipher_lab_plugins.innovation1.four_single.config import FourSingleRecipe
from cipher_lab_plugins.innovation1.four_single.runtime import Runtime
from cipher_lab_plugins.innovation1.resources import Resources
from cipher_lab_plugins.innovation1.single_train.data import PairBatch
from cipher_lab_plugins.innovation1.structure_experts.config import (
    EXPERIMENT,
    EXPERTS,
    SLOTS,
    RowGeometry,
    estimate,
    fit_recipe,
    fixture_recipe,
    learning_rate,
)

from cipher_lab.artifacts import RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

NOW = datetime(2026, 12, 4, tzinfo=UTC)
SOURCE = {'fixture/owner.py': '1' * 64}
NAMES = ('SPECK', 'SIMON', 'PRESENT')


def panel(split: str, groups: int, namespace: str, index: int = 0) -> PairBatch:
    return PairBatch(np.zeros((groups, 1, 2, 8), np.uint8),
        np.tile(np.array([[0], [1]], np.uint8), (groups // 2, 1)), split, index, namespace)


RECIPE = fixture_recipe(RowGeometry(4, 800, 800, 8, 4), tuple(
    replace(p, dev_digest=panel('dev', 800, p.namespace).digest) for p in EXPERIMENT.sources))


class Harness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path, fault: str = '') -> None:
        from cipher_lab_plugins.innovation1.structure_experts import training

        self.wall = self.cpu = 0.
        self.source, self.fault = SOURCE, fault
        self.events: list[str] = []
        self.runtimes: list[Expert] = []
        self.providers: list[str] = []
        self.gates = 0
        self.readers: list[Reader] = []
        self.router: Router | None = None
        self.training = training
        n = estimate(RECIPE)
        clocks = Clocks(lambda: self.wall, lambda: self.cpu,
                        lambda: NOW + timedelta(seconds=self.wall))
        policy = Policy(2, 28800, 115200, (NOW + timedelta(seconds=28800)).isoformat(),
            n['real_blocks'], 0, 2**30, 2**30, n['optimizer_updates'], n['forward_rows'])
        self.res = Resources(Meter(policy, clocks, lambda: 32))
        self.store = RunStore.claim(root, RECIPE.run_id, output_bytes=2**30,
            needs_models=True, model_slots=SLOTS, source_supplier=lambda: self.source)
        self.store.write_snapshot(dict(recipe=RECIPE.to_dict()))
        self.install(monkeypatch)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cipher_lab_plugins.innovation1.structure_experts import data

        monkeypatch.setattr(self.training, 'official', lambda *a: None)
        monkeypatch.setattr(self.training, 'ExpertPools', partial(Pools, self))
        monkeypatch.setattr(self.training, 'ExpertRuntime', partial(Expert, self))
        monkeypatch.setattr(self.training, 'RouterRuntime', partial(Router, self))
        monkeypatch.setattr(self.training, 'train_stage', self.stage)
        monkeypatch.setattr(self.training, 'score', self.score)
        monkeypatch.setattr(self.training, '_test_gate', self.gate)
        monkeypatch.setattr(data, 'Provider', partial(Provider, self))

    def stage(self, view: Any, reader: Any, runtime: Any, res: Resources,
              summary: Any, dev: Any, hooks: Any, **kw: Any) -> int:
        assert set(dev) == set(NAMES) and reader.active
        assert set(kw) == {'lr_at_task'}
        for cycle, index in ((0, 0), (0, 1), (0, 2), (15999, 2)):
            assert kw['lr_at_task'](cycle, index) == learning_rate(RECIPE, cycle, index)
        for epoch in range(1, 11):
            hooks.location(dict(phase='train', epoch=epoch))
            if self.fault == 'update':
                res.reserve('optimizer_updates', 1)
                res.reserve('forward_rows', 4)
                summary['updates']['SPECK']['attempted'] += 1
                summary['pending'].append(dict(attempted=True, completed=False, lr=.001))
                raise ValueError('fake update failure')
            if self.fault == 'source' and epoch == 2:
                self.source = {'fixture/owner.py': '2' * 64}
            if self.fault == 'active-wall':
                self.wall += 7200
                res.check()
            for unit, amount in (('optimizer_updates', 4800),
                ('forward_rows', 4800 * 4 + 3 * 800)):
                res.reserve(unit, amount)
                res.complete(unit, amount)
            for task in NAMES:
                summary['updates'][task]['attempted'] += 1600
                summary['updates'][task]['completed'] += 1600
            summary['pending'].append(dict(epoch=epoch, expert=runtime.expert))
            hooks.flush()
            value = .2 if epoch in (2, 3) else .5
            scores = {t: dict(groups=800, bce=value + .01 * i, accuracy=.6)
                      for i, t in enumerate(NAMES)}
            macro = math.fsum(v['bce'] for v in scores.values()) / 3
            if self.fault == 'nonfinite' and epoch == 2:
                scores['SIMON']['bce'] = math.nan
            summary['curves'].append(dict(epoch=epoch, dev=scores, macro_dev_bce=macro,
                train_bce=dict.fromkeys(NAMES, .4)))
            assert hooks.after_epoch(epoch, macro, {}, epoch * 4800) is None
            if self.fault == 'partial':
                return 1
        return 10

    def score(self, task: Any, batch: PairBatch, runtime: Any, chunk: int,
              res: Resources, at_row: Any) -> Any:
        assert all(r.frozen for r in self.runtimes)
        phase = 'calibration' if batch.split == 'train' else 'test'
        self.events.append(f'{phase}:{task.cipher}:{runtime.expert}')
        res.reserve('forward_rows', batch.groups)
        if self.fault == 'calibration' or (self.fault == 'test-score' and phase == 'test'):
            raise ValueError('fake score failure')
        res.complete('forward_rows', batch.groups)
        logits = (2 * batch.labels.astype(np.float64) - 1) * (1 + EXPERTS.index(runtime.expert))
        return dict(groups=batch.groups, bce=.1 + .01 * EXPERTS.index(runtime.expert),
                    accuracy=.7), logits

    def gate(self, recipe: Any, res: Resources, **kwargs: Any) -> Any:
        from cipher_lab_plugins.innovation1.structure_experts.data import FreshTests

        self.gates += 1
        assert all(r.frozen for r in self.runtimes)
        assert self.router is not None and self.router.loaded and self.router.steps == 200
        committed = cast(dict[str, Any], self.store._record['summary'])
        assert committed['selection'] == kwargs['selection']
        self.events.append('gate')

        def poison(*a: Any) -> Any:
            pytest.fail('real cipher or private entropy requested')

        return FreshTests(recipe, dict.fromkeys(NAMES, poison), poison, res, **kwargs)

    def run(self) -> dict[str, Any]:
        self.training.execute(RECIPE, self.store, self.res, launch={'device': 'fixture'})
        return cast(dict[str, Any], json.loads((self.store._data / 'run.json').read_bytes()))


class Pools:
    def __init__(self, h: Harness, recipe: Any, check: Any) -> None:
        self.h, self.recipe, self.check = h, recipe, check
        self.historical_costs = dict(sources=[dict(run_id='artificial-old', data={
            'status': 'UNKNOWN'}, training={'status': 'UNKNOWN'})],
            basis='verified-manifest-only; source-run-total; no allocation')

    def bind(self) -> Any:
        self.h.events.append('bind')
        self.h.wall += 2.
        if self.h.fault == 'pool':
            raise ValueError('fake bad source pool')
        return ({p.cipher: panel('dev', 800, p.namespace) for p in self.recipe.sources},
                {p.cipher: dict(fit={'digest': 'a' * 64},
                    calibration={'digest': panel('train', 800, p.namespace).digest})
                 for p in self.recipe.sources})

    def fit_reader(self) -> Any:
        if self.h.fault == 'reader-wall':
            self.h.wall += 7200
            self.h.res.check()
        reader = Reader(self.h)
        self.h.readers.append(reader)
        return reader

    def calibration(self, task: Any) -> PairBatch:
        pin = next(p for p in self.recipe.sources if p.cipher == task.cipher)
        return panel('train', 800, pin.namespace)


class Reader:
    def __init__(self, h: Harness) -> None:
        self.h, self.active, self.released = h, False, False

    def activate(self) -> None:
        self.active = True

    def release_train(self) -> None:
        self.released = True
        if self.h.fault == 'release-wall':
            self.h.wall += 7200


class Expert:
    def __init__(self, h: Harness, recipe: Any, expert: str, check: Any, *,
                 construction: Any) -> None:
        self.h, self.expert = h, expert
        self.loaded = self.frozen = self.released = False
        self.meta: Any = None
        construction['model']['attempted'] += 1
        if h.fault == 'construct':
            raise ValueError('fake construction')
        construction['model']['completed'] += 1
        construction['optimizer'].update(attempted=1, completed=1)
        h.runtimes.append(self)
        h.events.append(f'fit:{expert}')

    def metadata(self) -> Any:
        return {'M-best': dict(parameters=1)}

    def optimizer_evidence(self) -> Any:
        return dict(class_name='Adam', initial_state_entries=0)

    def observation(self) -> Any:
        return dict(expert=self.expert)

    def checkpoint_identity(self, source: Any, pools: Any, *, epoch: int, score: float) -> Any:
        return dict(recipe=RECIPE.to_dict(), expert=self.expert, source=source, pools=pools,
                    slot=f'{self.expert}-best', epoch=epoch, score=score)

    def checkpoint(self, slot: str, meta: Any) -> bytes:
        assert slot == 'M-best'
        return canonical(meta).encode()

    def reload_live(self, raw: bytes, metadata: Any) -> Any:
        assert len(self.h.runtimes) == 3 and all(r.released for r in self.h.readers)
        assert raw == canonical(metadata).encode()
        if self.h.fault == f'reload-{self.expert}':
            raise ValueError('fake strict reload failure')
        self.loaded, self.meta = True, metadata
        self.raw = raw
        self.h.events.append(f'reload:{self.expert}')
        return dict(checkpoint_sha256=sha256(raw).hexdigest(), checkpoint_bytes=len(raw),
            checkpoint_slot=f'{self.expert}-best', epoch=metadata['epoch'],
            dev_bce=metadata['score'], model_preserved=True, optimizer_preserved=True,
            parameter_bindings_preserved=True, optimizer_rebuilt=False, optimizer_rewound=False,
            optimizer_signature_before='a' * 64, optimizer_signature_after='a' * 64,
            state_sha256='b' * 64)

    def freeze(self) -> Any:
        assert self.loaded
        self.frozen = True
        self.h.events.append(f'freeze:{self.expert}')
        return dict(identity=self.meta, checkpoint_sha256=sha256(self.raw).hexdigest(),
            checkpoint_bytes=len(self.raw), state_sha256='b' * 64,
            requires_grad=False, training=False)

    def assert_frozen(self) -> None:
        assert self.frozen
        if self.h.fault == 'freeze' and self.h.router is not None:
            raise ValueError('fake buffer mutation')

    def release(self) -> None:
        self.released = True


class Router:
    def __init__(self, h: Harness, recipe: Any, check: Any, *, construction: Any) -> None:
        self.h, self.steps, self.loaded = h, 0, False
        h.router = self
        construction['model'].update(attempted=1, completed=1)
        construction['optimizer'].update(attempted=1, completed=1)

    def optimizer_evidence(self) -> Any:
        return dict(class_name='Adam', initial_state_entries=0)

    @property
    def last_completed_update(self) -> tuple[int, float | None]:
        return self.steps, .2 if self.steps else None

    def update(self, costs: torch.Tensor, res: Resources) -> float:
        assert costs.dtype == torch.float64 and costs.shape == (3, 3)
        assert not costs.requires_grad
        assert len([e for e in self.h.events if e.startswith('calibration:')]) == 9
        res.reserve('forward_rows', 3)
        if self.h.fault == 'router-update':
            raise ValueError('fake router failure')
        res.complete('forward_rows', 3)
        self.steps += 1
        return .2

    def checkpoint_identity(self, source: Any, pools: Any, experts: Any,
                            calibration: Any, *, step: int) -> Any:
        assert self.steps == step == 200 and set(experts) == set(EXPERTS)
        return dict(step=step, slot='router-final', experts=experts,
                    calibration=calibration.tolist())

    def checkpoint(self, metadata: Any) -> bytes:
        return canonical(metadata).encode()

    def reload_live(self, raw: bytes, metadata: Any) -> Any:
        assert raw == canonical(metadata).encode()
        if self.h.fault == 'router-reload':
            raise ValueError('fake router reload')
        self.loaded = True
        return dict(checkpoint_sha256=sha256(raw).hexdigest(), checkpoint_bytes=len(raw),
                    checkpoint_slot='router-final', step=200)

    def choices(self, res: Resources) -> dict[str, int]:
        assert self.loaded
        res.reserve('forward_rows', 3)
        res.complete('forward_rows', 3)
        return dict(zip(NAMES, (0, 1, 2), strict=True))

    def release(self) -> None:
        pass


class Provider:
    def __init__(self, h: Harness, recipe: Any, oracle: Any, private: Any,
                 meter: Resources, **kw: Any) -> None:
        assert h.gates == 1 and kw['streams'].namespace == recipe.namespace
        self.h, self.recipe, self.res, self.task = h, recipe, meter, kw['task']
        h.providers.append(self.task.cipher)

    def panel(self, split: str) -> PairBatch:
        assert split == 'test'
        if self.h.fault == 'provider':
            raise ValueError('fake provider failure')
        self.res.reserve('real_blocks', 16)
        self.res.complete('real_blocks', 16)
        return panel('test', 8, self.recipe.namespace)


def test_newowner_three_complete_fits_earliest_best_frozen_router_and_three_saved_columns(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    saved = h.run()
    assert saved['status'] == 'SUCCEEDED', saved['summary']
    s = saved['summary']
    assert [f['best']['epoch'] for f in s['fits']] == [2, 2, 2]
    assert all(f['completed_dev_epochs'] == len(f['curves']) == 10 for f in s['fits'])
    assert s['fits'][0]['budget']['wall_limit_seconds'] == 7198.
    assert s['fits'][0]['budget']['future_phase_wall_reserve_seconds'] == 21600
    assert h.providers == list(NAMES) and h.gates == 1
    assert h.events.index('freeze:S') < h.events.index('calibration:SPECK:W')
    assert h.events.index('calibration:PRESENT:S') < h.events.index('gate')
    assert len([e for e in h.events if e.startswith('test:')]) == 9
    assert s['router']['updates'] == dict(attempted=200, completed=200)
    assert len(s['router']['curve']) == 200
    assert set(s['selection']['policies']) == {
        'always_W', 'always_R', 'always_S', 'best_single', 'fixed', 'dev_lookup', 'learned'}
    assert len([ref for ref in saved['artifacts'] if ref.startswith('model/')]) == 4
    for task in NAMES:
        entry = s['test']['panels'][task]
        raw = (h.store._data / entry['ref']).read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            assert set(data.files) == {'metadata', 'ciphertext', 'labels',
                                      'logits_W', 'logits_R', 'logits_S'}
            assert all(data['logits_' + e].dtype == np.float64 for e in EXPERTS)
            assert json.loads(data['metadata'].tobytes())['selection'] == s['selection']
    for unit, expected in [('optimizer_updates', 144200), ('forward_rows', 655875),
                           ('real_blocks', 48), ('null_words', 0)]:
        assert (saved['counts']['attempted_' + unit]
                == saved['counts']['completed_' + unit] == expected)
    assert all(r.released for r in h.runtimes + h.readers)
    assert s['criteria']['complementarity']['useful'] is False
    delta = s['test']['results']['deltas']['learned']['best_single']
    assert delta['tasks']['SPECK']['bce'] == 0
    assert delta['tasks']['SIMON']['bce'] == pytest.approx(.01)
    assert delta['tasks']['PRESENT']['bce'] == pytest.approx(.02)


@pytest.mark.parametrize('fault', ['pool', 'construct', 'partial', 'nonfinite',
    'reload-W', 'reload-R', 'reload-S', 'calibration', 'router-update', 'router-reload', 'freeze'])
def test_newowner_pretest_failure_never_constructs_factory_or_labels(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str) -> None:
    h = Harness(monkeypatch, tmp_path, fault)
    saved = h.run()
    assert saved['status'] == 'FAILED', saved['summary']
    assert h.gates == 0 and h.providers == []
    assert saved['counts']['attempted_real_blocks'] == 0
    assert saved['summary']['test'] is None
    fits = saved['summary']['fits']
    if fault == 'pool':
        assert fits == []
    elif fault in ('construct', 'partial', 'nonfinite'):
        assert len(fits) == 1
        assert fits[0]['completed_dev_epochs'] == (0 if fault == 'construct' else 1)
    else:
        assert len(fits) == 3 and all(f['status'] == 'COMPLETE' for f in fits)
    if fault == 'router-update':
        assert saved['summary']['router']['updates'] == dict(attempted=1, completed=0)
    if fault == 'router-reload':
        assert saved['summary']['router']['updates'] == dict(attempted=200, completed=200)


@pytest.mark.parametrize('kind', ['ledger', 'model', 'test'])
def test_newowner_opaque_integrity_at_both_barriers(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str) -> None:
    h = Harness(monkeypatch, tmp_path)
    attr = {'ledger': 'write_payload', 'model': 'write_model', 'test': 'write_dataset'}[kind]
    original = getattr(h.store, attr)

    def corrupt(*args: Any, **kwargs: Any) -> str:
        ref = cast(str, original(*args, **kwargs))
        path = (tmp_path / 'models' / RECIPE.run_id / Path(ref).name
                if kind == 'model' else h.store._data / ref)
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        return ref

    monkeypatch.setattr(h.store, attr, corrupt)
    saved = h.run()
    assert saved['status'] == 'FAILED'
    assert h.gates == (1 if kind == 'test' else 0)
    assert saved['summary'].get('test') is None


@pytest.mark.parametrize('barrier', ['test-gate', 'final-artifact-verify', 'postprocess-close'])
def test_opaque_barrier_follows_last_snapshot_before_factory_or_complete(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, barrier: str) -> None:
    h = Harness(monkeypatch, tmp_path)
    snapshot = h.store.write_snapshot
    changed = False

    def corrupt_after_snapshot(value: Any) -> None:
        nonlocal changed
        snapshot(value)
        if value['summary']['location']['phase'] == barrier and not changed:
            ref = value['summary']['batch_refs'][0]
            path = h.store._data / ref
            raw = path.read_bytes()
            path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
            changed = True

    monkeypatch.setattr(h.store, 'write_snapshot', corrupt_after_snapshot)
    saved = h.run()
    assert changed and saved['status'] == 'FAILED'
    assert saved['summary']['reason'] == 'SAVED_ARTIFACT_INTEGRITY_FAILED'
    assert saved['summary']['test'] is None
    assert h.gates == (0 if barrier == 'test-gate' else 1)


@pytest.mark.parametrize('change', ['corrupt-json', 'rewrite-selection',
                                   'commit-selection', 'commit-recipe'])
def test_test_gate_requires_current_owner_snapshot_and_live_selection(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: str) -> None:
    h = Harness(monkeypatch, tmp_path)
    snapshot = h.store.write_snapshot
    path = h.store._data / 'run.json'
    changed: bytes | None = None

    def after_snapshot(value: Any) -> None:
        nonlocal changed
        snapshot(value)
        if value['summary']['location']['phase'] != 'test-gate':
            return
        raw = path.read_bytes()
        if change.startswith('commit-'):
            record = json.loads(raw)
            record['summary']['selection']['policies']['learned']['SPECK'] = 1
            if change == 'commit-selection':
                snapshot(dict(summary=record['summary']))
            else:
                record['recipe']['training']['test_groups'] = 4
                snapshot(dict(recipe=record['recipe']))
        else:
            damaged = (b'!' + raw[1:] if change == 'corrupt-json' else raw.replace(
                b'"learned":{"PRESENT":2,"SIMON":1,"SPECK":0}',
                b'"learned":{"PRESENT":2,"SIMON":1,"SPECK":1}', 1))
            assert len(damaged) == len(raw) and damaged != raw
            if change == 'rewrite-selection':
                policies = json.loads(damaged)['summary']['selection']['policies']
                assert policies['learned']['SPECK'] == 1
            path.write_bytes(damaged)
        changed = path.read_bytes()

    monkeypatch.setattr(h.store, 'write_snapshot', after_snapshot)
    h.training.execute(RECIPE, h.store, h.res, launch={'device': 'fixture'})
    assert changed is not None
    assert h.gates == 0 and h.providers == []
    assert h.res.snapshot()['attempted_real_blocks'] == 0
    assert h.res.snapshot()['completed_optimizer_updates'] == 144200
    assert h.store._sealed
    if change.startswith('commit-'):
        record = json.loads(path.read_bytes())
        assert (record['status'], record['summary']['reason'], record['summary']['test']) == (
            'FAILED', 'SAVED_ARTIFACT_INTEGRITY_FAILED', None)
    else:
        # Loss of ownership leaves the original evidence and no verified terminal.
        assert path.read_bytes() == changed and h.store._frozen_sha is None
        assert h.store._record['status'] == 'RUNNING'


def test_final_snapshot_and_opaque_barrier_still_share_postprocess_active_cap(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    snapshot = h.store.write_snapshot

    def late(value: Any) -> None:
        snapshot(value)
        if value['summary']['location']['phase'] == 'postprocess-close':
            h.wall += 7200

    monkeypatch.setattr(h.store, 'write_snapshot', late)
    saved = h.run()
    assert (saved['status'], saved['summary']['reason']) == ('STOPPED', 'ARM_WALL_LIMIT')
    assert saved['summary']['test'] is None
    assert saved['summary']['criteria']['test_trend'] is None


def test_fix1_test_and_trend_only_publish_in_successful_terminal(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    snapshot = h.store.write_snapshot
    published: list[Any] = []

    def observe(value: Any) -> None:
        summary = value['summary']
        criteria = summary.get('criteria')
        if (summary.get('test') is not None
                or criteria is not None and criteria['test_trend'] is not None):
            published.append(summary['location'].copy())
        snapshot(value)

    monkeypatch.setattr(h.store, 'write_snapshot', observe)
    saved = h.run()
    assert saved['status'] == 'SUCCEEDED'
    assert saved['summary']['test'] is not None
    assert saved['summary']['criteria']['test_trend'] is not None
    assert published == []


@pytest.mark.parametrize('clock', ['wall', 'cpu'])
def test_fix2_freeze_validation_cost_checked_before_factory(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clock: str) -> None:
    h = Harness(monkeypatch, tmp_path)
    frozen = Expert.assert_frozen
    crossed = False

    def expensive(runtime: Expert) -> None:
        nonlocal crossed
        frozen(runtime)
        summary = cast(dict[str, Any], h.store._record['summary'])
        if summary['location']['phase'] == 'test-gate' and not crossed:
            crossed = True
            if clock == 'wall':
                h.wall += 7200
            else:
                h.cpu += 115200

    monkeypatch.setattr(Expert, 'assert_frozen', expensive)
    saved = h.run()
    assert crossed and saved['status'] == 'STOPPED'
    assert h.gates == 0 and h.providers == []
    assert saved['counts']['attempted_real_blocks'] == 0
    assert saved['counts']['completed_optimizer_updates'] == 144200


def test_fix2_fit_closing_snapshot_is_inside_effective_active_budget(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    snapshot = h.store.write_snapshot
    crossed = False

    def late(value: Any) -> None:
        nonlocal crossed
        snapshot(value)
        fits = value['summary']['fits']
        if len(fits) == 1 and fits[0]['status'] == 'COMPLETE' and not crossed:
            crossed = True
            h.wall += 7200

    monkeypatch.setattr(h.store, 'write_snapshot', late)
    saved = h.run()
    assert crossed
    assert (saved['status'], saved['summary']['reason']) == ('STOPPED', 'ARM_WALL_LIMIT')
    assert len(saved['summary']['fits']) == 1 and h.gates == 0
    assert saved['summary']['fits'][0]['updates'] == dict(attempted=48000, completed=48000)


def test_fix2_success_encode_cost_checked_before_terminal_finalize(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    encode = h.training._encode
    crossed = False

    def slow(value: Any) -> bytes:
        nonlocal crossed
        raw = encode(value)
        if value.get('reason') == 'COMPLETE' and not crossed:
            crossed = True
            h.wall += 28800
        return cast(bytes, raw)

    monkeypatch.setattr(h.training, '_encode', slow)
    saved = h.run()
    assert crossed and saved['status'] == 'STOPPED'
    assert saved['summary']['test'] is None
    assert saved['summary']['criteria']['test_trend'] is None
    assert saved['counts']['completed_forward_rows'] == 655875


def test_newowner_storage_seal_retains_actual_curves_and_cost_not_notstarted(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    atomic = h.store._atomic
    writes = 0

    def fail(path: Path, raw: bytes) -> None:
        nonlocal writes
        if path.suffix == '.pt':
            writes += 1
            if writes == 2:
                raise OSError('artificial media failure')
        atomic(path, raw)

    monkeypatch.setattr(h.store, '_atomic', fail)
    saved = h.run()
    assert saved['status'] == 'FAILED' and saved['summary']['reason'] == 'WRITE_FAILED'
    assert h.gates == 0
    progress = saved['summary']['progress']
    assert len(progress['fits'][0]['curves']) == 2
    assert progress['fits'][0]['updates'] == dict(attempted=9600, completed=9600)
    assert len(canonical(progress)) < 128 * 1024
    from cipher_lab_plugins.innovation1.structure_experts.report import render

    saved.update(run_ref=f'data/{RECIPE.run_id}/run.json', run_sha256='c' * 64)
    text = render(saved)['index.html'].decode()
    assert '2 个完整 DEV 点' in text and '未启动' not in text


def test_newowner_failed_update_retains_nonrefundable_attempted_prefix(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path, 'update')
    saved = h.run()
    assert saved['status'] == 'FAILED' and h.gates == 0
    assert saved['summary']['fits'][0]['updates'] == dict(attempted=1, completed=0)
    assert saved['summary']['pending'][-1]['completed'] is False
    assert saved['counts']['attempted_optimizer_updates'] == 1
    assert saved['counts']['completed_optimizer_updates'] == 0
    assert saved['counts']['attempted_forward_rows'] == 4


@pytest.mark.parametrize(('fault', 'reason'), [('source', 'SOURCE_CHANGED'),
    ('active-wall', 'ARM_WALL_LIMIT'), ('reader-wall', 'ARM_WALL_LIMIT'),
    ('release-wall', 'ARM_WALL_LIMIT')])
def test_newowner_stopped_never_constructs_test(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str, reason: str) -> None:
    h = Harness(monkeypatch, tmp_path, fault)
    saved = h.run()
    assert (saved['status'], saved['summary']['reason']) == ('STOPPED', reason)
    assert h.gates == 0 and saved['counts']['attempted_real_blocks'] == 0
    assert saved['summary']['fits'][0]['budget']['wall_limit_seconds'] == 7198.


@pytest.mark.parametrize(('wall', 'utc', 'expected', 'status'), [
    (0., 0., 7198., 'SUCCEEDED'), (100., 100., 7098., 'SUCCEEDED'),
    (7198., 7198., None, 'STOPPED'), (0., 7198., None, 'STOPPED'),
])
def test_admission_reserves_future_caps_but_does_not_require_all_four_full_caps(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wall: float, utc: float,
        expected: float | None, status: str) -> None:
    h = Harness(monkeypatch, tmp_path)
    h.wall = wall
    # UTC can advance without monotonic time; admission uses the smaller budget.
    clocks = h.res.meter._clocks
    h.res.meter._clocks = Clocks(clocks.wall, clocks.cpu,
        lambda: NOW + timedelta(seconds=h.wall + utc - wall))
    saved = h.run()
    assert saved['status'] == status, saved['summary']
    if expected is not None:
        assert saved['summary']['fits'][0]['budget']['effective_wall_seconds'] == expected
    else:
        assert saved['summary']['fits'] == [] and h.gates == 0


def test_suffix_insufficient_units_stops_before_constructing_any_model(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    h.res.meter._policy = replace(h.res.meter._policy, forward_rows=655874)
    saved = h.run()
    assert saved['status'] == 'FAILED'
    assert h.runtimes == [] and h.gates == 0


@pytest.mark.parametrize('fault', ['missing-expert', 'freeze', 'bad-router', 'policy'])
def test_fresh_test_rejects_invalid_saved_capabilities_before_any_provider(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str) -> None:
    from copy import deepcopy

    from cipher_lab_plugins.innovation1.structure_experts.data import FreshTests

    h = Harness(monkeypatch, tmp_path)
    selection = deepcopy(h.run()['summary']['selection'])
    if fault == 'missing-expert':
        selection['experts'].pop('W')
    elif fault == 'freeze':
        selection['experts']['R']['training'] = True
    elif fault == 'bad-router':
        selection['router']['step'] = 199
    else:
        selection['policies']['learned']['SPECK'] = True
    with pytest.raises(ValueError):
        FreshTests(RECIPE, dict.fromkeys(NAMES, lambda *a: (0, 0)), bytes, h.res,
                   selection=selection)
    assert h.providers == list(NAMES)


def test_fresh_tests_consumed_attempt_and_encode_rejects_nonfp64_or_wrong_namespace(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.data import FreshTests, encode_test

    h = Harness(monkeypatch, tmp_path)
    selection = h.run()['summary']['selection']
    gates = FreshTests(RECIPE, dict.fromkeys(NAMES, lambda *a: (0, 0)), bytes, h.res,
                       selection=selection)
    batch = panel('test', 8, RECIPE.namespace)
    monkeypatch.setattr(Provider, 'panel', lambda *a: batch)
    assert gates.test(RECIPE.tasks[0], lambda _: None) is batch
    with pytest.raises(ValueError, match='TEST_ORDER'):
        gates.test(RECIPE.tasks[0], lambda _: None)
    columns = {e: np.zeros((8, 1), np.float64) for e in EXPERTS}
    columns['R'] = np.zeros((8, 1), np.float32)
    with pytest.raises(ValueError, match='TEST_LOGITS'):
        encode_test(batch, RECIPE.tasks[0], RECIPE, SOURCE, logits=columns, selection=selection)
    columns['R'] = np.zeros((8, 1), np.float64)
    with pytest.raises(ValueError, match='TEST_PANEL_IDENTITY'):
        encode_test(panel('test', 8, 'wrong'), RECIPE.tasks[0], RECIPE, SOURCE,
                    logits=columns, selection=selection)


@pytest.mark.parametrize('fault', ['provider', 'test-score'])
def test_late_failure_keeps_counts_without_claiming_complete_test_comparison(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str) -> None:
    h = Harness(monkeypatch, tmp_path, fault)
    saved = h.run()
    assert saved['status'] == 'FAILED' and h.gates == 1
    assert saved['summary']['test'] is None
    assert saved['summary']['selection'] is not None
    assert saved['counts']['completed_optimizer_updates'] == 144200
    assert saved['summary']['postprocess_budget']['wall_limit_seconds'] == 7200


def test_fix3_owner_preserves_history_property_separately_from_checkpoint_pools(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    h = Harness(monkeypatch, tmp_path)
    saved = h.run()
    assert saved['status'] == 'SUCCEEDED'
    history = saved['summary']['historical_costs']
    assert history['sources'][0]['data']['status'] == 'UNKNOWN'
    assert history['sources'][0]['training']['status'] == 'UNKNOWN'
    assert all(set(row) == {'fit', 'calibration'} for row in saved['summary']['pools'].values())
    assert all('historical_costs' not in p['identity']['pools']
               for p in saved['summary']['selection']['experts'].values())


def test_real_stage_task_lr_traverses_48000_updates_without_legacy_schedule(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a copied stage, per-cycle LR reuse and eager old recipe validation."""
    view = fit_recipe(RECIPE, 'W')
    n = estimate(RECIPE)
    clocks = Clocks(lambda: 0., lambda: 0., lambda: NOW)
    res = Resources(Meter(Policy(2, 1, 1, (NOW + timedelta(seconds=1)).isoformat(),
        0, 0, 1, 1, 48000, n['forward_rows']), clocks, lambda: 0))
    dev = {p.cipher: panel('dev', 800, p.namespace) for p in RECIPE.sources}
    seen: list[tuple[int, str, float]] = []
    ledger: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    batches = {p.cipher: panel('train', 4, p.namespace) for p in RECIPE.sources}

    class Replay:
        def train(self, task: Any, cycle: int) -> Any:
            batch = batches[task.cipher]
            return type('Batch', (), dict(split='train', index=cycle, groups=4,
                namespace=batch.namespace, digest=batch.digest))()

    class Live:
        def prepare(self, batch: Any) -> Any:
            return batch, None

        def update(self, slot: str, task: Any, batch: Any, y: Any, lr: float, r: Any) -> float:
            seen.append((batch.index, task.cipher, lr))
            return .4

    def forbid(*a: Any, **kw: Any) -> Any:
        pytest.fail('task callback evaluated legacy schedule')

    def flush() -> None:
        ledger.extend(pending)
        pending.clear()

    monkeypatch.setattr(common, 'learning_rate', forbid)
    monkeypatch.setattr(common, 'score', lambda *a: ({'bce': .5}, np.zeros((1, 1))))
    hooks = common.StageHooks(lambda: None, lambda: None, flush, lambda loc: loc,
        lambda row: None, dict, lambda *a: None)
    summary = dict(pending=pending,
        updates={t: dict(attempted=0, completed=0) for t in NAMES}, curves=[])

    def rates(cycle: int, index: int) -> float:
        return .001 * (.1 + .45 * (1 + math.cos(math.pi * (cycle * 3 + index) / 47999)))
    assert common.train_stage(cast(FourSingleRecipe, view), Replay(), cast(Runtime, Live()),
        res, summary, dev, hooks, lr_at_task=rates) == 10
    assert len(seen) == len(ledger) == 48000
    assert [t for _, t, _ in seen[:6]] == list(NAMES) * 2
    assert seen[0][2] == .001 and seen[-1][2] == .0001
    assert seen[0][2] > seen[1][2] > seen[2][2]
    assert [r['lr'] for r in ledger] == [rate for _, _, rate in seen]
