from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block import fit as training

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped
from cipher_lab.training.early_stopping import Settings

SLOT = 'r3-final'


class FakePanel:
    def __len__(self) -> int:
        return 5

    def batch(self, indices: training.Indices) -> tuple[training.Floats, training.Labels]:
        return indices[:, None].astype(np.float32), (indices[:, None] % 2).astype(np.uint8)


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.batches: list[list[int]] = []
        self.steps = 0
        self.dumped: list[bytes] = []
        self.restored: bytes | None = None

    def train_forward(self, x: training.Floats) -> Callable[[training.Labels], float]:
        self.calls.append('forward')
        self.batches.append(x[:, 0].astype(int).tolist())

        def backward(y: training.Labels) -> float:
            self.calls.append('backward')
            np.testing.assert_array_equal(y, x % 2)
            return float(1 + 2 * self.steps)

        return backward

    def update(self) -> None:
        self.calls.append('update')
        self.steps += 1

    def predict(self, x: training.Floats) -> training.Floats:
        pytest.fail('fit_final accessed prediction')

    def dump(self) -> bytes:
        self.calls.append('dump')
        raw = f'fake-step-{self.steps}'.encode()
        self.dumped.append(raw)
        return raw

    def restore(self, raw: bytes) -> None:
        self.restored = raw


class FakeStore:
    def __init__(self) -> None:
        self.source = 'original'
        self.models: dict[str, bytes] = {}
        self.writes: list[str] = []
        self.snapshots: list[dict[str, object]] = []
        self.events: list[dict[str, object]] = []
        self.reads: list[tuple[str, str, int]] = []

    def source_snapshot(self) -> dict[str, str]:
        return {'fake.py': 'original'}

    def current_source_identity(self) -> dict[str, str]:
        return {'fake.py': self.source}

    def write_snapshot(self, value: dict[str, object]) -> None:
        self.writes.append('snapshot')
        self.snapshots.append(deepcopy(value))

    def append_event(self, value: dict[str, object]) -> None:
        self.writes.append('event')
        self.events.append(deepcopy(value))

    def write_model(self, name: str, content: bytes, *, replace: bool = False) -> str:
        self.writes.append('model')
        ref = f'model/{name}.pt'
        if ref in self.models and not replace:
            raise ArtifactError('OCCUPIED')
        self.models[ref] = content
        return ref

    def read_model(self, ref: str, expected_sha256: str, max_bytes: int) -> bytes:
        self.reads.append((ref, expected_sha256, max_bytes))
        raw = self.models[ref]
        if len(raw) > max_bytes or sha256(raw).hexdigest() != expected_sha256:
            raise ArtifactError('INVALID_MODEL')
        return raw


class Run:
    policy = Policy(2, 60., 60., '2027-01-01T00:00:00Z', 0, 0, 1, 4096, 4, 10)
    settings = training.FitSettings(2, 3, 64)
    permutations: tuple[tuple[int, ...], ...] = ((4, 0, 2, 1, 3), (1, 3, 4, 0, 2))

    def __init__(self) -> None:
        self.panel = FakePanel()
        self.engine = FakeEngine()
        self.store = FakeStore()
        self.arm: dict[str, object] = {}
        self.summary: dict[str, object] = {'arms': {SLOT: self.arm}}
        self.phases: list[str] = []
        self.ordered_epochs: list[int] = []
        self.wall = 0.
        self.meter = self.make_meter()

    def make_meter(self, *, forward_rows: int = 10, optimizer_updates: int = 4) -> Meter:
        policy = replace(
            self.policy, forward_rows=forward_rows, optimizer_updates=optimizer_updates,
        )
        clocks = Clocks(lambda: self.wall, lambda: 0., lambda: datetime(2026, 1, 1, tzinfo=UTC))
        return Meter(policy, clocks, lambda: 0)

    def order(self, epoch: int) -> training.Indices:
        self.ordered_epochs.append(epoch)
        return np.array(self.permutations[epoch], dtype=np.intp)

    def final(self) -> training.Best:
        return training.fit_final(
            self.panel, self.engine, self.order, SLOT, self.arm, self.summary, self.settings,
            self.meter, cast(RunStore, self.store), phase=self.phases.append,
        )


def test_final_keeps_order_and_tail_and_reloads_only_last_weights() -> None:
    run = Run()
    best = run.final()
    assert run.ordered_epochs == [0, 1]
    assert run.engine.batches == [[4, 0, 2], [1, 3], [1, 3, 4], [0, 2]]
    assert run.engine.calls == ['forward', 'backward', 'update'] * 4 + ['dump']
    assert run.phases == ['TRAIN'] * 4 + ['FINAL_SAVE']
    assert run.store.writes == ['snapshot', 'event'] * 2 + ['model', 'snapshot']
    raw = b'fake-step-4'
    assert best == (f'model/{SLOT}.pt', sha256(raw).hexdigest())
    assert run.store.models == {best[0]: raw}
    assert run.engine.dumped == [raw]
    for epoch, bce in enumerate((1.8, 5.8), 1):
        point = {'epoch': epoch, 'step': 2 * epoch, 'train_bce': bce}
        event = run.store.events[epoch - 1]
        assert event['kind'] == 'epoch' and event['summary'] == {**point, 'slot': SLOT}
        expected_counts = {'forward_rows': 5 * epoch, 'optimizer_updates': 2 * epoch,
                           'real_blocks': 0, 'null_words': 0}
        counts = cast(dict[str, object], event['counts'])
        for unit, amount in expected_counts.items():
            assert counts[f'attempted_{unit}'] == counts[f'completed_{unit}'] == amount
        recorded = {'epochs_completed': epoch, 'train': [
            {'epoch': e, 'step': 2 * e, 'train_bce': (1.8, 5.8)[e - 1]}
            for e in range(1, epoch + 1)
        ]}
        assert run.store.snapshots[epoch - 1] == {
            'summary': {'arms': {SLOT: recorded}}, 'counts': counts,
        }
    selected = {'epoch': 2, 'step': 4, 'train_bce': 5.8, 'ref': best[0], 'sha256': best[1]}
    assert run.arm['selected'] == selected
    assert run.store.snapshots[-1]['summary'] == run.summary

    reloaded = FakeEngine()
    training.reload_best(reloaded, best, run.arm, run.summary, run.settings.checkpoint_bytes,
                         run.meter, cast(RunStore, run.store), phase=run.phases.append)
    assert run.store.reads == [(*best, run.settings.checkpoint_bytes)]
    assert reloaded.restored == raw and run.arm['best_reloaded'] is True
    run.store.models[best[0]] = b'tampered'
    with pytest.raises(ArtifactError, match='INVALID_MODEL'):
        training.reload_best(FakeEngine(), best, {}, {}, run.settings.checkpoint_bytes,
                             run.meter, cast(RunStore, run.store))


@pytest.mark.parametrize(('unit', 'cap', 'forward_rows'), [
    ('forward_rows', 8, 8), ('optimizer_updates', 3, 10),
])
def test_explicit_limit_in_second_epoch_keeps_only_full_epoch_progress(
    unit: str, cap: int, forward_rows: int,
) -> None:
    run = Run()
    run.meter = run.make_meter(**{unit: cap})
    with pytest.raises(Stopped, match=f'{unit.upper()}_LIMIT'):
        run.final()
    counts = run.meter.snapshot()
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == forward_rows
    assert counts['attempted_optimizer_updates'] == counts['completed_optimizer_updates'] == 3
    assert run.engine.steps == 3
    assert run.arm['epochs_completed'] == 1
    assert run.store.writes == ['snapshot', 'event']
    assert not run.engine.dumped and not run.store.models and 'selected' not in run.arm


def test_interrupted_tail_update_is_attempted_but_never_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = Run()
    update = run.engine.update

    def interrupt() -> None:
        if run.engine.steps == 3:
            raise KeyboardInterrupt
        update()

    monkeypatch.setattr(run.engine, 'update', interrupt)
    with pytest.raises(KeyboardInterrupt):
        run.final()
    counts = run.meter.snapshot()
    assert counts['attempted_optimizer_updates'] == 4
    assert counts['completed_optimizer_updates'] == 3
    assert run.arm['epochs_completed'] == 1
    assert run.store.writes == ['snapshot', 'event']
    assert not run.engine.dumped and not run.store.models and 'selected' not in run.arm


@pytest.mark.parametrize('boundary', ['entry', 'epoch', 'dump', 'wall', 'size', 'occupied'])
def test_source_and_checkpoint_guards(boundary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    run = Run()
    update, dump = run.engine.update, run.engine.dump

    def update_with_source_change() -> None:
        update()
        run.store.source = 'changed'

    def dump_with_stop() -> bytes:
        if boundary == 'dump':
            run.store.source = 'changed'
        else:
            run.wall = run.policy.wall_seconds
        return dump()

    def occupied(name: str, content: bytes, *, replace: bool = False) -> str:
        assert not replace
        raise ArtifactError('OCCUPIED')

    error: type[Exception] = ArtifactError
    match = 'SOURCE_CHANGED'
    if boundary == 'entry':
        run.store.source = 'changed'
    elif boundary == 'epoch':
        monkeypatch.setattr(run.engine, 'update', update_with_source_change)
    elif boundary in ('dump', 'wall'):
        monkeypatch.setattr(run.engine, 'dump', dump_with_stop)
        if boundary == 'wall':
            error, match = Stopped, 'WALL_LIMIT'
    elif boundary == 'size':
        run.settings = replace(run.settings, checkpoint_bytes=1)
        error, match = ValueError, 'invalid checkpoint size'
    else:
        monkeypatch.setattr(run.store, 'write_model', occupied)
        match = 'OCCUPIED'
    with pytest.raises(error, match=match):
        run.final()
    expected_epochs = 0 if boundary in ('entry', 'epoch') else 2
    assert len(run.store.events) == expected_epochs
    assert run.store.writes == ['snapshot', 'event'] * expected_epochs
    if boundary == 'entry':
        assert not run.ordered_epochs and not run.engine.calls
    assert not run.store.models and 'selected' not in run.arm


@pytest.mark.parametrize('permutation', [(0, 2, 2, 3, 4), (0, 1, 2, 3), (0, 1, 2, 3, 5)])
def test_final_rejects_bad_permutation(permutation: tuple[int, ...]) -> None:
    run = Run()
    run.permutations = (permutation, run.permutations[1])
    with pytest.raises(ValueError, match='invalid training permutation'):
        run.final()
    assert not run.engine.calls and not run.store.writes


@pytest.mark.parametrize('settings', [
    replace(Run.settings, dev_every_steps=1), replace(Run.settings, selected_columns=(0,)),
    replace(Run.settings, early_stopping=Settings(1, 1, 0.01)),
    replace(Run.settings, record_train_bce=False),
])
def test_final_rejects_incompatible_settings(settings: training.FitSettings) -> None:
    run = Run()
    run.settings = settings
    with pytest.raises(ValueError, match='invalid final fit settings'):
        run.final()
    assert not run.ordered_epochs and not run.engine.calls and not run.store.writes


def test_legacy_fit_keeps_step_dev_and_earliest_tie(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Run()
    meter = run.make_meter(forward_rows=30)
    train = FakePanel()
    monkeypatch.setattr(run.engine, 'predict', np.zeros_like)
    settings = replace(run.settings, batch_size=5, dev_every_steps=1)

    def batch_update(x: training.Floats, y: training.Labels, batch_meter: Meter) -> float:
        counts = batch_meter.snapshot()
        assert counts['attempted_optimizer_updates'] == run.engine.steps + 1
        assert counts['completed_optimizer_updates'] == run.engine.steps
        batch_meter.reserve('forward_rows', len(x))
        loss = run.engine.train_forward(x)(y)
        batch_meter.complete('forward_rows', len(x))
        run.engine.update()
        return loss

    best = training.fit(train, FakePanel(), run.engine, run.order, 'best', run.arm,
                        run.summary, settings, meter, cast(RunStore, run.store),
                        phase=run.phases.append, batch_update=batch_update)
    assert best == ('model/best.pt', sha256(b'fake-step-1').hexdigest())
    assert run.phases == ['TRAIN', 'DEV', 'BEST_SAVE', 'TRAIN', 'DEV']
    assert run.store.writes == ['model', 'snapshot', 'event', 'snapshot', 'event']
    points = [{'step': step, 'bce': np.log(2.), 'train_bce': float(2 * step - 1)}
              for step in (1, 2)]
    assert run.arm == {'dev': points, 'selected': {**points[0], 'ref': best[0], 'sha256': best[1]}}
    assert meter.snapshot()['completed_forward_rows'] == 20
