"""Artificial ARX lifecycle only: no numerical network, optimizer, RNG or cipher."""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from cipher_lab_plugins.innovation1.arx_config import ArxRecipe, ArxTask
from cipher_lab_plugins.innovation1.config import Training


def recipe() -> ArxRecipe:
    return ArxRecipe(tasks=(ArxTask('SPECK', 'SPECK64/128', 7, (128, 2147483648)),
        ArxTask('LEA', 'LEA128/128', 10, (1, 1, 1, 4)),
        ArxTask('CHAM', 'CHAM64/128-80', 1, (1, 0, 0, 0))),
        run_id='arx-artificial', namespace='artificial',
        training=Training(epochs=2, batches_per_epoch=1, batch_groups=2,
            dev_groups=2, test_groups=2, eval_batch_groups=1, pairs_per_group=1))


class Inert(torch.nn.Module):
    indices: torch.Tensor

    def __init__(self, wiring: Any) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.]))
        self.norm = torch.nn.Parameter(torch.tensor([1., 0.]))
        for name, dtype in (('valid', torch.bool), ('indices', torch.long),
                            ('edge_valid', torch.bool)):
            self.register_buffer(name, torch.tensor(getattr(wiring, name), dtype=dtype))

    def forward(self, x: Any) -> Any:
        return torch.zeros((len(x), 1))


class Optim:
    def __init__(self, parameters: Any, **kwargs: Any) -> None:
        self.param_groups = [dict(params=list(parameters), lr=.001)]
        self.state = {'artificial-moment': torch.tensor([3.])}
        self.calls = 0
        self.fail_cleanup = False

    def zero_grad(self, **kwargs: Any) -> None:
        self.calls += 1
        if self.fail_cleanup and self.calls % 2 == 0:
            raise RuntimeError('private cleanup detail')

    def step(self) -> None:
        pass


def runtime(monkeypatch: pytest.MonkeyPatch) -> Any:
    from cipher_lab_plugins.innovation1 import arx_runtime as ar
    monkeypatch.setattr(ar, 'ArxNet', Inert)
    monkeypatch.setattr(ar, '_seeded_model', lambda wiring, seed: Inert(wiring))
    monkeypatch.setattr(torch.optim, 'Adam', Optim)
    return ar.ArxRuntime(recipe(), recipe().tasks[0], 'generic', 'cpu', lambda: None)


def metadata() -> dict[str, Any]:
    from cipher_lab_plugins.innovation1.arx_data import graph_sha
    r = recipe()
    return dict(schema=1, method=r.method, run_id=r.run_id, namespace=r.namespace,
        recipe=r.to_dict(), source={'fixture/source.py': 'a'*64}, task=r.tasks[0].to_dict(),
        mode='generic', graph_sha256=graph_sha(r.tasks[0], 'generic'),
        panels={'train': 'b'*64, 'dev': 'c'*64}, epoch=1, dev_bce=.7)


def test_strict_live_reload_and_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    rt = runtime(monkeypatch)
    model, optimizer = rt.model, rt.optimizer
    raw, meta = rt.checkpoint(metadata()), metadata()
    with torch.no_grad():
        model.weight.fill_(5.)
    proof = rt.reload_live(raw, meta)
    assert rt.model is model and rt.optimizer is optimizer
    assert model.weight.item() == 1. and optimizer.state['artificial-moment'].item() == 3.
    assert proof['state_sha256'] == rt.freeze()['state_sha256']
    rt.assert_frozen()
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    with torch.no_grad():
        model.norm[0] = 2.
    with pytest.raises(ValueError, match='FROZEN'):
        rt.assert_frozen()


@pytest.mark.parametrize('field,value', [('mode', 'wired'), ('graph_sha256', 'd'*64),
    ('source', {'fixture/source.py': 'e'*64}), ('epoch', 2), ('namespace', 'other'),
    ('recipe', {}), ('panels', {'train': 'e'*64, 'dev': 'f'*64}), ('dev_bce', .6)])
def test_reload_rejects_identity(monkeypatch: pytest.MonkeyPatch, field: str, value: Any) -> None:
    rt = runtime(monkeypatch)
    meta = metadata()
    raw = rt.checkpoint(meta)
    changed = dict(meta, **{field: value})
    with pytest.raises(ValueError):
        rt.reload_live(raw, changed)
    assert rt.model.weight.item() == 1.


@pytest.mark.parametrize('damage', ['missing', 'extra', 'dtype', 'shape', 'nonfinite', 'buffer'])
def test_reload_rejects_state_before_copy(monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    from cipher_lab_plugins.innovation1.checkpoint import encode
    rt = runtime(monkeypatch)
    meta = metadata()
    rt.checkpoint(meta)
    state = {k: v.clone() for k, v in rt.model.state_dict().items()}
    if damage == 'missing':
        state.pop('norm')
    elif damage == 'extra':
        state['unexpected'] = torch.tensor([0.])
    elif damage == 'dtype':
        state['norm'] = state['norm'].double()
    elif damage == 'shape':
        state['norm'] = torch.tensor([1.])
    elif damage == 'nonfinite':
        state['norm'][0] = float('nan')
    else:
        state['indices'][0, 0, 0] = 127
    raw = encode(meta, state)
    # Bind artificial corrupted bytes so rejection exercises the strict codec itself.
    from cipher_lab_plugins.innovation1.config import canonical
    rt._metadata[canonical(meta)] = sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        rt.reload_live(raw, meta)
    assert rt.model.weight.item() == 1.


@pytest.mark.parametrize('field', ['epoch', 'source', 'unexpected'])
def test_metadata_missing_extra_rejected(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    rt = runtime(monkeypatch)
    meta = metadata()
    if field == 'unexpected':
        meta[field] = True
    else:
        meta.pop(field)
    with pytest.raises(ValueError, match='IDENTITY'):
        rt.checkpoint(meta)


def test_canonical_buffers_not_polluted_live_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1 import arx_runtime as ar

    def polluted(wiring: Any, seed: int) -> Any:
        model = Inert(wiring)
        model.indices[0, 0, 0] = 127
        return model

    monkeypatch.setattr(ar, '_seeded_model', polluted)
    with pytest.raises(ValueError, match='FIXED_BUFFER'):
        ar.ArxRuntime(recipe(), recipe().tasks[0], 'generic', 'cpu', lambda: None)


def test_six_independent_model_optimizers_same_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1 import arx_runtime as ar
    seeds = []

    def build(wiring: Any, seed: int) -> Any:
        seeds.append(seed)
        return Inert(wiring)

    monkeypatch.setattr(ar, '_seeded_model', build)
    monkeypatch.setattr(torch.optim, 'Adam', Optim)
    r = recipe()
    runtimes = [ar.ArxRuntime(r, task, mode, 'cpu', lambda: None)
                for task in r.tasks for mode in r.modes]
    assert seeds == [26120411]*6
    assert len({id(rt.model) for rt in runtimes}) == 6
    assert len({id(rt.optimizer) for rt in runtimes}) == 6
    assert len({id(p) for rt in runtimes for p in rt.model.parameters()}) == 12
    assert all(rt.last_completed_update == (0, None) for rt in runtimes)


def test_manual_recipe_is_not_official() -> None:
    from cipher_lab_plugins.innovation1.arx_config import official, validate
    validate(recipe())
    validate(replace(recipe(), seeds=replace(recipe().seeds, init=0)))
    with pytest.raises(ValueError, match='ARX_CONFIG_EXACT'):
        official(recipe(), recipe().run_id)


class Harness:
    """Real store/meter/source owner; only private/scientific operations are artificial."""
    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
        from cipher_lab_plugins.innovation1 import arx_training as owner
        from cipher_lab_plugins.innovation1.arx_config import estimate
        from cipher_lab_plugins.innovation1.arx_data import ArxBatch, ArxEpoch, fit_ids
        from cipher_lab_plugins.innovation1.resources import Resources
        from cipher_lab_plugins.innovation1.source import source_identity

        from cipher_lab.artifacts import RunStore
        from cipher_lab.config import Policy
        from cipher_lab.execution import Clocks, Meter
        self.recipe = recipe()
        self.source = source_identity()
        self.time = 0.
        self.events: list[Any] = []
        self.models: list[Any] = []
        self.gates = 0
        self.fault = ''
        self.store = RunStore.claim(root, self.recipe.run_id, output_bytes=2**27,
            needs_models=True, model_slots=tuple(f'{fit}-best' for fit in fit_ids(self.recipe)),
            source_supplier=lambda: dict(self.source))
        n = estimate(self.recipe)
        clocks = Clocks(lambda: self.time, lambda: self.time,
            lambda: datetime(2026, 12, 4, tzinfo=UTC)+timedelta(seconds=self.time))
        policy = Policy(2, 28800., 57600., '2026-12-05T00:00:00+00:00',
            n['real_blocks'], 0, 2**33, 2**27, n['optimizer_updates'], n['forward_rows'])
        self.res = Resources(Meter(policy, clocks, lambda: 0))
        h = self

        def panel(task: ArxTask, split: str, rows: int) -> Any:
            h.events.append(('panel', task.cipher, split))
            if split == 'test':
                assert h.gates == 1 and len(h.models) == 6
                if h.fault == 'partial-test' and task.cipher == 'LEA':
                    raise ValueError('private test failure')
            h.res.reserve('real_blocks', 2*rows)
            h.res.complete('real_blocks', 2*rows)
            return ArxBatch(np.zeros((rows, 2, task.block_bytes), dtype=np.uint8),
                np.array([[i % 2] for i in range(rows)], dtype=np.uint8), task, split,
                h.recipe.namespace)

        class Provider:
            def panel(self, task: ArxTask, split: str, rows: int) -> Any:
                assert split in ('train', 'dev') and h.gates == 0
                return panel(task, split, rows)

        class Tests:
            def panel(self, task: ArxTask) -> Any:
                return panel(task, 'test', h.recipe.training.test_groups)

        def gate(r: Any, res: Any, *, selection: Any) -> Any:
            from cipher_lab_plugins.innovation1.arx_data import validate_selection
            validate_selection(r, selection)
            assert all(f._frozen for f in h.models)
            assert json.loads((h.store._data / 'run.json').read_bytes())['status'] == 'RUNNING'
            h.gates += 1
            h.events.append(('gate',))
            return Tests()

        class Replay:
            def __init__(self, batch: Any, seed: int) -> None:
                assert seed == h.recipe.seeds.shuffle
                self.batch = batch

            def epoch(self, epoch: int, batch_size: int) -> Any:
                indices = tuple(range(self.batch.groups))
                if epoch % 2:
                    indices = tuple(reversed(indices))
                digest = self.batch.digest()
                return ArxEpoch(self.batch, epoch, batch_size, indices, digest, digest,
                    sha256(bytes(indices)).hexdigest())

        class Runtime:
            def __init__(self, r: Any, task: Any, mode: str, device: str, check: Any) -> None:
                assert r == h.recipe and device in ('cpu', 'cuda:0')
                self.task, self.mode = task, mode
                self.fit = f'{task.cipher}-{mode}'
                self.last_completed_update: tuple[int, float | None] = (0, None)
                self.last_completed_prediction = 0
                self._frozen: Any = None
                self.loaded: Any = None
                h.models.append(self)
                h.events.append(('construct', self.fit))

            def prepare(self, batch: Any) -> Any:
                return batch, batch.labels

            def update(self, x: Any, y: Any, lr: float, res: Any) -> float:
                u = self.last_completed_update[0]
                h.events.append(('update', self.fit, u, x.digest(), lr))
                res.reserve('forward_rows', len(y))
                res.complete('forward_rows', len(y))
                if h.fault == 'pre-sync' and self.fit == 'LEA-generic':
                    raise ValueError('private step failure')
                self.last_completed_update = (u+1, .7)
                if h.fault == 'post-sync' and self.fit == 'LEA-generic':
                    raise ValueError('private cleanup failure')
                if h.fault == 'cancel' and self.fit == 'LEA-generic':
                    raise KeyboardInterrupt
                return .7

            def predict(self, batch: Any) -> Any:
                if (h.fault == 'test-forward' and batch.split == 'test'
                        and self.fit == 'SPECK-generic' and self.last_completed_prediction == 5):
                    raise ValueError('private TEST forward failure')
                if h.fault == 'dev' and self.fit == 'LEA-generic':
                    raise ValueError('private DEV detail')
                self.last_completed_prediction += batch.groups
                return np.zeros((batch.groups, 1), dtype=np.float64)

            def checkpoint(self, meta: Any) -> bytes:
                return json.dumps(dict(metadata=meta, fit=self.fit), sort_keys=True).encode()

            def reload_live(self, raw: bytes, meta: Any) -> Any:
                assert json.loads(raw)['metadata'] == meta and meta['epoch'] == 1
                self.loaded = dict(metadata=deepcopy(meta),
                    checkpoint_sha256=sha256(raw).hexdigest(),
                    state_sha256=sha256(self.fit.encode()).hexdigest(), reloaded=True)
                h.events.append(('reload', self.fit))
                return deepcopy(self.loaded)

            def freeze(self) -> Any:
                assert self.loaded is not None
                self._frozen = dict(self.loaded, frozen=True, eval=True)
                return deepcopy(self._frozen)

            def assert_frozen(self) -> None:
                assert self._frozen is not None and self.loaded is not None
                assert self._frozen['state_sha256'] == self.loaded['state_sha256']

        monkeypatch.setattr(owner, '_provider', lambda *a: Provider())
        monkeypatch.setattr(owner, '_test_gate', gate)
        monkeypatch.setattr(owner, 'ArxReplay', Replay)
        monkeypatch.setattr(owner, 'ArxRuntime', Runtime)

    def run(self) -> dict[str, Any]:
        from cipher_lab_plugins.innovation1.arx_training import execute
        return execute(self.recipe, self.store, self.res, launch=dict(device='cpu'))


def test_six_fit_fake_lifecycle_and_late_test(monkeypatch: pytest.MonkeyPatch,
                                             tmp_path: Path) -> None:
    from cipher_lab_plugins.innovation1.arx_config import estimate, learning_rate
    from cipher_lab_plugins.innovation1.arx_data import fit_ids
    h = Harness(monkeypatch, tmp_path)
    result = h.run()
    assert result['status'] == 'SUCCEEDED', result
    assert h.gates == 1
    assert [m.fit for m in h.models] == list(fit_ids(h.recipe))
    assert len({id(m) for m in h.models}) == 6
    assert [e for e in h.events if e[0] == 'panel'] == [
        ('panel', t.cipher, split) for t in h.recipe.tasks for split in ('train', 'dev')]+[
        ('panel', t.cipher, 'test') for t in h.recipe.tasks]
    assert max(i for i, e in enumerate(h.events) if e[0] == 'reload') < h.events.index(('gate',))
    for task in h.recipe.tasks:
        updates = [[e[2:] for e in h.events if e[:2] == ('update', f'{task.cipher}-{m}')]
                   for m in h.recipe.modes]
        assert updates[0] == updates[1]
        assert [e[-1] for e in updates[0]] == [learning_rate(h.recipe, u) for u in range(2)]
    assert all(f['best']['metadata']['epoch'] == 1 for f in result['summary']['fits'])
    counts, totals = h.res.snapshot(), estimate(h.recipe)
    for unit in ('optimizer_updates', 'forward_rows', 'real_blocks'):
        assert counts['attempted_'+unit] == counts['completed_'+unit] == totals[unit]
    assert result['summary']['pending'] == [] and len(result['summary']['test']) == 3
    assert (h.store._data / 'run.json').stat().st_size < 2**20


@pytest.mark.parametrize('fault', ['pre-sync', 'post-sync', 'cancel', 'dev', 'partial-test',
    'save', 'bad-sha-1', 'bad-sha-6', 'source', 'owner', 'graph', 'budget', 'seal',
    'state', 'metadata', 'test-forward', 'disk', 'freeze'])
def test_failure_never_opens_test_or_refunds(monkeypatch: pytest.MonkeyPatch,
                                            tmp_path: Path, fault: str) -> None:
    h = Harness(monkeypatch, tmp_path)
    h.fault = fault
    original_snapshot = h.store.write_snapshot
    save = h.store.write_model
    seals = 0
    finalize = h.store.finalize

    def seal(value: Any) -> None:
        nonlocal seals
        seals += 1
        if fault == 'seal':
            raise OSError('private disk detail')
        finalize(value)

    def write(name: str, raw: bytes, **kwargs: Any) -> Any:
        if fault == 'save' and name == 'LEA-generic-best':
            raise OSError('private disk detail')
        if fault == 'disk' and name == 'LEA-generic-best':
            h.store._failed('WRITE_FAILED')
            raise OSError('private disk failure')
        return save(name, raw, **kwargs)

    def snapshot(value: Any) -> None:
        original_snapshot(value)
        location = value['summary']['location']
        if location.get('phase') == 'best-live-reload':
            fit = location['fit']
            if (fault, fit) in (('bad-sha-1', 'SPECK-generic'), ('bad-sha-6', 'CHAM-wired')):
                path = h.store._root / 'models' / h.recipe.run_id / f'{fit}-best.pt'
                path.write_bytes(b'corrupt')
        if location == dict(phase='test-gate'):
            if fault == 'source':
                h.source[next(iter(h.source))] = 'f'*64
            elif fault == 'owner':
                (h.store._data / 'run.json').write_bytes(b'{}')
            elif fault == 'graph':
                value['summary']['fits'][0]['best']['metadata']['graph_sha256'] = 'f'*64
            elif fault == 'budget':
                h.time = 28801.
            elif fault in ('state', 'freeze'):
                h.models[0]._frozen['state_sha256'] = 'f'*64
            elif fault == 'metadata':
                h.models[0].loaded['metadata']['epoch'] = 2

    monkeypatch.setattr(h.store, 'write_snapshot', snapshot)
    monkeypatch.setattr(h.store, 'write_model', write)
    monkeypatch.setattr(h.store, 'finalize', seal)
    result = h.run()
    assert result['status'] != 'SUCCEEDED'
    assert seals <= 1
    assert h.gates == (1 if fault in ('partial-test', 'seal', 'test-forward') else 0)
    assert 'private' not in json.dumps(result)
    counts = h.res.snapshot()
    assert counts['attempted_optimizer_updates'] >= counts['completed_optimizer_updates'] > 0
    if fault in ('pre-sync', 'post-sync', 'cancel'):
        assert counts['completed_optimizer_updates'] == (4 if fault == 'pre-sync' else 5)
        assert counts['attempted_optimizer_updates'] == 5
        assert len(h.models) == 3
    if fault == 'partial-test':
        assert set(result['summary']['test']) == {'SPECK'}
        assert result['summary']['prediction_refs']
    if fault in ('save', 'disk'):
        assert result['summary']['fits'][2]['best'] is None
    if fault == 'test-forward':
        assert result['summary']['test'] == {}
        assert len(result['summary']['prediction_refs']) == 1
        assert result['summary']['pending'][-1]['phase'] == 'test'
    assert result['summary']['fits'][0]['curves']


@pytest.mark.parametrize('failure', ['cleanup', 'step-sync', 'forward-sync'])
def test_sync_completion_precedes_cleanup(monkeypatch: pytest.MonkeyPatch,
                                          failure: str) -> None:
    rt = runtime(monkeypatch)
    # Only scalar format tensors; every numerical loss/backward/clip/step is artificial.
    monkeypatch.setattr(torch.nn.functional, 'binary_cross_entropy_with_logits',
                        lambda *a, **k: torch.tensor(.7))
    monkeypatch.setattr(torch.Tensor, 'backward', lambda *a, **k: None)
    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', lambda *a, **k: None)
    if failure == 'cleanup':
        rt.optimizer.fail_cleanup = True
    calls = 0

    def sync() -> None:
        nonlocal calls
        calls += 1
        if calls == {'forward-sync': 1, 'step-sync': 2}.get(failure):
            raise RuntimeError('private sync detail')

    monkeypatch.setattr(rt, '_sync', sync)
    attempts: list[Any] = []

    class Ledger:
        def reserve(self, kind: str, amount: int) -> None:
            attempts.append(('attempt', kind, amount))

        def complete(self, kind: str, amount: int) -> None:
            attempts.append(('complete', kind, amount))

    with pytest.raises(RuntimeError):
        rt.update(torch.zeros((2, 2, 4, 32)), torch.zeros((2, 1)), .001, Ledger())
    assert rt.last_completed_update[0] == (1 if failure == 'cleanup' else 0)
    assert len(attempts) == (1 if failure == 'forward-sync' else 2)
    with pytest.raises(ValueError, match='UPDATE_ORDER'):
        rt.update(torch.zeros((2, 2, 4, 32)), torch.zeros((2, 1)), .001, Ledger())
