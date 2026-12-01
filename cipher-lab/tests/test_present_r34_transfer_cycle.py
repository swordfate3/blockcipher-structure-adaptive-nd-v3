"""Exercise the transfer schedule with invented panels and a trace-only engine."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present64_frontier.data import Panel
from cipher_lab_plugins.direct_block.present_r34_transfer import config, training

from cipher_lab import artifacts
from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_R3, _WARM, _COLD = 'r3-pretrain', 'r4-warm', 'r4-cold'
_SLOTS = (_R3, _WARM, _COLD)


@pytest.mark.parametrize('fault', [None, 'r3-reload', 'warm-read', 'warm-fit', 'cold-reload',
                                   'r4-score', 'r4-finalize'])
def test_metered_transfer_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                fault: str | None) -> None:
    for name, value in dict(TRAIN_ROWS=5, TEST_ROWS=3, EPOCHS=2, BATCH_SIZE=2).items():
        monkeypatch.setattr(config, name, value)
    caps = dict(real_blocks=config.KAT_BLOCKS + 16, null_words=0,
                optimizer_updates=18, forward_rows=39)
    policy = Policy(2, 600, 600, '2030-01-02T00:00:00Z', rss_stop_bytes=2**30,
                    output_bytes=2**20, **caps)
    ticks = iter(range(6000))
    clocks = Clocks(wall=lambda: next(ticks) / 100, cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    meter = Meter(policy, clocks, lambda: 1)
    store = RunStore.claim(tmp_path, 'fixture', output_bytes=policy.output_bytes,
                           needs_models=True, model_slots=_SLOTS,
                           source_supplier=lambda: {'fixture/training.py': 'a' * 64})
    trace: list[tuple[object, ...]] = []
    batches: dict[str, list[bytes]] = {slot: [] for slot in _SLOTS}
    backward: dict[str, list[bytes]] = {slot: [] for slot in _SLOTS}
    predictions: dict[str, list[bytes]] = {slot: [] for slot in _SLOTS}
    raw = {slot: f'fixture_{slot}'.encode() for slot in _SLOTS}
    panels = {
        (depth, split): Panel(np.arange(start, start + n, dtype=np.uint64),
                              np.full((n, 64), depth - 3, dtype=np.uint8))
        for depth in (3, 4) for split, start, n in (('train', 1, 5), ('test', 6, 3))
    }
    r3_outputs: list[Floats] = []
    r3_scores: dict[str, object] = {'pretrain': {'accuracy': 0.0}, 'constant': {}}
    r4_scores: dict[str, object] = {
        name: {} for name in ('direct', 'warm', 'cold', 'constant', 'paired')
    }

    class FakeEngine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.reloaded = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            batches[self.slot].append(inputs.tobytes())

            def back(labels: Labels) -> float:
                backward[self.slot].append(labels.tobytes())
                return .5

            return back

        def update(self) -> None:
            if fault == 'warm-fit' and self.slot == _WARM:
                raise ValueError('injected update fault')

        def predict(self, inputs: Floats) -> Floats:
            assert self.reloaded
            predictions[self.slot].append(inputs.tobytes())
            return np.full(inputs.shape, _SLOTS.index(self.slot) + 1, dtype=np.float32)

        def dump(self) -> bytes:
            trace.append(('save', self.slot))
            return raw[self.slot]

        def restore(self, contents: bytes) -> None:
            assert contents == raw[self.slot]
            trace.append(('reload', self.slot))
            if (fault, self.slot) in {('r3-reload', _R3), ('cold-reload', _COLD)}:
                raise ValueError('injected reload fault')
            self.reloaded = True

    def make(slot: str, warm_bytes: bytes | None, arm: dict[str, object]) -> FakeEngine:
        trace.append(('make', slot))
        assert arm['slot'] == slot
        assert warm_bytes == (raw[_R3] if slot == _WARM else None)
        return FakeEngine(slot)

    real_read = RunStore.read_model

    def read(owner: RunStore, ref: str, digest: str, limit: int) -> bytes:
        slot = Path(ref).stem
        assert owner is store and digest == sha256(raw[slot]).hexdigest()
        trace.append(('read', slot))
        return real_read(owner, ref, digest, limit)

    monkeypatch.setattr(RunStore, 'read_model', read)
    if fault == 'warm-read':
        read_binary = artifacts.read_binary

        def fail_handoff(root: Path, run_id: str, ref: str, digest: str, limit: int) -> bytes:
            if ref == 'model/r3-pretrain.pt' and ('labels', 4, 'train') in trace:
                raise OSError('injected checkpoint read fault')
            return read_binary(root, run_id, ref, digest, limit)

        monkeypatch.setattr(artifacts, 'read_binary', fail_handoff)
    if fault == 'r4-finalize':
        atomic = RunStore._atomic

        def fail_terminal(owner: RunStore, target: Path, contents: bytes) -> None:
            if target.name == 'run.json' and json.loads(contents)['status'] == 'SUCCEEDED':
                raise OSError('injected write fault')
            atomic(owner, target, contents)

        monkeypatch.setattr(RunStore, '_atomic', fail_terminal)

    def gate(actual: Meter) -> None:
        assert actual is meter
        trace.append(('kat',))
        meter.reserve('real_blocks', config.KAT_BLOCKS)
        meter.complete('real_blocks', config.KAT_BLOCKS)

    def stage(actual: Meter) -> Callable[[int, str], Panel]:
        assert actual is meter
        trace.append(('panels',))

        def label(depth: int, split: str) -> Panel:
            event = ('labels', depth, split)
            assert event not in trace
            trace.append(event)
            snap: Any = read_saved(tmp_path, 'fixture')['summary']
            if depth == 4:
                assert list(snap['cells']) == ['r3']
                assert snap['cells']['r3']['test'] == r3_scores
            if split == 'test':
                required = (_R3,) if depth == 3 else (_WARM, _COLD)
                assert all(snap['arms'][slot]['best_reloaded'] for slot in required)
            panel = panels[depth, split]
            meter.reserve('real_blocks', len(panel))
            meter.complete('real_blocks', len(panel))
            return panel

        return label

    def round3(train: Labels, logits: Floats, test: Labels) -> dict[str, object]:
        trace.append(('score', 3))
        np.testing.assert_array_equal(train, panels[3, 'train'].labels)
        np.testing.assert_array_equal(test, panels[3, 'test'].labels)
        np.testing.assert_array_equal(logits, np.ones((3, 64), dtype=np.float32))
        r3_outputs.append(logits)
        return r3_scores

    def round4(train: Labels, logits: Mapping[str, Floats], test: Labels) -> dict[str, object]:
        trace.append(('score', 4))
        np.testing.assert_array_equal(train, panels[4, 'train'].labels)
        np.testing.assert_array_equal(test, panels[4, 'test'].labels)
        assert set(logits) == {'direct', 'warm', 'cold'}
        assert logits['direct'] is r3_outputs[0]
        for key, value in [('direct', 1.), ('warm', 2.), ('cold', 3.)]:
            np.testing.assert_array_equal(logits[key], np.full((3, 64), value, dtype=np.float32))
        if fault == 'r4-score':
            raise ValueError('injected scoring fault')
        return r4_scores

    def execute() -> None:
        training.run(meter, store, {}, gate=gate, make_panels=stage, make=make,
                     round3=round3, round4=round4)

    if fault in {'warm-read', 'r4-finalize'}:
        with pytest.raises(ArtifactError):
            execute()
    elif fault is not None:
        with pytest.raises(ValueError, match='injected'):
            execute()
    else:
        execute()

    saved: Any = read_saved(tmp_path, 'fixture')
    summary = saved['summary']
    if fault == 'r3-reload':
        assert summary['cells'] == {}
        assert [event for event in trace if event[0] == 'labels'] == [('labels', 3, 'train')]
        assert all(not batches for batches in predictions.values())
        return

    checkpoint3 = {'ref': f'model/{_R3}.pt', 'sha256': sha256(raw[_R3]).hexdigest(),
                   'strictly_reloaded': True}
    assert summary['cells']['r3'] == {
        'train_hash': panels[3, 'train'].digest(), 'test_hash': panels[3, 'test'].digest(),
        'test': r3_scores, 'checkpoint': checkpoint3,
    }
    if fault is not None:
        assert list(summary['cells']) == ['r3']
        if fault in {'warm-read', 'warm-fit', 'cold-reload'}:
            assert ('labels', 4, 'test') not in trace
            assert not predictions[_WARM] and not predictions[_COLD]
        if fault == 'warm-read':
            assert trace[-1] == ('read', _R3) and ('make', _WARM) not in trace
        if fault == 'warm-fit':
            assert meter.snapshot()['attempted_optimizer_updates'] == 7
            assert meter.snapshot()['completed_optimizer_updates'] == 6
        if fault in {'warm-read', 'r4-finalize'}:
            assert saved['status'] == 'FAILED'
            assert 'arms' not in summary
            assert saved['artifacts'][checkpoint3['ref']]['sha256'] == checkpoint3['sha256']
        return

    assert trace == [
        ('kat',), ('panels',), ('labels', 3, 'train'), ('make', _R3), ('save', _R3),
        ('read', _R3), ('reload', _R3), ('labels', 3, 'test'), ('score', 3),
        ('labels', 4, 'train'), ('read', _R3), ('make', _WARM), ('save', _WARM),
        ('make', _COLD), ('save', _COLD), ('read', _WARM), ('reload', _WARM),
        ('read', _COLD), ('reload', _COLD), ('labels', 4, 'test'), ('score', 4),
    ]
    assert batches[_R3] == batches[_WARM] == batches[_COLD]
    assert backward[_WARM] == backward[_COLD] != backward[_R3]
    assert [len(batch) // (64 * 4) for batch in batches[_WARM]] == [2, 2, 1] * 2
    assert predictions[_R3] == predictions[_WARM] == predictions[_COLD]
    assert [len(batch) // (64 * 4) for batch in predictions[_R3]] == [2, 1]
    assert saved['status'] == 'SUCCEEDED' and summary['phase'] == 'COMPLETE'
    assert summary['public_kat'] == 'PASSED' and summary['method'] == config.METHOD
    assert summary['key_batch_id'] == config.KEY_BATCH_ID and summary['key_id'] == config.KEY_ID
    assert summary['cells']['r4'] == {
        'train_hash': panels[4, 'train'].digest(), 'test_hash': panels[4, 'test'].digest(),
        'test': r4_scores,
    }
    assert set(summary['arms']) == set(_SLOTS)
    for slot in _SLOTS:
        arm = summary['arms'][slot]
        assert arm['selected'] == {'ref': f'model/{slot}.pt',
                                   'sha256': sha256(raw[slot]).hexdigest(),
                                   'epoch': 2, 'step': 6, 'train_bce': .5}
        assert len(arm['train']) == 2 and arm['best_reloaded']
        assert arm['prepared_wall_seconds'] > 0 and arm['reload_wall_seconds'] > 0
        assert ('warm_start_sha256' in arm) == (slot == _WARM)
    assert summary['arms'][_WARM]['warm_start_sha256'] == summary['arms'][_R3]['selected']['sha256']
    for counter, value in caps.items():
        assert saved['counts'][f'attempted_{counter}'] == value
        assert saved['counts'][f'completed_{counter}'] == value


def test_production_binds_routed_weights_before_fresh_optimizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from cipher_lab_plugins.direct_block.cube_compare import checkpoint, engine
    from cipher_lab_plugins.direct_block.present64_frontier import data as public_gate
    from cipher_lab_plugins.direct_block.present_r3_matched import runtime
    from cipher_lab_plugins.direct_block.present_r34_transfer import data, score
    from cipher_lab_plugins.direct_block.routed_lstm import geometry, model

    trace: list[tuple[object, ...]] = []
    optimizers: list[object] = []
    models: list[SimpleNamespace] = []
    fixture_data = object()

    def build(cipher: str, arm: str, seed: int) -> SimpleNamespace:
        trace.append(('build', cipher, arm, seed))
        param = SimpleNamespace(requires_grad=True, numel=lambda: 13)
        network = SimpleNamespace(parameters=lambda: [param])
        models.append(network)
        return network

    def restore(network: SimpleNamespace, raw: bytes, **kwargs: Any) -> None:
        assert network is models[1] and raw == b'durable weights'
        assert kwargs == {'identity': identity, 'max_bytes': config.CHECKPOINT_BYTES}
        trace.append(('restore',))

    def rmsprop(params: list[object], **options: object) -> object:
        assert params == models[-1].parameters()
        assert options == config.optimizer_options()
        fresh = object()
        optimizers.append(fresh)
        trace.append(('optimizer',))
        return fresh

    def matched(network: SimpleNamespace, device: torch.device, **kw: Any) -> object:
        assert device.type == 'cpu' and network is models[-1]
        assert kw['identity'] == identity
        assert kw['width'] == 64 and kw['clip'] is None
        assert kw['checkpoint_bytes'] == config.CHECKPOINT_BYTES
        return kw['optimizer_factory'](network.parameters())

    def run(meter: object, store: object, summary: dict[str, object], **kw: Any) -> None:
        assert meter is store is fixture_data
        assert kw['gate'] is public_gate.gate and kw['make_panels'] is data.production_panels
        assert kw['round3'] is score.round3 and kw['round4'] is score.round4
        assert summary['device'] == {'type': 'fixture'} and summary['runtime'] == {'fake': True}
        for slot in _SLOTS:
            arm: dict[str, object] = {}
            kw['make'](slot, b'durable weights' if slot == _WARM else None, arm)
            assert arm == {'parameters': 13, 'wiring_sha': 'fake-wiring'}

    identity = f'{config.METHOD}/present-routed'
    monkeypatch.setattr(config, 'GPU_DEVICE', 'cpu')
    monkeypatch.setattr(engine, 'configure_runtime', lambda: {'fake': True})
    monkeypatch.setattr(checkpoint, 'restore', restore)
    monkeypatch.setattr(runtime, '_MatchedEngine', matched)
    monkeypatch.setattr(geometry, 'wiring_sha', lambda *args: 'fake-wiring')
    monkeypatch.setattr(model, 'build', build)
    monkeypatch.setattr(torch.optim, 'RMSprop', rmsprop)
    monkeypatch.setattr(training, 'run', run)
    supplied: Any = fixture_data
    training.production(supplied, supplied, {'device': {'type': 'fixture'}})
    build_event = ('build', 'present', 'routed', config.INIT_SEED)
    assert trace == [build_event, ('optimizer',), build_event, ('restore',), ('optimizer',),
                     build_event, ('optimizer',)]
    assert len(set(optimizers)) == 3
