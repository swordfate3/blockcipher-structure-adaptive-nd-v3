"""Run the metered R3 pretrain, R4 warm fit, and R4 cold fit in order."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import cast

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import Counts
from ..fit import (
    Best,
    Engine,
    FitSettings,
    Floats,
    Labels,
    assert_source,
    batch_indices,
    fit_final,
    predict_batch,
    reload_best,
    seeded_order,
)
from ..present64_frontier.data import Panel
from . import config

MakeEngine = Callable[[str, bytes | None, dict[str, object]], Engine]


def _checked_counts(meter: Meter, expected: Counts) -> dict[str, object]:
    actual = meter.snapshot()
    if any(actual[f'{status}_{kind}'] != value for kind, value in expected.items()
           for status in ('attempted', 'completed')):
        raise ValueError('R3/R4 transfer count mismatch')
    return actual


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None],
        make_panels: Callable[[Meter], Callable[[int, str], Panel]],
        make: MakeEngine,
        round3: Callable[[Labels, Floats, Labels], dict[str, object]],
        round4: Callable[[Labels, Mapping[str, Floats], Labels], dict[str, object]]) -> None:
    arms: dict[str, dict[str, object]] = {}
    summary.update(method=config.METHOD, key_batch_id=config.KEY_BATCH_ID, key_id=config.KEY_ID,
                   retry_count=0, active_slot=None, cells={}, arms=arms)
    store._failure_evidence_key = 'cells'
    store._failure_counts_supplier = meter.snapshot
    r3, warm, cold = config.SLOTS
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    order = seeded_order(config.TRAIN_ROWS, config.ORDER_SEED)

    def phase(name: str) -> None:
        summary['phase'] = name

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})

    def wall() -> float:
        return cast(float, meter.snapshot()['wall_elapsed_seconds'])

    mark('KAT')
    assert_source(store)
    _checked_counts(meter, config.counts())
    meter.check()
    gate(meter)
    _checked_counts(meter, config.counts(kat=True))
    summary['public_kat'] = 'PASSED'
    mark('PANELS')
    assert_source(store)
    meter.check()
    label = make_panels(meter)
    _checked_counts(meter, config.counts(kat=True))

    def panel(depth: int, split: str, expected: Counts) -> Panel:
        summary['active_slot'] = None
        mark('TRAIN_LABELS' if split == 'train' else 'TEST_LABELS')
        assert_source(store)
        meter.check()
        result = label(depth, split)
        rows = config.TRAIN_ROWS if split == 'train' else config.TEST_ROWS
        if len(result) != rows or result.labels.shape != (rows, 64):
            raise ValueError('wrong transfer panel shape')
        _checked_counts(meter, expected)
        return result

    def prepare(slot: str, train: Panel, before: Counts, after: Counts, *,
                warm_start: Best | None = None) -> tuple[Engine, Best]:
        arm: dict[str, object] = {'slot': slot, 'init_seed': config.INIT_SEED,
                                  'epochs_completed': 0, 'best_reloaded': False}
        arms[slot] = arm
        summary['active_slot'] = slot
        mark('MODEL')
        assert_source(store)
        meter.check()
        initial = _checked_counts(meter, before)
        started = wall()
        raw = None
        if warm_start is not None:
            phase('WARM_START')
            ref, digest = warm_start
            raw = store.read_model(ref, digest, settings.checkpoint_bytes)
            meter.check()
        engine = make(slot, raw, arm)
        del raw
        if warm_start is not None:
            arm['warm_start_sha256'] = warm_start[1]
        mark('FIT')
        best = fit_final(train, engine, order, slot, arm, summary, settings, meter, store,
                         phase=phase)
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete final fit')
        actual = _checked_counts(meter, after)
        keys = (f'{status}_{kind}' for kind in after for status in ('attempted', 'completed'))
        arm.update(prepared_wall_seconds=wall() - started,
                   prepared_counts={key: cast(int, actual[key]) - cast(int, initial[key])
                                    for key in keys})
        mark('ARM_PREPARED')
        return engine, best

    def reload(slot: str, engine: Engine, best: Best) -> None:
        summary['active_slot'] = slot
        started = wall()
        arm = arms[slot]
        reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store,
                    phase=phase)
        meter.check()
        arm['reload_wall_seconds'] = wall() - started

    def predict(slot: str, engine: Engine, test: Panel) -> Floats:
        summary['active_slot'] = slot
        phase('TEST_FORWARD')
        started = wall()
        logits = np.empty((len(test), 64), dtype=np.float32)
        for at in batch_indices(len(test), settings.batch_size):
            meter.check()
            x, y = test.batch(at)
            if len(x) != len(at) or y.shape != (len(at), 64):
                raise ValueError('invalid transfer TEST batch shape')
            logits[at] = predict_batch(engine, x, y, meter)
        arms[slot]['test_wall_seconds'] = wall() - started
        return logits

    train3_counts = config.counts(kat=True, train_panels=1)
    train3 = panel(3, 'train', train3_counts)
    engine3, best3 = prepare(r3, train3, train3_counts,
                             config.counts(1, kat=True, train_panels=1))
    reload(r3, engine3, best3)
    test3 = panel(3, 'test', config.counts(1, kat=True, train_panels=1, test_panels=1))
    direct = predict(r3, engine3, test3)
    del engine3
    direct.setflags(write=False)
    summary['active_slot'] = None
    mark('TEST_SCORE')
    r3_done = config.counts(1, kat=True, train_panels=1, test_panels=1, predictions=1)
    _checked_counts(meter, r3_done)
    cell3 = {'train_hash': train3.digest(), 'test_hash': test3.digest(),
             'test': round3(train3.labels, direct, test3.labels),
             'checkpoint': {'ref': best3[0], 'sha256': best3[1], 'strictly_reloaded': True}}
    del train3, test3
    phase('CELL_COMMIT')
    assert_source(store)
    meter.check()
    cells = {'r3': cell3}
    store.write_snapshot({'summary': {**summary, 'cells': cells},
                          'counts': _checked_counts(meter, r3_done)})
    summary['cells'] = cells

    def r4_counts(fits: int, *, test_panels: int = 1, predictions: int = 1) -> Counts:
        return config.counts(fits, kat=True, train_panels=2,
                             test_panels=test_panels, predictions=predictions)

    train4 = panel(4, 'train', r4_counts(1))
    engine_warm, best_warm = prepare(warm, train4, r4_counts(1), r4_counts(2), warm_start=best3)
    engine_cold, best_cold = prepare(cold, train4, r4_counts(2), r4_counts(3))
    reload(warm, engine_warm, best_warm)
    reload(cold, engine_cold, best_cold)
    test4 = panel(4, 'test', r4_counts(3, test_panels=2))
    logits = {'direct': direct, 'warm': predict(warm, engine_warm, test4),
              'cold': predict(cold, engine_cold, test4)}
    summary['active_slot'] = None
    mark('TEST_SCORE')
    full = r4_counts(3, test_panels=2, predictions=3)
    _checked_counts(meter, full)
    cell4 = {'train_hash': train4.digest(), 'test_hash': test4.digest(),
             'test': round4(train4.labels, logits, test4.labels)}
    phase('FINALIZE')
    assert_source(store)
    meter.check()
    terminal = {**summary, 'cells': {**cells, 'r4': cell4}, 'phase': 'COMPLETE'}
    store.finalize({'status': 'SUCCEEDED', 'counts': _checked_counts(meter, full),
                    'summary': terminal})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..cube_compare import checkpoint
    from ..cube_compare.engine import configure_runtime
    from ..present64_frontier.data import gate
    from ..present_r3_matched.runtime import _MatchedEngine
    from ..routed_lstm import geometry, model
    from .data import production_panels
    from .score import round3, round4

    summary['runtime'] = configure_runtime()
    device = torch.device(config.GPU_DEVICE)
    summary.setdefault('device', str(device))
    factory = partial(torch.optim.RMSprop, **config.optimizer_options())
    # R3 and R4 share the identity of their model-only checkpoint format.
    identity = f'{config.METHOD}/present-routed'

    def make(slot: str, raw: bytes | None, arm: dict[str, object]) -> Engine:
        network = model.build('present', 'routed', config.INIT_SEED)
        arm['parameters'] = sum(p.numel() for p in network.parameters() if p.requires_grad)
        arm['wiring_sha'] = geometry.wiring_sha('present', 'routed')
        if raw is not None:
            checkpoint.restore(network, raw, identity=identity, max_bytes=config.CHECKPOINT_BYTES)
        return _MatchedEngine(network, device, identity=identity, width=64,
                              optimizer_factory=factory, clip=None,
                              checkpoint_bytes=config.CHECKPOINT_BYTES)

    run(meter, store, summary, gate=gate, make_panels=production_panels, make=make,
        round3=round3, round4=round4)
