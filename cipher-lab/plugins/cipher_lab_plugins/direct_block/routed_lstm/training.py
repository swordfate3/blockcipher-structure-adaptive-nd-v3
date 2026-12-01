"""Run the fixed matrix and commit each cipher only after scoring its common TEST."""
from __future__ import annotations

from collections.abc import Callable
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
from . import config, data
from .data import Panel

Gate = Callable[[str, Meter], None]
Stage = Callable[[str, Meter], Callable[[str], Panel]]
MakeEngine = Callable[[str, str, dict[str, object]], Engine]
Measure = Callable[[str, Labels, dict[str, Floats], Labels], object]


def _checked_counts(meter: Meter, expected: Counts) -> dict[str, object]:
    actual = meter.snapshot()
    if any(actual[f'{status}_{kind}'] != count for kind, count in expected.items()
           for status in ('attempted', 'completed')):
        raise ValueError('routed-LSTM count mismatch')
    return actual


def _fit_delta(before: dict[str, object], after: dict[str, object]) -> dict[str, int]:
    keys = (f'{status}_{kind}' for kind in config.fit_counts()
            for status in ('attempted', 'completed'))
    return {key: cast(int, after[key]) - cast(int, before[key]) for key in keys}


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Gate, stage: Stage, make: MakeEngine, measure: Measure,
        peaks: Callable[[], dict[str, int]] | None = None) -> None:
    cells: dict[str, dict[str, object]] = {}
    public_kat: dict[str, str] = {}
    progress: dict[str, object] = {'attempted': 0, 'completed': 0, 'arms': {}}
    summary.update(method=config.METHOD, retry_count=0, cells=cells, public_kat=public_kat,
                   active_cipher=None, active_slot=None, fit_progress=progress)
    # RunStore can seal itself on a storage fault. Preserve its already committed
    # scientific prefix and use the live meter for its bounded fallback counts.
    store._failure_evidence_key = 'cells'
    store._failure_counts_supplier = meter.snapshot
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES,
                           allow_partial_batch=True)

    def phase(name: str) -> None:
        summary['phase'] = name

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})

    def wall() -> float:
        return cast(float, meter.snapshot()['wall_elapsed_seconds'])

    def run_cell(cipher: str, prefix: int) -> dict[str, object]:
        arms: dict[str, dict[str, object]] = {}
        active_arms: dict[str, dict[str, object]] = {}
        progress['arms'] = active_arms
        summary['active_cipher'] = cipher
        public_kat[cipher] = 'RUNNING'
        mark('KAT')
        assert_source(store)
        _checked_counts(meter, config.counts(prefix))
        gate(cipher, meter)
        _checked_counts(meter, config.counts(prefix, kat=True))
        public_kat[cipher] = 'PASSED'
        mark('PANELS')
        label = stage(cipher, meter)
        _checked_counts(meter, config.counts(prefix, kat=True))
        mark('TRAIN_LABELS')
        assert_source(store)
        train = label('train')
        width = config.WIDTHS[cipher]
        if len(train) != config.TRAIN_ROWS or train.labels.shape != (len(train), width):
            raise ValueError('wrong TRAIN panel shape')
        panel_hashes = {'train': train.digest()}
        order = seeded_order(len(train), config.ORDER_SEED)

        reloads: list[tuple[Engine, Best, dict[str, object]]] = []
        for index, name in enumerate(config.ARMS):
            slot = f'{cipher}-{name}'
            summary['active_slot'] = slot
            arm: dict[str, object] = {'slot': slot, 'init_seed': config.INIT_SEED,
                                      'epochs_completed': 0, 'best_reloaded': False}
            arms[name] = active_arms[slot] = arm
            mark('MODEL')
            assert_source(store)
            expected = config.counts(prefix, kat=True, train=True, fits=index)
            initial = _checked_counts(meter, expected)
            started = wall()
            engine = make(cipher, name, arm)
            if any(engine is other for other, _, _ in reloads):
                raise ValueError('distinct engines required')
            progress['attempted'] = prefix * len(config.ARMS) + index + 1
            mark('FIT')
            best = fit_final(train, engine, order, slot, arm, summary, settings, meter, store,
                             phase=phase)
            if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
                raise ValueError('incomplete final fit')
            meter.check()
            actual = _checked_counts(meter, config.counts(prefix, kat=True, train=True,
                                                           fits=index + 1))
            arm.update(prepared_wall_seconds=wall() - started,
                       prepared_counts=_fit_delta(initial, actual))
            progress['completed'] = progress['attempted']
            reloads.append((engine, best, arm))
            mark('ARM_PREPARED')

        # No TEST labels or model predictions before all three ordered durable reloads.
        for engine, best, arm in reloads:
            summary['active_slot'] = arm['slot']
            started = wall()
            reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store,
                        phase=phase)
            meter.check()
            arm['reload_wall_seconds'] = wall() - started
        summary['active_slot'] = None
        mark('TEST_LABELS')
        assert_source(store)
        fits = len(config.ARMS)
        _checked_counts(meter, config.counts(prefix, kat=True, train=True, fits=fits))
        test = label('test')
        if len(test) != config.TEST_ROWS or test.labels.shape != (len(test), width):
            raise ValueError('wrong TEST panel shape')
        _checked_counts(meter, config.counts(prefix, kat=True, train=True, fits=fits, test=True))
        panel_hashes['test'] = test.digest()
        logits: dict[str, Floats] = {}
        for name, (engine, _, arm) in zip(config.ARMS, reloads, strict=True):
            summary['active_slot'] = arm['slot']
            phase('TEST_FORWARD')
            meter.check()
            started = wall()
            output = np.empty((len(test), width), dtype=np.float32)
            for at in batch_indices(len(test), settings.batch_size):
                x, y = test.batch(at)
                if len(x) != len(at) or y.shape != (len(at), width):
                    raise ValueError('invalid TEST batch shape')
                output[at] = predict_batch(engine, x, y, meter)
            meter.check()
            arm['test_wall_seconds'] = wall() - started
            logits[name] = output
        summary['active_slot'] = None
        mark('TEST_SCORE')
        _checked_counts(meter, config.counts(prefix + 1))
        scores = measure(cipher, train.labels, logits, test.labels)
        return {'arms': arms, 'panel_hashes': panel_hashes, 'test': scores}

    for prefix, cipher in enumerate(config.CIPHERS):
        cell = run_cell(cipher, prefix)
        phase('CELL_COMMIT')
        assert_source(store)
        meter.check()
        actual = _checked_counts(meter, config.counts(prefix + 1))
        committed = {**cells, cipher: cell}
        # One write makes the complete cell visible. Snapshots during a cell only
        # carry its bounded fit progress, never any partial TEST scores.
        commit_summary = {**summary, 'cells': committed, 'active_cipher': None,
                          'fit_progress': {**progress, 'arms': {}}}
        store.write_snapshot({'summary': commit_summary, 'counts': actual})
        cells = committed
        progress['arms'] = {}
        summary.update(cells=cells, active_cipher=None)

    phase('FINALIZE')
    if peaks is not None:
        summary['gpu_peaks'] = peaks()
    assert_source(store)
    meter.check()
    actual = _checked_counts(meter, config.counts(len(config.CIPHERS)))
    store.finalize({'status': 'SUCCEEDED', 'counts': actual,
                    'summary': {**summary, 'phase': 'COMPLETE'}})


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..cube_compare.engine import configure_runtime
    from ..cube_compare.preflight import gpu_peaks
    from ..present_r3_matched.runtime import _MatchedEngine
    from . import geometry, model, score

    summary['runtime'] = configure_runtime()
    device = torch.device(config.GPU_DEVICE)

    def make(cipher: str, name: str, arm: dict[str, object]) -> _MatchedEngine:
        network = model.build(cipher, name, config.INIT_SEED)
        arm['parameters'] = sum(p.numel() for p in network.parameters() if p.requires_grad)
        arm['wiring_sha'] = geometry.wiring_sha(cipher, name)
        factory = partial(torch.optim.RMSprop, **config.optimizer_options())
        return _MatchedEngine(network, device, identity=f'{config.METHOD}/{cipher}-{name}',
                              width=config.WIDTHS[cipher], optimizer_factory=factory, clip=None,
                              checkpoint_bytes=config.CHECKPOINT_BYTES)

    run(meter, store, summary, gate=data.gate, stage=data.stage, make=make,
        measure=score.measure, peaks=gpu_peaks)
