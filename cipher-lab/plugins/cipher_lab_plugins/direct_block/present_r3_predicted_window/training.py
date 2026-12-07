"""Fit two independent classifiers, then score three aligned TEST arms."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from typing import Protocol, cast

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import Counts
from ..fit import (
    BatchPanel,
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
from ..present_r3_key_control.training import _checked_counts
from . import config


class _Panels[Pair](Protocol):
    @property
    def audit(self) -> dict[str, object]: ...

    def panel(self, split: str) -> Pair: ...


class _WindowPanel(BatchPanel, Protocol):
    @property
    def features(self) -> Floats: ...

    @property
    def labels(self) -> Labels: ...


type Predictor = Callable[[Floats], Floats]
type _ScoreTest = Callable[[Labels, Floats, Floats, Floats, Floats, Floats], dict[str, object]]


def _predict(engine: Engine, panel: _WindowPanel, meter: Meter) -> Floats:
    logits = np.empty((len(panel), 1), dtype=np.float32)
    for at in batch_indices(len(panel), config.BATCH_SIZE):
        x, y = panel.batch(at)
        if x.shape != (len(at), config.INPUT_BITS) or y.shape != (len(at), 1):
            raise ValueError('invalid window classifier batch shape')
        logits[at] = predict_batch(engine, x, y, meter)
    logits.setflags(write=False)
    return logits


def run[Pair](
    meter: Meter, store: RunStore, summary: dict[str, object], *, work: dict[str, int],
    gate: Callable[[Meter], None], load_predictor: Callable[[], Predictor],
    make_panels: Callable[[Meter], _Panels[Pair]],
    materialize: Callable[[Pair, Predictor, Meter], tuple[_WindowPanel, _WindowPanel]],
    make_engine: Callable[[str, dict[str, object]], Engine],
    measure: Callable[[Labels, Floats], dict[str, object]], score_test: _ScoreTest,
) -> None:
    arms: dict[str, dict[str, object]] = {}
    panel_digests: dict[str, dict[str, str]] = {}
    track_verification = False
    summary.update(arms=arms, active_slot=None, active_panel=None, test_admitted=False,
                   public_kat='NOT_STARTED', panel_digests=panel_digests)
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    order = seeded_order(config.SPLIT_ROWS['train'], config.ORDER_SEED)

    def phase(name: str) -> None:
        summary['phase'] = name

    def snapshot(counts: dict[str, object]) -> None:
        public = summary
        if track_verification:
            # The store can retain one bounded field from the last committed snapshot.
            evidence = {'arms': arms, 'panel_digests': panel_digests, 'work': dict(work)}
            public = {**summary, 'verification_evidence': evidence}
        store.write_snapshot({'summary': public, 'counts': counts})

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        assert_source(store)
        meter.check()
        snapshot(meter.snapshot())
        meter.check()

    @contextmanager
    def charge(*, blocks: int = 0, forwards: int = 0, updates: int = 0,
               forward_unit: str | None = None) -> Iterator[None]:
        before = meter.snapshot()
        expected = Counts(real_blocks=blocks, null_words=0, optimizer_updates=updates,
                          forward_rows=forwards)
        matched = True
        try:
            yield
        finally:
            after = meter.snapshot()
            for status in ('attempted', 'completed'):
                for kind, total in expected.items():
                    count_key = f'{status}_{kind}'
                    actual = cast(int, after[count_key]) - cast(int, before[count_key])
                    matched &= actual == total
                    unit = 'label_blocks' if kind == 'real_blocks' else (
                        forward_unit if kind == 'forward_rows' else None)
                    if unit is not None:
                        work[f'{status}_{unit}'] += actual
        if not matched:
            raise ValueError('unexpected phase counts')

    mark('KAT')
    with charge(blocks=config.KAT_BLOCKS):
        gate(meter)
    summary['public_kat'] = 'PASSED'
    mark('PREDICTOR_SOURCE')
    with charge():
        frozen = load_predictor()
    summary['predictor_source'] = {**config.predictor_source(), 'verified': True}
    mark('PANELS')
    with charge():
        panels = make_panels(meter)
    summary['panel_audit'] = panels.audit

    def panel(split: str) -> tuple[_WindowPanel, _WindowPanel]:
        rows = config.SPLIT_ROWS[split]
        summary.update(active_slot=None, active_panel=split)
        mark(f'{split.upper()}_LABELS')
        with charge(blocks=2 * rows):
            pairs = panels.panel(split)
        mark(f'{split.upper()}_WINDOWS')
        with charge(forwards=2 * rows, forward_unit='frozen_predictor_endpoints'):
            real, predicted = materialize(pairs, frozen, meter)
        for side in (real, predicted):
            if (len(side) != rows or side.features.shape != (rows, config.INPUT_BITS)
                    or side.features.dtype != np.float32 or side.features.flags.writeable
                    or side.labels.shape != (rows, 1) or side.labels.dtype != np.uint8
                    or side.labels.flags.writeable):
                raise ValueError('invalid classifier panel shape or storage')
        if not np.array_equal(real.labels, predicted.labels):
            raise ValueError('misaligned classifier labels')
        # Canonical C-order bytes: little-endian FP32 features and uint8 labels.
        panel_digests[split] = {
            'real_features_sha256': sha256(
                np.ascontiguousarray(real.features, dtype='<f4')).hexdigest(),
            'predicted_features_sha256': sha256(
                np.ascontiguousarray(predicted.features, dtype='<f4')).hexdigest(),
            'labels_sha256': sha256(np.ascontiguousarray(real.labels)).hexdigest(),
        }
        summary['active_panel'] = None
        mark(f'{split.upper()}_WINDOWS_READY')
        return real, predicted

    trains = panel('train')
    prepared: dict[str, tuple[Engine, Best]] = {}
    for slot, train in zip(config.SLOTS, trains, strict=True):
        arm: dict[str, object] = {'slot': slot, 'epochs_completed': 0, 'fit_attempted': False,
                                  'fit_completed': False, 'best_reloaded': False}
        arms[slot] = arm
        summary['active_slot'] = slot
        mark('MODEL')
        with charge():
            engine = make_engine(slot, arm)
        if any(engine is existing for existing, _ in prepared.values()):
            raise ValueError('classifier engines must be independent')
        arm['fit_attempted'] = True
        mark('FIT')
        work['attempted_fits'] += 1
        with charge(forwards=config.EPOCHS * len(train), updates=config.steps_per_fit(),
                    forward_unit='train_presentations'):
            best = fit_final(train, engine, order, slot, arm, summary, settings, meter, store,
                             phase=phase)
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != config.EPOCHS:
            raise ValueError('incomplete final fit')
        prepared[slot] = engine, best
        arm['fit_completed'] = True
        work['completed_fits'] += 1
        mark('FIT_COMPLETE')
    del trains, train

    for slot, (engine, best) in prepared.items():
        summary['active_slot'] = slot
        mark('BEST_RELOAD')
        with charge():
            reload_best(engine, best, arms[slot], summary, settings.checkpoint_bytes, meter, store,
                        phase=phase)
    if not all(arm['fit_completed'] is True and arm['best_reloaded'] is True
               for arm in arms.values()):
        raise ValueError('both final fits must strictly restore before DEV and TEST')

    def verify_models() -> None:
        for _, (ref, digest) in prepared.values():
            meter.check()
            store.read_model(ref, digest, settings.checkpoint_bytes)
        meter.check()
        assert_source(store)
        meter.check()

    track_verification = True
    store._failure_evidence_key = 'verification_evidence'
    devs = panel('dev')
    for slot, dev in zip(config.SLOTS, devs, strict=True):
        summary['active_slot'] = slot
        mark('DEV_FORWARD')
        with charge(forwards=len(dev), forward_unit='dev_forward_pairs'):
            dev_logits = _predict(prepared[slot][0], dev, meter)
        mark('DEV_SCORE')
        with charge():
            arms[slot]['dev'] = measure(dev.labels, dev_logits)
        mark('DEV_SCORED')
    del devs, dev, dev_logits

    mark('PRE_TEST_VERIFY')
    verify_models()
    summary['test_admitted'] = True
    real, predicted = panel('test')
    a, b = (prepared[slot][0] for slot in config.SLOTS)
    test_logits: list[Floats] = []
    for name, engine, inputs in (('A', a, real), ('B', b, predicted), ('C', a, predicted)):
        summary['active_slot'] = 'predicted' if name == 'B' else 'true'
        mark(f'TEST_{name}_FORWARD')
        with charge(forwards=len(inputs), forward_unit='test_forward_pairs'):
            test_logits.append(_predict(engine, inputs, meter))
    summary['active_slot'] = None
    mark('TEST_SCORE')
    a_logits, b_logits, c_logits = test_logits
    with charge():
        result = score_test(real.labels, a_logits, b_logits, c_logits, real.features,
                            predicted.features)
    if result.keys() != {'arms', 'paired', 'window', 'decision'}:
        raise ValueError('incomplete TEST score')

    phase('FINALIZE')
    meter.check()
    assert_source(store)
    meter.check()
    counts = _checked_counts(meter, config.CAPS)
    if work != {f'{status}_{unit}': cap for status in ('attempted', 'completed')
                for unit, cap in config.work_caps().items()}:
        raise ValueError('incomplete experiment counts')
    snapshot(counts)
    verify_models()

    # Commit TEST only with the successful terminal, after both archive checks.
    terminal = {**summary, 'phase': 'COMPLETE', 'test': result, 'work': dict(work)}
    store.finalize({'status': 'SUCCEEDED', 'summary': terminal, 'counts': meter.snapshot()})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object], *,
               work: dict[str, int]) -> None:
    from functools import partial

    import torch

    from ..present_r3_key_control.runtime import configure
    from . import data, runtime, score, windows

    device = torch.device(config.GPU_DEVICE)
    summary['runtime'] = configure(device)
    run(meter, store, summary, work=work, gate=data.gate,
        load_predictor=partial(runtime.load_predictor, device), make_panels=data.production,
        materialize=windows.materialize, make_engine=partial(runtime.make_engine, device),
        measure=score.measure, score_test=score.test)
