"""Fixed-epoch auxiliary-supervision training and global readback gate."""
from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from itertools import pairwise
from typing import TYPE_CHECKING, cast

import numpy as np

from ..direct_boundary.training import _hold_model_reads as _hold_model_reads
from ..direct_boundary.training import _model_metadata as _model_metadata
from ..fit import (
    Best,
    FitSettings,
    _training_order,
    assert_source,
)
from ..simeck_r3_predicted_pair.training import _require, _same_labels, _track
from . import config, score

if TYPE_CHECKING:
    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Meter

    from ..fit import Floats, Indices, Labels
    from ..simeck_r3_predicted_pair.data import Panel
    from .data import Panels
    from .runtime import AuxEngine

_STATUSES = ('attempted', 'completed')
_RECEIPT_UNITS = ('prefix7_blocks', 'round8_blocks')
_AUDIT_GROWTH = ('split_rows', 'plaintext_sha256', 'mask_sha256', 'label_sha256')


def _delta(before: dict[str, object], after: dict[str, object], status: str,
           kind: str) -> int:
    """Meter delta of one ``<status>_<kind>`` counter between two snapshots."""
    return cast(int, after[f'{status}_{kind}']) - cast(int, before[f'{status}_{kind}'])


def _slots(key_id: str) -> tuple[str, ...]:
    return tuple(slot for slot in config.SLOTS if slot.startswith(f'{key_id}-'))


def _arm(slot: str) -> str:
    return slot.split('-', 1)[1]


def _checked(panel: Panel, rows: int, split: str) -> Panel:
    labels = panel.labels
    if (len(panel) != rows or labels.dtype != np.uint8 or labels.shape != (rows, 1)
            or np.any(labels > 1) or np.count_nonzero(labels) != rows // 2):
        raise ValueError(f'invalid {split} panel labels or row count')
    return panel


def _predict(engine: AuxEngine, panel: Panel, meter: Meter) -> Floats:
    from ..fit import batch_indices, predict_batch

    logits = np.empty(panel.labels.shape, dtype=np.float32)
    for indices in batch_indices(len(panel), config.BATCH_SIZE):
        meter.check()
        inputs, labels = panel.batch(indices)
        if (inputs.shape != (len(indices), config.INPUT_BITS) or inputs.dtype != np.float32
                or not np.array_equal(labels, panel.labels[indices])):
            raise ValueError('invalid prediction batch')
        logits[indices] = predict_batch(engine, inputs, labels, meter)
    return logits


def _predict_with_aux(engine: AuxEngine, panel: Panel, meter: Meter,
                      provider: Panels) -> tuple[Floats, dict[str, object]]:
    """One TEST pass: classification logits and thresholded aux words, then one aggregate.

    Auxiliary logits are only ever compared against the in-memory true S_7 inside the
    provider; neither they nor S_7 are exposed, only the count aggregate is returned.
    """
    from ..fit import batch_indices
    from ..simeck_r3_predicted_pair.data import _words

    rows = len(panel)
    labels = panel.labels
    logits = np.empty(labels.shape, dtype=np.float32)
    aux_0 = np.empty(rows, dtype=np.uint64)
    aux_1 = np.empty(rows, dtype=np.uint64)
    for indices in batch_indices(rows, config.BATCH_SIZE):
        meter.check()
        inputs, batch_labels = panel.batch(indices)
        if (inputs.shape != (len(indices), config.INPUT_BITS) or inputs.dtype != np.float32
                or not np.array_equal(batch_labels, labels[indices])):
            raise ValueError('invalid prediction batch')
        meter.reserve('forward_rows', len(indices))
        cls, aux = engine.predict_with_aux(inputs)
        if (cls.dtype != np.float32 or cls.shape != (len(indices), 1)
                or not np.isfinite(cls).all() or aux.dtype != np.float32
                or aux.shape != (len(indices), 2, config.AUX_BITS // 2)
                or not np.isfinite(aux).all()):
            raise ValueError('invalid auxiliary logits')
        meter.complete('forward_rows', len(indices))
        logits[indices] = cls
        aux_0[indices] = _words(aux[:, 0, :] >= 0.)
        aux_1[indices] = _words(aux[:, 1, :] >= 0.)
    return logits, provider.score_aux(aux_0, aux_1)


def _batch_bounds(rows: int, batch: int) -> tuple[int, ...]:
    """Epoch batch boundaries with the shared singleton tail rebalancing.

    When ``rows % batch == 1`` a naive split would leave a size-1 tail, which
    ``BatchNorm1d`` rejects in training mode. The last two batches are then
    ``(batch - 1)`` and ``2`` (``rows=10, batch=3`` -> ``3, 3, 2, 2``), so every batch
    is BN-safe, the permutation order and the total row count are preserved and the
    update count stays ``ceil(rows / batch)``.
    """
    if type(rows) is not int or type(batch) is not int or rows < 2 or batch < 2:
        raise ValueError('invalid fit panel size')
    if rows % batch != 1:
        return (*range(0, rows, batch), rows)
    if batch < 3:
        raise ValueError('TRAIN batch size must accommodate singleton tail rebalancing')
    tail = rows - 2
    return (*range(0, tail, batch), tail, rows)


def _train_aux_batch(engine: AuxEngine, x: Floats, y: Labels, aux: Floats, meter: Meter,
                     cls_total: float, aux_total: float, train_rows: int) -> tuple[
                         float, float, int]:
    """One metered auxiliary-supervision batch: forward, weighted loss, backward, update."""
    meter.reserve('forward_rows', len(x))
    backward = engine.train_forward_aux(x)
    meter.complete('forward_rows', len(x))
    meter.check()
    losses = backward(y, aux)
    del backward
    if type(losses) is not tuple or len(losses) != 3:
        raise ValueError('invalid training loss tuple')
    values: list[float] = []
    for item in cast(tuple[object, object, object], losses):
        if type(item) not in (int, float):
            raise ValueError('invalid training loss')
        value = float(cast(float, item))
        if not math.isfinite(value) or value < 0.:
            raise ValueError('invalid training loss')
        values.append(value)
    cls_loss, aux_loss, total_loss = values
    if not math.isclose(total_loss, cls_loss + engine.aux_weight * aux_loss,
                        rel_tol=1e-5, abs_tol=1e-7):
        raise ValueError('invalid auxiliary training loss')
    cls_total += cls_loss * len(x)
    aux_total += aux_loss * len(x)
    train_rows += len(x)
    meter.reserve('optimizer_updates', 1)
    engine.update()
    meter.complete('optimizer_updates', 1)
    return cls_total, aux_total, train_rows


def _fit_final(train: Panel, engine: AuxEngine, order: Callable[[int], Indices], slot: str,
               arm: dict[str, object], summary: dict[str, object], settings: FitSettings,
               meter: Meter, store: RunStore, *,
               aux_targets: Callable[[Indices], Floats],
               phase: Callable[[str], None]) -> Best:
    """``fit.fit_final`` plus TRAIN-only S_7 auxiliary targets and weighted loss.

    Batching (with the shared singleton tail rebalancing), metering and the single final
    save follow the neighbour plugins; each batch fetches the binary S_7 targets with the
    same row indices and never feeds them into model inputs.
    """
    if (settings.selected_columns is not None or settings.dev_every_steps is not None
            or settings.early_stopping is not None or not settings.record_train_bce):
        raise ValueError('invalid final fit settings')
    rows, batch = len(train), settings.batch_size
    if not rows:
        raise ValueError('invalid fit panel size')
    bounds = _batch_bounds(rows, batch)
    meter.check()
    assert_source(store)
    curve: list[dict[str, object]] = []
    arm['train'] = curve
    step = 0
    for epoch in range(settings.epochs):
        meter.check()
        at = _training_order(order, epoch, rows)
        cls_total = aux_total = 0.
        train_rows = 0
        for start, stop in pairwise(bounds):
            phase('TRAIN')
            meter.check()
            indices = at[start:stop]
            x, y = train.batch(indices)
            if len(x) != len(indices) or len(y) != len(indices):
                raise ValueError('invalid training batch size')
            aux = aux_targets(indices)
            if (type(aux) is not np.ndarray or aux.dtype != np.float32
                    or aux.shape != (len(indices), config.AUX_BITS)
                    or not np.isfinite(aux).all()
                    or np.any((aux != 0.) & (aux != 1.))):
                raise ValueError('invalid auxiliary training targets')
            cls_total, aux_total, train_rows = _train_aux_batch(
                engine, x, y, aux, meter, cls_total, aux_total, train_rows)
            step += 1
        meter.check()
        assert_source(store)
        meter.check()
        train_bce = cls_total / train_rows
        aux_bce = aux_total / train_rows
        point: dict[str, object] = {
            'epoch': epoch + 1, 'step': step, 'train_bce': train_bce, 'aux_bce': aux_bce,
            'total_loss': train_bce + engine.aux_weight * aux_bce,
        }
        curve.append(point)
        arm['epochs_completed'] = epoch + 1
        counts = meter.snapshot()
        store.write_snapshot({'counts': counts, 'summary': summary})
        meter.check()
        store.append_event({'kind': 'epoch', 'counts': counts, 'summary': {**point, 'slot': slot}})

    phase('FINAL_SAVE')
    meter.check()
    raw = engine.dump()
    meter.check()
    if type(raw) is not bytes or not 0 < len(raw) <= settings.checkpoint_bytes:
        raise ValueError('invalid checkpoint size')
    digest = sha256(raw).hexdigest()
    assert_source(store)
    meter.check()
    ref = store.write_model(slot, raw)
    del raw
    meter.check()
    arm['selected'] = {**curve[-1], 'ref': ref, 'sha256': digest}
    store.write_snapshot({'counts': meter.snapshot(), 'summary': summary})
    meter.check()
    return ref, digest


def empty_work() -> dict[str, int]:
    return {f'{status}_{unit}': 0 for status in _STATUSES for unit in config.work_caps()}


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        kat_blocks: int, gate: Callable[[Meter], int],
        make_panels: Callable[[str, Meter], Panels],
        make_engine: Callable[[str, dict[str, object]], AuxEngine]) -> None:
    from ..fit import reload_best, seeded_order

    if type(kat_blocks) is not int or kat_blocks != config.KAT_BLOCK_LIMIT:
        raise ValueError('invalid public gate count')
    sizes = dict(config.SPLIT_ROWS)
    if (set(sizes) != {'train', 'dev', 'test'}
            or any(type(n) is not int or n <= 0 or n % 2 for n in sizes.values())):
        raise ValueError('invalid split sizes')
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    if settings.batch_size < 3:
        raise ValueError('TRAIN batch size must accommodate singleton tail rebalancing')
    order = seeded_order(sizes['train'], config.ORDER_SEED)
    arms: dict[str, dict[str, object]] = {}
    keys: dict[str, object] = {}
    panel_audit: dict[str, dict[str, object]] = {}
    kat: dict[str, object] = {'expected_blocks': kat_blocks, 'verified_blocks': None}
    work = empty_work()
    summary.update(arms=arms, keys=keys, panel_audit=panel_audit, kat=kat, work=work,
                   test_admitted=False, active_key=None, active_slot=None, active_panel=None)

    def phase(name: str) -> None:
        summary['phase'] = name

    def snapshot() -> None:
        store.write_snapshot({'counts': meter.snapshot(), 'summary': summary})

    phase('KAT')
    assert_source(store)
    snapshot()
    before_gate = meter.snapshot()
    with _track(meter, work, 'kat_blocks', 'real_blocks'):
        blocks = gate(meter)
    after_gate = meter.snapshot()
    if (type(blocks) is not int or blocks != config.KAT_BLOCK_LIMIT
            or any(_delta(before_gate, after_gate, status, 'real_blocks') != config.KAT_BLOCK_LIMIT
                   or _delta(before_gate, after_gate, status, 'forward_rows') != 0
                   or _delta(before_gate, after_gate, status, 'null_words') != 0
                   or _delta(before_gate, after_gate, status, 'optimizer_updates') != 0
                   for status in _STATUSES)):
        raise ValueError('incorrect public gate receipt')
    kat['verified_blocks'] = blocks
    snapshot()
    meter.check()

    providers: dict[str, Panels] = {}
    engines: dict[str, AuxEngine] = {}
    checkpoints: dict[str, tuple[str, str]] = {}

    def capture_audit(key: str, provider: Panels) -> None:
        recorded = deepcopy(provider.audit)
        prior = panel_audit.get(key)
        if prior is not None:
            # Already-admitted split receipts are immutable; only new splits may appear.
            for field in _AUDIT_GROWTH:
                old = cast(dict[str, object], prior[field])
                new = cast(dict[str, object], recorded[field])
                if any(new.get(split) != value for split, value in old.items()):
                    raise ValueError('panel receipt changed during run')
        panel_audit[key] = recorded

    def claim_split(key: str, provider: Panels, split: str) -> None:
        """Admit one split, fold the Meter deltas into ``work`` and audit the receipt.

        The Meter is the ground truth. Its real-block delta is attributed to the stage
        units in execution order (prefix7 first, round8 second) when that attribution
        agrees with a well-formed provider receipt, and to the reconciled stage split
        otherwise, so a failed ``run.json`` always carries ``counts`` and ``work`` that
        reconcile in the report without overflowing stage caps. A receipt that disagrees
        with the Meter is surfaced as a hard failure; its details never leak private state.
        """
        phase(split.upper() + '_PANEL')
        summary['active_panel'] = split
        assert_source(store)
        meter.check()
        snapshot()
        before = meter.snapshot()
        succeeded = False
        try:
            provider.prepare(split)
            succeeded = True
        finally:
            after = meter.snapshot()
            receipt = provider.receipts.get(split)
            rows = sizes[split]
            split_blocks = 2 * rows
            deltas: dict[str, tuple[int, int, int, int]] = {}
            for status in _STATUSES:
                real = _delta(before, after, status, 'real_blocks')
                forward = _delta(before, after, status, 'forward_rows')
                null = _delta(before, after, status, 'null_words')
                updates = _delta(before, after, status, 'optimizer_updates')
                deltas[status] = (real, forward, null, updates)
                if real < 0 or real > 2 * split_blocks:
                    raise ValueError('aux-s7 meter split over-budget')
            consistent = True
            for status in _STATUSES:
                real, forward, null, updates = deltas[status]
                raw_parts: list[object] | None = (
                    [receipt.get(f'{status}_{unit}') for unit in _RECEIPT_UNITS]
                    if type(receipt) is dict else None)
                parts = ([value for value in raw_parts if type(value) is int]
                         if raw_parts is not None and all(
                             type(value) is int and value >= 0 for value in raw_parts)
                         else None)
                p7 = min(real, split_blocks)
                r8 = real - p7
                expected_parts = [p7, r8]
                stage_ok = not succeeded or real == 2 * split_blocks
                if (parts is None or parts != expected_parts or not stage_ok
                        or forward != 0 or null != 0 or updates != 0):
                    consistent = False
                for unit, value in zip(_RECEIPT_UNITS, expected_parts, strict=True):
                    work[f'{status}_{unit}'] += value
            snapshot()
            if succeeded and not consistent:
                raise ValueError('aux-s7 meter receipt mismatch')
        capture_audit(key, provider)
        snapshot()
        meter.check()

    def fit_key(key: str) -> None:
        summary.update(active_key=key, active_slot=None, active_panel=None)
        phase('PANELS')
        provider = make_panels(key, meter)
        providers[key] = provider
        claim_split(key, provider, 'train')
        claim_split(key, provider, 'dev')

        slots = _slots(key)
        if len(slots) != len(config.ARMS):
            raise ValueError('incomplete per-key fits')
        for slot in slots:
            name = _arm(slot)
            slot_arm: dict[str, object] = {}
            arms[slot] = slot_arm
            summary.update(active_slot=slot, active_panel='train')
            phase('FIT')
            meter.check()
            work['attempted_fits'] += 1
            snapshot()
            panel = _checked(provider.train(name), sizes['train'], 'train')
            capture_audit(key, provider)
            engine = make_engine(slot, slot_arm)
            if any(engine is previous for previous in engines.values()):
                raise ValueError('arms must use distinct engines')
            engines[slot] = engine
            with _track(meter, work, 'train_presentations', 'forward_rows'):
                best = _fit_final(panel, engine, order, slot, slot_arm, summary, settings, meter,
                                  store, aux_targets=provider.train_aux_targets, phase=phase)
            if best[0] != f'model/{slot}.pt':
                raise ValueError('incorrect arm archive reference')
            checkpoints[slot] = best
            work['completed_fits'] += 1
            snapshot()

        for slot in slots:
            name = _arm(slot)
            summary.update(active_slot=slot, active_panel='dev')
            engine, arm = engines[slot], arms[slot]
            reload_best(engine, checkpoints[slot], arm, summary, settings.checkpoint_bytes,
                        meter, store, phase=phase)
            phase('DEV')
            dev = _checked(provider.panel('dev', name), sizes['dev'], 'dev')
            capture_audit(key, provider)
            with _track(meter, work, 'dev_forward_pairs', 'forward_rows'):
                logits = _predict(engine, dev, meter)
            metrics = score.measure(dev.labels, logits)
            if not score.valid_metrics(metrics, sizes['dev']):
                raise ValueError('invalid DEV metrics')
            arm['dev'] = metrics
            meter.check()
            snapshot()
        # TRAIN and DEV halves are no longer needed once every arm of this key is fitted.
        phase('RELEASE')
        provider.release('train')
        provider.release('dev')
        snapshot()

    def test_key(key: str) -> None:
        provider = providers[key]
        claim_split(key, provider, 'test')
        phase('TEST')
        panels: dict[str, Panel] = {}
        slots = _slots(key)
        for slot in slots:
            panels[_arm(slot)] = _checked(provider.panel('test', _arm(slot)), sizes['test'],
                                          'test')
        capture_audit(key, provider)
        labels = _same_labels({config.SOURCE_ROUND: panels})
        logits: dict[str, Floats] = {}
        aux_diag: dict[str, dict[str, object]] = {}
        for slot in slots:
            summary['active_slot'] = slot
            with _track(meter, work, 'test_forward_pairs', 'forward_rows'):
                logits[_arm(slot)], aux_diag[_arm(slot)] = _predict_with_aux(
                    engines[slot], panels[_arm(slot)], meter, provider)
            if not score.valid_aux_diagnostic(aux_diag[_arm(slot)], sizes['test']):
                raise ValueError('invalid TEST aux diagnostic')
        result = score.test(labels, logits)
        if not score.valid_test(result, sizes['test']):
            raise ValueError('invalid TEST metrics')
        assert_source(store)
        meter.check()
        keys[key] = {'panel_audit': panel_audit[key], 'test': result,
                     'aux_diagnostic': aux_diag}
        summary['active_slot'] = None
        provider.release('test')
        phase('KEY_COMPLETE')
        snapshot()

    for key in config.KEY_IDS:
        with meter.cumulative_budget(wall_seconds=config.KEY_WALL_SECONDS,
                                     cpu_seconds=config.KEY_CPU_SECONDS):
            fit_key(key)

    with meter.cumulative_budget(wall_seconds=config.KEY_WALL_SECONDS,
                                 cpu_seconds=config.KEY_CPU_SECONDS):
        summary.update(active_key=None, active_slot=None, active_panel=None)
        phase('TEST_READBACK')
        assert_source(store)
        refs = tuple(ref for ref, _ in checkpoints.values())
        if len(refs) != len(config.SLOTS) or set(checkpoints) != set(config.SLOTS):
            raise ValueError('incomplete global TEST gate')
        # All four read-only handles stay open until TEST scoring is complete.
        with _hold_model_reads(store, refs, meter):
            metadata = {ref: _model_metadata(store, ref) for ref in refs}
            for slot in config.SLOTS:
                arm = arms[slot]
                if (arm.get('epochs_completed') != settings.epochs
                        or arm.get('best_reloaded') is not True
                        or not score.valid_metrics(arm.get('dev'), sizes['dev'])):
                    raise ValueError('incomplete global TEST gate')
                ref, digest = checkpoints[slot]
                meter.check()
                store.read_model(ref, digest, settings.checkpoint_bytes)
            assert_source(store)
            for ref, expected in metadata.items():
                meter.check()
                if _model_metadata(store, ref) != expected:
                    raise ValueError('global weight metadata changed')
            pre_split = 2 * len(config.KEY_IDS) * (sizes['train'] + sizes['dev'])
            pre_train = len(config.SLOTS) * settings.epochs * sizes['train']
            pre_dev = len(config.SLOTS) * sizes['dev']
            _require(work, {
                'fits': len(config.SLOTS),
                'train_presentations': pre_train,
                'dev_forward_pairs': pre_dev,
                'test_forward_pairs': 0,
                'prefix7_blocks': pre_split,
                'round8_blocks': pre_split,
                'kat_blocks': blocks,
            })
            _require(meter.snapshot(), {
                'real_blocks': blocks + 2 * pre_split,
                'null_words': 0,
                'optimizer_updates': len(config.SLOTS) * config.steps_per_fit(sizes['train']),
                'forward_rows': pre_train + pre_dev,
            })
            meter.check()
            summary['test_admitted'] = True
            snapshot()
            for key in config.KEY_IDS:
                summary.update(active_key=key, active_panel=None)
                test_key(key)

    phase('ACCOUNTING')
    # The terminal receipt, rather than the admission ceilings, determines exact work.
    expected_work, expected_counts = config.accounting(kat_blocks=blocks, split_rows=sizes)
    _require(work, expected_work)
    _require(meter.snapshot(), cast(dict[str, int], dict(expected_counts)))
    assert_source(store)
    meter.check()
    summary.update(phase='COMPLETE', active_key=None, active_panel=None, active_slot=None,
                   reason='COMPLETE')
    store.finalize({'status': 'SUCCEEDED', 'counts': meter.snapshot(), 'summary': summary})


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from . import data, runtime

    summary['phase'] = 'DEVICE'
    summary['device'] = runtime.device()
    meter.check()

    summary['phase'] = 'RUNTIME'
    device_ = torch.device(config.GPU_DEVICE)
    summary['runtime'] = runtime.configure(device_)
    meter.check()
    run(meter, store, summary, kat_blocks=config.KAT_BLOCK_LIMIT, gate=data.verify_public,
        make_panels=data.production,
        make_engine=lambda slot, arm: runtime.make_engine(device_, slot, arm))
