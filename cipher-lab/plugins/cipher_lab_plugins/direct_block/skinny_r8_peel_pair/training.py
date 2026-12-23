"""Fixed-epoch training and global readback gate for the four-arm peel-pair experiment."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING, cast

import numpy as np

from ..direct_boundary.training import _hold_model_reads as _hold_model_reads
from ..direct_boundary.training import _model_metadata as _model_metadata
from ..fit import fit_final
from ..simeck_r3_predicted_pair.training import _require, _same_labels, _track
from . import config, score

if TYPE_CHECKING:
    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Meter

    from ..fit import Engine, Floats
    from ..simeck_r3_predicted_pair.data import Panel, Predict
    from .data import Panels

_STATUSES = ('attempted', 'completed')
_RECEIPT_UNITS = ('prefix7_blocks', 'round8_blocks', 'predictor_rows')
_AUDIT_GROWTH = ('split_rows', 'plaintext_sha256', 'mask_sha256', 'label_sha256',
                 'unmix_low_word_exact_blocks', 'peel_exact_blocks')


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


def _predict(engine: Engine, panel: Panel, meter: Meter) -> Floats:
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


def empty_work() -> dict[str, int]:
    return {f'{status}_{unit}': 0 for status in _STATUSES for unit in config.work_caps()}


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        kat_blocks: int, gate: Callable[[Meter], int],
        make_panels: Callable[[str, Meter, Predict], Panels],
        make_predictor: Callable[[str], Predict],
        make_engine: Callable[[str, dict[str, object]], Engine]) -> None:
    from ..fit import FitSettings, assert_source, reload_best, seeded_order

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
            or any(_delta(before_gate, after_gate, status, 'real_blocks')
                   != config.KAT_BLOCK_LIMIT
                   or _delta(before_gate, after_gate, status, 'forward_rows') != 0
                   or _delta(before_gate, after_gate, status, 'null_words') != 0
                   or _delta(before_gate, after_gate, status, 'optimizer_updates') != 0
                   for status in _STATUSES)):
        raise ValueError('incorrect public gate receipt')
    kat['verified_blocks'] = blocks
    snapshot()
    meter.check()

    providers: dict[str, Panels] = {}
    engines: dict[str, Engine] = {}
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

        The Meter is the ground truth. An over-budget real-block or forward-row delta
        is a hard failure raised before ``work`` is touched, so a failed ``run.json``
        can never publish an inflated stage ledger. Otherwise the Meter delta is
        attributed to the stage units in execution order (prefix7 first, round8 second,
        predictor rows last) when that attribution agrees with a well-formed provider
        receipt, and to the reconciled stage split otherwise, so the terminal record
        always reconciles. A receipt that disagrees with the Meter is surfaced as a
        hard failure; its details never leak private state.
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
                if real < 0 or real > 2 * split_blocks or forward < 0 or forward > split_blocks:
                    raise ValueError('peel-pair meter split over-budget')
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
                expected_parts = [p7, r8, forward]
                stage_ok = not succeeded or (real == 2 * split_blocks
                                             and forward == split_blocks)
                if (parts is None or parts != expected_parts or not stage_ok
                        or null != 0 or updates != 0):
                    consistent = False
                for unit, value in zip(_RECEIPT_UNITS, expected_parts, strict=True):
                    work[f'{status}_{unit}'] += value
            snapshot()
            if succeeded and not consistent:
                raise ValueError('peel-pair meter receipt mismatch')
        capture_audit(key, provider)
        snapshot()
        meter.check()

    def fit_key(key: str) -> None:
        summary.update(active_key=key, active_slot=None, active_panel=None)
        phase('PANELS')
        provider = make_panels(key, meter, make_predictor(key))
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
                best = fit_final(panel, engine, order, slot, slot_arm, summary, settings, meter,
                                 store, phase=phase)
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
            panels[_arm(slot)] = _checked(provider.panel('test', _arm(slot)), sizes['test'], 'test')
        capture_audit(key, provider)
        labels = _same_labels({config.SOURCE_ROUND: panels})
        logits: dict[str, Floats] = {}
        for slot in slots:
            summary['active_slot'] = slot
            with _track(meter, work, 'test_forward_pairs', 'forward_rows'):
                logits[_arm(slot)] = _predict(engines[slot], panels[_arm(slot)], meter)
        result = score.test(labels, logits)
        if not score.valid_test(result, sizes['test']):
            raise ValueError('invalid TEST metrics')
        assert_source(store)
        meter.check()
        keys[key] = {'panel_audit': panel_audit[key], 'test': result}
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
        # All eight read-only handles stay open until TEST scoring is complete.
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
            # Exact global receipt before the admission bit is set: TEST may only be
            # claimed once the complete pre-TEST work and Meter totals are on record.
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
                'predictor_rows': pre_split,
                'kat_blocks': blocks,
            })
            _require(meter.snapshot(), {
                'real_blocks': blocks + 2 * pre_split,
                'null_words': 0,
                'optimizer_updates': len(config.SLOTS) * config.steps_per_fit(sizes['train']),
                'forward_rows': pre_train + pre_dev + pre_split,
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
        make_predictor=lambda key: runtime.load_predictor_for(key, device_),
        make_engine=lambda slot, arm: runtime.make_engine(device_, slot, arm))
