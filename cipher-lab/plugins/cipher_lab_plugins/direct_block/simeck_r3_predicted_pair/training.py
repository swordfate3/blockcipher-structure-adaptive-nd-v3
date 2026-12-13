"""Own the forty fixed-epoch fits and the per-key TEST admission boundary."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from . import config

if TYPE_CHECKING:
    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Meter

    from ..fit import BatchPanel, Engine, Floats, Labels

    class Panel(BatchPanel, Protocol):
        @property
        def labels(self) -> Labels: ...

    class Panels(Protocol):
        @property
        def audit(self) -> dict[str, object]: ...

        def prepare(self, split: str) -> None: ...

        def panel(self, split: str, rounds: int, arm: str) -> Panel: ...

        def train(self, rounds: int, arm: str) -> Panel: ...

type Predictor = Callable[[Floats], Floats]
type Measure = Callable[[Labels, Floats], dict[str, object]]
type Score = Callable[[Labels, Mapping[int, Mapping[str, Floats]],
                       Mapping[int, Mapping[str, Floats]]], dict[str, object]]
type Validate = Callable[[object, int], bool]

_STATUSES = ('attempted', 'completed')
_ANCHOR_ARM_SET = frozenset(config.ANCHOR_ARMS)
_CONTROL_ARM_SET = frozenset(config.CONTROL_ARMS)


def empty_work() -> dict[str, int]:
    return {f'{status}_{unit}': 0 for status in _STATUSES for unit in config.work_caps()}


@contextmanager
def _track(meter: Meter, work: dict[str, int], unit: str, kind: str) -> Iterator[None]:
    before = meter.snapshot()
    try:
        yield
    finally:
        after = meter.snapshot()
        for status in _STATUSES:
            key = f'{status}_{kind}'
            work[f'{status}_{unit}'] += cast(int, after[key]) - cast(int, before[key])


def _require(actual: Mapping[str, object], expected: Mapping[str, int]) -> None:
    if any(actual[f'{status}_{kind}'] != value for status in _STATUSES
           for kind, value in expected.items()):
        raise ValueError('work count mismatch')


def slot_parts(slot: str) -> tuple[str, int, str]:
    """Split one frozen ``<key>-d<rounds>-<arm>`` slot into its recipe coordinates."""
    if type(slot) is not str or slot not in config.SLOTS:
        raise ValueError('invalid predicted-pair slot')
    key_id, endpoint, arm = slot.split('-')
    if arm in _ANCHOR_ARM_SET:
        rounds = int(endpoint[1:])
        if rounds not in config.D_ROUNDS:
            raise ValueError('invalid anchor endpoint')
    elif arm in _CONTROL_ARM_SET:
        rounds = int(endpoint[1:])
        if rounds not in config.CONTROL_D:
            raise ValueError('invalid control endpoint')
    else:
        raise ValueError('invalid predicted-pair arm')
    if not slot == f'{key_id}-d{rounds}-{arm}':
        raise ValueError('invalid predicted-pair slot')
    return key_id, rounds, arm


def key_slots(key_id: str) -> tuple[str, ...]:
    return tuple(slot for slot in config.SLOTS if slot_parts(slot)[0] == key_id)


def _checked(panel: Panel, rows: int, split: str) -> Panel:
    labels = panel.labels
    if (len(panel) != rows or labels.dtype != np.uint8
            or labels.shape not in ((rows,), (rows, 1)) or np.any(labels > 1)
            or np.count_nonzero(labels) != rows // 2):
        raise ValueError(f'invalid {split} panel labels')
    return panel


def _predict(engine: Engine, panel: Panel, meter: Meter) -> Floats:
    from ..fit import batch_indices, predict_batch

    labels = panel.labels
    logits = np.empty(labels.shape, dtype=np.float32)
    for at in batch_indices(len(panel), config.BATCH_SIZE):
        meter.check()
        inputs, batch_labels = panel.batch(at)
        if (inputs.shape != (len(at), config.INPUT_BITS) or inputs.dtype != np.float32
                or not np.array_equal(batch_labels, labels[at])):
            raise ValueError('invalid prediction batch')
        logits[at] = predict_batch(engine, inputs, batch_labels, meter)
    return logits


def _same_labels(panels: Mapping[int, Mapping[str, Panel]]) -> Labels:
    reference: Labels | None = None
    for endpoints in panels.values():
        for panel in endpoints.values():
            labels = panel.labels
            if reference is None:
                reference = labels.reshape(-1, 1)
            elif not np.array_equal(labels, reference):
                raise ValueError('TEST panels disagree on the shared labels')
    if reference is None:
        raise ValueError('missing TEST panels')
    return reference


def run(
    meter: Meter, store: RunStore, summary: dict[str, object], *,
    kat_blocks: int, gate: Callable[[Meter], int],
    make_panels: Callable[[str, Meter, Predictor], Panels],
    make_predictor: Callable[[str], Predictor],
    make_engine: Callable[[str, dict[str, object]], Engine],
    measure: Measure, score_test: Score, valid_metrics: Validate, valid_test: Validate,
) -> None:
    from ..fit import FitSettings, assert_source, fit_final, reload_best, seeded_order

    if type(kat_blocks) is not int or not 0 < kat_blocks <= config.KAT_BLOCK_LIMIT:
        raise ValueError('invalid public gate count')
    rows = config.SPLIT_ROWS
    if (set(rows) != {'train', 'dev', 'test'}
            or any(type(n) is not int or n <= 0 or n % 2 for n in rows.values())):
        raise ValueError('invalid split sizes')
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    order = seeded_order(rows['train'], config.ORDER_SEED)
    arms: dict[str, dict[str, object]] = {}
    keys: dict[str, object] = {}
    panel_audit: dict[str, object] = {}
    kat: dict[str, object] = {}
    work = empty_work()
    summary.update(arms=arms, keys=keys, panel_audit=panel_audit, kat=kat, work=work,
                   test_admitted=False)

    def phase(name: str) -> None:
        summary['phase'] = name

    def snapshot() -> None:
        store.write_snapshot({'counts': meter.snapshot(), 'summary': summary})

    # One public KAT for the whole run, before either key is admitted.
    summary.update(active_key=None, active_slot=None, active_panel=None)
    phase('KAT')
    kat.update(expected_blocks=kat_blocks, verified_blocks=None)
    assert_source(store)
    snapshot()
    with _track(meter, work, 'kat_blocks', 'real_blocks'):
        blocks = gate(meter)
    if type(blocks) is not int or blocks != kat_blocks:
        raise ValueError('incorrect public gate receipt')
    kat['verified_blocks'] = blocks
    snapshot()
    meter.check()

    engines: dict[str, Engine] = {}
    providers: dict[str, Panels] = {}

    def claim_split(key_id: str, provider: Panels, split: str) -> None:
        """Admit one split for one key and snapshot its public audit."""
        phase(split.upper() + '_PANEL')
        summary['active_panel'] = split
        assert_source(store)
        meter.check()
        snapshot()
        with (_track(meter, work, 'anchor_blocks', 'real_blocks'),
              _track(meter, work, 'predictor_rows', 'forward_rows')):
            provider.prepare(split)
        panel_audit[key_id] = deepcopy(provider.audit)
        snapshot()
        meter.check()

    def run_key(key_id: str) -> None:
        """Fit and validate one key's twenty slots; TEST stays closed here."""
        summary.update(active_key=key_id, active_slot=None, active_panel=None)
        phase('PANELS')
        predictor = make_predictor(key_id)
        provider = make_panels(key_id, meter, predictor)
        providers[key_id] = provider
        claim_split(key_id, provider, 'train')
        claim_split(key_id, provider, 'dev')

        prepared: list[tuple[str, Engine, tuple[str, str], dict[str, object], int, str]] = []
        for slot in key_slots(key_id):
            _, rounds, arm_name = slot_parts(slot)
            slot_arm: dict[str, object] = {}
            arms[slot] = slot_arm
            summary.update(active_slot=slot, active_panel='train')
            phase('FIT')
            meter.check()
            work['attempted_fits'] += 1
            snapshot()
            with _track(meter, work, 'suffix_blocks', 'real_blocks'):
                train_panel = _checked(provider.train(rounds, arm_name), rows['train'], 'train')
            engine = make_engine(slot, slot_arm)
            engines[slot] = engine
            with _track(meter, work, 'train_presentations', 'forward_rows'):
                best = fit_final(train_panel, engine, order, slot, slot_arm, summary,
                                 settings, meter, store, phase=phase)
            del train_panel
            if best[0] != f'model/{slot}.pt':
                raise ValueError('incorrect arm archive reference')
            work['completed_fits'] += 1
            prepared.append((slot, engine, best, slot_arm, rounds, arm_name))
            snapshot()

        if len(prepared) != config.fits_per_key():
            raise ValueError('incomplete per-key fits')
        if len({id(item[1]) for item in prepared}) != len(prepared):
            raise ValueError('arms must use distinct engines')

        for slot, engine, best, slot_arm, rounds, arm_name in prepared:
            summary.update(active_slot=slot, active_panel='dev')
            reload_best(engine, best, slot_arm, summary, settings.checkpoint_bytes, meter,
                        store, phase=phase)
            phase('DEV')
            with _track(meter, work, 'suffix_blocks', 'real_blocks'):
                dev_panel = _checked(provider.panel('dev', rounds, arm_name), rows['dev'], 'dev')
            with _track(meter, work, 'dev_forward_pairs', 'forward_rows'):
                logits = _predict(engine, dev_panel, meter)
            metrics = measure(dev_panel.labels, logits)
            if not valid_metrics(metrics, rows['dev']):
                raise ValueError('invalid DEV metrics')
            slot_arm['dev'] = metrics
            meter.check()
            snapshot()
        del prepared

    def test_key(key_id: str) -> None:
        """Claim TEST for one key; only called after the global readback."""
        provider = providers[key_id]
        claim_split(key_id, provider, 'test')
        phase('TEST')
        anchors: dict[int, dict[str, Floats]] = {}
        controls: dict[int, dict[str, Floats]] = {}
        reports: dict[int, dict[str, Panel]] = {}
        with _track(meter, work, 'suffix_blocks', 'real_blocks'):
            for slot in key_slots(key_id):
                _, rounds, arm_name = slot_parts(slot)
                reports.setdefault(rounds, {})[arm_name] = _checked(
                    provider.panel('test', rounds, arm_name), rows['test'], 'test')
        panel_audit[key_id] = deepcopy(provider.audit)
        labels = _same_labels(reports)
        for slot in key_slots(key_id):
            _, rounds, arm_name = slot_parts(slot)
            engine = engines[slot]
            summary['active_slot'] = slot
            with _track(meter, work, 'test_forward_pairs', 'forward_rows'):
                logits = _predict(engine, reports[rounds][arm_name], meter)
            if arm_name in _ANCHOR_ARM_SET:
                anchors.setdefault(rounds, {})[arm_name] = logits
            else:
                controls.setdefault(rounds, {})[arm_name] = logits
        scored = score_test(labels, anchors, controls)
        if not valid_test(scored, rows['test']):
            raise ValueError('invalid TEST metrics')
        assert_source(store)
        meter.check()
        keys[key_id] = {'panel_audit': panel_audit[key_id], 'test': scored}
        summary['active_slot'] = None
        phase('KEY_COMPLETE')
        snapshot()

    # Phase A: every key's fits and DEV evidence, with TEST still closed.
    for key_id in config.KEY_IDS:
        with meter.cumulative_budget(wall_seconds=config.KEY_WALL_SECONDS,
                                     cpu_seconds=config.KEY_CPU_SECONDS):
            run_key(key_id)

    # Phase B: one global TEST admission over all forty registered weight digests.
    with meter.cumulative_budget(wall_seconds=config.KEY_WALL_SECONDS,
                                 cpu_seconds=config.KEY_CPU_SECONDS):
        summary.update(active_key=None, active_slot=None, active_panel=None)
        phase('TEST_READBACK')
        assert_source(store)
        for key_id in config.KEY_IDS:
            for slot in key_slots(key_id):
                selected = cast(dict[str, str], arms[slot]['selected'])
                meter.check()
                store.read_model(selected['ref'], selected['sha256'],
                                 settings.checkpoint_bytes)
        meter.check()
        summary['test_admitted'] = True
        for key_id in config.KEY_IDS:
            summary.update(active_key=key_id, active_panel=None)
            test_key(key_id)

    phase('ACCOUNTING')
    _require(work, config.work_caps())
    caps = config.count_caps()
    _require(meter.snapshot(), {
        'real_blocks': caps['real_blocks'], 'null_words': caps['null_words'],
        'optimizer_updates': caps['optimizer_updates'],
        'forward_rows': caps['forward_rows'],
    })
    assert_source(store)
    meter.check()
    summary.update(phase='COMPLETE', active_key=None, active_panel=None, active_slot=None,
                   reason='COMPLETE')
    store.finalize({'status': 'SUCCEEDED', 'counts': meter.snapshot(), 'summary': summary})


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import os

    summary['phase'] = 'DEVICE'
    if os.environ.get('CUDA_VISIBLE_DEVICES') != config.GPU_UUID:
        raise ValueError('unexpected CUDA selector')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != config.CUBLAS_WORKSPACE_CONFIG:
        raise ValueError('unexpected cuBLAS workspace configuration')
    import torch

    from ..cube_compare.resources import device_identity

    visible = torch.cuda.device_count()
    if type(visible) is not int or visible != 1:
        raise ValueError('unexpected CUDA device count')
    identity = device_identity()
    free, _ = torch.cuda.mem_get_info(config.GPU_DEVICE)
    if type(free) is not int or free < config.GPU_FREE_BYTES:
        raise ValueError('insufficient CUDA memory')
    summary['device'] = {**identity, 'visible_count': visible, 'free_bytes': free}
    meter.check()

    from . import data, runtime, score

    summary['phase'] = 'RUNTIME'
    device_ = runtime.device()
    summary['runtime'] = runtime.configure(device_)
    meter.check()
    run(meter, store, summary, kat_blocks=config.KAT_BLOCK_LIMIT, gate=data.verify_public,
        make_panels=data.production,
        make_predictor=lambda key_id: runtime.load_predictor_for(key_id, device_),
        make_engine=lambda slot, arm: runtime.make_engine(device_, slot, arm),
        measure=score.measure, score_test=score.test,
        valid_metrics=score.valid_metrics, valid_test=score.valid_test)
