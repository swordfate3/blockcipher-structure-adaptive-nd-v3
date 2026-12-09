"""Fit the two screened arms and admit one shared TEST after fresh verification."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, cast

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..fit import (
    BatchPanel,
    Best,
    Engine,
    FitSettings,
    Floats,
    Indices,
    Labels,
    batch_indices,
    fit_final,
    predict_batch,
    reload_best,
    seeded_order,
)
from ..fit import (
    assert_source as assert_source,
)

type Predictor = Callable[[Floats], Floats]
type Measure = Callable[[Labels, Floats], dict[str, object]]
type ValidateMetrics = Callable[[object, int], dict[str, object] | None]
type ScoreTest = Callable[[Labels, Floats, Floats], dict[str, object]]
type ValidateTest = Callable[[object, int], dict[str, object] | None]

_WORK_UNITS = (
    'fits',
    'train_presentations',
    'dev_forward_pairs',
    'test_forward_pairs',
    'frozen_predictor_endpoints',
    'reference_r3_blocks',
    'direct_r7_blocks',
    'resumed_r7_blocks',
    'kat_blocks',
)


class _Config(Protocol):
    RUN_ID: str
    METHOD: str
    SLOTS: tuple[str, ...]
    SPLIT_ROWS: dict[str, int]
    WIDTH: int
    INPUT_BITS: int
    BATCH_SIZE: int
    KAT_BLOCKS: int
    EPOCHS: int
    ORDER_SEED: int
    CHECKPOINT_BYTES: int

    def work_caps(self) -> dict[str, int]: ...


class StudentPanel(BatchPanel, Protocol):
    @property
    def features(self) -> Floats: ...

    @property
    def labels(self) -> Labels: ...


class TrainingBatch(Protocol):
    @property
    def panels(self) -> dict[str, StudentPanel]: ...

    @property
    def audit(self) -> dict[str, object]: ...


class Panels(Protocol):
    @property
    def audit(self) -> dict[str, object]: ...

    def train(self, predict: Predictor) -> TrainingBatch: ...

    def panel(self, split: str) -> StudentPanel: ...


def _add_meter_delta(work: dict[str, int], unit: str, before: Mapping[str, object],
                     after: Mapping[str, object], kind: str) -> None:
    for status in ('attempted', 'completed'):
        delta = cast(int, after[f'{status}_{kind}']) - cast(int, before[f'{status}_{kind}'])
        if delta < 0:
            raise ValueError('negative meter delta')
        work[f'{status}_{unit}'] += delta


def _completed_delta(before: Mapping[str, object], after: Mapping[str, object],
                     kind: str) -> int:
    delta = cast(int, after[f'completed_{kind}']) - cast(int, before[f'completed_{kind}'])
    if delta < 0:
        raise ValueError('negative meter delta')
    return delta


def _expected_work(config: _Config, *, state_pairing: bool = False) -> dict[str, int]:
    rows = config.SPLIT_ROWS
    if set(rows) != {'train', 'dev', 'test'} or any(
            type(value) is not int or value <= 0 or value % 2 for value in rows.values()):
        raise ValueError('invalid student split recipe')
    caps = config.work_caps()
    if not isinstance(caps, dict) or set(caps) != set(_WORK_UNITS):
        raise ValueError('invalid work ledger recipe')
    if any(type(value) is not int or value < 0 for value in caps.values()):
        raise ValueError('invalid work ledger recipe')
    slots = tuple(config.SLOTS)
    _check_slots(slots, state_pairing=state_pairing)
    if (caps['fits'] != len(slots) or caps['kat_blocks'] != config.KAT_BLOCKS
            or caps['train_presentations'] != config.EPOCHS * len(slots) * rows['train']
            or caps['dev_forward_pairs'] != len(slots) * rows['dev']
            or caps['test_forward_pairs'] != len(slots) * rows['test']):
        raise ValueError('invalid work ledger recipe')
    if state_pairing:
        train, held_out = rows['train'], rows['dev'] + rows['test']
        if (caps['frozen_predictor_endpoints'] != train
                or caps['reference_r3_blocks'] != train + held_out
                or caps['direct_r7_blocks'] != 0
                or caps['resumed_r7_blocks'] != 2 * (len(slots) * train + held_out)):
            raise ValueError('invalid state-pair work recipe')
    elif not (caps['reference_r3_blocks'] == caps['resumed_r7_blocks']
              == caps['frozen_predictor_endpoints']):
        raise ValueError('invalid screening work recipe')
    return caps


def _check_slots(slots: tuple[str, ...], *, state_pairing: bool) -> None:
    if state_pairing:
        if slots != ('true', 'predicted'):
            raise ValueError('exactly true and predicted arms are required')
    elif slots != ('baseline', 'screened'):
        raise ValueError('exactly baseline and screened arms are required')


def _expected_counts(config: _Config, caps: Mapping[str, int]) -> dict[str, int]:
    train_rows = config.SPLIT_ROWS['train']
    updates = caps['fits'] * config.EPOCHS * (
        (train_rows + config.BATCH_SIZE - 1) // config.BATCH_SIZE)
    return {
        'real_blocks': (caps['kat_blocks'] + caps['reference_r3_blocks']
                        + caps['direct_r7_blocks'] + caps['resumed_r7_blocks']),
        'null_words': 0,
        'optimizer_updates': updates,
        'forward_rows': sum(caps[unit] for unit in (
            'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
            'frozen_predictor_endpoints')),
    }


def _checked_counts(meter: Meter, expected: Mapping[str, int]) -> dict[str, object]:
    actual = meter.snapshot()
    if any(actual[f'{status}_{kind}'] != value for kind, value in expected.items()
           for status in ('attempted', 'completed')):
        raise ValueError('PRESENT R3-R7 screen count mismatch')
    return actual


def _validate_student(panel: StudentPanel, split: str, rows: int, config: _Config) -> None:
    features = panel.features
    labels = panel.labels
    if (len(panel) != rows or type(features) is not np.ndarray
            or features.dtype != np.float32
            or features.shape != (rows, config.INPUT_BITS)
            or not np.isfinite(features).all() or features.flags.writeable
            or not np.all((features == 0) | (features == 1))):
        raise ValueError(f'invalid {split} student input panel')
    if (type(labels) is not np.ndarray or labels.dtype != np.uint8
            or labels.shape != (rows, 1) or np.any(labels > 1)
            or int(np.count_nonzero(labels[:, 0] == 1)) != rows // 2):
        raise ValueError(f'invalid {split} student labels')
    if config.INPUT_BITS != 2 * config.WIDTH:
        raise ValueError('student input must be the two 64-bit seven-round ciphertexts')


def _predict(engine: Engine, panel: StudentPanel, meter: Meter,
             config: _Config) -> Floats:
    logits = np.empty((len(panel), 1), dtype=np.float32)
    for at in batch_indices(len(panel), config.BATCH_SIZE):
        inputs, labels = panel.batch(at)
        if inputs.shape != (len(at), config.INPUT_BITS) or labels.shape != (len(at), 1):
            raise ValueError('invalid student batch shape')
        logits[at] = predict_batch(engine, inputs, labels, meter)
    logits.setflags(write=False)
    return logits


def run(
    meter: Meter, store: RunStore, summary: dict[str, object], *, config: _Config,
    work: dict[str, int], gate: Callable[[Meter], None],
    make_panels: Callable[[Meter, dict[str, int]], Panels],
    make_engine: Callable[[str, dict[str, object]], Engine],
    load_predictor: Callable[[], Predictor],
    measure: Measure, score_test: ScoreTest, validate_metrics: ValidateMetrics,
    validate_test: ValidateTest, screening_error: type[BaseException] | None = None,
    state_pairing: bool = False,
) -> None:
    """Own every fit, restore, DEV and deferred TEST transition in frozen order."""
    slots = tuple(config.SLOTS)
    _check_slots(slots, state_pairing=state_pairing)
    first, second = slots
    audit_key = 'state_pairing' if state_pairing else 'screening'
    train_phase = 'STATE_PAIRING' if state_pairing else 'SCREEN'
    if set(work) != {f'{status}_{unit}' for status in ('attempted', 'completed')
                     for unit in _WORK_UNITS}:
        raise ValueError('invalid work ledger')
    caps = _expected_work(config, state_pairing=state_pairing)
    expected_counts = _expected_counts(config, caps)
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    arms: dict[str, dict[str, object]] = {}
    prepared: dict[str, tuple[Engine, Best]] = {}
    summary.update(
        method=config.METHOD, run_id=config.RUN_ID, phase='ADMISSION', retry_count=0,
        dev_selections=0, active_slot=None, active_panel=None, arms=arms,
        public_kat='NOT_STARTED', test_admitted=False, work=work,
    )

    def phase(name: str) -> None:
        summary['phase'] = name

    def snapshot() -> None:
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        assert_source(store)
        meter.check()
        snapshot()
        meter.check()

    def audited_call[T](call: Callable[[], T], *, failure_key: str = audit_key) -> T:
        try:
            return call()
        except BaseException as error:
            if screening_error is not None and isinstance(error, screening_error):
                audit = getattr(error, 'audit', None)
                if isinstance(audit, dict):
                    summary[failure_key] = audit
                store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})
            raise

    def fit_slot(slot: str, panel: StudentPanel, order: Callable[[int], Indices]) -> None:
        arm: dict[str, object] = {
            'slot': slot, 'input_bits': config.INPUT_BITS, 'epochs_completed': 0,
            'fit_attempted': False, 'fit_completed': False, 'best_reloaded': False,
        }
        arms[slot] = arm
        summary['active_slot'] = slot
        mark('MODEL')
        engine = make_engine(slot, arm)
        if any(engine is existing for existing, _ in prepared.values()):
            raise ValueError('student engines must be independent')
        arm['fit_attempted'] = True
        mark('FIT')
        work['attempted_fits'] += 1
        before = meter.snapshot()
        try:
            best = fit_final(panel, engine, order, slot, arm, summary, settings, meter,
                             store, phase=phase)
        finally:
            _add_meter_delta(work, 'train_presentations', before, meter.snapshot(),
                             'forward_rows')
        after = meter.snapshot()
        forward = _completed_delta(before, after, 'forward_rows')
        updates = _completed_delta(before, after, 'optimizer_updates')
        expected_updates = config.EPOCHS * (
            (len(panel) + config.BATCH_SIZE - 1) // config.BATCH_SIZE)
        if (best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != config.EPOCHS
                or forward != config.EPOCHS * len(panel)
                or updates != expected_updates):
            raise ValueError('incomplete final fit')
        prepared[slot] = engine, best
        arm['fit_completed'] = True
        arm['meter'] = {
            'attempted_forward_rows': cast(int, after['attempted_forward_rows'])
            - cast(int, before['attempted_forward_rows']),
            'completed_forward_rows': forward,
            'attempted_optimizer_updates': cast(int, after['attempted_optimizer_updates'])
            - cast(int, before['attempted_optimizer_updates']),
            'completed_optimizer_updates': updates,
        }
        work['completed_fits'] += 1
        mark('FIT_COMPLETE')

    def reload_slot(slot: str) -> None:
        summary['active_slot'] = slot
        mark('BEST_RELOAD')
        reload_best(prepared[slot][0], prepared[slot][1], arms[slot], summary,
                    config.CHECKPOINT_BYTES, meter, store, phase=phase)
        mark('BEST_RELOADED')

    def verify_models() -> None:
        if set(prepared) != set(slots):
            raise ValueError('both arm checkpoints are required before verification')
        for slot in slots:
            engine, best = prepared[slot]
            del engine
            meter.check()
            store.read_model(best[0], best[1], config.CHECKPOINT_BYTES)
            meter.check()
        assert_source(store)
        meter.check()

    mark('KAT')
    before = meter.snapshot()
    try:
        gate(meter)
    except BaseException:
        _add_meter_delta(work, 'kat_blocks', before, meter.snapshot(), 'real_blocks')
        raise
    _add_meter_delta(work, 'kat_blocks', before, meter.snapshot(), 'real_blocks')
    actual = (cast(int, meter.snapshot()['attempted_real_blocks'])
              - cast(int, before['attempted_real_blocks']))
    completed = (cast(int, meter.snapshot()['completed_real_blocks'])
                 - cast(int, before['completed_real_blocks']))
    if (actual, completed) != (config.KAT_BLOCKS, config.KAT_BLOCKS):
        raise ValueError('public KAT block count mismatch')
    summary['public_kat'] = 'PASSED'

    mark('SOURCES')
    predictor = load_predictor()
    if not callable(predictor):
        raise ValueError('load_predictor must return a callable')
    mark('PANELS')
    panels = audited_call(lambda: make_panels(meter, work))
    panel_audit = getattr(panels, 'audit', None)
    if not isinstance(panel_audit, dict):
        raise ValueError('panel audit must be a public mapping')
    summary['panel_audit'] = panel_audit

    mark(train_phase)
    batch = audited_call(lambda: panels.train(predictor))
    train_audit = getattr(batch, 'audit', None)
    if not isinstance(train_audit, dict):
        raise ValueError(f'{audit_key} audit must be a public mapping')
    summary[audit_key] = train_audit
    if state_pairing:
        snapshot()
    raw_panels = getattr(batch, 'panels', None)
    if not isinstance(raw_panels, dict):
        raise ValueError('training batch must expose arm panels')
    train_panels = cast(dict[str, StudentPanel], raw_panels)
    if set(train_panels) != set(slots):
        raise ValueError('training panels must cover both arms')
    train_rows = config.SPLIT_ROWS['train']
    for slot in slots:
        _validate_student(train_panels[slot], 'train', train_rows, config)
    if not np.array_equal(train_panels[first].labels, train_panels[second].labels):
        raise ValueError('training arms must share the original pair labels')
    mark('TRAIN_PANELS')

    order = seeded_order(train_rows, config.ORDER_SEED)
    for slot in slots:
        fit_slot(slot, train_panels[slot], order)
    for slot in slots:
        reload_slot(slot)
    if (set(prepared) != set(slots)
            or not all(arms[slot]['best_reloaded'] is True for slot in slots)):
        raise ValueError('both final weights must strictly restore before DEV')
    del batch, raw_panels, train_panels

    def load_panel(split: str) -> StudentPanel:
        summary.update(active_slot=None, active_panel=split)
        mark(f'{split.upper()}_PANEL')
        failure_key = 'state_pairing_failure' if state_pairing else audit_key
        panel = audited_call(lambda: panels.panel(split), failure_key=failure_key)
        _validate_student(panel, split, config.SPLIT_ROWS[split], config)
        return panel

    dev_panel = load_panel('dev')
    dev_rows = config.SPLIT_ROWS['dev']
    for slot in slots:
        summary['active_slot'] = slot
        mark(f'DEV_{slot}_FORWARD')
        before = meter.snapshot()
        try:
            dev_logits = _predict(prepared[slot][0], dev_panel, meter, config)
        finally:
            _add_meter_delta(work, 'dev_forward_pairs', before, meter.snapshot(),
                             'forward_rows')
        forward = _completed_delta(before, meter.snapshot(), 'forward_rows')
        if forward != dev_rows:
            raise ValueError('incomplete DEV forward')
        mark(f'DEV_{slot}_SCORE')
        dev_metrics = validate_metrics(measure(dev_panel.labels, dev_logits), dev_rows)
        if dev_metrics is None:
            raise ValueError('invalid DEV aggregate')
        arms[slot]['dev'] = dev_metrics
        mark(f'DEV_{slot}_SCORED')
    del dev_logits, dev_panel

    if not all(isinstance(arms[slot].get('dev'), dict) for slot in slots):
        raise ValueError('both DEV diagnostics must be saved before TEST')
    mark('PRE_TEST_VERIFY')
    verify_models()
    summary['test_admitted'] = True
    mark('TEST_ADMITTED')

    test_panel = load_panel('test')
    test_rows = config.SPLIT_ROWS['test']
    test_logits: dict[str, Floats] = {}
    for slot in slots:
        summary['active_slot'] = slot
        mark(f'TEST_{slot}_FORWARD')
        before = meter.snapshot()
        try:
            test_logits[slot] = _predict(prepared[slot][0], test_panel, meter, config)
        finally:
            _add_meter_delta(work, 'test_forward_pairs', before, meter.snapshot(),
                             'forward_rows')
        forward = _completed_delta(before, meter.snapshot(), 'forward_rows')
        if forward != test_rows:
            raise ValueError('incomplete TEST forward')
    def verify_work() -> dict[str, object]:
        counts = _checked_counts(meter, expected_counts)
        if work != {f'{status}_{unit}': cap for status in ('attempted', 'completed')
                    for unit, cap in caps.items()}:
            raise ValueError('incomplete experiment counts')
        return counts

    summary['active_slot'] = None
    summary['active_panel'] = None
    if state_pairing:
        mark('PRE_TEST_SCORE_VERIFY')
        verify_models()
        verify_work()
    mark('TEST_SCORE')
    result = score_test(test_panel.labels, test_logits[first], test_logits[second])
    validated_test = validate_test(result, test_rows)
    if validated_test is None:
        raise ValueError('incomplete TEST score')

    phase('FINALIZE')
    meter.check()
    assert_source(store)
    meter.check()
    counts = verify_work()
    snapshot()
    verify_models()
    terminal = {**summary, 'phase': 'COMPLETE',
                'test': validated_test if state_pairing else result, 'work': dict(work)}
    store.finalize({'status': 'SUCCEEDED', 'summary': terminal, 'counts': counts})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object], *,
               work: dict[str, int]) -> None:
    """Assemble the frozen providers lazily so the CLI remains stdlib-checkable."""
    from importlib import import_module
    from typing import Any

    package = __package__
    if not package:
        raise ValueError('training module must be imported as a package member')
    config = cast(_Config, import_module(f'{package}.config'))
    data = cast(Any, import_module(f'{package}.data'))
    runtime = cast(Any, import_module(f'{package}.runtime'))
    scoring = cast(Any, import_module(f'{package}.score'))
    device = runtime.device()
    configure = getattr(runtime, 'configure', None)
    if callable(configure):
        summary['runtime'] = configure(device)
    run(
        meter, store, summary, config=config, work=work, gate=data.gate,
        make_panels=data.production,
        make_engine=lambda slot, arm: runtime.make_engine(device, slot, arm),
        load_predictor=lambda: runtime.load_predictor(device),
        measure=scoring.measure, score_test=scoring.test,
        validate_metrics=scoring.valid_metrics, validate_test=scoring.valid_test,
        screening_error=getattr(data, 'ScreeningError', None),
    )
