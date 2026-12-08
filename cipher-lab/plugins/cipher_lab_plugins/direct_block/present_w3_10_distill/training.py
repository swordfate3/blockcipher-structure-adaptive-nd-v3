"""Fit the two distilled arms and admit one shared TEST after fresh verification."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from hashlib import sha256
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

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
    SoftTraining,
    assert_source,
    batch_indices,
    fit_final,
    predict_batch,
    reload_best,
    seeded_order,
)
from . import score as scoring
from .teacher import validate_endpoint_logits, validate_score_logits

Bits = NDArray[np.uint8]
type Predictor = Callable[[Floats], Floats]
type Scorer = Callable[[Floats], Floats]
type StudentPanelFactory = Callable[['PairRows'], 'StudentPanel']
type PrepareTrain = Callable[['PairRows', Predictor, Scorer, Meter], 'TrainTargets']
type Measure = Callable[[Labels, Floats], dict[str, object]]
type ScoreTest = Callable[[Labels, Floats, Floats], dict[str, object]]

_WORK_UNITS = (
    'fits',
    'train_presentations',
    'dev_forward_pairs',
    'test_forward_pairs',
    'frozen_predictor_endpoints',
    'frozen_score_pairs',
    'label_blocks',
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
    INIT_SEED: int
    ORDER_SEED: int
    CHECKPOINT_BYTES: int

    def work_caps(self) -> dict[str, int]: ...

    def source_binding(self) -> dict[str, object]: ...


class PairRows(Protocol):
    def __len__(self) -> int: ...

    @property
    def points(self) -> NDArray[np.uint64]: ...

    @property
    def labels(self) -> Labels: ...

    @property
    def cipher10(self) -> Bits: ...

    @property
    def endpoints_sha256(self) -> str: ...


class Panels(Protocol):
    @property
    def audit(self) -> dict[str, object]: ...

    def panel(self, split: str) -> PairRows: ...


class StudentPanel(BatchPanel, Protocol):
    @property
    def features(self) -> Floats: ...

    @property
    def labels(self) -> Labels: ...


class TrainTargets(Protocol):
    @property
    def endpoints_sha256(self) -> str: ...

    @property
    def targets(self) -> Floats: ...


def _digest(value: object) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(character not in '0123456789abcdef' for character in value)):
        raise ValueError('invalid ordered endpoint digest')
    return value


def _array_digest(value: NDArray[np.generic]) -> str:
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _validate_pair(pairs: PairRows, split: str, config: _Config) -> None:
    rows = config.SPLIT_ROWS[split]
    points = pairs.points
    labels = pairs.labels
    cipher = pairs.cipher10
    if (type(points) is not np.ndarray or points.dtype != np.uint64
            or points.shape != (rows, 2) or np.unique(points).size != points.size):
        raise ValueError(f'invalid {split} endpoint pairs')
    expected = sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()
    if (type(labels) is not np.ndarray or labels.dtype != np.uint8
            or labels.shape != (rows, 1) or np.any(labels > 1)
            or int(np.count_nonzero(labels[:, 0] == 1)) != rows // 2):
        raise ValueError(f'invalid {split} pair labels')
    if (type(cipher) is not np.ndarray or cipher.dtype != np.uint8
            or cipher.shape != (rows, config.INPUT_BITS) or np.any(cipher > 1)):
        raise ValueError(f'invalid {split} ciphertext panel')
    if _digest(pairs.endpoints_sha256) != expected:
        raise ValueError(f'invalid {split} endpoint identity')


def _validate_student(panel: StudentPanel, pairs: PairRows, split: str,
                      config: _Config) -> None:
    rows = len(pairs)
    features = panel.features
    labels = panel.labels
    if (len(panel) != rows or type(features) is not np.ndarray
            or features.dtype != np.float32
            or features.shape != (rows, config.INPUT_BITS)
            or not np.isfinite(features).all() or features.flags.writeable
            or not np.all((features == 0) | (features == 1))):
        raise ValueError(f'invalid {split} student input panel')
    if (type(labels) is not np.ndarray or labels.dtype != np.uint8
            or labels.shape != (rows, 1) or not np.array_equal(labels, pairs.labels)):
        raise ValueError(f'invalid {split} student hard labels')
    cipher = pairs.cipher10.astype(np.float32)
    if not np.array_equal(features, cipher):
        raise ValueError(f'{split} student input must be only the shared ciphertext')
    if config.INPUT_BITS != 2 * config.WIDTH:
        raise ValueError('student input must be the two 64-bit ten-round ciphertexts')


def _validate_targets(prepared: TrainTargets, pairs: PairRows) -> Floats:
    targets = prepared.targets
    rows = len(pairs)
    if (_digest(prepared.endpoints_sha256) != pairs.endpoints_sha256
            or type(targets) is not np.ndarray or targets.dtype != np.float32
            or targets.shape != (rows, 1) or not np.isfinite(targets).all()
            or np.any(targets < 0) or np.any(targets > 1) or targets.flags.writeable):
        raise ValueError('teacher targets must be a read-only FP32 [N,1] TRAIN target')
    return targets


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


def _expected_counts(config: _Config) -> dict[str, int]:
    caps = config.work_caps()
    if set(caps) != set(_WORK_UNITS):
        raise ValueError('invalid work ledger recipe')
    forwards = sum(caps[unit] for unit in (
        'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
        'frozen_predictor_endpoints', 'frozen_score_pairs'))
    updates = caps['fits'] * config.EPOCHS * (
        (config.SPLIT_ROWS['train'] + config.BATCH_SIZE - 1) // config.BATCH_SIZE)
    return {'real_blocks': caps['label_blocks'], 'null_words': 0,
            'optimizer_updates': updates, 'forward_rows': forwards}


def _checked_counts(meter: Meter, expected: Mapping[str, int]) -> dict[str, object]:
    actual = meter.snapshot()
    if any(actual[f'{status}_{kind}'] != value for kind, value in expected.items()
           for status in ('attempted', 'completed')):
        raise ValueError('PRESENT W(3,10) distill count mismatch')
    return actual


def _add_meter_delta(work: dict[str, int], unit: str, before: Mapping[str, object],
                     after: Mapping[str, object], kind: str) -> None:
    for status in ('attempted', 'completed'):
        delta = cast(int, after[f'{status}_{kind}']) - cast(int, before[f'{status}_{kind}'])
        if delta < 0:
            raise ValueError('negative meter delta')
        work[f'{status}_{unit}'] += delta


def _work_delta(before: Mapping[str, object], after: Mapping[str, object],
                kind: str) -> tuple[int, int]:
    attempted = (cast(int, after[f'attempted_{kind}'])
                 - cast(int, before[f'attempted_{kind}']))
    completed = (cast(int, after[f'completed_{kind}'])
                 - cast(int, before[f'completed_{kind}']))
    if attempted < 0 or completed < 0 or completed > attempted:
        raise ValueError('invalid meter delta')
    return attempted, completed


def _source_binding(config: _Config) -> dict[str, object]:
    value = config.source_binding()
    if not isinstance(value, dict):
        raise ValueError('source binding must be a public mapping')
    return dict(value)


def run(
    meter: Meter, store: RunStore, summary: dict[str, object], *, config: _Config,
    work: dict[str, int], gate: Callable[[Meter], None],
    load_sources: Callable[[], tuple[Predictor, Scorer]],
    make_panels: Callable[[Meter], Panels],
    student_panel: StudentPanelFactory, prepare_train: PrepareTrain,
    make_engine: Callable[[str, dict[str, object]], Engine], measure: Measure,
    score_test: ScoreTest,
) -> None:
    """Own every fit, restore, DEV and deferred TEST transition in frozen order."""
    slots = tuple(config.SLOTS)
    if slots != ('baseline', 'distilled'):
        raise ValueError('exactly baseline and distilled arms are required')
    if set(work) != {f'{status}_{unit}' for status in ('attempted', 'completed')
                     for unit in _WORK_UNITS}:
        raise ValueError('invalid work ledger')
    counts_expected = _expected_counts(config)
    caps = config.work_caps()
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    arms: dict[str, dict[str, object]] = {}
    panel_digests: dict[str, dict[str, object]] = {}
    prepared: dict[str, tuple[Engine, Best]] = {}
    summary.update(
        method=config.METHOD, run_id=config.RUN_ID, phase='ADMISSION', retry_count=0,
        dev_selections=0, active_slot=None, active_panel=None, arms=arms,
        panel_digests=panel_digests, public_kat='NOT_STARTED', test_admitted=False,
        work=work,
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

    def record_panel(split: str, pairs: PairRows, panel: StudentPanel) -> None:
        panel_digests[split] = {
            'endpoints_sha256': _digest(pairs.endpoints_sha256),
            'labels_sha256': _array_digest(pairs.labels),
            'cipher10_sha256': _array_digest(pairs.cipher10),
            'features_sha256': _array_digest(panel.features),
        }

    def load_panel(split: str) -> PairRows:
        summary.update(active_slot=None, active_panel=split)
        mark(f'{split.upper()}_LABELS')
        before = meter.snapshot()
        pairs: PairRows | None = None
        try:
            pairs = panels.panel(split)
        finally:
            _add_meter_delta(work, 'label_blocks', before, meter.snapshot(), 'real_blocks')
        assert pairs is not None
        expected = 2 * config.SPLIT_ROWS[split]
        actual = (cast(int, meter.snapshot()['attempted_real_blocks'])
                  - cast(int, before['attempted_real_blocks']))
        completed = (cast(int, meter.snapshot()['completed_real_blocks'])
                     - cast(int, before['completed_real_blocks']))
        if (actual, completed) != (expected, expected):
            raise ValueError(f'{split} label block count mismatch')
        _validate_pair(pairs, split, config)
        return pairs

    def load_student(split: str, pairs: PairRows) -> StudentPanel:
        summary.update(active_slot=None, active_panel=split)
        mark(f'{split.upper()}_STUDENT')
        panel = student_panel(pairs)
        _validate_student(panel, pairs, split, config)
        record_panel(split, pairs, panel)
        return panel

    def fit_slot(slot: str, train: StudentPanel, order: Callable[[int], Indices],
                 targets: TrainTargets | None) -> None:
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
            if slot == 'distilled':
                if targets is None:
                    raise ValueError('distilled fit requires TRAIN teacher targets')
                target_values = targets.targets
                hard_labels = train.labels

                def bound_targets(indices: Indices, hard_y: Labels) -> Floats:
                    at = np.asarray(indices)
                    if (at.ndim != 1 or at.dtype != np.intp or len(at) != len(hard_y)
                            or not 0 <= int(at.min()) <= int(at.max()) < len(train)
                            or not np.array_equal(hard_y, hard_labels[at])):
                        raise ValueError('teacher targets must bind the same TRAIN rows')
                    return np.array(target_values[at], dtype=np.float32, order='C', copy=True)

                forward_soft = getattr(engine, 'train_forward_soft', None)
                if not callable(forward_soft):
                    raise ValueError('distilled fit requires a soft training forward')
                soft = SoftTraining(
                    targets=bound_targets,
                    train_forward=cast(Callable[[Floats], Callable[[Floats], float]],
                                       forward_soft),
                )
                best = fit_final(train, engine, order, slot, arm, summary, settings, meter,
                                 store, phase=phase, soft_training=soft)
                del soft, bound_targets, target_values, hard_labels
            else:
                best = fit_final(train, engine, order, slot, arm, summary, settings, meter,
                                 store, phase=phase)
        finally:
            _add_meter_delta(work, 'train_presentations', before, meter.snapshot(),
                             'forward_rows')
        after = meter.snapshot()
        forward = (cast(int, after['completed_forward_rows'])
                   - cast(int, before['completed_forward_rows']))
        updates = (cast(int, after['completed_optimizer_updates'])
                   - cast(int, before['completed_optimizer_updates']))
        expected_updates = config.EPOCHS * (
            (config.SPLIT_ROWS['train'] + config.BATCH_SIZE - 1) // config.BATCH_SIZE)
        if (best[0] != f'model/{slot}.pt'
                or arm['epochs_completed'] != config.EPOCHS
                or forward != config.EPOCHS * len(train)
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
        _add_meter_delta(work, 'label_blocks', before, meter.snapshot(), 'real_blocks')
        raise
    _add_meter_delta(work, 'label_blocks', before, meter.snapshot(), 'real_blocks')
    actual = (cast(int, meter.snapshot()['attempted_real_blocks'])
              - cast(int, before['attempted_real_blocks']))
    completed = (cast(int, meter.snapshot()['completed_real_blocks'])
                 - cast(int, before['completed_real_blocks']))
    if (actual, completed) != (config.KAT_BLOCKS, config.KAT_BLOCKS):
        raise ValueError('public KAT block count mismatch')
    summary['public_kat'] = 'PASSED'
    mark('SOURCES')
    loaded = load_sources()
    if (not isinstance(loaded, tuple) or len(loaded) != 2
            or not callable(loaded[0]) or not callable(loaded[1])):
        raise ValueError('load_sources must return predictor and score3 callables')
    source_predict, source_score = loaded
    teacher_sources = {'predict': source_predict, 'score': source_score}
    summary['sources'] = {**_source_binding(config), 'gate': 'PASSED'}
    mark('PANELS')
    panels = make_panels(meter)
    if not isinstance(getattr(panels, 'audit', None), dict):
        raise ValueError('panel audit must be a public mapping')
    summary['panel_audit'] = panels.audit

    # TRAIN is acquired only after both frozen sources are bound.
    train_pairs = load_panel('train')
    train_panel = load_student('train', train_pairs)
    summary.update(active_slot=None, active_panel='train')
    mark('TRAIN_TEACHER')
    rows = config.SPLIT_ROWS['train']
    endpoints = scores = 0

    def tracked_predict(inputs: Floats) -> Floats:
        nonlocal endpoints
        amount = len(inputs)
        work['attempted_frozen_predictor_endpoints'] += amount
        result = teacher_sources['predict'](inputs)
        validate_endpoint_logits(result, amount, config.WIDTH)
        work['completed_frozen_predictor_endpoints'] += amount
        endpoints += amount
        return result

    def tracked_score(inputs: Floats) -> Floats:
        nonlocal scores
        amount = len(inputs)
        work['attempted_frozen_score_pairs'] += amount
        result = teacher_sources['score'](inputs)
        validate_score_logits(result, amount)
        work['completed_frozen_score_pairs'] += amount
        scores += amount
        return result

    before = meter.snapshot()
    prepared_targets = prepare_train(train_pairs, tracked_predict, tracked_score, meter)
    after = meter.snapshot()
    forward_attempted, forward_completed = _work_delta(before, after, 'forward_rows')
    if ((endpoints, scores, forward_attempted, forward_completed)
            != (2 * rows, rows, 3 * rows, 3 * rows)):
        raise ValueError('TRAIN teacher forward count mismatch')
    targets = _validate_targets(prepared_targets, train_pairs)
    panel_digests['train'].update(
        teacher_endpoints_sha256=_digest(prepared_targets.endpoints_sha256),
        teacher_targets_sha256=_array_digest(targets),
    )
    mark('TRAIN_TARGETS')

    order = seeded_order(rows, config.ORDER_SEED)
    for slot in slots:
        fit_slot(slot, train_panel, order, prepared_targets if slot == 'distilled' else None)
    for slot in slots:
        reload_slot(slot)
    if (set(prepared) != set(slots)
            or not all(arms[slot]['best_reloaded'] is True for slot in slots)):
        raise ValueError('both final weights must strictly restore before DEV')

    # Teacher values and provider references end here; DEV/TEST never see them.
    teacher_sources.clear()
    del targets, prepared_targets, source_predict, source_score, train_panel, train_pairs
    del tracked_predict, tracked_score

    # Exactly one diagnostic DEV forward per arm after both restores.
    dev_pairs = load_panel('dev')
    dev_panel = load_student('dev', dev_pairs)
    for slot in slots:
        summary['active_slot'] = slot
        mark(f'DEV_{slot}_FORWARD')
        before = meter.snapshot()
        try:
            dev_logits = _predict(prepared[slot][0], dev_panel, meter, config)
        finally:
            _add_meter_delta(work, 'dev_forward_pairs', before, meter.snapshot(),
                             'forward_rows')
        forward = (cast(int, meter.snapshot()['completed_forward_rows'])
                   - cast(int, before['completed_forward_rows']))
        if forward != config.SPLIT_ROWS['dev']:
            raise ValueError('incomplete DEV forward')
        mark(f'DEV_{slot}_SCORE')
        dev_metrics = scoring.valid_metrics(
            measure(dev_panel.labels, dev_logits), config.SPLIT_ROWS['dev'])
        if dev_metrics is None:
            raise ValueError('invalid DEV aggregate')
        arms[slot]['dev'] = dev_metrics
        mark(f'DEV_{slot}_SCORED')
    del dev_logits, dev_panel, dev_pairs

    # Fresh on-disk weight and source verification gates the shared TEST acquisition.
    if not all(isinstance(arms[slot].get('dev'), dict) for slot in slots):
        raise ValueError('both DEV diagnostics must be saved before TEST')
    mark('PRE_TEST_VERIFY')
    verify_models()
    summary['test_admitted'] = True
    mark('TEST_ADMITTED')

    test_pairs = load_panel('test')
    test_panel = load_student('test', test_pairs)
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
        forward = (cast(int, meter.snapshot()['completed_forward_rows'])
                   - cast(int, before['completed_forward_rows']))
        if forward != config.SPLIT_ROWS['test']:
            raise ValueError('incomplete TEST forward')
    summary['active_slot'] = None
    summary['active_panel'] = None
    mark('TEST_SCORE')
    result = score_test(test_pairs.labels, test_logits['baseline'],
                        test_logits['distilled'])
    if scoring.valid_test(result, config.SPLIT_ROWS['test']) is None:
        raise ValueError('incomplete TEST score')

    phase('FINALIZE')
    meter.check()
    assert_source(store)
    meter.check()
    counts = _checked_counts(meter, counts_expected)
    if work != {f'{status}_{unit}': cap for status in ('attempted', 'completed')
                for unit, cap in caps.items()}:
        raise ValueError('incomplete experiment counts')
    snapshot()
    verify_models()
    terminal = {**summary, 'phase': 'COMPLETE', 'test': result, 'work': dict(work)}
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
    teacher = cast(Any, import_module(f'{package}.teacher'))
    runtime = cast(Any, import_module(f'{package}.runtime'))
    device = runtime.device()
    configure = getattr(runtime, 'configure', None)
    if callable(configure):
        summary['runtime'] = configure(device)
    run(
        meter, store, summary, config=config, work=work, gate=data.gate,
        load_sources=lambda: runtime.load_sources(device), make_panels=data.production,
        student_panel=data.student_panel,
        prepare_train=cast(PrepareTrain, teacher.prepare_train),
        make_engine=lambda slot, arm: runtime.make_engine(device, slot, arm),
        measure=scoring.measure, score_test=scoring.test,
    )
