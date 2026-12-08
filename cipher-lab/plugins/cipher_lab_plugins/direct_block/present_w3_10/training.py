"""Fit the source score and three downstream arms, then admit one shared TEST."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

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
from . import config

Bits = NDArray[np.uint8] | NDArray[np.float32]
type Predictor = Callable[[Floats], Floats]
type ScoreTest = Callable[[Labels, Mapping[str, Floats], Floats, Bits, Floats, Floats],
                          dict[str, object]]


class PairRows(Protocol):
    @property
    def points(self) -> NDArray[np.uint64]: ...
    @property
    def labels(self) -> Labels: ...
    @property
    def diff10(self) -> Bits | None: ...
    @property
    def diff3_true(self) -> Bits | None: ...
    @property
    def endpoints_sha256(self) -> str: ...


class Panels(Protocol):
    @property
    def audit(self) -> dict[str, object]: ...
    def panel(self, split: str) -> PairRows: ...


class Panel(BatchPanel, Protocol):
    @property
    def features(self) -> Floats: ...
    @property
    def labels(self) -> Labels: ...


class Scored(Protocol):
    @property
    def endpoints_sha256(self) -> str: ...
    @property
    def logits(self) -> Floats: ...


@dataclass(frozen=True, slots=True, init=False, repr=False)
class _RowsPanel:
    """Read-only score3 panel; unlike downstream Panel it is not width 65."""

    _features: bytes
    _labels: bytes
    _width: int

    def __init__(self, features: Floats, labels: Labels) -> None:
        if (type(features) is not np.ndarray or features.dtype != np.float32
                or features.ndim != 2 or not len(features)
                or not np.isfinite(features).all()):
            raise ValueError('invalid score3 feature panel')
        if (type(labels) is not np.ndarray or labels.dtype != np.uint8
                or labels.shape != (len(features), 1) or np.any(labels > 1)):
            raise ValueError('invalid score3 label panel')
        object.__setattr__(self, '_features', features.tobytes(order='C'))
        object.__setattr__(self, '_labels', labels.tobytes(order='C'))
        object.__setattr__(self, '_width', features.shape[1])

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def features(self) -> Floats:
        return np.frombuffer(self._features, dtype=np.float32).reshape(-1, self._width)

    @property
    def labels(self) -> Labels:
        return np.frombuffer(self._labels, dtype=np.uint8).reshape(-1, 1)

    def batch(self, indices: NDArray[np.intp]) -> tuple[Floats, Labels]:
        return self.features[indices], self.labels[indices]


def _digest(value: object) -> str:
    if not isinstance(value, str) or len(value) != 64 or not all(
            character in '0123456789abcdef' for character in value):
        raise ValueError('invalid ordered endpoint digest')
    return value


def _array_digest(value: NDArray[np.generic]) -> str:
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _bits(value: object, shape: tuple[int, int], name: str) -> Bits:
    if (type(value) is not np.ndarray or value.shape != shape
            or value.dtype not in (np.dtype(np.uint8), np.dtype(np.float32))
            or not np.all((value == 0) | (value == 1))):
        raise ValueError(f'{name} must be a binary uint8/FP32 panel {shape}')
    return cast(Bits, value)


def _validate_pair(pairs: PairRows, split: str) -> None:
    rows = config.SPLIT_ROWS[split]
    if (type(pairs.points) is not np.ndarray or pairs.points.dtype != np.uint64
            or pairs.points.shape != (rows, 2)
            or pairs.labels.dtype != np.uint8 or pairs.labels.shape != (rows, 1)
            or np.any(pairs.labels > 1)
            or int(np.count_nonzero(pairs.labels[:, 0] == 1)) != rows // 2):
        raise ValueError(f'invalid {split} pair rows')
    _digest(pairs.endpoints_sha256)
    if split == 'source_train':
        return
    _bits(pairs.diff10, (rows, config.WIDTH), f'{split} diff10')
    if split == 'test':
        _bits(pairs.diff3_true, (rows, config.WINDOW_BITS), 'TEST diff3')


def _validate_downstream(panels: Mapping[str, Panel], rows: int,
                         expected_labels: Labels) -> None:
    if set(panels) != set(config.DOWNSTREAM_SLOTS):
        raise ValueError('downstream must contain exactly the three frozen slots')
    for name in config.DOWNSTREAM_SLOTS:
        panel = panels[name]
        features = panel.features
        if (len(panel) != rows or features.shape != (rows, config.WIDTH + 1)
                or features.dtype != np.float32 or not np.isfinite(features).all()
                or features.flags.writeable
                or not np.array_equal(panel.labels, expected_labels)):
            raise ValueError(f'invalid {name} downstream panel')
        if name == 'diff10' and np.any(features[:, config.WIDTH] != 0):
            raise ValueError('diff10 score column must be zero')
        if name == 'score3-only' and np.any(features[:, :config.WIDTH] != 0):
            raise ValueError('score3-only differential columns must be zero')


def _predict(engine: Engine, panel: Panel, meter: Meter) -> Floats:
    logits = np.empty((len(panel), 1), dtype=np.float32)
    width = panel.features.shape[1]
    for at in batch_indices(len(panel), config.BATCH_SIZE):
        inputs, labels = panel.batch(at)
        if inputs.shape != (len(at), width) or labels.shape != (len(at), 1):
            raise ValueError('invalid classifier batch shape')
        logits[at] = predict_batch(engine, inputs, labels, meter)
    logits.setflags(write=False)
    return logits


def _checked_counts(meter: Meter, expected: Counts) -> dict[str, object]:
    actual = meter.snapshot()
    if any(actual[f'{status}_{kind}'] != value for kind, value in expected.items()
           for status in ('attempted', 'completed')):
        raise ValueError('W(3,10) count mismatch')
    return actual


def run(
    meter: Meter, store: RunStore, summary: dict[str, object], *, work: dict[str, int],
    gate: Callable[[Meter], None], load_predictor: Callable[[], Predictor],
    make_panels: Callable[[Meter], Panels],
    make_engine: Callable[[str, dict[str, object]], Engine],
    make_scored: Callable[[str, Floats], Scored],
    predicted_diff3: Callable[[NDArray[np.uint64], Predictor, Meter], Floats],
    downstream: Callable[[PairRows, Scored], dict[str, Panel]],
    measure: Callable[[Labels, Floats], dict[str, object]], score_test: ScoreTest,
) -> None:
    """Own every fit, restore, DEV and TEST transition in the frozen order."""
    if set(work) != {f'{status}_{unit}' for status in ('attempted', 'completed')
                     for unit in config.work_caps()}:
        raise ValueError('invalid work ledger')
    arms: dict[str, dict[str, object]] = {}
    panel_digests: dict[str, dict[str, object]] = {}
    prepared: dict[str, tuple[Engine, Best]] = {}
    track_verification = False
    summary.update(method=config.METHOD, key_id=config.KEY_ID,
                   key_batch_sha256=config.KEY_BATCH_SHA256, retry_count=0,
                   active_slot=None, active_panel=None, arms=arms, test_admitted=False,
                   panel_digests=panel_digests, public_kat='NOT_STARTED',
                   dev_selections=0)
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    orders: dict[int, Callable[[int], NDArray[np.intp]]] = {}

    def order(rows: int) -> Callable[[int], NDArray[np.intp]]:
        return orders.setdefault(rows, seeded_order(rows, config.ORDER_SEED))

    def phase(name: str) -> None:
        summary['phase'] = name

    def snapshot(counts: dict[str, object]) -> None:
        public = summary
        if track_verification:
            public = {**summary, 'verification_evidence': {
                'arms': arms, 'panel_digests': panel_digests, 'work': dict(work)}}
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
                    actual = cast(int, after[f'{status}_{kind}']) - cast(
                        int, before[f'{status}_{kind}'])
                    matched &= actual == total
                    unit = 'label_blocks' if kind == 'real_blocks' else (
                        forward_unit if kind == 'forward_rows' else None)
                    if unit is not None:
                        key = f'{status}_{unit}'
                        if key not in work:
                            raise ValueError('unknown work unit')
                        work[key] += actual
        if not matched:
            raise ValueError('unexpected phase counts')

    def load_pairs(split: str, blocks: int) -> PairRows:
        summary.update(active_slot=None, active_panel=split)
        mark(f'{split.upper()}_LABELS')
        with charge(blocks=blocks):
            pairs = make_panels_panel(split)
        _validate_pair(pairs, split)
        return pairs

    def predicted_pairs(pairs: PairRows, split: str) -> Floats:
        rows = config.SPLIT_ROWS[split]
        mark(f'{split.upper()}_PREDICTED3')
        with charge(forwards=2 * rows, forward_unit='frozen_predictor_endpoints'):
            result = predicted_diff3(pairs.points, frozen, meter)
        _bits(result, (rows, config.WINDOW_BITS), f'{split} predicted_diff3')
        if result.dtype != np.float32:
            raise ValueError('predicted_diff3 must be FP32')
        return result

    def score_pairs(predicted: Floats, labels: Labels, split: str) -> tuple[Scored, Floats]:
        rows = config.SPLIT_ROWS[split]
        mark(f'{split.upper()}_SCORE3')
        with charge(forwards=rows, forward_unit='score3_predicted_pairs'):
            logits = _predict(score3_engine, _RowsPanel(predicted, labels), meter)
        return make_scored(_digest(pairs_for[split].endpoints_sha256), logits), logits

    def record_panel(split: str, pairs: PairRows, predicted: Floats, scored: Scored,
                     panels: Mapping[str, Panel]) -> None:
        panel_digests[split] = {
            'endpoints_sha256': _digest(pairs.endpoints_sha256),
            'labels_sha256': _array_digest(pairs.labels),
            'predicted_diff3_sha256': _array_digest(predicted),
            'score3_logits_sha256': _array_digest(scored.logits),
            'features_sha256': {name: _array_digest(panel.features)
                                for name, panel in panels.items()},
        }
        if pairs.diff3_true is not None:
            panel_digests[split]['diff3_true_sha256'] = _array_digest(pairs.diff3_true)

    def prepare_downstream(split: str, blocks: int) -> tuple[
            PairRows, Floats, Floats, dict[str, Panel]]:
        pairs = load_pairs(split, blocks)
        pairs_for[split] = pairs
        predicted = predicted_pairs(pairs, split)
        scored, score_logits = score_pairs(predicted, pairs.labels, split)
        panels = downstream(pairs, scored)
        rows = config.SPLIT_ROWS[split]
        _validate_downstream(panels, rows, pairs.labels)
        record_panel(split, pairs, predicted, scored, panels)
        return pairs, predicted, score_logits, panels

    def fit_slot(slot: str, train: Panel) -> Engine:
        width = config.WINDOW_BITS if slot == config.SOURCE_SLOT else config.WIDTH + 1
        arm: dict[str, object] = {
            'slot': slot, 'input_bits': width, 'epochs_completed': 0,
            'fit_attempted': False, 'fit_completed': False, 'best_reloaded': False,
        }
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
        rows = len(train)
        with charge(forwards=config.EPOCHS * rows,
                    updates=config.EPOCHS * ((rows + config.BATCH_SIZE - 1) // config.BATCH_SIZE),
                    forward_unit='train_presentations'):
            best = fit_final(train, engine, order(rows), slot, arm, summary, settings, meter,
                             store, phase=phase)
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != config.EPOCHS:
            raise ValueError('incomplete final fit')
        prepared[slot] = engine, best
        arm['fit_completed'] = True
        work['completed_fits'] += 1
        mark('FIT_COMPLETE')
        return engine

    def reload_slot(slot: str) -> None:
        summary['active_slot'] = slot
        mark('BEST_RELOAD')
        with charge():
            reload_best(prepared[slot][0], prepared[slot][1], arms[slot], summary,
                        settings.checkpoint_bytes, meter, store, phase=phase)
        mark('BEST_RELOADED')

    def verify_models() -> None:
        for _, (ref, digest) in prepared.values():
            meter.check()
            store.read_model(ref, digest, settings.checkpoint_bytes)
        meter.check()
        assert_source(store)
        meter.check()

    pairs_for: dict[str, PairRows] = {}
    make_panels_panel: Callable[[str], PairRows]
    frozen: Predictor = cast(Predictor, None)
    score3_engine: Engine = cast(Engine, None)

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
        opened = make_panels(meter)
    make_panels_panel = opened.panel
    summary['panel_audit'] = opened.audit

    # Source score: fit on frozen predicted three-round XOR only, then reload.
    source_pairs = load_pairs('source_train', 0)
    source_predicted = predicted_pairs(source_pairs, 'source_train')
    source_panel = _RowsPanel(source_predicted, source_pairs.labels)
    if source_panel.features.shape[1] != config.WINDOW_BITS:
        raise ValueError('invalid source score geometry')
    score3_engine = fit_slot(config.SOURCE_SLOT, cast(Panel, source_panel))
    reload_slot(config.SOURCE_SLOT)
    del source_pairs, source_predicted, source_panel

    # Downstream TRAIN uses only the already restored score3 classifier.
    train_pairs, _, _, train_panels = prepare_downstream('train', 2 * config.SPLIT_ROWS['train'])
    for slot in config.DOWNSTREAM_SLOTS:
        fit_slot(slot, train_panels[slot])
    for slot in config.DOWNSTREAM_SLOTS:
        reload_slot(slot)
    if len(prepared) != len(config.SLOTS) or not all(
            arms[slot]['best_reloaded'] is True for slot in config.SLOTS):
        raise ValueError('all four fits must strictly restore before DEV and TEST')
    del train_panels, train_pairs

    track_verification = True
    store._failure_evidence_key = 'verification_evidence'

    # Exactly one DEV diagnostic per downstream slot, after all four restores.
    _, _, _, dev_panels = prepare_downstream('dev', 2 * config.SPLIT_ROWS['dev'])
    for slot in config.DOWNSTREAM_SLOTS:
        panel = dev_panels[slot]
        summary['active_slot'] = slot
        mark('DEV_FORWARD')
        with charge(forwards=len(panel), forward_unit='dev_forward_pairs'):
            dev_logits = _predict(prepared[slot][0], panel, meter)
        mark('DEV_SCORE')
        with charge():
            arms[slot]['dev'] = measure(panel.labels, dev_logits)
        mark('DEV_SCORED')
    del dev_panels, dev_logits

    # Only now acquire the shared TEST labels and its true three-round diagnostic.
    mark('PRE_TEST_VERIFY')
    verify_models()
    summary['test_admitted'] = True
    test_pairs, test_predicted, predicted_score3, test_panels = prepare_downstream(
        'test', 4 * config.SPLIT_ROWS['test'])
    true3 = test_pairs.diff3_true
    rows = config.SPLIT_ROWS['test']
    _bits(true3, (rows, config.WINDOW_BITS), 'TEST true diff3')
    assert true3 is not None
    summary['active_slot'] = config.SOURCE_SLOT
    mark('TEST_TRUE_DIAGNOSTIC')
    with charge(forwards=rows, forward_unit='score3_true_pairs'):
        true_score3 = _predict(score3_engine, _RowsPanel(
            true3.astype(np.float32), test_pairs.labels), meter)

    test_logits: dict[str, Floats] = {}
    for slot in config.DOWNSTREAM_SLOTS:
        panel = test_panels[slot]
        summary['active_slot'] = slot
        mark(f'TEST_{slot}_FORWARD')
        with charge(forwards=len(panel), forward_unit='test_forward_pairs'):
            test_logits[slot] = _predict(prepared[slot][0], panel, meter)

    summary['active_slot'] = None
    mark('TEST_SCORE')
    with charge():
        result = score_test(test_pairs.labels, test_logits, test_predicted, true3,
                            predicted_score3, true_score3)
    if set(result) != {'arms', 'paired', 'window', 'decision'}:
        raise ValueError('incomplete TEST score')

    phase('FINALIZE')
    meter.check()
    assert_source(store)
    meter.check()
    counts = _checked_counts(meter, config.count_caps())
    if work != {f'{status}_{unit}': cap for status in ('attempted', 'completed')
                for unit, cap in config.work_caps().items()}:
        raise ValueError('incomplete experiment counts')
    snapshot(counts)
    verify_models()

    terminal = {**summary, 'phase': 'COMPLETE', 'test': result, 'work': dict(work)}
    store.finalize({'status': 'SUCCEEDED', 'summary': terminal, 'counts': meter.snapshot()})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object], *,
               work: dict[str, int]) -> None:
    import torch

    from ..present_r3_key_control.runtime import configure
    from . import data, features, runtime, score

    device = torch.device(config.GPU_DEVICE)
    summary['runtime'] = configure(device)
    run(meter, store, summary, work=work, gate=data.gate,
        load_predictor=lambda: runtime.load_predictor(device), make_panels=data.production,
        make_engine=lambda slot, arm: runtime.make_engine(device, slot, arm),
        make_scored=features.ScoredRows, predicted_diff3=features.predicted_diff3,
        downstream=cast(Callable[[PairRows, Scored], dict[str, Panel]], features.downstream),
        measure=score.measure, score_test=score.test)
