"""Pinned three-task TRAIN/DEV only; immutable disjoint row views and fresh replay cursors.

The independent FreshTests gate below receives late-bound oracle/entropy capabilities;
source readers never own them. Importing this module cannot import ciphers/private RNG.
The cooperative checks and no-reparse guard are not an OS sandbox/TOCTOU guarantee.
"""
from __future__ import annotations

import io
import math
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Any, cast
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.typing import NDArray

from cipher_lab.artifacts import ArtifactError, _decode, _encode, _source, _validate

from ..config import Recipe, Task, canonical, validate_run_id
from ..contracts import MAX_CHECKPOINT
from ..data import BlockMeter, Oracle, PrivateSource
from ..four_single.config import FOUR_SINGLE
from ..four_single.speck_config import SPECK_R7_DIFFALIGN
from ..layout_probe.config import FilePin
from ..layout_probe.reuse import MAX_METADATA, MAX_RECORD, PoolSourceError, _array, _pinned
from ..single_train.config import SingleRecipe
from ..single_train.data import FixedPairReplay, PairBatch, Provider
from .config import (
    BACKEND,
    EXPERTS,
    PANEL_OVERHEAD,
    SLOTS,
    SOURCES,
    ExpertsRecipe,
    SourcePin,
    validate_geometry,
)

_SOURCE_ERRORS = (ArtifactError, OSError, ValueError, BadZipFile, EOFError, KeyError,
                  TypeError, SyntaxError, AttributeError, OverflowError)


def _source_identity(pin: SourcePin, expected: SourcePin) -> None:
    # The explicit fixture seam substitutes file/root pins only, never source identity.
    if (pin.cipher, pin.run_id, pin.namespace) != (
            expected.cipher, expected.run_id, expected.namespace):
        raise PoolSourceError
    validate_run_id(pin.run_id)
    if not Path(pin.root).is_absolute():
        raise PoolSourceError


def _manifest(pin: SourcePin, recipe: ExpertsRecipe, check: Callable[[], None]) -> dict[str, Any]:
    base = Path(pin.root) / 'data' / pin.run_id
    with _pinned(base / 'run.json', pin.record, MAX_RECORD, check) as stream:
        raw = stream.read()
    record = cast(dict[str, Any], _validate(_decode(raw), pin.run_id))
    old = SPECK_R7_DIFFALIGN if pin.cipher == 'SPECK' else replace(FOUR_SINGLE, run_id=pin.run_id)
    # Only artificial row geometry changes; original source recipe/seed/optimizer/epochs persist.
    old = replace(old, training=replace(old.training, batch_groups=recipe.training.batch_groups,
                  dev_groups=recipe.training.dev_groups))
    summary = record['summary']
    if (raw != _encode(record) or record['status'] != 'SUCCEEDED'
            or canonical(record['recipe']) != canonical(old.to_dict())
            or summary['method'] != old.method or summary['backend_identity'] != BACKEND
            or summary['synthetic'] is not False or summary['pool_status'] != 'READY'
            or summary['reason'] != 'COMPLETE'):
        raise PoolSourceError
    return record


def _history_costs(record: dict[str, Any], pin: SourcePin,
                   reused_tasks: list[str]) -> dict[str, Any]:
    """Only saved totals from the already byte/identity-verified manifest.

    These are whole-source-run counts, not per-panel costs or estimates. Missing
    fields remain unknown; data/training/elapsed are different, overlapping views
    of that one run and must not be summed or allocated to the reused tasks.
    """
    counts = record['counts']

    def fields(names: tuple[str, ...], *, integer: bool = True) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name in names:
            value = counts.get(name)
            valid = (type(value) is int if integer else type(value) in (int, float))
            values[name] = value if valid and math.isfinite(value) and value >= 0 else None
        return dict(status='RECORDED' if all(v is not None for v in values.values())
                    else 'UNKNOWN', **values)

    tasks = [t['cipher'] for t in record['recipe']['tasks']]
    data = record['recipe'].get('data', {})
    return dict(source_record=dict(root=pin.root, run_id=pin.run_id, record=asdict(pin.record),
                    record_ref=f'data/{pin.run_id}/run.json'),
        source_namespace=record['recipe']['namespace'], source_tasks=tasks,
        data_namespaces={task: data.get(task, {}).get('namespace') for task in tasks},
        reused_tasks=reused_tasks, scope='entire-source-run; not allocated to reused tasks',
        data=fields(('attempted_real_blocks', 'completed_real_blocks',
                     'attempted_null_words', 'completed_null_words')),
        training=fields(('attempted_optimizer_updates', 'completed_optimizer_updates',
                         'attempted_forward_rows', 'completed_forward_rows')),
        elapsed=fields(('wall_elapsed_seconds', 'cpu_elapsed_seconds'), integer=False))


def _panel(record: dict[str, Any], pin: SourcePin, split: str, groups: int,
           check: Callable[[], None]) -> tuple[PairBatch, dict[str, Any]]:
    # Refs are derived, never followed from untrusted source JSON.
    ref = f'dataset/{split}-{pin.cipher}.npz'
    file: FilePin = getattr(pin, split)
    digest: str = getattr(pin, split + '_digest')
    expected_info = dict(origin='fresh', ref=ref, **asdict(file), digest=digest,
                         groups=groups, namespace=pin.namespace)
    if (record['artifacts'][ref] != dict(kind='dataset', **asdict(file))
            or canonical(record['summary']['pools'][pin.cipher][split])
            != canonical(expected_info)):
        raise PoolSourceError
    metadata = dict(schema=1, method=record['recipe']['method'], run_id=pin.run_id,
        recipe=record['recipe'], backend=BACKEND, source=record['source'], cipher=pin.cipher,
        split=split, namespace=pin.namespace, digest=digest, rows=groups,
        encoding='packed-msb0-single-pair-v1')
    path = Path(pin.root) / 'data' / pin.run_id / ref
    with (_pinned(path, file, groups * 17 + PANEL_OVERHEAD, check) as raw,
          ZipFile(raw) as packed):
        # No compressed, extra, duplicate or renamed members; bounded NPY headers/data.
        if sorted(packed.namelist()) != ['ciphertext.npy', 'labels.npy', 'metadata.npy']:
            raise PoolSourceError
        actual = _decode(_array(packed, 'metadata', None, MAX_METADATA).tobytes())
        if canonical(actual) != canonical(metadata):
            raise PoolSourceError
        check()
        x = _array(packed, 'ciphertext', (groups, 1, 2, 8), groups * 16)
        check()
        y = _array(packed, 'labels', (groups, 1), groups)
    batch = PairBatch(x, y, split, 0, pin.namespace)
    if (batch.digest != digest
            or split == 'dev' and (y[::2].any() or not (y[1::2] == 1).all())):
        raise PoolSourceError
    check()
    evidence = dict(expected_info, origin='reused', source_record=dict(
        root=pin.root, run_id=pin.run_id, record=asdict(pin.record),
        record_ref=f'data/{pin.run_id}/run.json'))
    return batch, evidence


def _view(source: PairBatch, zeros: NDArray[np.intp], ones: NDArray[np.intp], name: str,
          check: Callable[[], None]) -> tuple[PairBatch, dict[str, Any]]:
    # Interleaving preserves the original order *within* each class and allows
    # PairBatch's balanced even-aligned slices, including evaluation tails.
    rows = np.column_stack((zeros, ones)).ravel()
    check()
    row_sha = sha256()
    for start in range(0, len(rows), 65536):
        row_sha.update(rows[start:start + 65536].astype('>u8').tobytes())
        check()
    batch = PairBatch(source.ciphertext[rows], source.labels[rows], 'train', 0, source.namespace)
    check()
    return batch, dict(view=name, groups=batch.groups, class_groups=batch.groups // 2,
        namespace=source.namespace, source_digest=source.digest, digest=batch.digest,
        row_index_encoding='uint64-big-endian', row_index_sha256=row_sha.hexdigest(),
        order='class0-class1-interleaved-original-within-class')


class ExpertReplay:
    """One fit's independent per-task FixedPairReplay cursors; no ownership of calibration."""

    def __init__(self, recipe: ExpertsRecipe, batches: dict[str, PairBatch],
                 check: Callable[[], None]) -> None:
        self._tasks = recipe.tasks
        self._ready = self._released = False
        self._fixed: dict[str, FixedPairReplay] = {}
        for task, pin in zip(recipe.tasks, recipe.sources, strict=True):
            streams: Recipe = replace(recipe.streams, namespace=pin.namespace)
            self._fixed[task.cipher] = FixedPairReplay(batches[task.cipher], recipe.training,
                streams, task, pin.namespace, check)

    def activate(self) -> None:
        if self._ready or self._released:
            raise ValueError('POOL_NOT_READY')
        self._ready = True

    def train(self, task: Task, cycle: int) -> PairBatch:
        if not self._ready or self._released:
            raise ValueError('POOL_NOT_READY')
        if task not in self._tasks:
            raise ValueError('POOL_TASK')
        return self._fixed[task.cipher].train(cycle)

    def release_train(self) -> None:
        self._fixed.clear()
        self._released = True


class ExpertPools:
    """Bind only the six inputs once; no fallback, sidecar files or old TEST/weight paths."""

    def __init__(self, recipe: ExpertsRecipe, check: Callable[[], None]) -> None:
        self.recipe, self._check = recipe, check
        self._started = self._bound = False
        self._fit: dict[str, PairBatch] = {}
        self._calibration: dict[str, PairBatch] = {}
        self._historical_costs: dict[str, Any] | None = None

    @property
    def historical_costs(self) -> dict[str, Any]:
        if self._historical_costs is None:
            raise ValueError('POOL_NOT_READY')
        return deepcopy(self._historical_costs)

    def bind(self) -> tuple[dict[str, PairBatch], dict[str, Any]]:
        if self._started:
            raise ValueError('POOL_ORDER')
        self._started = True  # A failed/partial bind is consumed; retry0.
        try:
            validate_geometry(self.recipe)
            sources = self.recipe.sources
            for pin, expected in zip(sources, SOURCES, strict=True):
                _source_identity(pin, expected)
            # SIMON and PRESENT must point at the same original record, not two aliases.
            simon, present = sources[1:]
            if (simon.root, simon.run_id, simon.namespace, simon.record) != (
                    present.root, present.run_id, present.namespace, present.record):
                raise PoolSourceError
            records: dict[tuple[str, str], dict[str, Any]] = {}
            history: list[dict[str, Any]] = []
            dev: dict[str, PairBatch] = {}
            evidence: dict[str, Any] = {}
            fit: dict[str, PairBatch] = {}
            calibration: dict[str, PairBatch] = {}
            tr = self.recipe.training
            half = tr.batch_groups * tr.batches_per_epoch // 2
            groups = 2 * half + self.recipe.calibration_groups
            for pin in sources:
                key = pin.root, pin.run_id
                if key not in records:
                    records[key] = _manifest(pin, self.recipe, self._check)
                    history.append(_history_costs(records[key], pin, [p.cipher for p in sources
                        if (p.root, p.run_id) == key]))
                record = records[key]
                source, train_evidence = _panel(record, pin, 'train', groups, self._check)
                valid, dev_evidence = _panel(record, pin, 'dev', tr.dev_groups, self._check)
                zeros, ones = (np.flatnonzero(source.labels[:, 0] == label) for label in (0, 1))
                fit[pin.cipher], fit_evidence = _view(source, zeros[:half], ones[:half], 'fit',
                                                     self._check)
                calibration[pin.cipher], calibration_evidence = _view(
                    source, zeros[half:], ones[half:], 'calibration', self._check)
                dev[pin.cipher] = valid
                evidence[pin.cipher] = dict(train=train_evidence, dev=dev_evidence,
                    fit=fit_evidence, calibration=calibration_evidence)
                del source
            self._fit, self._calibration = fit, calibration
            self._historical_costs = dict(sources=history,
                basis='verified-manifest-only; unique source-run totals; not per-task allocation',
                overlap='data, forward/training and elapsed describe overlapping work in each '
                        'source run; reused upstream data acquisition may be absent from '
                        'its counts',
                exclusions='not charged as this run new encryption; unknown fields are not zero')
            self._bound = True
            return dev, evidence
        except _SOURCE_ERRORS:
            self._fit.clear()
            self._calibration.clear()
            raise PoolSourceError('POOL_SOURCE_INVALID') from None

    def fit_reader(self) -> ExpertReplay:
        if not self._bound:
            raise ValueError('POOL_NOT_READY')
        return ExpertReplay(self.recipe, self._fit, self._check)

    def calibration(self, task: Task) -> PairBatch:
        if not self._bound:
            raise ValueError('POOL_NOT_READY')
        if task not in self.recipe.tasks:
            raise ValueError('POOL_TASK')
        return self._calibration[task.cipher]


def _selection(recipe: ExpertsRecipe, selection: dict[str, Any]) -> None:
    """Validate the sealed pre-TEST capabilities without model imports/forwards."""
    try:
        if set(selection) != {'experts', 'router', 'policies', 'dev_matrix', 'dev'}:
            raise ValueError
        experts, router = selection['experts'], selection['router']
        if set(experts) != set(EXPERTS):
            raise ValueError
        for expert, slot in zip(EXPERTS, SLOTS[:3], strict=True):
            proof = experts[expert]
            identity = proof['identity']
            if (proof['requires_grad'] is not False or proof['training'] is not False
                    or identity['expert'] != expert or identity['slot'] != slot
                    or canonical(identity['recipe']) != canonical(recipe.to_dict())
                    or type(identity['epoch']) is not int
                    or not 1 <= identity['epoch'] <= recipe.training.epochs):
                raise ValueError
            for field in ('checkpoint_sha256', 'state_sha256'):
                if re.fullmatch('[a-f0-9]{64}', proof[field]) is None:
                    raise ValueError
            if (type(proof['checkpoint_bytes']) is not int
                    or not 0 < proof['checkpoint_bytes'] <= MAX_CHECKPOINT):
                raise ValueError
        if (router['step'] != recipe.router.steps or router['checkpoint_slot'] != SLOTS[3]
                or not 0 < router['checkpoint_bytes'] <= MAX_CHECKPOINT
                or re.fullmatch('[a-f0-9]{64}', router['checkpoint_sha256']) is None):
            raise ValueError
        tasks = {t.cipher for t in recipe.tasks}
        policies = selection['policies']
        if set(policies) != {'always_W', 'always_R', 'always_S', 'best_single', 'fixed',
                             'dev_lookup', 'learned'}:
            raise ValueError
        if any(set(p) != tasks or any(type(i) is not int or not 0 <= i < 3 for i in p.values())
               for p in policies.values()):
            raise ValueError
        canonical(selection)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError('TEST_SELECTION_IDENTITY') from None


class FreshTests:
    """Late-created, one attempt per task; never reachable from ExpertPools.

    Production constructs this only in training._test_gate after the committed
    selection and opaque artifact barrier. No switch can enable earlier access.
    A failed task attempt is consumed and cannot be retried.
    """

    def __init__(self, recipe: ExpertsRecipe, oracles: dict[str, Oracle], private: PrivateSource,
                 meter: BlockMeter, *, selection: dict[str, Any]) -> None:
        validate_geometry(recipe)
        _selection(recipe, selection)
        if set(oracles) != {t.cipher for t in recipe.tasks}:
            raise ValueError('TEST_ORACLES')
        self.recipe, self._oracles, self._private, self._meter = recipe, oracles, private, meter
        self._selection = deepcopy(selection)
        self._attempted: set[str] = set()
        self._lock = Lock()

    @property
    def consumed(self) -> bool:
        with self._lock:
            return bool(self._attempted)

    def test(self, task: Task, progress: Callable[[int], None]) -> PairBatch:
        with self._lock:
            _selection(self.recipe, self._selection)
            if task not in self.recipe.tasks or task.cipher in self._attempted:
                raise ValueError('TEST_ORDER')
            self._attempted.add(task.cipher)
        self._meter.check()
        provider = Provider(cast(SingleRecipe, self.recipe), self._oracles[task.cipher],
            self._private, self._meter, streams=self.recipe.streams, task=task, progress=progress)
        batch = provider.panel('test')
        if (batch.split, batch.index, batch.namespace, batch.groups) != (
                'test', 0, self.recipe.namespace, self.recipe.training.test_groups):
            raise ValueError('TEST_PANEL_IDENTITY')
        return batch


def encode_test(batch: PairBatch, task: Task, recipe: ExpertsRecipe, source: dict[str, str], *,
                logits: dict[str, NDArray[np.float64]], selection: dict[str, Any]) -> bytes:
    _selection(recipe, selection)
    _source(source)
    groups = recipe.training.test_groups
    if (task not in recipe.tasks or (batch.split, batch.index, batch.namespace, batch.groups)
            != ('test', 0, recipe.namespace, groups)):
        raise ValueError('TEST_PANEL_IDENTITY')
    if set(logits) != set(EXPERTS) or any(
            v.shape != batch.labels.shape or v.dtype != np.float64 or not np.isfinite(v).all()
            for v in logits.values()):
        raise ValueError('TEST_LOGITS')
    metadata = dict(schema=1, family='three-structure-experts', method=recipe.method,
        run_id=recipe.run_id, recipe=recipe.to_dict(), source=source, backend=BACKEND,
        task=asdict(task), split='test', namespace=batch.namespace, digest=batch.digest,
        rows=groups, encoding='packed-msb0-single-pair-v1', selection=selection)
    stream = io.BytesIO()
    np.savez(stream, metadata=np.frombuffer(canonical(metadata).encode('ascii'), dtype=np.uint8),
        ciphertext=batch.ciphertext, labels=batch.labels,
        logits_W=logits['W'], logits_R=logits['R'], logits_S=logits['S'])
    raw = stream.getvalue()
    if len(raw) > groups * 41 + PANEL_OVERHEAD:
        raise ValueError('TEST_PANEL_SIZE')
    return raw
