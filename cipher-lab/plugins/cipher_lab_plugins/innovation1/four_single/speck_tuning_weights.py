"""Verify the archived r6 owner and return pinned bytes and original identity."""
from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from cipher_lab.artifacts import _decode, _encode, _validate

from ..config import canonical
from ..contracts import MAX_CHECKPOINT
from ..layout_probe.reuse import MAX_RECORD, _pinned
from ..single_train.config import BACKEND
from ..single_train.weights import bound_identity
from .config import PANEL_OVERHEAD, PARAMETERS, SLOT
from .speck_config import expected_tables
from .speck_curriculum_config import CURRICULUM, SLOTS
from .speck_tuning_config import TUNING, SpeckWeightSource

# Independently bound to the original release's 132 Git blobs. Never derive
# this expectation from the tuning run's source closure or the owner being read.
_SOURCE_SHA256 = '21e90ed7e935a46d5044f13ad65be36852fb5790e78125bb3efbb2566e9556e6'
_R5_SHA256 = '1004a45831ad65565b1bd30d42f95c7a952020cf71dfff5073a27c183c096fa0'
_R6 = CURRICULUM.stages[1]
_PIN = TUNING.weight_source
_ROUTES = {'SPECK': {'word': .5, 'nibble': .5}}
_GEOMETRY = {
    'shared.stems.local.indices': '31dc94cc78168cbe158d6330a2c7d4b95af6a956637a75f6dba9e5e002dbadc3',
    'shared.stems.nibble.indices': '8e83f4f7e30d817d7f161c67bf85a8320477bd537097d8f241db3add56d38122',
    'shared.stems.word.indices': '986953c34a7a4234a5cf7558d0f69e40a225ae46ffb21ff0a40ed7983d2c3e29',
    'skinny_column': '227afc280e23f090ee6cb1e4a95a83af527bc49f09d852ed783bb8536def2418',
    'speck_word': 'e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf',
}


class WeightSourceError(ValueError):
    """The mandatory archived weight source is invalid or unavailable."""


@dataclass(frozen=True)
class SourceWeights:
    raw: bytes
    metadata: dict[str, Any]
    evidence: dict[str, Any]


def _is_sha256(value: object) -> bool:
    return type(value) is str and re.fullmatch('[a-f0-9]{64}', value) is not None


def _require_equal(value: object, expected: object) -> None:
    # The JSON comparison also distinguishes bool/int and int/float aliases.
    if canonical(value) != canonical(expected):
        raise ValueError('WEIGHT_SOURCE_INVALID')


def _observation(value: dict[str, Any]) -> None:
    _require_equal(value['routes'], _ROUTES)
    _require_equal(value['read_tables'], expected_tables())


def _r6_pools(pools: dict[str, Any]) -> None:
    if set(pools) != {'train', 'dev'}:
        raise ValueError('WEIGHT_SOURCE_INVALID')
    tr = CURRICULUM.training
    for split, groups in (('train', tr.batch_groups * tr.batches_per_epoch), ('dev', tr.dev_groups)):
        entry = pools[split]
        size = entry['bytes']
        if (type(size) is not int or not groups * 17 < size <= groups * 17 + PANEL_OVERHEAD
                or not _is_sha256(entry['digest']) or not _is_sha256(entry['sha256'])):
            raise ValueError('WEIGHT_SOURCE_INVALID')
        _require_equal(entry, dict(origin='fresh', ref=f'dataset/{split}-r6-SPECK.npz',
            bytes=size, digest=entry['digest'], sha256=entry['sha256'], groups=groups,
            namespace=_R6.namespace))


def _r6_identity(source: dict[str, str], pools: dict[str, Any]) -> dict[str, Any]:
    return dict(bound_identity(CURRICULUM, source, BACKEND, _PIN.checkpoint_slot,
        _PIN.best_epoch, _PIN.best_dev_bce, slots=SLOTS, fixed=CURRICULUM,
        schema=_PIN.checkpoint_schema, method=CURRICULUM.method, run_id=CURRICULUM.run_id),
        family=_PIN.checkpoint_family, task=asdict(_R6.task), stage=asdict(_R6), pools=pools,
        upstream_sha256=_R5_SHA256, geometry=dict(_GEOMETRY))


def _validate_source_metadata(metadata: dict[str, Any]) -> None:
    """Reject a different checkpoint domain before the runtime decodes tensors."""
    try:
        pools = metadata['pools']
        _r6_pools(pools)
        _require_equal(metadata, _r6_identity(metadata['source'], pools))
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError('SOURCE_CHECKPOINT_IDENTITY') from None


def _validate_curves(curves: list[dict[str, Any]]) -> None:
    tr = CURRICULUM.training
    if type(curves) is not list or len(curves) != tr.epochs:
        raise ValueError('WEIGHT_SOURCE_INVALID')
    values: list[float] = []
    for epoch, point in enumerate(curves, 1):
        local = epoch * tr.batches_per_epoch
        _require_equal((point['epoch'], point['local_updates'], point['global_updates']),
                       (epoch, local, _PIN.stage_end_local_updates + local))
        _observation(point)
        dev = point['dev']['SPECK']
        bce, accuracy, train_bce = dev['bce'], dev['accuracy'], point['train_bce']['SPECK']
        if (set(point['dev']) != {'SPECK'} or set(point['train_bce']) != {'SPECK'}
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                       for v in (bce, accuracy, train_bce)) or accuracy > 1):
            raise ValueError('WEIGHT_SOURCE_INVALID')
        _require_equal(dev['groups'], tr.dev_groups)
        _require_equal(point['macro_dev_bce'], float(bce))
        values.append(float(bce))
    # min/index preserves the earliest epoch in an exact tie.
    minimum = min(values)
    _require_equal((values.index(minimum) + 1, minimum), (_PIN.best_epoch, _PIN.best_dev_bce))


def _owner_identity(record: dict[str, Any], pin: SpeckWeightSource,
                    source_sha256: str) -> dict[str, Any]:
    _require_equal(record['recipe'], CURRICULUM.to_dict())
    source = record['source']
    if record['status'] != 'SUCCEEDED' or sha256(canonical(source).encode('ascii')).hexdigest() != source_sha256:
        raise ValueError('WEIGHT_SOURCE_INVALID')
    summary, artifacts = record['summary'], record['artifacts']
    _require_equal((summary['curriculum_schema'], summary['method'], summary['backend_identity'],
                    summary['synthetic'], summary['reason']),
                   (1, CURRICULUM.method, BACKEND, False, 'COMPLETE'))
    _require_equal(summary['models'], {SLOT: dict(parameters=PARAMETERS, buffers=2880,
        state_bytes=4373076, manual_state_only=False, geometry=_GEOMETRY)})
    progress = summary['progress']
    upstream, stage = (progress['stages'][key] for key in ('r5', 'r6'))
    r5 = upstream['best']
    # The r5 SHA is part of the r6 checkpoint metadata. Check registration only.
    _require_equal((upstream['status'], r5['slot'], r5['ref'], r5['sha256']),
                   ('COMPLETE', 'M-r5-best', 'model/M-r5-best.pt', _R5_SHA256))
    if type(r5['bytes']) is not int or not 0 < r5['bytes'] <= MAX_CHECKPOINT:
        raise ValueError('WEIGHT_SOURCE_INVALID')
    _require_equal(artifacts[r5['ref']], dict(kind='model', bytes=r5['bytes'], sha256=_R5_SHA256))

    end = dict(local_updates=pin.stage_end_local_updates, global_updates=pin.stage_end_global_updates)
    _require_equal((stage['stage_index'], stage['rounds'], stage['status'], stage['completed_dev_epochs'],
                    stage['updates'], stage['stage_end']),
                   (2, 6, 'COMPLETE', CURRICULUM.training.epochs,
                    dict(attempted=end['local_updates'], completed=end['local_updates']), end))
    _validate_curves(stage['curves'])
    pools = stage['pools']
    _r6_pools(pools)
    for entry in pools.values():
        _require_equal(artifacts[entry['ref']], dict(kind='dataset', bytes=entry['bytes'],
                                                    sha256=entry['sha256']))
    _require_equal(artifacts[pin.checkpoint_ref], dict(kind='model', **asdict(pin.checkpoint)))
    best = dict(slot=pin.checkpoint_slot, ref=pin.checkpoint_ref, **asdict(pin.checkpoint),
        epoch=pin.best_epoch, local_updates=pin.best_local_updates,
        global_updates=pin.best_global_updates, dev_bce=pin.best_dev_bce)
    _require_equal(stage['best'], best)
    reload = stage['persisted_reload']
    signature = reload['optimizer_signature_before']
    if not _is_sha256(signature):
        raise ValueError('WEIGHT_SOURCE_INVALID')
    _require_equal(reload, dict(best, source_stage='r6', source_rounds=6, stage_end=end,
        entering_global_updates=end['global_updates'], routes=_ROUTES, read_tables=expected_tables(),
        model_preserved=True, optimizer_preserved=True, optimizer_rebuilt=False,
        optimizer_rewound=False, parameter_bindings_preserved=True,
        optimizer_signature_before=signature, optimizer_signature_after=signature,
        parameters_with_state=64, parameters_without_state=13))
    _require_equal(progress['transitions'][1], dict(reload, target_stage='r7', target_rounds=7))
    return _r6_identity(source, pools)


def load_weight_source(check: Callable[[], None], *, pin: SpeckWeightSource = _PIN,
                       source_sha256: str = _SOURCE_SHA256) -> SourceWeights:
    """Re-pin both source files per fit. Explicit overrides serve direct fixtures."""
    try:
        root = Path(pin.root)
        if not root.is_absolute() or not _is_sha256(source_sha256):
            raise ValueError('WEIGHT_SOURCE_INVALID')
        _require_equal(asdict(replace(pin, root=_PIN.root, record=_PIN.record,
                                      checkpoint=_PIN.checkpoint)), asdict(_PIN))
        record_ref = f'data/{pin.run_id}/run.json'
        with _pinned(root / record_ref, pin.record, MAX_RECORD, check) as stream:
            content = stream.read()
        record = cast(dict[str, Any], _validate(_decode(content), pin.run_id))
        if content != _encode(record):
            raise ValueError('WEIGHT_SOURCE_INVALID')
        metadata = _owner_identity(record, pin, source_sha256)
        with _pinned(root / 'models' / pin.run_id / f'{pin.checkpoint_slot}.pt',
                     pin.checkpoint, MAX_CHECKPOINT, check) as stream:
            raw = stream.read()
        evidence = asdict(pin)
        del evidence['root']
        evidence.update(record_ref=record_ref, source_sha256=source_sha256, upstream_sha256=_R5_SHA256)
        return SourceWeights(raw, metadata, evidence)
    except (AttributeError, IndexError, KeyError, OSError, OverflowError, TypeError, ValueError):
        raise WeightSourceError('WEIGHT_SOURCE_INVALID') from None
