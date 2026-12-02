"""One strict source load and one fresh optimizer for a registered tuning fit."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from typing import Any, TypedDict, cast

import torch
from torch import Tensor, nn

from cipher_lab.artifacts import _source
from cipher_lab.representations.tasks import public_features

from ..config import canonical
from ..contracts import MAX_CHECKPOINT
from ..layout_probe.reuse import MAX_RECORD
from ..models import TorchRuntime
from ..single_train.config import BACKEND, DEVICE
from ..single_train.weights import bound_identity
from .config import PANEL_OVERHEAD, SLOT
from .models import SinglePairM, build, geometry, load_live_state, load_state
from .runtime import Runtime
from .speck_runtime import SpeckM
from .speck_tuning_config import (
    FOREACH,
    FUSED,
    FitSpec,
    SpeckTuningRecipe,
    TuningFitRecipe,
    fit_recipe,
)
from .speck_tuning_weights import _is_sha256, _validate_source_metadata

_FAMILY = 'speck64-tuning-M'


def _option(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_option(item) for item in value]
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise ValueError('OPTIMIZER_OPTION')


class _AdamOptions(TypedDict):
    lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    amsgrad: bool
    foreach: None
    fused: None


def _options(options: Mapping[str, Any], *, excluding: tuple[str, ...] = ()) -> dict[str, Any]:
    return {key: _option(value) for key, value in options.items() if key not in excluding}


def _groups(model: SinglePairM, weight_decay: float) -> list[dict[str, Any]]:
    trainable = [param for param in model.parameters() if param.requires_grad]
    return [dict(name='ndim_ge_2', params=[p for p in trainable if p.ndim >= 2], weight_decay=weight_decay),
            dict(name='ndim_le_1', params=[p for p in trainable if p.ndim <= 1], weight_decay=0.)]


def _group_bindings(groups: list[dict[str, Any]]) -> tuple[tuple[str, tuple[int, ...]], ...]:
    return tuple((group['name'], tuple(id(p) for p in group['params'])) for group in groups)


def _fresh_optimizer(model: SinglePairM, fit: FitSpec) -> tuple[Any, dict[str, Any]]:
    config = fit.optimizer
    # fit_recipe already validated this optimizer and its complete registered recipe.
    constructor: type[torch.optim.Adam] | type[torch.optim.AdamW]
    if config.name == 'Adam':
        constructor = torch.optim.Adam
    elif config.name == 'AdamW':
        constructor = torch.optim.AdamW
    else:
        raise ValueError('OPTIMIZER_CLASS')
    groups = _groups(model, config.weight_decay)
    expected_bindings = _group_bindings(groups)
    names = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    covered = [pid for _, ids in expected_bindings for pid in ids]
    if not covered or len(covered) != len(names) or set(covered) != set(names):
        raise ValueError('OPTIMIZER_GROUP_COVERAGE')
    kwargs = _AdamOptions(lr=config.lr_max, betas=config.betas, eps=config.eps,
        weight_decay=config.weight_decay, amsgrad=config.amsgrad, foreach=FOREACH, fused=FUSED)
    optimizer = constructor(groups, **kwargs)
    if type(optimizer) is not constructor or len(optimizer.state) != 0:
        raise ValueError('OPTIMIZER_NOT_FRESH')
    if _group_bindings(optimizer.param_groups) != expected_bindings:
        raise ValueError('OPTIMIZER_GROUP_COVERAGE')
    defaults = _options(optimizer.defaults)
    expected_defaults = _options(kwargs)
    if any(defaults.get(key) is not False for key in ('maximize', 'capturable', 'differentiable')):
        raise ValueError('OPTIMIZER_DEFAULTS')
    if ('decoupled_weight_decay' in defaults
            and defaults['decoupled_weight_decay'] is not (config.name == 'AdamW')):
        raise ValueError('OPTIMIZER_DEFAULTS')
    if (not kwargs.keys() <= defaults.keys()
            or canonical({key: defaults[key] for key in kwargs}) != canonical(expected_defaults)):
        raise ValueError('OPTIMIZER_DEFAULTS')
    actual_groups = []
    for group, (name, ids), decay in zip(optimizer.param_groups, expected_bindings,
                                       (config.weight_decay, 0.), strict=True):
        options = _options(group, excluding=('name', 'params'))
        if canonical(options) != canonical(dict(defaults, weight_decay=decay)):
            raise ValueError('OPTIMIZER_GROUP_OPTIONS')
        actual_groups.append(dict(name=name, parameter_names=[names[pid] for pid in ids], options=options))
    cls = type(optimizer)
    evidence = dict(class_module=cls.__module__, class_name=cls.__qualname__,
        torch_version=str(torch.__version__), defaults=defaults, groups=actual_groups,
        initial_state_entries=len(optimizer.state), initial_step=0)
    return optimizer, evidence


def _state_value(value: Any) -> Any:
    if isinstance(value, Tensor):
        cpu = value.detach().cpu().contiguous()
        return dict(identity=id(value), shape=list(cpu.shape), dtype=str(cpu.dtype),
            device=str(value.device), bytes_sha256=sha256(
                cpu.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    if type(value) is dict:
        return [[_option(key), _state_value(item)] for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        return [_state_value(item) for item in value]
    return _option(value)


def _live_binding(model: nn.Module, optimizer: Any) -> dict[str, Any]:
    # The legacy runtime's proof assumes every parameter is optimized. Here
    # track all parameter identities and require coverage of the trainable subset.
    params = tuple(model.named_parameters())
    trainable = {id(param): name for name, param in params if param.requires_grad}
    bindings = _group_bindings(optimizer.param_groups)
    covered = [pid for _, group in bindings for pid in group]
    if (len(covered) != len(trainable) or set(covered) != set(trainable)
            or any(id(param) not in trainable for param in optimizer.state)):
        raise ValueError('LIVE_RELOAD_BINDING')
    state = [[trainable[id(p)], id(entry), _state_value(entry)] for p, entry in optimizer.state.items()]
    groups = [[id(g), id(g['params']), _options(g, excluding=('params',))] for g in optimizer.param_groups]
    signature = sha256(canonical(dict(defaults_id=id(optimizer.defaults),
        defaults=_options(optimizer.defaults), state_id=id(optimizer.state), state=state,
        groups_id=id(optimizer.param_groups), groups=groups)).encode('ascii')).hexdigest()
    return dict(parameters=tuple((name, id(param), param.requires_grad) for name, param in params),
        bindings=bindings, signature=signature, with_state=len(optimizer.state),
        without_state=len(trainable) - len(optimizer.state))


def _bind_r6_source(recipe: SpeckTuningRecipe, raw: bytes, metadata: dict[str, Any],
                    evidence: dict[str, Any]) -> dict[str, Any]:
    """Verify the loader's evidence against the explicit bytes and identity."""
    _validate_source_metadata(metadata)
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_CHECKPOINT:
        raise ValueError('SOURCE_CHECKPOINT_BINDING')
    try:
        record = evidence['record']
        size, digest = record['bytes'], record['sha256']
        if type(size) is not int or not 0 < size <= MAX_RECORD or not _is_sha256(digest):
            raise ValueError('SOURCE_CHECKPOINT_BINDING')
        _source(metadata['source'])
        expected = asdict(recipe.weight_source)
        del expected['root']
        expected.update(record=dict(bytes=size, sha256=digest),
            record_ref=f'data/{recipe.weight_source.run_id}/run.json',
            checkpoint=dict(bytes=len(raw), sha256=sha256(raw).hexdigest()),
            source_sha256=sha256(canonical(metadata['source']).encode('ascii')).hexdigest(),
            upstream_sha256=metadata['upstream_sha256'])
        if type(evidence) is not dict or canonical(evidence) != canonical(expected):
            raise ValueError('SOURCE_CHECKPOINT_BINDING')
    except (KeyError, TypeError, ValueError):
        raise ValueError('SOURCE_CHECKPOINT_BINDING') from None
    return expected


def _bind_replay(view: TuningFitRecipe, pools: dict[str, Any]) -> dict[str, Any]:
    pin = view.pool_source
    if pin is None:
        raise ValueError('REPLAY_PROVENANCE_BINDING')
    record = dict(asdict(pin), record_ref=f'data/{pin.run_id}/run.json')
    tr = view.training
    expected: dict[str, dict[str, Any]] = {'SPECK': {}}
    for split, file, digest, groups in (
        ('train', pin.train, pin.train_digest, tr.batch_groups * tr.batches_per_epoch),
        ('dev', pin.dev, pin.dev_digest, tr.dev_groups),
    ):
        if not groups * 17 < file.bytes <= groups * 17 + PANEL_OVERHEAD:
            raise ValueError('REPLAY_PROVENANCE_BINDING')
        expected['SPECK'][split] = dict(origin='reused', ref=f'dataset/{split}-SPECK.npz',
            **asdict(file), digest=digest, groups=groups, namespace=view.namespace, source_record=record)
    if type(pools) is not dict or canonical(pools) != canonical(expected):
        raise ValueError('REPLAY_PROVENANCE_BINDING')
    return expected


class TuningRuntime(Runtime):
    """Reuse the existing FP32 prepare, forward, update and prediction path."""

    def __init__(self, recipe: SpeckTuningRecipe, fit: FitSpec, check: Callable[[], None], *,
                 source_raw: bytes, source_metadata: dict[str, Any],
                 source_evidence: dict[str, Any], owner_source: dict[str, str],
                 pools: dict[str, Any], replay_view: TuningFitRecipe | None = None) -> None:
        self._fit, self._check = fit, check
        default_view = fit_recipe(recipe, fit)
        if replay_view is not None:
            if type(replay_view) is not TuningFitRecipe:
                raise ValueError('REPLAY_VIEW_IDENTITY')
            normalized = replace(replay_view, pool_source=default_view.pool_source)
            if (normalized != default_view
                    or canonical(normalized.to_dict()) != canonical(default_view.to_dict())):
                raise ValueError('REPLAY_VIEW_IDENTITY')
            # to_dict also checks the actual view's streams and fit epoch limit.
            canonical(replay_view.to_dict())
        self.contract = default_view if replay_view is None else replay_view
        source_metadata = deepcopy(source_metadata)
        r6_source = _bind_r6_source(recipe, source_raw, source_metadata, source_evidence)
        replay = _bind_replay(self.contract, pools)
        _source(owner_source)
        binding = bound_identity(recipe, owner_source, BACKEND, fit.checkpoint_slot,
            1, 0., slots=(fit.checkpoint_slot,), fixed=recipe, schema=2,
            method=recipe.method, run_id=recipe.run_id)
        # Runtime.__init__ initializes and optimizes immediately. Select the
        # inference-only base plumbing, then bind the strictly loaded model.
        TorchRuntime.__init__(self, self.contract.streams, DEVICE, inference_only=True)
        check()
        model = build(self.contract, SpeckM)
        load_state(model, source_raw, source_metadata)
        self.tables = geometry(model)
        self._checkpoint_binding = canonical(dict(binding, family=_FAMILY,
            task=asdict(self.contract.tasks[0]), fit=fit.to_dict(), pools=replay,
            geometry=self.tables, r6_source=r6_source))
        check()
        model = model.to(self.device, dtype=torch.float32)
        self.models[SLOT] = model
        task = self.contract.tasks[0]
        self.public = {task: torch.tensor(public_features(task.cipher),
            device=next(model.parameters()).device, dtype=torch.float32)}
        check()
        optimizer, self._optimizer_evidence = _fresh_optimizer(model, fit)
        self.optimizers[SLOT] = optimizer
        check()

    def add_adam(self, slot: str) -> None:
        raise ValueError('TUNING_OPTIMIZER_ALREADY_BOUND')

    def restore(self, slot: str, raw: bytes, metadata: dict[str, Any]) -> None:
        raise ValueError('TUNING_REQUIRES_LIVE_RELOAD')

    def release(self) -> None:
        self.public.clear()
        super().release()

    def metadata(self) -> dict[str, Any]:
        return super().metadata() if self.models else {}

    def read_tables(self) -> dict[str, dict[str, dict[str, str]]]:
        return cast(SpeckM, self.models[SLOT]).read_tables()

    def optimizer_evidence(self) -> dict[str, Any]:
        """Snapshot taken from the actual optimizer immediately after construction."""
        return deepcopy(self._optimizer_evidence)

    def _identity(self, epoch: int, score: float) -> dict[str, Any]:
        if (type(epoch) is not int or not 1 <= epoch <= self._fit.epochs
                or type(score) not in (int, float) or not math.isfinite(score) or score < 0):
            raise ValueError('CHECKPOINT_IDENTITY')
        return dict(json.loads(self._checkpoint_binding), epoch=epoch, score=float(score))

    def checkpoint_identity(self, source: dict[str, str], pools: dict[str, Any], *,
                            epoch: int, score: float) -> dict[str, Any]:
        expected = self._identity(epoch, score)
        if (canonical(source) != canonical(expected['source'])
                or canonical(pools) != canonical(expected['pools'])):
            raise ValueError('TUNING_CHECKPOINT_IDENTITY')
        return expected

    def _new_identity(self, slot: str, metadata: dict[str, Any]) -> dict[str, Any]:
        if slot != SLOT or set(self.models) != {SLOT} or set(self.optimizers) != {SLOT}:
            raise ValueError('TUNING_CHECKPOINT_BINDING')
        try:
            expected = self._identity(metadata['epoch'], metadata['score'])
            if canonical(metadata) != canonical(expected):
                raise ValueError('CHECKPOINT_IDENTITY')
        except (AttributeError, KeyError, TypeError, ValueError):
            raise ValueError('TUNING_CHECKPOINT_IDENTITY') from None
        return expected

    def checkpoint(self, slot: str, metadata: dict[str, Any]) -> bytes:
        return super().checkpoint(slot, self._new_identity(slot, metadata))

    def reload_live(self, slot: str, raw: bytes, metadata: dict[str, Any]) -> dict[str, Any]:
        metadata = self._new_identity(slot, metadata)
        self._check()
        model, optimizer = self.models[SLOT], self.optimizers[SLOT]
        before = _live_binding(model, optimizer)
        load_live_state(cast(SinglePairM, model), raw, metadata)
        after = _live_binding(model, optimizer)
        if self.models[SLOT] is not model or self.optimizers[SLOT] is not optimizer or before != after:
            raise ValueError('LIVE_RELOAD_MUTATED_OPTIMIZER')
        model.eval()
        self._check()
        return dict(fit=self._fit.to_dict(), checkpoint_slot=self._fit.checkpoint_slot,
            checkpoint_sha256=sha256(raw).hexdigest(), checkpoint_bytes=len(raw),
            epoch=metadata['epoch'], dev_bce=metadata['score'], model_preserved=True,
            optimizer_preserved=True, optimizer_rebuilt=False, optimizer_rewound=False,
            parameter_bindings_preserved=True, optimizer_signature_before=before['signature'],
            optimizer_signature_after=after['signature'], parameters_with_state=before['with_state'],
            parameters_without_state=before['without_state'])
