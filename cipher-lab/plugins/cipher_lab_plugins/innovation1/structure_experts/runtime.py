"""Three scratch experts and a final-only public13 router, not a training owner.

Reuse TorchRuntime's expert numerical path and the existing strict CPU codec.
Reloads copy every learned parameter/BN buffer into the same live instances;
optimizer identities AND values are checked, never deserialized or rewound.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from typing import Any, cast

import torch
from torch import Tensor, nn

from cipher_lab.models.structure_experts import (
    NibbleExpert,
    RotationExpert,
    StructureRouter,
    WordExpert,
)
from cipher_lab.representations.tasks import public_features

from ..checkpoint import encode
from ..config import Task, canonical
from ..four_single.config import SLOT
from ..four_single.speck_runtime import _live_binding
from ..models import TorchRuntime
from ..single_train.weights import decode_state
from .config import (
    BACKEND,
    DEVICE,
    EXPERTS,
    SLOTS,
    ExpertFitRecipe,
    ExpertsRecipe,
    fit_recipe,
    model_spec,
    validate_geometry,
)
from .routing import _constant_costs, calibration_objective


def build_expert(view: ExpertFitRecipe, expert: str) -> nn.Module:
    if torch.get_default_dtype() != torch.float32:
        raise ValueError('EXPERT_REQUIRES_FP32')
    if view.expert != expert or expert not in EXPERTS:
        raise ValueError('EXPERT_IDENTITY')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(view.streams.seeds.init)
        model = (WordExpert, RotationExpert, NibbleExpert)[EXPERTS.index(expert)]()
    if sum(p.numel() for p in model.parameters()) != model_spec(expert)['parameters']:
        raise ValueError('MODEL_PARAMETERS')
    return model


def build_router(recipe: ExpertsRecipe) -> nn.Module:
    validate_geometry(recipe)
    if torch.get_default_dtype() != torch.float32:
        raise ValueError('ROUTER_REQUIRES_FP32')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(recipe.router.init_seed)
        model = StructureRouter()
    if sum(p.numel() for p in model.parameters()) != recipe.router.parameters:
        raise ValueError('MODEL_PARAMETERS')
    return model


def _construction(construction: dict[str, Any] | None) -> dict[str, Any]:
    empty = dict(model=dict(attempted=0, completed=0), optimizer=dict(attempted=0, completed=0))
    counts = empty if construction is None else construction
    if canonical(counts) != canonical(empty):
        raise ValueError('CONSTRUCTION_REUSED')
    return counts


def _trainable_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    parameters = list(model.named_parameters())
    if not parameters or any(not p.requires_grad for _, p in parameters):
        raise ValueError('OPTIMIZER_PARAMETER_COVERAGE')
    return parameters


def _optimizer_evidence(model: nn.Module, optimizer: Any) -> dict[str, Any]:
    parameters = _trainable_parameters(model)
    covered = [id(p) for g in optimizer.param_groups for p in g['params']]
    if (type(optimizer) is not torch.optim.Adam or len(optimizer.state) != 0
            or sorted(covered) != sorted(id(p) for _, p in parameters)):
        raise ValueError('OPTIMIZER_NOT_FRESH')
    result = dict(class_name='Adam', initial_state_entries=0, initial_step=0,
        parameter_names=[name for name, _ in parameters],
        defaults={k: list(v) if isinstance(v, tuple) else v for k, v in optimizer.defaults.items()})
    canonical(result)
    return result


def _sha(value: Any) -> bool:
    return type(value) is str and re.fullmatch('[a-f0-9]{64}', value) is not None


def _pools(recipe: ExpertsRecipe, evidence: dict[str, Any]) -> dict[str, Any]:
    """Validate the exact Task2 schema; view digests are verified data-owner inputs."""
    try:
        if type(evidence) is not dict or set(evidence) != {t.cipher for t in recipe.tasks}:
            raise ValueError
        tr = recipe.training
        for pin in recipe.sources:
            row = evidence[pin.cipher]
            if type(row) is not dict or set(row) != {'train', 'dev', 'fit', 'calibration'}:
                raise ValueError
            record = dict(root=pin.root, run_id=pin.run_id, record=asdict(pin.record),
                          record_ref=f'data/{pin.run_id}/run.json')
            for split, file, digest, groups in (
                ('train', pin.train, pin.train_digest,
                 tr.batch_groups * tr.batches_per_epoch + recipe.calibration_groups),
                ('dev', pin.dev, pin.dev_digest, tr.dev_groups)):
                expected = dict(origin='reused', ref=f'dataset/{split}-{pin.cipher}.npz',
                    **asdict(file), digest=digest, groups=groups, namespace=pin.namespace,
                    source_record=record)
                if canonical(row[split]) != canonical(expected):
                    raise ValueError
            for name, groups in (('fit', tr.batch_groups * tr.batches_per_epoch),
                                 ('calibration', recipe.calibration_groups)):
                view = row[name]
                if (type(view) is not dict or not _sha(view['digest'])
                        or not _sha(view['row_index_sha256'])):
                    raise ValueError
                expected = dict(view=name, groups=groups, class_groups=groups // 2,
                    namespace=pin.namespace, source_digest=pin.train_digest, digest=view['digest'],
                    row_index_encoding='uint64-big-endian',
                    row_index_sha256=view['row_index_sha256'],
                    order='class0-class1-interleaved-original-within-class')
                if canonical(view) != canonical(expected):
                    raise ValueError
        return deepcopy(evidence)
    except (ValueError, KeyError, TypeError):
        raise ValueError('EXPERTS_POOL_BINDING') from None


def _base_identity(recipe: ExpertsRecipe, source: dict[str, str],
                   pools: dict[str, Any]) -> dict[str, Any]:
    if (type(source) is not dict or not source
            or any(type(k) is not str or not k or not _sha(v) for k, v in source.items())):
        raise ValueError('CHECKPOINT_SOURCE')
    return dict(schema=1, method=recipe.method, run_id=recipe.run_id, recipe=recipe.to_dict(),
        source=dict(source), backend=BACKEND, family='three-structure-experts',
        tasks=[asdict(t) for t in recipe.tasks], pools=_pools(recipe, pools))


def _expert_identity(recipe: ExpertsRecipe, expert: str, base: dict[str, Any], *,
                     epoch: int, score: float) -> dict[str, Any]:
    if (type(epoch) is not int or not 1 <= epoch <= recipe.training.epochs
            or type(score) not in (float, int) or not math.isfinite(score) or score < 0):
        raise ValueError('EXPERT_CHECKPOINT_IDENTITY')
    return dict(base, expert=expert, slot=SLOTS[EXPERTS.index(expert)], spec=model_spec(expert),
        init_seed=recipe.seeds.init, selection='equal-task-macro-dev-bce; earliest-ties',
        epoch=epoch, score=float(score))


def _state_digest(state: Mapping[str, Tensor]) -> str:
    digest = sha256()
    for name, tensor in sorted(state.items()):
        cpu = tensor.detach().cpu().contiguous()
        if not bool(torch.isfinite(cpu).all()):
            raise ValueError('STATE_NONFINITE')
        header = canonical(dict(name=name, dtype=str(cpu.dtype), shape=list(cpu.shape)))
        digest.update(header.encode('utf-8') + b'\0')
        digest.update(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _copy_live(model: nn.Module, optimizer: Any, raw: bytes, metadata: dict[str, Any]
               ) -> tuple[dict[str, Any], str]:
    before = _live_binding(model, optimizer)
    live = model.state_dict()
    template = {name: t.detach().cpu().clone() for name, t in live.items()}
    state = decode_state(raw, lambda: metadata, template, ())
    digest = _state_digest(state)
    with torch.no_grad():
        for name, target in live.items():
            target.copy_(state[name])
    after = _live_binding(model, optimizer)
    if before != after or _state_digest(model.state_dict()) != digest:
        raise ValueError('LIVE_RELOAD_MUTATED_BINDING')
    model.eval()
    return dict(checkpoint_slot=metadata['slot'], checkpoint_sha256=sha256(raw).hexdigest(),
        checkpoint_bytes=len(raw), model_preserved=True, parameter_bindings_preserved=True,
        optimizer_preserved=True, optimizer_rebuilt=False, optimizer_rewound=False,
        optimizer_signature_before=before['signature'],
        optimizer_signature_after=after['signature'], parameters_with_state=before['with_state'],
        parameters_without_state=before['without_state'],
        state_sha256=digest), digest


def _parameter_bindings(model: nn.Module) -> tuple[tuple[str, int], ...]:
    return tuple((name, id(p)) for name, p in model.named_parameters())


def _assert_frozen(model: nn.Module, digest: str, bindings: tuple[tuple[str, int], ...]) -> None:
    if (any(module.training for module in model.modules())
            or any(p.requires_grad or p.grad is not None for p in model.parameters())
            or _parameter_bindings(model) != bindings
            or _state_digest(model.state_dict()) != digest):
        raise ValueError('FROZEN_STATE_CHANGED')


class ExpertRuntime(TorchRuntime):
    """Internal M-best for train_stage, explicit W/R/S-best artifact identities."""

    def __init__(self, recipe: ExpertsRecipe, expert: str, check: Callable[[], None], *,
                 construction: dict[str, Any] | None = None) -> None:
        self.owner, self.expert, self._check = recipe, expert, check
        self.contract = fit_recipe(recipe, expert)
        self.external_slot = SLOTS[EXPERTS.index(expert)]
        self._binding: str | None = None
        self._loaded: dict[str, Any] | None = None
        self._loaded_binding: dict[str, Any] | None = None
        self._frozen: dict[str, Any] | None = None
        self._frozen_bindings: tuple[tuple[str, int], ...] = ()
        counts = _construction(construction)
        super().__init__(self.contract.streams, DEVICE, inference_only=True)
        check()
        counts['model']['attempted'] += 1
        model = build_expert(self.contract, expert)
        counts['model']['completed'] += 1
        self.models[SLOT] = model.to(self.device, dtype=torch.float32)
        self.public = {t: torch.tensor(public_features(t.cipher), device=self.device,
                                      dtype=torch.float32) for t in self.contract.tasks}
        check()
        _trainable_parameters(model)
        counts['optimizer']['attempted'] += 1
        self.add_adam(SLOT)
        counts['optimizer']['completed'] += 1
        self._optimizer_evidence = _optimizer_evidence(model, self.optimizers[SLOT])
        check()

    def _forward(self, slot: str, task: Task, x: Any) -> Tensor:
        if slot != SLOT or task not in self.contract.tasks:
            raise ValueError('EXPERT_FORWARD_IDENTITY')
        try:
            return cast(Tensor, self.models[slot](x, self.public[task]))
        finally:
            # Check before TorchRuntime.predict restores modes; never hide a
            # forward that put a frozen child in TRAIN or wrote a BN buffer.
            if self._frozen is not None:
                self.assert_frozen()

    def update(self, slot: str, task: Task, x: Any, y: Any, lr: float, resources: Any) -> float:
        if self._frozen is not None:
            raise ValueError('FROZEN_UPDATE_FORBIDDEN')
        if self._loaded is not None:
            raise ValueError('RELOADED_UPDATE_FORBIDDEN')
        if slot != SLOT or task not in self.contract.tasks:
            raise ValueError('EXPERT_FORWARD_IDENTITY')
        return super().update(slot, task, x, y, lr, resources)

    def predict(self, slot: str, task: Task, x: Any) -> Any:
        if slot != SLOT or task not in self.contract.tasks:
            raise ValueError('EXPERT_FORWARD_IDENTITY')
        try:
            if self._frozen is not None:
                self.assert_frozen()
            return super().predict(slot, task, x)
        finally:
            if self._frozen is not None:
                self.models[SLOT].eval()

    def optimizer_evidence(self) -> dict[str, Any]:
        return deepcopy(self._optimizer_evidence)

    def observation(self) -> dict[str, Any]:
        if self._frozen is not None:
            self.assert_frozen()
        return dict(expert=self.expert, batch_norm='shared-across-tasks; saved-running-buffers')

    def checkpoint_identity(self, source: dict[str, str], pools: dict[str, Any], *,
                            epoch: int, score: float) -> dict[str, Any]:
        metadata = _expert_identity(self.owner, self.expert,
            _base_identity(self.owner, source, pools), epoch=epoch, score=score)
        binding = {k: v for k, v in metadata.items() if k not in ('epoch', 'score')}
        encoded = canonical(binding)
        if self._binding is not None and self._binding != encoded:
            raise ValueError('EXPERT_CHECKPOINT_BINDING')
        self._binding = encoded
        return metadata

    def _identity(self, metadata: dict[str, Any]) -> dict[str, Any]:
        try:
            if self._binding is None:
                raise ValueError
            expected = _expert_identity(self.owner, self.expert, json.loads(self._binding),
                                       epoch=metadata['epoch'], score=metadata['score'])
            if canonical(expected) != canonical(metadata):
                raise ValueError
            return expected
        except (ValueError, KeyError, TypeError):
            raise ValueError('EXPERT_CHECKPOINT_IDENTITY') from None

    def checkpoint(self, slot: str, metadata: dict[str, Any]) -> bytes:
        if slot != SLOT:
            raise ValueError('EXPERT_SLOT')
        if self._frozen is not None:
            self.assert_frozen()
        return super().checkpoint(slot, self._identity(metadata))

    def reload_live(self, raw: bytes, metadata: dict[str, Any]) -> dict[str, Any]:
        if self._frozen is not None:
            raise ValueError('FROZEN_RELOAD_FORBIDDEN')
        metadata = self._identity(metadata)
        self._check()
        proof, _ = _copy_live(self.models[SLOT], self.optimizers[SLOT], raw, metadata)
        self._check()
        proof.update(expert=self.expert, epoch=metadata['epoch'], dev_bce=metadata['score'])
        self._loaded = dict(identity=metadata, **proof)
        self._loaded_binding = _live_binding(self.models[SLOT], self.optimizers[SLOT])
        return deepcopy(proof)

    def freeze(self) -> dict[str, Any]:
        """Return serializable proof for RouterRuntime.experts; no inference is performed."""
        if self._frozen is not None:
            self.assert_frozen()
            return deepcopy(self._frozen)
        model = self.models[SLOT]
        if (self._loaded is None
                or _live_binding(model, self.optimizers[SLOT]) != self._loaded_binding
                or _state_digest(model.state_dict()) != self._loaded['state_sha256']):
            raise ValueError('FREEZE_REQUIRES_UNCHANGED_LIVE_RELOAD')
        self._check()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        model.eval()
        self._frozen_bindings = _parameter_bindings(model)
        self._frozen = dict(identity=deepcopy(self._loaded['identity']),
            checkpoint_sha256=self._loaded['checkpoint_sha256'],
            checkpoint_bytes=self._loaded['checkpoint_bytes'],
            state_sha256=self._loaded['state_sha256'], requires_grad=False, training=False)
        self.assert_frozen()
        self._check()
        return deepcopy(self._frozen)

    def assert_frozen(self) -> None:
        if self._frozen is None:
            raise ValueError('NOT_FROZEN')
        if (self._loaded_binding is None
                or id(self.models[SLOT]) != self._loaded_binding['model_id']):
            raise ValueError('FROZEN_INSTANCE_CHANGED')
        _assert_frozen(self.models[SLOT], self._frozen['state_sha256'], self._frozen_bindings)

    def restore(self, slot: str, raw: bytes, metadata: dict[str, Any]) -> None:
        raise ValueError('EXPERT_REQUIRES_LIVE_RELOAD')

    def release(self) -> None:
        self.public.clear()
        super().release()


def _frozen_experts(recipe: ExpertsRecipe, base: dict[str, Any],
                    experts: dict[str, Any]) -> dict[str, Any]:
    try:
        if type(experts) is not dict or set(experts) != set(EXPERTS):
            raise ValueError
        for expert in EXPERTS:
            proof = experts[expert]
            if (type(proof) is not dict or set(proof) != {'identity', 'checkpoint_sha256',
                    'checkpoint_bytes', 'state_sha256', 'requires_grad', 'training'}
                    or proof['requires_grad'] is not False or proof['training'] is not False
                    or not _sha(proof['state_sha256']) or not _sha(proof['checkpoint_sha256'])
                    or type(proof['checkpoint_bytes']) is not int
                    or proof['checkpoint_bytes'] <= 0):
                raise ValueError
            identity = proof['identity']
            expected = _expert_identity(recipe, expert, base,
                epoch=identity['epoch'], score=identity['score'])
            if canonical(identity) != canonical(expected):
                raise ValueError
        return deepcopy(experts)
    except (ValueError, KeyError, TypeError):
        raise ValueError('ROUTER_EXPERT_BINDING') from None


def _cost_values(costs: Tensor) -> list[list[float]]:
    """Serialize the already-owned FP64 snapshot without recasting/resampling it."""
    return cast(list[list[float]], costs.cpu().tolist())


class RouterRuntime:
    """One MLP/Adam, 200 full three-card updates, then one cached three-card choice.

    The owner reserves/completes optimizer_updates. This class alone charges
    forward_rows for each attempted/completed card, including partial failures.
    update requires finite nonnegative FP64[3,3] costs; an independent detached
    snapshot supplies both the exact identity values and the loss, with no cast.
    """

    def __init__(self, recipe: ExpertsRecipe, check: Callable[[], None], *,
                 construction: dict[str, Any] | None = None) -> None:
        validate_geometry(recipe)
        self.owner, self._check = recipe, check
        self.device = torch.device(DEVICE)
        self._binding: str | None = None
        self._costs: list[list[float]] | None = None
        self._attempted = 0
        self._last_completed_update: tuple[int, float | None] = (0, None)
        self._failed = self._released = self._choices_started = False
        self._loaded: dict[str, Any] | None = None
        self._choices: dict[str, int] | None = None
        self._frozen_bindings: tuple[tuple[str, int], ...] = ()
        counts = _construction(construction)
        check()
        counts['model']['attempted'] += 1
        model = build_router(recipe)
        counts['model']['completed'] += 1
        self.model = model.to(self.device, dtype=torch.float32)
        # Forward receives only these structural cards, never Task/labels/config/path.
        self.public = {t.cipher: torch.tensor(public_features(t.cipher), device=self.device,
                                             dtype=torch.float32) for t in recipe.tasks}
        check()
        _trainable_parameters(model)
        o = recipe.optimizer
        counts['optimizer']['attempted'] += 1
        self.optimizer = torch.optim.Adam(model.parameters(), lr=recipe.router.learning_rate,
            betas=o.betas, eps=o.eps, weight_decay=o.weight_decay, amsgrad=o.amsgrad)
        counts['optimizer']['completed'] += 1
        self._optimizer_evidence = _optimizer_evidence(model, self.optimizer)
        check()

    def optimizer_evidence(self) -> dict[str, Any]:
        return deepcopy(self._optimizer_evidence)

    def _card(self, card: Tensor, resources: Any) -> Tensor:
        resources.check()
        resources.reserve('forward_rows', 1)
        scores = cast(Tensor, self.model(card))
        if (scores.shape != (3,) or scores.dtype != torch.float32
                or not bool(torch.isfinite(scores).all())):
            raise ValueError('ROUTER_FORWARD_INVALID')
        resources.complete('forward_rows', 1)
        return scores

    @property
    def last_completed_update(self) -> tuple[int, float | None]:
        """Synchronized step count and its loss, if readable, even on cleanup failure."""
        return self._last_completed_update

    def update(self, costs: Tensor, resources: Any) -> float:
        steps, _ = self._last_completed_update
        if (self._released or self._failed or self._loaded is not None
                or steps >= self.owner.router.steps):
            raise ValueError('ROUTER_UPDATE_ORDER')
        constant = _constant_costs(costs)
        values = _cost_values(constant)
        if self._costs is not None and values != self._costs:
            raise ValueError('ROUTER_CALIBRATION_CHANGED')
        self._costs = values
        self._attempted += 1
        self.model.train()
        try:
            self.optimizer.zero_grad(set_to_none=True)
            self._check()
            scores = torch.stack([self._card(card, resources) for card in self.public.values()])
            loss = calibration_objective(scores, constant.to(device=self.device))
            if not bool(torch.isfinite(loss)):
                raise ValueError('ROUTER_LOSS_INVALID')
            resources.check()
            cast(Any, loss).backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.owner.optimizer.clip_norm,
                                     error_if_nonfinite=True)
            resources.check()
            self.optimizer.step()
            torch.cuda.synchronize(self.device)
            self._last_completed_update = (steps + 1, None)
            value = float(loss.detach().cpu())
            if not math.isfinite(value):
                raise ValueError('ROUTER_LOSS_INVALID')
            self._last_completed_update = (steps + 1, value)
            return value
        except BaseException:
            self._failed = True
            raise
        finally:
            try:
                self.optimizer.zero_grad(set_to_none=True)
            except BaseException:
                self._failed = True
                raise

    def checkpoint_identity(self, source: dict[str, str], pools: dict[str, Any],
                            experts: dict[str, Any], calibration: Any, *, step: int
                            ) -> dict[str, Any]:
        if type(step) is not int or step != self.owner.router.steps:
            raise ValueError('ROUTER_FINAL_STEP_ONLY')
        base = _base_identity(self.owner, source, pools)
        costs = _constant_costs(calibration if isinstance(calibration, Tensor)
                                else torch.tensor(calibration, dtype=torch.float64))
        values = _cost_values(costs)
        # Bind the exact constant used by updates, including sub-FP32 differences.
        if self._costs is not None and values != self._costs:
            raise ValueError('ROUTER_CALIBRATION_BINDING')
        metadata = dict(base, slot=SLOTS[3], spec=asdict(self.owner.router),
            experts=_frozen_experts(self.owner, base, experts), calibration=values, step=step)
        encoded = canonical(metadata)
        if self._binding is not None and self._binding != encoded:
            raise ValueError('ROUTER_CHECKPOINT_BINDING')
        self._binding = encoded
        self._costs = values
        return metadata

    def _identity(self, metadata: dict[str, Any]) -> dict[str, Any]:
        steps, _ = self._last_completed_update
        if (self._binding is None or canonical(metadata) != self._binding
                or steps != self.owner.router.steps or self._attempted != steps
                or self._failed or self._released):
            raise ValueError('ROUTER_CHECKPOINT_IDENTITY')
        return cast(dict[str, Any], json.loads(self._binding))

    def checkpoint(self, metadata: dict[str, Any]) -> bytes:
        return encode(self._identity(metadata), self.model.state_dict())

    def reload_live(self, raw: bytes, metadata: dict[str, Any]) -> dict[str, Any]:
        if self._loaded is not None or self._choices_started:
            raise ValueError('ROUTER_RELOAD_ORDER')
        metadata = self._identity(metadata)
        self._check()
        proof, _ = _copy_live(self.model, self.optimizer, raw, metadata)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self._frozen_bindings = _parameter_bindings(self.model)
        self._check()
        proof['step'] = metadata['step']
        self._loaded = proof
        return deepcopy(proof)

    def choices(self, resources: Any) -> dict[str, int]:
        if self._loaded is None or self._released:
            raise ValueError('ROUTER_CHOICES_ORDER')
        _assert_frozen(self.model, self._loaded['state_sha256'], self._frozen_bindings)
        if self._choices is not None:
            return dict(self._choices)
        if self._choices_started:
            raise ValueError('ROUTER_CHOICES_ALREADY_ATTEMPTED')
        self._choices_started = True
        try:
            with torch.inference_mode():
                choices = {task: int(self._card(card, resources).argmax(dim=0).item())
                           for task, card in self.public.items()}
            _assert_frozen(self.model, self._loaded['state_sha256'], self._frozen_bindings)
            self._check()
            self._choices = choices
            return dict(choices)
        finally:
            self.model.eval()

    def release(self) -> None:
        self.public.clear()
        self._released = True
        del self.optimizer, self.model
        torch.cuda.empty_cache()
