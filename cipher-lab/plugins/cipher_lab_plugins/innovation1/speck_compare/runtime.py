"""Model/Adam assembly and strict live checkpoint copies, never a second trainer."""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from typing import Any, cast

import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import SpeckResNet
from cipher_lab.representations.tasks import public_features

from ..config import Task, canonical
from ..four_single.config import SLOT
from ..four_single.models import SinglePairM, _fixed_names, build, geometry
from ..four_single.runtime import Runtime
from ..four_single.speck_runtime import SpeckM, _live_binding
from ..models import TorchRuntime
from ..single_train.config import BACKEND, DEVICE
from ..single_train.weights import bound_identity, decode_state
from .config import ARMS, SLOTS, CompareFitRecipe, CompareRecipe, fit_recipe, model_spec


def build_arm(view: CompareFitRecipe, arm: str) -> nn.Module:
    if torch.get_default_dtype() != torch.float32:
        raise ValueError('COMPARE_REQUIRES_FP32')
    if view.arm != arm:
        raise ValueError('COMPARE_ARM')
    if arm == 'M':
        return build(view, SpeckM)
    if arm != 'ResNet':
        raise ValueError('COMPARE_ARM')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(view.streams.seeds.init)
        model = SpeckResNet()
    if sum(p.numel() for p in model.parameters()) != 85025:
        raise ValueError('MODEL_PARAMETERS')
    return model


class CompareRuntime(Runtime):
    """Both arms keep the shared M-best internal slot and FP32 update/predict."""

    def __init__(self, recipe: CompareRecipe, arm: str, check: Callable[[], None], *,
                 construction: dict[str, Any] | None = None) -> None:
        self.owner, self.arm, self._check = recipe, arm, check
        counts = (construction if construction is not None else dict(
            model=dict(attempted=0, completed=0), optimizer=dict(attempted=0, completed=0)))
        if counts != dict(model=dict(attempted=0, completed=0),
                          optimizer=dict(attempted=0, completed=0)):
            raise ValueError('COMPARE_CONSTRUCTION_REUSED')
        self.contract = fit_recipe(recipe, arm)
        self.external_slot = SLOTS[ARMS.index(arm)]
        self._binding: str | None = None
        TorchRuntime.__init__(self, self.contract.streams, DEVICE, inference_only=True)
        check()
        counts['model']['attempted'] += 1
        model = build_arm(self.contract, arm)
        counts['model']['completed'] += 1
        self.tables = geometry(cast(SinglePairM, model)) if arm == 'M' else {}
        self._fixed = _fixed_names(cast(SinglePairM, model)) if arm == 'M' else frozenset()
        self.models[SLOT] = model.to(self.device, dtype=torch.float32)
        self.public = ({self.contract.tasks[0]: torch.tensor(public_features('SPECK'),
            device=self.device, dtype=torch.float32)} if arm == 'M' else {})
        check()
        parameters = list(model.named_parameters())
        if not parameters or any(not p.requires_grad for _, p in parameters):
            raise ValueError('OPTIMIZER_PARAMETER_COVERAGE')
        counts['optimizer']['attempted'] += 1
        self.add_adam(SLOT)
        counts['optimizer']['completed'] += 1
        optimizer = self.optimizers[SLOT]
        covered = [id(p) for g in optimizer.param_groups for p in g['params']]
        if (type(optimizer) is not torch.optim.Adam or len(optimizer.state) != 0
                or sorted(covered) != sorted(id(p) for _, p in parameters)):
            raise ValueError('OPTIMIZER_NOT_FRESH')
        self._optimizer_evidence = dict(class_name='Adam', initial_state_entries=0,
            initial_step=0, parameter_names=[name for name, _ in parameters],
            defaults={k: list(v) if isinstance(v, tuple) else v
                      for k, v in optimizer.defaults.items()})
        canonical(self._optimizer_evidence)
        check()

    def _forward(self, slot: str, task: Task, x: Any) -> Tensor:
        if slot != SLOT or task != self.contract.tasks[0]:
            raise ValueError('COMPARE_FORWARD_IDENTITY')
        if self.arm == 'M':
            return cast(Tensor, self.models[slot](x, self.public[task], rounds=task.rounds))
        return cast(Tensor, self.models[slot](x))

    def restore(self, slot: str, raw: bytes, metadata: dict[str, Any]) -> None:
        raise ValueError('COMPARE_REQUIRES_LIVE_RELOAD')

    def optimizer_evidence(self) -> dict[str, Any]:
        return deepcopy(self._optimizer_evidence)

    def observation(self) -> dict[str, Any]:
        if self.arm == 'M':
            tables = cast(SpeckM, self.models[SLOT]).read_tables()
            routes = self.routes()
            if routes != {'SPECK': {'word': .5, 'nibble': .5}}:
                raise ValueError('COMPARE_M_ROUTE')
            return dict(routes=routes, read_tables=tables)
        return dict(batch_norm='saved-running-buffers-for-dev-test')

    def checkpoint_identity(self, source: dict[str, str], pools: dict[str, Any], *,
                            epoch: int, score: float) -> dict[str, Any]:
        # Only verified replay evidence supplied by the owner is accepted.
        pin = self.owner.pool_source
        record = dict(asdict(pin), record_ref=f'data/{pin.run_id}/run.json')
        tr = self.contract.training
        expected = {'SPECK': {split: dict(origin='reused', ref=f'dataset/{split}-SPECK.npz',
            **asdict(file), digest=digest, groups=groups, namespace=self.contract.namespace,
            source_record=record) for split, file, digest, groups in (
                ('train', pin.train, pin.train_digest, tr.batch_groups * tr.batches_per_epoch),
                ('dev', pin.dev, pin.dev_digest, tr.dev_groups))}}
        if canonical(pools) != canonical(expected):
            raise ValueError('COMPARE_POOL_BINDING')
        identity = bound_identity(self.owner, source, BACKEND, self.external_slot, epoch, score,
            slots=SLOTS, fixed=self.owner, schema=2, method=self.owner.method,
            run_id=self.owner.run_id)
        binding = dict(identity, family='speck64-matched-compare', arm=self.arm,
            spec=model_spec(self.arm), task=asdict(self.contract.tasks[0]), pools=expected,
            geometry=self.tables)
        del binding['epoch'], binding['score']
        encoded = canonical(binding)
        if self._binding is not None and self._binding != encoded:
            raise ValueError('COMPARE_CHECKPOINT_BINDING')
        self._binding = encoded
        return dict(binding, epoch=epoch, score=float(score))

    def _identity(self, metadata: dict[str, Any]) -> dict[str, Any]:
        try:
            epoch, score = metadata['epoch'], metadata['score']
            if (self._binding is None or type(epoch) is not int
                    or not 1 <= epoch <= self.contract.training.epochs
                    or type(score) not in (float, int) or not math.isfinite(score) or score < 0):
                raise ValueError
            expected = dict(json.loads(self._binding), epoch=epoch, score=float(score))
            if canonical(expected) != canonical(metadata):
                raise ValueError
            return expected
        except (KeyError, TypeError, ValueError):
            raise ValueError('COMPARE_CHECKPOINT_IDENTITY') from None

    def checkpoint(self, slot: str, metadata: dict[str, Any]) -> bytes:
        if slot != SLOT:
            raise ValueError('COMPARE_SLOT')
        return super().checkpoint(slot, self._identity(metadata))

    def reload_live(self, raw: bytes, metadata: dict[str, Any]) -> dict[str, Any]:
        metadata = self._identity(metadata)
        self._check()
        model, optimizer = self.models[SLOT], self.optimizers[SLOT]
        before = _live_binding(model, optimizer)
        if self.arm == 'M' and geometry(cast(SinglePairM, model)) != metadata['geometry']:
            raise ValueError('COMPARE_FIXED_GEOMETRY')
        live = model.state_dict()
        template = {name: tensor.detach().cpu().clone() for name, tensor in live.items()}
        # BN mean/variance/counter are validated by keyset/shape/dtype/finite,
        # but intentionally NOT compared with the current learning state.
        state = decode_state(raw, lambda: metadata, template, self._fixed)
        with torch.no_grad():
            for name, target in live.items():
                target.copy_(state[name])
        after = _live_binding(model, optimizer)
        if (before != after or self.models[SLOT] is not model
                or self.optimizers[SLOT] is not optimizer):
            raise ValueError('LIVE_RELOAD_MUTATED_BINDING')
        model.eval()
        self._check()
        return dict(arm=self.arm, checkpoint_slot=self.external_slot,
            checkpoint_sha256=sha256(raw).hexdigest(), checkpoint_bytes=len(raw),
            epoch=metadata['epoch'], dev_bce=metadata['score'], model_preserved=True,
            parameter_bindings_preserved=True, optimizer_preserved=True,
            optimizer_rebuilt=False, optimizer_rewound=False,
            optimizer_signature_before=before['signature'],
            optimizer_signature_after=after['signature'])

    def release(self) -> None:
        self.public.clear()
        super().release()
