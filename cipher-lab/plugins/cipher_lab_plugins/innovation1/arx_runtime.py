"""ARX Torch adapter: one live model/Adam, strict codec, no selection or data access."""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from hashlib import sha256
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn

from cipher_lab.artifacts import _source
from cipher_lab.models.arx import ArxNet
from cipher_lab.representations.arx import Cipher, Mode, build_wiring

from .arx_config import ArxRecipe, ArxTask, validate
from .arx_data import ArxBatch, graph_sha
from .checkpoint import encode
from .config import canonical
from .single_train.weights import decode_state

_FIXED = frozenset({'valid', 'indices', 'edge_valid'})


def state_sha(state: Mapping[str, Tensor]) -> str:
    digest = sha256()
    for name, tensor in sorted(state.items()):
        cpu = tensor.detach().cpu().contiguous()
        if not bool(torch.isfinite(cpu).all()):
            raise ValueError('ARX_STATE_NONFINITE')
        header = canonical(dict(name=name, dtype=str(cpu.dtype), shape=list(cpu.shape)))
        digest.update(header.encode())
        digest.update(b'\0' + cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _seeded_model(wiring: Any, seed: int) -> nn.Module:
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        return ArxNet(wiring)


def _optimizer_binding(model: nn.Module, optimizer: Any) -> tuple[Any, ...]:
    """Observe identities and moments, never serialize/restore an optimizer."""
    def signature(value: Any) -> Any:
        if isinstance(value, Tensor):
            return (id(value), state_sha({'value': value}))
        if isinstance(value, dict):
            return tuple((id(k) if isinstance(k, Tensor) else k, signature(v))
                         for k, v in value.items())
        if isinstance(value, (tuple, list)):
            return tuple(signature(v) for v in value)
        return value
    return (id(model), id(optimizer), tuple((n, id(p)) for n, p in model.named_parameters()),
            tuple(tuple(id(p) for p in g['params']) for g in optimizer.param_groups),
            signature(optimizer.state), tuple(signature({k: v for k, v in g.items()
                if k != 'params'}) for g in optimizer.param_groups))


class ArxRuntime:
    def __init__(self, recipe: ArxRecipe, task: ArxTask, mode: str,
                 device: str, check: Callable[[], None]) -> None:
        validate(recipe)
        if task not in recipe.tasks or mode not in recipe.modes:
            raise ValueError('ARX_RUNTIME_IDENTITY')
        self.recipe, self.task, self.mode, self._check = recipe, task, mode, check
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda') or torch.get_default_dtype() != torch.float32:
            raise ValueError('ARX_REQUIRES_FP32')
        wiring = build_wiring(cast(Cipher, task.cipher), task.rounds, cast(Mode, mode))
        # Independent canonical public values, not a clone of possibly polluted live buffers.
        self._approved = {name: torch.tensor(getattr(wiring, name), dtype=(
            torch.long if name == 'indices' else torch.bool)) for name in _FIXED}
        check()
        self.model = _seeded_model(wiring, recipe.seeds.init).to(self.device, dtype=torch.float32)
        self._fixed_check()
        o = recipe.optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=.001, betas=o.betas,
            eps=o.eps, weight_decay=o.weight_decay, amsgrad=o.amsgrad)
        self._last_completed_update: tuple[int, float | None] = (0, None)
        self.last_completed_prediction = 0
        self._failed = False
        self._metadata: dict[str, str] = {}
        self._binding: str | None = None
        self._loaded: dict[str, Any] | None = None
        self._frozen: dict[str, Any] | None = None
        self._live: tuple[Any, ...] | None = None
        check()

    def _fixed_check(self) -> None:
        live = self.model.state_dict()
        if any(name not in live or live[name].dtype != value.dtype
               or not torch.equal(live[name].detach().cpu(), value)
               for name, value in self._approved.items()):
            raise ValueError('ARX_FIXED_BUFFER')

    def _sync(self) -> None:
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def prepare(self, batch: ArxBatch) -> tuple[Tensor, Tensor]:
        if batch.task != self.task or batch.namespace != self.recipe.namespace:
            raise ValueError('ARX_BATCH_IDENTITY')
        self._check()
        return (torch.tensor(batch.bits(), dtype=torch.float32, device=self.device),
                torch.tensor(batch.labels, dtype=torch.float32, device=self.device))

    @property
    def last_completed_update(self) -> tuple[int, float | None]:
        return self._last_completed_update

    def update(self, x: Tensor, y: Tensor, lr: float, resources: Any) -> float:
        if self._failed or self._loaded is not None or self._frozen is not None:
            raise ValueError('ARX_UPDATE_ORDER')
        steps = self._last_completed_update[0]
        self.model.train()
        try:
            self.optimizer.zero_grad(set_to_none=True)
            self._check()
            for group in self.optimizer.param_groups:
                group['lr'] = lr
            resources.reserve('forward_rows', len(y))
            logits = self.model(x)
            self._sync()
            resources.complete('forward_rows', len(y))
            if (not isinstance(logits, Tensor) or logits.shape != y.shape
                    or logits.dtype != torch.float32 or y.dtype != torch.float32
                    or y.ndim != 2 or y.shape[1] != 1 or len(y) == 0
                    or not bool(torch.isfinite(logits).all())
                    or not bool(((y == 0.) | (y == 1.)).all())):
                raise ValueError('ARX_FORWARD_INVALID')
            self._check()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='mean')
            if loss.dtype != torch.float32 or not bool(torch.isfinite(loss)):
                raise ValueError('ARX_LOSS_INVALID')
            cast(Any, loss).backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self._check()
            self.optimizer.step()
            self._sync()
            self._last_completed_update = (steps + 1, None)
            value = float(loss.detach().cpu())
            if not math.isfinite(value):
                raise ValueError('ARX_LOSS_INVALID')
            self._last_completed_update = (steps + 1, value)
            self._check()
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

    def predict(self, x: Tensor) -> Any:
        if self._frozen is not None:
            self.assert_frozen()
        self._check()
        self.model.eval()
        with torch.inference_mode():
            logits = self.model(x)
            self._sync()
            # Owner can charge synchronized work even if conversion/assert/check fails.
            self.last_completed_prediction += len(x)
            value = logits.detach().cpu().numpy().astype(np.float64)
        if self._frozen is not None:
            self.assert_frozen()
        self._check()
        return value

    def _identity(self, metadata: dict[str, Any]) -> dict[str, Any]:
        try:
            fields = {'schema', 'method', 'run_id', 'namespace', 'recipe', 'source',
                      'task', 'mode', 'graph_sha256', 'panels', 'epoch', 'dev_bce'}
            source, panels = metadata['source'], metadata['panels']
            _source(source)
            if (set(metadata) != fields or type(metadata['schema']) is not int
                    or metadata['schema'] != 1 or metadata['method'] != self.recipe.method
                    or metadata['run_id'] != self.recipe.run_id
                    or metadata['namespace'] != self.recipe.namespace
                    or canonical(metadata['recipe']) != canonical(self.recipe.to_dict())
                    or canonical(metadata['task']) != canonical(self.task.to_dict())
                    or metadata['mode'] != self.mode
                    or metadata['graph_sha256'] != graph_sha(self.task, self.mode)
                    or type(source) is not dict or not source
                    or any(type(k) is not str or not k for k in source)
                    or type(panels) is not dict or set(panels) != {'train', 'dev'}
                    or any(type(v) is not str or re.fullmatch('[a-f0-9]{64}', v) is None
                           for v in [*source.values(), *panels.values()])
                    or type(metadata['epoch']) is not int
                    or not 1 <= metadata['epoch'] <= self.recipe.training.epochs
                    or type(metadata['dev_bce']) not in (float, int)
                    or not math.isfinite(metadata['dev_bce']) or metadata['dev_bce'] < 0):
                raise ValueError
            binding = canonical({k: v for k, v in metadata.items()
                                 if k not in ('epoch', 'dev_bce')})
            if self._binding is not None and self._binding != binding:
                raise ValueError
            self._binding = binding
            return deepcopy(metadata)
        except (KeyError, TypeError, ValueError):
            raise ValueError('ARX_CHECKPOINT_IDENTITY') from None

    def checkpoint(self, metadata: dict[str, Any]) -> bytes:
        if self._failed or self._loaded is not None:
            raise ValueError('ARX_CHECKPOINT_ORDER')
        metadata = self._identity(metadata)
        self._fixed_check()
        raw = encode(metadata, self.model.state_dict())
        self._metadata[canonical(metadata)] = sha256(raw).hexdigest()
        return raw

    def reload_live(self, raw: bytes, metadata: dict[str, Any]) -> dict[str, Any]:
        if self._loaded is not None or self._frozen is not None:
            raise ValueError('ARX_RELOAD_ORDER')
        metadata = self._identity(metadata)
        if self._metadata.get(canonical(metadata)) != sha256(raw).hexdigest():
            raise ValueError('ARX_CHECKPOINT_BINDING')
        self._check()
        self._fixed_check()
        template = {n: t.detach().cpu().clone() for n, t in self.model.state_dict().items()}
        template.update({n: t.clone() for n, t in self._approved.items()})
        state = decode_state(raw, lambda: metadata, template, _FIXED)
        before = _optimizer_binding(self.model, self.optimizer)
        live = self.model.state_dict()
        with torch.no_grad():
            for name, target in live.items():
                target.copy_(state[name])
        if before != _optimizer_binding(self.model, self.optimizer):
            raise ValueError('ARX_LIVE_BINDING_CHANGED')
        digest = state_sha(state)
        if state_sha(self.model.state_dict()) != digest:
            raise ValueError('ARX_LIVE_RELOAD_FAILED')
        self._live = before
        self._loaded = dict(state_sha256=digest, checkpoint_sha256=sha256(raw).hexdigest(),
                            metadata=metadata, reloaded=True)
        self._check()
        return deepcopy(self._loaded)

    def freeze(self) -> dict[str, Any]:
        if self._frozen is not None:
            self.assert_frozen()
            return deepcopy(self._frozen)
        if self._loaded is None or self._live != _optimizer_binding(self.model, self.optimizer):
            raise ValueError('ARX_FREEZE_REQUIRES_RELOAD')
        if state_sha(self.model.state_dict()) != self._loaded['state_sha256']:
            raise ValueError('ARX_FREEZE_STATE_CHANGED')
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self.model.eval()
        self._frozen = dict(self._loaded, frozen=True, eval=True)
        self.assert_frozen()
        return deepcopy(self._frozen)

    def assert_frozen(self) -> None:
        if (self._frozen is None or any(m.training for m in self.model.modules())
                or any(p.requires_grad or p.grad is not None for p in self.model.parameters())
                or self._live != _optimizer_binding(self.model, self.optimizer)
                or state_sha(self.model.state_dict()) != self._frozen['state_sha256']):
            raise ValueError('ARX_FROZEN_STATE_CHANGED')
        self._fixed_check()
