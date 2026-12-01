"""Bind the fixed SPECK word gather and generic nibble stem to one new M."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from typing import Any, cast

import torch
from torch import Tensor, nn

from cipher_lab.models.shared_m.router import Route
from cipher_lab.representations.speck import speck_word_table
from cipher_lab.representations.tasks import public_features

from ..config import Task, canonical
from .config import SLOT, FourSingleRecipe
from .interleave_runtime import fixed_word_nibble_route
from .models import SinglePairM, build, load_live_state
from .runtime import Runtime
from .speck_config import NIBBLE_BUFFER, WORD_BUFFER, expected_tables


class SpeckM(SinglePairM):
    extra_fixed_buffers = frozenset({WORD_BUFFER})

    def __init__(self, shared: nn.Module) -> None:
        super().__init__(shared)
        self.register_buffer(WORD_BUFFER, torch.tensor(speck_word_table(), dtype=torch.int64))
        self.read_tables()

    def _route(self, public: Tensor) -> Route:
        if not torch.equal(public, public.new_tensor(public_features('SPECK'))):
            raise ValueError('SPECK_PUBLIC_CARD')
        return fixed_word_nibble_route(public)

    def _word(self, public: Tensor) -> Callable[[Tensor, Tensor], Tensor]:
        return lambda raw, channel: self._gather(raw, channel, self.get_buffer(WORD_BUFFER),
                                                stem_name='word')

    def read_tables(self) -> dict[str, dict[str, dict[str, str]]]:
        result: dict[str, dict[str, dict[str, str]]] = {'SPECK': {}}
        for branch, name in (('word', WORD_BUFFER), ('nibble', NIBBLE_BUFFER)):
            table = self.get_buffer(name)
            if table.dtype != torch.int64 or table.shape != (64, 9):
                raise ValueError('SPECK_READ_TABLE')
            digest = sha256(table.detach().cpu().numpy().astype('<i8').tobytes()).hexdigest()
            result['SPECK'][branch] = dict(buffer=name, sha256=digest)
        if result != expected_tables():
            raise ValueError('SPECK_READ_TABLE')
        return result


class SpeckRuntime(Runtime):
    def __init__(self, recipe: FourSingleRecipe, check: Callable[[], None]) -> None:
        self.construction_counts: dict[str, int | None] = dict(
            models=0, initializations=0, adam=0)
        super().__init__(recipe, check)
        if (set(self.models) != {SLOT} or set(self.optimizers) != {SLOT}
                or self.construction_counts != dict(models=1, initializations=1, adam=1)):
            raise ValueError('RUNTIME_CONSTRUCTION')

    def _build(self) -> SinglePairM:
        before = self.construction_counts['models']
        self.construction_counts.update(models=None, initializations=None)
        model = build(self.contract, SpeckM)
        count = None if before is None else before + 1
        self.construction_counts.update(models=count, initializations=count)
        return model

    def add_adam(self, slot: str) -> None:
        before = self.construction_counts['adam']
        self.construction_counts['adam'] = None
        super().add_adam(slot)
        self.construction_counts['adam'] = None if before is None else before + 1

    def read_tables(self) -> dict[str, dict[str, dict[str, str]]]:
        return cast(SpeckM, self.models[SLOT]).read_tables()

    def select_task(self, task: Task) -> None:
        from .speck_curriculum_config import SpeckCurriculumRecipe

        if (not isinstance(self.contract, SpeckCurriculumRecipe)
                or task not in tuple(s.task for s in self.contract.stages)
                or len(self.public) != 1):
            raise ValueError('STAGE_TASK')
        card = next(iter(self.public.values()))
        self.public = {task: card}
        self.current_task = task

    def reload_live(self, slot: str, raw: bytes, metadata: dict[str, Any]) -> dict[str, Any]:
        if slot != SLOT or set(self.models) != {SLOT} or set(self.optimizers) != {SLOT}:
            raise ValueError('LIVE_RELOAD_BINDING')
        model, optimizer = self.models[SLOT], self.optimizers[SLOT]
        before = _live_binding(model, optimizer)
        load_live_state(cast(SinglePairM, model), raw, metadata)
        after = _live_binding(model, optimizer)
        if (self.models[SLOT] is not model or self.optimizers[SLOT] is not optimizer
                or before != after):
            raise ValueError('LIVE_RELOAD_MUTATED_OPTIMIZER')
        model.eval()
        return dict(model_preserved=self.models[SLOT] is model,
            optimizer_preserved=self.optimizers[SLOT] is optimizer and before == after,
            optimizer_rebuilt=self.optimizers[SLOT] is not optimizer,
            optimizer_rewound=before['signature'] != after['signature'],
            parameter_bindings_preserved=before['bindings'] == after['bindings'],
            optimizer_signature_before=before['signature'],
            optimizer_signature_after=after['signature'],
            parameters_with_state=before['with_state'],
            parameters_without_state=before['without_state'])


def _live_binding(model: nn.Module, optimizer: Any) -> dict[str, Any]:
    """Identity AND value proof, without state_dict/load_state_dict or state insertion."""
    parameters = tuple(model.parameters())
    indices = {id(p): i for i, p in enumerate(parameters)}
    bindings = tuple(tuple(id(p) for p in g['params']) for g in optimizer.param_groups)
    if (len(indices) != len(parameters)
            or sorted(p for group in bindings for p in group) != sorted(indices)
            or any(id(p) not in indices for p in optimizer.state)):
        raise ValueError('LIVE_RELOAD_BINDING')

    def value(item: Any) -> Any:
        if isinstance(item, Tensor):
            cpu = item.detach().cpu().contiguous()
            return dict(tensor_id=id(item), shape=list(cpu.shape), dtype=str(cpu.dtype),
                device=str(item.device), bytes_sha256=sha256(
                    cpu.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
        if type(item) is dict:
            return [[value(k), value(v)] for k, v in item.items()]
        if isinstance(item, (list, tuple)):
            return [value(v) for v in item]
        if item is None or type(item) in (str, int, float, bool):
            return item
        raise ValueError('LIVE_OPTIMIZER_STATE')

    state = [[indices[id(p)], id(entry), value(entry)] for p, entry in optimizer.state.items()]
    groups = [[id(g), id(g['params']), value({k: v for k, v in g.items() if k != 'params'})]
              for g in optimizer.param_groups]
    signature = sha256(canonical(dict(state_id=id(optimizer.state), state=state,
        groups_id=id(optimizer.param_groups), groups=groups)).encode('ascii')).hexdigest()
    return dict(model_id=id(model), optimizer_id=id(optimizer),
                parameters=tuple(id(p) for p in parameters), bindings=bindings,
                signature=signature, with_state=len(optimizer.state),
                without_state=len(parameters) - len(optimizer.state))
