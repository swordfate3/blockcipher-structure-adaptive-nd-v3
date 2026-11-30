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

from .config import SLOT
from .interleave_runtime import fixed_word_nibble_route
from .models import SinglePairM, build
from .runtime import Runtime
from .speck_config import NIBBLE_BUFFER, WORD_BUFFER, SpeckRecipe, expected_tables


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
    def _build(self) -> SinglePairM:
        return build(self.contract, SpeckM)

    def _initialize(self, model: SinglePairM,
                    check: Callable[[], None]) -> dict[str, Any] | None:
        recipe = cast(SpeckRecipe, self.contract)
        if recipe.initialization is None:
            return None
        from .speck_weights import load_initialization

        return load_initialization(model, recipe.initialization, check)

    def read_tables(self) -> dict[str, dict[str, dict[str, str]]]:
        return cast(SpeckM, self.models[SLOT]).read_tables()
