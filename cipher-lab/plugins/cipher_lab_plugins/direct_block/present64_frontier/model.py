"""PRESENT Shared-M backbone adapted from one pair logit to 64 bit logits."""
from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn

from cipher_lab.models.shared_m.components import GeometryStem
from cipher_lab.models.shared_m.system import SharedM
from cipher_lab.representations.neighborhoods import gather_neighborhood

from ...innovation1.config import Recipe, Seeds
from ...innovation1.models import construct
from ...innovation1.present_card_fresh.layout import NIBBLE_RULE, verified_card
from ...innovation1.present_card_fresh.present_public import PRESENT_P_LAYER


class Predictor(nn.Module):
    def __init__(self, shared: SharedM) -> None:
        super().__init__()
        self.nibble = cast(GeometryStem, shared.stems['nibble'])
        self.word = cast(GeometryStem, shared.stems['word'])
        indices = self.nibble.indices
        table = verified_card(PRESENT_P_LAYER, NIBBLE_RULE,
                              model_default=tuple(tuple(row) for row in indices.tolist()))
        indices.copy_(torch.tensor(table, dtype=torch.long))
        self.nibble.relation_projection.requires_grad_(False)
        self.word.relation_projection.requires_grad_(False)
        self.suffix = shared.suffix
        self.channels = shared.spec.channels
        hidden = shared.spec.head_hidden
        self.base = nn.Linear(self.channels * 64, 64)
        self.residual = nn.Sequential(shared.readout.residual[0], nn.ReLU(), nn.Linear(hidden, 64))
        last = cast(nn.Linear, self.residual[-1])
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, bits: Tensor) -> Tensor:
        if bits.ndim != 2 or bits.shape[1] != 64 or not len(bits) or bits.dtype != torch.float32:
            raise ValueError('expected nonempty FP32 plaintext rows with 64 columns')
        # The old gather accepts four slots. Flatten them before any network operation.
        raw = nn.functional.pad(bits[:, None, :], (0, 0, 0, 2, 0, (-len(bits)) % 4))
        slots = raw.reshape(-1, 4, 3, 64)
        nibble = cast(Tensor, self.nibble.network(
            gather_neighborhood(slots, self.nibble.indices)[:len(bits)]))
        word = cast(Tensor, self.word.network(
            gather_neighborhood(slots, self.word.indices)[:len(bits)]))
        hidden = cast(Tensor, self.suffix((nibble + word) * .5)).flatten(1)
        return cast(Tensor, self.base(hidden) + self.residual(hidden))


def build(seed: int) -> Predictor:
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        original = cast(SharedM, construct(Recipe(seeds=Seeds(init=seed)), 'M-best'))
        return Predictor(original)
