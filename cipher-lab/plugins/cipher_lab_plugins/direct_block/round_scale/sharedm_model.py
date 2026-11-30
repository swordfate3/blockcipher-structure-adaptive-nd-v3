"""Two public Shared-M gathers on SIMON's 32-bit state and a single-logit head."""
from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cipher_lab.models.shared_m.components import GeometryStem, Residual
from cipher_lab.models.shared_m.spec import SharedMSpec

from .sharedm_config import CHANNELS, HEAD_HIDDEN, KERNELS, NORM_GROUPS, WORD_OFFSETS

_WIDTH = 32
_WORD_BITS = 16
_SPEC = SharedMSpec(CHANNELS, CHANNELS, NORM_GROUPS, KERNELS, HEAD_HIDDEN, 16)


def _nibble_table() -> Tensor:
    rows = []
    for i in range(_WIDTH):
        block, bit = divmod(i, 4)
        rows.append([
            4 * (block + db) + bit + di
            if 0 <= block + db < _WIDTH // 4 and 0 <= bit + di < 4 else _WIDTH
            for db in (-1, 0, 1) for di in (-1, 0, 1)
        ])
    return torch.tensor(rows, dtype=torch.long)


def _word_table() -> Tensor:
    rows = []
    for i in range(_WIDTH):
        word, bit = divmod(i, _WORD_BITS)
        rows.append([word * _WORD_BITS + (bit + offset) % _WORD_BITS for offset in WORD_OFFSETS]
                    + [i ^ _WORD_BITS])
    return torch.tensor(rows, dtype=torch.long)


class SharedBitPredictor(nn.Module):
    nibble_indices: Tensor
    word_indices: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('nibble_indices', _nibble_table())
        self.register_buffer('word_indices', _word_table())
        self.nibble = GeometryStem('nibble', _SPEC).network
        self.word = GeometryStem('word', _SPEC).network
        self.word.load_state_dict(self.nibble.state_dict())
        self.suffix = nn.Sequential(*(Residual(k, CHANNELS, NORM_GROUPS) for k in KERNELS))
        features = CHANNELS * _WIDTH
        self.base = nn.Linear(features, 1)
        self.residual = nn.Sequential(nn.Linear(features, HEAD_HIDDEN), nn.ReLU(),
                                      nn.Linear(HEAD_HIDDEN, 1))
        last = cast(nn.Linear, self.residual[-1])
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    @staticmethod
    def _features(padded: Tensor, indices: Tensor, network: nn.Sequential) -> Tensor:
        gathered = padded[:, indices].transpose(1, 2)
        # Keep the shared stem's 27-channel interface: plaintext then two zero channels.
        return cast(Tensor, network(F.pad(gathered, (0, 0, 0, 18))))

    def forward(self, bits: Tensor) -> Tensor:
        if (bits.ndim != 2 or bits.shape[1] != _WIDTH or not len(bits)
                or bits.dtype != torch.float32 or bits.device != self.word_indices.device):
            raise ValueError('expected same-device nonempty FP32 plaintext rows with 32 columns')
        padded = F.pad(bits, (0, 1))
        nibble = self._features(padded, self.nibble_indices, self.nibble)
        word = self._features(padded, self.word_indices, self.word)
        hidden = cast(Tensor, self.suffix((nibble + word) * .5)).flatten(1)
        return cast(Tensor, self.base(hidden) + self.residual(hidden))


def build(seed: int) -> SharedBitPredictor:
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        return SharedBitPredictor()
