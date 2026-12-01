"""Kimura LSTM reconstruction over four consecutive MSB0 bits per step."""
from __future__ import annotations

from functools import partial

import torch
from torch import Tensor, nn

from ..cube_compare.engine import OptimizerFactory, TorchEngine
from .config import CHECKPOINT_BYTES

_BLOCK_BITS = 64
_NIBBLE_BITS = 4


class _KimuraLSTM(nn.Module):
    def __init__(self, *, layers: int, width: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(_NIBBLE_BITS, width, num_layers=layers, batch_first=True,
                            dropout=0., device='cpu', dtype=torch.float32)
        self.head = nn.Linear(width, _BLOCK_BITS, device='cpu', dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != _BLOCK_BITS or inputs.dtype != torch.float32:
            raise ValueError('Kimura LSTM expects FP32 inputs shaped [N, 64]')
        sequence = inputs.reshape(inputs.shape[0], _BLOCK_BITS // _NIBBLE_BITS, _NIBBLE_BITS)
        _, (hidden, _) = self.lstm(sequence)
        logits: Tensor = self.head(hidden[-1])
        return logits


def build(seed: int, *, layers: int, width: int) -> nn.Module:
    """Construct a fresh, natively initialized FP32 model without advancing the caller's RNG."""
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        return _KimuraLSTM(layers=layers, width=width)


def make_engine(
    seed: int, *, layers: int, width: int, optimizer: str, lr: float,
    device: torch.device, identity: str, checkpoint_bytes: int = CHECKPOINT_BYTES,
) -> TorchEngine:
    """Build the dense BCE runtime with the recipe's optimizer and no clipping."""
    name = optimizer.lower()
    factory: OptimizerFactory
    if name == 'adam':
        factory = partial(torch.optim.Adam, lr=lr, betas=(.9, .999), eps=1e-7,
                          weight_decay=0., foreach=False, fused=False)
    elif name == 'rmsprop':
        factory = partial(torch.optim.RMSprop, lr=lr, alpha=.9, eps=1e-7, weight_decay=0.,
                          momentum=0., centered=False, foreach=False)
    else:
        raise ValueError('invalid Kimura optimizer')
    return TorchEngine(build(seed, layers=layers, width=width), device, identity=identity,
                       width=_BLOCK_BITS, optimizer_factory=factory, clip=None,
                       checkpoint_bytes=checkpoint_bytes)
