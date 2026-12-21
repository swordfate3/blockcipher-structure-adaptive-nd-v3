"""LSB-to-MSB two-lane LSTM over the MSB0 C_8 block; CPU-only FP32 construction."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from . import config

_INPUT_BITS = 64
_TOKEN_BITS = 2


class InverseSpeckLSTM(nn.Module):
    """Read C_8 from both 32-bit lanes LSB-first; emit 64 S_7 logits."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(_TOKEN_BITS, 300, num_layers=2, batch_first=True, dropout=0.0,
                            device='cpu', dtype=torch.float32)
        self.head = nn.Linear(300, 64, device='cpu', dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        if (inputs.ndim != 2 or inputs.shape[1] != _INPUT_BITS
                or inputs.dtype != torch.float32):
            raise ValueError('inverse SPECK LSTM expects FP32 inputs shaped [N, 64]')
        # token[t, lane] = C_8[32 * lane + (31 - t)]: the lane's LSB enters first,
        # aligning recurrence direction with the inverse modular-subtraction borrow.
        sequence = inputs.reshape(inputs.shape[0], _TOKEN_BITS, 32).transpose(1, 2)
        sequence = sequence.flip(dims=(1,)).contiguous()
        _, (hidden, _) = self.lstm(sequence)
        logits: Tensor = self.head(hidden[-1])
        return logits


def build(seed: int = config.INIT_SEED) -> InverseSpeckLSTM:
    """Construct a fresh, natively initialized FP32 model without advancing the caller's RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError('invalid public initialization seed')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        network = InverseSpeckLSTM()
    total = sum(p.numel() for p in network.parameters())
    trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
    if total != config.PARAMETERS or trainable != config.PARAMETERS:
        raise ValueError('unexpected inverse SPECK parameter count')
    return network
