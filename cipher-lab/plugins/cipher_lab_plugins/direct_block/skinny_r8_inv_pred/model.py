"""Four 16-bit MixColumns-column LSTM over the MSB0 C_8 nibble state; CPU FP32."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from . import config

_INPUT_BITS = 64
_TOKENS = 4
_TOKEN_BITS = 16


class InverseSkinnyLSTM(nn.Module):
    """Read C_8 as four column tokens; emit 64 S_7 logits from all column outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(_TOKEN_BITS, 300, num_layers=2, batch_first=True, dropout=0.0,
                            device='cpu', dtype=torch.float32)
        self.head = nn.Linear(4 * 300, 64, device='cpu', dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        if (inputs.ndim != 2 or inputs.shape[1] != _INPUT_BITS
                or inputs.dtype != torch.float32):
            raise ValueError('inverse SKINNY LSTM expects FP32 inputs shaped [N, 64]')
        # Row-major 4x4 nibble matrix; the final MixColumns mixes each column's
        # four nibbles only, so token[col] = nibbles {col, 4+col, 8+col, 12+col}.
        n = inputs.shape[0]
        sequence = inputs.reshape(n, 4, 4, 4).permute(0, 2, 1, 3).reshape(n, _TOKENS,
                                                                          _TOKEN_BITS)
        sequence = sequence.contiguous()
        output, _ = self.lstm(sequence)
        logits: Tensor = self.head(output.reshape(n, 4 * 300))
        return logits


def build(seed: int = config.INIT_SEED) -> InverseSkinnyLSTM:
    """Construct a fresh, natively initialized FP32 model without advancing the caller's RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError('invalid public initialization seed')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        network = InverseSkinnyLSTM()
    total = sum(p.numel() for p in network.parameters())
    trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
    if total != config.PARAMETERS or trainable != config.PARAMETERS:
        raise ValueError('unexpected inverse SKINNY parameter count')
    return network
