"""Three two-layer width-300 LSTMs with two fixed inverse-P MSB0 routes; CPU FP32."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from . import config

_INPUT_BITS = 64
_TOKENS = 16
_TOKEN_BITS = 4
_ROUTE_GROUPS = 64
_ROUTE_WIDTH = 75
_INV_PRESENT_GATHER: tuple[int, ...] = tuple(16 * dest % 63 for dest in range(63)) + (63,)


class _PresentInvRoute(nn.Module):
    indices: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            'indices',
            torch.tensor(_INV_PRESENT_GATHER, dtype=torch.long, device='cpu'),
            persistent=False,
        )

    def forward(self, states: Tensor) -> Tensor:
        n = states.shape[0]
        blocks = states.reshape(n, _ROUTE_GROUPS, _ROUTE_WIDTH)
        return blocks.index_select(1, self.indices).reshape_as(states)


class InversePresentRoutedLSTM(nn.Module):
    """Read C_10 as 16 four-bit tokens; emit 64 S_target logits."""

    inv_gather: Tensor
    blocks: nn.ModuleList
    routes: nn.ModuleList
    head: nn.Linear

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            'inv_gather',
            torch.tensor(_INV_PRESENT_GATHER, dtype=torch.long, device='cpu'),
            persistent=False,
        )
        self.blocks = nn.ModuleList([
            nn.LSTM(_TOKEN_BITS, 300, num_layers=2, batch_first=True, dropout=0.0,
                    device='cpu', dtype=torch.float32),
            nn.LSTM(300, 300, num_layers=2, batch_first=True, dropout=0.0,
                    device='cpu', dtype=torch.float32),
            nn.LSTM(300, 300, num_layers=2, batch_first=True, dropout=0.0,
                    device='cpu', dtype=torch.float32),
        ])
        self.routes = nn.ModuleList([_PresentInvRoute(), _PresentInvRoute()])
        self.head = nn.Linear(300, 64, device='cpu', dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        if (inputs.ndim != 2 or inputs.shape[1] != _INPUT_BITS
                or inputs.dtype != torch.float32):
            raise ValueError('inverse PRESENT LSTM expects FP32 inputs shaped [N, 64]')
        n = inputs.shape[0]
        aligned = inputs.index_select(1, self.inv_gather).reshape(
            n, _TOKENS, _TOKEN_BITS
        ).contiguous()
        first, _ = self.blocks[0](aligned)
        second, _ = self.blocks[1](self.routes[0](first))
        final_inputs = self.routes[1](second)
        _, (hidden, _) = self.blocks[2](final_inputs)
        logits: Tensor = self.head(hidden[-1] + final_inputs[:, -1, :])
        return logits


def build(seed: int = config.INIT_SEED) -> InversePresentRoutedLSTM:
    """Construct a fresh, natively initialized FP32 model without advancing the caller's RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError('invalid public initialization seed')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        network = InversePresentRoutedLSTM()
    total = sum(p.numel() for p in network.parameters())
    trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
    if (config.PARAMETERS != 3_998_464 or total != config.PARAMETERS
            or trainable != config.PARAMETERS):
        raise ValueError('unexpected inverse PRESENT parameter count')
    return network
