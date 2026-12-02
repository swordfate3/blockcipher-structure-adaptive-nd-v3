"""Width-300 recurrent models taking all MSB0 plaintext bits as FP32 inputs."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from ..present_kimura import model as present_kimura
from .geometry import wiring_indices

_TOKENS = 16
_WIDTH = 300


def _lstm(input_size: int, depth: int) -> nn.LSTM:
    return nn.LSTM(input_size, _WIDTH, num_layers=depth, batch_first=True,
                   dropout=0., device='cpu', dtype=torch.float32)


def _plaintext_sequence(inputs: Tensor, lanes: int) -> Tensor:
    width = _TOKENS * lanes
    if inputs.ndim != 2 or inputs.shape[1] != width or inputs.dtype != torch.float32:
        raise ValueError(f'routed LSTM expects FP32 inputs shaped [N, {width}]')
    if lanes == 4:
        return inputs.reshape(inputs.shape[0], _TOKENS, lanes)
    # Input columns are all high-word bits followed by all low-word bits.
    return inputs.reshape(inputs.shape[0], lanes, _TOKENS).transpose(1, 2).contiguous()


class _SimonBaseline(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = _lstm(2, 6)
        self.head = nn.Linear(_WIDTH, 32, device='cpu', dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        _, (hidden, _) = self.lstm(_plaintext_sequence(inputs, 2))
        logits: Tensor = self.head(hidden[-1])
        return logits


class _PresentRoute(nn.Module):
    indices: Tensor

    def __init__(self, gather: tuple[int, ...]) -> None:
        super().__init__()
        self.register_buffer('indices', torch.tensor(gather, dtype=torch.long, device='cpu'),
                             persistent=False)

    def forward(self, states: Tensor) -> Tensor:
        # reshape also handles the time-major backing of batch_first LSTM output.
        laneblocks = states.reshape(states.shape[0], 64, 75)
        return laneblocks.index_select(1, self.indices).reshape_as(states)


class _SimonRoute(nn.Module):
    indices: Tensor

    def __init__(self, gathers: tuple[tuple[int, ...], ...]) -> None:
        super().__init__()
        flat = [source for row in gathers for source in row]
        self.register_buffer('indices', torch.tensor(flat, dtype=torch.long, device='cpu'),
                             persistent=False)
        self.mix = nn.Linear(3 * 150, 150, device='cpu', dtype=torch.float32)

    def forward(self, states: Tensor) -> Tensor:
        high, low = torch.split(states, 150, dim=-1)
        rotated = high.index_select(1, self.indices)
        rot1, rot8, rot2 = torch.split(rotated, _TOKENS, dim=1)
        # The fixed scale amplifies the product of bounded LSTM outputs.
        product = 4.0 * (rot1 * rot8)
        mixed_high = self.mix(torch.cat((low, product, rot2), dim=-1))
        return torch.cat((mixed_high, high), dim=-1)


class _StructuredLSTM(nn.Module):
    def __init__(self, cipher: str, gathers: tuple[tuple[int, ...], ...], *,
                 residual: bool) -> None:
        super().__init__()
        self._residual = residual
        self.lanes = 4 if cipher == 'present' else 2
        self.blocks = nn.ModuleList([_lstm(self.lanes, 2), _lstm(_WIDTH, 2), _lstm(_WIDTH, 2)])
        # Both bridges use the same table. SIMON's two mixing layers learn independently.
        self.routes = nn.ModuleList([
            _PresentRoute(gathers[0]) if cipher == 'present' else _SimonRoute(gathers)
            for _ in range(2)
        ])
        self.head = nn.Linear(_WIDTH, _TOKENS * self.lanes, device='cpu', dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        first, _ = self.blocks[0](_plaintext_sequence(inputs, self.lanes))
        second, _ = self.blocks[1](self.routes[0](first))
        final_inputs = self.routes[1](second)
        _, (hidden, _) = self.blocks[2](final_inputs)
        readout = hidden[-1]
        if self._residual:
            readout = readout + final_inputs[:, -1, :]
        logits: Tensor = self.head(readout)
        return logits


def build(cipher: str, arm: str, seed: int, *, residual: bool = False) -> nn.Module:
    """Initialize a fresh CPU FP32 model, preserving the caller's RNG state.

    The fixed residual is available only for routed PRESENT.
    """
    gathers = wiring_indices(cipher, arm)
    if residual and (cipher, arm) != ('present', 'routed'):
        raise ValueError('residual requires the PRESENT routed LSTM')
    if cipher == 'present' and arm == 'baseline':
        return present_kimura.build(seed, layers=6, width=_WIDTH)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        if arm == 'baseline':
            return _SimonBaseline()
        return _StructuredLSTM(cipher, gathers, residual=residual)
