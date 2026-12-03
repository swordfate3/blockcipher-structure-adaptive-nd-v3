"""Routed residual blocks for PRESENT transfer."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from ..routed_lstm.geometry import wiring_indices
from ..routed_lstm.model import _TOKENS, _WIDTH, _lstm, _plaintext_sequence, _PresentRoute

_LANES = 4
_PREFIX_BLOCKS = 3


class _RoutedResidual(nn.Module):
    def __init__(self, rounds: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            _lstm(_LANES if index == 0 else _WIDTH, 2) for index in range(rounds)
        )
        (gather,) = wiring_indices('present', 'routed')
        self.routes = nn.ModuleList(_PresentRoute(gather) for _ in range(rounds - 1))
        self.head = nn.Linear(_WIDTH, _TOKENS * _LANES, device='cpu', dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        sequence = _plaintext_sequence(inputs, _LANES)
        for index, route in enumerate(self.routes):
            output, _ = self.blocks[index](sequence)
            if index >= 2:
                output = output + sequence
            sequence = route(output)
        # Only the final token is needed at the readout, as in the original R3.
        _, (hidden, _) = self.blocks[-1](sequence)
        logits: Tensor = self.head(hidden[-1] + sequence[:, -1, :])
        return logits


def build(rounds: int, seed: int, *, prefix: Mapping[str, Tensor] | None = None,
          prefix_blocks: int = _PREFIX_BLOCKS) -> nn.Module:
    """Build a CPU FP32 model and optionally copy a strict prefix into fresh storage.

    R3–R5 retain the three-block default. R6 callers specify five blocks in both arms.
    """
    if (rounds, prefix_blocks) not in ((3, 3), (4, 3), (5, 3), (6, 5)):
        raise ValueError('unsupported rounds and prefix block count')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        model = _RoutedResidual(rounds)
    if prefix is not None:
        for index in range(prefix_blocks):
            namespace = f'blocks.{index}.'
            block_state = {
                name.removeprefix(namespace): tensor
                for name, tensor in prefix.items() if name.startswith(namespace)
            }
            model.blocks[index].load_state_dict(block_state, strict=True, assign=False)
    return model
