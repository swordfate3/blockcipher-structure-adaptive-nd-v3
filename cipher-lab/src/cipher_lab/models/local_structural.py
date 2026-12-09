"""A single local and repeated public-structure residual graph for one pair."""
from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from cipher_lab.representations.input import validate_bits
from cipher_lab.representations.public_views import ViewBuffers, apply_compiled_view, compile_view
from cipher_lab.representations.structural_layout import StructuralLayout, validate_layout

FIXED_STRUCTURAL_BUFFERS = frozenset(('word_indices', 'structure_indices', *ViewBuffers._fields))


def gather_hidden(hidden: Tensor, word_indices: Tensor, structure_indices: Tensor) -> Tensor:
    """Read ordered slots of the same hidden state, with a fresh zero at anchor 64."""
    rows, channels, anchors = hidden.shape
    padded = torch.cat((hidden, hidden.new_zeros((rows, channels, 1))), dim=-1)
    # [N,C,anchor,slot] -> [N,C,slot,anchor] -> [N,C*9,anchor].
    word = padded[..., word_indices].transpose(-1, -2).reshape(rows, channels * 9, anchors)
    structure = padded[..., structure_indices].transpose(-1, -2).reshape(
        rows, channels * 9, anchors)
    return torch.cat((word, structure), dim=1)


def _conv_norm_relu(in_channels: int, out_channels: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2),
                         nn.GroupNorm(8, out_channels), nn.ReLU())


class _StructureBranch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.reduce = _conv_norm_relu(1728, 32, 1)
        self.expand = _conv_norm_relu(32, 96, 1)

    def forward(self, hidden: Tensor, word: Tensor, structure: Tensor) -> Tensor:
        return cast(Tensor, self.expand(self.reduce(gather_hidden(hidden, word, structure))))


class _Block(nn.Module):
    def __init__(self, kernel: int) -> None:
        super().__init__()
        self.local = _conv_norm_relu(96, 96, kernel)
        self.structure = _StructureBranch()
        self.fusion = nn.Conv1d(192, 96, 1, bias=False)
        self.activation = nn.ReLU()

    def forward(self, hidden: Tensor, word: Tensor, structure: Tensor) -> Tensor:
        local = self.local(hidden)
        if self.training:
            structured = checkpoint(self.structure, hidden, word, structure,
                                    use_reentrant=False, preserve_rng_state=False)
        else:
            structured = self.structure(hidden, word, structure)
        fused = self.fusion(torch.cat((local, structured), dim=1))
        return cast(Tensor, self.activation(hidden + fused))


class LocalStructural(nn.Module):
    word_indices: Tensor
    structure_indices: Tensor
    view_mix_sources: Tensor
    view_mix_masks: Tensor
    view_permutation: Tensor
    view_constants: Tensor
    view_substitution_mask: Tensor
    view_sbox: Tensor

    def __init__(self, layout: StructuralLayout) -> None:
        validate_layout(layout)
        super().__init__()
        self.register_buffer('word_indices', torch.tensor(layout.word, dtype=torch.long))
        self.register_buffer('structure_indices', torch.tensor(layout.structure, dtype=torch.long))
        for name, value in zip(ViewBuffers._fields, compile_view(layout.view), strict=True):
            self.register_buffer(name, value)
        self.stem = _conv_norm_relu(3, 96, 1)
        self.blocks = nn.ModuleList(_Block(kernel) for kernel in (3, 5, 7, 9, 11))
        self.head = nn.Sequential(nn.Flatten(start_dim=1), nn.Linear(6144, 64), nn.ReLU(),
                                  nn.Linear(64, 1))
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, bits: Tensor) -> Tensor:
        validate_bits(bits, pair_count=1)
        if bits.dtype != torch.float32 or bits.device != self.word_indices.device:
            raise ValueError('expected same-device FP32 bits')
        raw = apply_compiled_view(bits, ViewBuffers(
            self.view_mix_sources, self.view_mix_masks, self.view_permutation,
            self.view_constants, self.view_substitution_mask, self.view_sbox))[:, 0]
        channels = torch.cat((raw, (raw[:, :1] != raw[:, 1:]).to(raw.dtype)), dim=1)
        hidden = self.stem(channels)
        for block in self.blocks:
            hidden = block(hidden, self.word_indices, self.structure_indices)
        return cast(Tensor, self.head(hidden))


def initialized_local_structural(layout: StructuralLayout, *, seed: int) -> LocalStructural:
    """Construct with a scoped CPU seed, restoring the caller's RNG state."""
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
        return LocalStructural(layout)
