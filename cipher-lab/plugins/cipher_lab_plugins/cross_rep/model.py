"""Unified lightweight 1D-ResNet backbone for cross-representation comparisons.

All input shapes share an identical 3-block GroupNorm residual trunk (74,880
parameters) and 512->64->1 readout (32,897 parameters). A 1x1 projection keeps
the flattened position-major feature dimension constant at 512 across L=64/32/16.
"""
from __future__ import annotations

from hashlib import sha256
from json import dumps
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from cipher_lab.models.shared_m.components import Residual

TRUNK_CHANNELS = 64
NORM_GROUPS = 8
TRUNK_BLOCKS = 3
PROJECTION_FLAT = 512
HEAD_HIDDEN = 64
MLP_STEM_DIM = 96
MLP_HIDDEN_DIM = 128
MLP_TRUNK_BLOCKS = 2
DBITNET_BASE_FILTERS = 32
DBITNET_ADD_FILTERS = 16
DBITNET_HEAD_DIMS: tuple[int, int, int] = (256, 256, 64)
ALLOWED_INPUT_SHAPES: frozenset[tuple[int, int]] = frozenset({
    (2, 64),
    (3, 64),
    (6, 32),
    (7, 32),
    (12, 16),
    (3, 128),
    (12, 32),
})


def _validate_seed(seed: object) -> int:
    if type(seed) is not int or seed < 0 or seed >= 1 << 63:
        raise ValueError('UNIFIED_REP_SEED')
    return seed


def _init_module(module: nn.Module, generator: torch.Generator) -> None:
    for layer in module.modules():
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight, generator=generator)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, (nn.GroupNorm, nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)
            if isinstance(layer, nn.BatchNorm1d):
                if layer.running_mean is not None:
                    layer.running_mean.zero_()
                if layer.running_var is not None:
                    layer.running_var.fill_(1.0)
                if layer.num_batches_tracked is not None:
                    layer.num_batches_tracked.zero_()


def _parameters_digest(named_parameters: list[tuple[str, nn.Parameter]]) -> str:
    digest = sha256()
    for name, parameter in named_parameters:
        if parameter.device.type != 'cpu':
            raise ValueError('UNIFIED_REP_CPU_REQUIRED')
        value = parameter.detach().contiguous().numpy()
        if not parameter.requires_grad or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('UNIFIED_REP_INVALID_STATE')
        header = dumps([name, list(value.shape), str(value.dtype)], separators=(',', ':'))
        digest.update(header.encode('ascii'))
        digest.update(value.tobytes())
    return digest.hexdigest()


class UnifiedRepResNet(nn.Module):
    """Lightweight 1D-ResNet with constant flattened readout dimension (512)."""

    def __init__(
        self,
        *,
        channels_in: int,
        length: int,
        projection_flat: int = PROJECTION_FLAT,
    ) -> None:
        if (type(channels_in) is not int or type(length) is not int
                or type(projection_flat) is not int or projection_flat not in (512, 1024)
                or (channels_in, length) not in ALLOWED_INPUT_SHAPES):
            raise ValueError('UNIFIED_REP_SHAPE')
        channels_proj = projection_flat // length
        if channels_proj * length != projection_flat or channels_proj % NORM_GROUPS != 0:
            raise ValueError('UNIFIED_REP_SHAPE')
        super().__init__()
        self.channels_in = channels_in
        self.length = length
        self.channels_proj = channels_proj
        self.projection_flat = projection_flat
        self.stem = nn.Sequential(
            nn.Conv1d(channels_in, TRUNK_CHANNELS, 1, bias=True),
            nn.GroupNorm(NORM_GROUPS, TRUNK_CHANNELS),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            *(Residual(3, TRUNK_CHANNELS, NORM_GROUPS) for _ in range(TRUNK_BLOCKS))
        )
        self.projection = nn.Sequential(
            nn.Conv1d(TRUNK_CHANNELS, channels_proj, 1, bias=True),
            nn.GroupNorm(NORM_GROUPS, channels_proj),
            nn.ReLU(),
        )
        self.readout = nn.Sequential(
            nn.Linear(projection_flat, HEAD_HIDDEN, bias=True),
            nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, 1, bias=True),
        )

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def initialize_paired(self, *, shared_seed: int, adapter_seed: int) -> None:
        """Deterministically initialize trunk+readout with shared_seed and adapters separately."""
        shared = _validate_seed(shared_seed)
        adapter = _validate_seed(adapter_seed)
        shared_gen = torch.Generator(device='cpu').manual_seed(shared)
        adapter_gen = torch.Generator(device='cpu').manual_seed(adapter)
        with torch.no_grad():
            _init_module(self.trunk, shared_gen)
            _init_module(self.readout, shared_gen)
            _init_module(self.stem, adapter_gen)
            _init_module(self.projection, adapter_gen)

    def trunk_readout_sha256(self) -> str:
        """SHA-256 over CPU FP32 parameters of trunk and readout (107,777 params)."""
        items = [
            *(('trunk.' + name, param) for name, param in self.trunk.named_parameters()),
            *(('readout.' + name, param) for name, param in self.readout.named_parameters()),
        ]
        return _parameters_digest(items)

    def all_parameters_sha256(self) -> str:
        """SHA-256 over all CPU FP32 trainable parameters."""
        return _parameters_digest(list(self.named_parameters()))

    def forward(self, features: Tensor) -> Tensor:
        weight = cast(Tensor, self.stem[0].weight)
        if (features.layout != torch.strided or features.dtype != torch.float32
                or features.device != weight.device or features.ndim != 3
                or features.shape[0] < 1
                or features.shape[1:] != (self.channels_in, self.length)):
            raise ValueError(
                f'expected dense FP32 [B,{self.channels_in},{self.length}] on model device'
            )
        hidden = self.projection(self.trunk(self.stem(features)))
        flat = hidden.transpose(1, 2).reshape(features.shape[0], self.projection_flat)
        logits = cast(Tensor, self.readout(flat))
        if logits.shape != (features.shape[0], 1) or not bool(torch.isfinite(logits).all()):
            raise ValueError('model produced nonfinite or invalid logits')
        return logits


class _MLPResidual(nn.Module):
    """Pre-act/post-act two-layer residual MLP block without spatial locality."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width, bias=True),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Linear(width, width, bias=True),
            nn.LayerNorm(width),
        )
        self.act = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.act(x + self.layers(x)))


class UnifiedRepMLP(nn.Module):
    """Parameter-matched permutation-symmetric MLP control (~107K params)."""

    def __init__(self, *, channels_in: int, length: int) -> None:
        if (type(channels_in) is not int or type(length) is not int
                or (channels_in, length) not in ALLOWED_INPUT_SHAPES):
            raise ValueError('UNIFIED_REP_SHAPE')
        super().__init__()
        self.channels_in = channels_in
        self.length = length
        self.input_dim = channels_in * length
        self.stem = nn.Sequential(
            nn.Linear(self.input_dim, MLP_STEM_DIM, bias=True),
            nn.LayerNorm(MLP_STEM_DIM),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(MLP_STEM_DIM, MLP_HIDDEN_DIM, bias=True),
            nn.LayerNorm(MLP_HIDDEN_DIM),
            nn.ReLU(),
            *(_MLPResidual(MLP_HIDDEN_DIM) for _ in range(MLP_TRUNK_BLOCKS)),
        )
        self.readout = nn.Sequential(
            nn.Linear(MLP_HIDDEN_DIM, HEAD_HIDDEN, bias=True),
            nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, 1, bias=True),
        )

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def initialize_paired(self, *, shared_seed: int, adapter_seed: int) -> None:
        """Deterministically initialize trunk+readout with shared_seed and stem separately."""
        shared = _validate_seed(shared_seed)
        adapter = _validate_seed(adapter_seed)
        shared_gen = torch.Generator(device='cpu').manual_seed(shared)
        adapter_gen = torch.Generator(device='cpu').manual_seed(adapter)
        with torch.no_grad():
            _init_module(self.trunk, shared_gen)
            _init_module(self.readout, shared_gen)
            _init_module(self.stem, adapter_gen)

    def trunk_readout_sha256(self) -> str:
        """SHA-256 over CPU FP32 parameters of trunk and readout (88,065 params)."""
        items = [
            *(('trunk.' + name, param) for name, param in self.trunk.named_parameters()),
            *(('readout.' + name, param) for name, param in self.readout.named_parameters()),
        ]
        return _parameters_digest(items)

    def all_parameters_sha256(self) -> str:
        """SHA-256 over all CPU FP32 trainable parameters."""
        return _parameters_digest(list(self.named_parameters()))

    def forward(self, features: Tensor) -> Tensor:
        weight = cast(Tensor, self.stem[0].weight)
        if (features.layout != torch.strided or features.dtype != torch.float32
                or features.device != weight.device or features.ndim != 3
                or features.shape[0] < 1
                or features.shape[1:] != (self.channels_in, self.length)):
            raise ValueError(
                f'expected dense FP32 [B,{self.channels_in},{self.length}] on model device'
            )
        flat = features.reshape(features.shape[0], self.input_dim)
        logits = cast(Tensor, self.readout(self.trunk(self.stem(flat))))
        if logits.shape != (features.shape[0], 1) or not bool(torch.isfinite(logits).all()):
            raise ValueError('model produced nonfinite or invalid logits')
        return logits


def dbitnet_effective_shape(channels_in: int, length: int) -> tuple[int, int]:
    """Map raw R0 [2,64] to native Bellini et al. (ToSC 2023) [1,128]; keep multi-channel shapes."""
    if (channels_in, length) == (2, 64):
        return (1, 128)
    return (channels_in, length)


def dbitnet_dilation_rates(length: int) -> tuple[int, ...]:
    """Determine DBitNet dilation rates identically to Crypto-TII/AutoND/dbitnet.py."""
    rates: list[int] = []
    cur = length
    while cur >= 8:
        rates.append(cur // 2 - 1)
        cur //= 2
    return tuple(rates)


class _DBitNetBlock(nn.Module):
    """Single wide-narrow dilated residual block from Bellini et al. (ToSC 2023)."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__()
        self.wide = nn.Sequential(
            nn.Conv1d(
                in_channels, out_channels, kernel_size=2, dilation=dilation, padding=0, bias=True
            ),
            nn.ReLU(),
            nn.BatchNorm1d(out_channels),
        )
        self.narrow = nn.Conv1d(
            out_channels, out_channels, kernel_size=2, dilation=1, padding=0, bias=True
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        h = self.wide(x)
        h_pad = nn.functional.pad(h, (1, 0))
        out = torch.relu(self.narrow(h_pad))
        return cast(Tensor, self.bn2(out + h))


class UnifiedRepDBitNet(nn.Module):
    """Faithful PyTorch DBitNet (Bellini et al., ToSC 2023) with shared readout initialization.

    - Native R0 [2,64] is flattened to [1,128] with dilation rates [63,31,15,7,3] (387,777 params).
    - Multi-channel representations keep [C_in, L] with automatic dilation rates:
      [3,64]->[31,15,7,3] (296,193 params), [6,32]->[15,7,3] (223,713 params),
      [12,16]->[7,3] (168,417 params).
    - The 256->256->64->1 readout tail (82,945 params) is shared-seed initialized across all arms.
    """

    def __init__(self, *, channels_in: int, length: int) -> None:
        if (type(channels_in) is not int or type(length) is not int
                or (channels_in, length) not in ALLOWED_INPUT_SHAPES):
            raise ValueError('UNIFIED_REP_SHAPE')
        super().__init__()
        self.channels_in = channels_in
        self.length = length
        eff_c, eff_l = dbitnet_effective_shape(channels_in, length)
        self.effective_channels = eff_c
        self.effective_length = eff_l
        self.dilation_rates = dbitnet_dilation_rates(eff_l)
        if not self.dilation_rates:
            raise ValueError('UNIFIED_REP_SHAPE')

        blocks: list[_DBitNetBlock] = []
        in_c = eff_c
        out_c = DBITNET_BASE_FILTERS
        cur_len = eff_l
        for rate in self.dilation_rates:
            blocks.append(_DBitNetBlock(in_c, out_c, rate))
            cur_len -= rate
            in_c = out_c
            out_c += DBITNET_ADD_FILTERS
        if cur_len < 1:
            raise ValueError('UNIFIED_REP_SHAPE')
        self.blocks = nn.Sequential(*blocks)
        self.flat_dim = cur_len * in_c
        d1, d2, d3 = DBITNET_HEAD_DIMS
        self.proj_head = nn.Sequential(
            nn.Linear(self.flat_dim, d1, bias=True),
            nn.BatchNorm1d(d1),
            nn.ReLU(),
        )
        self.readout = nn.Sequential(
            nn.Linear(d1, d2, bias=True),
            nn.BatchNorm1d(d2),
            nn.ReLU(),
            nn.Linear(d2, d3, bias=True),
            nn.BatchNorm1d(d3),
            nn.ReLU(),
            nn.Linear(d3, 1, bias=True),
        )

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def initialize_paired(self, *, shared_seed: int, adapter_seed: int) -> None:
        """Initialize shared readout tail with shared_seed and blocks+proj_head separately."""
        shared = _validate_seed(shared_seed)
        adapter = _validate_seed(adapter_seed)
        shared_gen = torch.Generator(device='cpu').manual_seed(shared)
        adapter_gen = torch.Generator(device='cpu').manual_seed(adapter)
        with torch.no_grad():
            _init_module(self.readout, shared_gen)
            _init_module(self.blocks, adapter_gen)
            _init_module(self.proj_head, adapter_gen)

    def trunk_readout_sha256(self) -> str:
        """SHA-256 over CPU FP32 parameters of shared readout tail (82,945 params)."""
        items = [('readout.' + name, param) for name, param in self.readout.named_parameters()]
        return _parameters_digest(items)

    def all_parameters_sha256(self) -> str:
        """SHA-256 over all CPU FP32 trainable parameters."""
        return _parameters_digest(list(self.named_parameters()))

    def forward(self, features: Tensor) -> Tensor:
        weight = cast(Tensor, self.proj_head[0].weight)
        if (features.layout != torch.strided or features.dtype != torch.float32
                or features.device != weight.device or features.ndim != 3
                or features.shape[0] < 1
                or features.shape[1:] != (self.channels_in, self.length)):
            raise ValueError(
                f'expected dense FP32 [B,{self.channels_in},{self.length}] on model device'
            )
        x = features.reshape(features.shape[0], self.effective_channels, self.effective_length)
        x = (x - 0.5) / 0.5
        hidden = self.blocks(x)
        flat = hidden.reshape(features.shape[0], self.flat_dim)
        logits = cast(Tensor, self.readout(self.proj_head(flat)))
        if logits.shape != (features.shape[0], 1) or not bool(torch.isfinite(logits).all()):
            raise ValueError('model produced nonfinite or invalid logits')
        return logits


UnifiedRepModel = UnifiedRepResNet | UnifiedRepMLP | UnifiedRepDBitNet
