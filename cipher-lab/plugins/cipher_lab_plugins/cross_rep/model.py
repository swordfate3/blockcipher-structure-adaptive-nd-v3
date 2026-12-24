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
        elif isinstance(layer, (nn.GroupNorm, nn.LayerNorm)):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)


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


UnifiedRepModel = UnifiedRepResNet | UnifiedRepMLP
