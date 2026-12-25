"""Self-contained Innovation 1 dual backbones with paired initialization.

``FlexibleUnifiedRepResNet`` keeps a constant flattened readout dimension
``projection_flat = 8 * block_bits`` (512 for 64-bit, 1024 for 128-bit) across
all representation shapes. ``FlexibleUnifiedRepMLP`` is the parameter-matched
permutation-symmetric counterfactual control. Both expose deterministic paired
initialization and a SHA-256 digest over ``trunk + readout`` parameters only,
so different representation adapters share bit-identical trunk/readout weights.
"""

from __future__ import annotations

import hashlib
import json
from typing import cast

import torch
from torch import Tensor, nn

TRUNK_CHANNELS = 64
NORM_GROUPS = 8
TRUNK_BLOCKS = 3
HEAD_HIDDEN = 64
MLP_STEM_DIM = 96
MLP_HIDDEN_DIM = 128
MLP_TRUNK_BLOCKS = 2


class ResidualBlock1D(nn.Module):
    """Two-layer k=3 GroupNorm residual block with identity skip connection."""

    def __init__(
        self,
        channels: int = 64,
        groups: int = 8,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive int")
        if type(groups) is not int or groups < 1 or channels % groups != 0:
            raise ValueError("groups must divide channels")
        if type(kernel_size) is not int or kernel_size < 1:
            raise ValueError("kernel_size must be a positive int")
        padding = kernel_size // 2
        self.network = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, bias=True),
            nn.GroupNorm(groups, channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, bias=True),
            nn.GroupNorm(groups, channels),
            nn.ReLU(),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs + cast(Tensor, self.network(inputs))


class ResidualLinear(nn.Module):
    """LayerNorm residual MLP block without spatial locality."""

    def __init__(self, width: int = 128) -> None:
        super().__init__()
        if type(width) is not int or width < 1:
            raise ValueError("width must be a positive int")
        self.layers = nn.Sequential(
            nn.Linear(width, width, bias=True),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Linear(width, width, bias=True),
            nn.LayerNorm(width),
        )
        self.act = nn.ReLU()

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.act(inputs + cast(Tensor, self.layers(inputs))))


def _validate_seed(seed: int) -> int:
    if type(seed) is not int or seed < 0 or seed >= 1 << 63:
        raise ValueError("seed must be a non-negative 63-bit integer")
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


def _require_cpu_fp32(module: nn.Module) -> None:
    for parameter in module.parameters():
        if parameter.device.type != "cpu":
            raise ValueError("paired initialization requires CPU parameters")
        if parameter.dtype != torch.float32:
            raise ValueError("paired initialization requires FP32 parameters")


def _parameters_digest(items: list[tuple[str, nn.Parameter]]) -> str:
    digest = hashlib.sha256()
    for name, parameter in items:
        if parameter.device.type != "cpu":
            raise ValueError("trunk_readout_sha256 requires CPU parameters")
        if parameter.dtype != torch.float32:
            raise ValueError("trunk_readout_sha256 requires FP32 parameters")
        value = parameter.detach().contiguous().numpy()
        if not bool(torch.isfinite(parameter).all()):
            raise ValueError("trunk_readout_sha256 requires finite parameters")
        header = json.dumps(
            [name, list(parameter.shape), "float32"], separators=(",", ":")
        )
        digest.update(header.encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def _resolve_projection_shape(
    *, length: int, block_bits: int
) -> tuple[int, int]:
    """Return ``(pooled_length, channels_proj)`` for the ResNet projection.

    The preferred path keeps ``length`` unchanged whenever
    ``projection_flat % length == 0`` and the projected channel count is a
    multiple of the 8 GroupNorm groups. Non-standard lengths fall back to the
    largest divisor of ``block_bits`` not exceeding ``length`` (so
    ``channels_proj = 8 * (block_bits // pooled_length)`` is always divisible
    by 8), with ``nn.AdaptiveAvgPool1d`` applied to reach that length.
    """

    projection_flat = 8 * block_bits
    if length >= 1 and projection_flat % length == 0:
        channels_proj = projection_flat // length
        if channels_proj % NORM_GROUPS == 0:
            return length, channels_proj
    fallback = 1
    for divisor in range(1, block_bits + 1):
        if block_bits % divisor == 0 and divisor <= length and divisor > fallback:
            fallback = divisor
    channels_proj = projection_flat // fallback
    if channels_proj * fallback != projection_flat or channels_proj % NORM_GROUPS != 0:
        raise ValueError("failed to resolve a legal projection shape")
    return fallback, channels_proj


class FlexibleUnifiedRepResNet(nn.Module):
    """Lightweight 1D-ResNet with constant flattened readout dimension."""

    def __init__(self, channels_in: int, length: int, block_bits: int) -> None:
        super().__init__()
        if type(channels_in) is not int or channels_in < 1:
            raise ValueError("channels_in must be a positive int")
        if type(length) is not int or length < 1:
            raise ValueError("length must be a positive int")
        if type(block_bits) is not int or block_bits < 1:
            raise ValueError("block_bits must be a positive int")
        self.channels_in = channels_in
        self.length = length
        self.block_bits = block_bits
        self.projection_flat = 8 * block_bits
        pooled_length, channels_proj = _resolve_projection_shape(
            length=length, block_bits=block_bits
        )
        self.pooled_length = pooled_length
        self.channels_proj = channels_proj
        self.stem = nn.Sequential(
            nn.Conv1d(channels_in, TRUNK_CHANNELS, 1, bias=True),
            nn.GroupNorm(NORM_GROUPS, TRUNK_CHANNELS),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            *(
                ResidualBlock1D(
                    channels=TRUNK_CHANNELS, groups=NORM_GROUPS, kernel_size=3
                )
                for _ in range(TRUNK_BLOCKS)
            )
        )
        self.projection = nn.Sequential(
            nn.Conv1d(TRUNK_CHANNELS, channels_proj, 1, bias=True),
            nn.GroupNorm(NORM_GROUPS, channels_proj),
            nn.ReLU(),
        )
        self.pool: nn.AdaptiveAvgPool1d | None = (
            nn.AdaptiveAvgPool1d(pooled_length) if pooled_length != length else None
        )
        self.readout = nn.Sequential(
            nn.Linear(self.projection_flat, HEAD_HIDDEN, bias=True),
            nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, 1, bias=True),
        )

    def parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))

    def initialize_paired(self, shared_seed: int, adapter_seed: int) -> None:
        shared = _validate_seed(shared_seed)
        adapter = _validate_seed(adapter_seed)
        _require_cpu_fp32(self)
        shared_gen = torch.Generator(device="cpu").manual_seed(shared)
        adapter_gen = torch.Generator(device="cpu").manual_seed(adapter)
        with torch.no_grad():
            _init_module(self.trunk, shared_gen)
            _init_module(self.readout, shared_gen)
            _init_module(self.stem, adapter_gen)
            _init_module(self.projection, adapter_gen)

    def trunk_readout_sha256(self) -> str:
        items: list[tuple[str, nn.Parameter]] = []
        items.extend(
            ("trunk." + name, parameter)
            for name, parameter in self.trunk.named_parameters()
        )
        items.extend(
            ("readout." + name, parameter)
            for name, parameter in self.readout.named_parameters()
        )
        return _parameters_digest(items)

    def forward(self, features: Tensor) -> Tensor:
        first_parameter = next(self.parameters())
        if (
            features.ndim != 3
            or features.shape[0] < 1
            or features.shape[1:] != (self.channels_in, self.length)
        ):
            raise ValueError(
                f"expected features [B, {self.channels_in}, {self.length}]"
            )
        if features.dtype != torch.float32 or features.device != first_parameter.device:
            raise ValueError("features must be FP32 on the model device")
        hidden = cast(Tensor, self.stem(features))
        hidden = cast(Tensor, self.trunk(hidden))
        hidden = cast(Tensor, self.projection(hidden))
        if self.pool is not None:
            hidden = cast(Tensor, self.pool(hidden))
        flat = hidden.transpose(1, 2).reshape(features.shape[0], self.projection_flat)
        logits = cast(Tensor, self.readout(flat))
        if logits.shape != (features.shape[0], 1) or not bool(
            torch.isfinite(logits).all()
        ):
            raise ValueError("model produced invalid logits")
        return logits


class FlexibleUnifiedRepMLP(nn.Module):
    """Parameter-matched permutation-symmetric MLP counterfactual control."""

    def __init__(self, channels_in: int, length: int, block_bits: int) -> None:
        super().__init__()
        if type(channels_in) is not int or channels_in < 1:
            raise ValueError("channels_in must be a positive int")
        if type(length) is not int or length < 1:
            raise ValueError("length must be a positive int")
        if type(block_bits) is not int or block_bits < 1:
            raise ValueError("block_bits must be a positive int")
        self.channels_in = channels_in
        self.length = length
        self.block_bits = block_bits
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
            *(
                ResidualLinear(MLP_HIDDEN_DIM) for _ in range(MLP_TRUNK_BLOCKS)
            ),
        )
        self.readout = nn.Sequential(
            nn.Linear(MLP_HIDDEN_DIM, HEAD_HIDDEN, bias=True),
            nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, 1, bias=True),
        )

    def parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))

    def initialize_paired(self, shared_seed: int, adapter_seed: int) -> None:
        shared = _validate_seed(shared_seed)
        adapter = _validate_seed(adapter_seed)
        _require_cpu_fp32(self)
        shared_gen = torch.Generator(device="cpu").manual_seed(shared)
        adapter_gen = torch.Generator(device="cpu").manual_seed(adapter)
        with torch.no_grad():
            _init_module(self.trunk, shared_gen)
            _init_module(self.readout, shared_gen)
            _init_module(self.stem, adapter_gen)

    def trunk_readout_sha256(self) -> str:
        items: list[tuple[str, nn.Parameter]] = []
        items.extend(
            ("trunk." + name, parameter)
            for name, parameter in self.trunk.named_parameters()
        )
        items.extend(
            ("readout." + name, parameter)
            for name, parameter in self.readout.named_parameters()
        )
        return _parameters_digest(items)

    def forward(self, features: Tensor) -> Tensor:
        first_parameter = next(self.parameters())
        if (
            features.ndim != 3
            or features.shape[0] < 1
            or features.shape[1:] != (self.channels_in, self.length)
        ):
            raise ValueError(
                f"expected features [B, {self.channels_in}, {self.length}]"
            )
        if features.dtype != torch.float32 or features.device != first_parameter.device:
            raise ValueError("features must be FP32 on the model device")
        flat = features.reshape(features.shape[0], self.input_dim)
        hidden = cast(Tensor, self.stem(flat))
        hidden = cast(Tensor, self.trunk(hidden))
        logits = cast(Tensor, self.readout(hidden))
        if logits.shape != (features.shape[0], 1) or not bool(
            torch.isfinite(logits).all()
        ):
            raise ValueError("model produced invalid logits")
        return logits
