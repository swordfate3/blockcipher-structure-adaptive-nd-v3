"""Single-pair capacity control with one raw or fixed-window input stem."""
from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn

from cipher_lab.models.shared_m.components import Residual, SharedReadout
from cipher_lab.models.shared_m.spec import SharedMSpec
from cipher_lab.representations.input import validate_bits
from cipher_lab.representations.neighborhoods import gather_neighborhood


class RawCapacityResNet(nn.Module):
    indices: Tensor

    def __init__(self, spec: SharedMSpec, *, channels_in: int,
                 table: tuple[tuple[int, ...], ...] | None) -> None:
        super().__init__()
        if (type(channels_in) is not int or channels_in not in (3, 27)
                or (channels_in == 3) != (table is None)):
            raise ValueError('expected raw 3 channels or window 27 channels')
        if not isinstance(spec, SharedMSpec) or spec.channels != 96:
            raise ValueError('expected 96-channel SharedMSpec')
        if table is not None:
            if (not isinstance(table, tuple) or len(table) != 64
                    or any(not isinstance(row, tuple) or len(row) != 9 for row in table)
                    or any(type(index) is not int or not 0 <= index <= 64
                           for row in table for index in row)):
                raise ValueError('expected a 64x9 integer table in [0,64]')
            self.indices = nn.Buffer(torch.tensor(table, dtype=torch.int64))
        self.channels_in = channels_in
        self.stem = nn.Sequential(
            nn.Conv1d(channels_in, 96, 1, bias=True), nn.GroupNorm(spec.norm_groups, 96), nn.ReLU(),
            nn.Conv1d(96, 96, 1, bias=True), nn.GroupNorm(spec.norm_groups, 96), nn.ReLU(),
        )
        self.suffix = nn.Sequential(
            *(Residual(k, 96, spec.norm_groups) for k in spec.suffix_kernels))
        self.readout = SharedReadout(spec, block_bits=64, pair_count=1)
        # Reinitialise ONLY the new stem. The shared suffix keeps exactly the
        # construction-time initialisation SharedM gives it. (The readout's zero-initialised
        # final layer is a Linear, so it was never matched by a Conv/GroupNorm pass; the
        # real exposure was the shared residual suffix.) Re-initialising shared weights
        # would add a training-condition difference beyond the intended input-path change.
        for module in self.stem.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, bits: Tensor) -> Tensor:
        validate_bits(bits, pair_count=1)
        if bits.dtype != torch.float32 or bits.device != self.stem[0].weight.device:
            raise ValueError('expected same-device FP32 bits')
        raw = bits[:, 0]
        channels = torch.cat((raw, (raw[:, :1] != raw[:, 1:]).to(raw.dtype)), dim=1)
        if self.channels_in == 27:
            channels = gather_neighborhood(channels.unsqueeze(1), self.indices, pair_count=1)
        hidden = self.suffix(self.stem(channels))
        logits = cast(Tensor, self.readout(hidden.unsqueeze(1)))
        if logits.shape != (len(bits), 1) or not bool(torch.isfinite(logits).all()):
            raise ValueError('model produced nonfinite or invalid logits')
        return logits
