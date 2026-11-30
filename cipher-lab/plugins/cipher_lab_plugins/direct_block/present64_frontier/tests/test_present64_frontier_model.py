from __future__ import annotations

import hashlib
import struct
from typing import cast

import torch
from cipher_lab_plugins.direct_block.present64_frontier import model
from torch import nn


def test_public_wiring_and_output() -> None:
    predictor = model.build(71)
    nibble = predictor.nibble
    assert nibble.indices.shape == (64, 9)
    digest = hashlib.sha256(struct.pack('<576q', *nibble.indices.flatten().tolist())).hexdigest()
    assert digest == 'e3d8578406b90440c74f938c2cb110e12160b8a8342fae18ecb2a5dea0d4f4ae'
    assert tuple(nibble.indices[17].tolist()) == (0, 16, 32, 1, 17, 33, 2, 18, 34)
    assert not cast(nn.Linear, predictor.residual[-1]).weight.any()
    assert not cast(nn.Linear, predictor.residual[-1]).bias.any()
    assert predictor.base.out_features == 64
    assert all(torch.equal(x, y) for x, y in zip(predictor.state_dict().values(),
               model.build(71).state_dict().values(), strict=True))
    captured: list[torch.Tensor] = []

    class Stem(nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.value = value

        def forward(self, raw: torch.Tensor) -> torch.Tensor:
            captured.append(raw)
            return raw.new_full((len(raw), 96, 64), self.value)

    class Head(nn.Module):
        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            assert hidden.shape[1] == 96 * 64
            return hidden[:, :64]

    nibble.network = nn.Sequential(Stem(1.))
    predictor.word.network = nn.Sequential(Stem(3.))
    predictor.suffix = nn.Sequential(nn.Identity())
    predictor._modules['base'] = Head()
    predictor.residual = nn.Sequential(Head())
    bits = torch.zeros((3, 64), dtype=torch.float32)
    bits[1] = 1
    actual = predictor(bits)
    assert actual.shape == (3, 64) and (actual == 4).all()
    gathered, word = captured
    assert word.shape == gathered.shape == (3, 27, 64)
    assert gathered[1, 4, 17] == 1 and gathered[0, 4, 17] == 0
    assert not gathered[:, 9:].any() and not word[:, 9:].any()
