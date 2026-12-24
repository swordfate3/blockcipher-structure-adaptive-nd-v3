"""Single-pair MSB0 word channels with an optional public difference."""
from __future__ import annotations

import torch
from torch import Tensor

from cipher_lab.representations.input import validate_bits


def features(bits: Tensor, rotations: tuple[int, int, int], mode: str) -> Tensor:
    """Map FP32 [B,1,2,64] to [B,7,32]; the last word is zero, D or ROL16(D)."""
    validate_bits(bits, pair_count=1)
    if bits.dtype != torch.float32:
        raise ValueError('expected FP32 bits')
    if (type(rotations) is not tuple or len(rotations) != 3
            or any(type(n) is not int or not 0 <= n < 32 for n in rotations)):
        raise ValueError('expected three 32-bit rotation offsets')
    if mode not in ('A', 'B', 'C'):
        raise ValueError('expected mode A, B or C')

    def f(x: Tensor) -> Tensor:
        # MSB0: rotating a word left moves bits toward smaller indices.
        a, b, c = rotations
        return (torch.roll(x, -a, -1) & torch.roll(x, -b, -1)) ^ torch.roll(x, -c, -1)

    left, right, other_left, other_right = bits.bool().reshape(-1, 4, 32).unbind(1)
    dl, dr = left ^ other_left, right ^ other_right
    if mode == 'A':
        last = torch.zeros_like(dl)
    else:
        last = dl ^ f(right) ^ f(other_right)
        if mode == 'C':
            last = torch.roll(last, -16, -1)
    return torch.stack((left, right, other_left, other_right, dl, dr, last), dim=1).float()
