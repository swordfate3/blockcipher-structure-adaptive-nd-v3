"""MSB0 checks on artificial words and construction-only model checks."""
from __future__ import annotations

from random import Random

import pytest
import torch
from torch import nn


def _bits(word: int) -> list[int]:
    return [int(bit) for bit in f'{word:032b}']


@pytest.mark.parametrize('rotations', [(1, 8, 2), (0, 5, 1)])
def test_single_bits_and_random_words(rotations: tuple[int, int, int]) -> None:
    from cipher_lab.representations.feistel_pair import features

    def rol(x: int, n: int) -> int:
        return ((x << n) | (x >> (32 - n))) & 0xffffffff

    def f(x: int) -> int:
        a, b, c = rotations
        return (rol(x, a) & rol(x, b)) ^ rol(x, c)

    rng = Random(42)
    rows = [1 << i for i in range(128)] + [rng.getrandbits(128) for _ in range(32)]
    bits = torch.tensor([[int(b) for b in f'{x:0128b}'] for x in rows],
                        dtype=torch.float32).reshape(-1, 1, 2, 64)
    original = bits.clone()
    for mode in ('A', 'B', 'C'):
        expected = []
        for row in rows:
            left, right, other_left, other_right = (
                (row >> shift) & 0xffffffff for shift in (96, 64, 32, 0))
            delta = (left ^ f(right)) ^ (other_left ^ f(other_right))
            last = {'A': 0, 'B': delta, 'C': rol(delta, 16)}[mode]
            expected.append([_bits(x) for x in (left, right, other_left, other_right,
                                                left ^ other_left, right ^ other_right, last)])
        actual = features(bits, rotations, mode)
        assert actual.shape == (len(rows), 7, 32) and actual.dtype == torch.float32
        assert torch.equal(actual, torch.tensor(expected, dtype=torch.float32))
        assert torch.equal(bits, original)


def test_invalid_features() -> None:
    from cipher_lab.representations.feistel_pair import features

    bits = torch.zeros(1, 1, 2, 64)
    for bad in (bits[:0], bits[:, 0], bits.repeat(1, 4, 1, 1), bits[..., :-1],
                bits.double(), bits.bool(), bits + .5, bits + float('nan')):
        with pytest.raises(ValueError):
            features(bad, (1, 8, 2), 'A')
    with pytest.raises(ValueError):
        features(bits, (1, 8, 2), 'D')
    for rotations in ((True, 8, 2), (-1, 5, 1), (0, 32, 1)):
        with pytest.raises(ValueError):
            features(bits, rotations, 'B')


def test_static_model() -> None:
    from cipher_lab.models.dedicated.speck_resnet import _Residual
    from cipher_lab.models.feistel_pair import FeistelPairResNet

    with torch.device('meta'):
        model = FeistelPairResNet()
    assert sum(p.numel() for p in model.parameters()) == 85_121
    assert len(model.residual) == 3 and all(type(m) is _Residual for m in model.residual)
    assert [tuple(m.weight.shape) for m in model.modules() if isinstance(m, nn.Conv1d)] == (
        [(32, 7, 1)] + [(32, 32, 3)] * 6)
    assert [type(m) for m in model.head] == [nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear]
    assert [tuple(m.weight.shape) for m in model.head if isinstance(m, nn.Linear)] == [
        (64, 1024), (1, 64)]
