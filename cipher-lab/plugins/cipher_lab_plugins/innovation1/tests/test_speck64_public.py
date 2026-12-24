"""Guarded public-coordinate and invalid-input tests for the SPECK adapter."""
from hashlib import sha256
from struct import pack

import pytest
import torch

from cipher_lab.representations.input import InputRepresentation


def test_speck_coordinates_and_public_card() -> None:
    from cipher_lab.representations.neighborhoods import speck_word_table
    from cipher_lab.representations.tasks import public_features

    table = speck_word_table()
    assert len(table) == 64 and all(len(row) == 9 for row in table)
    assert table[0] == (0, 32, 24, 35, 25, 33, 26, 34, 64)
    assert table[17] == (17, 49, 9, 52, 10, 50, 11, 51, 16)
    assert table[31] == (31, 63, 23, 34, 64, 64, 64, 64, 30)
    assert table[49] == (49, 17, 9, 52, 10, 50, 11, 51, 16)
    assert table[63] == (63, 31, 23, 34, 64, 64, 64, 64, 30)
    assert sha256(pack('<576q', *(bit for row in table for bit in row))).hexdigest() == (
        'e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf')
    card = torch.tensor(public_features('SPECK'), dtype=torch.float64)
    assert card.tolist() == [1., 0., 0., .5, 1., 1., .125, 0., .25, .09375, 0., 0., 0.]
    bits = torch.zeros(1, 4, 2, 64)
    bits[..., 0, 17] = 1
    with torch.no_grad():
        result = InputRepresentation()(bits, card, rounds=6)
        assert torch.equal(result.canonical, torch.cat((bits, bits[:, :, :1]), dim=2))
        assert result.channel.shape == (1, 4, 1, 64)
        assert torch.count_nonzero(result.channel).item() == 0
        wrong = card.clone()
        wrong[8] += 1e-10
        with pytest.raises(ValueError, match='unreviewed'):
            InputRepresentation()(bits, wrong, rounds=6)
        with pytest.raises(ValueError, match='rounds'):
            InputRepresentation()(bits, card, rounds=28)
    with pytest.raises(ValueError, match='unsupported'):
        public_features('speck')


def test_speck_rejects_invalid_arguments() -> None:
    from cipher_lab.ciphers.speck64 import encrypt_many

    for points, key, rounds in (
        ((), (0, 0, 0, 0), 6), ((True,), (0, 0, 0, 0), 6),
        ((1 << 64,), (0, 0, 0, 0), 6), ((0,), (0, 0, 0, 1 << 32), 6),
        ((0,), (0, 0, 0), 6), ((0,), (0, 0, 0, 0), True),
        ((0,), (0, 0, 0, 0), 0), ((0,), (0, 0, 0, 0), 28),
    ):
        with pytest.raises(ValueError):
            encrypt_many(points, key, rounds)
