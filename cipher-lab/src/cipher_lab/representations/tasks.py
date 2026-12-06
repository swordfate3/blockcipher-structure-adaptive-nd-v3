"""Public13 structural constants, with the supported families owned by Task1.

Card order: ARX, Feistel, SPN, block/128, key/128, word/32, branches/16,
Sbox/8, three rotations/32, permutation, MixColumns. Never task rounds/diff.
"""
from __future__ import annotations

import torch
from torch import Tensor

from cipher_lab.representations.card_m import LEA_CARD, LED_CARD
from cipher_lab.training_config import TASK_FAMILIES

# word, branches, ARX, Feistel, SPN, Sbox, rotations, permutation, MixColumns.
# This table owns only structure, NOT a second task declaration/rounds list.
_STRUCTURE = {
    "SIMECK": (32, 2, 0, 1, 0, 0, (0, 5, 1), 0, 0),
    "PRESENT": (4, 16, 0, 0, 1, 4, (0, 0, 0), 1, 0),
    "SIMON": (32, 2, 0, 1, 0, 0, (1, 8, 2), 0, 0),
    "SKINNY": (4, 16, 0, 0, 1, 4, (0, 0, 0), 0, 1),
}


_SPECK = (1., 0., 0., .5, 1., 1., .125, 0., 8 / 32, 3 / 32, 0., 0., 0.)


def public_features(cipher: str) -> tuple[float, ...]:
    """Exactly one reviewed structural card; accepts no sample/label metadata."""
    if cipher == 'LEA':
        return LEA_CARD
    if cipher == 'LED':
        return LED_CARD
    if cipher == 'SPECK':
        return _SPECK
    family = next((family for family in TASK_FAMILIES if family.cipher == cipher), None)
    if family is None:
        raise ValueError("unsupported public family")
    word, branches, arx, feistel, spn, sbox, rotations, permutation, mix = _STRUCTURE[cipher]
    return (float(arx), float(feistel), float(spn), family.block_bits / 128,
            family.key_bits / 128, word / 32, branches / 16, sbox / 8,
            *(rotation / 32 for rotation in rotations), float(permutation), float(mix))


def validate_public(public: Tensor) -> None:
    """Reject batch cards, nonfinite values and even near-cards (no rounding)."""
    if (not isinstance(public, Tensor) or public.layout != torch.strided
            or public.shape != (13,) or not public.is_floating_point()
            or not bool(torch.isfinite(public).all())):
        raise ValueError("one finite floating public structure vector [13] required")
    cards = torch.tensor([*(public_features(f.cipher) for f in TASK_FAMILIES),
                          _SPECK, LEA_CARD, LED_CARD],
                         dtype=torch.float64, device=public.device)
    if not bool((cards == public.to(torch.float64)).all(dim=1).any()):
        raise ValueError("unreviewed public card")


def validate_rounds(public: Tensor, rounds: int) -> None:
    """Public rounds are representation context, never a fourteenth router input."""
    validate_public(public)
    if torch.equal(public.double(), public.new_tensor(LEA_CARD, dtype=torch.float64)):
        maximum = 24
    elif torch.equal(public.double(), public.new_tensor(LED_CARD, dtype=torch.float64)):
        maximum = 48
    else:
        maximum = 27 if bool(public[0] == 1) else next(
            f.max_rounds for f in TASK_FAMILIES if torch.equal(
                public.double(), public.new_tensor(public_features(f.cipher), dtype=torch.float64)))
    if type(rounds) is not int or not 1 <= rounds <= maximum:
        raise ValueError("unsupported public rounds for family")
