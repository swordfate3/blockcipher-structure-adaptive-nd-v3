from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from struct import pack
from typing import Any

import pytest


def test_tables_match_old_and_literal_direction() -> None:
    from cipher_lab_plugins.innovation1.four_single.structure_cards import verified_tables

    from cipher_lab.representations.card_m import generic_table
    from cipher_lab.representations.structural_layout import (
        layout_identity,
        present_layout,
        skinny_layout,
    )

    expected = verified_tables()
    for layout, key in ((present_layout(), 'PRESENT'), (skinny_layout(), 'SKINNY')):
        assert layout.word == generic_table('word')
        assert layout.structure == expected[key]
        identity = layout_identity(layout)
        for name in ('word', 'structure'):
            table = getattr(layout, name)
            assert identity[f'{name}_sha256'] == sha256(pack(
                '<576q', *(item for row in table for item in row))).hexdigest()
    # MSB0 q maps old 1,2,4,5,6 to 16,32,1,17,33 respectively.
    assert present_layout().structure[16] == (64, 64, 64, 0, 16, 32, 1, 17, 33)
    assert skinny_layout().structure[49] == (32, 33, 34, 48, 49, 50, 4, 5, 6)


def test_miswire_keeps_slot_invariants_and_changes_all_nonself_sources() -> None:
    from cipher_lab.representations.structural_layout import (
        layout_identity,
        present_layout,
        skinny_layout,
    )

    for build in (present_layout, skinny_layout):
        correct, wrong = build(), build(miswired=True)
        assert not correct.miswired and wrong.miswired
        assert correct.word == wrong.word and correct.view == wrong.view
        assert layout_identity(correct) != layout_identity(wrong)
        for i, (before, after) in enumerate(zip(correct.structure, wrong.structure, strict=True)):
            assert len(set(before)) == len(set(after))
            for j, k in zip(before, after, strict=True):
                if j in (i, 64):
                    assert j == k
                else:
                    assert 0 <= k < 64 and k not in (i, j)
                    assert (k - i - 1) % 64 == (((j - i) % 64) - 1 + 31) % 63
            assert [[a == b for a in before] for b in before] == [
                [a == b for a in after] for b in after]


def test_view_literals_and_frozen_values() -> None:
    from cipher_lab.representations.structural_layout import (
        identity_view,
        skinny_layout,
        skinny_view,
    )

    raw = identity_view()
    assert raw.mix_sources == tuple((i,) for i in range(16))
    assert raw.permutation == raw.sbox == tuple(range(16))
    assert raw.constants == (0,) * 16 and raw.substitution_mask == (False,) * 16
    view = skinny_view(8)
    assert skinny_layout().view == view
    assert view.mix_sources[4] == (8, 12, 4)
    assert view.permutation == (0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14)
    assert view.constants == (11, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0)
    assert view.substitution_mask == (False,) * 8 + (True,) * 8
    assert view.sbox == (3, 4, 6, 8, 12, 10, 1, 14, 9, 2, 5, 7, 0, 11, 13, 15)
    with pytest.raises(FrozenInstanceError):
        setattr(view, 'constants', ())  # noqa: B010 -- deliberately mutate frozen data.


@pytest.mark.parametrize('rounds', [True, 1.0, 0, 33])
def test_invalid_rounds(rounds: Any) -> None:
    from cipher_lab.representations.structural_layout import skinny_view

    with pytest.raises(ValueError):
        skinny_view(rounds)


@pytest.mark.parametrize(('field', 'value'), [
    ('mix_sources', ((16,),) * 16), ('mix_sources', ((-1,),) * 16),
    ('mix_sources', ((0, 1, 2, 3),) * 16), ('mix_sources', ((),) * 16),
    ('mix_sources', ((True,),) * 16), ('mix_sources', [[0]] * 16),
    ('mix_sources', ([0],) * 16), ('mix_sources', ((0.0,),) * 16),
    ('permutation', (0,) * 16), ('permutation', (False, *range(1, 16))),
    ('sbox', (*range(15), 14)), ('sbox', tuple(range(15))),
    ('constants', (False,) * 16), ('constants', (16,) * 16),
    ('substitution_mask', (0,) * 16), ('substitution_mask', [False] * 16),
])
def test_reject_invalid_view(field: str, value: Any) -> None:
    from cipher_lab.representations.structural_layout import present_layout, validate_layout

    layout = present_layout()
    with pytest.raises(ValueError):
        validate_layout(replace(layout, view=replace(layout.view, **{field: value})))


@pytest.mark.parametrize(('field', 'value'), [
    ('word', ((0,) * 9,) * 63), ('word', ((64,) * 9,) * 64),
    ('structure', ((65,) * 9,) * 64), ('structure', ((False,) * 9,) * 64),
    ('structure', ((0.0,) * 9,) * 64), ('structure', ((0,) * 8,) * 64),
    ('structure', ([0] * 9,) * 64), ('miswired', 1), ('view', None),
])
def test_reject_invalid_layout(field: str, value: Any) -> None:
    from cipher_lab.representations.structural_layout import layout_identity, present_layout

    with pytest.raises(ValueError):
        layout_identity(replace(present_layout(), **{field: value}))
