"""Public coordinates and assembly metadata only; no cipher calls or forwards."""
from dataclasses import replace
from hashlib import sha256
from struct import pack

import pytest


def test_present_regression() -> None:
    from cipher_lab_plugins.innovation1.present_neighborhood import layout

    from cipher_lab.representations.card_m import generic_table
    from cipher_lab.representations.gift64 import permutation_table

    p = tuple(16 * i % 63 for i in range(63)) + (63,)
    assert permutation_table(p) == layout.remap(generic_table('nibble'))
    for invalid in (p[:-1], (1,) + p[1:], (False,) + p[1:], p[:-1] + (64,)):
        with pytest.raises(ValueError, match='INVALID_PERMUTATION'):
            permutation_table(invalid)


def test_gift_all_slots() -> None:
    from cipher_lab.ciphers.gift64 import PBOX
    from cipher_lab.representations.gift64 import permutation_table

    assert sorted(PBOX) == list(range(64))
    table = permutation_table(PBOX)
    assert len(table) == 64 and sum(row.count(64) for row in table) == 116
    # Walk LSB0 source coordinates directly; increasing MSB0 offsets subtract here.
    for source, destination in enumerate(PBOX):
        nibble, bit = divmod(source, 4)
        row = table[63 - destination]
        assert len(row) == 9 and row[4] == 63 - destination
        for slot, index in enumerate(row):
            n, b = nibble + 1 - slot // 3, bit + 1 - slot % 3
            expected = 63 - PBOX[4*n + b] if 0 <= n < 16 and 0 <= b < 4 else 64
            assert index == expected


def test_gift_graph_identity() -> None:
    from cipher_lab_plugins.arx_pairs.config import GIFT_MODES, GIFT_TASK, LED_TASK
    from cipher_lab_plugins.arx_pairs.raw_capacity import assemble
    from cipher_lab_plugins.innovation1.checkpoint import canonical
    from cipher_lab_plugins.innovation1.present_neighborhood.layout import DEFAULT_SHA256

    from cipher_lab.ciphers.gift64 import PBOX
    from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet
    from cipher_lab.representations.card_m import generic_table
    from cipher_lab.representations.gift64 import permutation_table

    assert GIFT_MODES == ('gift-row', 'gift-permutation')
    assert (GIFT_TASK.cipher, GIFT_TASK.rounds) == ('GIFT64', 5)
    for mode in GIFT_MODES:
        for wrong in (LED_TASK, replace(GIFT_TASK, rounds=4)):
            with pytest.raises(ValueError, match='INVALID_RAW_CAPACITY_ARM'):
                assemble(mode, wrong)
        model, _, graph = assemble(mode, GIFT_TASK)
        assert isinstance(model, RawCapacityResNet)
        base = mode == 'gift-row'
        table = generic_table('nibble') if base else permutation_table(PBOX)
        name = 'generic-nibble-row' if base else 'gift-permutation'
        assert model.state_dict()['indices'].tolist() == [list(row) for row in table]
        assert graph.pop('sha256') == sha256(canonical(graph).encode()).hexdigest()
        expected = dict(
            architecture='raw-capacity-resnet-v1', mode=mode, cipher='GIFT64', rounds=5,
            raw_shape=[1, 2, 64], precision='FP32', xor=True, pair_count=1, tf32=False,
            skinny_backstep=False, backstep_count=0, backstep_rounds=0, xor_after_backstep=False,
            channels_in=27, block_bits=64, routing=False, head_hidden=66,
            parameter_count=1_072_166, executed_parameter_count=1_072_166,
            input_view=name + '-9slot', structure_table=name, base_table_sha256=DEFAULT_SHA256,
            table_sha256=sha256(pack('<576q', *sum(table, ()))).hexdigest(),
            sentinel=64, padding_count=116, center_slot=4,
            fixed_buffers={'indices': {'shape': [64, 9], 'dtype': 'torch.int64'}})
        assert {key: graph[key] for key in expected} == expected
