"""Public cross-round and artificial replay checks for the R10 edge."""
from __future__ import annotations

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_r7_screen import data as screen
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import data as r7_data
from cipher_lab_plugins.direct_block.present_r3_state_pair_r10 import data
from test_present_r3_state_pair_r7_data import (
    Fixture,
    Words,
    _check_panel,
    _digest,
    _meter,
    _prefix,
    _recipe,
    _states,
    _work,
)
from test_present_r3_state_pair_r7_data import fixture as fixture

from cipher_lab.ciphers import present, present_prefix
from cipher_lab.ciphers.present import encrypt_many as public_scalar
from cipher_lab.ciphers.present_resume10 import resume_r3_to_r10
from cipher_lab.execution import Stopped

_PUBLIC_KEY = (0x03020100, 0x07060504, 0x0B0A)
_PUBLIC_POINTS = (0x0123456789ABCDEF, 0xFEDCBA9876543210)
_WRONG_DIGEST = '0' * 64


@pytest.mark.parametrize('key', [_PUBLIC_KEY, (0x01234567, 0x89ABCDEF, 0x0123)])
def test_whitened_r3_to_r10_matches_independent_direct_reference(key: tuple[int, int, int]) -> None:
    points = (0, *_PUBLIC_POINTS, 0xFFFFFFFFFFFFFFFF)
    states = np.array(public_scalar(points, key, 3), dtype=np.uint64)
    original = states.tobytes()
    states.flags.writeable = False
    result = resume_r3_to_r10(states, key)
    assert result.dtype == np.uint64 and result.flags.c_contiguous
    assert result.shape == states.shape and not np.shares_memory(result, states)
    assert result.tolist() == list(public_scalar(points, key, 10))
    assert states.tobytes() == original


def test_public_batch_cap() -> None:
    points = np.arange(65_536, dtype=np.uint64)
    direct = present_prefix.encrypt_prefixes(points, _PUBLIC_KEY, (3, 10))
    np.testing.assert_array_equal(resume_r3_to_r10(direct[:, 0].copy(), _PUBLIC_KEY), direct[:, 1])
    with pytest.raises(ValueError, match='states'):
        resume_r3_to_r10(np.arange(65_537, dtype=np.uint64), _PUBLIC_KEY)
    with pytest.raises(ValueError, match='states'):
        resume_r3_to_r10(direct[:, 0], _PUBLIC_KEY)
    with pytest.raises(ValueError, match='key_words'):
        resume_r3_to_r10(points[:1], (0, 0, 65536))


def test_gate_uses_24_blocks_and_checks_the_resume_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(present, 'encrypt_many', public_scalar)
    calls: list[int] = []

    def resume(states: Words, key: tuple[int, int, int]) -> Words:
        calls.append(len(states))
        return resume_r3_to_r10(states, key)

    monkeypatch.setattr(data, 'resume_r3_to_r10', resume)
    limited = _meter(blocks=23)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        data.gate(limited)
    assert limited.snapshot()['completed_real_blocks'] == 22 and not calls

    meter = _meter(blocks=24)
    data.gate(meter)
    counts = meter.snapshot()
    assert calls == [2]
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 24


def test_gate_rejects_jointly_wrong_direct_and_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(present, 'encrypt_many', public_scalar)
    original = present_prefix.encrypt_prefixes

    def wrong_prefix(points: Words, key: tuple[int, int, int], rounds: tuple[int, ...]) -> Words:
        result = original(points, key, rounds)
        if rounds == (3, 10):
            result[:, 1] ^= np.uint64(1)
        return result

    def wrong_resume(states: Words, key: tuple[int, int, int]) -> Words:
        return resume_r3_to_r10(states, key) ^ np.uint64(1)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', wrong_prefix)
    monkeypatch.setattr(data, 'resume_r3_to_r10', wrong_resume)
    meter = _meter(blocks=24)
    with pytest.raises(ValueError, match='public.*gate'):
        data.gate(meter)
    assert meter.snapshot()['attempted_real_blocks'] == 22
    assert meter.snapshot()['completed_real_blocks'] == 18


def _predicted(points: Words) -> Words:
    true = _prefix(points)
    return np.where((points & np.uint64(1)) == 0, true, true ^ np.uint64(1 << 63))


@pytest.fixture
def replay(fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> Fixture:
    ordered = {split: _recipe(split) for split in ('train', 'dev', 'test')}
    anchors = {split: _digest(points) for split, (points, _) in ordered.items()}
    masks = {split: _digest(masks) for split, (_, masks) in ordered.items()}
    states = {split: {'true': _digest(_states(_prefix(points), masks))}
              for split, (points, masks) in ordered.items()}
    points, train_masks = ordered['train']
    states['train']['predicted'] = _digest(_states(_predicted(points), train_masks))
    monkeypatch.setattr(data, '_ANCHOR_SHA256', anchors)
    monkeypatch.setattr(data, '_MASK_SHA256', masks)
    monkeypatch.setattr(data, '_STATE_PAIR_SHA256', states)
    monkeypatch.setattr(data, 'resume_r3_to_r10', fixture.suffix)
    monkeypatch.setattr(screen, 'resume_r3_to_r7', pytest.fail)
    return fixture


def test_r10_panel_chunking_audit_and_deferred_test(replay: Fixture) -> None:
    meter, work = _meter(), _work()
    panels = data.production(meter, work)
    assert work == _work() and panels.audit['state_pair_sha256'] == {}
    assert panels.audit['suffix_rounds'] == list(range(4, 11))
    assert panels.audit['anchor_sha256'] == data._ANCHOR_SHA256
    assert panels.audit['mask_sha256'] == data._MASK_SHA256
    batch = panels.train(replay.predict)
    assert batch.audit == {'rows': 8, 'correct_anchors': 4, 'consistent_r10_pairs': 4,
                           'positive_rows': 4, 'negative_rows': 4}
    points, masks = _recipe('train')
    _check_panel(batch.panels['true'], _states(_prefix(points), masks), masks)
    _check_panel(batch.panels['predicted'], _states(_predicted(points), masks), masks)
    panels.panel('dev')
    assert panels.audit['state_pair_sha256'] == {
        split: data._STATE_PAIR_SHA256[split] for split in ('train', 'dev')}
    assert work['completed_reference_r3_blocks'] == 12
    points, masks = _recipe('test')
    _check_panel(panels.panel('test'), _states(_prefix(points), masks), masks)
    assert panels.audit['state_pair_sha256'] == data._STATE_PAIR_SHA256
    assert [len(chunk) for chunk in replay.suffix_calls] == [3, 3, 3, 3, 3, 1] * 2 + [3, 3, 2] * 2
    assert work['completed_reference_r3_blocks'] == 16
    assert work['attempted_resumed_r7_blocks'] == work['completed_resumed_r7_blocks'] == 48
    assert work['attempted_direct_r7_blocks'] == 0
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 64
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('test')


def test_r10_reserves_each_chunk_before_calling_suffix(replay: Fixture) -> None:
    meter, work = _meter(blocks=9), _work()
    panels = data.production(meter, work)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        panels.panel('dev')
    assert [len(chunk) for chunk in replay.suffix_calls] == [3]
    assert work['attempted_resumed_r7_blocks'] == work['completed_resumed_r7_blocks'] == 3
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 7


def test_r10_endpoint_consistency_checks_each_partner(
        replay: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def corrupt_partner(states: Words, key: tuple[int, int, int]) -> Words:
        result = replay.suffix(states, key)
        if len(replay.suffix_calls) == 7:
            result[1] ^= np.uint64(1)
        return result

    monkeypatch.setattr(data, 'resume_r3_to_r10', corrupt_partner)
    panels = data.production(_meter(), _work())
    with pytest.raises(data.StatePairingError, match='continuation disagrees') as error:
        panels.train(replay.predict)
    assert error.value.audit['correct_anchors'] == 4
    assert error.value.audit['consistent_r10_pairs'] == 3


def test_invalid_suffix_counts_only_finished_chunks(
        replay: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def invalid_suffix(states: Words, key: tuple[int, int, int]) -> Words:
        result = replay.suffix(states, key)
        return result if len(replay.suffix_calls) == 1 else states

    monkeypatch.setattr(data, 'resume_r3_to_r10', invalid_suffix)
    meter, work = _meter(), _work()
    panels = data.production(meter, work)
    with pytest.raises(ValueError, match='invalid resumed ten-round response'):
        panels.panel('dev')
    assert (work['attempted_resumed_r7_blocks'], work['completed_resumed_r7_blocks']) == (6, 3)
    counts = meter.snapshot()
    assert (counts['attempted_real_blocks'], counts['completed_real_blocks']) == (10, 7)
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('dev')


@pytest.mark.parametrize(('field', 'split', 'slot', 'reference_blocks', 'predictor_rows'), [
    ('anchor_sha256', 'train', None, 0, 0),
    ('mask_sha256', 'dev', None, 8, 8),
    ('state_pair_sha256', 'train', 'true', 8, 0),
    ('state_pair_sha256', 'train', 'predicted', 8, 8),
    ('state_pair_sha256', 'dev', 'true', 12, 8),
    ('state_pair_sha256', 'test', 'true', 16, 8),
])
def test_mismatch_stops_at_claim_before_continuing_affected_panels(
        replay: Fixture, monkeypatch: pytest.MonkeyPatch, field: str, split: str,
        slot: str | None, reference_blocks: int, predictor_rows: int) -> None:
    if slot is None:
        expected = dict(data._ANCHOR_SHA256 if field == 'anchor_sha256' else data._MASK_SHA256)
        actual = expected[split]
        monkeypatch.setattr(data, f'_{field.upper()}', {**expected, split: _WRONG_DIGEST})
    else:
        pairs = {name: dict(arms) for name, arms in data._STATE_PAIR_SHA256.items()}
        actual = pairs[split][slot]
        pairs[split][slot] = _WRONG_DIGEST
        monkeypatch.setattr(data, '_STATE_PAIR_SHA256', pairs)

    work = _work()
    panels = data.production(_meter(), work)
    assert data.StatePairingError is r7_data.StatePairingError

    if split != 'train':
        panels.train(replay.predict)
    if split == 'test':
        panels.panel('dev')
        assert panels.audit['state_pair_sha256'] == {
            name: data._STATE_PAIR_SHA256[name] for name in ('train', 'dev')}
    previous_suffix_calls = len(replay.suffix_calls)
    with pytest.raises(data.StatePairingError, match=f'{split}.*digest mismatch') as error:
        if split == 'train':
            panels.train(replay.predict)
        else:
            panels.panel(split)
    evidence = {'split': split, 'field': field, 'expected_sha256': _WRONG_DIGEST,
                'actual_sha256': actual}
    if slot is not None:
        evidence['slot'] = slot
    assert error.value.audit['replay_digest_failure'] == evidence
    assert work['completed_reference_r3_blocks'] == reference_blocks
    assert work['completed_frozen_predictor_endpoints'] == predictor_rows
    assert len(replay.suffix_calls) == previous_suffix_calls
