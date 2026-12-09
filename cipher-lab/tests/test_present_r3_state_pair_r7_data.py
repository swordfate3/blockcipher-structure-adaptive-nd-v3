"""Fixture checks for R3-state labels, deferred evaluation, and metered suffix calls."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_key_control import config as historical_config
from cipher_lab_plugins.direct_block.present_r3_key_control import data as historical
from cipher_lab_plugins.direct_block.present_r3_r7_screen import config as screen_config
from cipher_lab_plugins.direct_block.present_r3_r7_screen import data as screen
from cipher_lab_plugins.direct_block.present_r3_state_pair_r7 import config, data
from cipher_lab_plugins.direct_block.present_w3_10_distill.data import StudentPanel
from numpy.typing import NDArray

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

Words = NDArray[np.uint64]
_DELTA = 0xD00000
_SEED = 19
_DOMAIN = 'fixture/present/r3-state-pair'
_K01 = (0x1718191A, 0x13141516, 0x1112)
_ARCHIVE = b''.join(bytes(range(0x11 + i, 0x1B + i)) for i in range(64))
_ROWS = {'train': 8, 'dev': 4, 'test': 4}
_BASE = {'train': 100, 'dev': 200, 'test': 300}
_HISTORY = {'train': np.array([11], dtype=np.uint64), 'test': np.array([12], dtype=np.uint64)}
_WRONG = np.uint64(1 << 63)


def _meter(blocks: int = 64) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=blocks,
                    null_words=0, rss_stop_bytes=1, output_bytes=0,
                    optimizer_updates=0, forward_rows=8)
    return Meter(policy, clocks, lambda: 0)


def _work() -> dict[str, int]:
    return {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
            for unit in ('fits', 'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
                         'frozen_predictor_endpoints', 'reference_r3_blocks', 'direct_r7_blocks',
                         'resumed_r7_blocks', 'kat_blocks')}


def _digest(words: Words) -> str:
    return sha256(words.astype('<u8').tobytes()).hexdigest()


def _prefix(words: Words) -> Words:
    return words * np.uint64(0x9E3779B97F4A7C15) + np.uint64(0x0123)


def _suffix(states: Words) -> Words:
    return states * np.uint64(0xD1B54A32D192ED03) + np.uint64(0x4567)


def _words(bits: NDArray[np.float32]) -> Words:
    return np.frombuffer(np.packbits(bits.astype(np.uint8), axis=1).tobytes(),
                         dtype='>u8').astype(np.uint64)


def _negatives(rows: int) -> list[int]:
    return [0x1244_0000_0000_0000 + i for i in range(rows // 2)]


def _recipe(split: str) -> tuple[Words, Words]:
    rows, base = _ROWS[split], _BASE[split]
    # Invert the fixture's rank assignment independently of the production sorter.
    order = [next(i for i in range(rows) if (3 * i) % rows == rank) for rank in range(rows)]
    masks = [_DELTA] * (rows // 2) + _negatives(rows)
    return (np.array([base + i for i in order], dtype=np.uint64),
            np.array([masks[i] for i in order], dtype=np.uint64))


def _states(anchors: Words, masks: Words) -> Words:
    return np.column_stack((anchors, anchors ^ masks))


@dataclass
class Fixture:
    make: Callable[[Meter, dict[str, int]], screen.Panels]
    prefix_calls: list[Words] = field(default_factory=list)
    suffix_calls: list[Words] = field(default_factory=list)
    predict_calls: list[Words] = field(default_factory=list)
    draws: list[tuple[str, str, int]] = field(default_factory=list)

    def predict(self, inputs: NDArray[np.float32]) -> NDArray[np.float32]:
        assert inputs.dtype == np.float32 and inputs.shape[1:] == (64,)
        assert np.all((inputs == 0) | (inputs == 1))
        points = _words(inputs)
        self.predict_calls.append(points)
        states = _prefix(points)
        states[(points & 1) == 1] ^= _WRONG
        bits = np.unpackbits(states.astype('>u8').view(np.uint8)).reshape(-1, 64)
        return np.where(bits, np.float32(1), np.float32(-1)).astype(np.float32)

    def prefix(self, points: Words, key: tuple[int, int, int], rounds: tuple[int, ...]) -> Words:
        assert key == _K01 and rounds == (3,) and not points.flags.writeable
        self.prefix_calls.append(points.copy())
        return _prefix(points).reshape(-1, 1)

    def suffix(self, states: Words, key: tuple[int, int, int]) -> Words:
        assert key == _K01 and not states.flags.writeable
        self.suffix_calls.append(states.copy())
        return _suffix(states)

    def draw(self, split: str, purpose: str, seed: int, words: int, domain: str) -> bytes:
        assert (seed, domain) == (_SEED, _DOMAIN)
        self.draws.append((split, purpose, words))
        rows, base = _ROWS[split], _BASE[split]
        if purpose == 'anchors':
            values = [11, 12, base, base, *range(base + 1, base + rows)]
        elif purpose == 'negative-mask':
            values = [0, _DELTA, *_negatives(rows)]
        else:
            assert purpose == 'shuffle' and words == rows
            values = [(i * 3) % rows for i in range(rows)]
        return pack(f'<{words}Q', *([*values, *([0] * words)][:words]))


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fixture:
    case = Fixture(data.production)
    for name, value in (('SPLIT_ROWS', _ROWS), ('SPLIT_SEED', _SEED), ('DOMAIN', _DOMAIN)):
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(screen_config, 'BATCH_SIZE', 3)
    monkeypatch.setattr(screen, '_CHUNK_ROWS', 3)
    assert _K01 != screen._K01
    key_path = tmp_path / 'synthetic.bin'
    key_path.write_bytes(_ARCHIVE)
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(key_path))
    monkeypatch.setattr(historical_config, 'KEY_BATCH_SHA256', sha256(_ARCHIVE).hexdigest())
    assert len(_ARCHIVE) == 10 * historical_config.KEY_COUNT == 640
    monkeypatch.setattr(historical, '_plaintext', lambda meter: ({'synthetic': True}, _HISTORY))
    monkeypatch.setattr(data, '_draw', case.draw)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', case.prefix)
    monkeypatch.setattr(screen, 'resume_r3_to_r7', case.suffix)
    return case


def _check_panel(panel: StudentPanel, pairs: Words, masks: Words) -> None:
    features = panel.features
    assert features.dtype == np.float32 and features.shape == (len(masks), 128)
    assert not features.flags.writeable and not panel.labels.flags.writeable
    assert np.all((features == 0) | (features == 1))
    np.testing.assert_array_equal(_words(features[:, :64]), _suffix(pairs[:, 0]))
    np.testing.assert_array_equal(_words(features[:, 64:]), _suffix(pairs[:, 1]))
    assert panel.labels.dtype == np.uint8 and panel.labels.shape == (len(masks), 1)
    np.testing.assert_array_equal(panel.labels[:, 0], masks == _DELTA)


def test_train_shares_masks_and_labels_and_evaluation_uses_only_true_states(
        fixture: Fixture) -> None:
    meter, work = _meter(), _work()
    panels = fixture.make(meter, work)
    assert work == _work()
    assert not fixture.prefix_calls and not fixture.suffix_calls and not fixture.predict_calls
    recipes = {split: _recipe(split) for split in _ROWS}
    anchors = np.concatenate([part[0] for part in recipes.values()])
    assert len(np.unique(anchors)) == len(anchors) and not np.isin(anchors, [11, 12]).any()
    assert panels.audit['split_rows'] == _ROWS
    assert panels.audit['anchor_sha256'] == {s: _digest(p) for s, (p, _) in recipes.items()}
    assert panels.audit['mask_sha256'] == {s: _digest(m) for s, (_, m) in recipes.items()}
    assert panels.audit['key_id'] == 'K01'
    assert panels.audit['split_seed'] == _SEED and panels.audit['split_domain'] == _DOMAIN
    assert panels.audit['difference'] == _DELTA and panels.audit['label_boundary'] == 'r3-state'
    assert panels.audit['suffix_rounds'] == [4, 5, 6, 7]
    assert panels.audit == fixture.make(_meter(), _work()).audit

    batch = panels.train(fixture.predict)
    points, masks = recipes['train']
    real = _prefix(points)
    correct = (points & 1) == 0
    predicted = np.where(correct, real, real ^ _WRONG)
    true_pairs, predicted_pairs = _states(real, masks), _states(predicted, masks)
    assert set(batch.panels) == {'true', 'predicted'}
    _check_panel(batch.panels['true'], true_pairs, masks)
    _check_panel(batch.panels['predicted'], predicted_pairs, masks)
    for label in (False, True):
        assert np.any(~correct & ((masks == _DELTA) == label))
    assert batch.audit == {'rows': 8, 'correct_anchors': 4, 'consistent_r7_pairs': 4,
                           'positive_rows': 4, 'negative_rows': 4}
    np.testing.assert_array_equal(np.concatenate(fixture.prefix_calls), points)
    np.testing.assert_array_equal(np.concatenate(fixture.predict_calls), points)
    np.testing.assert_array_equal(np.concatenate(fixture.suffix_calls),
                                  np.concatenate((true_pairs.ravel(), predicted_pairs.ravel())))
    assert [len(chunk) for chunk in fixture.predict_calls] == [3, 3, 2]
    assert [len(chunk) for chunk in fixture.prefix_calls] == [3, 3, 2]
    assert [len(chunk) for chunk in fixture.suffix_calls] == [3, 3, 3, 3, 3, 1] * 2
    with pytest.raises(ValueError, match='already requested'):
        panels.train(fixture.predict)

    for split in ('dev', 'test'):
        points, masks = recipes[split]
        expected = _states(_prefix(points), masks)
        _check_panel(panels.panel(split), expected, masks)
        np.testing.assert_array_equal(np.concatenate(fixture.prefix_calls[-2:]), points)
        np.testing.assert_array_equal(np.concatenate(fixture.suffix_calls[-3:]), expected.ravel())
        with pytest.raises(ValueError, match='already requested'):
            panels.panel(split)
    assert [len(chunk) for chunk in fixture.predict_calls] == [3, 3, 2]
    for status in ('attempted', 'completed'):
        assert work[f'{status}_reference_r3_blocks'] == 16
        assert work[f'{status}_resumed_r7_blocks'] == 48
        assert work[f'{status}_direct_r7_blocks'] == 0
        assert work[f'{status}_frozen_predictor_endpoints'] == 8
        assert meter.snapshot()[f'{status}_real_blocks'] == 64
        assert meter.snapshot()[f'{status}_forward_rows'] == 8


def test_state_overlap_with_predicted_train_is_detected_only_when_test_is_requested(
        fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    # Force a TEST true anchor to match the second endpoint of a wrong TRAIN prediction.
    points, masks = _recipe('train')
    index = next(i for i, point in enumerate(points) if int(point) % 2)
    target = _prefix(points)[index] ^ _WRONG ^ masks[index]

    def prefix(points: Words, key: tuple[int, int, int], rounds: tuple[int, ...]) -> Words:
        result = fixture.prefix(points, key, rounds)
        result[points == _BASE['test'], 0] = target
        return result

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', prefix)
    work = _work()
    panels = fixture.make(_meter(), work)
    batch = panels.train(fixture.predict)
    panels.panel('dev')
    digests = panels.audit['state_pair_sha256']
    assert isinstance(digests, dict) and set(digests) == {'train', 'dev'}
    with pytest.raises(data.StatePairingError, match='test.*overlap') as error:
        panels.panel('test')
    assert 'test' in digests
    assert all(error.value.audit[name] == value for name, value in batch.audit.items())
    failure = error.value.audit['state_endpoint_failure']
    assert isinstance(failure, dict)
    assert failure['split'] == 'test'
    assert (failure['prior_split'], failure['prior_slot']) == ('train', 'predicted')
    assert failure['state_pair_sha256'] == digests['test']['true']
    assert work['completed_reference_r3_blocks'] == 16
    assert work['attempted_resumed_r7_blocks'] == work['completed_resumed_r7_blocks'] == 40
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('test')


def test_duplicate_second_endpoint_stops_before_suffix(
        fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    points, masks = _recipe('dev')
    target = _prefix(points)[0] ^ masks[0] ^ masks[1]

    def prefix(chunk: Words, key: tuple[int, int, int], rounds: tuple[int, ...]) -> Words:
        result = fixture.prefix(chunk, key, rounds)
        result[chunk == points[1], 0] = target
        return result

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', prefix)
    panels = fixture.make(_meter(), _work())
    with pytest.raises(data.StatePairingError, match='dev.*duplicate'):
        panels.panel('dev')
    assert not fixture.suffix_calls


def test_suffix_mismatch_preserves_batch_audit(
        fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def suffix(states: Words, key: tuple[int, int, int]) -> Words:
        result = fixture.suffix(states, key)
        if len(fixture.suffix_calls) == 7:
            result[1] ^= np.uint64(1)  # Correct anchor, inconsistent second endpoint.
        return result

    monkeypatch.setattr(screen, 'resume_r3_to_r7', suffix)
    panels = fixture.make(_meter(), _work())
    with pytest.raises(data.StatePairingError, match='continuation') as error:
        panels.train(fixture.predict)
    assert error.value.audit == {'rows': 8, 'correct_anchors': 4, 'consistent_r7_pairs': 3,
                                 'positive_rows': 4, 'negative_rows': 4}


def test_failed_chunk_keeps_attempt_and_cannot_be_retried(
        fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def invalid_suffix(states: Words, key: tuple[int, int, int]) -> Words:
        result = fixture.suffix(states, key)
        return result if len(fixture.suffix_calls) == 1 else states

    monkeypatch.setattr(screen, 'resume_r3_to_r7', invalid_suffix)
    meter, work = _meter(), _work()
    panels = fixture.make(meter, work)
    with pytest.raises(ValueError, match='invalid resumed'):
        panels.panel('dev')
    assert (work['attempted_resumed_r7_blocks'], work['completed_resumed_r7_blocks']) == (6, 3)
    assert meter.snapshot()['attempted_real_blocks'] == 10
    assert meter.snapshot()['completed_real_blocks'] == 7
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('dev')


def test_archive_is_reverified_before_a_split(
        fixture: Fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / 'archive.bin'
    path.write_bytes(_ARCHIVE)
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(path))
    meter, work = _meter(), _work()
    panels = fixture.make(meter, work)
    path.write_bytes(_ARCHIVE[10:] + _ARCHIVE[:10])
    with pytest.raises(ValueError, match='invalid key batch'):
        panels.panel('dev')
    assert work == _work() and not fixture.prefix_calls and not fixture.suffix_calls


def test_block_budget_is_checked_before_suffix_chunk(fixture: Fixture) -> None:
    meter, work = _meter(blocks=6), _work()
    panels = fixture.make(meter, work)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        panels.panel('dev')
    assert work['completed_reference_r3_blocks'] == 4
    assert work['attempted_resumed_r7_blocks'] == 0 and not fixture.suffix_calls


def test_mask_rejection_is_bounded(fixture: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def draw(split: str, purpose: str, seed: int, words: int, domain: str) -> bytes:
        if purpose == 'negative-mask':
            fixture.draws.append((split, purpose, words))
            return bytes(words * 8)
        return fixture.draw(split, purpose, seed, words, domain)

    monkeypatch.setattr(data, '_draw', draw)
    with pytest.raises(ValueError, match='mask draw ceiling'):
        fixture.make(_meter(), _work())
    assert sum(words for _, purpose, words in fixture.draws if purpose == 'negative-mask') <= 8192
    assert not fixture.prefix_calls and not fixture.suffix_calls
