"""Fixture checks: fixed private key archive, shared panels, four arms, no double metering."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.routed64_completion import key_archive
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import config, data, report
from numpy.typing import NDArray

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

Words = NDArray[np.uint64]
_ROWS = {'train': 8, 'dev': 4, 'test': 8}
_SHUFFLE_BITS = 17
_KEY = bytes(range(32))[:16]
_RAW = bytes(range(64))


def _meter(*, blocks: int = 1 << 20, forwards: int = 1 << 20) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=blocks,
                    null_words=0, rss_stop_bytes=1, output_bytes=0,
                    optimizer_updates=0, forward_rows=forwards)
    return Meter(policy, clocks, lambda: 0)


class Anchor:
    """Deterministic stand-in for the real three-round state."""

    def __init__(self) -> None:
        self.calls: list[Words] = []

    def __call__(self, points: Words, key: bytes) -> Words:
        assert key == _KEY
        self.calls.append(points.copy())
        return points * np.uint64(3) + np.uint64(1)


class Resume:
    def __init__(self) -> None:
        self.calls: list[tuple[Words, int]] = []

    def __call__(self, states: Words, key: bytes, rounds: int) -> Words:
        assert key == _KEY
        self.calls.append((states.copy(), rounds))
        return states + np.uint64(rounds)


class Prefix:
    def __init__(self) -> None:
        self.calls: list[tuple[Words, int]] = []

    def __call__(self, points: Words, key: bytes, rounds: int) -> Words:
        assert key == _KEY
        self.calls.append((points.copy(), rounds))
        return points + np.uint64(rounds)


class Predict:
    def __init__(self) -> None:
        self.calls: list[NDArray[np.float32]] = []

    def __call__(self, inputs: NDArray[np.float32]) -> NDArray[np.float32]:
        assert inputs.dtype == np.float32 and inputs.shape[1] == 64
        self.calls.append(inputs.copy())
        return (2 * inputs - 1).astype(np.float32)


class Seams:
    def __init__(self) -> None:
        self.anchor, self.resume, self.prefix = Anchor(), Resume(), Prefix()
        self.predict = Predict()

    def build(self) -> data._Seams:
        return data._Seams(read_key=lambda key_id: (_KEY, sha256(_KEY).hexdigest()),
                           anchor=self.anchor, prefix=self.prefix, resume=self.resume)


@pytest.fixture(autouse=True)
def small_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict(_ROWS))


def _provider(meter: Meter, seams: Seams) -> data.Panels:
    return data._production(meter, 'k01', seams.predict, seams=seams.build())


def _prepared(seams: Seams, *splits: str) -> data.Panels:
    provider = _provider(_meter(), seams)
    for split in splits:
        provider.prepare(split)
    return provider


def test_both_anchor_arms_share_plaintext_masks_and_labels() -> None:
    seams = Seams()
    provider = _prepared(seams, 'train')
    true = provider.panel('train', 2, 'true')
    predicted = provider.panel('train', 2, 'predicted')
    assert np.array_equal(true.labels, predicted.labels)
    # The predictor saw exactly the plaintext the reference anchor consumed.
    assert len(seams.anchor.calls) == len(seams.predict.calls) == 1
    assert np.array_equal(seams.anchor.calls[0], data._unpack(seams.predict.calls[0]))
    predicted_words = data._words(seams.predict.calls[0] == 1.)
    # The predicted anchor arm continues the packed predictor output, same masks.
    true_states, true_rounds = seams.resume.calls[0][0].reshape(-1, 2), 5
    states, rounds = seams.resume.calls[1][0].reshape(-1, 2), 5
    assert (true_rounds, rounds) == (5, 5)
    assert np.array_equal(states[:, 0], predicted_words)
    assert np.array_equal(true_states[:, 0] ^ true_states[:, 1], states[:, 0] ^ states[:, 1])


def test_predicted_label_tamper_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    seams = Seams()
    provider = _prepared(seams, 'train')
    original = data._pair
    calls = {'n': 0}

    def tampered(anchors: Words, masks: Words, difference: int) -> tuple[Words, NDArray[np.uint8]]:
        calls['n'] += 1
        states, labels = original(anchors, masks, difference)
        if calls['n'] == 2:
            return states, labels ^ np.uint8(1)
        return states, labels

    monkeypatch.setattr(data, '_pair', tampered)
    with pytest.raises(ValueError):
        provider.panel('train', 2, 'predicted')


def test_key_digest_mismatch_is_rejected(monkeypatch: pytest.MonkeyPatch,
                                         tmp_path: Path) -> None:
    archive = tmp_path / 'keys.bin'
    archive.write_bytes(_RAW)
    monkeypatch.setenv(config.KEY_ARCHIVE_ENV, str(archive))
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, 'a' * 64)
    monkeypatch.setattr(key_archive, 'read', lambda path, digest: _RAW)
    with pytest.raises(ValueError):
        data.read_key('k01')


def test_key_slices_come_from_the_pinned_archive(monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path) -> None:
    archive = tmp_path / 'keys.bin'
    archive.write_bytes(_RAW)
    digest = sha256(_RAW).hexdigest()
    monkeypatch.setenv(config.KEY_ARCHIVE_ENV, str(archive))
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, digest)

    def fake_read(path: Path, expected: str) -> bytes:
        assert path == archive and expected == digest
        return _RAW

    monkeypatch.setattr(key_archive, 'read', fake_read)
    assert data.read_key('k01') == (_RAW[0:16], sha256(_RAW[0:16]).hexdigest())
    assert data.read_key('k02') == (_RAW[16:32], sha256(_RAW[16:32]).hexdigest())


def test_missing_key_archive_never_samples_a_fresh_key(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(config.KEY_ARCHIVE_ENV, raising=False)
    monkeypatch.delenv(config.KEY_ARCHIVE_SHA_ENV, raising=False)
    monkeypatch.setattr(key_archive, 'read', lambda path, digest: pytest.fail('read called'))
    with pytest.raises(ValueError):
        data.read_key('k01')


def test_repeat_requests_do_not_recount_and_endpoints_match_d() -> None:
    meter, seams = _meter(), Seams()
    provider = _provider(meter, seams)
    provider.prepare('train')
    before = meter.snapshot()
    first = provider.panel('train', 2, 'true')
    after_first = meter.snapshot()
    spent = cast(int, after_first['completed_real_blocks']) \
        - cast(int, before['completed_real_blocks'])
    assert spent == 2 * _ROWS['train']
    second = provider.panel('train', 2, 'true')
    assert meter.snapshot() == after_first
    assert first is second
    for d in config.D_ROUNDS:
        provider.panel('train', d, 'true')
    assert sorted(rounds for _, rounds in seams.resume.calls) == sorted(
        3 + d for d in config.D_ROUNDS)


def _bit_weight(words: Words) -> NDArray[np.int_]:
    packed = words.astype('>u8', copy=False).view(np.uint8).reshape(len(words), 8)
    bits = np.unpackbits(packed, axis=1)
    return bits.sum(axis=1)


def test_shuffled_arm_rotates_bits_inside_every_anchor() -> None:
    seams = Seams()
    provider = _prepared(seams, 'train')
    provider.panel('train', 8, 'true')
    provider.panel('train', 8, 'shuffled')
    true_states, shuffled_states = (seams.resume.calls[0][0].reshape(-1, 2),
                                   seams.resume.calls[1][0].reshape(-1, 2))
    true_words, shuffled_words = true_states[:, 0], shuffled_states[:, 0]
    # Row correspondence is broken element by element ...
    assert not np.array_equal(true_words, shuffled_words)
    # ... and no longer a row permutation: the word multiset itself changes, so the
    # per-anchor 64-bit structure is what the control arm destroys.
    assert not np.array_equal(np.sort(true_words), np.sort(shuffled_words))
    # Frozen constant: a 17-bit rotate-left inside each word keeps its Hamming weight.
    rotated = np.left_shift(true_words, _SHUFFLE_BITS) | np.right_shift(
        true_words, 64 - _SHUFFLE_BITS)
    assert np.array_equal(shuffled_words, rotated)
    assert np.array_equal(_bit_weight(true_words), _bit_weight(shuffled_words))
    # The pair difference is still exactly the shared mask.
    assert np.array_equal(true_states[:, :1] ^ true_states[:, 1:],
                          shuffled_states[:, :1] ^ shuffled_states[:, 1:])


def test_audit_lists_only_splits_that_were_claimed() -> None:
    """A mid-run failure must still produce a renderable partial audit."""
    provider = _provider(_meter(), Seams())
    provider.prepare('train')
    audit = provider.audit
    assert set(cast(dict[str, int], audit['split_rows'])) == {'train'}
    assert audit['rows'] == _ROWS['train']
    report._panel(audit, complete=False)
    provider.prepare('dev')
    assert set(cast(dict[str, int], audit['split_rows'])) == {'train', 'dev'}
    assert audit['rows'] == _ROWS['train'] + _ROWS['dev']
    report._panel(audit, complete=False)
    provider.prepare('test')
    assert audit['rows'] == sum(_ROWS.values())
    report._panel(audit, complete=False)


def test_plaintext_arm_encrypts_the_same_pairs_to_three_plus_d() -> None:
    seams = Seams()
    provider = _prepared(seams, 'train', 'dev')
    panel = provider.panel('dev', 16, 'plaintext')
    points, masks, labels = data._sample('dev', _ROWS['dev'], config.SPLIT_SEED, config.DOMAIN)
    assert len(seams.prefix.calls) == 1
    states, rounds = seams.prefix.calls[0]
    assert rounds == 3 + 16
    assert np.array_equal(states, np.column_stack((points, points ^ masks)).reshape(-1))
    assert np.array_equal(panel.labels, labels)


def test_arms_and_d_are_validated() -> None:
    seams = Seams()
    provider = _prepared(seams, 'train')
    with pytest.raises(ValueError):
        provider.panel('train', 2, 'plaintext')
    with pytest.raises(ValueError):
        provider.panel('train', 3, 'true')
    with pytest.raises(ValueError):
        provider.panel('unknown', 2, 'true')
    with pytest.raises(ValueError):
        provider.panel('dev', 2, 'true')  # splits must be prepared in order first
    with pytest.raises(ValueError):
        data._production(_meter(), 'k03', seams.predict, seams=seams.build())


def test_audit_is_public_and_free_of_key_material() -> None:
    seams = Seams()
    provider = _prepared(seams, 'train', 'dev', 'test')
    provider.panel('test', 2, 'true')
    audit = provider.audit
    assert audit['key_id'] == 'k01'
    assert audit['key_sha256'] == sha256(_KEY).hexdigest()
    assert set(cast(dict[str, object], audit['plaintext_sha256'])) == {'train', 'dev', 'test'}
    assert set(cast(dict[str, object], audit['mask_sha256'])) == {'train', 'dev', 'test'}
    assert set(cast(dict[str, object], audit['label_sha256'])) == {'train', 'dev', 'test'}
    pairs = cast(dict[str, dict[str, object]], audit['state_pair_sha256'])
    assert set(pairs['test']) == {'d2-true'}
    encoded = json.dumps(audit)
    assert _KEY.hex() not in encoded
    assert str(_RAW[:16]) not in encoded
    assert 'keys.bin' not in encoded


def test_panel_batch_is_msb0_left_word_first() -> None:
    seams = Seams()
    provider = _prepared(seams, 'train', 'dev')
    panel = provider.panel('dev', 2, 'true')
    inputs, labels = panel.batch(np.arange(len(panel), dtype=np.intp))
    assert inputs.dtype == np.float32 and inputs.shape == (len(panel), 128)
    # The fake continuation adds the round count, so compare the batch against the
    # output the panel actually holds instead of rebuilding it from the caller's input.
    states = panel._outputs
    assert np.all(states - seams.resume.calls[0][0].reshape(-1, 2) == np.uint64(5))
    bits = np.unpackbits(states.astype('>u8', copy=False).view(np.uint8), axis=1,
                         bitorder='big')
    assert np.array_equal(inputs, bits.astype(np.float32))
    assert np.array_equal(labels, panel.labels)
    with pytest.raises(ValueError):
        # The packer takes a boolean bit matrix; a float matrix must be rejected.
        data._words(cast(Any, np.zeros((2, 64), dtype=np.float32)))
