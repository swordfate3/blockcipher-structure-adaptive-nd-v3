"""Artificial four-row panels; no production sampler, keys or cipher calls."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier.data import Words
from cipher_lab_plugins.direct_block.present_r45_transfer import data as r45
from cipher_lab_plugins.direct_block.routed64_completion import config, data
from cipher_lab_plugins.direct_block.routed64_frontier import key_archive as legacy

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Kind, Meter, Stopped

OLD = bytes(range(80))
NEW = bytes(range(80, 144))
TRAIN = (0, 1, 2**63, 2**64 - 1)
TEST = (7, 19, 91, 2**63 + 1)


def digest(words: tuple[int, ...]) -> str:
    return sha256(np.asarray(words, dtype='<u8').tobytes()).hexdigest()


def meter(cap: int = 224, wall: Callable[[], float] = lambda: 0.) -> Meter:
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=cap, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=0)
    clocks = Clocks(wall=wall, cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    return Meter(policy, clocks, lambda: 0)


def counts(m: Meter, attempted: int, completed: int) -> None:
    snapshot = m.snapshot()
    assert snapshot['attempted_real_blocks'] == attempted
    assert snapshot['completed_real_blocks'] == completed
    for kind in ('null_words', 'optimizer_updates', 'forward_rows'):
        assert snapshot[f'attempted_{kind}'] == snapshot[f'completed_{kind}'] == 0


class FakeAPI:
    def __init__(self) -> None:
        self.reads: list[tuple[str, Path, str]] = []
        self.samples: list[tuple[str, int, int, tuple[tuple[int, ...], ...]]] = []
        self.calls: list[tuple[str, tuple[int, ...], bytes, int]] = []
        self.verifies: list[str] = []
        self.response: Callable[[Words], object] = lambda points: points.copy()
        self.old = OLD
        self.new = NEW
        self.verify_result = 34
        self.verify_action: Callable[[], None] = lambda: None

    def read_old(self, path: Path, pin: str) -> bytes:
        self.reads.append(('old', path, pin))
        return self.old

    def read_new(self, path: Path, pin: str) -> bytes:
        self.reads.append(('new', path, pin))
        return self.new

    def sample(self, meter: Meter, *, exclude: tuple[Words, ...], domain: str,
               seed: int, rows: int) -> Words:
        self.samples.append((domain, seed, rows, tuple(tuple(map(int, p)) for p in exclude)))
        return np.asarray(TRAIN if '/train/' in domain else TEST, dtype=np.uint64)

    def encrypt(self, cipher: str, points: Words, key: bytes, rounds: int) -> Words:
        self.calls.append((cipher, tuple(map(int, points)), key, rounds))
        return cast(Words, self.response(points))

    def verify(self, cipher: str) -> int:
        self.verifies.append(cipher)
        self.verify_action()
        return self.verify_result

    def api(self) -> data._API:
        return data._API(self.read_old, self.read_new, self.sample, self.encrypt, self.verify)


@pytest.fixture(autouse=True)
def extra_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import plugin_isolation

    from cipher_lab.ciphers import cham, prefix64

    for module, names in ((prefix64, ('encrypt', 'verify_public')),
                          (cham, ('encrypt_word_rows', '_crypt_batch'))):
        for name in names:
            monkeypatch.setattr(module, name, plugin_isolation.forbidden)


@pytest.fixture
def fixture_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> data._Settings:
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE', str(tmp_path / 'old/keys.bin'))
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE_SHA256', sha256(OLD).hexdigest())
    monkeypatch.setenv('ROUTED64_COMPLETION_KEY_ARCHIVE', str(tmp_path / 'new/keys.bin'))
    monkeypatch.setenv('ROUTED64_COMPLETION_KEY_ARCHIVE_SHA256', sha256(NEW).hexdigest())
    return data._Settings(train_rows=4, test_rows=4, train_sha=digest(TRAIN),
                          test_sha=digest(TEST), old_sha=sha256(OLD).hexdigest(), chunk_rows=2)


def panels(m: Meter, settings: data._Settings, api: FakeAPI) -> data.Panels:
    return data._production(m, settings=settings, api=api.api())


def test_all_28_slots_share_ordered_splits_and_public_audit(
    fixture_env: data._Settings, capsys: pytest.CaptureFixture[str],
) -> None:
    api, m = FakeAPI(), meter()
    p = panels(m, fixture_env, api)
    assert api.calls == [] and len(api.reads) == 2
    assert [(a, pin) for a, _, pin in api.reads] == [
        ('old', sha256(OLD).hexdigest()), ('new', sha256(NEW).hexdigest())]
    assert api.samples == [
        (config.TRAIN_DOMAIN, 20261204, 4, ()),
        (config.TEST_DOMAIN, 20261204, 4, (TRAIN,)),
    ]
    key_bytes = dict(zip(config.CIPHERS, (
        (OLD[:16], OLD[16:32]), (OLD[32:40], OLD[40:48]), (OLD[48:64], OLD[64:]),
        (NEW[:16], NEW[16:32]), (NEW[32:48], NEW[48:]),
    ), strict=True))
    for slot, (cipher, rounds, key) in config.CELLS.items():
        for split, words in (('train', TRAIN), ('test', TEST)):
            before = len(api.calls)
            result = p.panel(slot, split)
            assert isinstance(result, r45.Panel) and len(result) == 4
            x, y = result.batch(np.arange(4, dtype=np.intp))
            expected = [[int(b) for b in f'{word:064b}'] for word in words]
            np.testing.assert_array_equal(x, expected)
            np.testing.assert_array_equal(y, expected)
            assert x.dtype == np.float32 and y.dtype == np.uint8
            assert api.calls[before:] == [
                (cipher, words[:2], key_bytes[cipher][key - 1], rounds),
                (cipher, words[2:], key_bytes[cipher][key - 1], rounds),
            ]
            assert result.plaintext_sha256 == digest(words)
            with pytest.raises(ValueError):
                result.labels.setflags(write=True)
    ids = {c: 'routed64-v1' if i < 3 else 'simeck-cham-v1'
           for i, c in enumerate(config.CIPHERS)}
    assert json.loads(json.dumps(p.audit)) == {
        'train_rows': 4, 'test_rows': 4,
        'train_plaintext_sha256': digest(TRAIN), 'test_plaintext_sha256': digest(TEST),
        'key_archive_sha256': sha256(OLD).hexdigest(),
        'key_archives': {'routed64-v1': {'sha256': sha256(OLD).hexdigest(), 'bytes': 80},
                         'simeck-cham-v1': {'sha256': sha256(NEW).hexdigest(), 'bytes': 64}},
        'key_sha256': {c: {f'k{i:02d}': sha256(k).hexdigest()
                           for i, k in enumerate(pair, 1)} for c, pair in key_bytes.items()},
        'key_archive_ids': ids,
    }
    assert 'label' not in repr(p.audit) and 'path' not in repr(p.audit)
    assert capsys.readouterr() == ('', '')
    assert len(api.reads) == 2  # Never reopen/rekey per slot or split.
    counts(m, 224, 224)


@pytest.mark.parametrize('fault', ['early_test', 'invalid_slot', 'invalid_split', 'slot_type',
                                   'split_type', 'duplicate', 'reentrant'])
def test_invalid_duplicate_or_reentrant_requests_close_provider(
    fixture_env: data._Settings, fault: str,
) -> None:
    api, m = FakeAPI(), meter()
    p = panels(m, fixture_env, api)
    slot = config.SLOTS[0]
    request_slot, request_split = slot, 'test'
    if fault == 'invalid_slot':
        request_slot, request_split = 'unknown', 'train'
    elif fault == 'invalid_split':
        request_split = 'dev'
    elif fault == 'slot_type':
        request_slot, request_split = cast(str, []), 'train'
    elif fault == 'split_type':
        request_split = cast(str, [])
    elif fault == 'duplicate':
        p.panel(slot, 'train')
        request_split = 'train'
    elif fault == 'reentrant':
        def response(points: Words) -> Words:
            with pytest.raises(ValueError):
                p.panel(config.SLOTS[1], 'train')
            return points.copy()
        api.response = response
        request_split = 'train'
    with pytest.raises(ValueError):
        p.panel(request_slot, request_split)
    before = len(api.calls)
    for other, split in ((slot, 'train'), (slot, 'test'), (config.SLOTS[1], 'train')):
        with pytest.raises(ValueError, match='closed'):
            p.panel(other, split)
    assert len(api.calls) == before
    if fault == 'reentrant':
        assert before == 1  # A caught nested failure must prevent the next chunk.
        counts(m, 2, 0)


def test_test_is_only_generated_on_explicit_request_after_train_return(
    fixture_env: data._Settings,
) -> None:
    api, m = FakeAPI(), meter()
    p = panels(m, fixture_env, api)
    slot = config.SLOTS[-1]
    train = p.panel(slot, 'train')
    assert len(train) == 4 and [call[1] for call in api.calls] == [TRAIN[:2], TRAIN[2:]]
    counts(m, 4, 4)
    p.panel(slot, 'test')
    assert [call[1] for call in api.calls][2:] == [TEST[:2], TEST[2:]]
    counts(m, 8, 8)


@pytest.mark.parametrize('fault', ['exception', 'tuple', 'shape', 'dtype', 'alias', 'mutate',
                                   'layout', 'noncontiguous', 'readonly'])
def test_bad_oracle_is_sanitized_and_permanently_closed(
    fixture_env: data._Settings, fault: str,
) -> None:
    api, m = FakeAPI(), meter()

    def response(points: Words) -> object:
        if fault == 'exception':
            raise RuntimeError('private key bytes/path arguments')
        if fault == 'tuple':
            return tuple(map(int, points))
        if fault == 'shape':
            return points.copy().reshape(-1, 1)
        if fault == 'dtype':
            return points.astype(np.int64)
        if fault == 'alias':
            return points
        if fault == 'mutate':
            points.setflags(write=True)
            points[0] ^= np.uint64(1)
            return points.copy()
        if fault == 'layout':
            with pytest.warns(DeprecationWarning):
                points.shape = (1, len(points))
            return points.copy().ravel()
        if fault == 'noncontiguous':
            return np.repeat(points, 2)[::2]
        result = points.copy()
        result.setflags(write=False)
        return result

    api.response = response
    p = panels(m, fixture_env, api)
    with pytest.raises(ValueError) as error:
        p.panel(config.SLOTS[0], 'train')
    assert 'private' not in str(error.value)
    assert error.value.__context__ is None and error.value.__cause__ is None
    with pytest.raises(ValueError, match='closed'):
        p.panel(config.SLOTS[1], 'train')
    counts(m, 2, 0)


@pytest.mark.parametrize('fault', ['reserve', 'postcheck'])
def test_meter_fault_closes_provider(fixture_env: data._Settings, fault: str) -> None:
    wall = 0.
    api = FakeAPI()
    m = meter(2 if fault == 'reserve' else 224, wall=lambda: wall)
    p = panels(m, fixture_env, api)
    if fault == 'postcheck':
        def response(points: Words) -> Words:
            nonlocal wall
            if len(api.calls) == 2:
                wall = 1.
            return points.copy()
        api.response = response
    with pytest.raises(Stopped):
        p.panel(config.SLOTS[0], 'train')
    with pytest.raises(ValueError, match='closed'):
        p.panel(config.SLOTS[0], 'test')
    counts(m, 2 if fault == 'reserve' else 4, 2 if fault == 'reserve' else 4)


@pytest.mark.parametrize('phase,expected_attempted,expected_completed', [
    ('entry_check', 0, 0), ('reserve_check', 2, 0),
    ('complete', 2, 2), ('post_chunk_check', 2, 2),
])
def test_caught_meter_callback_reentry_never_clears_fatal_poison(
    fixture_env: data._Settings, phase: str, expected_attempted: int,
    expected_completed: int,
) -> None:
    api = FakeAPI()
    armed = False
    checking = 0
    nested = 0
    owner: data.Panels | None = None

    def reenter() -> None:
        nonlocal nested
        assert owner is not None
        nested += 1
        with pytest.raises(ValueError, match='closed'):
            owner.panel(config.SLOTS[1], 'train')

    def wall() -> float:
        nonlocal checking
        if armed:
            checking += 1
            target = {'entry_check': 1, 'reserve_check': 3, 'post_chunk_check': 4}.get(phase)
            if checking == target:
                reenter()
        return 0.

    class CallbackMeter(Meter):
        def complete(self, kind: Kind, amount: int) -> None:
            super().complete(kind, amount)
            if armed and phase == 'complete':
                reenter()

    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=224, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=0)
    clocks = Clocks(wall=wall, cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    m = CallbackMeter(policy, clocks, lambda: 0)
    owner = panels(m, fixture_env, api)
    armed = True
    with pytest.raises(ValueError, match='closed'):
        owner.panel(config.SLOTS[0], 'train')
    armed = False
    assert nested == 1
    if phase in ('entry_check', 'reserve_check'):
        assert not api.calls
    else:
        assert len(api.calls) == 1
    for slot, split in ((config.SLOTS[0], 'train'), (config.SLOTS[0], 'test'),
                        (config.SLOTS[1], 'train')):
        with pytest.raises(ValueError, match='closed'):
            owner.panel(slot, split)
    counts(m, expected_attempted, expected_completed)


@pytest.mark.parametrize('reuse', ['same_object', 'overlapping_view'])
def test_reused_output_storage_across_chunks_rejected_before_second_credit(
    fixture_env: data._Settings, reuse: str,
) -> None:
    api, m = FakeAPI(), meter()
    buffer = np.zeros(3, dtype=np.uint64)
    first = buffer[:2]

    def response(points: Words) -> Words:
        if reuse == 'same_object' or len(api.calls) == 1:
            return first
        return buffer[1:]

    api.response = response
    owner = panels(m, fixture_env, api)
    with pytest.raises(ValueError, match='^invalid label block response$') as error:
        owner.panel(config.SLOTS[0], 'train')
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert len(api.calls) == 2
    counts(m, 4, 2)
    with pytest.raises(ValueError, match='closed'):
        owner.panel(config.SLOTS[0], 'test')
    with pytest.raises(ValueError, match='closed'):
        owner.panel(config.SLOTS[1], 'train')
    assert len(api.calls) == 2


def test_equal_content_fresh_output_storage_across_chunks_is_valid(
    fixture_env: data._Settings,
) -> None:
    api, m = FakeAPI(), meter()
    outputs: list[Words] = []

    def response(points: Words) -> Words:
        result = np.zeros(len(points), dtype=np.uint64)
        assert all(not np.shares_memory(result, prior) for prior in outputs)
        outputs.append(result)
        return result

    api.response = response
    owner = panels(m, fixture_env, api)
    result = owner.panel(config.SLOTS[0], 'train')
    assert len(outputs) == 2
    np.testing.assert_array_equal(outputs[0], outputs[1])
    np.testing.assert_array_equal(result.labels, np.zeros((4, 64), dtype=np.uint8))
    counts(m, 4, 4)
    owner.panel(config.SLOTS[0], 'test')
    counts(m, 8, 8)


@pytest.mark.parametrize('name', ['ROUTED64_KEY_ARCHIVE', 'ROUTED64_KEY_ARCHIVE_SHA256',
                                  'ROUTED64_COMPLETION_KEY_ARCHIVE',
                                  'ROUTED64_COMPLETION_KEY_ARCHIVE_SHA256'])
@pytest.mark.parametrize('bad', [None, '', 'bad', 'A' * 64, '0' * 64 + '\n'])
def test_explicit_environment_required_before_reads(
    fixture_env: data._Settings, monkeypatch: pytest.MonkeyPatch, name: str, bad: str | None,
) -> None:
    if bad is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, bad)
    api, m = FakeAPI(), meter()
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        panels(m, fixture_env, api)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert not api.reads and not api.samples and not api.calls
    counts(m, 0, 0)


@pytest.mark.parametrize('fault', ['old', 'new', 'train', 'test', 'reader_exception', 'sample'])
def test_archive_or_plaintext_fault_precedes_labels(
    fixture_env: data._Settings, fault: str,
) -> None:
    api, m = FakeAPI(), meter()
    if fault == 'old':
        api.old = b'bad'
    elif fault == 'new':
        api.new = bytes(reversed(NEW))
    elif fault in ('train', 'test'):
        fixture_env = data._Settings(train_rows=4, test_rows=4,
                                     train_sha='0' * 64 if fault == 'train' else digest(TRAIN),
                                     test_sha='0' * 64 if fault == 'test' else digest(TEST),
                                     old_sha=sha256(OLD).hexdigest(), chunk_rows=2)
    elif fault == 'reader_exception':
        def read(path: Path, pin: str) -> bytes:
            raise RuntimeError('private archive path')
        api.read_new = read  # type: ignore[method-assign]
    else:
        def sample(meter: Meter, *, exclude: tuple[Words, ...], domain: str,
                   seed: int, rows: int) -> Words:
            raise RuntimeError('private sampler arguments')
        api.sample = sample  # type: ignore[method-assign]
    with pytest.raises(ValueError) as error:
        panels(m, fixture_env, api)
    assert 'private' not in str(error.value)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert not api.calls
    if fault in ('old', 'new', 'reader_exception'):
        assert not api.samples
    counts(m, 0, 0)


@pytest.mark.parametrize('change', [
    {'train_rows': 0}, {'test_rows': True}, {'chunk_rows': 0}, {'chunk_rows': 65537},
    {'chunk_rows': True}, {'old_sha': 'bad'}, {'train_sha': 'bad'}, {'test_sha': 'bad'},
])
def test_bad_fixture_settings_do_not_read_or_sample(
    fixture_env: data._Settings, change: dict[str, object],
) -> None:
    api, m = FakeAPI(), meter()
    settings = replace(fixture_env, **change)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='invalid panel configuration'):
        panels(m, settings, api)
    assert not api.reads and not api.samples and not api.calls


@pytest.mark.parametrize('result', [34, 33, True, 'exception'])
def test_fake_gate_reserves_per_algorithm_before_verify_and_never_reads_keys(
    result: object,
) -> None:
    api, m = FakeAPI(), meter(170)
    api.verify_result = cast(int, result)

    def action() -> None:
        counts(m, len(api.verifies) * 34, (len(api.verifies) - 1) * 34)
        if result == 'exception':
            raise RuntimeError('private provider arguments')

    api.verify_action = action
    if result == 34:
        data._gate(m, api.verify)
        assert api.verifies == list(config.CIPHERS)
        counts(m, 170, 170)
    else:
        with pytest.raises(ValueError, match='^public gate failed$') as error:
            data._gate(m, api.verify)
        assert error.value.__context__ is None and error.value.__cause__ is None
        counts(m, 34, 0)
    assert not api.reads and not api.calls and not api.samples


def test_gate_denial_never_calls_unreserved_algorithm() -> None:
    api, m = FakeAPI(), meter(34)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        data._gate(m, api.verify)
    assert api.verifies == ['simon']
    counts(m, 34, 34)


def test_production_api_wiring_reuses_legacy_reader_without_reading() -> None:
    api = data._api()
    assert api.read_old is legacy.read
    assert api.sample is r45._sample_test
    from cipher_lab.ciphers import prefix64

    assert api.encrypt is prefix64.encrypt
    assert api.verify is prefix64.verify_public
    assert data._Settings().old_sha == config.KEY_ARCHIVE_SHA256
    assert data._Settings().train_rows == 524288 and data._Settings().test_rows == 65536


def test_existing_guard_poison_is_active() -> None:
    import os
    import secrets

    for forbidden in (os.urandom, secrets.token_bytes):
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            forbidden(1)
    # The additional autouse spy covers T1/new CHAM, without weakening isolation.
    with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
        data._api().verify('simon')
    with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
        data._api().encrypt('cham', np.asarray(TRAIN, dtype=np.uint64), NEW[:16], 1)
