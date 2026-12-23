"""Stage B1 SKINNY R8→R7: default tests are artificial; ``--public-kat`` spends real KAT."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast

if __name__ == '__main__':
    if __debug__ is False:
        raise SystemExit('public KAT runner requires assertions enabled; optimization rejected')
    if sys.argv[1:] not in (['--public-kat'], ['--public-real-cycle']):
        raise SystemExit('public KAT runner expected --public-kat')

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present64_frontier.data import Words, _binary
from cipher_lab_plugins.direct_block.present_r45_transfer import data as r45
from cipher_lab_plugins.direct_block.routed64_frontier import training as old
from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import (
    cli,
    config,
    data,
    identity,
    report,
    score,
    training,
)
from cipher_lab_plugins.direct_block.skinny_r8_inv_pred.data import Panel
from cipher_lab_plugins.direct_block.skinny_r8_inv_pred.score import number

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = 'configs/direct-block-skinny-r8-inv-pred.json'
_PUB_KEY = bytes.fromhex('f5269826fc681238')
_PUB_POINTS = (0x06034F957724D19D, 0, 2**64 - 1)
_ARCHIVE = bytes(range(80))
TRAIN = (0, 1, 2**63, 2**64 - 1)
TEST = (7, 19, 91, 2**63 + 1)


def mapping(value: object) -> dict[str, object]:
    return cast(dict[str, object], value)


def digest(words: tuple[int, ...] | Words) -> str:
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


# ---------------------------------------------------------------- config / identity


def test_recipe_matches_config_json_and_pins() -> None:
    recipe = config.recipe()
    assert config.METHOD == 'direct-block-skinny-r8-inv-pred-v1'
    assert config.RUN_ID == 'innovation2-skinny-r8-inv-pred-20261223'
    assert config.SOURCE_PIN_ENV == 'SKINNY_R8_INV_PRED_SOURCE_SHA256'
    assert config.SLOTS == ('skinny-r8-to-r7-k01', 'skinny-r8-to-r7-k02')
    assert config.CELLS == {'skinny-r8-to-r7-k01': ('skinny', 8, 1),
                            'skinny-r8-to-r7-k02': ('skinny', 8, 2)}
    assert config.KAT_BLOCKS == 43 and config.PARAMETERS == 1_180_864
    assert config.CIPHER == 'skinny' and config.CIPHER_VARIANT == 'SKINNY-64/64'
    assert (config.SOURCE_ROUND, config.TARGET_ROUND, config.KEYS) == (8, 7, (1, 2))
    assert config.KEY_ARCHIVE_ID == 'routed64-v1' and config.KEY_ARCHIVE_BYTES == 80
    assert config.KEY_ARCHIVE_SHA256 == (
        '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6')
    assert config.MODEL_IDENTITY == 'skinny64-r8-to-r7-col4-lstm-w300-l2-v1'
    assert (config.CI_FAMILY_SIZE, config.CI_ALPHA, config.USABLE_BLOCK_ACCURACY) == (4, .05, .98)
    assert config.WALL_SECONDS == config.CPU_SECONDS == 28800
    assert config.RSS_BYTES == 8 * 2**30 and config.OUTPUT_BYTES == 2 * 2**30
    assert config.CHECKPOINT_BYTES == 64 * 2**20
    assert config.optimizer_options() == {'lr': 0.001, 'alpha': 0.9, 'eps': 1e-7, 'momentum': 0.0,
                                          'centered': False, 'weight_decay': 0.0}
    assert (config.TRAIN_ROWS, config.TEST_ROWS, config.EPOCHS, config.BATCH_SIZE) == (
        524288, 65536, 100, 250)
    assert (config.INIT_SEED, config.ORDER_SEED, config.SPLIT_SEED) == (73, 20261201, 20261223)
    assert config.TRAIN_DOMAIN == 'cipher-lab/skinny-r8-inv-pred/train/v1'
    assert config.TEST_DOMAIN == 'cipher-lab/skinny-r8-inv-pred/test/v1'
    assert config.TRAIN_PLAINTEXT_SHA256 == (
        'e8898f5944aff0a8173617874dd92929fb0c979eb0167a488d3b0904a025b805')
    assert config.TEST_PLAINTEXT_SHA256 == (
        'ef3fae30981e04fe253f1d0738e7c2da3aff2f7c2edc3b65f4fd2567b9f0f6e9')
    assert config.steps_per_epoch() == 2098
    assert config.CAPS == {'real_blocks': 43 + 2 * 2 * (524288 + 65536), 'null_words': 0,
                           'optimizer_updates': 2 * 100 * 2098,
                           'forward_rows': 2 * 100 * 524288 + 2 * 65536}
    assert config.counts(1, kat=True, train_panels=1, predictions=1) == {
        'real_blocks': 43 + 2 * (524288 + 0), 'null_words': 0,
        'optimizer_updates': 100 * 2098, 'forward_rows': 100 * 524288 + 65536}
    # GPU0 constants reuse simeck_r3_filtered_arm, never routed64_frontier's GPU1.
    from cipher_lab_plugins.direct_block import routed64_frontier, simeck_r3_filtered_arm
    assert config.GPU_UUID == simeck_r3_filtered_arm.config.GPU_UUID != (
        routed64_frontier.config.GPU_UUID)
    assert config.GPU_PHYSICAL_INDEX == 0 and routed64_frontier.config.GPU_PHYSICAL_INDEX == 1
    assert config.GPU_DEVICE == 'cuda:0' and config.GPU_FREE_BYTES == 24000 * 2**20
    assert config.GPU_NAME == 'NVIDIA RTX A6000'
    assert config.CUBLAS_WORKSPACE_CONFIG == ':16:8'
    assert recipe['ciphers'] == {'skinny': 'SKINNY-64/64'}
    assert recipe['fits'] == 2 and recipe['key_archive'] == {
        'id': 'routed64-v1', 'bytes': 80, 'sha256': config.KEY_ARCHIVE_SHA256}
    assert recipe['ci_family'] == 4 and recipe['ci_alpha'] == .05
    assert recipe['usable_block_accuracy'] == .98 and recipe['kat_real_blocks'] == 43
    assert recipe['architecture'] == {
        'lstm_layers': 2, 'lstm_width': 300, 'dropout': 0, 'input_tokens': 4,
        'token_bits': 16, 'readout': 'head(output[:, :, :])'}
    assert recipe['model_input'] == (
        'MSB0 ciphertext C_8 bits; four 16-bit column tokens, each rows 0..3 '
        'of one MixColumns column of the 4x4 nibble state')
    assert recipe['encoding'] == config.ENCODING
    a, b = config.recipe(), config.recipe()
    cast(list[str], a['slots']).append('x')
    assert b['slots'] == list(config.SLOTS)  # detached
    assert (_ROOT / _CONFIG).read_text(encoding='utf-8') == (
        json.dumps(config.recipe(), sort_keys=True, indent=2) + '\n')


def test_identity_descriptor_literal_and_key_digest_fail_closed() -> None:
    key, source = 'a' * 64, 'b' * 64
    d = identity.descriptor('skinny-r8-to-r7-k01', key_sha256=key, source_sha256=source)
    assert d['method'] == config.METHOD and d['model_identity'] == config.MODEL_IDENTITY
    assert d['model_identity_sha256'] == identity.canonical_sha(config.MODEL_IDENTITY)
    assert d['slot'] == 'skinny-r8-to-r7-k01' and d['cipher'] == 'skinny'
    assert d['cipher_variant'] == 'SKINNY-64/64'
    assert (d['source_round'], d['target_round']) == (8, 7)
    assert d['key_id'] == 'k01' and d['key_archive_id'] == 'routed64-v1'
    assert d['encoding_sha256'] == identity.canonical_sha(config.ENCODING)
    assert d['key_sha256'] == key and d['training_source_sha256'] == source
    assert identity.literal(d) == f'{config.METHOD}/checkpoint-v1/{identity.canonical_sha(d)}'
    for bad in ('A' * 64, 'a' * 63, 1, None):
        with pytest.raises(ValueError):
            identity.digest(bad)
    audit: dict[str, object] = {
        'key_archive_ids': {'skinny': 'routed64-v1'},
        'key_archives': {'routed64-v1': {'sha256': config.KEY_ARCHIVE_SHA256, 'bytes': 80}},
        'key_sha256': {'skinny': {'k01': key, 'k02': 'c' * 64}},
    }
    assert identity.key_digest(audit, 'skinny-r8-to-r7-k01') == key
    assert identity.key_digest(audit, 'skinny-r8-to-r7-k02') == 'c' * 64
    for fault in ('extra64', 'wrong_bytes', 'wrong_sha', 'wrong_id', 'extra_cipher', 'bad_key'):
        broken = json.loads(json.dumps(audit))
        if fault == 'extra64':
            broken['key_archives']['simeck-cham-v1'] = {'sha256': 'd' * 64, 'bytes': 64}
        elif fault == 'wrong_bytes':
            broken['key_archives']['routed64-v1']['bytes'] = 64
        elif fault == 'wrong_sha':
            broken['key_archives']['routed64-v1']['sha256'] = 'e' * 64
        elif fault == 'wrong_id':
            broken['key_archive_ids']['skinny'] = 'simeck-cham-v1'
        elif fault == 'extra_cipher':
            broken['key_archive_ids']['speck'] = 'routed64-v1'
        else:
            broken['key_sha256']['skinny']['k01'] = 'not-a-sha'
        with pytest.raises(ValueError):
            identity.key_digest(broken, 'skinny-r8-to-r7-k01')


# ---------------------------------------------------------------- data (artificial)


class FakeAPI:
    def __init__(self) -> None:
        self.reads: list[tuple[Path, str]] = []
        self.samples: list[tuple[str, int, int, tuple[tuple[int, ...], ...]]] = []
        self.prefix_calls: list[tuple[str, tuple[int, ...], bytes, int]] = []
        self.suffix_calls: list[tuple[str, tuple[int, ...], bytes, int, int]] = []
        self.verifies: list[str] = []
        self.response: Callable[[Words], object] = lambda points: points.copy()
        self.suffix_response: Callable[[Words, Words], object] = lambda s7, chunk: s7.copy()
        self.raw = _ARCHIVE
        self.verify_result = 34
        self.verify_action: Callable[[], None] = lambda: None

    def read(self, path: Path, pin: str) -> bytes:
        self.reads.append((path, pin))
        return self.raw

    def sample(self, meter: Meter, *, exclude: tuple[Words, ...], domain: str,
               seed: int, rows: int) -> Words:
        self.samples.append((domain, seed, rows, tuple(tuple(map(int, p)) for p in exclude)))
        return np.asarray(TRAIN if '/train/' in domain else TEST, dtype=np.uint64)

    def prefix(self, cipher: str, points: Words, key: bytes, rounds: int) -> Words:
        self.prefix_calls.append((cipher, tuple(map(int, points)), key, rounds))
        return cast(Words, self.response(points))

    def suffix(self, cipher: str, s7: Words, key: bytes, start: int, stop: int) -> Words:
        self.suffix_calls.append((cipher, tuple(map(int, s7)), key, start, stop))
        return cast(Words, self.suffix_response(s7, s7))

    def verify(self, cipher: str) -> int:
        self.verifies.append(cipher)
        self.verify_action()
        return self.verify_result

    def api(self) -> data._API:
        return data._API(self.read, self.sample, self.prefix, self.suffix, self.verify)


@pytest.fixture
def fixture_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> data._Settings:
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE', str(tmp_path / 'old/keys.bin'))
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE_SHA256', sha256(_ARCHIVE).hexdigest())
    return data._Settings(train_rows=4, test_rows=4, train_sha=digest(TRAIN),
                          test_sha=digest(TEST), archive_sha=sha256(_ARCHIVE).hexdigest(),
                          chunk_rows=2)


@pytest.fixture(autouse=True)
def extra_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import MappingProxyType

    import plugin_isolation

    from cipher_lab.ciphers import prefix64, skinny, suffix64

    for module, names in ((prefix64, ('encrypt', 'verify_public')),
                          (suffix64, ('_fixed',)),
                          (skinny, ('_crypt_batch', 'encrypt_many'))):
        for name in names:
            monkeypatch.setattr(module, name, plugin_isolation.forbidden)
    monkeypatch.setattr(
        suffix64, '_BATCHES',
        MappingProxyType({k: plugin_isolation.forbidden for k in suffix64._BATCHES}),
    )
    monkeypatch.setattr(
        prefix64, '_MODULES',
        {**prefix64._MODULES, 'skinny': None},
    )


def panels(m: Meter, settings: data._Settings, api: FakeAPI) -> data.Panels:
    return data._production(m, settings=settings, api=api.api())


def test_production_api_wiring_and_defaults() -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier import key_archive as legacy

    from cipher_lab.ciphers import prefix64, suffix64

    api = data._api()
    assert api.read is legacy.read and api.sample is r45._sample_test
    assert api.prefix is prefix64.encrypt and api.suffix is suffix64._fixed
    assert api.verify is prefix64.verify_public
    s = data._Settings()
    assert (s.train_rows, s.test_rows, s.chunk_rows) == (524288, 65536, 65536)
    assert s.archive_sha == config.KEY_ARCHIVE_SHA256
    assert s.train_sha == config.TRAIN_PLAINTEXT_SHA256
    assert s.test_sha == config.TEST_PLAINTEXT_SHA256
    # routed64-v1 layout: simon 2x16, skinny 2x8, speck 2x16 bytes -> SKINNY at [32:48].
    assert data._SKINNY_OFFSET == 32 and data._SKINNY_KEY_BYTES == 8
    assert data._PUB_KEY == 'f5269826fc681238'
    assert data._PUB_POINTS == (0x06034F957724D19D, 0, 2**64 - 1)


def test_both_slots_share_ordered_splits_with_two_blocks_per_row(
    fixture_env: data._Settings, capsys: pytest.CaptureFixture[str],
) -> None:
    api, m = FakeAPI(), meter()
    api.response = lambda points: points ^ np.uint64(0x11)
    api.suffix_response = lambda s7, _p: s7 ^ np.uint64(0x22)
    p = panels(m, fixture_env, api)
    assert api.prefix_calls == [] and api.suffix_calls == []
    assert [(path, pin) for path, pin in api.reads] == [
        (Path(os.environ['ROUTED64_KEY_ARCHIVE']), sha256(_ARCHIVE).hexdigest())]
    assert [(d, s, r, len(e)) for d, s, r, e in api.samples] == [
        (config.TRAIN_DOMAIN, config.SPLIT_SEED, 4, 0),
        (config.TEST_DOMAIN, config.SPLIT_SEED, 4, 1),
    ]
    key_bytes = {1: _ARCHIVE[32:40], 2: _ARCHIVE[40:48]}
    for slot, (_, _, key) in config.CELLS.items():
        for split, words in (('train', TRAIN), ('test', TEST)):
            before_p, before_s = len(api.prefix_calls), len(api.suffix_calls)
            result = p.panel(slot, split)
            assert isinstance(result, Panel) and isinstance(result, r45.Panel)
            assert len(result) == 4
            s7_words = tuple(int(w) ^ 0x11 for w in words)
            c8_words = tuple(int(w) ^ 0x33 for w in words)
            x, y = result.batch(np.arange(4, dtype=np.intp))
            expected_x = [[int(b) for b in f'{word:064b}'] for word in c8_words]
            expected_y = [[int(b) for b in f'{word:064b}'] for word in s7_words]
            np.testing.assert_array_equal(x, expected_x)
            np.testing.assert_array_equal(y, expected_y)
            assert x.dtype == np.float32 and y.dtype == np.uint8
            assert api.prefix_calls[before_p:] == [
                ('skinny', words[:2], key_bytes[key], 7), ('skinny', words[2:], key_bytes[key], 7)]
            assert api.suffix_calls[before_s:] == [
                ('skinny', s7_words[:2], key_bytes[key], 7, 8),
                ('skinny', s7_words[2:], key_bytes[key], 7, 8)]
            # The public identity is the keyless P pin, never a hash of C_8/S_7.
            assert result.plaintext_sha256 == digest(words)
            assert result.plaintext_sha256 != r45.Panel.plaintext_sha256.__get__(result)
            assert result.plaintext_sha256 != digest(s7_words)
            assert result.plaintext_sha256 != digest(c8_words)
            with pytest.raises(ValueError):
                result.labels.setflags(write=True)
    assert json.loads(json.dumps(p.audit)) == {
        'train_rows': 4, 'test_rows': 4,
        'train_plaintext_sha256': digest(TRAIN), 'test_plaintext_sha256': digest(TEST),
        'key_archive_sha256': sha256(_ARCHIVE).hexdigest(),
        'key_archives': {'routed64-v1': {'sha256': sha256(_ARCHIVE).hexdigest(), 'bytes': 80}},
        'key_sha256': {'skinny': {f'k{i:02d}': sha256(k).hexdigest()
                                  for i, k in key_bytes.items()}},
        'key_archive_ids': {'skinny': 'routed64-v1'},
    }
    serialized = json.dumps(p.audit)
    assert 'keys.bin' not in serialized and 'label' not in serialized
    assert capsys.readouterr() == ('', '')
    assert len(api.reads) == 1  # Never reopen/rekey per slot or split.
    counts(m, 32, 32)  # 2 slots x 2 splits x 4 rows x 2 blocks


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
        request_slot, request_split = 'skinny-r8-to-r7-k03', 'train'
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
    before = len(api.prefix_calls)
    for other, split in ((slot, 'train'), (slot, 'test'), (config.SLOTS[1], 'train')):
        with pytest.raises(ValueError, match='closed'):
            p.panel(other, split)
    assert len(api.prefix_calls) == before
    if fault == 'reentrant':
        assert before == 1
        counts(m, 2, 0)


def test_test_only_after_train_and_each_split_once(fixture_env: data._Settings) -> None:
    api, m = FakeAPI(), meter()
    p = panels(m, fixture_env, api)
    slot = config.SLOTS[1]
    train = p.panel(slot, 'train')
    assert len(train) == 4
    assert [c[1] for c in api.prefix_calls] == [TRAIN[:2], TRAIN[2:]]
    assert [c[1] for c in api.suffix_calls] == [TRAIN[:2], TRAIN[2:]]
    counts(m, 8, 8)
    p.panel(slot, 'test')
    assert [c[1] for c in api.prefix_calls][2:] == [TEST[:2], TEST[2:]]
    assert [c[1] for c in api.suffix_calls][2:] == [TEST[:2], TEST[2:]]
    counts(m, 16, 16)


@pytest.mark.parametrize('fault', ['prefix_exception', 'suffix_exception', 'prefix_tuple',
                                   'prefix_shape', 'prefix_dtype', 'prefix_alias',
                                   'prefix_mutate', 'prefix_noncontiguous', 'prefix_readonly',
                                   'suffix_alias_s7', 'suffix_alias_chunk', 'suffix_dtype',
                                   'suffix_reuse_prior', 'prefix_duplicate_output',
                                   'suffix_duplicate_output'])
def test_bad_oracle_is_sanitized_and_permanently_closed(
    fixture_env: data._Settings, fault: str,
) -> None:
    api, m = FakeAPI(), meter()
    held: list[Words] = []
    chunks: list[Words] = []

    def prefix_response(points: Words) -> object:
        if fault == 'suffix_alias_chunk':
            chunks.append(points)
        if fault == 'prefix_exception':
            raise RuntimeError('private key bytes/path arguments')
        if fault == 'prefix_tuple':
            return tuple(map(int, points))
        if fault == 'prefix_shape':
            return points.copy().reshape(-1, 1)
        if fault == 'prefix_dtype':
            return points.astype(np.int64)
        if fault == 'prefix_alias':
            return points
        if fault == 'prefix_mutate':
            points.setflags(write=True)
            points[0] ^= np.uint64(1)
            return points.copy()
        if fault == 'prefix_noncontiguous':
            return np.repeat(points, 2)[::2]
        if fault == 'prefix_readonly':
            result = points.copy()
            result.setflags(write=False)
            return result
        if fault == 'prefix_duplicate_output':
            out = np.zeros(len(points), dtype=np.uint64)
            held.append(out)
            if len(held) > 1:
                return held[0]
            return out
        return points.copy()

    def suffix_response(s7: Words, _chunk: Words) -> object:
        if fault == 'suffix_exception':
            raise RuntimeError('private key bytes/path arguments')
        if fault == 'suffix_alias_s7':
            return s7
        if fault == 'suffix_alias_chunk':
            return chunks[-1]
        if fault == 'suffix_dtype':
            return s7.astype(np.int64)
        if fault == 'suffix_reuse_prior':
            # Chunk 1's C_8 storage is handed back again for chunk 2.
            if held:
                return held[0]
            out = s7.copy()
            held.append(out)
            return out
        if fault == 'suffix_duplicate_output':
            out = np.zeros(len(s7), dtype=np.uint64)
            held.append(out)
            if len(held) > 1:
                return held[0]
            return out
        return s7.copy()

    api.response = prefix_response
    api.suffix_response = suffix_response
    p = panels(m, fixture_env, api)
    with pytest.raises(ValueError) as error:
        p.panel(config.SLOTS[0], 'train')
    assert 'private' not in str(error.value)
    assert error.value.__context__ is None and error.value.__cause__ is None
    with pytest.raises(ValueError, match='closed'):
        p.panel(config.SLOTS[1], 'train')
    assert cast(int, m.snapshot()['completed_real_blocks']) < 16 or fault in (
        'suffix_duplicate_output',)


@pytest.mark.parametrize('name', ['ROUTED64_KEY_ARCHIVE', 'ROUTED64_KEY_ARCHIVE_SHA256'])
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
    assert not api.reads and not api.samples and not api.prefix_calls
    counts(m, 0, 0)


@pytest.mark.parametrize('fault', ['archive_bytes', 'archive_sha', 'reader_exception',
                                   'equal_keys', 'train_pin', 'test_pin', 'sample_exception'])
def test_archive_or_plaintext_fault_precedes_labels(
    fixture_env: data._Settings, fault: str,
) -> None:
    api, m = FakeAPI(), meter()
    if fault == 'archive_bytes':
        api.raw = b'bad'
    elif fault == 'archive_sha':
        api.raw = bytes(reversed(_ARCHIVE))
    elif fault == 'equal_keys':
        raw = bytearray(_ARCHIVE)
        raw[40:48] = raw[32:40]
        api.raw = bytes(raw)
        fixture_env = data._Settings(train_rows=4, test_rows=4, train_sha=digest(TRAIN),
                                     test_sha=digest(TEST), archive_sha=sha256(api.raw).hexdigest(),
                                     chunk_rows=2)
    elif fault in ('train_pin', 'test_pin'):
        fixture_env = data._Settings(
            train_rows=4, test_rows=4,
            train_sha='0' * 64 if fault == 'train_pin' else digest(TRAIN),
            test_sha='0' * 64 if fault == 'test_pin' else digest(TEST),
            archive_sha=sha256(_ARCHIVE).hexdigest(), chunk_rows=2)
    elif fault == 'reader_exception':
        def read(path: Path, pin: str) -> bytes:
            raise RuntimeError('private archive path')
        api.read = read  # type: ignore[method-assign]
    else:
        def sample(meter: Meter, *, exclude: tuple[Words, ...], domain: str,
                   seed: int, rows: int) -> Words:
            raise RuntimeError('private sampler arguments')
        api.sample = sample  # type: ignore[method-assign]
    with pytest.raises(ValueError) as error:
        panels(m, fixture_env, api)
    assert 'private' not in str(error.value)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert not api.prefix_calls and not api.suffix_calls
    counts(m, 0, 0)


@pytest.mark.parametrize('change', [
    {'train_rows': 0}, {'test_rows': True}, {'chunk_rows': 0}, {'chunk_rows': 65537},
    {'chunk_rows': True}, {'archive_sha': 'bad'}, {'train_sha': 'bad'}, {'test_sha': 'bad'},
])
def test_bad_fixture_settings_do_not_read_or_sample(
    fixture_env: data._Settings, change: dict[str, object],
) -> None:
    from dataclasses import replace
    api, m = FakeAPI(), meter()
    settings = replace(fixture_env, **change)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='invalid panel configuration'):
        panels(m, settings, api)
    assert not api.reads and not api.samples and not api.prefix_calls


@pytest.mark.parametrize('result', [34, 33, True, 'exception'])
def test_fake_gate_reserves_before_verify_and_never_reads_keys(result: object) -> None:
    api, m = FakeAPI(), meter(43)
    api.verify_result = cast(int, result)
    calls: list[int] = []

    def prefix(cipher: str, points: Words, key: bytes, rounds: int) -> Words:
        calls.append(rounds)
        assert cipher == 'skinny' and key == _PUB_KEY
        assert tuple(map(int, points)) == _PUB_POINTS
        return points ^ np.uint64(rounds)

    # suffix(7, 8) must reproduce prefix(8): p ^ 7 ^ (7 ^ 8) == p ^ 8.
    api.prefix = prefix  # type: ignore[method-assign]
    api.suffix = lambda c, s7, k, a, b: s7 ^ np.uint64(7 ^ 8)  # type: ignore[method-assign, assignment]

    def action() -> None:
        counts(m, len(api.verifies) * 34, (len(api.verifies) - 1) * 34)
        if result == 'exception':
            raise RuntimeError('private provider arguments')

    api.verify_action = action
    if result == 34:
        data._gate(m, api.api())
        assert api.verifies == ['skinny'] and calls == [7, 8]
        counts(m, 43, 43)
    else:
        with pytest.raises(ValueError, match='^public gate failed$') as error:
            data._gate(m, api.api())
        assert error.value.__context__ is None and error.value.__cause__ is None
        counts(m, 34, 0)
        assert calls == []
    assert not api.reads and not api.samples


def test_gate_split_mismatch_or_alias_fails_closed() -> None:
    for fault in ('mismatch', 'alias', 'dup'):
        api, m = FakeAPI(), meter(43)
        api.prefix = lambda c, p, k, r: p ^ np.uint64(r)  # type: ignore[method-assign, assignment]
        if fault == 'mismatch':
            api.suffix = lambda c, s7, k, a, b: s7 ^ np.uint64(1)  # type: ignore[method-assign, assignment]
        elif fault == 'alias':
            api.suffix = lambda c, s7, k, a, b: s7  # type: ignore[method-assign, assignment]
        else:
            api.suffix = lambda c, s7, k, a, b: np.zeros(3, dtype=np.uint64)  # type: ignore[method-assign, assignment]
        with pytest.raises(ValueError, match='^public gate failed$'):
            data._gate(m, api.api())
        # The 9 consistency blocks stay reserved (attempted) but uncredited.
        counts(m, 43, 34)


def test_gate_denial_never_calls_unreserved() -> None:
    api, m = FakeAPI(), meter(34)
    api.prefix = lambda c, p, k, r: p  # type: ignore[method-assign, assignment]
    api.suffix = lambda c, s7, k, a, b: s7  # type: ignore[method-assign, assignment]
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        data._gate(m, api.api())
    counts(m, 34, 34)


def test_label_uniqueness_is_enforced(fixture_env: data._Settings) -> None:
    api, m = FakeAPI(), meter()
    api.response = lambda points: np.zeros(len(points), dtype=np.uint64)
    p = panels(m, fixture_env, api)
    with pytest.raises(ValueError, match='^invalid label panel$'):
        p.panel(config.SLOTS[0], 'train')


# ---------------------------------------------------------------- model (construction only)


def test_lstm_architecture_parameters_and_deterministic_init() -> None:
    import torch
    from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import model

    a = model.build(config.INIT_SEED)
    b = model.build(config.INIT_SEED)
    c = model.build(config.INIT_SEED + 1)
    assert type(a) is model.InverseSkinnyLSTM and isinstance(a, torch.nn.Module)
    assert a.lstm.input_size == 16 and a.lstm.hidden_size == 300 and a.lstm.num_layers == 2
    assert a.lstm.batch_first is True and a.lstm.dropout == 0.0
    assert a.head.in_features == 4 * 300 and a.head.out_features == 64
    assert {p.device.type for p in a.parameters()} == {'cpu'}
    assert {p.dtype for p in a.parameters()} == {torch.float32}
    total = sum(p.numel() for p in a.parameters())
    assert total == 1_180_864 == config.PARAMETERS
    assert sum(p.numel() for p in a.parameters() if p.requires_grad) == total
    # LSTM layer 0: 4*300*(16+300) + 2*4*300 = 381,600;
    # layer 1: 4*300*(300+300) + 2*4*300 = 722,400; head: 64*1200 + 64 = 76,864.
    assert (sum(p.numel() for p in a.lstm.parameters())
            + sum(p.numel() for p in a.head.parameters())) == total
    assert sum(p.numel() for p in a.head.parameters()) == 4 * 300 * 64 + 64 == 76_864
    assert 381_600 + 722_400 + 76_864 == total
    sa, sb, sc = (m.state_dict() for m in (a, b, c))
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert any(not torch.equal(sa[k], sc[k]) for k in sa)
    # Caller RNG is not advanced by build.
    state = torch.random.get_rng_state()
    model.build(99)
    assert torch.equal(torch.random.get_rng_state(), state)
    with pytest.raises(ValueError):
        model.build(-1)
    with pytest.raises(ValueError):
        model.build(True)
    # Sequence layout: verify actual InverseSkinnyLSTM.forward() wires exact column tokens
    # {col, 4+col, 8+col, 12+col} into self.lstm and flattened [N, 1200] into self.head.
    x = torch.arange(64, dtype=torch.float32).reshape(1, 64)
    seen_seq: list[torch.Tensor] = []
    seen_head: list[torch.Tensor] = []

    class SpyLSTM(torch.nn.Module):
        def forward(
            self, seq: torch.Tensor
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            seen_seq.append(seq.detach().clone())
            out = torch.arange(1 * 4 * 300, dtype=torch.float32).reshape(1, 4, 300)
            h = torch.zeros(2, 1, 300, dtype=torch.float32)
            return out, (h, h)

    class SpyHead(torch.nn.Module):
        def forward(self, flat: torch.Tensor) -> torch.Tensor:
            seen_head.append(flat.detach().clone())
            return torch.zeros(flat.shape[0], 64, dtype=torch.float32)

    spy_net = model.build(config.INIT_SEED)
    spy_net.lstm = SpyLSTM()  # type: ignore[assignment]
    spy_net.head = SpyHead()  # type: ignore[assignment]
    spy_out = spy_net(x)
    assert spy_out.shape == (1, 64) and len(seen_seq) == 1 and len(seen_head) == 1
    seq = seen_seq[0]
    assert seq.shape == (1, 4, 16)
    for col in range(4):
        expected: list[int] = []
        for row in range(4):
            nibble = 4 * row + col
            expected += list(range(4 * nibble, 4 * nibble + 4))
        assert seq[0, col].tolist() == expected
    expected_flat = torch.arange(1200, dtype=torch.float32).reshape(1, 1200)
    assert torch.equal(seen_head[0], expected_flat)
    # Shape/dtype rejection happens before any layer runs (guard would raise otherwise).
    for bad in (torch.zeros(1, 63), torch.zeros(1, 64, dtype=torch.float64),
                torch.zeros(64), torch.zeros(1, 1, 64), torch.zeros(1, 65),
                torch.zeros(2, 2, 4, 8), torch.zeros(1, 64, dtype=torch.float16)):
        with pytest.raises(ValueError, match='FP32 inputs shaped \\[N, 64\\]'):
            a(bad)


# ---------------------------------------------------------------- score


def fixture_score(rows: int = 65536, *, accuracy: float = 0.5, block: float = 0.0,
                  bce: float = 0.7, gain: float = 0.01) -> dict[str, object]:
    hits = [int(rows * accuracy)] * 64
    correct = sum(hits)
    r = score.radius(rows)
    center = correct / (64 * rows)
    blocks = int(rows * block)
    from math import log

    const_blocks = min(blocks, 1)
    const_correct = correct if const_blocks == blocks else rows * 32
    const_hits = [const_correct // 64] * 64
    for i in range(const_correct % 64):
        const_hits[i] += 1
    const_acc = const_correct / (64 * rows)
    const_bce = max(bce + gain, (64 * rows - const_correct) / (64 * rows) * log(2) + 0.01)
    model = dict(rows=rows, correct_bits=correct, total_bits=64 * rows,
                 correct_blocks=blocks, accuracy=center, block_accuracy=blocks / rows,
                 bce=bce, ci_lo=max(0.0, center - r), ci_hi=min(1.0, center + r))
    constant = dict(rows=rows, correct_bits=const_correct, total_bits=64 * rows,
                    correct_blocks=const_blocks, accuracy=const_acc,
                    block_accuracy=const_blocks / rows, bce=const_bce,
                    ci_lo=max(0.0, const_acc - r), ci_hi=min(1.0, const_acc + r))
    groups = {}
    for name, (start, stop) in score.GROUPS.items():
        c = sum(hits[start:stop])
        cc = sum(const_hits[start:stop])
        groups[name] = dict(start=start, stop=stop,
                            model=dict(correct_bits=c, total_bits=rows * (stop - start),
                                       accuracy=c / (rows * (stop - start))),
                            constant=dict(correct_bits=cc, total_bits=rows * (stop - start),
                                          accuracy=cc / (rows * (stop - start))))
    return dict(model=model, constant=constant, bce_gain=const_bce - bce,
                per_bit=dict(rows=rows, model_correct=hits), groups=groups)


def test_score_radius_is_four_item_family() -> None:
    from math import log, sqrt

    assert score.CI_FAMILY_SIZE == 4
    assert score.radius(65536) == sqrt(log(2 * 4 / .05) / (2 * 65536))
    # Rows 0..1 of the 4x4 nibble state are bits [0, 32); rows 2..3 are [32, 64).
    assert score.GROUPS == {'high': (0, 32), 'low': (32, 64)}
    for value in (fixture_score(), fixture_score(accuracy=1.0, block=1.0, bce=0.001)):
        score.validate(value, 'skinny', rows=65536)
        score.validate(value, rows=65536)
    with pytest.raises(ValueError):
        score.validate(fixture_score(), 'speck', rows=65536)


def test_score_artificial_measure_compact_and_valid() -> None:
    train = np.array([[0, 1] * 32, [1, 0] * 32, [1] * 64], dtype=np.uint8)
    test = np.array([[0, 1] * 32, [1, 0] * 32], dtype=np.uint8)
    logits = np.array([[-2.0, 2.0] * 32, [2.0, -2.0] * 32], dtype=np.float32)
    result = score.measure('skinny', train, logits, test)
    assert set(result) == {'model', 'constant', 'bce_gain', 'per_bit', 'groups'}
    assert set(cast(dict[str, object], result['model'])) == {
        'rows', 'correct_bits', 'total_bits', 'correct_blocks', 'accuracy', 'block_accuracy',
        'bce', 'ci_lo', 'ci_hi'}
    # Model logits >= 0 predict [0,1]*32 / [1,0]*32: all 64 bits right per row.
    # TRAIN majority is all-ones (ties favour 1), so TEST scores 32/64 per row.
    assert cast(dict[str, object], result['groups'])['high'] == {
        'start': 0, 'stop': 32,
        'model': {'correct_bits': 64, 'total_bits': 64, 'accuracy': 1.0},
        'constant': {'correct_bits': 32, 'total_bits': 64, 'accuracy': 0.5}}
    m = cast(dict[str, object], result['model'])
    assert m['correct_blocks'] == 2 and m['block_accuracy'] == 1.0 and m['accuracy'] == 1.0
    assert cast(dict[str, list[int]], result['per_bit'])['model_correct'] == [2] * 64
    score.validate(result, 'skinny', rows=2)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('fault', ['rows', 'ci', 'bce', 'bit', 'block', 'constant_blocks',
                                   'per_bit', 'groups', 'gain', 'extra'])
def test_score_validate_rejects_inconsistency(fault: str) -> None:
    v = json.loads(json.dumps(fixture_score()))
    if fault == 'rows':
        cast(dict[str, object], v['model'])['rows'] = 32768
    elif fault == 'ci':
        cast(dict[str, object], v['model'])['ci_lo'] = 0.49
    elif fault == 'bce':
        cast(dict[str, object], v['model'])['bce'] = 0.0
    elif fault == 'bit':
        cast(dict[str, object], v['model'])['correct_bits'] = 64 * 65536
    elif fault == 'block':
        cast(dict[str, object], v['model'])['correct_blocks'] = 1
    elif fault == 'constant_blocks':
        cast(dict[str, object], v['constant'])['correct_blocks'] = 2
        cast(dict[str, object], v['constant'])['block_accuracy'] = 2 / 65536
    elif fault == 'per_bit':
        cast(dict[str, object], v['per_bit'])['model_correct'] = [0] * 63
    elif fault == 'groups':
        cast(dict[str, object], v['groups'])['low'] = cast(dict[str, object], v['groups'])['high']
    elif fault == 'gain':
        v['bce_gain'] = 0.5
    else:
        v['extra'] = 1
    with pytest.raises(ValueError):
        score.validate(v, 'skinny', rows=65536)


def test_aggregate_decisions_and_stage_b1_gate() -> None:
    # Whole-block correctness implies 100% bit accuracy, so the gate fixture is perfect.
    perfect = fixture_score(accuracy=1.0, block=1.0, bce=0.001)
    good = fixture_score(accuracy=0.9, block=0.0, bce=0.3)
    random = fixture_score(accuracy=0.5, block=0.0, bce=0.7, gain=0.001)
    out = score.aggregate({s: perfect for s in config.SLOTS})
    assert out == {'cipher': 'skinny', 'source_round': 8, 'target_round': 7,
                   'decision': 'PREDICTABLE', 'usable_threshold': 0.98,
                   'stage_b1_gate_passed': True, 'min_block_accuracy': 1.0,
                   'min_bit_accuracy': pytest.approx(1.0)}
    out = score.aggregate({s: good for s in config.SLOTS})
    assert out['decision'] == 'PREDICTABLE' and out['stage_b1_gate_passed'] is False
    assert out['min_bit_accuracy'] == pytest.approx(0.9, rel=1e-4)
    assert out['min_block_accuracy'] == 0.0
    out = score.aggregate({s: random for s in config.SLOTS})
    assert out['decision'] == 'NEAR_RANDOM' and out['stage_b1_gate_passed'] is False
    mixed = score.aggregate({config.SLOTS[0]: good, config.SLOTS[1]: random})
    assert mixed['decision'] == 'INCONCLUSIVE' and mixed['stage_b1_gate_passed'] is False
    # PREDICTABLE bits but one key below the 98% block gate.
    partial = fixture_score(accuracy=0.99, block=0.979, bce=0.3)
    score.validate(partial, 'skinny', rows=65536)
    out = score.aggregate({config.SLOTS[0]: perfect, config.SLOTS[1]: partial})
    assert out['decision'] == 'PREDICTABLE' and out['stage_b1_gate_passed'] is False
    assert out['min_block_accuracy'] == pytest.approx(0.979, rel=1e-4)
    with pytest.raises(ValueError):
        score.aggregate({config.SLOTS[0]: good})
    with pytest.raises(ValueError):
        score.aggregate({config.SLOTS[0]: good, 'skinny-r8-to-r7-k03': good})


# ---------------------------------------------------------------- report fixtures


def audit(rows_train: int = 3, rows_test: int = 2) -> dict[str, object]:
    return dict(
        train_rows=rows_train, test_rows=rows_test,
        train_plaintext_sha256=config.TRAIN_PLAINTEXT_SHA256,
        test_plaintext_sha256=config.TEST_PLAINTEXT_SHA256,
        key_archive_sha256=config.KEY_ARCHIVE_SHA256,
        key_archives={'routed64-v1': {'sha256': config.KEY_ARCHIVE_SHA256, 'bytes': 80}},
        key_sha256={'skinny': {f'k{k:02d}': sha256(f'public-skinny-{k}'.encode()).hexdigest()
                               for k in (1, 2)}},
        key_archive_ids={'skinny': 'routed64-v1'},
    )


def seed(source: dict[str, str]) -> dict[str, object]:
    return dict(method=config.METHOD, model_identity=config.MODEL_IDENTITY,
                source_sha256=identity.canonical_sha(source), keys={}, activated={},
                boundary=None, bindings={})


def complete(settings: training._Settings, score_fn: Callable[[], dict[str, object]]
             ) -> dict[str, object]:
    source = {'cipher_lab_plugins/public_fixture.py': 'f' * 64}
    source_sha = identity.canonical_sha(source)
    tr, te = settings.train_rows, settings.test_rows
    train_sha, test_sha = settings.train_plaintext_sha256, settings.test_plaintext_sha256
    public = {**audit(tr, te), 'train_plaintext_sha256': train_sha,
              'test_plaintext_sha256': test_sha}
    test = {**seed(source), **public}
    keys: dict[str, object] = {}
    arms: dict[str, object] = {}
    bindings: dict[str, object] = {}
    artifacts: dict[str, object] = {}
    steps = (tr + settings.batch_size - 1) // settings.batch_size
    for slot, (_, _, key) in config.CELLS.items():
        desc = identity.descriptor(slot, key_sha256=identity.key_digest(public, slot),
                                   source_sha256=source_sha)
        selected = dict(epoch=settings.epochs, step=settings.epochs * steps, train_bce=0.7,
                        ref=f'model/{slot}.pt', sha256=sha256(slot.encode()).hexdigest())
        binding = dict(descriptor=desc, checkpoint_identity=identity.literal(desc),
                       selected=selected)
        bindings[slot] = binding
        arms[slot] = dict(
            slot=slot, cipher='skinny', rounds=8, key=key, init_seed=config.INIT_SEED,
            parameters=config.PARAMETERS, encoding_sha=desc['encoding_sha256'],
            epochs_completed=settings.epochs, fit_attempted=True, fit_completed=True,
            best_reloaded=True, test_activated=True, **binding,
            train=[dict(epoch=e, step=e * steps, train_bce=0.7)
                   for e in range(1, settings.epochs + 1)],
            train_panel=dict(rows=tr, plaintext_sha256=train_sha),
            test_panel=dict(rows=te, plaintext_sha256=test_sha),
        )
        keys[slot] = score_fn()
        artifacts[f'model/{slot}.pt'] = dict(kind='model', bytes=4096,
                                             sha256=selected['sha256'])
    counts = {f'{stage}_{unit}': n for stage in ('attempted', 'completed')
              for unit, n in settings.caps().items()}
    counts.update(wall_elapsed_seconds=1.0, cpu_elapsed_seconds=1.0, rss_bytes=0)
    forwards = dict.fromkeys(('attempted', 'completed'), len(config.SLOTS) * te)
    work = config.work_summary(counts, arms, test_forwards=forwards)
    test.update(keys=keys, activated=dict.fromkeys(config.SLOTS, True), bindings=bindings,
                boundary=score.aggregate(keys), work=work)
    policy = dict(schema=2, wall_seconds=config.WALL_SECONDS, cpu_seconds=config.CPU_SECONDS,
                  deadline_utc='2026-12-23T00:00:00+00:00', rss_stop_bytes=config.RSS_BYTES,
                  output_bytes=config.OUTPUT_BYTES, **settings.caps())
    summary = dict(
        method=config.METHOD, model_identity=config.MODEL_IDENTITY, source_sha256=source_sha,
        test=test, arms=arms, panel=public,
        device=dict(uuid=config.GPU_UUID, physical_gpu_index=0, logical_device='cuda:0',
                    name='NVIDIA RTX A6000', free_bytes=config.GPU_FREE_BYTES),
        work=work, phase='COMPLETE', active_slot=None, public_kat='PASSED',
        test_admitted=True, dev_selections=0, retry_count=0,
        train_plaintext_sha256=train_sha, test_plaintext_sha256=test_sha,
    )
    return dict(schema=1, status='SUCCEEDED', run_id=config.RUN_ID,
                run_ref=f'data/{config.RUN_ID}/run.json', run_sha256='e' * 64, source=source,
                recipe=settings.recipe(), policy=policy, counts=counts, summary=summary,
                artifacts=artifacts)


@pytest.fixture
def small() -> training._Settings:
    # Artificial P pins for three/two synthetic rows; never the production pins.
    return training._Settings(
        train_rows=3, test_rows=2, batch_size=2, epochs=2,
        train_plaintext_sha256=sha256(np.arange(3, dtype='<u8').tobytes()).hexdigest(),
        test_plaintext_sha256=sha256((np.arange(2, dtype='<u8') + 32).tobytes()).hexdigest())


def test_report_validate_complete_and_files(small: training._Settings) -> None:
    saved = complete(small, lambda: fixture_score(2))
    report._validate_complete(saved, report._Settings(small.recipe()))
    # Production validation is pinned to the exact production recipe, not a fixture.
    with pytest.raises(ValueError):
        report.validate_complete(saved)
    files = report._report_files(saved, report._Settings(small.recipe()))
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    md = files['report.md'].decode()
    html = files['index.html'].decode()
    assert json.loads(files['source.json']) == {
        'schema': 1, 'run_id': config.RUN_ID, 'run_ref': f'data/{config.RUN_ID}/run.json',
        'run_sha256': 'e' * 64}
    assert 'SKINNY R8→R7' in md and 'skinny-r8-to-r7-k01' in md and 'high' in md and 'low' in md
    assert '阶段 B1 门禁' in md and 'CI' in md and 'stage' not in md.split('## 阶段 B1 门禁')[1]
    assert sha256(b'skinny-r8-to-r7-k01').hexdigest() in md and '4096' in md
    assert escape_check(md, html)
    assert '<script' not in html
    assert html.count('<polyline') == 2 and html.count('<rect') == 2
    serialized = json.dumps(saved).lower()
    assert not any(t in serialized for t in ('label_sha', 'train_ones', 'majority":',
                                             'frequency":', 'keys.bin', 'c8_sha', 's7_sha'))


def escape_check(md: str, html: str) -> bool:
    from html import escape
    return escape(md) in html


@pytest.mark.parametrize('fault', [
    'status', 'source', 'model_identity', 'method', 'duplicate_sha', 'binding', 'artifact',
    'boundary', 'caps', 'device', 'gpu_name', 'gpu_index', 'free', 'count_cap', 'curve', 'flags',
    'panel', 'arm_train_panel', 'arm_test_panel', 'p_sha', 'selected', 'key_archive', 'extra64',
    'wrong_rows', 'phase',
])
def test_report_rejects_incomplete_or_inconsistent(small: training._Settings, fault: str) -> None:
    saved = complete(small, lambda: fixture_score(2))
    s = mapping(saved['summary'])
    t = mapping(s['test'])
    arms = mapping(s['arms'])
    first = mapping(arms[config.SLOTS[0]])
    if fault == 'status':
        saved['status'] = 'FAILED'
    elif fault == 'source':
        mapping(saved['source'])['cipher_lab_plugins/public_fixture.py'] = '0' * 64
    elif fault == 'model_identity':
        s['model_identity'] = 'other'
    elif fault == 'method':
        t['method'] = 'other'
    elif fault == 'duplicate_sha':
        mapping(mapping(t['bindings'])[config.SLOTS[1]])['selected'] = dict(
            mapping(first['selected']))
    elif fault == 'binding':
        first['descriptor'] = dict(mapping(first['descriptor']), key_sha256='f' * 64)
    elif fault == 'artifact':
        mapping(saved['artifacts'])['model/skinny-r8-to-r7-k01.pt'] = dict(
            kind='model', bytes=4096, sha256='0' * 64)
    elif fault == 'boundary':
        t['boundary'] = dict(mapping(t['boundary']), decision='PREDICTABLE')
    elif fault == 'caps':
        mapping(saved['counts'])['completed_real_blocks'] = 0
    elif fault == 'device':
        mapping(s['device'])['uuid'] = 'GPU-x'
    elif fault == 'gpu_name':
        mapping(s['device'])['name'] = 'NVIDIA RTX 4090'
    elif fault == 'gpu_index':
        mapping(s['device'])['physical_gpu_index'] = 1
    elif fault == 'free':
        mapping(s['device'])['free_bytes'] = 1
    elif fault == 'count_cap':
        del mapping(saved['policy'])['real_blocks']
    elif fault == 'curve':
        first['train'] = first['train'][:-1]  # type: ignore[index]
    elif fault == 'flags':
        first['best_reloaded'] = False
    elif fault == 'panel':
        mapping(s['panel'])['train_rows'] = 99
    elif fault == 'arm_train_panel':
        del first['train_panel']
    elif fault == 'arm_test_panel':
        mapping(first['test_panel'])['plaintext_sha256'] = '0' * 64
    elif fault == 'p_sha':
        s['train_plaintext_sha256'] = '0' * 64
    elif fault == 'selected':
        mapping(first['selected'])['epoch'] = 1
    elif fault == 'key_archive':
        mapping(t['key_archives'])['simeck-cham-v1'] = {'sha256': 'd' * 64, 'bytes': 64}
    elif fault == 'extra64':
        first['encoding_sha'] = 'f' * 64
    elif fault == 'wrong_rows':
        t['test_rows'] = 5
    elif fault == 'phase':
        s['phase'] = 'TEST_SCORED'
    with pytest.raises((ValueError, KeyError, TypeError)):
        report._validate_complete(saved, report._Settings(small.recipe()))


def test_report_failed_run_is_robust_to_missing_fields(small: training._Settings) -> None:
    saved = complete(small, lambda: fixture_score(2))
    saved['status'] = 'FAILED'
    s = mapping(saved['summary'])
    # Compact failure: only reason + committed test evidence survive.
    saved['summary'] = {'reason': 'KAT_FAILED', 'test': dict(mapping(s['test']), keys={},
                                                              activated={}, bindings={},
                                                              boundary=None,
                                                              work=None)}
    saved['artifacts'] = {}
    saved['counts'] = {}
    saved['policy'] = {}
    files = report._report_files(saved, report._Settings(small.recipe()))
    md = files['report.md'].decode()
    assert 'FAILED' in md and '0/2' in md and 'UNKNOWN' in md and '未提交' in md
    assert '— | — |' in md
    with pytest.raises(ValueError):
        report.validate_complete(saved)
    # An identity-less TEST record is rejected, never silently rendered.
    saved['summary'] = {'reason': 'X', 'test': {}}
    with pytest.raises(ValueError):
        report._report_files(saved, report._Settings(small.recipe()))
    # Device failure before KAT: seed TEST with no audit at all.
    saved['summary'] = {'reason': 'DEVICE_FAILED', 'test': seed(
        {'cipher_lab_plugins/public_fixture.py': 'f' * 64})}
    files = report._report_files(saved, report._Settings(small.recipe()))
    assert 'FAILED' in files['report.md'].decode() and '0/2' in files['report.md'].decode()
    for bad in ({**saved, 'status': 'WEIRD'}, {**saved, 'run_id': 'other'},
                {**saved, 'run_ref': 'data/other/run.json'}):
        with pytest.raises(ValueError):
            report._report_files(bad, report._Settings(small.recipe()))


# ---------------------------------------------------------------- training cycle


@pytest.mark.parametrize('fault', [None, 'restore', 'corrupt', 'duplicate_request', 'early_test'])
def test_owned_two_slot_cycle_artificial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    train_sha = sha256(np.arange(32, dtype='<u8').tobytes()).hexdigest()
    test_sha = sha256((np.arange(16, dtype='<u8') + 64).tobytes()).hexdigest()
    settings = training._Settings(train_rows=32, test_rows=16, batch_size=8, epochs=2,
                                  train_plaintext_sha256=train_sha,
                                  test_plaintext_sha256=test_sha)
    recipe = settings.recipe()
    assert recipe['epochs'] == 2 and recipe['train_rows'] == 32 and recipe['batch_size'] == 8
    caps = cast(dict[str, int], recipe['count_caps'])
    assert caps['real_blocks'] == 43 + 2 * 2 * (32 + 16)
    assert caps['optimizer_updates'] == 2 * 2 * 4
    assert recipe['updates_per_fit'] == 8
    assert cast(dict[str, object], recipe['panel'])['train_plaintext_sha256'] == train_sha
    now = datetime(2026, 12, 23, tzinfo=UTC)
    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS,
                    (now + timedelta(hours=48)).isoformat(), **settings.caps(),
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES)
    source = {'cipher_lab_plugins/public_fake.py': 'a' * 64}
    monkeypatch.setenv(config.SOURCE_PIN_ENV, identity.canonical_sha(source))
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(source))
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 10)
    monkeypatch.setattr(
        cli, '_device',
        lambda: dict(uuid=config.GPU_UUID, physical_gpu_index=0, logical_device='cuda:0',
                     name='NVIDIA RTX A6000', free_bytes=config.GPU_FREE_BYTES))
    monkeypatch.setattr(old, 'seeded_order',
                        lambda rows, seed: lambda epoch: np.arange(rows, dtype=np.intp))
    label_shas: list[str] = []

    def no_label_sha(self: r45.Panel) -> str:
        label_shas.append('x')
        raise AssertionError('label SHA must not be requested')

    monkeypatch.setattr(r45.Panel, 'label_sha256', property(no_label_sha))
    requests: list[tuple[str, str]] = []
    states: dict[str, str] = {}
    validations: list[str] = []
    model_dir = tmp_path / 'models' / config.RUN_ID
    c8_digest = digest(np.arange(32, dtype='<u8') ^ np.uint64(0xDEAD))

    attempted: set[tuple[str, str]] = set()

    class Panels:
        def __init__(self, meter: Meter) -> None:
            self.meter = meter
            self.audit = {**audit(32, 16), 'train_plaintext_sha256': train_sha,
                          'test_plaintext_sha256': test_sha}

        def panel(self, slot: str, split: str) -> Panel:
            # Mirror the production provider: reject repeats before reserving.
            if (slot, split) in attempted:
                raise ValueError('label panel already requested')
            attempted.add((slot, split))
            requests.append((slot, split))
            if split == 'test':
                assert states[slot] == 'active'
            n = 32 if split == 'train' else 16
            self.meter.reserve('real_blocks', 2 * n)
            self.meter.complete('real_blocks', 2 * n)
            # Model input is C_8 (keyed); the public pin must be P's SHA-256.
            # Paired complements keep S_7 unique per row and exact 50% bit balance.
            base = 64 if split == 'test' else 0
            c8 = (np.arange(n, dtype=np.uint64) + base) ^ np.uint64(0xDEAD)
            mask = np.uint64((1 << 64) - 1)
            s7 = np.array(
                [base + (i // 2) if i % 2 == 0 else (base + (i // 2)) ^ int(mask)
                 for i in range(n)],
                dtype=np.uint64,
            )
            return Panel(c8, _binary(s7), train_sha if split == 'train' else test_sha)

    class Fake:
        def __init__(self, slot: str) -> None:
            self.slot, self.steps = slot, 0
            states[slot] = 'fit'

        def train_forward(self, x: Floats) -> Callable[[Labels], float]:
            return lambda y: 0.7

        def update(self) -> None:
            self.steps += 1

        def dump(self) -> bytes:
            assert self.steps == 8
            return self.slot.encode().ljust(32, b'.')

        def restore(self, raw: bytes) -> None:
            assert raw == self.dump()
            if self.slot == config.SLOTS[1] and fault == 'restore':
                raise ValueError('bad strict restore')
            states[self.slot] = 'cpu'

        def activate(self) -> None:
            assert states[self.slot] == 'cpu'
            states[self.slot] = 'active'
            if self.slot == config.SLOTS[1] and fault == 'corrupt':
                # Damaged after activation: the pre-TEST readback must catch it.
                path = model_dir / f'{self.slot}.pt'
                raw = path.read_bytes()
                path.write_bytes(b'!' + raw[1:])

        def predict(self, x: Floats) -> Floats:
            if self.slot == config.SLOTS[1] and fault == 'duplicate_request':
                # A caught repeat request must not consume budget or poison the run.
                with pytest.raises(ValueError, match='already requested'):
                    assert owner is not None
                    owner.panel(self.slot, 'test')
            return np.zeros_like(x)

    public: dict[str, object] = {}
    owner: Panels | None = None

    def make(slot: str, arm: dict[str, object]) -> Fake:
        assert public
        desc = identity.descriptor(slot, key_sha256=identity.key_digest(public, slot),
                                   source_sha256=identity.canonical_sha(source))
        arm.update(descriptor=desc, checkpoint_identity=identity.literal(desc),
                   parameters=config.PARAMETERS, encoding_sha=desc['encoding_sha256'])
        return Fake(slot)

    def gate(meter: Meter) -> None:
        meter.reserve('real_blocks', 43)
        meter.complete('real_blocks', 43)

    def validate(saved: dict[str, object]) -> None:
        assert read_saved(tmp_path, config.RUN_ID)['status'] == 'RUNNING'
        validations.append('RUNNING')
        report._validate_complete(saved, report._Settings(recipe))

    original_provider = Panels

    def provider(meter: Meter) -> Panels:
        nonlocal owner
        owner = original_provider(meter)
        if fault == 'early_test':
            with pytest.raises(ValueError, match='TEST requires completed TRAIN'):
                owner.panel(config.SLOTS[0], 'test')
        return owner

    def execute(meter: Meter, store: RunStore, summary: dict[str, object], *,
                test_forwards: dict[str, int]) -> None:
        training._run(meter, store, summary, settings=settings, gate=gate, provider=provider,
                      make=make, public_audit=public, validate=validate,
                      test_forwards=test_forwards)

    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, '_report',
                        lambda saved: report._report_files(saved, report._Settings(recipe)))
    code = cli._run(tmp_path, config.RUN_ID, recipe, policy, Clocks(utc=lambda: now))
    raw_saved = json.loads((tmp_path / 'data' / config.RUN_ID / 'run.json').read_bytes())
    summary = mapping(raw_saved['summary'])
    test = mapping(summary['test'])
    assert test['method'] == config.METHOD and test['source_sha256'] == identity.canonical_sha(
        source)
    assert not label_shas
    if fault != 'corrupt':  # A corrupt model seals into the compact {reason, test} record.
        assert summary['model_identity'] == config.MODEL_IDENTITY
    if fault in (None, 'duplicate_request'):
        assert code == 0 and raw_saved['status'] == 'SUCCEEDED'
        assert validations == ['RUNNING']
        assert requests == [(s, sp) for s in config.SLOTS for sp in ('train', 'test')]
        saved = read_saved(tmp_path, config.RUN_ID)
        report._validate_complete(saved, report._Settings(recipe))
        files = report._report_files(saved, report._Settings(recipe))
        # Production pins reject the fixture recipe.
        with pytest.raises(ValueError):
            report.validate_complete(saved)
        written = tmp_path / 'result' / config.RUN_ID / 'report.md'
        assert written.read_bytes() == files['report.md']
        assert (tmp_path / 'result' / config.RUN_ID / 'index.html').is_file()
        assert (tmp_path / 'result' / config.RUN_ID / 'source.json').is_file()
        c = mapping(raw_saved['counts'])
        assert c['completed_real_blocks'] == 43 + 2 * 2 * (32 + 16) == 235
        assert c['completed_optimizer_updates'] == 2 * 2 * 4
        assert c['completed_forward_rows'] == 2 * 2 * 32 + 2 * 16
        for split in ('train', 'test'):
            assert summary[f'{split}_plaintext_sha256'] == (
                train_sha if split == 'train' else test_sha)
            for slot in config.SLOTS:
                panel_record = mapping(mapping(summary['arms'])[slot])[f'{split}_panel']
                assert panel_record == {'rows': 32 if split == 'train' else 16,
                                        'plaintext_sha256': train_sha if split == 'train'
                                        else test_sha}
        work = mapping(summary['work'])
        assert work['completed_test_forward_rows'] == 32
        assert work['completed_train_presentations'] == 2 * 2 * 32
        boundary = mapping(test['boundary'])
        assert boundary['cipher'] == 'skinny' and boundary['source_round'] == 8
        assert boundary['target_round'] == 7 and boundary['stage_b1_gate_passed'] is False
        # 16 artificial TEST rows give a wide 4-item interval around 50%: INCONCLUSIVE.
        assert boundary['decision'] == 'INCONCLUSIVE'
        assert boundary['min_block_accuracy'] == 0.0
        assert boundary['min_bit_accuracy'] == pytest.approx(0.5)
    else:
        assert code == 4 and raw_saved['status'] == 'FAILED'
        # Slot 0 commits; slot 1 fails at strict reload (restore) or at the
        # pre-TEST readback of its damaged model (corrupt), before its TEST labels.
        # early_test is caught by the provider itself and never reaches TEST.
        if fault in ('restore', 'corrupt'):
            assert set(mapping(test['keys'])) == {config.SLOTS[0]}
            assert (config.SLOTS[1], 'test') not in requests
            assert mapping(summary)['reason'] == ('BEST_RELOAD_FAILED' if fault == 'restore'
                                                 else 'HASH_MISMATCH')
        assert test['boundary'] is None
    # Privacy: no C_8 hash, raw key or archive path in any public artifact.
    for path in (tmp_path / 'data' / config.RUN_ID).rglob('*'):
        if path.is_file():
            serialized = path.read_bytes().lower()
            assert c8_digest.encode() not in serialized
            assert b'keys.bin' not in serialized
            assert b'label_sha' not in serialized
    for path in (tmp_path / 'result' / config.RUN_ID).rglob('*'):
        if path.is_file():
            serialized = path.read_bytes().lower()
            assert c8_digest.encode() not in serialized and b'keys.bin' not in serialized


# ---------------------------------------------------------------- runtime.device()


def test_runtime_device_rejects_wrong_environment_uuid_count_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import runtime

    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: type('P', (), {
        'uuid': 'GPU-' + config.GPU_UUID[4:].upper(), 'name': 'NVIDIA RTX A6000',
        'total_memory': 49152 * 2**20})())
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda d: (config.GPU_FREE_BYTES, 0))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config.GPU_UUID)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    out = runtime.device()
    assert out['uuid'] == config.GPU_UUID and out['physical_gpu_index'] == 0
    assert out['logical_device'] == 'cuda:0' and out['visible_count'] == 1
    assert out['free_bytes'] == config.GPU_FREE_BYTES and out['name'] == 'NVIDIA RTX A6000'
    # Wrong env UUID
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-other')
    with pytest.raises(ValueError, match='environment'):
        runtime.device()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config.GPU_UUID)
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG')
    with pytest.raises(ValueError, match='environment'):
        runtime.device()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    # Wrong card count
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    with pytest.raises(ValueError, match='device count'):
        runtime.device()
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    # Wrong UUID
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: type('P', (), {
        'uuid': 'GPU-00000000-0000-0000-0000-000000000000', 'name': 'NVIDIA RTX A6000',
        'total_memory': 1})())
    with pytest.raises(ValueError, match='identity'):
        runtime.device()
    # Wrong GPU name (must match report.py at admission time)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: type('P', (), {
        'uuid': 'GPU-' + config.GPU_UUID[4:], 'name': 'NVIDIA RTX 4090',
        'total_memory': 49152 * 2**20})())
    with pytest.raises(ValueError, match='identity'):
        runtime.device()
    # Insufficient memory
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: type('P', (), {
        'uuid': 'GPU-' + config.GPU_UUID[4:], 'name': 'NVIDIA RTX A6000',
        'total_memory': 49152 * 2**20})())
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda d: (config.GPU_FREE_BYTES - 1, 0))
    with pytest.raises(ValueError, match='memory'):
        runtime.device()
    # routed64_frontier's GPU1 UUID is not accepted.
    from cipher_lab_plugins.direct_block import routed64_frontier
    assert routed64_frontier.config.GPU_UUID != config.GPU_UUID


def test_cli_device_delegates_to_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import runtime

    monkeypatch.setattr(runtime, 'device', lambda: {'ok': 1})
    assert cli._device() == {'ok': 1}


# ---------------------------------------------------------------- CLI admission


@pytest.mark.parametrize('pin', [None, 'bad', 'F' * 64])
def test_missing_or_malformed_pin_no_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: str | None
) -> None:
    monkeypatch.delenv(config.SOURCE_PIN_ENV, raising=False)
    if pin is not None:
        monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
    policy = Policy(2, 1, 1, '2026-12-23T00:00:00Z', **config.CAPS, rss_stop_bytes=config.RSS_BYTES,
                    output_bytes=config.OUTPUT_BYTES)
    assert cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, Clocks()) == 4
    assert not list(tmp_path.iterdir())


def test_wrong_run_id_rejected_before_pin(tmp_path: Path) -> None:
    policy = Policy(2, 1, 1, '2026-12-23T00:00:00Z', **config.CAPS, rss_stop_bytes=config.RSS_BYTES,
                    output_bytes=config.OUTPUT_BYTES)
    assert cli._run(tmp_path, 'other-run', config.recipe(), policy, Clocks()) == 2
    assert not list(tmp_path.iterdir())


def test_wrong_pin_hash_is_source_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = {'cipher_lab_plugins/public_fake.py': 'a' * 64}
    monkeypatch.setenv(config.SOURCE_PIN_ENV, 'b' * 64)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(source))
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 0)
    monkeypatch.setattr(cli, '_device', lambda: pytest.fail('device must not run'))
    policy = Policy(2, 1, 1, '2026-12-23T00:00:00Z', **config.CAPS, rss_stop_bytes=config.RSS_BYTES,
                    output_bytes=config.OUTPUT_BYTES)
    code = cli._run(tmp_path, config.RUN_ID, config.recipe(), policy,
                    Clocks(utc=lambda: datetime(2026, 12, 21, tzinfo=UTC)))
    # The pin is checked inside claim: a mismatch never claims a destination.
    assert code == 4
    assert not (tmp_path / 'data' / config.RUN_ID).exists()


def test_source_change_after_claim_keeps_initial_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = {'cipher_lab_plugins/public_fake.py': 'a' * 64}
    changed = {'cipher_lab_plugins/public_fake.py': 'b' * 64}
    calls = 0

    def source() -> dict[str, str]:
        nonlocal calls
        calls += 1
        return original if calls == 1 else changed

    monkeypatch.setenv(config.SOURCE_PIN_ENV, identity.canonical_sha(original))
    monkeypatch.setattr(cli, 'source_identity', source)
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 0)
    monkeypatch.setattr(cli, '_device', lambda: pytest.fail('device must not run'))
    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, '2026-12-23T00:00:00Z',
                    **config.CAPS, rss_stop_bytes=config.RSS_BYTES,
                    output_bytes=config.OUTPUT_BYTES)
    assert cli._run(tmp_path, config.RUN_ID, config.recipe(), policy,
                    Clocks(utc=lambda: datetime(2026, 12, 21, tzinfo=UTC))) == 4
    saved = read_saved(tmp_path, config.RUN_ID)
    assert saved['status'] == 'FAILED'
    assert mapping(saved['summary'])['reason'] == 'SOURCE_CHANGED'
    assert mapping(mapping(saved['summary'])['test'])['source_sha256'] == identity.canonical_sha(
        original)


def test_initial_failure_has_actual_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = {'cipher_lab_plugins/public_fake.py': 'a' * 64}
    pin = identity.canonical_sha(source)
    monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(source))
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 0)
    monkeypatch.setattr(cli, '_device', lambda: {})
    seen: list[dict[str, object]] = []

    def execute(meter: Meter, store: RunStore, summary: dict[str, object], *,
                test_forwards: dict[str, int]) -> None:
        seen.append(dict(summary))
        assert mapping(summary['test'])['source_sha256'] == pin
        summary['phase'] = 'KAT'
        raise ValueError('fixture KAT fail; no real KAT called')

    monkeypatch.setattr(cli, '_execute', execute)
    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, '2026-12-23T00:00:00Z',
                    **config.CAPS, rss_stop_bytes=config.RSS_BYTES,
                    output_bytes=config.OUTPUT_BYTES)
    code = cli._run(tmp_path, config.RUN_ID, config.recipe(), policy,
                    Clocks(utc=lambda: datetime(2026, 12, 21, tzinfo=UTC)))
    assert code == 4
    saved = read_saved(tmp_path, config.RUN_ID)
    summary = mapping(saved['summary'])
    assert mapping(summary['test'])['source_sha256'] == pin
    assert summary['model_identity'] == config.MODEL_IDENTITY and summary['phase'] == 'KAT'
    assert seen and seen[0]['test']


def test_cli_main_check_validates_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(['check', '--config', str(_ROOT / _CONFIG)]) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'VALID'
    bad = tmp_path / 'bad.json'
    value = config.recipe()
    value['epochs'] = 99
    bad.write_text(json.dumps(value), encoding='utf-8')
    assert cli.main(['check', '--config', str(bad)]) == 2


def test_source_identity_is_stdlib_covers_runtime_closure_and_rejects_shadow(
    tmp_path: Path,
) -> None:
    for name in ('src', 'plugins', 'configs'):
        import shutil
        shutil.copytree(_ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns('__pycache__'))
    script = """
import sys
class NoScience:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch'}: raise AssertionError(fullname)
sys.meta_path.insert(0, NoScience())
from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import cli, config, report, score
from cipher_lab.cli import main
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
identity = cli.source_identity()
assert identity and all(len(v) == 64 for v in identity.values())
for rel in cli._REQUIRED:
    assert rel in identity, rel
for rel in ('cipher_lab/ciphers/prefix64.py', 'cipher_lab/ciphers/suffix64.py',
            'cipher_lab/ciphers/skinny.py', 'cipher_lab/ciphers/__init__.py',
            'cipher_lab_plugins/innovation1/prefix_bridge/cli.py',
            'cipher_lab_plugins/innovation1/present_card_fresh/source.py',
            'cipher_lab_plugins/innovation1/source.py'):
    assert rel in identity, rel
# report/score validation is stdlib too
raise SystemExit(main())
"""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(tmp_path / n) for n in
                                                       ('src', 'plugins'))}
    args = [sys.executable, '-B', '-S', '-c', script, '--plugin',
            'cipher_lab_plugins.direct_block.skinny_r8_inv_pred.cli', 'check', '--config',
            'configs/direct-block-skinny-r8-inv-pred.json']
    result = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True,
                            timeout=60, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert json.loads(result.stdout)['status'] == 'VALID'
    for mod_name, fake_file in (
        ('cipher_lab.ciphers.prefix64', '/wrong/prefix64.py'),
        ('cipher_lab.ciphers.skinny', '/wrong/skinny.py'),
        ('cipher_lab_plugins.direct_block.skinny_r8_inv_pred.runtime', '/wrong/runtime.py'),
        ('cipher_lab_plugins.innovation1.present_card_fresh.source', '/wrong/source.py'),
    ):
        shadow = (
            'import sys, types\n'
            'from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import cli\n'
            f'm = types.ModuleType({mod_name!r}); m.__file__ = {fake_file!r}\n'
            'sys.modules[m.__name__] = m\n'
            'try: cli.source_identity()\n'
            'except Exception as e:\n'
            "    assert str(e) == 'SOURCE_CHANGED', str(e)\n"
            "else: raise AssertionError('accepted loaded shadow')\n"
        )
        result = subprocess.run([sys.executable, '-B', '-S', '-c', shadow], cwd=tmp_path, env=env,
                                capture_output=True, text=True, timeout=60, check=False)
        assert result.returncode == 0, (mod_name, result.stdout, result.stderr)


def test_source_identity_runtime_import_closure_is_all_hashed() -> None:
    """Every cipher_lab/cipher_lab_plugins module imported from a fresh process is pinned."""
    code = """
import sys
from types import MappingProxyType
from cipher_lab.ciphers import prefix64, skinny, suffix64

def _forbid(*args, **kwargs):
    raise AssertionError('unexpected real cipher call during import closure test')

skinny._crypt_batch = _forbid
skinny.encrypt_many = _forbid
prefix64.encrypt = _forbid
prefix64.verify_public = _forbid
suffix64._fixed = _forbid
suffix64._BATCHES = MappingProxyType({k: _forbid for k in suffix64._BATCHES})

from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import (
    cli,
    data,
    model,
    report,
    runtime,
    score,
    training,
)
identity = cli.source_identity()
loaded = sorted(
    m for m in sys.modules
    if m.startswith(('cipher_lab.', 'cipher_lab_plugins.'))
)
loaded_set = set(loaded) | {
    'cipher_lab.ciphers.prefix64', 'cipher_lab.ciphers.suffix64',
    'cipher_lab.ciphers.simon', 'cipher_lab.ciphers.skinny',
    'cipher_lab.ciphers.simeck', 'cipher_lab.ciphers.cham',
    'cipher_lab.ciphers.speck64',
}
missing = []
for name in sorted(loaded_set):
    stem = name.replace('.', '/')
    if not any(c in identity for c in (f'{stem}.py', f'{stem}/__init__.py')):
        missing.append(name)
assert not missing, missing
assert 'cipher_lab_plugins/innovation1/present_card_fresh/source.py' in identity
assert callable(prefix64.encrypt) and callable(suffix64._fixed)
print(f'CLOSURE_OK count={len(identity)}')
"""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_ROOT / n) for n in ('src', 'plugins'))}
    result = subprocess.run([sys.executable, '-B', '-c', code], cwd=_ROOT, env=env,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert 'CLOSURE_OK count=' in result.stdout


def test_cli_deadline_admission_matches_launcher_margin(tmp_path: Path) -> None:
    """+28740s passes CLI deadline parsing; +12h is rejected before _run()."""
    from cipher_lab_plugins.innovation1.prefix_bridge.cli import _main

    entered: list[str] = []
    now = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
    cfg = _ROOT / _CONFIG

    def ok_runner(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
                  clocks: Clocks) -> int:
        entered.append(run_id)
        return 0

    good = (now + timedelta(seconds=28740)).isoformat().replace('+00:00', 'Z')
    code_ok = _main(
        ['run', '--config', str(cfg), '--root', str(tmp_path), '--run-id', config.RUN_ID,
         '--deadline-utc', good],
        prog='direct-block-skinny-r8-inv-pred', recipe=config.recipe(),
        wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
        output=config.OUTPUT_BYTES, caps=config.CAPS,
        clocks_factory=lambda: Clocks(utc=lambda: now), runner=ok_runner,
    )
    assert code_ok == 0 and entered == [config.RUN_ID]

    bad = (now + timedelta(hours=12)).isoformat().replace('+00:00', 'Z')
    entered.clear()
    code_bad = _main(
        ['run', '--config', str(cfg), '--root', str(tmp_path), '--run-id', config.RUN_ID,
         '--deadline-utc', bad],
        prog='direct-block-skinny-r8-inv-pred', recipe=config.recipe(),
        wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
        output=config.OUTPUT_BYTES, caps=config.CAPS,
        clocks_factory=lambda: Clocks(utc=lambda: now), runner=ok_runner,
    )
    assert code_bad == 2 and not entered


def test_load_predictor_requires_matching_checkpoint_sha256() -> None:
    import torch
    from cipher_lab_plugins.direct_block.cube_compare import checkpoint
    from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import model, runtime

    with pytest.raises(ValueError, match='checkpoint SHA-256'):
        runtime.load_predictor(
            b'tampered', torch.device('cpu'), slot=config.SLOTS[0],
            key_sha256='a' * 64, source_sha256='b' * 64,
            expected_checkpoint_sha256='c' * 64,
        )

    # Artificial round-trip success and identity rejection (zero real cipher calls or training).
    slot = config.SLOTS[0]
    key_sha, source_sha = '1' * 64, '2' * 64
    desc = identity.descriptor(slot, key_sha256=key_sha, source_sha256=source_sha)
    src_net = model.build(config.INIT_SEED + 1).eval()
    raw = checkpoint.dump(src_net, identity=identity.literal(desc),
                          max_bytes=config.CHECKPOINT_BYTES)
    raw_sha = sha256(raw).hexdigest()
    loaded = runtime.load_predictor(
        raw, torch.device('cpu'), slot=slot,
        key_sha256=key_sha, source_sha256=source_sha,
        expected_checkpoint_sha256=raw_sha,
    )
    assert isinstance(loaded, model.InverseSkinnyLSTM)
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())
    for k, v in src_net.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)
    # Wrong slot, key SHA, source SHA, or checkpoint SHA is rejected cleanly.
    for s_, k_, r_, h_ in (
        (config.SLOTS[1], key_sha, source_sha, raw_sha),
        (slot, '9' * 64, source_sha, raw_sha),
        (slot, key_sha, '8' * 64, raw_sha),
        (slot, key_sha, source_sha, '7' * 64),
    ):
        with pytest.raises(ValueError):
            runtime.load_predictor(
                raw, torch.device('cpu'), slot=s_, key_sha256=k_,
                source_sha256=r_, expected_checkpoint_sha256=h_,
            )


def test_gate_rejects_shared_scratch_buffer_between_split_and_direct() -> None:
    """H1 counterexample: suffix and prefix(8) sharing one scratch buffer must fail closed."""
    scratch = np.empty(3, dtype=np.uint64)

    class ScratchAPI(FakeAPI):
        def prefix(self, cipher: str, points: Words, key: bytes, rounds: int) -> Words:
            if rounds == config.TARGET_ROUND:
                return points ^ np.uint64(7)
            scratch[:] = points ^ np.uint64(8)
            return scratch

        def suffix(self, cipher: str, states: Words, key: bytes,
                   start: int, stop: int) -> Words:
            scratch[:] = states ^ np.uint64(1)  # wrong: points ^ 6, later overwritten!
            return scratch

    m = meter(43)
    with pytest.raises(ValueError, match='public gate failed'):
        data._gate(m, ScratchAPI().api())
    snap = m.snapshot()
    assert snap['attempted_real_blocks'] == 43
    assert snap['completed_real_blocks'] == 34


def test_label_rejects_suffix_mutating_s7_input_and_closes_provider(
    fixture_env: data._Settings,
) -> None:
    """H2 counterexample: suffix mutating S_7 in place fails closed without crediting suffix."""
    class MutatingSuffixAPI(FakeAPI):
        def suffix(self, cipher: str, states: Words, key: bytes,
                   start: int, stop: int) -> Words:
            states[:] ^= np.uint64(1)
            return states ^ np.uint64(0x22)

    m = meter(100)
    p = panels(m, fixture_env, MutatingSuffixAPI())
    with pytest.raises(ValueError, match='invalid label block response'):
        p.panel(config.SLOTS[0], 'train')
    snap = m.snapshot()
    # First chunk (chunk_rows=2): prefix completed (2), suffix reserved (2) but NOT completed.
    assert snap['attempted_real_blocks'] == 4
    assert snap['completed_real_blocks'] == 2
    # Provider is permanently closed.
    with pytest.raises(ValueError, match='closed'):
        p.panel(config.SLOTS[1], 'train')


def test_report_rejects_int_bool_boundary_and_blocks_non_succeeded_gate() -> None:
    """M1 counterexamples: integer 1 for bool fails; non-SUCCEEDED never claims gate pass."""
    from copy import deepcopy

    s = training._Settings(train_rows=4, test_rows=2, batch_size=2, epochs=1)
    saved = complete(s, lambda: fixture_score(rows=2, accuracy=1.0, block=1.0, bce=0.001))
    # 0. Sanity: SUCCEEDED record passes and renders gate pass.
    ok_md = report._report_files(saved, report._Settings(s.recipe()))['report.md'].decode()
    assert '门禁（双钥整块 ≥98%）：通过' in ok_md
    # 1. Replace bool True with integer 1 in stage_b1_gate_passed -> rejected.
    bad_type = deepcopy(saved)
    mapping(mapping(mapping(bad_type['summary'])['test'])['boundary'])[
        'stage_b1_gate_passed'
    ] = 1
    with pytest.raises(ValueError, match='wrong saved boundary'):
        report._report_files(bad_type, report._Settings(s.recipe()))
    # 2. Change status to FAILED -> report renders but MUST NOT claim formal gate pass.
    failed = deepcopy(saved)
    failed['status'] = 'FAILED'
    md = report._report_files(failed, report._Settings(s.recipe()))['report.md'].decode()
    assert '门禁（双钥整块 ≥98%）：未通过（运行状态为 FAILED' in md
    assert '门禁（双钥整块 ≥98%）：通过' not in md

# ---------------------------------------------------------------- standalone real KAT

def _standalone(extra: list[str]) -> subprocess.CompletedProcess[str]:
    """Run this file as a script in a fresh interpreter (no pytest poison)."""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(
        str(_ROOT / n) for n in ('src', 'plugins', 'tests'))}
    args = [sys.executable, '-B', str(Path(__file__).resolve()), *extra]
    return subprocess.run(args, cwd=_ROOT, env=env, capture_output=True, text=True,
                          timeout=900, check=False)


@pytest.mark.science
def test_standalone_public_kat_and_real_cycle() -> None:
    """Separately authorised: 43 public KAT blocks, or 43+192 tiny real cycle blocks."""
    result = _standalone(['--public-kat'])
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert 'public_kat_blocks=43' in result.stdout
    assert 'STAGEB1_PUBLIC_OK' in result.stdout
    assert 'optimizer_updates=0' in result.stdout.splitlines()[0]


def test_standalone_rejects_other_arguments_before_any_cipher_call() -> None:
    code = (
        'import importlib.abc, runpy, sys\n'
        'class NoKatImports(importlib.abc.MetaPathFinder):\n'
        '    def find_spec(self, fullname, path=None, target=None):\n'
        '        if fullname.startswith(("numpy", "torch", "cipher_lab.ciphers")):\n'
        '            print("forbidden_import_called")\n'
        '            raise RuntimeError("argument rejection must precede KAT imports")\n'
        'sys.meta_path.insert(0, NoKatImports())\n'
        'sys.argv = [sys.argv[1], "--wrong"]\n'
        'runpy.run_path(sys.argv[0], run_name="__main__")\n'
    )
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(
        str(_ROOT / n) for n in ('src', 'plugins', 'tests'))}
    result = subprocess.run(
        [sys.executable, '-B', '-c', code, str(Path(__file__).resolve())],
        env=env, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode != 0
    assert 'expected --public-kat' in result.stderr
    assert 'forbidden_import_called' not in result.stdout + result.stderr
    assert 'public_kat_blocks=' not in result.stdout


def _measure_public_kat() -> None:
    """Spend exactly 43 public KAT blocks via data.gate (34 + 9), with zero duplicate calls."""
    m = meter(43)
    data.gate(m)
    snapshot = m.snapshot()
    assert snapshot['attempted_real_blocks'] == snapshot['completed_real_blocks'] == 43
    print('public_kat_blocks=43; science_panel_blocks=0; optimizer_updates=0')


def _public_real_cycle(root: Path) -> None:
    """Real LSTM training on real two-block labels through the owned cycle, then B1 restore."""

    import torch
    from cipher_lab_plugins.direct_block.present_r45_transfer import data as r45_data
    from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import model, runtime

    # Synthetic 80-byte routed64-v1 archive with distinct SKINNY k01/k02 (never a real key).
    raw = bytes(range(80))
    assert raw[32:40] != raw[40:48]
    archive_dir = root / 'keys'
    archive_dir.mkdir(mode=0o700)
    archive_path = archive_dir / 'keys.bin'
    archive_path.write_bytes(raw)
    os.chmod(archive_path, 0o600)
    os.environ['ROUTED64_KEY_ARCHIVE'] = str(archive_path)
    os.environ['ROUTED64_KEY_ARCHIVE_SHA256'] = sha256(raw).hexdigest()
    # Standalone artificial archive: rebind the single public archive pin in-process.
    # (Production never does this; the launcher supplies the real pin via env.)
    config.KEY_ARCHIVE_SHA256 = sha256(raw).hexdigest()

    # M3: Explicitly meter every extra verification forward row outside the formal cycle.
    now = datetime(2026, 12, 23, tzinfo=UTC)
    extra_policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS,
                          (now + timedelta(hours=48)).isoformat(),
                          real_blocks=0, null_words=0, optimizer_updates=0, forward_rows=66,
                          rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES)
    extra_meter = Meter(extra_policy, Clocks(utc=lambda: now), lambda: 10)

    # Real forward: the four column tokens equal an explicit per-token reference (2 rows).
    net = model.build(config.INIT_SEED)
    x = np.arange(64, dtype=np.float32).reshape(1, 64)
    with torch.no_grad():
        seq = torch.from_numpy(x).reshape(1, 4, 4, 4).permute(0, 2, 1, 3).reshape(1, 4, 16)
        seq = seq.contiguous()
        extra_meter.reserve('forward_rows', 1)
        out, _ = net.lstm(seq)
        reference = net.head(out.reshape(1, 1200)).numpy()
        extra_meter.complete('forward_rows', 1)
        extra_meter.reserve('forward_rows', 1)
        actual = net(torch.from_numpy(x)).numpy()
        extra_meter.complete('forward_rows', 1)
        np.testing.assert_array_equal(actual, reference)
    for bad in (torch.zeros(1, 63), torch.zeros(1, 64, dtype=torch.float64)):
        with pytest.raises(ValueError):
            net(bad)

    rows_train, rows_test, batch, epochs = 32, 16, 8, 2
    m0 = meter(0)
    train_p = r45_data._sample_test(m0, exclude=(), domain=config.TRAIN_DOMAIN,
                                    seed=config.SPLIT_SEED, rows=rows_train)
    test_p = r45_data._sample_test(m0, exclude=(train_p,), domain=config.TEST_DOMAIN,
                                   seed=config.SPLIT_SEED, rows=rows_test)
    settings = training._Settings(
        train_rows=rows_train, test_rows=rows_test, batch_size=batch, epochs=epochs,
        train_plaintext_sha256=sha256(train_p.astype('<u8', copy=False).tobytes()).hexdigest(),
        test_plaintext_sha256=sha256(test_p.astype('<u8', copy=False).tobytes()).hexdigest(),
    )
    recipe = settings.recipe()
    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS,
                    (now + timedelta(hours=48)).isoformat(), **settings.caps(),
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES)
    source = {'cipher_lab_plugins/public_fixture.py': 'a' * 64}
    source_sha = identity.canonical_sha(source)
    # CPU strict deterministic training, identical optimizer and no clip.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    public: dict[str, object] = {}
    c8_values: dict[tuple[str, str], Words] = {}
    engine_logits: dict[str, Floats] = {}
    real_provider = data._production
    label_shas: list[str] = []
    def _no_label_sha(self: r45.Panel) -> str:
        label_shas.append('x')
        raise AssertionError('label SHA must not be requested')

    def _no_panel_sha(self: r45.Panel) -> str:
        raise AssertionError('panel SHA must not be requested')

    r45.Panel.label_sha256 = property(_no_label_sha)  # type: ignore[method-assign, assignment]
    r45.Panel.panel_sha256 = property(_no_panel_sha)  # type: ignore[method-assign, assignment]

    def provider(meter_: Meter) -> data.Panels:
        panels_ = real_provider(meter_, settings=data._Settings(
            train_rows=rows_train, test_rows=rows_test, train_sha=settings.train_plaintext_sha256,
            test_sha=settings.test_plaintext_sha256, archive_sha=sha256(raw).hexdigest(),
            chunk_rows=8), api=data._api())
        inner = panels_.panel

        def panel(slot: str, split: str) -> Panel:
            result = inner(slot, split)
            bits = result.batch(np.arange(len(result), dtype=np.intp))[0].astype(np.uint8)
            c8_values[slot, split] = np.frombuffer(
                np.packbits(bits, axis=1, bitorder='big').tobytes(), dtype='>u8').astype(np.uint64)
            expected_sha = (settings.train_plaintext_sha256 if split == 'train'
                            else settings.test_plaintext_sha256)
            assert result.plaintext_sha256 == expected_sha
            return result

        object.__setattr__(panels_, 'panel', panel)
        return panels_

    factory = runtime.make_engine_factory(torch.device('cpu'), public, source_sha256=source_sha)

    def make(slot: str, arm: dict[str, object]) -> old.RoutedEngine:
        # The production factory (real RMSprop, no clip, fixed checkpoint ceiling).
        engine = factory(slot, arm)
        assert arm['parameters'] == config.PARAMETERS
        inner = engine.predict

        def observe(inputs: Floats) -> Floats:
            out = inner(inputs)
            engine_logits[engine._identity] = np.concatenate(
                [engine_logits.get(engine._identity, np.empty((0, 64), np.float32)), out])
            return out

        engine.predict = observe  # type: ignore[method-assign]
        return engine

    store = RunStore.claim(root, config.RUN_ID, output_bytes=64 * 2**20, needs_models=True,
                           model_slots=config.SLOTS, source_supplier=lambda: dict(source))
    summary: dict[str, object] = {
        'method': config.METHOD, 'phase': 'ADMISSION', 'retry_count': 0, 'dev_selections': 0,
        'source_sha256': source_sha, 'test': seed(source), 'model_identity': config.MODEL_IDENTITY,
        # Artificial CPU admission record carrying the pinned public identity.
        'device': dict(uuid=config.GPU_UUID, physical_gpu_index=config.GPU_PHYSICAL_INDEX,
                       logical_device=config.GPU_DEVICE, name='NVIDIA RTX A6000',
                       free_bytes=config.GPU_FREE_BYTES)}
    store._failure_evidence_key = 'test'
    meter_ = Meter(policy, Clocks(utc=lambda: now), lambda: 10)
    store.write_snapshot({'recipe': recipe, 'policy': policy.to_dict(), 'summary': summary,
                          'counts': meter_.snapshot()})
    test_forwards: dict[str, int] = {}
    training._run(meter_, store, summary, settings=settings, gate=data.gate, provider=provider,
                  make=make, public_audit=public,
                  validate=lambda saved: report._validate_complete(
                      saved, report._Settings(recipe)), test_forwards=test_forwards)
    saved = read_saved(root, config.RUN_ID)
    assert saved['status'] == 'SUCCEEDED', saved['status']
    report.validate_complete.__globals__  # noqa: B018 - attribute exists
    report._validate_complete(saved, report._Settings(recipe))
    files = report._report_files(saved, report._Settings(recipe))
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert '阶段 B1' in files['report.md'].decode()
    c = mapping(saved['counts'])
    assert c['completed_real_blocks'] == 43 + 2 * 2 * (rows_train + rows_test)
    assert c['completed_optimizer_updates'] == 2 * epochs * (rows_train // batch)
    assert c['completed_forward_rows'] == 2 * epochs * rows_train + 2 * rows_test
    boundary = mapping(mapping(mapping(saved['summary'])['test'])['boundary'])
    assert boundary['stage_b1_gate_passed'] is False and boundary['decision'] == 'INCONCLUSIVE'
    assert number(boundary['min_bit_accuracy']) == pytest.approx(0.5, abs=0.1)
    assert not label_shas
    for slot in config.SLOTS:
        raw_ckpt = (root / 'models' / config.RUN_ID / f'{slot}.pt').read_bytes()
        ckpt_sha = sha256(raw_ckpt).hexdigest()
        key_sha = identity.key_digest(public, slot)
        predictor = runtime.load_predictor(
            raw_ckpt, torch.device('cpu'), slot=slot,
            key_sha256=key_sha, source_sha256=source_sha,
            expected_checkpoint_sha256=ckpt_sha,
        )
        assert isinstance(predictor, model.InverseSkinnyLSTM)
        assert not predictor.training and all(not p.requires_grad for p in predictor.parameters())
        x = _binary(c8_values[slot, 'test']).astype(np.float32)
        assert x.shape == (rows_test, 64)

        def frozen(module: torch.nn.Module) -> np.ndarray:
            # Replay with the engine's own batch size: bit-exact CPU LSTM outputs
            # are per batch shape, so stage B1 must keep the admitted batch geometry.
            parts = []
            with torch.no_grad():
                for at in range(0, rows_test, batch):
                    chunk = x[at:at + batch]
                    extra_meter.reserve('forward_rows', len(chunk))
                    parts.append(module(torch.from_numpy(chunk)).numpy())
                    extra_meter.complete('forward_rows', len(chunk))
            return np.concatenate(parts)

        logits = frozen(predictor)
        assert logits.shape == (rows_test, 64) and logits.dtype == np.float32
        assert np.isfinite(logits).all()
        # Stage B1 frozen restoration reproduces the engine's TEST logits exactly.
        expected_name = identity.literal(identity.descriptor(
            slot, key_sha256=key_sha, source_sha256=source_sha))
        np.testing.assert_array_equal(logits, engine_logits[expected_name][-rows_test:])
        again = runtime.load_predictor(
            raw_ckpt, torch.device('cpu'), slot=slot,
            key_sha256=key_sha, source_sha256=source_sha,
            expected_checkpoint_sha256=ckpt_sha,
        )
        np.testing.assert_array_equal(frozen(again), logits)
        # Wrong slot / key / source / checkpoint SHA is rejected before any tensor is mutated.
        for s_, k_, r_, h_ in (
            (config.SLOTS[1 - config.SLOTS.index(slot)], key_sha, source_sha, ckpt_sha),
            (slot, 'c' * 64, source_sha, ckpt_sha),
            (slot, key_sha, 'd' * 64, ckpt_sha),
            (slot, key_sha, source_sha, 'e' * 64),
        ):
            with pytest.raises(ValueError):
                runtime.load_predictor(
                    raw_ckpt, torch.device('cpu'), slot=s_, key_sha256=k_,
                    source_sha256=r_, expected_checkpoint_sha256=h_,
                )
    # Privacy: no C_8/S_7 panel hash, raw key or archive path in any public artifact.
    c8_sha = [sha256(v.astype('<u8', copy=False).tobytes()).hexdigest() for v in c8_values.values()]
    for path in root.rglob('*'):
        if path.is_file() and path.name != 'keys.bin':
            serialized = path.read_bytes()
            for value in c8_sha:
                assert value.encode() not in serialized
            assert raw[32:40] not in serialized and raw[40:48] not in serialized
            assert b'keys.bin' not in serialized and b'label_sha' not in serialized
    for name in ('report.md', 'index.html', 'source.json'):
        for value in c8_sha:
            assert value.encode() not in files[name]
    # The production defaults' pinned plaintexts are the exact SHAKE streams.
    big = data._Settings()
    assert big.train_sha == config.TRAIN_PLAINTEXT_SHA256 and big.test_sha == (
        config.TEST_PLAINTEXT_SHA256)
    extra_snap = extra_meter.snapshot()
    assert extra_snap['attempted_forward_rows'] == extra_snap['completed_forward_rows'] == 66
    total_fwd = c['completed_forward_rows'] + extra_snap['completed_forward_rows']
    print(f'REAL_CYCLE_OK total_real_blocks={c["completed_real_blocks"]} '
          f'kat_blocks=43 cycle_blocks={2 * 2 * (rows_train + rows_test)} '
          f'cycle_forward_rows={c["completed_forward_rows"]} '
          f'extra_verification_forward_rows={extra_snap["completed_forward_rows"]} '
          f'total_forward_rows={total_fwd}')


if __name__ == '__main__':
    import tempfile

    if sys.argv[1:] == ['--public-kat']:
        _measure_public_kat()
        print('STAGEB1_PUBLIC_OK')
    else:
        with tempfile.TemporaryDirectory() as tmp:
            _public_real_cycle(Path(tmp))
        print('STAGEB1_PUBLIC_CYCLE_OK')
