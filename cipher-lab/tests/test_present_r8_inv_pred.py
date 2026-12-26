"""Stage P1 PRESENT-80 R8: default tests are artificial; ``--stage-p1-public`` spends KAT."""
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
    if sys.argv[1:] != ['--stage-p1-public']:
        raise SystemExit('public KAT runner expected --stage-p1-public')

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present64_frontier.data import Words, _binary
from cipher_lab_plugins.direct_block.present_r8_inv_pred import (
    cli,
    config,
    data,
    identity,
    report,
    score,
    training,
)
from cipher_lab_plugins.direct_block.present_r8_inv_pred.data import Panel
from cipher_lab_plugins.direct_block.present_r8_inv_pred.score import number
from cipher_lab_plugins.direct_block.present_r45_transfer import data as r45
from cipher_lab_plugins.direct_block.routed64_frontier import training as old

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = 'configs/direct-block-present-r8-inv-pred.json'
_PUB_KEY = (0x11223344, 0x55667788, 0x99AA)
_PUB_POINTS = (0, 0x0123456789ABCDEF, 2**64 - 1)
_ARCHIVE = bytes(range(80))
TRAIN = (0, 1, 2**63, 2**64 - 1)
TEST = (7, 19, 91, 2**63 + 1)


def mapping(value: object) -> dict[str, object]:
    return cast(dict[str, object], value)


def digest(words: tuple[int, ...] | Words) -> str:
    return sha256(np.asarray(words, dtype='<u8').tobytes()).hexdigest()


def meter(cap: int = 400, wall: Callable[[], float] = lambda: 0.) -> Meter:
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=cap, null_words=0,
                    rss_stop_bytes=1 << 40, output_bytes=0, optimizer_updates=0, forward_rows=0)
    clocks = Clocks(wall=wall, cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    return Meter(policy, clocks, lambda: 0)


def counts(m: Meter, attempted: int, completed: int) -> None:
    snapshot = m.snapshot()
    assert snapshot['attempted_real_blocks'] == attempted
    assert snapshot['completed_real_blocks'] == completed
    for kind in ('null_words', 'optimizer_updates', 'forward_rows'):
        assert snapshot[f'attempted_{kind}'] == snapshot[f'completed_{kind}'] == 0


@pytest.fixture(autouse=True)
def present_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default tests never execute real PRESENT encryption, S-box or P-layer."""
    import plugin_isolation

    from cipher_lab.ciphers import present, present_prefix

    for module, names in (
        (present, ('encrypt_many',)),
        (present_prefix, ('encrypt_prefixes', '_encrypt_into', '_round_keys',
                          '_p_layer_table')),
    ):
        for name in names:
            monkeypatch.setattr(module, name, plugin_isolation.forbidden)


# ---------------------------------------------------------------- config / identity


def test_recipe_matches_config_json_and_pins() -> None:
    recipe = config.recipe()
    assert config.METHOD == 'direct-block-present-r8-inv-pred-v1'
    assert config.RUN_ID == 'innovation2-present-r8-inv-pred-20261226'
    assert config.SOURCE_PIN_ENV == 'PRESENT_R8_INV_PRED_SOURCE_SHA256'
    assert (config.CIPHER, config.CIPHER_VARIANT) == ('present', 'PRESENT-80')
    assert (config.SOURCE_ROUND, config.TARGET_ROUNDS, config.KEYS) == (8, (7, 6, 5), (1, 2))
    assert config.SLOTS == ('present-r8-to-r7-k01', 'present-r8-to-r7-k02',
                            'present-r8-to-r6-k01', 'present-r8-to-r6-k02',
                            'present-r8-to-r5-k01', 'present-r8-to-r5-k02')
    assert config.CELLS == {
        'present-r8-to-r7-k01': ('present', 7, 1),
        'present-r8-to-r7-k02': ('present', 7, 2),
        'present-r8-to-r6-k01': ('present', 6, 1),
        'present-r8-to-r6-k02': ('present', 6, 2),
        'present-r8-to-r5-k01': ('present', 5, 1),
        'present-r8-to-r5-k02': ('present', 5, 2),
    }
    assert config.KAT_BLOCKS == 23 and config.PARAMETERS == 3_998_464
    assert config.MODEL_IDENTITY == 'present80-r8-inv-routed-lstm-w300-l6-res-v1'
    assert config.KEY_ARCHIVE_ID == 'routed64-v1' and config.KEY_ARCHIVE_BYTES == 80
    assert config.KEY_ARCHIVE_SHA256 == (
        '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6')
    assert (config.TRAIN_ROWS, config.TEST_ROWS, config.EPOCHS, config.BATCH_SIZE,
            config.WIDTH) == (524288, 65536, 100, 256, 64)
    assert config.steps_per_epoch() == 2048
    assert config.TRAIN_ROWS % config.BATCH_SIZE == 0
    assert config.EPOCHS * config.steps_per_epoch() == 204800
    assert len(config.SLOTS) * config.EPOCHS * config.steps_per_epoch() == 1_228_800
    assert (config.INIT_SEED, config.ORDER_SEED, config.SPLIT_SEED) == (73, 20261201, 20261226)
    assert config.TRAIN_DOMAIN == 'cipher-lab/present-r8-inv-pred/train/v1'
    assert config.TEST_DOMAIN == 'cipher-lab/present-r8-inv-pred/test/v1'
    assert config.TRAIN_PLAINTEXT_SHA256 == (
        '12a9d27e0a27e4373f7609412aaed71d06b4969878c5b20c76a8b2e1038e217b')
    assert config.TEST_PLAINTEXT_SHA256 == (
        'f091b64383be9bf8e1d173787a7c74a7bd14f01d674ca4aecfd282191c85e4d5')
    assert (config.CI_FAMILY_SIZE, config.CI_ALPHA, config.USABLE_BLOCK_ACCURACY) == (12, .05,
                                                                                      .98)
    assert config.WALL_SECONDS == config.CPU_SECONDS == 43200
    assert config.RSS_BYTES == 8 * 2**30 and config.OUTPUT_BYTES == 2 * 2**30
    assert config.CHECKPOINT_BYTES == 64 * 2**20
    assert config.optimizer_options() == {'lr': 0.001, 'alpha': 0.9, 'eps': 1e-7, 'momentum': 0.0,
                                          'centered': False, 'weight_decay': 0.0}
    assert config.CAPS == {
        'real_blocks': 23 + 6 * (524288 + 65536), 'null_words': 0,
        'optimizer_updates': 6 * 100 * 2048,
        'forward_rows': 6 * 100 * 524288 + 6 * 65536,
    }
    assert config.counts(1, kat=True, train_panels=1, predictions=1) == {
        'real_blocks': 23 + 524288, 'null_words': 0,
        'optimizer_updates': 100 * 2048,
        'forward_rows': 100 * 524288 + 65536,
    }
    from cipher_lab_plugins.direct_block import routed64_frontier, simeck_r3_filtered_arm
    assert config.GPU_UUID == simeck_r3_filtered_arm.config.GPU_UUID != (
        routed64_frontier.config.GPU_UUID)
    assert config.GPU_PHYSICAL_INDEX == 0 and routed64_frontier.config.GPU_PHYSICAL_INDEX == 1
    assert config.GPU_DEVICE == 'cuda:0' and config.GPU_FREE_BYTES == 24000 * 2**20
    assert config.GPU_NAME == 'NVIDIA RTX A6000'
    assert config.CUBLAS_WORKSPACE_CONFIG == ':16:8'
    assert recipe['ciphers'] == {'present': 'PRESENT-80'}
    assert recipe['fits'] == 6 and recipe['slots'] == list(config.SLOTS)
    assert recipe['source_round'] == 8 and recipe['target_rounds'] == [7, 6, 5]
    assert recipe['peel_depths'] == [1, 2, 3]
    assert recipe['label_blocks_per_row'] == 1
    assert recipe['key_archive'] == {
        'id': 'routed64-v1', 'bytes': 80, 'sha256': config.KEY_ARCHIVE_SHA256}
    assert recipe['ci_family'] == 12 and recipe['ci_alpha'] == .05
    assert recipe['usable_block_accuracy'] == .98 and recipe['kat_real_blocks'] == 23
    assert recipe['model_identity'] == config.MODEL_IDENTITY
    arms = mapping(recipe['arms'])
    for target in (7, 6, 5):
        for key in (1, 2):
            slot = f'present-r8-to-r{target}-k{key:02d}'
            assert arms[slot] == {
                'cipher': 'present', 'source_round': 8, 'target_round': target,
                'peel_rounds': 8 - target, 'key': key, 'init_seed': 73,
                'parameters': 3_998_464,
            }
    a, b = config.recipe(), config.recipe()
    cast(list[str], a['slots']).append('x')
    assert b['slots'] == list(config.SLOTS)
    assert (_ROOT / _CONFIG).read_text(encoding='utf-8') == (
        json.dumps(config.recipe(), sort_keys=True, indent=2) + '\n')


def test_identity_descriptor_literal_and_key_digest_fail_closed() -> None:
    key, source = 'a' * 64, 'b' * 64
    for slot, (cipher, target, index) in config.CELLS.items():
        d = identity.descriptor(slot, key_sha256=key, source_sha256=source)
        assert d['method'] == config.METHOD and d['model_identity'] == config.MODEL_IDENTITY
        assert d['model_identity_sha256'] == identity.canonical_sha(config.MODEL_IDENTITY)
        assert d['slot'] == slot and d['cipher'] == cipher == 'present'
        assert d['cipher_variant'] == 'PRESENT-80'
        assert d['source_round'] == 8 and d['target_round'] == target
        assert d['peel_rounds'] == 8 - target
        assert d['key_id'] == f'k{index:02d}' and d['key_archive_id'] == 'routed64-v1'
        assert d['encoding_sha256'] == identity.canonical_sha(config.ENCODING)
        assert d['key_sha256'] == key and d['training_source_sha256'] == source
        assert identity.literal(d) == f'{config.METHOD}/checkpoint-v1/{identity.canonical_sha(d)}'
    for bad in ('A' * 64, 'a' * 63, 1, None):
        with pytest.raises(ValueError):
            identity.digest(bad)
    audit: dict[str, object] = {
        'key_archive_ids': {'present': 'routed64-v1'},
        'key_archives': {'routed64-v1': {'sha256': config.KEY_ARCHIVE_SHA256, 'bytes': 80}},
        'key_sha256': {'present': {'k01': key, 'k02': 'c' * 64}},
    }
    assert identity.key_digest(audit, 'present-r8-to-r7-k01') == key
    assert identity.key_digest(audit, 'present-r8-to-r5-k02') == 'c' * 64
    for fault in ('extra64', 'wrong_bytes', 'wrong_sha', 'wrong_id', 'extra_cipher', 'bad_key'):
        broken = json.loads(json.dumps(audit))
        if fault == 'extra64':
            broken['key_archives']['simeck-cham-v1'] = {'sha256': 'd' * 64, 'bytes': 64}
        elif fault == 'wrong_bytes':
            broken['key_archives']['routed64-v1']['bytes'] = 64
        elif fault == 'wrong_sha':
            broken['key_archives']['routed64-v1']['sha256'] = 'e' * 64
        elif fault == 'wrong_id':
            broken['key_archive_ids']['present'] = 'simeck-cham-v1'
        elif fault == 'extra_cipher':
            broken['key_archive_ids']['speck'] = 'routed64-v1'
        else:
            broken['key_sha256']['present']['k01'] = 'not-a-sha'
        with pytest.raises(ValueError):
            identity.key_digest(broken, 'present-r8-to-r7-k01')


# ---------------------------------------------------------------- data (artificial)


def _default_prefix(points: Words, key: tuple[int, int, int],
                    rounds: tuple[int, ...]) -> Words:
    return np.stack(
        [points ^ np.uint64(rounds[0] << 8), points ^ np.uint64(rounds[1] << 8)], axis=1
    )


class FakeAPI:
    def __init__(self) -> None:
        self.reads: list[tuple[Path, str]] = []
        self.samples: list[tuple[str, int, int, tuple[tuple[int, ...], ...]]] = []
        self.prefix_calls: list[tuple[tuple[int, ...], tuple[int, int, int],
                                      tuple[int, ...]]] = []
        self.scalar_calls: list[tuple[tuple[int, ...], tuple[int, int, int], int]] = []
        self.prefix_response: Callable[[Words, tuple[int, int, int], tuple[int, ...]],
                                       object] = _default_prefix
        self.scalar_response: Callable[[tuple[int, ...], tuple[int, int, int], int],
                                       object] = lambda points, _k, rounds: tuple(
            int(p) ^ rounds for p in points)
        self.raw = _ARCHIVE

    def read(self, path: Path, pin: str) -> bytes:
        self.reads.append((path, pin))
        return self.raw

    def sample(self, meter: Meter, *, exclude: tuple[Words, ...], domain: str,
               seed: int, rows: int) -> Words:
        self.samples.append((domain, seed, rows, tuple(tuple(map(int, p)) for p in exclude)))
        return np.asarray(TRAIN if '/train/' in domain else TEST, dtype=np.uint64)

    def prefixes(self, points: Words, key_words: tuple[int, int, int],
                 rounds: tuple[int, ...]) -> Words:
        self.prefix_calls.append((tuple(map(int, points)), key_words, rounds))
        return cast(Words, self.prefix_response(points, key_words, rounds))

    def scalar(self, points: tuple[int, ...], key_words: tuple[int, int, int],
               rounds: int) -> tuple[int, ...]:
        self.scalar_calls.append((tuple(points), key_words, rounds))
        return cast(tuple[int, ...], self.scalar_response(points, key_words, rounds))

    def api(self) -> data._API:
        return data._API(self.read, self.sample, self.prefixes, self.scalar)


class GateAPI(FakeAPI):
    """Artificial KAT API: official vectors plus a keyed linear fake oracle."""

    def __init__(self) -> None:
        super().__init__()
        self.prefix_response = self._prefix
        self.scalar_response = self._scalar

    @staticmethod
    def value(point: int, key: tuple[int, int, int], rounds: int) -> int:
        for official_key, official_point, expected in data._OFFICIAL:
            if rounds == 31 and key == official_key and point == official_point:
                return expected
        offset = ((key[0] * 0x9E3779B97F4A7C15) ^ (key[1] << 17) ^ key[2]) & ((1 << 64) - 1)
        return (point + offset + rounds * 0x0101010101010101) & ((1 << 64) - 1)

    def _prefix(self, points: Words, key_words: tuple[int, int, int],
                rounds: tuple[int, ...]) -> Words:
        rows = [[self.value(int(point), key_words, rounds_) for rounds_ in rounds]
                for point in points]
        return np.asarray(rows, dtype=np.uint64)

    def _scalar(self, points: tuple[int, ...], key_words: tuple[int, int, int],
                rounds: int) -> tuple[int, ...]:
        return tuple(self.value(point, key_words, rounds) for point in points)


@pytest.fixture
def fixture_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> data._Settings:
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE', str(tmp_path / 'old/keys.bin'))
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE_SHA256', sha256(_ARCHIVE).hexdigest())
    return data._Settings(train_rows=4, test_rows=4, train_sha=digest(TRAIN),
                          test_sha=digest(TEST), archive_sha=sha256(_ARCHIVE).hexdigest(),
                          chunk_rows=2)


def panels(m: Meter, settings: data._Settings, api: FakeAPI) -> data.Panels:
    return data._production(m, settings=settings, api=api.api())


def test_production_api_wiring_and_defaults() -> None:
    from cipher_lab_plugins.direct_block.routed64_frontier import key_archive as legacy

    from cipher_lab.ciphers import present, present_prefix

    api = data._api()
    assert api.read is legacy.read and api.sample is r45._sample_test
    assert api.prefixes is present_prefix.encrypt_prefixes
    assert api.scalar is present.encrypt_many
    s = data._Settings()
    assert (s.train_rows, s.test_rows, s.chunk_rows) == (524288, 65536, 65536)
    assert s.archive_sha == config.KEY_ARCHIVE_SHA256
    assert s.train_sha == config.TRAIN_PLAINTEXT_SHA256
    assert s.test_sha == config.TEST_PLAINTEXT_SHA256
    assert (data._FIRST_OFFSET, data._SECOND_OFFSET, data._PRESENT_KEY_BYTES) == (0, 16, 10)
    assert data._PUB_KEY == _PUB_KEY and data._PUB_POINTS == _PUB_POINTS
    assert data._PUB_ROUNDS == (5, 6, 7, 8)
    assert len(data._OFFICIAL) == 4
    assert data._key_words(_ARCHIVE[0:10]) == (
        int.from_bytes(_ARCHIVE[0:4], 'little'), int.from_bytes(_ARCHIVE[4:8], 'little'),
        int.from_bytes(_ARCHIVE[8:10], 'little'))


def test_all_slots_share_ordered_splits_with_one_block_per_row(
    fixture_env: data._Settings, capsys: pytest.CaptureFixture[str],
) -> None:
    api, m = FakeAPI(), meter()
    p = panels(m, fixture_env, api)
    assert api.prefix_calls == [] and api.scalar_calls == []
    assert [(path, pin) for path, pin in api.reads] == [
        (Path(os.environ['ROUTED64_KEY_ARCHIVE']), sha256(_ARCHIVE).hexdigest())]
    assert [(d, s, r, len(e)) for d, s, r, e in api.samples] == [
        (config.TRAIN_DOMAIN, config.SPLIT_SEED, 4, 0),
        (config.TEST_DOMAIN, config.SPLIT_SEED, 4, 1),
    ]
    raw_keys = {1: _ARCHIVE[0:10], 2: _ARCHIVE[16:26]}
    keys = {index: data._key_words(value) for index, value in raw_keys.items()}
    for slot, (_, target, index) in config.CELLS.items():
        for split, words in (('train', TRAIN), ('test', TEST)):
            before = len(api.prefix_calls)
            result = p.panel(slot, split)
            assert isinstance(result, Panel) and isinstance(result, r45.Panel)
            assert len(result) == 4
            target_words = tuple(int(w) ^ (target << 8) for w in words)
            c8_words = tuple(int(w) ^ (8 << 8) for w in words)
            x, y = result.batch(np.arange(4, dtype=np.intp))
            expected_x = [[int(b) for b in f'{word:064b}'] for word in c8_words]
            expected_y = [[int(b) for b in f'{word:064b}'] for word in target_words]
            np.testing.assert_array_equal(x, expected_x)
            np.testing.assert_array_equal(y, expected_y)
            assert x.dtype == np.float32 and y.dtype == np.uint8
            assert api.prefix_calls[before:] == [
                (words[:2], keys[index], (target, 8)),
                (words[2:], keys[index], (target, 8)),
            ]
            assert result.plaintext_sha256 == digest(words)
            assert result.plaintext_sha256 != r45.Panel.plaintext_sha256.__get__(result)
            assert result.plaintext_sha256 != digest(target_words)
            assert result.plaintext_sha256 != digest(c8_words)
            with pytest.raises(ValueError):
                result.labels.setflags(write=True)
    assert json.loads(json.dumps(p.audit)) == {
        'train_rows': 4, 'test_rows': 4,
        'train_plaintext_sha256': digest(TRAIN), 'test_plaintext_sha256': digest(TEST),
        'key_archive_sha256': sha256(_ARCHIVE).hexdigest(),
        'key_archives': {'routed64-v1': {'sha256': sha256(_ARCHIVE).hexdigest(), 'bytes': 80}},
        'key_sha256': {'present': {f'k{i:02d}': sha256(k).hexdigest()
                                   for i, k in raw_keys.items()}},
        'key_archive_ids': {'present': 'routed64-v1'},
    }
    serialized = json.dumps(p.audit)
    assert 'keys.bin' not in serialized and 'label' not in serialized
    assert capsys.readouterr() == ('', '')
    assert len(api.reads) == 1
    # 6 slots x 2 splits x 4 rows x 1 block.
    counts(m, 48, 48)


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
        request_slot, request_split = 'present-r8-to-r7-k03', 'train'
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
        def response(points: Words, key: tuple[int, int, int],
                     rounds: tuple[int, ...]) -> Words:
            with pytest.raises(ValueError):
                p.panel(config.SLOTS[1], 'train')
            return _default_prefix(points, key, rounds)

        api.prefix_response = response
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
    assert [c[0] for c in api.prefix_calls] == [TRAIN[:2], TRAIN[2:]]
    counts(m, 4, 4)
    p.panel(slot, 'test')
    assert [c[0] for c in api.prefix_calls][2:] == [TEST[:2], TEST[2:]]
    counts(m, 8, 8)


def test_data_response_validator_rejects_alias_readonly_shape_dtype() -> None:
    rows = 2
    chunk = np.array([1, 2], dtype=np.uint64)
    good = np.stack([chunk, chunk], axis=1)
    assert data._response(good, chunk, rows)
    # 2D alias against a shared backing buffer is rejected.
    backing = np.zeros((2, 2), dtype=np.uint64)
    assert not data._response(backing, backing[0], rows)
    readonly = good.copy()
    readonly.setflags(write=False)
    assert not data._response(readonly, chunk, rows)
    assert not data._response(good.T, chunk, rows)
    assert not data._response(good.astype(np.int64), chunk, rows)
    assert not data._response(good.reshape(-1), chunk, rows)
    assert not data._response(good, chunk, 1)


@pytest.mark.parametrize('fault', ['prefix_exception', 'prefix_tuple', 'prefix_shape',
                                   'prefix_dtype', 'prefix_mutate', 'prefix_noncontiguous',
                                   'prefix_readonly', 'prefix_duplicate_output',
                                   'prefix_reuse_prior', 'prefix_shared_scratch'])
def test_bad_oracle_is_sanitized_and_permanently_closed(
    fixture_env: data._Settings, fault: str,
) -> None:
    api, m = FakeAPI(), meter()
    held: list[Words] = []

    def prefix_response(points: Words, key: tuple[int, int, int],
                        rounds: tuple[int, ...]) -> object:
        if fault == 'prefix_exception':
            raise RuntimeError('private key bytes/path arguments')
        if fault == 'prefix_tuple':
            return tuple(map(int, points))
        if fault == 'prefix_shape':
            return points.copy().reshape(-1, 1)
        if fault == 'prefix_dtype':
            return np.stack([points, points], axis=1).astype(np.int64)
        if fault == 'prefix_mutate':
            points.setflags(write=True)
            points[0] ^= np.uint64(1)
            return _default_prefix(points, key, rounds)
        if fault == 'prefix_noncontiguous':
            matrix = np.stack([points, points ^ np.uint64(1)], axis=1)
            return matrix[:, ::-1]
        if fault == 'prefix_readonly':
            result = _default_prefix(points, key, rounds)
            result.setflags(write=False)
            return result
        if fault == 'prefix_duplicate_output':
            out = np.zeros((len(points), 2), dtype=np.uint64)
            held.append(out)
            if len(held) > 1:
                return held[0]
            return out
        if fault == 'prefix_reuse_prior':
            if held:
                return held[0]
            out = _default_prefix(points, key, rounds)
            held.append(out)
            return out
        if fault == 'prefix_shared_scratch':
            if not held:
                held.append(np.empty((len(points), 2), dtype=np.uint64))
            scratch = held[0]
            if scratch.shape == (len(points), 2):
                scratch[:, 0] = points
                scratch[:, 1] = points
                return scratch
            return _default_prefix(points, key, rounds)
        return _default_prefix(points, key, rounds)

    api.prefix_response = prefix_response
    p = panels(m, fixture_env, api)
    with pytest.raises(ValueError) as error:
        p.panel(config.SLOTS[0], 'train')
    assert 'private' not in str(error.value)
    assert error.value.__context__ is None and error.value.__cause__ is None
    with pytest.raises(ValueError, match='closed'):
        p.panel(config.SLOTS[1], 'train')
    assert cast(int, m.snapshot()['completed_real_blocks']) < 8 or fault in (
        'prefix_duplicate_output', 'prefix_reuse_prior')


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
        raw[16:26] = raw[0:10]
        api.raw = bytes(raw)
        fixture_env = data._Settings(train_rows=4, test_rows=4, train_sha=digest(TRAIN),
                                     test_sha=digest(TEST),
                                     archive_sha=sha256(api.raw).hexdigest(), chunk_rows=2)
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
    assert not api.prefix_calls and not api.scalar_calls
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


# ---------------------------------------------------------------- public KAT gate


def test_fake_gate_success_exact_23_blocks_and_calls() -> None:
    api, m = GateAPI(), meter(23)
    data._verify_public(m, api.api())
    counts(m, 23, 23)
    # 4 official scalar + 4 official prefix + 1 public prefix + 4 public scalar calls.
    assert len(api.scalar_calls) == 8 and len(api.prefix_calls) == 5
    for index, (key, point, _expected) in enumerate(data._OFFICIAL):
        assert api.prefix_calls[index][0] == (point,)
        assert api.prefix_calls[index][1] == key
        assert api.prefix_calls[index][2] == (31,)
        assert api.scalar_calls[index][0] == (point,)
        assert api.scalar_calls[index][1] == key
        assert api.scalar_calls[index][2] == 31
    assert api.prefix_calls[4][0] == _PUB_POINTS
    assert api.prefix_calls[4][1] == _PUB_KEY and api.prefix_calls[4][2] == (5, 6, 7, 8)
    assert [(call[0], call[1], call[2]) for call in api.scalar_calls[4:]] == [
        (_PUB_POINTS, _PUB_KEY, rounds) for rounds in (5, 6, 7, 8)]


def test_verify_public_delegates_to_api(monkeypatch: pytest.MonkeyPatch) -> None:
    api, m = GateAPI(), meter(23)
    monkeypatch.setattr(data, '_api', api.api)
    data.verify_public(m)
    counts(m, 23, 23)


@pytest.mark.parametrize('fault', ['scalar', 'prefix', 'public_prefix', 'public_scalar',
                                   'scalar_exception', 'prefix_exception'])
def test_gate_wrong_value_or_exception_fails_closed(fault: str) -> None:
    api, m = GateAPI(), meter(23)
    if fault == 'scalar':
        api.scalar_response = lambda points, key, rounds: (0,)
    elif fault == 'prefix':
        api.prefix_response = lambda points, key, rounds: np.zeros((1, 1), dtype=np.uint64)
    elif fault == 'public_prefix':
        def wrong_prefix(points: Words, key: tuple[int, int, int],
                         rounds: tuple[int, ...]) -> Words:
            if len(points) == 3:
                result = GateAPI.value(0, key, rounds[0])
                return np.full((3, len(rounds)), result, dtype=np.uint64)
            return np.array([[GateAPI.value(int(points[0]), key, rounds[0])]], dtype=np.uint64)

        api.prefix_response = wrong_prefix
    elif fault == 'public_scalar':
        def wrong_scalar(points: tuple[int, ...], key: tuple[int, int, int],
                         rounds: int) -> tuple[int, ...]:
            if rounds == 31:
                return tuple(GateAPI.value(p, key, rounds) for p in points)
            return (0,) * len(points)

        api.scalar_response = wrong_scalar
    elif fault == 'scalar_exception':
        def scalar_raise(points: tuple[int, ...], key: tuple[int, int, int], rounds: int
                         ) -> tuple[int, ...]:
            raise RuntimeError('private key bytes')

        api.scalar_response = scalar_raise
    else:
        def prefix_raise(points: Words, key: tuple[int, int, int],
                         rounds: tuple[int, ...]) -> Words:
            raise RuntimeError('private key bytes')

        api.prefix_response = prefix_raise
    with pytest.raises(ValueError, match='^public PRESENT gate$') as error:
        data._verify_public(m, api.api())
    assert error.value.__context__ is None and error.value.__cause__ is None
    snap = m.snapshot()
    assert (cast(int, snap['completed_real_blocks'])
            <= cast(int, snap['attempted_real_blocks']) <= 23)
    for kind in ('null_words', 'optimizer_updates', 'forward_rows'):
        assert snap[f'attempted_{kind}'] == snap[f'completed_{kind}'] == 0


@pytest.mark.parametrize('fault', ['tuple', 'shape', 'dtype', 'readonly', 'noncontiguous',
                                   'alias', 'mutate_input', 'duplicate_result'])
def test_gate_prefix_response_tamper_or_alias_fails_closed(fault: str) -> None:
    api, m = GateAPI(), meter(23)
    held: list[Words] = []

    def tampered(points: Words, key: tuple[int, int, int],
                 rounds: tuple[int, ...]) -> object:
        rows, cols = len(points), len(rounds)
        good = api._prefix(points, key, rounds)
        if fault == 'tuple':
            return tuple(int(point) for point in points)
        if fault == 'shape':
            return good.reshape(rows, max(1, cols - 1)) if cols > 1 else good.reshape(-1)
        if fault == 'dtype':
            return good.astype(np.int64)
        if fault == 'readonly':
            good.setflags(write=False)
            return good
        if fault == 'noncontiguous':
            if cols == 1:
                widened = np.repeat(good, 2, axis=1)
                return widened[:, ::2]
            return good[:, ::-1]
        if fault == 'alias':
            backing = np.zeros((rows * cols + 1,), dtype=np.uint64)
            return backing[:rows * cols].reshape(rows, cols)
        if fault == 'mutate_input':
            points[0] ^= np.uint64(1)
            return good
        if fault == 'duplicate_result':
            if held:
                return held[0]
            held.append(good)
            return good
        return good

    api.prefix_response = tampered
    with pytest.raises(ValueError, match='^public PRESENT gate$') as error:
        data._verify_public(m, api.api())
    assert error.value.__context__ is None and error.value.__cause__ is None
    snap = m.snapshot()
    assert (cast(int, snap['completed_real_blocks'])
            <= cast(int, snap['attempted_real_blocks']) <= 23)


def test_gate_denial_never_calls_unreserved() -> None:
    api, m = GateAPI(), meter(20)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        data._verify_public(m, api.api())
    snap = m.snapshot()
    assert snap['attempted_real_blocks'] == snap['completed_real_blocks'] == 20
    counts(m, 20, 20)


def test_label_uniqueness_is_enforced(fixture_env: data._Settings) -> None:
    api, m = FakeAPI(), meter()
    api.prefix_response = lambda points, _key, _rounds: np.zeros(
        (len(points), 2), dtype=np.uint64)
    p = panels(m, fixture_env, api)
    with pytest.raises(ValueError, match='^invalid label block response$'):
        p.panel(config.SLOTS[0], 'train')


def test_label_rejects_response_mutating_input_and_closes_provider(
    fixture_env: data._Settings,
) -> None:
    class MutatingAPI(FakeAPI):
        def prefixes(self, points: Words, key_words: tuple[int, int, int],
                     rounds: tuple[int, ...]) -> Words:
            self.prefix_calls.append((tuple(map(int, points)), key_words, rounds))
            points[:] ^= np.uint64(1)
            return _default_prefix(points, key_words, rounds)

    m = meter(100)
    p = panels(m, fixture_env, MutatingAPI())
    with pytest.raises(ValueError, match='invalid label block response'):
        p.panel(config.SLOTS[0], 'train')
    snap = m.snapshot()
    assert snap['attempted_real_blocks'] == 2
    assert snap['completed_real_blocks'] == 0
    with pytest.raises(ValueError, match='closed'):
        p.panel(config.SLOTS[1], 'train')


def test_gate_rejects_shared_scratch_buffer_between_prefix_calls() -> None:
    scratch = np.empty((1, 1), dtype=np.uint64)

    class ScratchAPI(GateAPI):
        def _prefix(self, points: Words, key_words: tuple[int, int, int],
                    rounds: tuple[int, ...]) -> Words:
            if len(points) == 1 and len(rounds) == 1:
                scratch[0, 0] = self.value(int(points[0]), key_words, rounds[0])
                return scratch
            return super()._prefix(points, key_words, rounds)

    m = meter(23)
    api = ScratchAPI()
    with pytest.raises(ValueError, match='^public PRESENT gate$'):
        data._verify_public(m, api.api())
    snap = m.snapshot()
    # Official scalar/prefix 1 and scalar 2 complete (3), the second prefix aliases.
    assert snap['completed_real_blocks'] == 3
    assert snap['attempted_real_blocks'] == 4


# ---------------------------------------------------------------- model


def test_inv_present_gather_exact_inverse_property() -> None:
    import torch
    from cipher_lab_plugins.direct_block.present_r8_inv_pred import model
    from cipher_lab_plugins.direct_block.routed_lstm import geometry

    gather = model._INV_PRESENT_GATHER
    assert gather == tuple(16 * dest % 63 for dest in range(63)) + (63,)
    assert len(gather) == 64 and set(gather) == set(range(64))
    assert gather[0] == 0 and gather[63] == 63
    for dest in range(63):
        assert (4 * gather[dest]) % 63 == dest
    forward = geometry._PRESENT[0]
    assert gather != forward
    assert tuple(gather[forward[dest]] for dest in range(64)) == tuple(range(64))
    assert tuple(forward[gather[dest]] for dest in range(64)) == tuple(range(64))
    route = model._PresentInvRoute()
    assert torch.equal(route.indices, torch.tensor(gather, dtype=torch.long))
    states = torch.arange(2 * 16 * 300, dtype=torch.float32).reshape(2, 16, 300)
    out = route(states)
    expected = states.reshape(2, 64, 75).index_select(
        1, torch.tensor(gather, dtype=torch.long)).reshape_as(states)
    assert torch.equal(out, expected)


def test_lstm_architecture_parameters_and_deterministic_init() -> None:
    import torch
    from cipher_lab_plugins.direct_block.present_r8_inv_pred import model

    a = model.build(config.INIT_SEED)
    b = model.build(config.INIT_SEED)
    c = model.build(config.INIT_SEED + 1)
    assert type(a) is model.InversePresentRoutedLSTM and isinstance(a, torch.nn.Module)
    blocks = cast(list[torch.nn.LSTM], list(a.blocks))
    routes = cast(list[torch.nn.Module], list(a.routes))
    assert len(blocks) == 3 and len(routes) == 2
    assert [(block.input_size, block.hidden_size, block.num_layers) for block in blocks] == [
        (4, 300, 2), (300, 300, 2), (300, 300, 2)]
    assert all(block.batch_first is True and block.dropout == 0.0 for block in blocks)
    assert all(isinstance(route, model._PresentInvRoute) for route in routes)
    assert a.head.in_features == 300 and a.head.out_features == 64
    assert {p.device.type for p in a.parameters()} == {'cpu'}
    assert {p.dtype for p in a.parameters()} == {torch.float32}
    total = sum(p.numel() for p in a.parameters())
    assert total == 3_998_464 == config.PARAMETERS
    assert sum(p.numel() for p in a.parameters() if p.requires_grad) == total
    # Block 0 LSTM(4,300,2)=1,089,600; block 1/2 LSTM(300,300,2)=1,444,800 each;
    # head=300*64+64=19,264.
    assert (sum(p.numel() for p in a.blocks[0].parameters()) == 1_089_600
            and sum(p.numel() for p in a.blocks[1].parameters()) == 1_444_800
            and sum(p.numel() for p in a.blocks[2].parameters()) == 1_444_800)
    assert sum(p.numel() for p in a.head.parameters()) == 19_264
    assert 1_089_600 + 1_444_800 + 1_444_800 + 19_264 == total
    assert 'inv_gather' in dict(a.named_buffers())
    assert 'inv_gather' not in a.state_dict()
    assert not any('indices' in key for key in a.state_dict())
    assert torch.equal(a.inv_gather, torch.tensor(model._INV_PRESENT_GATHER, dtype=torch.long))
    sa, sb, sc = (m.state_dict() for m in (a, b, c))
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert any(not torch.equal(sa[k], sc[k]) for k in sa)
    state = torch.random.get_rng_state()
    model.build(99)
    assert torch.equal(torch.random.get_rng_state(), state)
    with pytest.raises(ValueError):
        model.build(-1)
    with pytest.raises(ValueError):
        model.build(True)
    # Forward wiring: input gather -> 16x4 tokens -> block0 -> route0 -> block1 ->
    # route1 -> block2 -> head(hidden[-1] + final_inputs[:, -1, :]).
    x = torch.arange(64, dtype=torch.float32).reshape(1, 64)
    out0 = torch.full((1, 16, 300), 1.0)
    out1 = torch.full((1, 16, 300), 2.0)
    out2 = torch.full((1, 16, 300), 3.0)
    out3 = torch.full((1, 16, 300), 4.0)
    hidden_in = torch.full((2, 1, 300), 5.0)

    class SpyBlock(torch.nn.Module):
        def __init__(self, out: torch.Tensor, hidden: torch.Tensor | None = None) -> None:
            super().__init__()
            self.out = out
            self.hidden = hidden
            self.seen: list[torch.Tensor] = []

        def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor,
                                                      tuple[torch.Tensor, torch.Tensor]]:
            self.seen.append(seq.detach().clone())
            hidden = self.hidden if self.hidden is not None else torch.zeros(
                2, seq.shape[0], 300)
            return self.out, (hidden, hidden)

    class SpyRoute(torch.nn.Module):
        def __init__(self, out: torch.Tensor) -> None:
            super().__init__()
            self.out = out
            self.seen: list[torch.Tensor] = []

        def forward(self, states: torch.Tensor) -> torch.Tensor:
            self.seen.append(states.detach().clone())
            return self.out

    class SpyHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen: list[torch.Tensor] = []

        def forward(self, flat: torch.Tensor) -> torch.Tensor:
            self.seen.append(flat.detach().clone())
            return torch.zeros(flat.shape[0], 64)

    spy_net = model.build(config.INIT_SEED)
    b0, b1, b2 = SpyBlock(out0), SpyBlock(out2), SpyBlock(out3, hidden_in)
    r0, r1 = SpyRoute(out1), SpyRoute(out3)
    head = SpyHead()
    spy_net.blocks = torch.nn.ModuleList([b0, b1, b2])
    spy_net.routes = torch.nn.ModuleList([r0, r1])
    spy_net.head = cast(torch.nn.Linear, head)
    spy_out = spy_net(x)
    assert spy_out.shape == (1, 64)
    expected_aligned = x.index_select(1, spy_net.inv_gather).reshape(1, 16, 4).contiguous()
    assert len(b0.seen) == 1 and torch.equal(b0.seen[0], expected_aligned)
    assert len(r0.seen) == 1 and torch.equal(r0.seen[0], out0)
    assert len(b1.seen) == 1 and torch.equal(b1.seen[0], out1)
    assert len(r1.seen) == 1 and torch.equal(r1.seen[0], out2)
    assert len(b2.seen) == 1 and torch.equal(b2.seen[0], out3)
    assert len(head.seen) == 1
    assert torch.equal(head.seen[0], hidden_in[-1] + out3[:, -1, :])
    for bad in (torch.zeros(1, 63), torch.zeros(1, 64, dtype=torch.float64),
                torch.zeros(64), torch.zeros(1, 1, 64), torch.zeros(1, 65),
                torch.zeros(2, 2, 4, 8), torch.zeros(1, 64, dtype=torch.float16)):
        with pytest.raises(ValueError, match='FP32 inputs shaped \\[N, 64\\]'):
            a(bad)


def test_checkpoint_roundtrip_restore_and_rejection() -> None:
    import torch
    from cipher_lab_plugins.direct_block.cube_compare import checkpoint
    from cipher_lab_plugins.direct_block.present_r8_inv_pred import model, runtime

    with pytest.raises(ValueError, match='checkpoint SHA-256'):
        runtime.load_predictor(
            b'tampered', torch.device('cpu'), slot=config.SLOTS[0],
            key_sha256='a' * 64, source_sha256='b' * 64,
            expected_checkpoint_sha256='c' * 64,
        )
    slot = config.SLOTS[3]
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
    assert isinstance(loaded, model.InversePresentRoutedLSTM)
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())
    for key, value in src_net.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
    with pytest.raises(ValueError):
        checkpoint.restore(model.build(config.INIT_SEED), raw, identity='wrong',
                           max_bytes=config.CHECKPOINT_BYTES)
    with pytest.raises(ValueError):
        checkpoint.restore(model.build(config.INIT_SEED), b'!', identity=identity.literal(desc),
                           max_bytes=config.CHECKPOINT_BYTES)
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


def test_score_radius_is_twelve_item_family() -> None:
    from math import log, sqrt

    assert score.CI_FAMILY_SIZE == 12
    assert score.radius(65536) == sqrt(log(2 * 12 / .05) / (2 * 65536))
    assert score.GROUPS == {'high': (0, 32), 'low': (32, 64)}
    for value in (fixture_score(), fixture_score(accuracy=1.0, block=1.0, bce=0.001)):
        score.validate(value, 'present', rows=65536)
        score.validate(value, rows=65536)
    with pytest.raises(ValueError):
        score.validate(fixture_score(), 'speck', rows=65536)


def test_score_artificial_measure_compact_and_valid() -> None:
    train = np.array([[0, 1] * 32, [1, 0] * 32, [1] * 64], dtype=np.uint8)
    test = np.array([[0, 1] * 32, [1, 0] * 32], dtype=np.uint8)
    logits = np.array([[-2.0, 2.0] * 32, [2.0, -2.0] * 32], dtype=np.float32)
    result = score.measure('present', train, logits, test)
    assert set(result) == {'model', 'constant', 'bce_gain', 'per_bit', 'groups'}
    assert set(cast(dict[str, object], result['model'])) == {
        'rows', 'correct_bits', 'total_bits', 'correct_blocks', 'accuracy', 'block_accuracy',
        'bce', 'ci_lo', 'ci_hi'}
    assert cast(dict[str, object], result['groups'])['high'] == {
        'start': 0, 'stop': 32,
        'model': {'correct_bits': 64, 'total_bits': 64, 'accuracy': 1.0},
        'constant': {'correct_bits': 32, 'total_bits': 64, 'accuracy': 0.5}}
    m = cast(dict[str, object], result['model'])
    assert m['correct_blocks'] == 2 and m['block_accuracy'] == 1.0 and m['accuracy'] == 1.0
    assert cast(dict[str, list[int]], result['per_bit'])['model_correct'] == [2] * 64
    score.validate(result, 'present', rows=2)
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
        score.validate(v, 'present', rows=65536)


def test_aggregate_depth_gate_and_k_usable() -> None:
    perfect = fixture_score(accuracy=1.0, block=1.0, bce=0.001)
    good = fixture_score(accuracy=0.9, block=0.0, bce=0.3)
    partial = fixture_score(accuracy=0.99, block=0.979, bce=0.3)
    score.validate(partial, 'present', rows=65536)

    def build(by_slot: dict[str, dict[str, object]] | None = None) -> dict[str, object]:
        defaults = dict.fromkeys(config.SLOTS, good)
        if by_slot:
            defaults.update(by_slot)
        return {slot: json.loads(json.dumps(value)) for slot, value in defaults.items()}

    all_perfect = score.aggregate(build(dict.fromkeys(config.SLOTS, perfect)))
    assert all_perfect['cipher'] == 'present' and all_perfect['source_round'] == 8
    assert all_perfect['depth_passed'] == {'1': True, '2': True, '3': True}
    assert all_perfect['k_usable'] == 3
    assert all_perfect['stage_p1_any_gate_passed'] is True
    per = cast(dict[str, dict[str, object]], all_perfect['per_depth'])
    assert set(per) == {'1', '2', '3'}
    assert [per[d]['target_round'] for d in ('1', '2', '3')] == [7, 6, 5]
    assert per['1']['k01_block_accuracy'] == 1.0 and per['1']['k02_block_accuracy'] == 1.0
    assert per['1']['min_block_accuracy'] == 1.0 and per['1']['passed'] is True

    only_depth1 = build({'present-r8-to-r7-k01': perfect, 'present-r8-to-r7-k02': perfect})
    out = score.aggregate(only_depth1)
    assert out['depth_passed'] == {'1': True, '2': False, '3': False}
    assert out['k_usable'] == 1 and out['stage_p1_any_gate_passed'] is True

    non_contiguous = build({
        'present-r8-to-r7-k01': perfect, 'present-r8-to-r7-k02': perfect,
        'present-r8-to-r6-k01': good, 'present-r8-to-r6-k02': good,
        'present-r8-to-r5-k01': perfect, 'present-r8-to-r5-k02': perfect,
    })
    out = score.aggregate(non_contiguous)
    assert out['depth_passed'] == {'1': True, '2': False, '3': True}
    assert out['k_usable'] == 3 and out['stage_p1_any_gate_passed'] is True

    failed_depth1 = build({
        'present-r8-to-r7-k01': perfect, 'present-r8-to-r7-k02': partial,
        'present-r8-to-r6-k01': perfect, 'present-r8-to-r6-k02': perfect,
        'present-r8-to-r5-k01': perfect, 'present-r8-to-r5-k02': perfect,
    })
    out = score.aggregate(failed_depth1)
    assert out['depth_passed'] == {'1': False, '2': True, '3': True}
    assert out['k_usable'] == 3
    per = cast(dict[str, dict[str, object]], out['per_depth'])
    assert per['1']['passed'] is False
    assert number(per['1']['min_block_accuracy']) == pytest.approx(0.979, rel=1e-4)

    none = score.aggregate(build())
    assert none['depth_passed'] == {'1': False, '2': False, '3': False}
    assert none['k_usable'] == 0
    assert none['stage_p1_any_gate_passed'] is False

    with pytest.raises(ValueError):
        score.aggregate({config.SLOTS[0]: good})
    with pytest.raises(ValueError):
        score.aggregate({**build(), 'present-r8-to-r7-k03': good})


# ---------------------------------------------------------------- report fixtures


def audit(rows_train: int = 3, rows_test: int = 2) -> dict[str, object]:
    return dict(
        train_rows=rows_train, test_rows=rows_test,
        train_plaintext_sha256=config.TRAIN_PLAINTEXT_SHA256,
        test_plaintext_sha256=config.TEST_PLAINTEXT_SHA256,
        key_archive_sha256=config.KEY_ARCHIVE_SHA256,
        key_archives={'routed64-v1': {'sha256': config.KEY_ARCHIVE_SHA256, 'bytes': 80}},
        key_sha256={'present': {f'k{k:02d}': sha256(f'public-present-{k}'.encode()).hexdigest()
                                for k in (1, 2)}},
        key_archive_ids={'present': 'routed64-v1'},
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
    for slot, (_, target, key) in config.CELLS.items():
        desc = identity.descriptor(slot, key_sha256=identity.key_digest(public, slot),
                                   source_sha256=source_sha)
        selected = dict(epoch=settings.epochs, step=settings.epochs * steps, train_bce=0.7,
                        ref=f'model/{slot}.pt', sha256=sha256(slot.encode()).hexdigest())
        binding = dict(descriptor=desc, checkpoint_identity=identity.literal(desc),
                       selected=selected)
        bindings[slot] = binding
        arms[slot] = dict(
            slot=slot, cipher='present', rounds=target, key=key, init_seed=config.INIT_SEED,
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
    caps = settings.caps()
    counts = {f'{stage}_{unit}': n for stage in ('attempted', 'completed')
              for unit, n in caps.items()}
    counts.update(wall_elapsed_seconds=1.0, cpu_elapsed_seconds=1.0, rss_bytes=0)
    forwards = dict.fromkeys(('attempted', 'completed'), len(config.SLOTS) * te)
    work = config.work_summary(counts, arms, test_forwards=forwards)
    test.update(keys=keys, activated=dict.fromkeys(config.SLOTS, True), bindings=bindings,
                boundary=score.aggregate(keys), work=work)
    policy = dict(schema=2, wall_seconds=config.WALL_SECONDS, cpu_seconds=config.CPU_SECONDS,
                  deadline_utc='2026-12-26T00:00:00+00:00', rss_stop_bytes=config.RSS_BYTES,
                  output_bytes=config.OUTPUT_BYTES, **caps)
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
    return training._Settings(
        train_rows=3, test_rows=2, batch_size=2, epochs=2,
        train_plaintext_sha256=sha256(np.arange(3, dtype='<u8').tobytes()).hexdigest(),
        test_plaintext_sha256=sha256((np.arange(2, dtype='<u8') + 32).tobytes()).hexdigest())


def escape_check(md: str, html: str) -> bool:
    from html import escape

    return escape(md) in html


def test_report_validate_complete_and_files(small: training._Settings) -> None:
    saved = complete(small, lambda: fixture_score(2))
    report._validate_complete(saved, report._Settings(small.recipe()))
    with pytest.raises(ValueError):
        report.validate_complete(saved)
    files = report._report_files(saved, report._Settings(small.recipe()))
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    md = files['report.md'].decode()
    html = files['index.html'].decode()
    assert json.loads(files['source.json']) == {
        'schema': 1, 'run_id': config.RUN_ID, 'run_ref': f'data/{config.RUN_ID}/run.json',
        'run_sha256': 'e' * 64}
    assert 'PRESENT-80 R8' in md and 'present-r8-to-r7-k01' in md
    assert 'high' in md and 'low' in md and '阶段 P1 门禁' in md
    assert 'CI' in md and 'k_usable' in md
    assert sha256(b'present-r8-to-r7-k01').hexdigest() in md and '4096' in md
    assert escape_check(md, html)
    assert '<script' not in html
    assert html.count('<polyline') == 6 and html.count('<rect') == 6
    serialized = json.dumps(saved).lower()
    assert not any(token in serialized for token in (
        'label_sha', 'c8_sha', 's_target_sha', 'keys.bin'))


@pytest.mark.parametrize('fault', [
    'status', 'source', 'model_identity', 'method', 'duplicate_sha', 'binding', 'artifact',
    'boundary', 'caps', 'device', 'gpu_name', 'gpu_index', 'free', 'count_cap', 'curve', 'flags',
    'panel', 'arm_train_panel', 'arm_test_panel', 'p_sha', 'selected', 'key_archive', 'extra64',
    'wrong_rows', 'phase', 'rounds',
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
        mapping(saved['artifacts'])['model/present-r8-to-r7-k01.pt'] = dict(
            kind='model', bytes=4096, sha256='0' * 64)
    elif fault == 'boundary':
        t['boundary'] = dict(mapping(t['boundary']), k_usable=2)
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
    else:
        first['rounds'] = 8
    with pytest.raises((ValueError, KeyError, TypeError)):
        report._validate_complete(saved, report._Settings(small.recipe()))


def test_report_failed_run_is_robust_to_missing_fields(small: training._Settings) -> None:
    saved = complete(small, lambda: fixture_score(2))
    saved['status'] = 'FAILED'
    s = mapping(saved['summary'])
    saved['summary'] = {'reason': 'KAT_FAILED', 'test': dict(mapping(s['test']), keys={},
                                                              activated={}, bindings={},
                                                              boundary=None, work=None)}
    saved['artifacts'] = {}
    saved['counts'] = {}
    saved['policy'] = {}
    files = report._report_files(saved, report._Settings(small.recipe()))
    md = files['report.md'].decode()
    assert 'FAILED' in md and '0/6' in md and 'UNKNOWN' in md and '未提交' in md
    assert '— | — |' in md
    with pytest.raises(ValueError):
        report.validate_complete(saved)
    saved['summary'] = {'reason': 'X', 'test': {}}
    with pytest.raises(ValueError):
        report._report_files(saved, report._Settings(small.recipe()))
    saved['summary'] = {'reason': 'DEVICE_FAILED', 'test': seed(
        {'cipher_lab_plugins/public_fixture.py': 'f' * 64})}
    files = report._report_files(saved, report._Settings(small.recipe()))
    assert 'FAILED' in files['report.md'].decode() and '0/6' in files['report.md'].decode()
    for bad in ({**saved, 'status': 'WEIRD'}, {**saved, 'status': 'ALARM'},
                {**saved, 'run_id': 'other'},
                {**saved, 'run_ref': 'data/other/run.json'}):
        with pytest.raises(ValueError):
            report._report_files(bad, report._Settings(small.recipe()))


def test_report_rejects_int_bool_boundary_and_blocks_non_succeeded_gate() -> None:
    from copy import deepcopy

    s = training._Settings(train_rows=4, test_rows=2, batch_size=2, epochs=1)
    saved = complete(s, lambda: fixture_score(rows=2, accuracy=1.0, block=1.0, bce=0.001))
    ok_md = report._report_files(saved, report._Settings(s.recipe()))['report.md'].decode()
    assert '门禁（至少一个剥离深度双钥整块 ≥98%）：通过' in ok_md
    bad_type = deepcopy(saved)
    mapping(mapping(mapping(bad_type['summary'])['test'])['boundary'])[
        'stage_p1_any_gate_passed'
    ] = 1
    with pytest.raises(ValueError, match='wrong saved boundary'):
        report._report_files(bad_type, report._Settings(s.recipe()))
    bad_depth = deepcopy(saved)
    depth_map = cast(dict[str, object], mapping(
        mapping(mapping(bad_depth['summary'])['test'])['boundary'])['depth_passed'])
    depth_map['1'] = 1
    with pytest.raises(ValueError, match='wrong saved boundary'):
        report._report_files(bad_depth, report._Settings(s.recipe()))
    failed = deepcopy(saved)
    failed['status'] = 'FAILED'
    md = report._report_files(failed, report._Settings(s.recipe()))['report.md'].decode()
    assert '门禁（至少一个剥离深度双钥整块 ≥98%）：未通过（运行状态为 FAILED' in md
    assert '门禁（至少一个剥离深度双钥整块 ≥98%）：通过' not in md


# ---------------------------------------------------------------- training cycle


@pytest.mark.parametrize('fault', [None, 'restore', 'corrupt', 'duplicate_request', 'early_test'])
def test_owned_six_slot_cycle_artificial(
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
    assert caps['real_blocks'] == 23 + 6 * (32 + 16) == 311
    assert caps['optimizer_updates'] == 6 * 2 * 4 == 48
    assert recipe['updates_per_fit'] == 8
    assert cast(dict[str, object], recipe['panel'])['train_plaintext_sha256'] == train_sha
    now = datetime(2026, 12, 26, tzinfo=UTC)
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
            self.closed = False

        def panel(self, slot: str, split: str) -> Panel:
            if self.closed:
                raise ValueError('label panel provider closed')
            if (slot, split) in attempted:
                raise ValueError('label panel already requested')
            if split == 'test' and states.get(slot) != 'active':
                self.closed = True
                raise ValueError('TEST requires completed TRAIN')
            attempted.add((slot, split))
            requests.append((slot, split))
            if split == 'test':
                assert states[slot] == 'active'
            n = 32 if split == 'train' else 16
            self.meter.reserve('real_blocks', n)
            self.meter.complete('real_blocks', n)
            base = 64 if split == 'test' else 0
            c8 = (np.arange(n, dtype=np.uint64) + np.uint64(base)) ^ np.uint64(0xDEAD)
            mask = np.uint64((1 << 64) - 1)
            target = np.array(
                [base + (i // 2) if i % 2 == 0 else (base + (i // 2)) ^ int(mask)
                 for i in range(n)],
                dtype=np.uint64,
            )
            return Panel(c8, _binary(target), train_sha if split == 'train' else test_sha)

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
                path = model_dir / f'{self.slot}.pt'
                raw = path.read_bytes()
                path.write_bytes(b'!' + raw[1:])

        def predict(self, x: Floats) -> Floats:
            if self.slot == config.SLOTS[1] and fault == 'duplicate_request':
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
        meter.reserve('real_blocks', 23)
        meter.complete('real_blocks', 23)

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
    if fault != 'corrupt':
        assert summary['model_identity'] == config.MODEL_IDENTITY
    if fault in (None, 'duplicate_request'):
        assert code == 0 and raw_saved['status'] == 'SUCCEEDED'
        assert validations == ['RUNNING']
        assert requests == [(s, sp) for s in config.SLOTS for sp in ('train', 'test')]
        saved = read_saved(tmp_path, config.RUN_ID)
        report._validate_complete(saved, report._Settings(recipe))
        files = report._report_files(saved, report._Settings(recipe))
        with pytest.raises(ValueError):
            report.validate_complete(saved)
        written = tmp_path / 'result' / config.RUN_ID / 'report.md'
        assert written.read_bytes() == files['report.md']
        assert (tmp_path / 'result' / config.RUN_ID / 'index.html').is_file()
        assert (tmp_path / 'result' / config.RUN_ID / 'source.json').is_file()
        c = mapping(raw_saved['counts'])
        assert c['completed_real_blocks'] == 23 + 6 * (32 + 16) == 311
        assert c['completed_optimizer_updates'] == 6 * 2 * 4
        assert c['completed_forward_rows'] == 6 * 2 * 32 + 6 * 16
        for split in ('train', 'test'):
            assert summary[f'{split}_plaintext_sha256'] == (
                train_sha if split == 'train' else test_sha)
            for slot in config.SLOTS:
                panel_record = mapping(mapping(summary['arms'])[slot])[f'{split}_panel']
                assert panel_record == {
                    'rows': 32 if split == 'train' else 16,
                    'plaintext_sha256': train_sha if split == 'train' else test_sha}
        work = mapping(summary['work'])
        assert work['completed_test_forward_rows'] == 96
        assert work['completed_train_presentations'] == 6 * 2 * 32
        boundary = mapping(test['boundary'])
        assert boundary['cipher'] == 'present' and boundary['source_round'] == 8
        assert boundary['depth_passed'] == {'1': False, '2': False, '3': False}
        assert boundary['k_usable'] == 0
        assert boundary['stage_p1_any_gate_passed'] is False
    else:
        assert code == 4 and raw_saved['status'] == 'FAILED'
        if fault in ('restore', 'corrupt'):
            assert set(mapping(test['keys'])) == {config.SLOTS[0]}
            assert (config.SLOTS[1], 'test') not in requests
            assert mapping(summary)['reason'] == ('BEST_RELOAD_FAILED' if fault == 'restore'
                                                 else 'HASH_MISMATCH')
        assert test['boundary'] is None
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


# ---------------------------------------------------------------- runtime / CLI


def test_runtime_device_rejects_wrong_environment_uuid_count_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from cipher_lab_plugins.direct_block.present_r8_inv_pred import runtime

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
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-other')
    with pytest.raises(ValueError, match='environment'):
        runtime.device()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config.GPU_UUID)
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG')
    with pytest.raises(ValueError, match='environment'):
        runtime.device()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    with pytest.raises(ValueError, match='device count'):
        runtime.device()
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: type('P', (), {
        'uuid': 'GPU-00000000-0000-0000-0000-000000000000', 'name': 'NVIDIA RTX A6000',
        'total_memory': 1})())
    with pytest.raises(ValueError, match='identity'):
        runtime.device()
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: type('P', (), {
        'uuid': 'GPU-' + config.GPU_UUID[4:], 'name': 'NVIDIA RTX 4090',
        'total_memory': 49152 * 2**20})())
    with pytest.raises(ValueError, match='identity'):
        runtime.device()
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: type('P', (), {
        'uuid': 'GPU-' + config.GPU_UUID[4:], 'name': 'NVIDIA RTX A6000',
        'total_memory': 49152 * 2**20})())
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda d: (config.GPU_FREE_BYTES - 1, 0))
    with pytest.raises(ValueError, match='memory'):
        runtime.device()


def test_cli_device_delegates_to_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.direct_block.present_r8_inv_pred import runtime

    monkeypatch.setattr(runtime, 'device', lambda: {'ok': 1})
    assert cli._device() == {'ok': 1}


@pytest.mark.parametrize('pin', [None, 'bad', 'F' * 64])
def test_missing_or_malformed_pin_no_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: str | None
) -> None:
    monkeypatch.delenv(config.SOURCE_PIN_ENV, raising=False)
    if pin is not None:
        monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
    policy = Policy(2, 1, 1, '2026-12-26T00:00:00Z', **config.CAPS,
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES)
    assert cli._run(tmp_path, config.RUN_ID, config.recipe(), policy, Clocks()) == 4
    assert not list(tmp_path.iterdir())


def test_wrong_run_id_rejected_before_pin(tmp_path: Path) -> None:
    policy = Policy(2, 1, 1, '2026-12-26T00:00:00Z', **config.CAPS,
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES)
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
    policy = Policy(2, 1, 1, '2026-12-26T00:00:00Z', **config.CAPS,
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES)
    code = cli._run(tmp_path, config.RUN_ID, config.recipe(), policy,
                    Clocks(utc=lambda: datetime(2026, 12, 21, tzinfo=UTC)))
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
    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, '2026-12-26T00:00:00Z',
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
    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, '2026-12-26T00:00:00Z',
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
    import shutil

    for name in ('src', 'plugins', 'configs'):
        shutil.copytree(_ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns('__pycache__'))
    script = """
import sys
class NoScience:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch'}: raise AssertionError(fullname)
sys.meta_path.insert(0, NoScience())
from cipher_lab_plugins.direct_block.present_r8_inv_pred import cli, config, report, score
from cipher_lab.cli import main
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
identity = cli.source_identity()
assert identity and all(len(v) == 64 for v in identity.values())
for rel in cli._REQUIRED:
    assert rel in identity, rel
for rel in ('cipher_lab/ciphers/present.py', 'cipher_lab/ciphers/present_prefix.py',
            'cipher_lab/ciphers/__init__.py',
            'cipher_lab_plugins/innovation1/prefix_bridge/cli.py',
            'cipher_lab_plugins/innovation1/present_card_fresh/source.py',
            'cipher_lab_plugins/innovation1/source.py'):
    assert rel in identity, rel
raise SystemExit(main())
"""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(tmp_path / n) for n in
                                                       ('src', 'plugins'))}
    args = [sys.executable, '-B', '-S', '-c', script, '--plugin',
            'cipher_lab_plugins.direct_block.present_r8_inv_pred.cli', 'check', '--config',
            'configs/direct-block-present-r8-inv-pred.json']
    result = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True,
                            timeout=60, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert json.loads(result.stdout)['status'] == 'VALID'
    for mod_name, fake_file in (
        ('cipher_lab.ciphers.present_prefix', '/wrong/present_prefix.py'),
        ('cipher_lab.ciphers.present', '/wrong/present.py'),
        ('cipher_lab_plugins.direct_block.present_r8_inv_pred.runtime', '/wrong/runtime.py'),
        ('cipher_lab_plugins.innovation1.present_card_fresh.source', '/wrong/source.py'),
    ):
        shadow = (
            'import sys, types\n'
            'from cipher_lab_plugins.direct_block.present_r8_inv_pred import cli\n'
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
    code = """
import sys
from cipher_lab.ciphers import present, present_prefix

def _forbid(*args, **kwargs):
    raise AssertionError('unexpected real cipher call during import closure test')

present.encrypt_many = _forbid
present_prefix.encrypt_prefixes = _forbid
present_prefix._encrypt_into = _forbid
present_prefix._round_keys = _forbid
present_prefix._p_layer_table = _forbid

from cipher_lab_plugins.direct_block.present_r8_inv_pred import (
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
    'cipher_lab.ciphers.present', 'cipher_lab.ciphers.present_prefix',
    'cipher_lab.ciphers.__init__',
}
missing = []
for name in sorted(loaded_set):
    stem = name.replace('.', '/')
    if not any(c in identity for c in (f'{stem}.py', f'{stem}/__init__.py')):
        missing.append(name)
assert not missing, missing
assert 'cipher_lab_plugins/innovation1/present_card_fresh/source.py' in identity
print(f'CLOSURE_OK count={len(identity)}')
"""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_ROOT / n) for n in ('src', 'plugins'))}
    result = subprocess.run([sys.executable, '-B', '-c', code], cwd=_ROOT, env=env,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert 'CLOSURE_OK count=' in result.stdout


def test_cli_deadline_admission_matches_launcher_margin(tmp_path: Path) -> None:
    from cipher_lab_plugins.innovation1.prefix_bridge.cli import _main

    entered: list[str] = []
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    cfg = _ROOT / _CONFIG

    def ok_runner(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
                  clocks: Clocks) -> int:
        entered.append(run_id)
        return 0

    good = (now + timedelta(seconds=43140)).isoformat().replace('+00:00', 'Z')
    code_ok = _main(
        ['run', '--config', str(cfg), '--root', str(tmp_path), '--run-id', config.RUN_ID,
         '--deadline-utc', good],
        prog='direct-block-present-r8-inv-pred', recipe=config.recipe(),
        wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
        output=config.OUTPUT_BYTES, caps=config.CAPS,
        clocks_factory=lambda: Clocks(utc=lambda: now), runner=ok_runner,
    )
    assert code_ok == 0 and entered == [config.RUN_ID]

    bad = (now + timedelta(seconds=43201)).isoformat().replace('+00:00', 'Z')
    entered.clear()
    code_bad = _main(
        ['run', '--config', str(cfg), '--root', str(tmp_path), '--run-id', config.RUN_ID,
         '--deadline-utc', bad],
        prog='direct-block-present-r8-inv-pred', recipe=config.recipe(),
        wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
        output=config.OUTPUT_BYTES, caps=config.CAPS,
        clocks_factory=lambda: Clocks(utc=lambda: now), runner=ok_runner,
    )
    assert code_bad == 2 and not entered


def test_load_predictor_requires_matching_checkpoint_sha256() -> None:
    import torch
    from cipher_lab_plugins.direct_block.cube_compare import checkpoint
    from cipher_lab_plugins.direct_block.present_r8_inv_pred import model, runtime

    with pytest.raises(ValueError, match='checkpoint SHA-256'):
        runtime.load_predictor(
            b'tampered', torch.device('cpu'), slot=config.SLOTS[0],
            key_sha256='a' * 64, source_sha256='b' * 64,
            expected_checkpoint_sha256='c' * 64,
        )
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
    assert isinstance(loaded, model.InversePresentRoutedLSTM)
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())
    for key, value in src_net.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


# ---------------------------------------------------------------- standalone real KAT


def _standalone(extra: list[str]) -> subprocess.CompletedProcess[str]:
    """Run this file as a script in a fresh interpreter (no pytest poison)."""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(
        str(_ROOT / n) for n in ('src', 'plugins', 'tests'))}
    args = [sys.executable, '-B', str(Path(__file__).resolve()), *extra]
    return subprocess.run(args, cwd=_ROOT, env=env, capture_output=True, text=True,
                          timeout=900, check=False)


@pytest.mark.science
def test_standalone_public_kat_and_micro_end_to_end() -> None:
    """Real 23-block PRESENT-80 KAT plus tiny real model forward/backward/readback."""
    result = _standalone(['--stage-p1-public'])
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert 'public_kat_blocks=23' in result.stdout
    assert 'STAGEP1_PUBLIC_OK' in result.stdout
    assert 'optimizer_updates=0' in result.stdout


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
    assert 'expected --stage-p1-public' in result.stderr
    assert 'forbidden_import_called' not in result.stdout + result.stderr
    assert 'public_kat_blocks=' not in result.stdout


def _stage_p1_public() -> None:
    import tempfile

    import torch
    from cipher_lab_plugins.direct_block.cube_compare import checkpoint
    from cipher_lab_plugins.direct_block.present_r8_inv_pred import model, runtime

    m = meter(config.KAT_BLOCKS)
    data.verify_public(m)
    snap = m.snapshot()
    assert snap['attempted_real_blocks'] == snap['completed_real_blocks'] == 23
    for kind in ('null_words', 'optimizer_updates', 'forward_rows'):
        assert snap[f'attempted_{kind}'] == snap[f'completed_{kind}'] == 0
    print('public_kat_blocks=23; science_panel_blocks=0; optimizer_updates=0')

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = bytes(range(80))
    assert raw[0:10] != raw[16:26]
    assert raw[0:10] != raw[16:26]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        keys = root / 'keys'
        keys.mkdir()
        os.chmod(keys, 0o700)
        archive_path = keys / 'keys.bin'
        archive_path.write_bytes(raw)
        os.chmod(archive_path, 0o600)
        archive_sha = sha256(raw).hexdigest()
        os.environ['ROUTED64_KEY_ARCHIVE'] = str(archive_path)
        os.environ['ROUTED64_KEY_ARCHIVE_SHA256'] = archive_sha
        config.KEY_ARCHIVE_SHA256 = archive_sha
        m0 = meter(0)
        train_p = r45._sample_test(m0, exclude=(), domain=config.TRAIN_DOMAIN,
                                   seed=config.SPLIT_SEED, rows=16)
        test_p = r45._sample_test(m0, exclude=(train_p,), domain=config.TEST_DOMAIN,
                                  seed=config.SPLIT_SEED, rows=8)
        settings = data._Settings(
            train_rows=16, test_rows=8, train_sha=digest(train_p), test_sha=digest(test_p),
            archive_sha=archive_sha, chunk_rows=4)
        panel_meter = meter(48)
        panels_ = data._production(panel_meter, settings=settings, api=data._api())
        chosen = (config.SLOTS[0], config.SLOTS[1])
        train_panels: dict[str, Panel] = {}
        for slot in chosen:
            train_panels[slot] = panels_.panel(slot, 'train')
            test_panel = panels_.panel(slot, 'test')
            assert len(test_panel) == 8
            assert test_panel.batch(np.arange(2, dtype=np.intp))[0].shape == (2, 64)
        panel_snap = panel_meter.snapshot()
        assert panel_snap['attempted_real_blocks'] == panel_snap['completed_real_blocks'] == 48
        for kind in ('null_words', 'optimizer_updates', 'forward_rows'):
            assert panel_snap[f'attempted_{kind}'] == panel_snap[f'completed_{kind}'] == 0

        source = {'cipher_lab_plugins/public_fixture.py': 'a' * 64}
        source_sha = identity.canonical_sha(source)
        public: dict[str, object] = dict(panels_.audit)
        factory = runtime.make_engine_factory(torch.device('cpu'), public,
                                              source_sha256=source_sha)
        slot = chosen[0]
        arm: dict[str, object] = {}
        engine = factory(slot, arm)
        assert arm['parameters'] == config.PARAMETERS == 3_998_464
        key_sha = identity.key_digest(public, slot)
        desc = identity.descriptor(slot, key_sha256=key_sha, source_sha256=source_sha)
        assert arm['descriptor'] == desc and arm['checkpoint_identity'] == identity.literal(desc)
        x, y = train_panels[slot].batch(np.arange(4, dtype=np.intp))
        assert x.shape == (4, 64) and x.dtype == np.float32
        assert y.shape == (4, 64) and y.dtype == np.uint8
        backward = engine.train_forward(x)
        loss = backward(y)
        assert np.isfinite(loss) and loss >= 0.0
        del backward
        engine.update()
        raw_ckpt = engine.dump()
        ckpt_sha = sha256(raw_ckpt).hexdigest()
        predictor = runtime.load_predictor(
            raw_ckpt, torch.device('cpu'), slot=slot, key_sha256=key_sha,
            source_sha256=source_sha, expected_checkpoint_sha256=ckpt_sha)
        assert isinstance(predictor, model.InversePresentRoutedLSTM)
        assert not predictor.training and all(not p.requires_grad for p in predictor.parameters())
        xt = torch.from_numpy(x)
        with torch.no_grad():
            logits = predictor(xt).numpy()
            logits_again = predictor(xt).numpy()
        assert logits.shape == (4, 64) and logits.dtype == np.float32
        assert np.isfinite(logits).all()
        np.testing.assert_array_equal(logits, logits_again)
        second = runtime.load_predictor(
            raw_ckpt, torch.device('cpu'), slot=slot, key_sha256=key_sha,
            source_sha256=source_sha, expected_checkpoint_sha256=ckpt_sha)
        with torch.no_grad():
            np.testing.assert_array_equal(second(xt).numpy(), logits)
        for bad_slot, bad_key, bad_source, bad_sha in (
            (chosen[1], key_sha, source_sha, ckpt_sha),
            (slot, 'c' * 64, source_sha, ckpt_sha),
            (slot, key_sha, 'd' * 64, ckpt_sha),
            (slot, key_sha, source_sha, 'e' * 64),
        ):
            with pytest.raises(ValueError):
                runtime.load_predictor(
                    raw_ckpt, torch.device('cpu'), slot=bad_slot, key_sha256=bad_key,
                    source_sha256=bad_source, expected_checkpoint_sha256=bad_sha)
        with pytest.raises(ValueError):
            checkpoint.restore(model.build(config.INIT_SEED), raw_ckpt, identity='wrong',
                               max_bytes=config.CHECKPOINT_BYTES)
        for path in root.rglob('*'):
            if path.is_file() and path.name != 'keys.bin':
                serialized = path.read_bytes()
                assert raw[0:10] not in serialized and raw[16:26] not in serialized
                assert b'keys.bin' not in serialized and b'label_sha' not in serialized


if __name__ == '__main__':
    _stage_p1_public()
    print('STAGEP1_PUBLIC_OK')
