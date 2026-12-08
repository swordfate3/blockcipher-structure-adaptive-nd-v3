"""Artificial checks for the R3->R7 screening panels and their data ledger."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_key_control import config as r3_config
from cipher_lab_plugins.direct_block.present_r3_key_control import data as r3_data
from cipher_lab_plugins.direct_block.present_r3_r7_screen import config, data
from cipher_lab_plugins.direct_block.present_w3_10 import data as w3_data
from cipher_lab_plugins.direct_block.present_w3_10_distill import config as distill_config
from cipher_lab_plugins.direct_block.present_w3_10_distill import data as distill_data
from cipher_lab_plugins.direct_block.present_w3_10_pair import data as pair_data
from cipher_lab_plugins.innovation1.prefix_bridge.config import DIFFERENCE
from numpy.typing import NDArray

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / 'configs/direct-block-present-r3-r7-screen.json'
_ARCHIVE = bytes(range(20))
_K01 = (0x06070809, 0x02030405, 0x0001)
_MASK = (1 << 64) - 1
_NEW_SIZES = {'train': 4, 'dev': 4, 'test': 4}
_NEW_CANDIDATES = 8
_SELECT = 2
_NEW_SEED = 2026120812
_NEW_DOMAIN = 'cipher-lab/present80/r3-r7-screen/v1'
_DISTILL_SIZES = {'train': 2, 'dev': 2, 'test': 2}
_DISTILL_SEED = 2026120811
_DISTILL_DOMAIN = 'cipher-lab/present80/w3-10-distill/v1'
_HISTORY = {
    'train': np.array([101, 102], dtype=np.uint64),
    'test': np.array([201, 202], dtype=np.uint64),
}
_OLD_B = {
    'train': np.array([[701, 702], [703, 704]], dtype=np.uint64),
    'dev': np.array([[711, 712], [713, 714]], dtype=np.uint64),
    'test': np.array([[721, 722], [723, 724]], dtype=np.uint64),
}
_PREVIOUS_PAIR = {
    'train': np.array([[501, 502], [503, 504]], dtype=np.uint64),
    'dev': np.array([[511, 512], [513, 514]], dtype=np.uint64),
    'test': np.array([[521, 522], [523, 524]], dtype=np.uint64),
}
_DISTILL = {
    'train': np.array([[601, 602], [603, 604]], dtype=np.uint64),
    'dev': np.array([[611, 612], [613, 614]], dtype=np.uint64),
    'test': np.array([[621, 622], [623, 624]], dtype=np.uint64),
}
_POSITIVE = [
    (1000, 1000 ^ DIFFERENCE),
    (1002, 1002 ^ DIFFERENCE),
    (1004, 1004 ^ DIFFERENCE),
    (1006, 1006 ^ DIFFERENCE),
]
_NEGATIVE = [(1100, 1101), (1102, 1103), (1104, 1105), (1106, 1107)]
_NEW = {
    'train': np.array(_POSITIVE + _NEGATIVE, dtype=np.uint64),
    'dev': np.array([[1200, 1200 ^ DIFFERENCE], [1202, 1203],
                     [1204, 1205], [1206, 1206 ^ DIFFERENCE]], dtype=np.uint64),
    'test': np.array([[1300, 1301], [1302, 1302 ^ DIFFERENCE],
                      [1304, 1305], [1306, 1306 ^ DIFFERENCE]], dtype=np.uint64),
}
# Positive pairs: both ends, left only, both ends, neither. Negative: both, both, both, neither.
_CORRECT_PAIR = {'positive': (0, 2), 'negative': (0, 1, 2)}
_CORRECT_SIDE = {'positive': (0, 1, 2), 'negative': (0, 1, 2)}


def _meter(*, blocks: int = 1024, forwards: int = 1024) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=blocks,
                    null_words=0, rss_stop_bytes=1, output_bytes=0,
                    optimizer_updates=0, forward_rows=forwards)
    return Meter(policy, clocks, lambda: 0)


def _bits(words: np.ndarray, width: int = 64) -> np.ndarray:
    mask = (1 << width) - 1
    return np.asarray([[int(bit) for bit in f'{int(word) & mask:0{width}b}']
                       for word in words], dtype=np.uint8)


def _words(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(bits.astype(np.uint8, copy=False), axis=1, bitorder='big')
    return np.frombuffer(packed.tobytes(), dtype='>u8').astype(np.uint64)


def _packed(words: tuple[int, ...]) -> bytes:
    return pack(f'<{len(words)}Q', *words)


def _digest(points: np.ndarray) -> str:
    return sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()


def _fake3(words: np.ndarray) -> np.ndarray:
    return np.asarray([(int(word) * 0x9E3779B97F4A7C15 + 0x1234) & _MASK
                       for word in words], dtype=np.uint64)


def _fake7_from3(states: np.ndarray) -> np.ndarray:
    return np.asarray([(int(state) * 0xD1B54A32D192ED03 + 0x5678) & _MASK
                       for state in states], dtype=np.uint64)


def _fake7(words: np.ndarray) -> np.ndarray:
    return _fake7_from3(_fake3(words))


def _fake_cipher(words: np.ndarray, key: tuple[int, int, int],
                 rounds: tuple[int, ...]) -> np.ndarray:
    assert key == _K01 and words.dtype == np.uint64 and words.ndim == 1
    result = np.empty((len(words), len(rounds)), dtype=np.uint64)
    for column, round_number in enumerate(rounds):
        result[:, column] = _fake3(words) if round_number == 3 else _fake7(words)
    return result


def _fake_resume(states: np.ndarray, key: tuple[int, int, int]) -> np.ndarray:
    assert key == _K01 and states.dtype == np.uint64 and states.ndim == 1
    return _fake7_from3(states)


def _correct_endpoints() -> set[int]:
    words: set[int] = set()
    for pairs, rows in ((_POSITIVE, (0, 2)), (_NEGATIVE, (0, 1, 2))):
        for row in rows:
            words.update(pairs[row])
    # Positive pair 1 is deliberately correct on its left endpoint only.
    words.add(_POSITIVE[1][0])
    return words


_CORRECT = _correct_endpoints()


def _observed_r7_equality() -> dict[str, int]:
    """Count TRAIN pairs whose resumed and direct R7 blocks agree on both ends."""
    pairs = _NEW['train']
    endpoints = pairs.reshape(-1)
    true3 = _fake3(endpoints)
    correct = np.isin(endpoints, np.fromiter(_CORRECT, dtype=np.uint64))
    predicted = np.where(correct, true3, true3 ^ np.uint64(1))
    equal = (_fake7_from3(predicted) == _fake7(endpoints)).reshape(-1, 2).all(axis=1)
    labels = _labels(pairs)
    return {'positive': int(equal[labels[:, 0] == 1].sum()),
            'negative': int(equal[labels[:, 0] == 0].sum())}


def _labels(pairs: np.ndarray) -> NDArray[np.uint8]:
    return cast(NDArray[np.uint8],
                ((pairs[:, :1] ^ pairs[:, 1:]) == DIFFERENCE).astype(np.uint8))


def _predict(inputs: np.ndarray) -> np.ndarray:
    assert inputs.dtype == np.float32 and inputs.ndim == 2 and inputs.shape[1] == 64
    assert ((inputs == 0) | (inputs == 1)).all()
    words = _words(inputs.astype(np.uint8))
    expected = _fake3(words)
    for index, word in enumerate(words):
        if int(word) not in _CORRECT:
            expected[index] ^= np.uint64(1)
    return np.where(_bits(expected).astype(bool), np.float32(1),
                    np.float32(-1)).astype(np.float32)


class _Archive:
    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self, path: Path, pin: str, count: int) -> bytes:
        assert (path, pin, count) == (self.path, sha256(_ARCHIVE).hexdigest(), 2)
        return _ARCHIVE


def _history(_: Meter) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    return ({'sha256': 'artificial-history', 'unique': True},
            {name: part.copy() for name, part in _HISTORY.items()})


def _install(monkeypatch: pytest.MonkeyPatch) -> None:
    def sample(split: str, seed: int, rows: int, seen: set[int], meter: Meter,
               domain: str) -> np.ndarray:
        if domain == _DISTILL_DOMAIN:
            assert seed == _DISTILL_SEED and rows == 2
            points = _DISTILL[split].copy()
        else:
            assert domain == _NEW_DOMAIN and seed == _NEW_SEED
            assert rows == len(_NEW[split])
            points = _NEW[split].copy()
        seen.update(int(point) for point in points.reshape(-1))
        return points

    monkeypatch.setattr(pair_data, '_sample', sample)

    def replay_old(_: Meter, seen: set[int]) -> dict[str, np.ndarray]:
        points = {split: part.copy() for split, part in _OLD_B.items()}
        seen.update(int(point) for part in points.values() for point in part.reshape(-1))
        return points

    def replay_pair(_: Meter, seen: set[int]) -> dict[str, np.ndarray]:
        points = {split: part.copy() for split, part in _PREVIOUS_PAIR.items()}
        seen.update(int(point) for part in points.values() for point in part.reshape(-1))
        return points

    monkeypatch.setattr(pair_data, '_replay_historical', replay_old)
    monkeypatch.setattr(distill_data, '_replay_previous', replay_pair)


@pytest.fixture
def bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    archive = _Archive(tmp_path / 'artificial-key-batch')
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(archive.path))
    monkeypatch.setattr(data, 'read_batch', archive.read)
    monkeypatch.setattr(data, 'resume_r3_to_r7', _fake_resume)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', _fake_cipher)
    monkeypatch.setattr(w3_data, 'gate',
                        lambda meter: (meter.reserve('real_blocks', 18),
                                       meter.complete('real_blocks', 18)))
    monkeypatch.setattr(r3_config, 'KEY_COUNT', 2)
    monkeypatch.setattr(r3_config, 'KEY_BATCH_SHA256', sha256(_ARCHIVE).hexdigest())
    monkeypatch.setattr(r3_data, '_plaintext', _history)
    monkeypatch.setattr(config, 'SPLIT_ROWS', _NEW_SIZES)
    monkeypatch.setattr(config, 'TRAIN_CANDIDATES', _NEW_CANDIDATES)
    monkeypatch.setattr(config, 'SELECT_PER_CLASS', _SELECT)
    monkeypatch.setattr(config, 'SPLIT_SEED', _NEW_SEED)
    monkeypatch.setattr(config, 'DOMAIN', _NEW_DOMAIN)
    monkeypatch.setattr(config, 'PREVIOUS_DISTILL_PANEL_SHA256', {
        split: _digest(points) for split, points in _DISTILL.items()})
    monkeypatch.setattr(distill_config, 'SPLIT_ROWS', _DISTILL_SIZES)
    monkeypatch.setattr(distill_config, 'SPLIT_SEED', _DISTILL_SEED)
    monkeypatch.setattr(distill_config, 'DOMAIN', _DISTILL_DOMAIN)
    _install(monkeypatch)
    return SimpleNamespace(archive=archive)


def _ledger() -> dict[str, int]:
    return {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
            for unit in ('frozen_predictor_endpoints', 'reference_r3_blocks',
                         'direct_r7_blocks', 'resumed_r7_blocks')}


def test_config_matches_the_confirmed_recipe_and_persisted_json() -> None:
    assert config.SLOTS == ('baseline', 'screened')
    assert (config.WIDTH, config.INPUT_BITS) == (64, 128)
    assert config.PARAMETERS == 33_153 and config.HIDDEN == 128
    assert (config.EPOCHS, config.BATCH_SIZE) == (20, 256)
    assert (config.INIT_SEED, config.ORDER_SEED) == (73, 20261201)
    assert config.SPLIT_ROWS == {'train': 32768, 'dev': 8192, 'test': 65536}
    assert config.TRAIN_CANDIDATES == 34_816
    assert config.SELECT_PER_CLASS == 16_384
    assert config.SPLIT_SEED == 2026120812
    assert config.DOMAIN == 'cipher-lab/present80/r3-r7-screen/v1'
    assert config.RUN_ID == 'innovation2-present-r3-r7-screen-20261208'
    assert config.METHOD == 'direct-block-present80-r3-r7-screen-v1'
    assert config.KAT_BLOCKS == 24
    assert config.SOURCE_PIN_ENV == 'PRESENT_R3_R7_SCREEN_SOURCE_SHA256'
    assert config.work_caps() == {
        'fits': 2, 'train_presentations': 1310720, 'dev_forward_pairs': 16384,
        'test_forward_pairs': 131072, 'frozen_predictor_endpoints': 69632,
        'reference_r3_blocks': 69632, 'direct_r7_blocks': 217088,
        'resumed_r7_blocks': 69632, 'kat_blocks': 24,
    }
    assert config.CAPS == config.count_caps()
    assert dict(config.CAPS) == {
        'real_blocks': 356376, 'null_words': 0,
        'optimizer_updates': 5120, 'forward_rows': 1527808,
    }
    binding = config.source_binding()
    assert set(binding) == {'predictor'}
    predictor = binding['predictor']
    assert isinstance(predictor, dict)
    assert predictor['path_env'] == 'PRESENT_R45_R3_CHECKPOINT'
    assert predictor['epoch'] == 100 and predictor['rounds'] == 3
    recipe_binding = cast(dict[str, object], config.recipe()['source_binding'])
    assert 'score3' not in recipe_binding
    saved = json.loads(_CONFIG.read_text(encoding='utf-8'))
    assert saved == config.recipe()
    assert saved['slots'] == ['baseline', 'screened']
    assert saved['train_candidates'] == 34816
    assert saved['split_rows'] == {'train': 32768, 'dev': 8192, 'test': 65536}
    assert saved['work_caps'] == config.work_caps()
    assert saved['count_caps'] == dict(config.CAPS)


def test_production_samples_candidates_and_rejects_claimed_endpoints(
        bound: SimpleNamespace) -> None:
    meter = _meter()
    work = _ledger()
    panels = data.production(meter, work)
    assert work == _ledger()
    assert panels.audit['train_candidates'] == _NEW_CANDIDATES
    assert panels.audit['split_rows'] == _NEW_SIZES
    split_digests = cast(dict[str, str], panels.audit['split_endpoints_sha256'])
    assert split_digests['train'] == _digest(_NEW['train'])
    assert panels.audit['candidate_endpoints_sha256'] == _digest(_NEW['train'])
    assert panels.audit['previous_distill_split_endpoints_sha256'] == {
        split: _digest(points) for split, points in _DISTILL.items()}
    with pytest.raises(ValueError):
        panels.panel('train')


def test_production_rejects_a_new_endpoint_from_history(
        bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    overlapping = _NEW['train'].copy()
    overlapping[0, 0] = np.uint64(101)
    monkeypatch.setitem(_NEW, 'train', overlapping)
    with pytest.raises(ValueError, match='overlap'):
        data.production(_meter(), _ledger())


def test_train_builds_two_screened_equal_panels_and_counts_in_order(
        bound: SimpleNamespace) -> None:
    meter = _meter()
    work = _ledger()
    panels = data.production(meter, work)
    batch = panels.train(_predict)
    assert set(batch.panels) == {'baseline', 'screened'}
    assert set(batch.audit) == {
        'classes', 'train_endpoints_sha256', 'candidate_endpoints_sha256'}
    classes = cast(dict[str, dict[str, int]], batch.audit['classes'])
    positive, negative = classes['positive'], classes['negative']
    assert positive == {
        'candidates': 4, 'correct_endpoints': 5, 'correct_pairs': 2,
        'consistent_r7_pairs': 2, 'baseline_selected': 2,
        'screened_selected': 2, 'selected_overlap': 1,
    }
    assert negative == {
        'candidates': 4, 'correct_endpoints': 6, 'correct_pairs': 3,
        'consistent_r7_pairs': 3, 'baseline_selected': 2,
        'screened_selected': 2, 'selected_overlap': 2,
    }
    # The continuation audit reports observed resumed/direct equality per pair,
    # independently recomputed here without any endpoint-correctness mask.
    assert {name: values['consistent_r7_pairs']
            for name, values in classes.items()} == _observed_r7_equality()
    assert batch.audit['candidate_endpoints_sha256'] == _digest(_NEW['train'])
    train_hashes = cast(dict[str, str], batch.audit['train_endpoints_sha256'])
    assert len(train_hashes) == 2
    assert train_hashes['baseline'] != train_hashes['screened']
    baseline, screened = batch.panels['baseline'], batch.panels['screened']
    assert len(baseline) == len(screened) == 4
    assert baseline.features.shape == screened.features.shape == (4, 128)
    assert int(baseline.labels.sum()) == int(screened.labels.sum()) == 2
    assert np.all(np.isin(baseline.features, (0, 1)))
    # The baseline first two rows are the first two candidate pairs per class.
    baseline_pairs = np.array([_POSITIVE[0], _POSITIVE[1], _NEGATIVE[0], _NEGATIVE[1]])
    assert train_hashes['baseline'] == _digest(baseline_pairs)
    screened_pairs = np.array([_POSITIVE[0], _POSITIVE[2], _NEGATIVE[0], _NEGATIVE[1]])
    assert train_hashes['screened'] == _digest(screened_pairs)
    expected = dict.fromkeys(work, 0)
    for unit in ('frozen_predictor_endpoints', 'reference_r3_blocks',
                 'direct_r7_blocks', 'resumed_r7_blocks'):
        expected[f'attempted_{unit}'] = expected[f'completed_{unit}'] = 16
    assert work == expected
    with pytest.raises(ValueError, match='already'):
        panels.train(_predict)


def test_train_features_resume_from_predicted_three_round_states(
        bound: SimpleNamespace) -> None:
    """Both TRAIN arms continue the *predicted* R3 state, including error rows."""
    panels = data.production(_meter(), _ledger())
    batch = panels.train(_predict)
    baseline, screened = batch.panels['baseline'], batch.panels['screened']
    # Second positive candidate: only its left endpoint is predicted correctly, so
    # it is excluded from the screened arm yet still feeds the baseline arm.
    left, right = _POSITIVE[1]
    predicted = np.array([_fake3(np.array([left]))[0],
                          _fake3(np.array([right]))[0] ^ np.uint64(1)], dtype=np.uint64)
    resumed = _fake7_from3(predicted)
    direct = _fake7_from3(_fake3(np.array([left, right], dtype=np.uint64)))
    assert not np.array_equal(resumed, direct)
    resume_bits = np.concatenate((_bits(resumed[:1]), _bits(resumed[1:])), axis=1)
    direct_bits = np.concatenate((_bits(direct[:1]), _bits(direct[1:])), axis=1)
    assert np.array_equal(baseline.features[1], resume_bits[0].astype(np.float32))
    assert not np.array_equal(baseline.features[1], direct_bits[0].astype(np.float32))
    # Every screened row has both endpoints correct, so resumed and direct coincide.
    screened_pairs = np.array([_POSITIVE[0], _POSITIVE[2], _NEGATIVE[0], _NEGATIVE[1]])
    for row, pair in enumerate(screened_pairs):
        blocks = _fake7(pair)
        expected = np.concatenate((_bits(blocks[:1]), _bits(blocks[1:])), axis=1)
        assert np.array_equal(screened.features[row], expected[0].astype(np.float32))


def test_train_stops_with_public_audit_when_a_class_is_short(
        bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, 'SELECT_PER_CLASS', 3)
    panels = data.production(_meter(), _ledger())
    with pytest.raises(data.ScreeningError) as caught:
        panels.train(_predict)
    audit = caught.value.audit
    assert set(audit) == {'classes', 'train_endpoints_sha256', 'candidate_endpoints_sha256'}
    classes = cast(dict[str, dict[str, int]], audit['classes'])
    assert classes['positive']['correct_pairs'] == 2
    assert classes['positive']['screened_selected'] == 2
    assert classes['negative']['screened_selected'] == 3
    assert audit['candidate_endpoints_sha256'] == _digest(_NEW['train'])


def test_dev_and_test_panels_use_full_128_bit_ciphertext_pairs(
        bound: SimpleNamespace) -> None:
    meter = _meter()
    work = _ledger()
    panels = data.production(meter, work)
    dev = panels.panel('dev')
    assert len(dev) == 4 and dev.features.shape == (4, 128)
    assert int(dev.labels.sum()) == 2
    assert np.all(np.isin(dev.features, (0, 1)))
    expected = _fake7(_NEW['dev'].reshape(-1))
    assert np.array_equal(dev.features[:, :64],
                          _bits(expected[0::2]).astype(np.float32))
    assert np.array_equal(dev.features[:, 64:],
                          _bits(expected[1::2]).astype(np.float32))
    assert work['attempted_direct_r7_blocks'] == 8
    with pytest.raises(ValueError, match='already'):
        panels.panel('dev')
    test = panels.panel('test')
    assert len(test) == 4 and int(test.labels.sum()) == 2
    assert work['attempted_direct_r7_blocks'] == 16
    with pytest.raises(ValueError):
        panels.panel('train')
    with pytest.raises(ValueError):
        panels.panel('source')


def test_gate_runs_eighteen_reference_blocks_and_six_continuation_blocks(
        bound: SimpleNamespace) -> None:
    meter = _meter()
    data.gate(meter)
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == 24
    assert counts['completed_real_blocks'] == 24
    assert counts['attempted_forward_rows'] == 0


def test_resume_chunks_states_beyond_the_continuation_vector_limit(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """RED: one 69,632-row call exceeds the 65,536-state continuation limit."""
    assert data._CHUNK_ROWS == 65_536
    calls: list[int] = []

    def resume(states: np.ndarray, key: tuple[int, int, int]) -> np.ndarray:
        assert key == _K01 and states.dtype == np.uint64 and states.ndim == 1
        if len(states) > 65_536:
            raise ValueError('too many states')
        calls.append(len(states))
        return _fake7_from3(states)

    monkeypatch.setattr(data, 'resume_r3_to_r7', resume)
    states = np.arange(70_000, dtype=np.uint64)
    meter, work = _meter(blocks=200_000), _ledger()
    result = data._resume(meter, work, states, _K01)
    assert calls == [65_536, 4_464]
    assert type(result) is np.ndarray and result.dtype == np.uint64
    assert result.ndim == 1 and result.shape == (70_000,)
    assert result.flags.c_contiguous
    assert not np.shares_memory(result, states)
    assert np.array_equal(result, _fake7_from3(states))
    assert work['attempted_resumed_r7_blocks'] == 70_000
    assert work['completed_resumed_r7_blocks'] == 70_000
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == 70_000
    assert counts['completed_real_blocks'] == 70_000


def test_resume_concatenates_small_chunks_in_exact_order(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A smaller fake chunk still asserts the real production chunk size."""
    assert data._CHUNK_ROWS == 65_536
    monkeypatch.setattr(data, '_CHUNK_ROWS', 2)
    calls: list[np.ndarray] = []

    def resume(states: np.ndarray, key: tuple[int, int, int]) -> np.ndarray:
        assert key == _K01 and states.dtype == np.uint64 and states.ndim == 1
        assert states.flags.c_contiguous
        calls.append(states.copy())
        return _fake7_from3(states)

    monkeypatch.setattr(data, 'resume_r3_to_r7', resume)
    states = np.array([11, 22, 33, 44, 55], dtype=np.uint64)
    meter, work = _meter(), _ledger()
    result = data._resume(meter, work, states, _K01)
    assert [len(call) for call in calls] == [2, 2, 1]
    assert np.array_equal(np.concatenate(calls), states)
    assert result.dtype == np.uint64 and result.shape == (5,)
    assert result.flags.c_contiguous
    assert not np.shares_memory(result, states)
    assert result.tolist() == _fake7_from3(states).tolist()
    assert work['attempted_resumed_r7_blocks'] == 5
    assert work['completed_resumed_r7_blocks'] == 5


def test_resume_reserves_and_completes_each_chunk(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A three-block budget stops the second two-block reservation."""
    assert data._CHUNK_ROWS == 65_536
    monkeypatch.setattr(data, '_CHUNK_ROWS', 2)
    monkeypatch.setattr(data, 'resume_r3_to_r7', _fake_resume)
    meter, work = _meter(blocks=3), _ledger()
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        data._resume(meter, work, np.arange(5, dtype=np.uint64), _K01)
    assert work['attempted_resumed_r7_blocks'] == 2
    assert work['completed_resumed_r7_blocks'] == 2


@pytest.mark.parametrize('bad', ('short', 'alias', 'matrix'))
def test_resume_rejects_a_bad_chunk_response(
        monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    assert data._CHUNK_ROWS == 65_536
    monkeypatch.setattr(data, '_CHUNK_ROWS', 2)

    def resume(states: np.ndarray, key: tuple[int, int, int]) -> np.ndarray:
        if bad == 'alias':
            return states
        if bad == 'short':
            return _fake7_from3(states)[:1]
        return _fake7_from3(states).reshape(-1, 1)

    monkeypatch.setattr(data, 'resume_r3_to_r7', resume)
    with pytest.raises(ValueError, match='resumed'):
        data._resume(_meter(), _ledger(), np.array([1, 2, 3], dtype=np.uint64), _K01)


def test_train_rejects_a_corrupt_continuation_on_a_correct_row(
        bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    target = _fake3(np.array([_POSITIVE[0][0]], dtype=np.uint64))[0]

    def corrupt(states: np.ndarray, key: tuple[int, int, int]) -> np.ndarray:
        result = _fake_resume(states, key)
        hits = states == target
        assert int(hits.sum()) == 1
        result[hits] ^= np.uint64(1)
        return result

    def student(*_: object, **__: object) -> object:
        raise AssertionError('features must not be created after a mismatch')

    monkeypatch.setattr(data, 'resume_r3_to_r7', corrupt)
    monkeypatch.setattr(data, '_student', student)
    panels = data.production(_meter(), _ledger())
    with pytest.raises(ValueError, match='continuation'):
        panels.train(_predict)
