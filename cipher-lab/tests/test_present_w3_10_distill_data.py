"""Artificial checks for the distilled W(3,10) panels, sources and teacher targets."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import SimpleNamespace

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_key_control import config as r3_config
from cipher_lab_plugins.direct_block.present_r3_key_control import data as r3_data
from cipher_lab_plugins.direct_block.present_r3_predicted_window import config as old_b_config
from cipher_lab_plugins.direct_block.present_w3_10 import data as w3_data
from cipher_lab_plugins.direct_block.present_w3_10_distill import config, data, teacher
from cipher_lab_plugins.direct_block.present_w3_10_pair import config as previous_config
from cipher_lab_plugins.direct_block.present_w3_10_pair import data as previous
from cipher_lab_plugins.innovation1.prefix_bridge.config import DIFFERENCE

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / 'configs/direct-block-present-w3-10-distill.json'
_ARCHIVE = bytes(range(20))
_K01 = (0x06070809, 0x02030405, 0x0001)
_NEW_SIZES = {'train': 2, 'dev': 2, 'test': 2}
_NEW_SEED = 2026120811
_NEW_DOMAIN = 'cipher-lab/present80/w3-10-distill/v1'
_PREVIOUS_SEED = 2026120810
_PREVIOUS_DOMAIN = 'cipher-lab/present80/w3-10-pair/v1'
_OLD_B_SEED = 991
_OLD_B_SIZES = {'train': 2, 'dev': 2, 'test': 2}
_OLD_HISTORY = {
    'train': np.array([101, 102], dtype=np.uint64),
    'test': np.array([201, 202], dtype=np.uint64),
}
_OLD_B = {
    'train': np.array([[701, 702], [703, 704]], dtype=np.uint64),
    'dev': np.array([[711, 712], [713, 714]], dtype=np.uint64),
    'test': np.array([[721, 722], [723, 724]], dtype=np.uint64),
}
_PREVIOUS = {
    'train': np.array([[501, 502], [503, 504]], dtype=np.uint64),
    'dev': np.array([[511, 512], [513, 514]], dtype=np.uint64),
    'test': np.array([[521, 522], [523, 524]], dtype=np.uint64),
}
_NEW_POINTS = {
    'train': np.array([[900, 901], [902, 902 ^ DIFFERENCE]], dtype=np.uint64),
    'dev': np.array([[910, 910 ^ DIFFERENCE], [912, 913]], dtype=np.uint64),
    'test': np.array([[920, 921], [922, 922 ^ DIFFERENCE]], dtype=np.uint64),
}
# Every split starts with one endpoint already claimed by each earlier history.
_NEW_CANDIDATES = {
    'train': ((101, 930), (701, 931), (501, 932), (900, 901), (902, 902 ^ DIFFERENCE)),
    'dev': ((201, 940), (711, 941), (511, 942), (910, 910 ^ DIFFERENCE), (912, 913)),
    'test': ((101, 950), (721, 951), (521, 952), (920, 921), (922, 922 ^ DIFFERENCE)),
}


def _meter(*, blocks: int = 128, forwards: int = 0) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=blocks, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0,
                    forward_rows=forwards)
    return Meter(policy, clocks, lambda: 0)


def _bits(words: np.ndarray, width: int = 64) -> np.ndarray:
    mask = (1 << width) - 1
    return np.asarray([[int(bit) for bit in f'{int(word) & mask:0{width}b}']
                       for word in words], dtype=np.uint8)


def _packed(words: tuple[int, ...]) -> bytes:
    return pack(f'<{len(words)}Q', *words)


def _digest(points: np.ndarray) -> str:
    return sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()


def _fake_cipher(words: np.ndarray, depth: int) -> np.ndarray:
    assert depth == 10
    return (((words << np.uint64(7)) | (words >> np.uint64(57)))
            ^ np.uint64(0x0123456789ABCDEF))


def _pair_rows(points: np.ndarray, labels: np.ndarray | None = None) -> previous.PairRows:
    if labels is None:
        labels = ((points[:, :1] ^ points[:, 1:]) == DIFFERENCE).astype(np.uint8)
    cipher10 = np.concatenate((_bits(points[:, 0]), _bits(points[:, 1])), axis=1)
    return previous.PairRows(points, labels, cipher10)


class _Archive:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.valid = True

    def read(self, path: Path, pin: str, count: int) -> bytes:
        assert (path, pin, count) == (self.path, sha256(_ARCHIVE).hexdigest(), 2)
        if not self.valid:
            raise ValueError('invalid key batch')
        return _ARCHIVE


def _history(_: Meter) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    return ({'sha256': 'artificial-history', 'unique': True},
            {name: part.copy() for name, part in _OLD_HISTORY.items()})


def _install_new_streams(monkeypatch: pytest.MonkeyPatch,
                         calls: list[tuple[str, str, set[int]]]) -> None:
    def stream(split: str, purpose: str, seed: int, words: int, domain: str) -> bytes:
        assert domain == _NEW_DOMAIN and seed == _NEW_SEED
        values = _NEW_CANDIDATES[split][{'positive': 0, 'negative': 3, 'shuffle': 0}[purpose]]
        return _packed(values).ljust(8 * words, b'\0')

    def sample(split: str, seed: int, rows: int, seen: set[int], meter: Meter,
               domain: str) -> np.ndarray:
        calls.append((split, domain, set(seen)))
        if domain == _PREVIOUS_DOMAIN:
            assert seed == _PREVIOUS_SEED and rows == 2
            points = _PREVIOUS[split].copy()
            assert all(int(point) not in seen for point in points.reshape(-1))
            seen.update(int(point) for point in points.reshape(-1))
            return points
        assert domain == _NEW_DOMAIN and seed == _NEW_SEED and rows == 2
        accepted: list[tuple[int, int]] = []
        for left, right in _NEW_CANDIDATES[split]:
            if left in seen or right in seen or left == right:
                continue
            seen.update((left, right))
            accepted.append((left, right))
            if len(accepted) == rows:
                break
        points = np.asarray(accepted, dtype=np.uint64)
        np.testing.assert_array_equal(points, _NEW_POINTS[split])
        return points

    monkeypatch.setattr(previous, '_draw', stream)
    monkeypatch.setattr(previous, '_sample', sample)


@pytest.fixture
def bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    archive = _Archive(tmp_path / 'artificial-key-batch')
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(archive.path))
    monkeypatch.setattr(data, 'read_batch', archive.read)
    monkeypatch.setattr(r3_config, 'KEY_COUNT', 2)
    monkeypatch.setattr(r3_config, 'KEY_BATCH_SHA256', sha256(_ARCHIVE).hexdigest())
    monkeypatch.setattr(config, 'SPLIT_ROWS', _NEW_SIZES)
    monkeypatch.setattr(config, 'SPLIT_SEED', _NEW_SEED)
    monkeypatch.setattr(config, 'DOMAIN', _NEW_DOMAIN)
    monkeypatch.setattr(config, 'HISTORICAL_PANEL_SHA256',
                        {split: _digest(points) for split, points in _PREVIOUS.items()})
    monkeypatch.setattr(previous_config, 'SPLIT_ROWS', _NEW_SIZES)
    monkeypatch.setattr(previous_config, 'SPLIT_SEED', _PREVIOUS_SEED)
    monkeypatch.setattr(previous_config, 'DOMAIN', _PREVIOUS_DOMAIN)
    monkeypatch.setattr(old_b_config, 'SPLIT_ROWS', _OLD_B_SIZES)
    monkeypatch.setattr(old_b_config, 'SPLIT_SEED', _OLD_B_SEED)
    monkeypatch.setattr(r3_data, '_plaintext', _history)
    calls: list[tuple[str, str, set[int]]] = []

    def replay(meter: Meter, seen: set[int]) -> dict[str, np.ndarray]:
        parts = {split: points.copy() for split, points in _OLD_B.items()}
        seen.update(int(point) for points in parts.values()
                    for point in points.reshape(-1))
        return parts

    monkeypatch.setattr(previous, '_replay_historical', replay)
    _install_new_streams(monkeypatch, calls)
    return SimpleNamespace(archive=archive, sample_calls=calls)


def test_config_matches_the_confirmed_recipe_and_persisted_json() -> None:
    location = config.__file__
    assert location is not None
    path = Path(location)
    assert path.name == 'config.py' and path.parent.name == 'present_w3_10_distill'
    assert config.SLOTS == ('baseline', 'distilled')
    assert (config.WIDTH, config.WINDOW_BITS, config.INPUT_BITS) == (64, 16, 128)
    assert config.HIDDEN == 128 and type(config.PARAMETERS) is int
    assert config.PARAMETERS == 33_153
    assert (config.EPOCHS, config.BATCH_SIZE) == (20, 256)
    assert (config.INIT_SEED, config.ORDER_SEED) == (73, 20261201)
    assert config.SPLIT_ROWS == {'train': 32768, 'dev': 8192, 'test': 65536}
    assert config.SPLIT_SEED == 2026120811
    assert config.DOMAIN == 'cipher-lab/present80/w3-10-distill/v1'
    assert config.RUN_ID == 'innovation2-present-w3-10-distill-20261208'
    assert config.METHOD == 'direct-block-present80-w3-10-distill-v1'
    assert config.KAT_BLOCKS == 18
    assert config.SOURCE_PIN_ENV == 'PRESENT_W3_10_DISTILL_SOURCE_SHA256'
    assert config.work_caps() == {
        'fits': 2, 'train_presentations': 1310720, 'dev_forward_pairs': 16384,
        'test_forward_pairs': 131072, 'frozen_predictor_endpoints': 65536,
        'frozen_score_pairs': 32768, 'label_blocks': 213010,
    }
    assert config.CAPS == config.count_caps()
    assert dict(config.CAPS) == {
        'real_blocks': 213010, 'null_words': 0,
        'optimizer_updates': 5120, 'forward_rows': 1556480,
    }
    assert config.source_binding() == previous_config.source_binding()
    binding = config.source_binding()
    predictor_source = binding['predictor']
    score3_source = binding['score3']
    assert isinstance(predictor_source, dict) and isinstance(score3_source, dict)
    assert predictor_source['path_env'] == 'PRESENT_R45_R3_CHECKPOINT'
    assert score3_source['path_env'] == 'PRESENT_W3_10_PAIR_SCORE3_CHECKPOINT'
    assert config.TEACHER_LOADER.endswith('present_w3_10_pair.runtime.load_sources')
    recipe = config.recipe()
    assert recipe['slots'] == ['baseline', 'distilled']
    assert recipe['parameters'] == 33153
    assert recipe['architecture'] == [128, 128, 128, 1]
    assert recipe['split_seed'] == 2026120811
    assert recipe['domain'] == config.DOMAIN
    assert recipe['historical_panel_sha256'] == config.HISTORICAL_PANEL_SHA256
    assert recipe['work_caps'] == config.work_caps()
    assert recipe['count_caps'] == dict(config.CAPS)
    assert recipe['source_binding'] == config.source_binding()
    assert json.loads(_CONFIG.read_text(encoding='ascii')) == recipe


def test_reference_names_only_the_two_test_arms_without_a_teacher_forward() -> None:
    assert config.recipe()['reference'] == (
        'only the two aligned TEST arms are scored; the frozen teacher targets TRAIN only '
        'and has no TEST forward')


def test_panels_replay_previous_129_wide_panel_and_exclude_all_history(
        bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    meter = _meter(blocks=64)
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def oracle(points: np.ndarray, key: tuple[int, int, int],
               rounds: tuple[int, ...]) -> np.ndarray:
        assert key == _K01 and rounds == (10,)
        assert points.dtype == np.uint64 and not points.flags.writeable
        calls.append((tuple(map(int, points)), rounds))
        return _fake_cipher(points, 10).reshape(-1, 1)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    monkeypatch.setattr(data, '_LABEL_CHUNK_ROWS', 1)
    panels = data.production(meter)
    assert calls == []
    assert panels.audit['split_rows'] == _NEW_SIZES
    assert panels.audit['split_seed'] == _NEW_SEED
    assert panels.audit['split_domain'] == _NEW_DOMAIN
    assert panels.audit['cipher_bits'] == 128
    assert panels.audit['historical_split_endpoints_sha256'] == {
        split: _digest(points) for split, points in _PREVIOUS.items()}
    assert panels.audit['previous_pair_split_endpoints_sha256'] == {
        split: _digest(points) for split, points in _PREVIOUS.items()}
    assert panels.audit['old_b_split_endpoints_sha256'] == {
        split: _digest(points) for split, points in _OLD_B.items()}
    assert [call[0] for call in bound.sample_calls] == [
        'train', 'dev', 'test', 'train', 'dev', 'test']
    assert [call[1] for call in bound.sample_calls] == [_PREVIOUS_DOMAIN] * 3 + [_NEW_DOMAIN] * 3
    history = {int(point) for part in _OLD_HISTORY.values() for point in part}
    old_b_endpoints = {int(point) for points in _OLD_B.values()
                       for point in points.reshape(-1)}
    previous_endpoints = {int(point) for points in _PREVIOUS.values()
                          for point in points.reshape(-1)}
    assert bound.sample_calls[0][2] == history | old_b_endpoints
    assert bound.sample_calls[1][2] == history | old_b_endpoints | {
        int(point) for point in _PREVIOUS['train'].reshape(-1)}
    assert bound.sample_calls[2][2] == history | old_b_endpoints | {
        int(point) for split in ('train', 'dev')
        for point in _PREVIOUS[split].reshape(-1)}
    assert bound.sample_calls[3][2] == history | old_b_endpoints | previous_endpoints
    new_train = {int(point) for point in _NEW_POINTS['train'].reshape(-1)}
    new_dev = {int(point) for point in _NEW_POINTS['dev'].reshape(-1)}
    assert bound.sample_calls[4][2] == bound.sample_calls[3][2] | new_train
    assert bound.sample_calls[5][2] == bound.sample_calls[4][2] | new_dev
    with pytest.raises(ValueError, match='split'):
        panels.panel('unknown')

    excluded = history | old_b_endpoints | previous_endpoints
    for split in ('train', 'dev', 'test'):
        start = len(calls)
        pairs = panels.panel(split)
        points = _NEW_POINTS[split]
        np.testing.assert_array_equal(pairs.points, points)
        flattened = [int(point) for point in points.reshape(-1)]
        assert excluded.isdisjoint(flattened) and len(set(flattened)) == len(flattened)
        assert [point for chunk, _ in calls[start:] for point in chunk] == flattened
        assert all(rounds == (10,) for _, rounds in calls[start:])
        np.testing.assert_array_equal(
            pairs.labels, ((points[:, :1] ^ points[:, 1:]) == DIFFERENCE).astype(np.uint8))
        np.testing.assert_array_equal(
            pairs.cipher10,
            np.concatenate((_bits(_fake_cipher(points[:, 0], 10)),
                            _bits(_fake_cipher(points[:, 1], 10))), axis=1))
        assert pairs.endpoints_sha256 == _digest(points)
        audit_digests = panels.audit['split_endpoints_sha256']
        assert isinstance(audit_digests, dict)
        assert audit_digests[split] == pairs.endpoints_sha256
        with pytest.raises(ValueError, match='already requested'):
            panels.panel(split)

    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 12
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 0


@pytest.mark.parametrize('fault', ['zero-dev', 'swap-train-dev'])
def test_previous_129_panel_digest_mismatch_fails_before_new_sampling(
        fault: str, bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = dict(config.HISTORICAL_PANEL_SHA256)
    if fault == 'zero-dev':
        wrong['dev'] = '0' * 64
    else:
        wrong['train'], wrong['dev'] = wrong['dev'], wrong['train']
    monkeypatch.setattr(config, 'HISTORICAL_PANEL_SHA256', wrong)

    def old_only(split: str, seed: int, rows: int, seen: set[int], meter: Meter,
                 domain: str) -> np.ndarray:
        assert domain == _PREVIOUS_DOMAIN
        points = _PREVIOUS[split].copy()
        seen.update(int(point) for point in points.reshape(-1))
        return points

    def forbidden(*args: object) -> bytes:
        pytest.fail('new sampler must not run after a previous-panel mismatch')

    monkeypatch.setattr(previous, '_sample', old_only)
    monkeypatch.setattr(previous, '_draw', forbidden)
    with pytest.raises(ValueError, match='previous pair split digest mismatch'):
        data.production(_meter())


def test_new_split_overlapping_previous_endpoints_fails_closed(
        bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    colliding = {split: points.copy() for split, points in _NEW_POINTS.items()}
    colliding['dev'] = _PREVIOUS['dev'].copy()

    def sample(split: str, seed: int, rows: int, seen: set[int], meter: Meter,
               domain: str) -> np.ndarray:
        if domain == _PREVIOUS_DOMAIN:
            points = _PREVIOUS[split].copy()
            seen.update(int(point) for point in points.reshape(-1))
            return points
        assert domain == _NEW_DOMAIN
        return colliding[split].copy()

    monkeypatch.setattr(previous, '_sample', sample)
    with pytest.raises(ValueError, match='new split endpoints overlap'):
        data.production(_meter())


def test_rejected_panel_is_consumed_and_archive_is_rechecked(
        bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    meter = _meter()
    panels = data.production(meter)
    bound.archive.valid = False
    with pytest.raises(ValueError, match='invalid key batch'):
        panels.panel('test')
    bound.archive.valid = True
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('test')
    assert meter.snapshot()['attempted_real_blocks'] == 0


def test_second_cipher_chunk_failure_charges_only_its_attempt_and_consumes_panel(
        bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    meter = _meter()
    panels = data.production(meter)
    monkeypatch.setattr(data, '_LABEL_CHUNK_ROWS', 1)
    calls: list[tuple[int, ...]] = []

    def fail_second(points: np.ndarray, key: tuple[int, int, int],
                    rounds: tuple[int, ...]) -> np.ndarray:
        assert key == _K01 and rounds == (10,)
        calls.append(tuple(map(int, points)))
        if len(calls) == 2:
            raise ValueError('artificial second ciphertext chunk failure')
        return _fake_cipher(points, 10).reshape(-1, 1)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', fail_second)
    with pytest.raises(ValueError, match='artificial second ciphertext chunk failure'):
        panels.panel('train')
    assert len(calls) == 2
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == 2
    assert counts['completed_real_blocks'] == 1
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('train')
    assert len(calls) == 2


def test_student_panel_exposes_only_immutable_128_bit_ciphertext_and_hard_labels() -> None:
    points = np.array([[0xA000000000000001, 0x3000000000000002],
                       [0x5000000000000003, 0x7000000000000004],
                       [0xF000000000000005, 0xB000000000000006]], dtype=np.uint64)
    labels = np.array([[1], [0], [1]], dtype=np.uint8)
    left = np.array([0x0123456789ABCDEF, 0xFEDCBA9876543210, 0xAAAAAAAAAAAAAAAA],
                    dtype=np.uint64)
    right = np.array([0x0F1E2D3C4B5A6978, 0x8877665544332211, 0x13579BDF2468ACE0],
                     dtype=np.uint64)
    cipher10 = np.concatenate((_bits(left), _bits(right)), axis=1)
    pairs = previous.PairRows(points, labels, cipher10)
    panel = data.student_panel(pairs)
    assert len(panel) == 3
    assert panel.features.dtype == np.float32 and panel.features.shape == (3, 128)
    assert panel.features.flags.writeable is False
    assert panel.labels.dtype == np.uint8 and panel.labels.shape == (3, 1)
    assert panel.labels.flags.writeable is False
    np.testing.assert_array_equal(panel.features, cipher10.astype(np.float32))
    np.testing.assert_array_equal(panel.labels, labels)
    assert not np.shares_memory(panel.features, cipher10)
    assert panel.features.shape[1] == config.INPUT_BITS
    indices = np.array([2, 0, 2], dtype=np.intp)
    features, hard = panel.batch(indices)
    np.testing.assert_array_equal(features, panel.features[indices])
    np.testing.assert_array_equal(hard, labels[indices])
    features[:] = 0
    hard[:] = 0
    np.testing.assert_array_equal(panel.features, cipher10.astype(np.float32))
    np.testing.assert_array_equal(panel.labels, labels)
    for bad in (np.zeros((3, 129), dtype=np.float32),
                np.full((3, 128), np.inf, dtype=np.float32),
                np.full((3, 128), .5, dtype=np.float32)):
        with pytest.raises(ValueError):
            data.StudentPanel(bad, labels)
    with pytest.raises(ValueError):
        data.StudentPanel(cipher10.astype(np.float32), np.array([[2], [0], [1]], np.uint8))
    with pytest.raises(ValueError, match='PairRows'):
        data.student_panel(points)  # type: ignore[arg-type]


def test_teacher_targets_bind_left_then_right_rows_and_apply_equal_weight() -> None:
    points = np.array([[0x8000000000000000, 0x7FFFFFFFFFFFFFFF],
                       [0x0000000000000001, 0xFFFFFFFFFFFFFFFF],
                       [0xAAAAAAAAAAAAAAAA, 0x5555555555555555]], dtype=np.uint64)
    labels = np.array([[1], [0], [1]], dtype=np.uint8)
    pairs = _pair_rows(points, labels)
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(config, 'BATCH_SIZE', 2)
        meter = _meter(forwards=9)
        predicted: list[np.ndarray] = []
        scored: list[np.ndarray] = []

        def predict(inputs: np.ndarray) -> np.ndarray:
            assert inputs.dtype == np.float32 and inputs.shape[1] == 64
            assert 0 < len(inputs) <= 2 and np.all((inputs == 0) | (inputs == 1))
            predicted.append(inputs.copy())
            return (inputs * np.float32(2) - np.float32(1)).astype(np.float32)

        def score3(inputs: np.ndarray) -> np.ndarray:
            assert inputs.dtype == np.float32 and inputs.shape[1] == 32
            assert 0 < len(inputs) <= 2 and np.all((inputs == 0) | (inputs == 1))
            start = sum(len(part) for part in scored)
            scored.append(inputs.copy())
            values = np.array([1000., -1000., 0.], dtype=np.float32)
            return values[start:start + len(inputs)].reshape(-1, 1)

        prepared = teacher.prepare_train(pairs, predict, score3, meter)
    finally:
        monkeypatch.undo()
    expected_windows = np.concatenate(
        (_bits(points[:, 0] >> np.uint64(48), 16),
         _bits(points[:, 1] >> np.uint64(48), 16)), axis=1)
    np.testing.assert_array_equal(
        np.concatenate(predicted),
        np.concatenate((_bits(points[:, 0]), _bits(points[:, 1])), axis=0).astype(np.float32))
    np.testing.assert_array_equal(np.concatenate(scored), expected_windows.astype(np.float32))
    expected = np.array([[1.], [0.], [.75]], dtype=np.float32)
    assert prepared.endpoints_sha256 == pairs.endpoints_sha256 == _digest(points)
    assert prepared.targets.dtype == np.float32 and prepared.targets.shape == (3, 1)
    assert prepared.targets.flags.writeable is False
    assert np.isfinite(prepared.targets).all()
    assert np.all((prepared.targets >= 0) & (prepared.targets <= 1))
    np.testing.assert_allclose(prepared.targets, expected, rtol=0, atol=1e-7)
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 9


def test_teacher_targets_stay_stable_for_extreme_finite_scores() -> None:
    points = np.array([[0x8000000000000001, 0x7FFFFFFFFFFFFFFE],
                       [0x0000000000000002, 0xFFFFFFFFFFFFFFFD],
                       [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
                       [0x0123456789ABCDEF, 0xFEDCBA9876543210]], dtype=np.uint64)
    labels = np.array([[1], [0], [1], [0]], dtype=np.uint8)
    pairs = _pair_rows(points, labels)
    meter = _meter(forwards=12)
    scores = np.array([1e30, -1e30, 0., 25.], dtype=np.float32).reshape(-1, 1)
    prepared = teacher.prepare_train(
        pairs, lambda inputs: np.zeros((len(inputs), 64), dtype=np.float32),
        lambda inputs: scores, meter)
    expected = np.array([[1.], [0.], [.75], [.5]], dtype=np.float32)
    np.testing.assert_allclose(prepared.targets, expected, rtol=0, atol=1e-7)
    assert prepared.targets.flags.writeable is False


def test_teacher_targets_keep_moderate_positive_and_negative_logits() -> None:
    points = np.array([[0x8000000000000001, 0x7FFFFFFFFFFFFFFE],
                       [0x0000000000000002, 0xFFFFFFFFFFFFFFFD],
                       [0xAAAAAAAAAAAAAAAA, 0x5555555555555555],
                       [0x0123456789ABCDEF, 0xFEDCBA9876543210]], dtype=np.uint64)
    labels = np.array([[1], [0], [1], [0]], dtype=np.uint8)
    pairs = _pair_rows(points, labels)
    meter = _meter(forwards=12)
    scores = np.array([2., -2., .5, -.5], dtype=np.float32).reshape(-1, 1)
    prepared = teacher.prepare_train(
        pairs, lambda inputs: np.zeros((len(inputs), 64), dtype=np.float32),
        lambda inputs: scores, meter)
    probabilities = (1 / (1 + np.exp(-scores))).astype(np.float32)
    expected = (np.float32(.5) * labels.astype(np.float32)
                + np.float32(.5) * probabilities)
    assert np.all((probabilities > 0) & (probabilities < 1))
    np.testing.assert_allclose(prepared.targets, expected, rtol=0, atol=1e-7)
    assert np.all((prepared.targets > 0) & (prepared.targets < 1))
    assert prepared.targets.flags.writeable is False
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 12


@pytest.mark.parametrize('fault', ['dtype', 'shape', 'nonfinite'])
def test_bad_endpoint_predictions_charge_only_the_attempt(fault: str) -> None:
    pairs = _pair_rows(np.array([[1, 2]], dtype=np.uint64), np.ones((1, 1), dtype=np.uint8))
    meter = _meter(forwards=3)

    def predict(inputs: np.ndarray) -> np.ndarray:
        if fault == 'dtype':
            return inputs.astype(np.float64)
        if fault == 'shape':
            return inputs[:, :16]
        inputs[:, 63] = np.nan
        return inputs

    with pytest.raises(ValueError, match='endpoint predictor logits'):
        teacher.prepare_train(pairs, predict, lambda values: values[:, :1], meter)
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == 1
    assert counts['completed_forward_rows'] == 0


@pytest.mark.parametrize('fault', ['dtype', 'shape', 'nonfinite'])
def test_bad_teacher_scores_leave_only_the_score_attempt_incomplete(fault: str) -> None:
    pairs = _pair_rows(np.array([[1, 2]], dtype=np.uint64), np.ones((1, 1), dtype=np.uint8))
    meter = _meter(forwards=3)

    def predict(inputs: np.ndarray) -> np.ndarray:
        return np.zeros((len(inputs), 64), dtype=np.float32)

    def score3(values: np.ndarray) -> np.ndarray:
        if fault == 'dtype':
            return values[:, :1].astype(np.float64)
        if fault == 'shape':
            return values[:, :2]
        return np.full((len(values), 1), np.nan, dtype=np.float32)

    with pytest.raises(ValueError, match='score3 logits'):
        teacher.prepare_train(pairs, predict, score3, meter)
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == 3
    assert counts['completed_forward_rows'] == 2


def test_teacher_rejects_non_pair_rows_and_invalid_target_storage() -> None:
    with pytest.raises(ValueError, match='PairRows'):
        teacher.prepare_train(np.array([[1, 2]], dtype=np.uint64),  # type: ignore[arg-type]
                              lambda values: values, lambda values: values[:, :1],
                              _meter())
    digest = 'a' * 64
    bad_targets = (
        np.zeros((2, 2), dtype=np.float32),
        np.zeros((2, 1), dtype=np.float64),
        np.full((2, 1), np.inf, dtype=np.float32),
        np.full((2, 1), -0.1, dtype=np.float32),
        np.full((2, 1), 1.1, dtype=np.float32),
    )
    for targets in bad_targets:
        with pytest.raises(ValueError):
            teacher.TrainTargets(targets, digest)  # type: ignore[arg-type]
    prepared = teacher.TrainTargets(np.array([[0.], [1.]], dtype=np.float32), digest)
    assert prepared.endpoints_sha256 == digest
    assert prepared.targets.flags.writeable is False
    with pytest.raises(ValueError):
        teacher.TrainTargets(np.zeros((2, 1), dtype=np.float32), 'bad')


def test_public_gate_delegates_to_the_existing_eighteen_block_gate(
        monkeypatch: pytest.MonkeyPatch) -> None:
    meter = _meter(blocks=18)
    calls: list[Meter] = []

    def gate(ledger: Meter) -> None:
        ledger.reserve('real_blocks', 18)
        calls.append(ledger)
        ledger.complete('real_blocks', 18)

    monkeypatch.setattr(w3_data, 'gate', gate)
    data.gate(meter)
    assert calls == [meter]
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 18
