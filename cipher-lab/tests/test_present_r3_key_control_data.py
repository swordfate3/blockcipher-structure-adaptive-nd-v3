"""Verify the fixed-panel adapter using a temporary archive and a fake oracle."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256, shake_256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier.data import Key, Words
from cipher_lab_plugins.direct_block.present_r3_key_control import config, data

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_KEYS = bytes(range(30))
_DOMAIN, _SEED = 'fixed-panel-fixture', 0x0102030405060708
_TRAIN_ROWS, _TEST_ROWS = 3, 2
_SEED_BYTES = shake_256(b'fixed-panel-fixture\x00\x08\x07\x06\x05\x04\x03\x02\x01').digest(
    8 * (_TRAIN_ROWS + _TEST_ROWS),
)


def _meter(cap: int = 10) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    return Meter(Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=cap, null_words=0,
                        rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=0),
                 clocks, lambda: 0)


def _blocks(meter: Meter) -> tuple[object, object]:
    counts = meter.snapshot()
    return counts['attempted_real_blocks'], counts['completed_real_blocks']


def _pin_panel(monkeypatch: pytest.MonkeyPatch, raw: bytes) -> None:
    train_end = 8 * _TRAIN_ROWS
    monkeypatch.setattr(config, 'PANEL_SHA256', sha256(raw).hexdigest())
    monkeypatch.setattr(config, 'TRAIN_PANEL_SHA256', sha256(raw[:train_end]).hexdigest())
    monkeypatch.setattr(config, 'TEST_PANEL_SHA256', sha256(raw[train_end:]).hexdigest())


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / 'synthetic-archive.bin'
    path.touch(mode=0o600, exist_ok=False)
    path.write_bytes(_KEYS)
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(path))
    monkeypatch.setattr(config, 'KEY_COUNT', 3)
    monkeypatch.setattr(config, 'KEY_BATCH_SHA256', sha256(_KEYS).hexdigest())
    monkeypatch.setattr(config, 'TRAIN_ROWS', _TRAIN_ROWS)
    monkeypatch.setattr(config, 'TEST_ROWS', _TEST_ROWS)
    monkeypatch.setattr(config, 'PANEL_DOMAIN', _DOMAIN)
    monkeypatch.setattr(config, 'PANEL_SEED', _SEED)
    _pin_panel(monkeypatch, _SEED_BYTES)

    def forbidden(*args: object) -> Words:
        pytest.fail('oracle called outside the synthetic label test')

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', forbidden)
    return path


def test_recipe_and_caps_match_frozen_json() -> None:
    root = Path(__file__).resolve().parents[1]
    recipe_file = root / 'configs/direct-block-present80-r3-key-control.json'
    assert json.loads(recipe_file.read_bytes()) == config.recipe()
    assert config.RUN_ID == 'innovation2-present80-r3-fixed-plaintext-key-control-20261201'
    assert config.SLOTS == ('k01-s71', 'k02-s71', 'k02-s73', 'k01-s73')
    assert tuple(config.ARMS) == config.SLOTS
    assert tuple(config.ARMS.values()) == (('K01', 71), ('K02', 71), ('K02', 73), ('K01', 73))
    assert config.counts() == dict(real_blocks=0, null_words=0, optimizer_updates=0, forward_rows=0)
    assert config.counts(4, kat=True, train_panels=2, test_panels=2, predictions=4) == config.CAPS
    assert config.CAPS == dict(real_blocks=1_179_664, null_words=0,
                               optimizer_updates=839_200, forward_rows=209_977_344)


def test_production_defers_labels_and_binds_both_keys_to_the_same_splits(
    archive: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    meter = _meter()
    calls: list[tuple[Key, list[int]]] = []
    k01, k02 = (0x06070809, 0x02030405, 0x0001), (0x10111213, 0x0c0d0e0f, 0x0a0b)

    def fake(supplied: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        assert not supplied.flags.writeable and rounds == (3,)
        assert key in (k01, k02)
        calls.append((key, supplied.tolist()))
        return np.full((len(supplied), 1), (1 << 63) if key == k01 else 1, dtype=np.uint64)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', fake)
    monkeypatch.setattr(data, '_LABEL_CHUNK_ROWS', 2)
    metadata, load, verify_key = data.production(meter)
    assert metadata['sha256'] == config.PANEL_SHA256
    assert metadata['train_sha256'] == config.TRAIN_PANEL_SHA256
    assert metadata['test_sha256'] == config.TEST_PANEL_SHA256
    assert metadata['train_rows'] == 3 and metadata['test_rows'] == 2 and metadata['unique'] is True
    assert verify_key('K01') is None and verify_key('K02') is None
    assert calls == [] and _blocks(meter) == (0, 0)

    train1, train2 = load('K01', 'train'), load('K02', 'train')
    points = [int.from_bytes(_SEED_BYTES[i:i + 8], 'little') for i in range(0, len(_SEED_BYTES), 8)]
    assert calls == [(k01, points[:2]), (k01, points[2:3]), (k02, points[:2]), (k02, points[2:3])]
    at = np.arange(3, dtype=np.intp)
    x1, y1 = train1.batch(at)
    x2, y2 = train2.batch(at)
    assert np.array_equal(x1, x2) and train1.digest() != train2.digest()
    assert ''.join(str(int(bit)) for bit in x1[0]) == f'{points[0]:064b}'
    assert np.all(y1[:, 0] == 1) and np.count_nonzero(y1) == 3
    assert np.all(y2[:, 63] == 1) and np.count_nonzero(y2) == 3
    with pytest.raises(ValueError, match='already requested'):
        load('K01', 'train')
    assert _blocks(meter) == (6, 6)

    assert len(load('K01', 'test')) == len(load('K02', 'test')) == 2
    assert calls[-2:] == [(k01, points[3:]), (k02, points[3:])]
    assert _blocks(meter) == (10, 10)
    assert archive.read_bytes() == _KEYS
    assert capsys.readouterr() == ('', '')


@pytest.mark.parametrize('fault', ['missing', 'digest', 'duplicate', 'reordered'])
def test_startup_requires_the_original_distinct_archive(
    archive: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    if fault == 'missing':
        archive.unlink()
    elif fault == 'digest':
        archive.write_bytes(b'\xff' + _KEYS[1:])
    elif fault == 'duplicate':
        raw = _KEYS[:10] * 3
        archive.write_bytes(raw)
        monkeypatch.setattr(config, 'KEY_BATCH_SHA256', sha256(raw).hexdigest())
    else:
        archive.write_bytes(_KEYS[10:] + _KEYS[:10])
    meter = _meter()
    with pytest.raises(ValueError, match='invalid key batch') as failure:
        data.production(meter)
    assert str(archive) not in str(failure.value) and _blocks(meter) == (0, 0)


def test_canonical_plaintext_panel_matches_all_frozen_pins() -> None:
    metadata, splits = data._plaintext(_meter())
    assert metadata == {
        'sha256': '4e85cebeda2463f84cd706e7b578ab97b0d28f1a8f22db965a09a02d449e46ad',
        'train_sha256': 'ed8c4808a05dcd933510cf41c2208a87aa28b0d5e8f92d0601f77a0f6db92446',
        'test_sha256': '08c3445fb6b322c431b3164bede68d5b046d2df57539476a40387b3c205c7b29',
        'train_rows': 524288, 'test_rows': 65536,
        'encoding': 'little-endian uint64', 'unique': True,
    }
    assert splits['train'].shape == (524288,) and splits['test'].shape == (65536,)
    assert not splits['train'].flags.writeable and not splits['test'].flags.writeable


@pytest.mark.parametrize('pin', ['PANEL_SHA256', 'TRAIN_PANEL_SHA256', 'TEST_PANEL_SHA256'])
def test_each_panel_pin_is_required(
    archive: Path, monkeypatch: pytest.MonkeyPatch, pin: str,
) -> None:
    monkeypatch.setattr(config, pin, '0' * 64)
    with pytest.raises(ValueError, match='plaintext panel digest'):
        data.production(_meter())


def test_duplicate_plaintext_across_splits_fails_even_with_matching_hashes(
    archive: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _SEED_BYTES[:32] + _SEED_BYTES[:8]
    _pin_panel(monkeypatch, raw)
    monkeypatch.setattr(data, 'shake_256', lambda seed: SimpleNamespace(digest=lambda length: raw))
    with pytest.raises(ValueError, match='distinct plaintext'):
        data.production(_meter())


def test_load_and_verify_each_reread_archive(archive: Path) -> None:
    meter = _meter()
    _, load, verify_key = data.production(meter)
    archive.write_bytes(_KEYS[10:] + _KEYS[:10])
    with pytest.raises(ValueError, match='invalid key batch'):
        verify_key('K02')
    with pytest.raises(ValueError, match='invalid key batch'):
        load('K01', 'train')
    assert _blocks(meter) == (0, 0)


def test_invalid_id_and_split_are_rejected_before_archive_access(archive: Path) -> None:
    meter = _meter()
    _, load, verify_key = data.production(meter)
    archive.unlink()
    with pytest.raises(ValueError, match='invalid key id'):
        verify_key('K03')
    with pytest.raises(ValueError, match='invalid key id'):
        load('k01', 'train')
    with pytest.raises(ValueError, match='invalid panel split'):
        load('K01', 'dev')
    assert _blocks(meter) == (0, 0)


def test_label_budget_is_checked_before_oracle_dispatch(archive: Path) -> None:
    meter = _meter(cap=2)
    _, load, _ = data.production(meter)
    with pytest.raises(Stopped):
        load('K01', 'train')
    assert _blocks(meter) == (0, 0)
