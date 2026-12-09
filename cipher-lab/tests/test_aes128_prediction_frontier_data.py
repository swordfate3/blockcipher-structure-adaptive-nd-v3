from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256, shake_256
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from plugin_isolation import forbidden

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_CONFIG = 'cipher_lab_plugins.direct_block.aes128_prediction_frontier.config'
_CIPHER = 'cipher_lab.ciphers.aes128'
_ROOT = Path(__file__).resolve().parents[1]
Bytes = NDArray[np.uint8]
Call = tuple[Bytes, bytes, tuple[int, ...]]
Encrypt = Callable[[Bytes, bytes, tuple[int, ...]], dict[int, Bytes]]


def test_frozen_stdlib_recipe() -> None:
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c',
         'import importlib, json, sys; cfg = importlib.import_module(sys.argv[1]); '
         'assert not any(name.startswith(("numpy", "torch", "cipher_lab.")) '
         'for name in sys.modules); print(json.dumps(cfg.recipe()))', _CONFIG],
        cwd=_ROOT, check=True, capture_output=True, text=True,
    )
    recipe = json.loads(result.stdout)
    path = _ROOT / 'configs/direct-block-aes128-prediction-frontier.json'
    assert recipe == json.loads(path.read_text(encoding='utf-8'))
    assert recipe['run_id'] == 'innovation2-aes128-prediction-frontier-20261209'
    assert recipe['method'] == 'direct-block-aes128-prediction-frontier-v1'
    assert recipe['source_pin_env'] == 'AES128_PREDICTION_FRONTIER_SOURCE_SHA256'
    assert recipe['rounds'] == [1, 2, 3, 4]
    assert recipe['keys'] == [1, 2]
    assert recipe['slots'] == [f'r{r}-k{k:02d}' for r in range(1, 5) for k in (1, 2)]
    assert recipe['split_rows'] == {'train': 131_072, 'dev': 8_192, 'test': 65_536}
    assert (recipe['split_seed'], recipe['domain']) == (
        20261209, 'cipher-lab/aes128-prediction-frontier/v1',
    )
    assert (recipe['epochs'], recipe['batch_size']) == (20, 256)
    assert (recipe['init_seed'], recipe['order_seed']) == (73, 20261201)
    assert recipe['work_caps'] == {
        'fits': 8, 'train_presentations': 20_971_520, 'dev_forward_rows': 65_536,
        'test_forward_rows': 524_288, 'label_blocks': 1_638_400,
    }
    assert recipe['count_caps'] == {
        'null_words': 0, 'optimizer_updates': 81_920, 'forward_rows': 21_561_344,
        'real_blocks': 1_638_400,
    }
    assert recipe['wall_seconds'] == 10_800
    assert (recipe['retry_count'], recipe['dev_selections']) == (0, 0)
    assert recipe['kat_blocks'] == 1
    assert recipe['checkpoint_bytes'] == 2**20
    assert recipe['key_policy'] == (
        'two distinct synthetic AES-128 keys in a private 32-byte keys.bin archive; '
        'AES128_KEY_ARCHIVE absolute path and AES128_KEY_ARCHIVE_SHA256 lowercase SHA-256 pin; '
        'label-only keys retained privately until later state-pair work ends; '
        'no key content in snapshots'
    )


def test_kat_allowance_is_separate_from_label_work() -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import config

    assert config.count_caps(kat_blocks=config.KAT_BLOCKS) == {
        **config.CAPS, 'real_blocks': 1_638_401,
    }
    assert config.CAPS['real_blocks'] == config.work_caps()['label_blocks'] == 1_638_400
    assert [config.CELLS[slot] for slot in config.SLOTS] == [
        (k, r) for r in (1, 2, 3, 4) for k in (1, 2)
    ]
    for invalid in (-1, True):
        with pytest.raises(ValueError, match='KAT'):
            config.count_caps(kat_blocks=invalid)


def _meter(real_blocks: int = 100) -> Meter:
    now = datetime(2030, 1, 1, tzinfo=UTC)
    policy = Policy(2, 60., 60., '2030-01-02T00:00:00Z', real_blocks, 0, 0, 0, 0, 0)
    return Meter(policy, Clocks(lambda: 0., lambda: 0., lambda: now), lambda: 0)


@pytest.fixture
def fake_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[bytes]:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import config

    monkeypatch.setattr(config, 'SPLIT_ROWS', {'train': 5, 'dev': 2, 'test': 3})
    monkeypatch.setattr(config, 'CHUNK_ROWS', 2)
    monkeypatch.setattr(config, 'SPLIT_SEED', 7)
    monkeypatch.setattr(config, 'DOMAIN', 'fixture/aes128-artificial-words')
    keys = [bytes([i]) * 16 for i in (11, 22)]
    raw = b''.join(keys)
    tmp_path.chmod(0o700)
    archive = tmp_path / 'keys.bin'
    archive.write_bytes(raw)
    archive.chmod(0o600)
    monkeypatch.setenv('AES128_KEY_ARCHIVE', str(archive))
    monkeypatch.setenv('AES128_KEY_ARCHIVE_SHA256', sha256(raw).hexdigest())
    # The isolation plugin keeps all real entropy unavailable.
    return keys


def _install_fake(monkeypatch: pytest.MonkeyPatch, encrypt: Encrypt) -> None:
    module = ModuleType(_CIPHER)
    setattr(module, 'encrypt_prefixes', encrypt)
    monkeypatch.setitem(sys.modules, _CIPHER, module)


def _fake_encryption(calls: list[Call]) -> Encrypt:
    def encrypt(points: Bytes, key: bytes, rounds: tuple[int, ...]) -> dict[int, Bytes]:
        assert type(points) is np.ndarray and points.dtype == np.uint8
        assert points.shape[1:] == (16,) and 0 < len(points) <= 2
        assert not points.flags.writeable
        assert len(rounds) == 1
        calls.append((points.copy(), key, rounds))
        return {rounds[0]: points ^ np.uint8(key[0] + rounds[0])}

    return encrypt


def test_key_audit_is_public_copy_and_reused_archive_keeps_keys_label_only(
    monkeypatch: pytest.MonkeyPatch, fake_keys: list[bytes],
) -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data

    calls: list[Call] = []
    _install_fake(monkeypatch, _fake_encryption(calls))
    digest = sha256(b''.join(fake_keys)).hexdigest()
    expected = {'key_ids': ['K01', 'K02'], 'key_batch_sha256': digest}
    panels = data.production(_meter())
    assert panels.key_audit == expected
    assert json.loads(json.dumps(panels.key_audit)) == expected
    audit = panels.key_audit
    key_ids = audit['key_ids']
    assert isinstance(key_ids, list)
    key_ids.append('mutated')
    audit['key_batch_sha256'] = 'mutated'
    assert panels.key_audit == expected
    assert not any(key.hex() in repr(panels) for key in fake_keys)
    assert not any(key.hex() in json.dumps(panels.key_audit) for key in fake_keys)
    assert vars(data).get('keys') is None
    second = data.production(_meter())
    # Reopening does not draw new keys, and does not depend on later env changes.
    monkeypatch.delenv('AES128_KEY_ARCHIVE')
    monkeypatch.delenv('AES128_KEY_ARCHIVE_SHA256')
    for owner in (panels, second):
        owner.panel(1, 1, 'dev')
        owner.panel(2, 1, 'dev')
        assert owner.key_audit == expected
    assert [key for _, key, _ in calls] == fake_keys * 2


@pytest.mark.parametrize('fault', ['path_missing', 'pin_missing', 'wrong_pin', 'uppercase',
                                   'relative', 'duplicate', 'unreadable'])
def test_production_requires_pinned_archive_before_sampling_or_cipher(
    monkeypatch: pytest.MonkeyPatch, fake_keys: list[bytes], fault: str,
) -> None:
    import os

    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data

    path = Path(os.environ['AES128_KEY_ARCHIVE'])
    if fault == 'path_missing':
        monkeypatch.delenv('AES128_KEY_ARCHIVE')
    elif fault == 'pin_missing':
        monkeypatch.delenv('AES128_KEY_ARCHIVE_SHA256')
    elif fault == 'wrong_pin':
        monkeypatch.setenv('AES128_KEY_ARCHIVE_SHA256', '0' * 64)
    elif fault == 'uppercase':
        pin = sha256(b''.join(fake_keys)).hexdigest().upper()
        monkeypatch.setenv('AES128_KEY_ARCHIVE_SHA256', pin)
    elif fault == 'relative':
        monkeypatch.setenv('AES128_KEY_ARCHIVE', 'keys.bin')
    elif fault == 'duplicate':
        raw = fake_keys[0] * 2
        path.write_bytes(raw)
        monkeypatch.setenv('AES128_KEY_ARCHIVE_SHA256', sha256(raw).hexdigest())
    else:
        path.unlink()
    monkeypatch.setattr(data, '_sample_plaintexts', forbidden)
    monkeypatch.setitem(sys.modules, _CIPHER, None)
    meter = _meter()
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        data.production(meter)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert meter.snapshot()['attempted_real_blocks'] == 0


def test_panel_batches_keep_msb0_order_and_isolate_mutable_callers() -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier.data import Panel

    words = np.zeros((2, 16), dtype=np.uint8)
    words[0, 0] = 0x81
    words[1, 15] = 0x40
    labels = np.zeros((2, 128), dtype=np.uint8)
    labels[0, 16] = labels[1, 17] = 1
    label_bits = labels.copy()
    digest = sha256(words.tobytes()).hexdigest()
    panel = Panel(words, labels)
    words[:] = 0
    labels[:] = 1

    x, y = panel.batch(np.array([1, 0, 1], dtype=np.intp))
    assert x.dtype == np.float32 and x.shape == (3, 128)
    assert [np.flatnonzero(row).tolist() for row in x] == [[121], [0, 7], [121]]
    np.testing.assert_array_equal(y, label_bits[[1, 0, 1]], strict=True)
    x[:] = 1
    y[:] = 0
    np.testing.assert_array_equal(panel.labels, label_bits, strict=True)
    np.testing.assert_array_equal(panel.positive_counts, label_bits.sum(axis=0, dtype=np.int64))
    assert not panel.labels.flags.writeable
    with pytest.raises(ValueError):
        panel.labels.setflags(write=True)
    assert len(panel) == 2
    assert panel.plaintext_sha256 == digest


def test_production_keeps_test_and_cipher_loading_lazy(
    monkeypatch: pytest.MonkeyPatch, fake_keys: list[bytes],
) -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data

    # Poison both the import target and sampling seam until a panel is requested.
    monkeypatch.setitem(sys.modules, _CIPHER, None)
    sample = data._sample_plaintexts
    splits: list[tuple[int, str]] = []

    def observed(key_slot: int, split: str, rows: int, seed: int, domain: str) -> Bytes:
        assert (seed, domain) == (7, 'fixture/aes128-artificial-words')
        splits.append((key_slot, split))
        return sample(key_slot, split, rows, seed, domain)

    monkeypatch.setattr(data, '_sample_plaintexts', forbidden)
    meter = _meter()
    panels = data.production(meter)
    assert meter.snapshot()['attempted_real_blocks'] == 0
    monkeypatch.setattr(data, '_sample_plaintexts', observed)
    calls: list[Call] = []
    _install_fake(monkeypatch, _fake_encryption(calls))

    train = panels.panel(1, 1, 'train')
    train_later = panels.panel(1, 4, 'train')
    dev = panels.panel(1, 1, 'dev')
    assert splits == [(1, 'train'), (1, 'dev')]
    assert [len(points) for points, *_ in calls] == [2, 2, 1, 2, 2, 1, 2]
    assert [key for _, key, _ in calls] == [fake_keys[0]] * 7
    assert [rounds for _, _, rounds in calls] == [(1,)] * 3 + [(4,)] * 3 + [(1,)]
    assert meter.snapshot()['completed_real_blocks'] == 12

    test = panels.panel(1, 1, 'test')
    assert splits[-1] == (1, 'test')
    assert meter.snapshot()['completed_real_blocks'] == 15
    assert train.plaintext_sha256 == train_later.plaintext_sha256
    for panel, split, rounds in ((train, 'train', 1), (train_later, 'train', 4),
                                 (dev, 'dev', 1), (test, 'test', 1)):
        message = f'fixture/aes128-artificial-words\0{7}\0k01\0{split}'.encode('ascii')
        raw = shake_256(message).digest(16 * len(panel))
        words = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 16)
        x, y = panel.batch(np.arange(len(panel), dtype=np.intp))
        np.testing.assert_array_equal(x, np.unpackbits(words, axis=1, bitorder='big'))
        np.testing.assert_array_equal(
            y, np.unpackbits(words ^ np.uint8(11 + rounds), axis=1, bitorder='big'), strict=True,
        )
        assert panel.plaintext_sha256 == sha256(raw).hexdigest()


def test_split_rows_disjoint_and_stable_across_access_order(
    monkeypatch: pytest.MonkeyPatch, fake_keys: list[bytes],
) -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data

    calls: list[Call] = []
    _install_fake(monkeypatch, _fake_encryption(calls))
    panels = data.production(_meter())
    seen: set[bytes] = set()
    digests: dict[tuple[int, str], str] = {}
    for key_slot in (1, 2):
        for split in ('train', 'dev', 'test'):
            start = len(calls)
            panel = panels.panel(key_slot, 2, split)
            digests[key_slot, split] = panel.plaintext_sha256
            words = [bytes(row) for chunk, _, _ in calls[start:] for row in chunk]
            assert len(set(words)) == len(panel) and seen.isdisjoint(words)
            assert all(key == fake_keys[key_slot - 1] for _, key, _ in calls[start:])
            seen.update(words)

    second_meter = _meter()
    second = data.production(second_meter)
    for key_split, digest in reversed(digests.items()):
        key_slot, split = key_split
        assert second.panel(key_slot, 4, split).plaintext_sha256 == digest
    with pytest.raises(ValueError, match='already requested'):
        second.panel(2, 4, 'test')
    assert second_meter.snapshot()['attempted_real_blocks'] == 20
    assert len(set(fake_keys)) == 2


@pytest.mark.parametrize('cross_split', [False, True])
def test_collision_fails_before_labeling(
    monkeypatch: pytest.MonkeyPatch, fake_keys: list[bytes], cross_split: bool,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data

    def sample(key_slot: int, split: str, rows: int, seed: int, domain: str) -> Bytes:
        result = np.zeros((rows, 16), dtype=np.uint8)
        if cross_split:
            result[:, 15] = np.arange(rows, dtype=np.uint8)
        return result

    monkeypatch.setattr(data, '_sample_plaintexts', sample)
    calls: list[Call] = []
    _install_fake(monkeypatch, _fake_encryption(calls))
    meter = _meter()
    panels = data.production(meter)
    if cross_split:
        panels.panel(1, 1, 'train')
    with pytest.raises(ValueError, match='plaintext collision'):
        panels.panel(1, 1, 'dev')
    assert meter.snapshot()['attempted_real_blocks'] == (5 if cross_split else 0)
    with pytest.raises(ValueError, match='earlier request'):
        panels.panel(1, 1, 'test')


@pytest.mark.parametrize('failure', ['raise', 'shape', 'round', 'alias'])
def test_failed_response_is_charged_and_cannot_retry(
    monkeypatch: pytest.MonkeyPatch, fake_keys: list[bytes], failure: str,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data

    meter = _meter()

    def encrypt(points: Bytes, key: bytes, rounds: tuple[int, ...]) -> dict[int, Bytes]:
        assert meter.snapshot()['attempted_real_blocks'] == len(points) == 2
        if failure == 'raise':
            raise RuntimeError('private fixture exception')
        if failure == 'shape':
            return {1: points[:, :15].copy()}
        if failure == 'round':
            return {2: points.copy()}
        return {1: points}

    _install_fake(monkeypatch, encrypt)
    panels = data.production(meter)
    with pytest.raises(
        Stopped, match='ORACLE_FAILED' if failure == 'raise' else 'ORACLE_RESPONSE',
    ) as error:
        panels.panel(1, 1, 'train')
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert meter.snapshot()['attempted_real_blocks'] == 2
    assert meter.snapshot()['completed_real_blocks'] == 0
    with pytest.raises(ValueError, match='already requested'):
        panels.panel(1, 1, 'train')


def test_invalid_coordinates_and_insufficient_reservation_never_encrypt(
    monkeypatch: pytest.MonkeyPatch, fake_keys: list[bytes],
) -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data

    meter = _meter(real_blocks=1)
    _install_fake(monkeypatch, forbidden)
    panels = data.production(meter)
    for key_slot, rounds, split in ((0, 1, 'train'), (True, 1, 'train'), (1, 10, 'dev'),
                                    (1, True, 'train'), (2, 4, 'TEST'), (1, 1, [])):
        with pytest.raises(ValueError, match='invalid panel'):
            panels.panel(key_slot, rounds, cast(str, split))
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        panels.panel(1, 1, 'train')
    assert meter.snapshot()['attempted_real_blocks'] == 0
