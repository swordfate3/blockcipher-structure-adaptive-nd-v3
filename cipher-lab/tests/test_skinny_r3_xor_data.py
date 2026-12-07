"""Matched-panel tests exercising the shared owner with artificial providers."""
from __future__ import annotations

import importlib
import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack
from typing import Any

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.routed64_frontier import config as legacy

from cipher_lab.ciphers import skinny
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_NAMESPACE = 'cipher_lab_plugins.direct_block.skinny_r3_xor'
_SLOTS = ('skinny-r3-k01', 'skinny-r3-k02')
_TRAIN, _TEST = (1, 4, 9), (2, 8)


def _meter() -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=11, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=0)
    return Meter(policy, clocks, lambda: 0)


def _counts(meter: Meter, blocks: int) -> None:
    counts = meter.snapshot()
    for stage in ('attempted', 'completed'):
        assert counts[f'{stage}_real_blocks'] == blocks
        assert counts[f'{stage}_forward_rows'] == counts[f'{stage}_optimizer_updates'] == 0


def _label_sha(points: tuple[int, ...], index: int) -> str:
    labels = bytes(int(bit) for point in points for bit in f'{point + 16 * index:064b}')
    return sha256(labels).hexdigest()


@pytest.fixture
def data_owner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Any, Meter]:
    from cipher_lab_plugins.direct_block.present_r45_transfer import data as shared

    raw = bytes(range(80))
    path = tmp_path / 'keys.bin'
    tmp_path.chmod(0o700)
    path.write_bytes(raw)
    path.chmod(0o600)
    archive_sha = sha256(raw).hexdigest()
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE', str(path))
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE_SHA256', archive_sha)
    monkeypatch.setattr(legacy, 'KEY_ARCHIVE_SHA256', archive_sha)
    for split, points in (('TRAIN', _TRAIN), ('TEST', _TEST)):
        monkeypatch.setattr(legacy, f'{split}_ROWS', len(points))
        monkeypatch.setattr(legacy, f'{split}_PLAINTEXT_SHA256',
                            sha256(pack(f'<{len(points)}Q', *points)).hexdigest())

    def sample(meter: Meter, *, exclude: tuple[np.ndarray, ...], domain: str, seed: int,
               rows: int) -> np.ndarray:
        return np.asarray(_TEST if exclude else _TRAIN, dtype=np.uint64)

    def oracle(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> tuple[int, ...]:
        assert rounds == 3
        index = ((0x24252627, 0x20212223), (0x2C2D2E2F, 0x28292A2B)).index(key) + 1
        return tuple(point + 16 * index for point in points)

    monkeypatch.setattr(shared, '_sample_test', sample)
    monkeypatch.setattr(skinny, 'encrypt_many', oracle)
    data = importlib.import_module(f'{_NAMESPACE}.data')
    monkeypatch.setattr(data, '_KEY_SHA256', {
        _SLOTS[0]: sha256(raw[32:40]).hexdigest(), _SLOTS[1]: sha256(raw[40:48]).hexdigest(),
    })
    monkeypatch.setattr(data, '_LABEL_SHA256', {
        (slot, split): _label_sha(points, index)
        for index, slot in enumerate(_SLOTS, 1)
        for split, points in (('train', _TRAIN), ('test', _TEST))
    })
    return data, _meter()


def test_independent_recipe_and_work_caps() -> None:
    config = importlib.import_module(f'{_NAMESPACE}.config')
    configured = Path(__file__).resolve().parents[1] / 'configs' / (
        'direct-block-skinny-r3-fixed-xor.json'
    )
    recipe = config.recipe()
    assert json.loads(configured.read_text(encoding='utf-8')) == recipe
    assert recipe['slots'] == list(_SLOTS)
    assert (recipe['wall_seconds'], recipe['tail_batch_rows']) == (14_400, 38)
    assert recipe['train_presentations_cap'] == 104_857_600
    assert recipe['test_forward_rows_cap'] == 131_072
    assert recipe['dev_selections'] == recipe['retry_count'] == 0
    assert config.steps_per_epoch() == 2098
    assert dict(config.CAPS) == {'real_blocks': 1_179_649, 'null_words': 0,
                                 'optimizer_updates': 419_600, 'forward_rows': 104_988_672}


def test_only_matched_slots_can_return_immutable_single_use_panels(
    data_owner: tuple[Any, Meter],
) -> None:
    data, meter = data_owner
    owner = data.production(meter)
    assert owner.audit['key_sha256'] == {'skinny': {
        f'k{index:02d}': data._KEY_SHA256[slot] for index, slot in enumerate(_SLOTS, 1)
    }}
    with pytest.raises(ValueError, match='invalid label panel'):
        owner.panel('simon-r3-k01', 'train')
    with pytest.raises(ValueError, match='requires completed TRAIN'):
        owner.panel(_SLOTS[0], 'test')
    _counts(meter, 0)
    for index, slot in enumerate(_SLOTS, 1):
        for split, points in (('train', _TRAIN), ('test', _TEST)):
            panel = owner.panel(slot, split)
            assert panel.label_sha256 == _label_sha(points, index)
            assert not panel.labels.flags.writeable
            with pytest.raises(ValueError, match='already requested'):
                owner.panel(slot, split)
    _counts(meter, 10)


@pytest.mark.parametrize('identity', ['archive', 'train plaintext', 'test plaintext', 'key'])
def test_bad_admission_identity_rejects_before_label_generation(
    data_owner: tuple[Any, Meter], monkeypatch: pytest.MonkeyPatch, identity: str,
) -> None:
    data, meter = data_owner
    if identity == 'archive':
        monkeypatch.setenv('ROUTED64_KEY_ARCHIVE_SHA256', '0' * 64)
        message = 'invalid key archive'
    elif identity == 'key':
        monkeypatch.setitem(data._KEY_SHA256, _SLOTS[1], '0' * 64)
        message = 'key SHA-256 mismatch'
    else:
        split = identity.split()[0].upper()
        monkeypatch.setattr(legacy, f'{split}_PLAINTEXT_SHA256', '0' * 64)
        message = f'{split} plaintext SHA-256 mismatch'
    with pytest.raises(ValueError, match=message):
        data.production(meter)
    _counts(meter, 0)


@pytest.mark.parametrize('slot', _SLOTS)
@pytest.mark.parametrize('split', ['train', 'test'])
def test_label_identity_mismatch_burns_the_panel_and_does_not_return_it(
    data_owner: tuple[Any, Meter], monkeypatch: pytest.MonkeyPatch, slot: str, split: str,
) -> None:
    data, meter = data_owner
    monkeypatch.setitem(data._LABEL_SHA256, (slot, split), '0' * 64)
    owner = data.production(meter)
    if split == 'test':
        owner.panel(slot, 'train')
    with pytest.raises(ValueError, match=f'{split.upper()} label SHA-256 mismatch'):
        owner.panel(slot, split)
    with pytest.raises(ValueError, match='already requested'):
        owner.panel(slot, split)
    if split == 'train':
        with pytest.raises(ValueError, match='requires completed TRAIN'):
            owner.panel(slot, 'test')
    _counts(meter, 3 if split == 'train' else 5)


def test_gate_meters_only_one_public_skinny_block(monkeypatch: pytest.MonkeyPatch) -> None:
    data = importlib.import_module(f'{_NAMESPACE}.data')
    meter = _meter()

    def public_stub(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> tuple[int, ...]:
        assert (points, key, rounds) == ((0x06034F957724D19D,), (0xFC681238, 0xF5269826), 32)
        return (0xBB39DFB2429B8AC7,)

    monkeypatch.setattr(skinny, 'encrypt_many', public_stub)
    data.gate(meter)
    _counts(meter, 1)
