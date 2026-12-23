"""Stage B2 SKINNY R8 peel-pair: default tests are artificial; ``--science`` spends real KAT.

Every default case binds explicit artificial archives, predictors, cipher seams and
engines; the real ``cipher_lab.ciphers.skinny`` / ``prefix64`` / ``suffix64`` entry points
are guarded and never called. The single ``@pytest.mark.science`` case runs the real
public KAT, the real ``WordResNet(2)`` and the real frozen ``InverseSkinnyLSTM`` on
synthetic keys only.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block import skinny_r8_inv_pred
from cipher_lab_plugins.direct_block.fit import Labels
from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import model as inverse_model
from cipher_lab_plugins.direct_block.skinny_r8_peel_pair import (
    cli,
    config,
    data,
    report,
    runtime,
    score,
    training,
)
from cipher_lab_plugins.direct_block.skinny_r8_peel_pair import data as base
from plugin_isolation import forbidden

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.ciphers import prefix64, skinny, suffix64
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_ROOT = Path(config.__file__).resolve().parents[4]
_CONFIG = 'configs/direct-block-skinny-r8-peel-pair.json'
_PACKAGE = f'plugins/{cli.__package__.replace(".", "/")}'
_SOURCE = {f'{_PACKAGE}/report.py': 'a' * 64}
_PUB_KEY = bytes.fromhex('f5269826fc681238')
_PUB_POINT = 0x06034F957724D19D
_PUB_ANSWER = 0xBB39DFB2429B8AC7
_PUB_WORDS = (0xFC681238, 0xF5269826)
NOW = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
ROWS = {'train': 10, 'dev': 6, 'test': 8}
_ARCHIVE = bytes(range(80))
# Keep a reference to the real keyless unmix for algebraic vector unit tests; default
# panel/KAT integration tests bind a pure toy non-SKINNY bijection (no S-box, ShiftRows,
# MixColumns, or round constants) to satisfy strict H3 cipher isolation.
_REAL_PUBLIC_UNMIX = data.public_unmix
_TOY_LOW_MASK = np.uint64(0x55AA55AA)


def _artificial_unmix(words: base.Words) -> base.Words:
    """Toy keyless low-32-bit inverse paired with ``artificial_crypt(..., 7, 8)``."""
    return np.ascontiguousarray(words ^ _TOY_LOW_MASK)


def mapping(value: object) -> dict[str, object]:
    return cast(dict[str, object], value)


def archive_sha() -> str:
    return sha256(_ARCHIVE).hexdigest()


def clocks(now: datetime = NOW) -> Clocks:
    return Clocks(lambda: 0., lambda: 0., lambda: now)


def meter(cap: int | None = None, now: datetime = NOW) -> Meter:
    caps = config.count_caps() if cap is None else {
        'real_blocks': cap, 'null_words': 0, 'optimizer_updates': 0, 'forward_rows': 0}
    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS,
                    (now + timedelta(hours=1)).isoformat(), **caps,
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES)
    return Meter(policy, clocks(now), lambda: 0)


def counts(m: Meter, attempted: int, completed: int) -> None:
    snapshot = m.snapshot()
    assert snapshot['attempted_real_blocks'] == attempted
    assert snapshot['completed_real_blocks'] == completed
    for kind in ('null_words', 'optimizer_updates'):
        assert snapshot[f'attempted_{kind}'] == snapshot[f'completed_{kind}'] == 0


def tiny_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', dict(ROWS))
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 4)
    monkeypatch.setattr(config, 'CAPS', config.count_caps())


def artificial_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / 'fixture-archive'
    directory.mkdir(mode=0o700)
    archive = directory / 'keys.bin'
    archive.write_bytes(_ARCHIVE)
    archive.chmod(0o600)
    monkeypatch.setattr(config, 'KEY_ARCHIVE_SHA256', archive_sha())
    monkeypatch.setenv(config.KEY_ARCHIVE_ENV, str(archive))
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, archive_sha())
    monkeypatch.delenv(config.MODEL_ARCHIVE_ENV, raising=False)
    return archive


@pytest.fixture(autouse=True)
def cipher_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default cases never run the real SKINNY scalar/packed path, KAT or suffix helpers."""
    monkeypatch.setattr(skinny, '_crypt_batch', forbidden)
    monkeypatch.setattr(skinny, 'encrypt_many', forbidden)
    monkeypatch.setattr(prefix64, 'encrypt', forbidden)
    monkeypatch.setattr(prefix64, 'verify_public', forbidden)
    monkeypatch.setattr(suffix64, '_fixed', forbidden)
    monkeypatch.setattr(suffix64, 'continue_blocks', forbidden)
    monkeypatch.setattr(suffix64, 'verify_public', forbidden)
    monkeypatch.setattr(suffix64, '_BATCHES',
                        dict.fromkeys(tuple(suffix64._BATCHES), forbidden))
    monkeypatch.setattr(data, 'public_unmix', _artificial_unmix)


def artificial_crypt(points: base.Words, words: tuple[int, ...], start: int,
                     stop: int) -> base.Words:
    """Pure toy non-SKINNY bijection preserving [0,7)+[7,8)==[0,8) and keyless low-32 mask."""
    arr = np.asarray(points, dtype=np.uint64)
    key64 = (np.uint64(words[0]) << np.uint64(32)) | np.uint64(words[1])
    high_tag = np.uint64((words[0] ^ 0xA5A5A5A5) & 0xFFFFFFFF) << np.uint64(32)
    step7_tag = key64 ^ np.uint64(0x0123456789ABCDEF)
    step8_tag = high_tag | _TOY_LOW_MASK
    if (start, stop) == (0, 7):
        return np.ascontiguousarray(arr ^ step7_tag)
    if (start, stop) == (7, 8):
        return np.ascontiguousarray(arr ^ step8_tag)
    if (start, stop) == (0, 8):
        return np.ascontiguousarray(arr ^ step7_tag ^ step8_tag)
    raise AssertionError((start, stop))


def seams() -> data._Seams:
    """Artificial seams; never the real scalar prefix or the real packed batch."""
    return data._Seams(
        lambda points, key, rounds: artificial_crypt(points, data._key_words(key), 0, rounds),
        lambda states, key, rounds: artificial_crypt(states, data._key_words(key), 7, rounds))


# ================================================================ 1. config / recipe


def test_config_recipe_json_parity_and_exact_accounting() -> None:
    recipe = config.recipe()
    assert config.METHOD == 'direct-block-skinny-r8-peel-pair-v1'
    assert config.RUN_ID == 'innovation2-skinny-r8-peel-pair-20261223'
    assert config.SOURCE_PIN_ENV == 'SKINNY_R8_PEEL_PAIR_SOURCE_SHA256'
    assert config.KEY_ARCHIVE_SHA256 == (
        '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6')
    assert config.MODEL_ARCHIVE_ENV == 'SKINNY_R8_INV_PREDICTOR_MODEL_ARCHIVE'
    assert config.PREDICTOR_RUN_ID == 'innovation2-skinny-r8-inv-pred-20261223'
    assert config.PREDICTOR_SOURCE_SHA256 == (
        '5b759a131737b0ff1a8cbe410c3939ae67a2a8be1f6f853c0bcb822ef453a055')
    assert config.PREDICTOR_BYTES == 4_727_045
    assert config.PREDICTOR_SLOTS == {'k01': 'skinny-r8-to-r7-k01', 'k02': 'skinny-r8-to-r7-k02'}
    assert config.PREDICTOR_SHA256 == {
        'k01': 'b40d0dcd8066c98f4074ebc673bb3383f0be180bdf0935090d43e69be1243e50',
        'k02': '8b52addf625847e554e42bad09ef44992c0b85df73f8e2c4278a4bb2b84bbb36',
    }
    assert (config.CIPHER, config.SOURCE_ROUND, config.TARGET_ROUND) == ('skinny', 8, 7)
    assert config.DIFFERENCE == 0x2000
    assert config.ARMS == ('direct-r8', 'public-unmix-r8', 'peeled-pred-r7', 'oracle-true-r7')
    assert config.SLOTS == tuple(f'{key}-{arm}' for key in ('k01', 'k02') for arm in config.ARMS)
    assert len(config.SLOTS) == 8
    assert config.PAIRED == (
        ('peeled-pred-r7', 'direct-r8'), ('peeled-pred-r7', 'public-unmix-r8'),
        ('peeled-pred-r7', 'oracle-true-r7'), ('public-unmix-r8', 'direct-r8'),
        ('oracle-true-r7', 'direct-r8'))
    assert config.CI_FAMILY == 2 * (4 + 5) == 18
    assert config.SPLIT_ROWS == {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
    assert (config.SPLIT_SEED, config.DOMAIN) == (20261223, 'cipher-lab/skinny-r8-peel-pair/v1')
    assert (config.EPOCHS, config.BATCH_SIZE, config.CHUNK_ROWS) == (20, 256, 65_536)
    assert (config.INIT_SEED, config.ORDER_SEED, config.PARAMETERS, config.INPUT_BITS) == (
        73, 20261201, 85_025, 128)
    assert config.optimizer_options() == {'lr': 0.001, 'alpha': 0.9, 'eps': 1e-7, 'momentum': 0.0,
                                          'centered': False, 'weight_decay': 0.0, 'foreach': False}
    assert config.KAT_BLOCK_LIMIT == 18
    assert (config.GPU_DEVICE, config.GPU_PHYSICAL_INDEX) == ('cuda:0', 0)
    assert config.GPU_UUID == 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
    assert config.GPU_NAME == 'NVIDIA RTX A6000'
    assert config.GPU_FREE_BYTES == 24000 * 2**20 and config.CUBLAS_WORKSPACE_CONFIG == ':16:8'
    assert config.GPU_UTILIZATION_MAX_PERCENT == 30
    assert config.WALL_SECONDS == config.CPU_SECONDS == 72 * 3600
    assert config.KEY_WALL_SECONDS == config.KEY_CPU_SECONDS == 72 * 3600
    assert config.RSS_BYTES == 8 * 2**30 and config.OUTPUT_BYTES == 2 * 2**30
    assert config.CHECKPOINT_BYTES == 64 * 2**20
    # Exact accounting.
    assert config.steps_per_fit() == 20 * ((5_000_000 + 255) // 256) == 390_640
    work, totals = config.accounting()
    assert work == {
        'fits': 8, 'train_presentations': 800_000_000, 'dev_forward_pairs': 65_536,
        'test_forward_pairs': 2_097_152, 'prefix7_blocks': 21_081_344,
        'round8_blocks': 21_081_344, 'predictor_rows': 21_081_344, 'kat_blocks': 18}
    assert dict(totals) == {'real_blocks': 42_162_706, 'null_words': 0,
                            'optimizer_updates': 3_125_120, 'forward_rows': 823_244_032}
    assert config.CAPS == totals and config.work_caps() == work
    assert config.accounting(kat_blocks=7, split_rows=ROWS) == config.accounting(
        kat_blocks=7, split_rows=ROWS)
    small_work, small_counts = config.accounting(kat_blocks=18, split_rows=ROWS)
    assert small_work['prefix7_blocks'] == 2 * 2 * 24 and small_work['fits'] == 8
    assert small_counts['optimizer_updates'] == 8 * config.steps_per_fit(ROWS['train'])
    # Recipe is detached, JSON-serializable and equals the checked-in config byte for byte.
    a, b = config.recipe(), config.recipe()
    cast(list[str], a['slots']).append('x')
    cast(dict[str, object], a['count_caps'])['fits'] = 99
    assert b['slots'] == list(config.SLOTS)
    assert cast(dict[str, object], b['count_caps']) == dict(config.count_caps())
    json.dumps(config.recipe(), allow_nan=False)
    assert (_ROOT / _CONFIG).read_text(encoding='utf-8') == (
        json.dumps(config.recipe(), sort_keys=True, indent=2) + '\n')
    assert recipe['arms'] == list(config.ARMS)
    paired_recipe = mapping(recipe['paired'])
    assert paired_recipe['contrasts'] == [list(p) for p in config.PAIRED]
    assert paired_recipe['family'] == 18
    assert recipe['gpu_name'] == 'NVIDIA RTX A6000'
    assert recipe['kat_blocks_limit'] == 18
    assert mapping(recipe['predictor'])['slots'] == ['skinny-r8-to-r7-k01', 'skinny-r8-to-r7-k02']
    assert mapping(recipe['predictor'])['archive_bytes'] == 4_727_045
    assert mapping(recipe['key_archive'])['skinny_byte_range'] == [32, 48]
    assert mapping(recipe['key_archive'])['key_bytes'] == 8
    assert mapping(recipe['panel_audit'])['keyed_state_hashes'] == 'none'
    assert 'keys.bin' not in json.dumps(recipe) and '/home/' not in json.dumps(recipe)


def test_config_and_cli_are_stdlib_only() -> None:
    import ast

    for stem in ('config', 'cli', '__init__'):
        tree = ast.parse((_ROOT / _PACKAGE / f'{stem}.py').read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(n.name.split('.')[0] not in ('torch', 'numpy') for n in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or '').split('.')[0] not in ('torch', 'numpy')


# ================================================================ 2. public_unmix


def test_public_unmix_algebraic_vectors_and_immutability() -> None:
    """Verify production public_unmix on hand-derived algebraic vectors (no forward cipher)."""
    c8 = np.array([0x0000000000000000, 0x0000000000000001], dtype=np.uint64)
    before = c8.copy()
    u = _REAL_PUBLIC_UNMIX(c8)
    assert u.dtype == np.uint64 and u.shape == c8.shape and u.flags.c_contiguous
    assert not np.shares_memory(u, c8)
    assert np.array_equal(c8, before)
    assert u.tolist() == [0xB000300063333333, 0xB000301064334333]
    u[0] ^= np.uint64(1)
    assert np.array_equal(c8, before)


def test_public_unmix_round8_constant_and_tables_are_the_public_ones() -> None:
    assert data._ROUND_INDEX == 7 and data._ROUND_CONSTANT == 59
    assert (int(data._CONSTANT_0), int(data._CONSTANT_4), int(data._CONSTANT_8)) == (0xB, 3, 2)
    assert data._INV_SBOX == (0x3, 0x4, 0x6, 0x8, 0xC, 0xA, 0x1, 0xE,
                              0x9, 0x2, 0x5, 0x7, 0x0, 0xB, 0xD, 0xF)
    assert data._INV_SHIFT_ROWS == (0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14)
    assert len(set(data._INV_SBOX)) == 16 and len(set(data._INV_SHIFT_ROWS)) == 16


@pytest.mark.parametrize('bad', [
    np.array([], dtype=np.uint64), np.array([1, 2], dtype=np.int64),
    np.array([[1, 2]], dtype=np.uint64), np.array([1.0, 2.0]), [1, 2],
    np.repeat(np.array([1, 2, 3, 4], dtype=np.uint64), 2)[::2], 'x', None,
])
def test_public_unmix_rejects_invalid_input(bad: object) -> None:
    with pytest.raises(ValueError, match='UINT64'):
        _REAL_PUBLIC_UNMIX(cast(base.Words, bad))


# ================================================================ 3. verify_public


def _kat_seams(monkeypatch: pytest.MonkeyPatch, fault: str) -> list[tuple[str, int]]:
    calls: list[tuple[str, int]] = []

    def scalar(x: base.Words, key: bytes, rounds: int) -> base.Words:
        calls.append(('scalar', rounds))
        assert key == _PUB_KEY
        if rounds == 32:
            return np.array([0 if fault == 'kat' else _PUB_ANSWER], dtype=np.uint64)
        assert rounds in (7, 8)
        return artificial_crypt(x, data._key_words(key), 0, rounds)

    def packed(x: base.Words, words: tuple[int, ...], start: int, stop: int) -> base.Words:
        calls.append(('packed', stop * 100 + start))
        assert words == _PUB_WORDS
        if (start, stop) == (0, 32):
            return np.array([_PUB_ANSWER if fault != 'kat' else 0], dtype=np.uint64)
        if (start, stop) == (0, 7):
            delta = np.uint64(1 if fault == 'prefix' else 0)
            return np.bitwise_xor(artificial_crypt(x, words, 0, 7), delta)
        if (start, stop) == (7, 8):
            delta = np.uint64(1 if fault == 'split' else 0)
            return np.bitwise_xor(artificial_crypt(x, words, 7, 8), delta)
        raise AssertionError((start, stop))

    monkeypatch.setattr(data, '_scalar', scalar)
    monkeypatch.setattr(data, '_packed', packed)
    monkeypatch.setattr(data, 'read_key', forbidden)
    return calls


@pytest.mark.parametrize('fault', ['', 'kat', 'prefix', 'split'])
def test_verify_public_kat_charges_18_blocks_and_keeps_partial_receipt(
    monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    calls = _kat_seams(monkeypatch, fault)
    m = meter(cap=18)
    if fault:
        with pytest.raises(ValueError, match='public SKINNY') as error:
            data.verify_public(m)
        assert error.value.__context__ is None and error.value.__cause__ is None
    else:
        assert data.verify_public(m) == 18
    attempted = 2 if fault == 'kat' else 10 if fault == 'prefix' else 18
    counts(m, attempted, attempted)
    assert m.snapshot()['completed_forward_rows'] == 0
    expected: list[tuple[str, int]] = [('scalar', 32), ('packed', 3200)]
    if fault != 'kat':
        expected += [('packed', 700), ('scalar', 7)]
    if fault not in ('kat', 'prefix'):
        expected += [('packed', 807), ('scalar', 8)]
    assert calls == expected


def test_verify_public_denial_never_calls_unreserved(monkeypatch: pytest.MonkeyPatch) -> None:
    _kat_seams(monkeypatch, '')
    m = meter(cap=1)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        data.verify_public(m)
    counts(m, 1, 1)


def test_verify_public_real_path_unmix_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The keyless check must catch tampered, in-place mutating, or aliasing unmix."""
    _kat_seams(monkeypatch, '')
    real = data.public_unmix
    monkeypatch.setattr(data, 'public_unmix', lambda w: real(w) ^ np.uint64(1))
    m = meter(cap=18)
    with pytest.raises(ValueError, match='keyless unmix'):
        data.verify_public(m)
    counts(m, 18, 18)

    # M2: in-place mutating / aliasing unmix must fail closed in both KAT and prepare().
    def inplace_unmix(words: base.Words) -> base.Words:
        words[:] = real(words)
        return words

    monkeypatch.setattr(data, 'public_unmix', inplace_unmix)
    m2 = meter(cap=18)
    with pytest.raises(ValueError, match='immutability or array contract'):
        data.verify_public(m2)
    counts(m2, 18, 18)

    def alias_unmix(words: base.Words) -> base.Words:
        return words

    monkeypatch.setattr(data, 'public_unmix', alias_unmix)
    m3 = meter(cap=18)
    with pytest.raises(ValueError, match='immutability or array contract'):
        data.verify_public(m3)
    counts(m3, 18, 18)

    def mutating_copy_unmix(words: base.Words) -> base.Words:
        result = real(words)
        words[0] ^= np.uint64(1)
        return result

    monkeypatch.setattr(data, 'public_unmix', mutating_copy_unmix)
    m4 = meter(cap=18)
    with pytest.raises(ValueError, match='immutability or array contract'):
        data.verify_public(m4)
    counts(m4, 18, 18)


def test_prepare_rejects_inplace_mutating_unmix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2: in-place or input-mutating public_unmix fails closed in prepare() before predictor."""
    artificial_archive(tmp_path, monkeypatch)
    real = data.public_unmix

    def mutating_copy_unmix(words: base.Words) -> base.Words:
        result = real(words)
        words[0] ^= np.uint64(1)
        return result

    monkeypatch.setattr(data, 'public_unmix', mutating_copy_unmix)
    m = meter()
    provider = data._production(m, 'k01', _predict_factory([]), seams=seams(), sizes=ROWS,
                                chunk=3, batch=4, pack_rows=4)
    with pytest.raises(ValueError, match='immutability or array contract'):
        provider.prepare('train')
    assert m.snapshot()['attempted_forward_rows'] == 0
    with pytest.raises(ValueError, match='earlier request'):
        provider.panel('train', 'direct-r8')


# ================================================================ 4. shared panels


def _predict_factory(seen: list[dict[str, object]],
                     miss: set[int] | frozenset[int] = frozenset(),
                     lookup: dict[int, int] | None = None) -> base.Predict:
    def predict(inputs: base.Floats) -> base.Floats:
        words = base._unpack(inputs)
        seen.append({'rows': len(inputs), 'words': words.copy(),
                     'contiguous': inputs.flags.c_contiguous})
        if lookup is not None:
            mapped = np.array([lookup[int(w)] for w in words], dtype=np.uint64)
            target = base._binary(mapped).astype(np.float32)
        else:
            target = inputs
        logits = target - np.float32(1.)  # positive bits deliberately tie at zero -> 1
        rows = np.isin(words, np.asarray(sorted(miss), dtype=np.uint64))
        logits[rows, 63] = -1. - logits[rows, 63]
        return logits
    return predict


def test_panels_build_four_arms_on_the_same_pairs_and_peel_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    seen: list[dict[str, object]] = []
    points_by_split = {split: data._sample(split, ROWS[split], config.SPLIT_SEED, config.DOMAIN)
                       for split in ROWS}
    key = _ARCHIVE[32:40]
    words = data._key_words(key)
    # Expected halves per split: (C_8^0, C_8^1, unmix^0, unmix^1, S_7^0, S_7^1).
    halves: dict[str, tuple[base.Words, ...]] = {}
    for split in ROWS:
        points, masks, _ = points_by_split[split]
        s7_0 = artificial_crypt(points, words, 0, 7)
        s7_1 = artificial_crypt(points ^ masks, words, 0, 7)
        c8_0 = artificial_crypt(s7_0, words, 7, 8)
        c8_1 = artificial_crypt(s7_1, words, 7, 8)
        halves[split] = (c8_0, c8_1, data.public_unmix(c8_0), data.public_unmix(c8_1), s7_0, s7_1)
    # The fake predictor maps C_8 -> S_7 and inverts bit 63 of exactly these two TRAIN
    # ciphertext words, one in each half, so the aggregate exactness receipt is exact.
    lookup = {int(c): int(s) for split in ROWS
              for c, s in (*zip(halves[split][0], halves[split][4], strict=True),
                           *zip(halves[split][1], halves[split][5], strict=True))}
    miss = {int(halves['train'][0][0]), int(halves['train'][1][1])}
    m = meter()
    provider = data._production(m, 'k01', _predict_factory(seen, miss, lookup), seams=seams(),
                                sizes=ROWS, chunk=3, batch=4, pack_rows=4)
    expected_blocks = 0
    for split in ('train', 'dev', 'test'):
        provider.prepare(split)
        points, masks, labels = points_by_split[split]
        c8_0, c8_1, u0, u1, s7_0, s7_1 = halves[split]
        expected_blocks += 4 * ROWS[split]
        at = np.arange(ROWS[split], dtype=np.intp)
        for arm, (h0, h1) in (('direct-r8', (c8_0, c8_1)), ('public-unmix-r8', (u0, u1)),
                              ('oracle-true-r7', (s7_0, s7_1))):
            panel = provider.panel(split, arm)
            assert panel is provider.panel(split, arm)
            x, y = panel.batch(at)
            assert x.shape == (ROWS[split], 128) and x.dtype == np.float32
            np.testing.assert_array_equal(y, labels)
            np.testing.assert_array_equal(base._unpack(x[:, :64]), h0)
            np.testing.assert_array_equal(base._unpack(x[:, 64:]), h1)
            with pytest.raises(ValueError):
                panel.labels.setflags(write=True)
        # peeled arm: the fake predictor maps C_8 -> S_7 and inverts bit 63 only for the two
        # missed TRAIN words; every other word round-trips through the threshold exactly.
        peeled = provider.panel(split, 'peeled-pred-r7')
        x, _ = peeled.batch(at)
        flip0 = np.isin(c8_0, np.asarray(sorted(miss), dtype=np.uint64))
        flip1 = np.isin(c8_1, np.asarray(sorted(miss), dtype=np.uint64))
        np.testing.assert_array_equal(base._unpack(x[:, :64]), s7_0 ^ flip0.astype(np.uint64))
        np.testing.assert_array_equal(base._unpack(x[:, 64:]), s7_1 ^ flip1.astype(np.uint64))
        assert provider.receipts[split] == {
            **{f'{st}_prefix7_blocks': 2 * ROWS[split] for st in ('attempted', 'completed')},
            **{f'{st}_round8_blocks': 2 * ROWS[split] for st in ('attempted', 'completed')},
            **{f'{st}_predictor_rows': 2 * ROWS[split] for st in ('attempted', 'completed')}}
    snapshot = m.snapshot()
    assert snapshot['completed_real_blocks'] == expected_blocks == 96
    assert snapshot['attempted_real_blocks'] == 96
    assert snapshot['completed_forward_rows'] == 2 * sum(ROWS.values()) == 48
    # Predictor independence: every call is one contiguous slice of exactly one C_8 half
    # of one split, bounded by the batch size, so no batch ever spans two halves and
    # no label or other-half information can enter a call.
    assert all(0 < cast(int, s['rows']) <= 4 for s in seen)
    assert sum(cast(int, s['rows']) for s in seen) == 48
    consumed = {(split, index): np.zeros(ROWS[split], dtype=np.int64)
                for split in ROWS for index in range(2)}
    for s in seen:
        w = cast(base.Words, s['words'])
        owners = [(split, index, at) for split in ROWS for index in (0, 1)
                  for at in range(0, ROWS[split] - len(w) + 1)
                  if np.array_equal(w, halves[split][index][at:at + len(w)])]
        assert owners, 'predictor call is not a slice of a single half'
        split, index, offset = owners[0]
        consumed[split, index][offset:offset + len(w)] += 1
    assert all(np.all(v == 1) for v in consumed.values())
    assert all(cast(bool, s['contiguous']) for s in seen)
    audit = provider.audit
    assert set(audit) == {
        'key_id', 'key_sha256', 'difference', 'source_round', 'target_round', 'split_rows',
        'plaintext_sha256', 'mask_sha256', 'label_sha256', 'unmix_low_word_exact_blocks',
        'peel_exact_blocks', 'rows'}
    assert audit['rows'] == 24 and audit['split_rows'] == ROWS
    assert audit['unmix_low_word_exact_blocks'] == {s: 2 * ROWS[s] for s in ROWS}
    peel_audit = mapping(audit['peel_exact_blocks'])
    assert peel_audit['train'] == {
        'total_blocks': 20, 'exact_blocks': 18, 'half0_exact': 9, 'half1_exact': 9,
        'both_exact_pairs': 8}
    assert peel_audit['dev'] == {
        'total_blocks': 12, 'exact_blocks': 12, 'half0_exact': 6, 'half1_exact': 6,
        'both_exact_pairs': 6}
    assert peel_audit['test'] == {
        'total_blocks': 16, 'exact_blocks': 16, 'half0_exact': 8, 'half1_exact': 8,
        'both_exact_pairs': 8}
    for split in ROWS:
        points, masks, labels = points_by_split[split]
        assert mapping(audit['plaintext_sha256'])[split] == sha256(
            base._canonical(points)).hexdigest()
        assert mapping(audit['mask_sha256'])[split] == sha256(base._canonical(masks)).hexdigest()
        assert mapping(audit['label_sha256'])[split] == sha256(labels.tobytes()).hexdigest()
    # ZERO keyed hashes: no digest of S_7, C_8, S_hat_7 or unmix(C_8) appears anywhere.
    serialized = json.dumps(audit)
    keyed = [sha256(arr.astype('<u8', copy=False).tobytes()).hexdigest() for arr in (
        c8_0, c8_1, s7_0, s7_1, u0, u1)]
    for digest in keyed:
        assert digest not in serialized
    assert not any(name in serialized for name in ('state_pair', 'ciphertext', 'c8_sha', 's7_sha',
                                                   'unmix_sha', 'peeled_sha', 's_hat'))
    assert 'keys.bin' not in serialized and archive_sha() not in serialized


def test_panels_release_frees_arrays_but_keeps_cross_split_disjointness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    m = meter()
    provider = data._production(m, 'k01', _predict_factory([]), seams=seams(), sizes=ROWS,
                                chunk=3, batch=4, pack_rows=4)
    provider.prepare('train')
    train_panel = provider.panel('train', 'direct-r8')
    assert sys.getrefcount(train_panel) >= 2
    del train_panel
    provider.release('train')
    for arm in config.ARMS:
        with pytest.raises(ValueError, match='released'):
            provider.panel('train', arm)
        with pytest.raises(ValueError, match='released'):
            provider.train(arm)
    with pytest.raises(ValueError, match='released'):
        provider.prepare('train')
    with pytest.raises(ValueError, match='already released'):
        provider.release('train')
    with pytest.raises(ValueError, match='before its release'):
        provider.release('dev')
    assert provider.audit['split_rows'] == {'train': 10} and provider.audit['rows'] == 10
    assert provider.receipts['train']['completed_prefix7_blocks'] == 20
    # DEV and TEST still follow in order; the seen-anchor set survives the release.
    provider.prepare('dev')
    provider.release('dev')
    # Force an anchor overlap by sampling TEST with the TRAIN stream: must be refused.
    real_sample = data._sample
    monkeypatch.setattr(data, '_sample', lambda split, rows, seed, domain: real_sample(
        'train', rows, seed, domain))
    with pytest.raises(ValueError, match='overlap an earlier split'):
        provider.prepare('test')
    with pytest.raises(ValueError, match='earlier request'):
        provider.prepare('test')
    with pytest.raises(ValueError, match='earlier request'):
        provider.panel('test', 'direct-r8')
    assert provider.audit['split_rows'] == {'train': 10, 'dev': 6}
    assert m.snapshot()['attempted_real_blocks'] == m.snapshot()['completed_real_blocks'] == 64


@pytest.mark.parametrize('fault', ['order', 'invalid_split', 'split_type', 'reentrant', 'arm',
                                   'arm_type', 'unprepared'])
def test_panels_fail_closed_on_invalid_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    provider = data._production(meter(), 'k01', _predict_factory([]), seams=seams(), sizes=ROWS,
                                chunk=3, batch=4, pack_rows=4)
    if fault == 'order':
        with pytest.raises(ValueError, match='train/dev/test order'):
            provider.prepare('dev')
    elif fault == 'invalid_split':
        with pytest.raises(ValueError, match='unknown peel-pair split'):
            provider.prepare('validation')
    elif fault == 'split_type':
        with pytest.raises(ValueError, match='unknown peel-pair split'):
            provider.prepare(cast(str, 1))
    elif fault == 'reentrant':
        def reentrant(inputs: base.Floats) -> base.Floats:
            with pytest.raises(ValueError, match='already active'):
                other.prepare('train')
            return inputs - np.float32(1.)
        other = data._production(meter(), 'k01', reentrant, seams=seams(), sizes=ROWS, chunk=3,
                                 batch=4, pack_rows=4)
        other.prepare('train')
        return
    elif fault == 'arm':
        with pytest.raises(ValueError, match='before its panels'):
            provider.panel('train', 'direct-r8')
        provider.prepare('train')
        with pytest.raises(ValueError, match='unknown peel-pair arm'):
            provider.panel('train', 'true')
    elif fault == 'arm_type':
        provider.prepare('train')
        with pytest.raises(ValueError, match='unknown peel-pair arm'):
            provider.panel('train', cast(str, None))
    else:
        with pytest.raises(ValueError, match='before its panels'):
            provider.panel('dev', 'direct-r8')
    # Every violation here is a pre-check refusal: none of them locks the provider, so a
    # clean TRAIN claim still succeeds afterwards (the reentrant case already claimed it).
    if fault != 'reentrant':
        provider.prepare('train')
        assert provider.audit['split_rows'] == {'train': 10}
    with pytest.raises(ValueError, match='train/dev/test order'):
        provider.prepare('test')


def test_panels_reject_bad_identity_batching_and_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = artificial_archive(tmp_path, monkeypatch)
    m = meter()
    with pytest.raises(ValueError, match='provider identity'):
        data._production(m, 'k03', _predict_factory([]), seams=seams(), sizes=ROWS)
    with pytest.raises(ValueError, match='provider identity'):
        data._production(m, 'k01', cast(base.Predict, 'not callable'), seams=seams(), sizes=ROWS)
    for bad in ({'train': 10, 'dev': 6}, {'train': 11, 'dev': 6, 'test': 8},
                {'train': 0, 'dev': 6, 'test': 8}, {'train': 10, 'dev': 6, 'test': True}):
        with pytest.raises(ValueError, match='batching'):
            data._production(m, 'k01', _predict_factory([]), seams=seams(), sizes=bad)
    for kw in ({'chunk': 0}, {'chunk': 65_537}, {'batch': 0}, {'pack_rows': 0}, {'batch': True}):
        with pytest.raises(ValueError, match='batching'):
            data._production(m, 'k01', _predict_factory([]), seams=seams(), sizes=ROWS, **kw)
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, '0' * 64)
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        data._production(m, 'k01', _predict_factory([]), seams=seams(), sizes=ROWS)
    assert error.value.__context__ is None and error.value.__cause__ is None
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, archive_sha())
    archive.write_bytes(b'bad')
    with pytest.raises(ValueError, match='^invalid key archive$'):
        data._production(m, 'k01', _predict_factory([]), seams=seams(), sizes=ROWS)
    counts(m, 0, 0)
    archive.write_bytes(_ARCHIVE)
    raw, digest = data.read_key('k02')
    assert raw == _ARCHIVE[40:48] and digest == sha256(raw).hexdigest()
    assert data.read_key('k01')[0] == _ARCHIVE[32:40]
    # Exactly prefix64._key_words('skinny', key): two low-first uint32 words.
    assert data._key_words(raw) == (0x2C2D2E2F, 0x28292A2B)
    assert data._key_words(_PUB_KEY) == _PUB_WORDS
    with pytest.raises(ValueError, match='unknown synthetic key'):
        data.read_key('k03')
    with pytest.raises(ValueError, match='8-byte SKINNY key'):
        data._key_words(b'short')


def test_bad_peel_response_fails_closed_and_keeps_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    m = meter()
    for bad in ('nan', 'dtype', 'shape', 'exception'):
        def predict(inputs: base.Floats, bad: str = bad) -> base.Floats:
            out = inputs - np.float32(1.)
            if bad == 'nan':
                out[0, 0] = np.nan
                return out
            if bad == 'dtype':
                return out.astype(np.float64)
            if bad == 'shape':
                return out[:, :63]
            raise RuntimeError('private predictor detail')
        provider = data._production(m, 'k01', predict, seams=seams(), sizes=ROWS, chunk=3,
                                    batch=4, pack_rows=4)
        with pytest.raises(ValueError) as error:
            provider.prepare('train')
        if bad == 'exception':
            assert 'private' not in str(error.value)
        with pytest.raises(ValueError, match='earlier request'):
            provider.prepare('train')
    # Four failures each spend the 40 real blocks of TRAIN (160 total) and 0..4 predictor rows.
    snapshot = m.snapshot()
    assert snapshot['attempted_real_blocks'] == snapshot['completed_real_blocks'] == 160


# ================================================================ 5. frozen predictor


def _descriptor_raw(slot: str, key_sha: str, source: str, network: torch.nn.Module) -> bytes:
    """Write through the production strict codec with the production descriptor identity."""
    from cipher_lab_plugins.direct_block.cube_compare import checkpoint

    desc = skinny_r8_inv_pred.identity.descriptor(slot, key_sha256=key_sha, source_sha256=source)
    return checkpoint.dump(network, identity=skinny_r8_inv_pred.identity.literal(desc),
                           max_bytes=config.CHECKPOINT_BYTES)


class ArtificialPredictor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0., 1.]))
        self.inputs: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.device.type == 'cpu' and x.shape[1] == 64
        assert not torch.is_grad_enabled() and not self.training
        self.inputs.append(x.clone())
        return torch.zeros_like(x)


def test_frozen_predictor_archive_reader_and_cpu_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    key_sha = sha256(b'artificial key only').hexdigest()
    source = config.PREDICTOR_SOURCE_SHA256
    slot = config.PREDICTOR_SLOTS['k01']
    raw = _descriptor_raw(slot, key_sha, source, ArtificialPredictor())
    folder = tmp_path / 'models'
    folder.mkdir()
    path = folder / f'{slot}.pt'
    path.write_bytes(raw)
    monkeypatch.setattr(config, 'PREDICTOR_BYTES', len(raw))
    monkeypatch.setattr(config, 'PREDICTOR_SHA256',
                        dict.fromkeys(config.KEY_IDS, sha256(raw).hexdigest()))
    monkeypatch.setenv(config.MODEL_ARCHIVE_ENV, str(folder))
    assert runtime._read_archive('k01') == raw
    # SHA-256 mismatch, wrong size, wrong key id, missing env, symlink, hard link.
    path.write_bytes(b'X' + raw[1:])
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_archive('k01')
    path.write_bytes(raw)
    monkeypatch.setattr(config, 'PREDICTOR_BYTES', len(raw) + 1)
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_archive('k01')
    monkeypatch.setattr(config, 'PREDICTOR_BYTES', len(raw))
    with pytest.raises(ValueError, match='unknown predictor key'):
        runtime._read_archive('k03')
    monkeypatch.delenv(config.MODEL_ARCHIVE_ENV)
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_archive('k01')
    monkeypatch.setenv(config.MODEL_ARCHIVE_ENV, str(folder))
    monkeypatch.setenv(config.MODEL_ARCHIVE_ENV, 'relative/path')
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_archive('k01')
    monkeypatch.setenv(config.MODEL_ARCHIVE_ENV, str(folder))
    link = folder / 'link.pt'
    link.symlink_to(path)
    monkeypatch.setenv(config.MODEL_ARCHIVE_ENV, str(folder))
    target = folder / f'{slot}.pt'
    target.rename(folder / 'real.pt')
    target.symlink_to(folder / 'real.pt')
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_archive('k01')
    target.unlink()
    shutil.move(str(folder / 'real.pt'), str(target))
    os.link(target, folder / 'hard.pt')
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_archive('k01')  # st_nlink == 2 now
    (folder / 'hard.pt').unlink()
    assert runtime._read_archive('k01') == raw
    # Strict binding to the production loader with the exact checkpoint SHA.
    created: list[ArtificialPredictor] = []

    def build(seed: int = 73) -> ArtificialPredictor:
        assert seed == config.INIT_SEED
        network = ArtificialPredictor()
        created.append(network)
        return network

    monkeypatch.setattr(inverse_model, 'build', build)
    original = skinny_r8_inv_pred.runtime.load_predictor
    load = Mock(side_effect=original)
    monkeypatch.setattr(runtime, 'load_predictor', load)
    monkeypatch.setattr(data, 'read_key', lambda key: (bytes(8), key_sha))
    with pytest.raises(ValueError, match='invalid predictor binding'):
        runtime.load_predictor_for('k03', torch.device('cpu'))
    with pytest.raises(ValueError, match='invalid predictor binding'):
        runtime.load_predictor_for('k01', cast(torch.device, 'cpu'))
    predict = runtime.load_predictor_for('k01', torch.device('cuda:0'))
    assert load.call_args.kwargs == {
        'slot': slot, 'key_sha256': key_sha, 'source_sha256': source,
        'expected_checkpoint_sha256': sha256(raw).hexdigest()}
    assert load.call_args.args[1] == torch.device('cpu')
    assert created[0].weight.device.type == 'cpu'
    assert all(not p.requires_grad for p in created[0].parameters())
    x = np.zeros((3, 64), dtype=np.float32)
    out = predict(x)
    assert out.shape == x.shape and out.dtype == np.float32 and len(created[0].inputs) == 1
    for invalid in (np.zeros((2, 128), dtype=np.float32), x.astype(np.float64), x + .5,
                    np.zeros((0, 64), dtype=np.float32), x[:2].reshape(2, 8, 8)):
        with pytest.raises(ValueError, match=r'\[N,64\]'):
            predict(cast(base.Floats, invalid))
    # Wrong checkpoint SHA is rejected before any tensor is built.
    monkeypatch.setattr(config, 'PREDICTOR_SHA256', {**config.PREDICTOR_SHA256, 'k01': '0' * 64})
    monkeypatch.setattr(runtime, '_read_archive', lambda key: raw)
    with pytest.raises(ValueError, match='checkpoint SHA-256'):
        runtime.load_predictor_for('k01', torch.device('cpu'))


def test_make_engine_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, Any] = {}

    class ArtificialEngine:
        def __init__(self, network: torch.nn.Module, device: torch.device, **options: Any) -> None:
            observed.update(network=network, device=device, **options)

    monkeypatch.setattr(runtime, '_FilteredEngine', ArtificialEngine)
    arm: dict[str, object] = {}
    engine = runtime.make_engine(torch.device('cpu'), 'k01-peeled-pred-r7', arm)
    assert getattr(engine, 'expected_steps') == config.steps_per_fit() == 390_640
    assert arm['parameters'] == arm['trainable_parameters'] == 85_025
    assert arm['input_bits'] == 128
    assert arm['checkpoint_identity'] == f'{config.METHOD}/k01-peeled-pred-r7/e20'
    assert observed['network'].block_words == 2
    assert observed['optimizer_factory'].func is torch.optim.RMSprop
    assert observed['optimizer_factory'].keywords == config.optimizer_options()
    assert observed['clip'] is None
    with pytest.raises(ValueError, match='invalid classifier slot'):
        runtime.make_engine(torch.device('cpu'), 'k01-true', {})


# ================================================================ 6. GPU admission


def test_runtime_device_admission_rejects_every_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from cipher_lab_plugins.direct_block import routed64_frontier

    def props(uuid: str = config.GPU_UUID, name: str = config.GPU_NAME,
              total: int = 49152 * 2**20) -> SimpleNamespace:
        return SimpleNamespace(uuid=uuid if uuid.startswith('GPU-') else 'GPU-' + uuid[4:].upper()
                               if len(uuid) == 40 else uuid, name=name, total_memory=total)

    def install(*, uuid: str = config.GPU_UUID, name: str = config.GPU_NAME, count: int = 1,
                free: int = config.GPU_FREE_BYTES, total: int = 49152 * 2**20,
                util: int = 0) -> None:
        monkeypatch.setattr(torch.cuda, 'device_count', lambda: count)
        monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: props(
            'GPU-' + uuid.removeprefix('GPU-').upper(), name, total))
        monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda d: (free, 0))
        monkeypatch.setattr(runtime, '_gpu_utilization', lambda: util)

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config.GPU_UUID)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', config.CUBLAS_WORKSPACE_CONFIG)
    install(util=30)
    out = runtime.device()
    assert out == {'logical_device': 'cuda:0', 'physical_gpu_index': 0, 'uuid': config.GPU_UUID,
                   'name': 'NVIDIA RTX A6000', 'total_bytes': 49152 * 2**20, 'visible_count': 1,
                   'free_bytes': config.GPU_FREE_BYTES}
    install(util=31)
    with pytest.raises(ValueError, match='utilization'):
        runtime.device()
    install(util=0)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-other')
    with pytest.raises(ValueError, match='environment'):
        runtime.device()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config.GPU_UUID)
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG')
    with pytest.raises(ValueError, match='environment'):
        runtime.device()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    with pytest.raises(ValueError, match='environment'):
        runtime.device()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', config.CUBLAS_WORKSPACE_CONFIG)
    install(count=2)
    with pytest.raises(ValueError, match='device count'):
        runtime.device()
    install(count=0)
    with pytest.raises(ValueError, match='device count'):
        runtime.device()
    install(count=1, uuid='GPU-00000000-0000-0000-0000-000000000000')
    with pytest.raises(ValueError, match='identity'):
        runtime.device()
    install(name='NVIDIA RTX 4090')
    with pytest.raises(ValueError, match='identity'):
        runtime.device()
    install(total=0)
    with pytest.raises(ValueError, match='identity'):
        runtime.device()
    install(free=config.GPU_FREE_BYTES - 1)
    with pytest.raises(ValueError, match='memory'):
        runtime.device()
    # routed64_frontier's GPU1 UUID is rejected as the env selector and as the card UUID.
    gpu1 = routed64_frontier.config.GPU_UUID
    assert gpu1 != config.GPU_UUID
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', gpu1)
    with pytest.raises(ValueError, match='environment'):
        runtime.device()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config.GPU_UUID)
    install(uuid=gpu1)
    with pytest.raises(ValueError, match='identity'):
        runtime.device()


def test_gpu_utilization_parses_nvidia_smi_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(out: str, rc: int = 0) -> Callable[..., subprocess.CompletedProcess[str]]:
        def runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(args=['nvidia-smi'], returncode=rc,
                                               stdout=out, stderr='')
        return runner

    good_line = f'0, {config.GPU_UUID}, {config.GPU_NAME}, 12\n'
    monkeypatch.setattr(subprocess, 'run', fake_run(good_line))
    assert runtime._gpu_utilization() == 12
    for bad_line, rc in ((good_line, 1), (f'1, {config.GPU_UUID}, {config.GPU_NAME}, 0\n', 0),
                         (f'0, {config.GPU_UUID}, NVIDIA RTX 4090, 0\n', 0),
                         (f'0, {config.GPU_UUID}, {config.GPU_NAME}, 101\n', 0),
                         ('', 0)):
        monkeypatch.setattr(subprocess, 'run', fake_run(bad_line, rc))
        with pytest.raises(ValueError):
            runtime._gpu_utilization()


def test_panels_reject_second_half_cross_split_overlap_before_cipher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-split overlap via P_1 = P_0 XOR mask must fail with 0 cipher blocks."""
    artificial_archive(tmp_path, monkeypatch)
    real_sample = data._sample
    train_p0, train_m, _ = real_sample('train', ROWS['train'], config.SPLIT_SEED, config.DOMAIN)
    train_p1_val = int(train_p0[0] ^ train_m[0])

    def collide_p1(split: str, rows: int, seed: int, domain: str
                   ) -> tuple[base.Words, base.Words, base.Labels]:
        p0, masks, labels = real_sample(split, rows, seed, domain)
        if split == 'dev':
            # Keep dev P_0 disjoint from train, but force dev P_1[0] == train P_1[0].
            p0 = p0.copy()
            masks = masks.copy()
            masks[0] = np.uint64(int(p0[0]) ^ train_p1_val)
            labels = (masks == config.DIFFERENCE).astype(np.uint8).reshape(rows, 1)
        return p0, masks, labels

    monkeypatch.setattr(data, '_sample', collide_p1)
    m = meter()
    provider = data._production(m, 'k01', _predict_factory([]), seams=seams(), sizes=ROWS,
                                chunk=3, batch=4, pack_rows=4)
    provider.prepare('train')
    before = m.snapshot()
    with pytest.raises(ValueError, match='overlap'):
        provider.prepare('dev')
    after = m.snapshot()
    assert after['attempted_real_blocks'] == before['attempted_real_blocks']
    assert after['attempted_forward_rows'] == before['attempted_forward_rows']


# ================================================================ 7. score


def _labels(rows: int) -> Labels:
    return np.array([[0], [1]] * (rows // 2), dtype=np.uint8)


def _logits(rows: int, hits: dict[str, list[int]]) -> dict[str, base.Floats]:
    labels = _labels(rows)
    signed = 2. * labels.astype(np.float32) - 1.
    return {arm: np.where(np.array(h, dtype=bool)[:, None], signed, -signed)
            for arm, h in hits.items()}


def test_score_schema2_joint_5_contrasts_and_18_item_family() -> None:
    rows = 16
    hits = {'direct-r8': [1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1],
            'public-unmix-r8': [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0],
            'peeled-pred-r7': [1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0],
            'oracle-true-r7': [1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1]}
    out = score.test(_labels(rows), _logits(rows, hits))
    assert out.keys() == {'schema', 'rows', 'arms', 'accuracy_intervals', 'paired',
                          'joint_correctness'}
    assert out['schema'] == 2 and out['rows'] == rows
    assert mapping(out['arms']).keys() == set(config.ARMS)
    radius = sqrt(log(2 * 18 / .05) / (2 * rows))
    for arm in config.ARMS:
        interval = mapping(mapping(out['accuracy_intervals'])[arm])
        assert interval['radius'] == radius
        assert interval['ci_lo'] == max(0., sum(hits[arm]) / rows - radius)
        assert interval['ci_hi'] == min(1., sum(hits[arm]) / rows + radius)
    expected = [[0] * 16 for _ in range(2)]
    for row, label in enumerate(_labels(rows)[:, 0]):
        cell = sum(hits[arm][row] << (3 - index) for index, arm in enumerate(config.ARMS))
        expected[int(label)][cell] += 1
    assert out['joint_correctness'] == expected
    pairs = mapping(out['paired'])
    assert set(pairs) == {f'{a}-vs-{b}' for a, b in config.PAIRED}
    assert len(pairs) == 5

    def wins_losses(a: str, b: str) -> tuple[int, int]:
        return (sum(1 for r in range(rows) if hits[a][r] and not hits[b][r]),
                sum(1 for r in range(rows) if hits[b][r] and not hits[a][r]))

    for a, b in config.PAIRED:
        w, losses = wins_losses(a, b)
        entry = mapping(pairs[f'{a}-vs-{b}'])
        assert (entry['wins'], entry['losses'], entry['ties']) == (w, losses, rows - w - losses)
        assert entry['difference'] == (w - losses) / rows
        assert entry['radius'] == 2 * radius
        assert entry['ci_lo'] == max(-1., (w - losses) / rows - 2 * radius)
    assert score.valid_test(out, rows)
    json.dumps(out, allow_nan=False)
    # Perfect and chance extremes remain realizable.
    perfect = score.test(_labels(rows), _logits(rows, {arm: [1] * rows for arm in config.ARMS}))
    assert mapping(mapping(perfect['arms'])['peeled-pred-r7'])['accuracy'] == 1.0
    assert perfect['joint_correctness'] == [[0] * 15 + [8]] * 2
    assert score.valid_test(perfect, rows)
    # Inherited Medium: perfect accuracy (correct == rows) implies per-row BCE <= ln(2).
    bad_bce = deepcopy(perfect)
    mapping(mapping(bad_bce['arms'])['peeled-pred-r7'])['bce'] = 1.0
    assert not score.valid_metrics(mapping(bad_bce['arms'])['peeled-pred-r7'], rows)
    assert not score.valid_test(bad_bce, rows)


@pytest.mark.parametrize('bad', ['missing', 'negative', 'bool', 'float', 'shape', 'total',
                                 'class_total', 'class_marginal', 'pair_marginal', 'interval',
                                 'pair_field', 'schema', 'rows', 'arm_count', 'extra'])
def test_score_valid_test_rejects_tampering(bad: str) -> None:
    rows = 32
    bits = np.tile(np.arange(16, dtype=np.uint8), 2)
    labels = np.repeat(np.array([[0], [1]], dtype=np.uint8), 16, axis=0)
    signed = 2. * labels.astype(np.float32) - 1.
    logits = {arm: np.where(((bits >> (3 - index)) & 1)[:, None].astype(bool), signed, -signed)
              for index, arm in enumerate(config.ARMS)}
    out = cast(dict[str, Any], score.test(labels, logits))
    assert score.valid_test(out, rows)
    assert out['joint_correctness'] == [[1] * 16, [1] * 16]
    joint = out['joint_correctness']
    if bad == 'missing':
        del out['joint_correctness']
    elif bad in ('negative', 'bool', 'float'):
        joint[0][0] = {'negative': -1, 'bool': True, 'float': 1.0}[bad]
    elif bad == 'shape':
        joint[0].pop()
    elif bad == 'total':
        joint[0][0] += 1
    elif bad == 'class_total':
        joint[0][0] += 1
        joint[1][0] -= 1
    elif bad == 'class_marginal':
        joint[0][15] -= 1
        joint[0][0] += 1  # changes direct-r8 TP without changing the class total
    elif bad == 'pair_marginal':
        # Keep every per-arm marginal; move one count so a pair table no longer matches.
        joint[0][0] -= 1
        joint[0][9] += 1
        joint[0][6] += 1
        joint[0][15] -= 1
    elif bad == 'interval':
        mapping(mapping(out['accuracy_intervals'])['direct-r8'])['ci_lo'] = 0.1
    elif bad == 'pair_field':
        pair_entry = mapping(mapping(out['paired'])['peeled-pred-r7-vs-direct-r8'])
        pair_entry['ties'] = cast(int, pair_entry['ties']) + 1
    elif bad == 'schema':
        out['schema'] = 1
    elif bad == 'rows':
        out['rows'] = 8
    elif bad == 'arm_count':
        del mapping(out['arms'])['oracle-true-r7']
    else:
        out['extra'] = 1
    assert not score.valid_test(out, rows)
    assert not score.valid_test(out, 15)
    assert not score.valid_test(None, rows)


# ================================================================ 8. training cycle


class FakeEngine:
    def __init__(self, slot: str, arm: dict[str, object], fault: str, restored: list[str]) -> None:
        self.slot, self.fault, self.restored = slot, fault, restored
        arm.update(parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
                   input_bits=config.INPUT_BITS,
                   checkpoint_identity=f'{config.METHOD}/{slot}/e{config.EPOCHS}')
        self.payload = f'fake weights for {slot}'.encode('ascii')
        self.batches: list[int] = []
        self.train_words: list[base.Words] = []
        self.updates = 0

    def train_forward(self, inputs: base.Floats) -> Callable[[base.Labels], float]:
        self.batches.append(len(inputs))
        self.train_words.append(base._unpack(inputs[:, :64]))
        if self.fault == 'stop' and self.slot == 'k02-public-unmix-r8':
            raise Stopped('RSS_LIMIT')
        return lambda labels: .6

    def update(self) -> None:
        self.updates += 1

    def predict(self, inputs: base.Floats) -> base.Floats:
        assert self.slot in self.restored
        if self.slot == 'k02-peeled-pred-r7' and self.fault == 'dev':
            raise ValueError('private fixture detail')
        return np.zeros((len(inputs), 1), dtype=np.float32)

    def dump(self) -> bytes:
        return self.payload

    def restore(self, raw: bytes) -> None:
        assert raw == self.payload
        if self.slot == 'k02-peeled-pred-r7' and self.fault == 'restore':
            raise ValueError('private fixture detail')
        self.restored.append(self.slot)


def _cycle_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    artificial_archive(tmp_path, monkeypatch)
    for name in ('__init__', 'step', 'zero_grad'):
        monkeypatch.setattr(torch.optim.RMSprop, name, forbidden)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(_SOURCE))
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'Clocks', lambda: clocks())
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_SOURCE))
    settings = tmp_path / 'recipe.json'
    settings.write_text(json.dumps(config.recipe()), encoding='utf-8')
    return ['run', '--config', str(settings), '--root', str(tmp_path), '--run-id', config.RUN_ID,
            '--deadline-utc', (NOW + timedelta(hours=1)).isoformat()]


@pytest.fixture
def run_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
             ) -> Callable[[str], dict[str, Any]]:
    tiny_config(monkeypatch)
    orig_sample = data._sample
    orig_read = RunStore.read_model
    orig_metadata = training._model_metadata
    counter = 0

    def run(fault: str) -> dict[str, Any]:
        nonlocal counter
        counter += 1
        run_root = tmp_path / f'case-{counter}'
        run_root.mkdir()
        args = _cycle_cli(run_root, monkeypatch)
        admissions: dict[str, list[str]] = defaultdict(list)
        releases: list[tuple[str, str]] = []
        restored: list[str] = []
        opens: list[str] = []
        engines: dict[str, FakeEngine] = {}
        reads: list[str] = []
        sampled: list[str] = []
        locked = False

        def sample(split: str, rows: int, seed: int, domain: str
                   ) -> tuple[base.Words, base.Words, base.Labels]:
            if split == 'test':
                assert locked and set(restored) == set(config.SLOTS)
            sampled.append(split)
            return orig_sample(split, rows, seed, domain)

        @contextmanager
        def hold(store: RunStore, refs: tuple[str, ...], meter: Meter) -> Iterator[None]:
            nonlocal locked
            assert set(refs) == {f'model/{slot}.pt' for slot in config.SLOTS}
            assert set(restored) == set(config.SLOTS) and not locked
            locked = True
            try:
                yield
            finally:
                locked = False

        def read(store: RunStore, ref: str, digest: str, limit: int) -> bytes:
            reads.append(ref)
            if len(reads) > len(config.SLOTS):
                assert locked
            if fault == 'readback' and len(reads) == len(config.SLOTS) + 1:
                raise ValueError('private fixture detail')
            return orig_read(store, ref, digest, limit)

        def metadata(store: RunStore, ref: str) -> tuple[int, int, int, int, int]:
            assert locked
            value = orig_metadata(store, ref)
            if fault == 'tamper' and len(reads) == 2 * len(config.SLOTS):
                return (*value[:4], value[4] + 1)
            return value

        def make_panels(key: str, meter: Meter, predict: base.Predict) -> data.Panels:
            provider = data._production(meter, key, predict, seams=seams(), sizes=ROWS, chunk=3,
                                        batch=4, pack_rows=4)

            def prepare(split: str) -> None:
                admissions[key].append(split)
                if split == 'test':
                    assert locked
                    committed = mapping(read_saved(run_root, config.RUN_ID)['summary'])
                    assert committed['test_admitted'] is True and set(restored) == set(config.SLOTS)
                    refs = [f'model/{slot}.pt' for slot in config.SLOTS]
                    assert sorted(reads) == sorted(refs * 2)
                    assert all(mapping(arm)['best_reloaded'] is True
                               and score.valid_metrics(mapping(arm)['dev'], 6)
                               for arm in mapping(committed['arms']).values())
                    opens.append(key)
                provider.prepare(split)

            def release(split: str) -> None:
                releases.append((key, split))
                provider.release(split)

            return replace(provider, _prepare=prepare, _release=release)

        def make_engine(slot: str, arm: dict[str, object]) -> FakeEngine:
            engines[slot] = FakeEngine(slot, arm, fault, restored)
            return engines[slot]

        def gate(meter: Meter) -> int:
            assert meter.snapshot()['attempted_real_blocks'] == 0
            actual = 17 if fault == 'kat-delta' else 18
            meter.reserve('real_blocks', actual)
            meter.complete('real_blocks', 17 if fault == 'kat-incomplete' else actual)
            return 17 if fault == 'kat' else 18

        def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
            summary['device'] = dict(
                logical_device=config.GPU_DEVICE, physical_gpu_index=config.GPU_PHYSICAL_INDEX,
                uuid=config.GPU_UUID, name=config.GPU_NAME, total_bytes=1, visible_count=1,
                free_bytes=config.GPU_FREE_BYTES)
            training.run(meter, store, summary, kat_blocks=18, gate=gate,
                         make_panels=make_panels, make_predictor=lambda key: _predict_factory([]),
                         make_engine=make_engine)

        monkeypatch.setattr(data, '_sample', sample)
        monkeypatch.setattr(RunStore, 'read_model', read)
        monkeypatch.setattr(training, '_hold_model_reads', hold)
        monkeypatch.setattr(training, '_model_metadata', metadata)
        monkeypatch.setattr(cli, '_execute', execute)
        expected = {'': 0, 'stop': 3}.get(fault, 4)
        assert cli.main(args) == expected
        saved = cast(dict[str, Any], read_saved(run_root, config.RUN_ID))
        record = (run_root / 'data' / config.RUN_ID / 'run.json').read_bytes()
        folder = run_root / 'result' / config.RUN_ID
        assert saved['run_sha256'] == sha256(record).hexdigest()
        markdown = (folder / 'report.md').read_text(encoding='utf-8')
        html = (folder / 'index.html').read_text(encoding='utf-8')
        assert 'private fixture detail' not in markdown + html + str(saved)
        assert '不是' not in markdown + html
        assert json.loads((folder / 'source.json').read_text())['run_sha256'] == saved['run_sha256']
        if fault:
            assert saved['status'] == ('STOPPED' if fault == 'stop' else 'FAILED')
            assert saved['summary']['test_admitted'] is False
            assert opens == [] and 'test' not in sampled
            assert all('test' not in splits for splits in admissions.values())
            assert saved['summary']['keys'] == {}
            assert '# SKINNY' in markdown
        else:
            assert opens == ['k01', 'k02'] and len(saved['artifacts']) == 8
            assert sampled == ['train', 'dev', 'train', 'dev', 'test', 'test']
            assert saved['status'] == 'SUCCEEDED'
            assert set(engines) == set(config.SLOTS)
            for engine in engines.values():
                assert engine.batches == [4, 4, 2] * 2 and engine.updates == 6
            assert releases == [('k01', 'train'), ('k01', 'dev'), ('k02', 'train'), ('k02', 'dev'),
                                ('k01', 'test'), ('k02', 'test')]
            for field in ('每钥 4 臂', '区间族共 18 项', '冻结预测器整块命中', 'public-unmix-r8',
                          'G_psi', 'TEST 聚合 schema=2', '十六格'):
                assert field in markdown, field
            assert 'accuracy-chart' in html and 'method-flow' in html
            assert html.count('<rect') >= 8 + len(report._FLOW)
            assert '<script' not in html
            assert '命中数' in markdown and '| 0000 | 0001 |' in markdown
        return saved

    return run


def test_cycle_counts_from_saved_receipts(run_cycle: Callable[[str], dict[str, Any]]) -> None:
    saved = run_cycle('')
    summary, counts_ = saved['summary'], saved['counts']
    work = summary['work']
    expected_work = {'fits': 8, 'train_presentations': 160, 'dev_forward_pairs': 48,
                     'test_forward_pairs': 64, 'prefix7_blocks': 96, 'round8_blocks': 96,
                     'predictor_rows': 96, 'kat_blocks': 18}
    expected_counts = {'real_blocks': 210, 'null_words': 0, 'optimizer_updates': 48,
                       'forward_rows': 368}
    for status in ('attempted', 'completed'):
        assert {unit: work[f'{status}_{unit}'] for unit in expected_work} == expected_work
        assert {unit: counts_[f'{status}_{unit}'] for unit in expected_counts} == expected_counts
    report.validate_complete(saved)
    assert set(report.report_files(saved)) == {'report.md', 'index.html', 'source.json'}
    for key in config.KEY_IDS:
        panel = summary['panel_audit'][key]
        assert panel is not summary['keys'][key]['panel_audit']
        assert panel == summary['keys'][key]['panel_audit']
        assert set(panel) == report._PANEL_KEYS
        assert panel['unmix_low_word_exact_blocks'] == {s: 2 * ROWS[s] for s in ROWS}
        assert panel['peel_exact_blocks']['train'] == {
            'total_blocks': 20, 'exact_blocks': 0, 'half0_exact': 0, 'half1_exact': 0,
            'both_exact_pairs': 0}
        test = summary['keys'][key]['test']
        assert test['schema'] == 2 and test['rows'] == 8 and score.valid_test(test, 8)
        assert test['joint_correctness'] == [[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4]]
        assert all(mapping(arm)['rows'] == 8 for arm in mapping(test['arms']).values())


@pytest.mark.parametrize('fault', ['kat', 'kat-delta', 'kat-incomplete', 'restore', 'dev',
                                   'readback', 'tamper', 'stop'])
def test_faults_stop_before_test(run_cycle: Callable[[str], dict[str, Any]], fault: str) -> None:
    saved = run_cycle(fault)
    reason = saved['summary']['reason']
    expected_reasons = {
        'kat': 'KAT_FAILED', 'kat-delta': 'KAT_FAILED', 'kat-incomplete': 'KAT_FAILED',
        'restore': 'BEST_RELOAD_FAILED', 'dev': 'DEV_FAILED', 'readback': 'TEST_READBACK_FAILED',
        'tamper': 'TEST_READBACK_FAILED', 'stop': 'RSS_LIMIT',
    }
    assert reason == expected_reasons[fault]


@pytest.mark.parametrize('fault', ['keyed_hash', 'gpu_name', 'counts', 'joint', 'archive_sha',
                                   'peel_bounds', 'peel_intersection', 'unmix',
                                   'missing_device', 'status'])
def test_report_rejects_tampering(run_cycle: Callable[[str], dict[str, Any]], fault: str) -> None:
    saved = run_cycle('')
    summary = mapping(saved['summary'])
    if fault == 'keyed_hash':
        mapping(mapping(summary['panel_audit'])['k01'])['state_pair_sha256'] = {'train': 'f' * 64}
    elif fault == 'gpu_name':
        mapping(summary['device'])['name'] = 'NVIDIA RTX 4090'
    elif fault == 'counts':
        counts_map = mapping(saved['counts'])
        counts_map['completed_optimizer_updates'] = (
            cast(int, counts_map['completed_optimizer_updates']) + 1)
        counts_map['attempted_optimizer_updates'] = (
            cast(int, counts_map['attempted_optimizer_updates']) + 1)
    elif fault == 'joint':
        test = mapping(mapping(mapping(summary['keys'])['k01'])['test'])
        joint = cast(list[list[int]], test['joint_correctness'])
        joint[0][0] = 7
        joint[0][1] = 1
    elif fault == 'archive_sha':
        mapping(saved['artifacts'])['model/k01-direct-r8.pt'] = dict(
            kind='model', bytes=4096, sha256='0' * 64)
    elif fault == 'peel_bounds':
        peel_map = mapping(mapping(mapping(summary['panel_audit'])['k01'])['peel_exact_blocks'])
        peel_map['train'] = {
            'total_blocks': 20, 'exact_blocks': 21, 'half0_exact': 10, 'half1_exact': 11,
            'both_exact_pairs': 10}
    elif fault == 'peel_intersection':
        # Both halves 100% exact forces both_exact_pairs == rows; 0 is impossible.
        impossible = {'total_blocks': 16, 'exact_blocks': 16, 'half0_exact': 8,
                      'half1_exact': 8, 'both_exact_pairs': 0}
        mapping(mapping(mapping(summary['panel_audit'])['k01'])['peel_exact_blocks'])[
            'test'] = dict(impossible)
        k01_audit = mapping(mapping(mapping(summary['keys'])['k01'])['panel_audit'])
        mapping(k01_audit['peel_exact_blocks'])['test'] = dict(impossible)
    elif fault == 'unmix':
        mapping(mapping(summary['panel_audit'])['k01'])['unmix_low_word_exact_blocks'] = {
            'train': 19, 'dev': 12, 'test': 16}
    elif fault == 'missing_device':
        del summary['device']
    else:
        saved['status'] = 'FAILED'
    with pytest.raises(ValueError):
        report.validate_complete(saved)
    with pytest.raises(ValueError):
        report.report_files(saved)


def test_report_enforces_additive_test_minimum_and_reverse_isolation(
    run_cycle: Callable[[str], dict[str, Any]],
) -> None:
    """Hardened M1/M2: additive TEST floors after admission, isolation before it."""
    saved = run_cycle('')
    # M1: an admitted run may not publish less than the full additive TEST minimum.
    short = deepcopy(saved)
    work = mapping(mapping(short['summary'])['work'])
    work['attempted_test_forward_pairs'] = 0
    work['completed_test_forward_pairs'] = 0
    with pytest.raises(ValueError, match='admitted TEST minimum'):
        report.report_files(short)
    short = deepcopy(saved)
    work = mapping(mapping(short['summary'])['work'])
    work['attempted_predictor_rows'] = 64
    work['completed_predictor_rows'] = 64
    with pytest.raises(ValueError, match='admitted TEST minimum'):
        report.report_files(short)
    # M2: committed TEST outcomes without the admission bit are refused outright.
    unadmitted = deepcopy(saved)
    unadmitted['status'] = 'FAILED'
    mapping(unadmitted['summary'])['reason'] = 'REPORT_FAILED'
    mapping(unadmitted['summary'])['test_admitted'] = False
    with pytest.raises(ValueError, match='TEST admission'):
        report.report_files(unadmitted)
    # An admitted bit on an incomplete run is refused by the same gate.
    stopped = run_cycle('stop')
    tampered = deepcopy(stopped)
    mapping(tampered['summary'])['test_admitted'] = True
    with pytest.raises(ValueError, match='admitted TEST'):
        report.report_files(tampered)


@pytest.mark.parametrize('fail_at', ['k01-train-peel', 'k02-test-peel'])
def test_mid_panel_failure_reconciles_work_and_publishes_terminal_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: str,
) -> None:
    """Mid-panel failure preserves partial prefix7/round8/peel work so report renders."""
    tiny_config(monkeypatch)
    run_root = tmp_path / fail_at
    run_root.mkdir()
    args = _cycle_cli(run_root, monkeypatch)
    restored: list[str] = []

    def make_predictor(key: str) -> base.Predict:
        calls = 0

        def predict(inputs: base.Floats) -> base.Floats:
            nonlocal calls
            calls += 1
            if fail_at == 'k01-train-peel' and key == 'k01' and calls == 1:
                out = inputs - np.float32(1.)
                out[0, 0] = np.nan
                return out
            # k02 train has 3*2=6 batches + dev 2*2=4 batches = 10 batches; batch 11 is in test.
            if fail_at == 'k02-test-peel' and key == 'k02' and calls == 11:
                raise Stopped('WALL_LIMIT')
            return inputs - np.float32(1.)

        return predict

    def make_panels(key: str, m: Meter, predict: base.Predict) -> data.Panels:
        return data._production(m, key, predict, seams=seams(), sizes=ROWS,
                                chunk=3, batch=4, pack_rows=4)

    def make_engine(slot: str, arm: dict[str, object]) -> FakeEngine:
        return FakeEngine(slot, arm, '', restored)

    def gate(m: Meter) -> int:
        m.reserve('real_blocks', 18)
        m.complete('real_blocks', 18)
        return 18

    def execute(m: Meter, store: RunStore, summary: dict[str, object]) -> None:
        summary['device'] = dict(
            logical_device=config.GPU_DEVICE, physical_gpu_index=config.GPU_PHYSICAL_INDEX,
            uuid=config.GPU_UUID, name=config.GPU_NAME, total_bytes=1, visible_count=1,
            free_bytes=config.GPU_FREE_BYTES)
        training.run(m, store, summary, kat_blocks=18, gate=gate, make_panels=make_panels,
                     make_predictor=make_predictor, make_engine=make_engine)

    monkeypatch.setattr(cli, '_execute', execute)
    rc = cli.main(args)
    expected_rc = 4 if fail_at == 'k01-train-peel' else 3
    assert rc == expected_rc
    saved = cast(dict[str, Any], read_saved(run_root, config.RUN_ID))
    work = saved['summary']['work']
    counts_ = saved['counts']
    for status in ('attempted', 'completed'):
        assert counts_[f'{status}_real_blocks'] == (
            work[f'{status}_prefix7_blocks'] + work[f'{status}_round8_blocks']
            + work[f'{status}_kat_blocks'])
        assert counts_[f'{status}_forward_rows'] == (
            work[f'{status}_train_presentations'] + work[f'{status}_dev_forward_pairs']
            + work[f'{status}_test_forward_pairs'] + work[f'{status}_predictor_rows'])
    folder = run_root / 'result' / config.RUN_ID
    md = (folder / 'report.md').read_text(encoding='utf-8')
    if fail_at == 'k01-train-peel':
        assert saved['status'] == 'FAILED' and work['completed_prefix7_blocks'] == 20
        assert work['completed_round8_blocks'] == 20 and work['attempted_predictor_rows'] == 4
        assert work['completed_predictor_rows'] == 0 and 'FAILED' in md
    else:
        assert saved['status'] == 'STOPPED' and saved['summary']['reason'] == 'WALL_LIMIT'
        assert set(saved['summary']['keys']) == {'k01'}
        assert 'STOPPED / WALL_LIMIT' in md and 'k01' in md


def test_claim_split_hard_fails_on_meter_overbudget_without_polluting_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H1: an over-budget Meter delta aborts before ``work`` is touched."""
    artificial_archive(tmp_path, monkeypatch)
    tiny_config(monkeypatch)

    class OverSpendPanels:
        """Spends one real block more than one split could ever legitimately use."""

        def __init__(self, meter_: Meter) -> None:
            self._meter = meter_
            self.audit: dict[str, object] = {}
            self.receipts: dict[str, dict[str, int]] = {}

        def prepare(self, split: str) -> None:
            rows = ROWS[split]
            self.receipts[split] = {}
            self._meter.reserve('real_blocks', 4 * rows + 1)
            self._meter.complete('real_blocks', 4 * rows + 1)

        def panel(self, split: str, arm: str) -> base.Panel:
            raise AssertionError('never reached')

        def train(self, arm: str) -> base.Panel:
            raise AssertionError('never reached')

        def release(self, split: str) -> None:
            raise AssertionError('never reached')

    def gate(meter_: Meter) -> int:
        meter_.reserve('real_blocks', 18)
        meter_.complete('real_blocks', 18)
        return 18

    def make_panels(key: str, meter_: Meter, predict: base.Predict) -> data.Panels:
        return cast(data.Panels, OverSpendPanels(meter_))

    store = Mock()
    store.current_source_identity.return_value = store.source_snapshot.return_value = {}
    summary: dict[str, object] = {}
    with pytest.raises(ValueError, match='over-budget'):
        training.run(meter(), store, summary, kat_blocks=18, gate=gate,
                     make_panels=make_panels,
                     make_predictor=lambda key: _predict_factory([]),
                     make_engine=lambda slot, arm: FakeEngine(slot, arm, '', []))
    # The over-budget split aborted before any stage unit was folded into work.
    work = mapping(summary['work'])
    assert work['attempted_kat_blocks'] == work['completed_kat_blocks'] == 18
    for status in ('attempted', 'completed'):
        for unit in ('prefix7_blocks', 'round8_blocks', 'predictor_rows'):
            assert work[f'{status}_{unit}'] == 0


def test_cli_report_stage_preserves_source_changed_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Post-finalization source change must surface SOURCE_CHANGED, not REPORT_FAILED."""
    tiny_config(monkeypatch)
    run_root = tmp_path / 'report-source-changed'
    run_root.mkdir()
    args = _cycle_cli(run_root, monkeypatch)
    restored: list[str] = []
    source_state = dict(_SOURCE)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(source_state))

    def make_panels(key: str, m: Meter, predict: base.Predict) -> data.Panels:
        return data._production(m, key, predict, seams=seams(), sizes=ROWS,
                                chunk=3, batch=4, pack_rows=4)

    def make_engine(slot: str, arm: dict[str, object]) -> FakeEngine:
        return FakeEngine(slot, arm, '', restored)

    def gate(m: Meter) -> int:
        m.reserve('real_blocks', 18)
        m.complete('real_blocks', 18)
        return 18

    def execute(m: Meter, store: RunStore, summary: dict[str, object]) -> None:
        summary['device'] = dict(
            logical_device=config.GPU_DEVICE, physical_gpu_index=config.GPU_PHYSICAL_INDEX,
            uuid=config.GPU_UUID, name=config.GPU_NAME, total_bytes=1, visible_count=1,
            free_bytes=config.GPU_FREE_BYTES)
        training.run(m, store, summary, kat_blocks=18, gate=gate, make_panels=make_panels,
                     make_predictor=lambda key: _predict_factory([]), make_engine=make_engine)
        # Mutate the source identity immediately after training finalizes SUCCEEDED.
        source_state[f'{_PACKAGE}/report.py'] = 'b' * 64

    monkeypatch.setattr(cli, '_execute', execute)
    capsys.readouterr()
    assert cli.main(args) == 4
    err = json.loads(capsys.readouterr().err)
    assert err['status'] == 'FAILED' and err['reason'] == 'SOURCE_CHANGED'


def test_report_rejects_extra_keyed_digest_names(
    run_cycle: Callable[[str], dict[str, Any]],
) -> None:
    saved = run_cycle('')
    for name in ('ciphertext_sha256', 'c8_sha256', 's7_sha256', 'peeled_sha256', 'unmix_sha256',
                 's_hat_sha256', 'state_sha256', 'output_sha256', 'pair_sha256'):
        tampered = deepcopy(saved)
        mapping(mapping(mapping(tampered['summary'])['panel_audit'])['k01'])[name] = {
            'train': 'f' * 64}
        with pytest.raises(ValueError, match='keyed digest'):
            report.report_files(tampered)


def test_report_uses_local_72h_caps(run_cycle: Callable[[str], dict[str, Any]]) -> None:
    saved = run_cycle('')
    for field in ('wall_elapsed_seconds', 'cpu_elapsed_seconds'):
        record = deepcopy(saved)
        mapping(record['counts'])[field] = 71.9 * 3600
        assert report.report_files(record)
        record = deepcopy(saved)
        mapping(record['counts'])[field] = 72. * 3600
        with pytest.raises(ValueError, match=f'{field} cap'):
            report.report_files(record)
    record = deepcopy(saved)
    mapping(record['counts'])['rss_bytes'] = config.RSS_BYTES + 1
    with pytest.raises(ValueError, match='rss_bytes cap'):
        report.report_files(record)


def test_report_failed_fallback_and_stopped_records(
    run_cycle: Callable[[str], dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = run_cycle('')
    assert report.report_files(saved)
    # STOPPED with full summary renders and keeps committed keys (none here).
    stopped = run_cycle('stop')
    files = report.report_files(stopped)
    assert 'STOPPED' in files['report.md'].decode()
    with pytest.raises(ValueError, match='completion status'):
        report.validate_complete(stopped)
    # FAILED fallback: compact {reason, keys} record built from a committed run.
    fallback = deepcopy(saved)
    fallback['status'] = 'FAILED'
    keys = mapping(fallback['summary'])['keys']
    fallback['summary'] = {'reason': 'WRITE_FAILED', 'keys': keys}
    files = report.report_files(fallback)
    md = files['report.md'].decode()
    assert 'FAILED / WRITE_FAILED' in md and 'k01' in md and 'k02' in md
    with pytest.raises(ValueError):
        report.validate_complete(fallback)
    # A fallback record whose committed TEST joint table was tampered is rejected.
    bad = deepcopy(fallback)
    bad_keys = mapping(mapping(bad['summary'])['keys'])
    joint = cast(list[list[int]], mapping(mapping(bad_keys['k01'])['test'])['joint_correctness'])
    joint[0][0], joint[0][1] = 7, 1
    with pytest.raises(ValueError, match='TEST aggregate'):
        report.report_files(bad)
    # Tampered run identity is refused before any evidence is read.
    changes: tuple[dict[str, object], ...] = (
        {'run_id': 'other'}, {'run_ref': 'data/other/run.json'},
        {'schema': 1}, {'payloads': {'payload/x.json': {}}},
    )
    for change in changes:
        with pytest.raises(ValueError):
            report.report_files({**deepcopy(saved), **change})
    recipe = deepcopy(saved)
    mapping(recipe['recipe'])['epochs'] = 99
    with pytest.raises(ValueError, match='terminal identity'):
        report.report_files(recipe)
    source = deepcopy(saved)
    mapping(source['source']).pop(f'{_PACKAGE}/report.py')
    with pytest.raises(ValueError, match='source inventory'):
        report.report_files(source)

    # H2 counterexample: compact FAILED fallback with single committed key k01 MUST include
    # pre-TEST + committed-TEST predictor forward rows (320, not 240).
    single_fb = deepcopy(saved)
    single_fb['status'] = 'FAILED'
    k01_only = {'k01': deepcopy(mapping(mapping(saved['summary'])['keys'])['k01'])}
    single_fb['summary'] = {'reason': 'WRITE_FAILED', 'keys': k01_only}
    for st in ('attempted', 'completed'):
        mapping(single_fb['counts'])[f'{st}_real_blocks'] = 178
        mapping(single_fb['counts'])[f'{st}_optimizer_updates'] = 48
        mapping(single_fb['counts'])[f'{st}_forward_rows'] = 240
    with pytest.raises(ValueError, match='fallback TEST forward_rows'):
        report.report_files(single_fb)
    for st in ('attempted', 'completed'):
        mapping(single_fb['counts'])[f'{st}_forward_rows'] = 320
    assert 'k01' in report.report_files(single_fb)['report.md'].decode()

    # M1 counterexample: test_admitted=True with unverified KAT must be rejected even when
    # keys={} and all eight fits / pre-TEST counts are present.
    unverified_kat = deepcopy(saved)
    unverified_kat['status'] = 'FAILED'
    uk_summary = mapping(unverified_kat['summary'])
    uk_summary['reason'] = 'TEST_READBACK_FAILED'
    uk_summary['phase'] = 'TEST_READBACK'
    uk_summary['test_admitted'] = True
    uk_summary['keys'] = {}
    uk_summary['kat'] = {'expected_blocks': 18, 'verified_blocks': None}
    for key_id in config.KEY_IDS:
        pa = mapping(mapping(uk_summary['panel_audit'])[key_id])
        mapping(pa['split_rows']).pop('test')
        for field in ('plaintext_sha256', 'mask_sha256', 'label_sha256',
                      'unmix_low_word_exact_blocks', 'peel_exact_blocks'):
            mapping(pa[field]).pop('test')
        pa['rows'] = 16
    for st in ('attempted', 'completed'):
        mapping(uk_summary['work'])[f'{st}_test_forward_pairs'] = 0
        mapping(uk_summary['work'])[f'{st}_prefix7_blocks'] = 64
        mapping(uk_summary['work'])[f'{st}_round8_blocks'] = 64
        mapping(uk_summary['work'])[f'{st}_predictor_rows'] = 64
        mapping(unverified_kat['counts'])[f'{st}_real_blocks'] = 18 + 64 + 64
        mapping(unverified_kat['counts'])[f'{st}_forward_rows'] = 160 + 48 + 64
    with pytest.raises(ValueError, match='admitted TEST KAT binding'):
        report.report_files(unverified_kat)


# ================================================================ 9. source identity


def test_source_identity_is_stdlib_and_closure_is_complete(tmp_path: Path) -> None:
    identity = cli.source_identity()
    assert identity and all(len(v) == 64 for v in identity.values())
    for stem in cli._STEMS:
        assert f'{_PACKAGE}/{stem}.py' in identity
    for rel in ('plugins/cipher_lab_plugins/innovation1/present_card_fresh/source.py',
                'src/cipher_lab/ciphers/skinny.py', 'src/cipher_lab/ciphers/prefix64.py',
                'plugins/cipher_lab_plugins/direct_block/skinny_r8_inv_pred/runtime.py',
                'plugins/cipher_lab_plugins/direct_block/skinny_r8_inv_pred/identity.py',
                'plugins/cipher_lab_plugins/direct_block/skinny_r8_inv_pred/model.py',
                'plugins/cipher_lab_plugins/direct_block/simeck_r3_filtered_arm/runtime.py',
                'plugins/cipher_lab_plugins/direct_block/direct_boundary/training.py',
                'plugins/cipher_lab_plugins/direct_block/routed64_frontier/key_archive.py',
                'plugins/cipher_lab_plugins/direct_block/present_r45_transfer/data.py',
                'plugins/cipher_lab_plugins/direct_block/present64_frontier/data.py'):
        assert rel in identity, rel
    # Fresh subprocess: pure-stdlib admission, the check command, and the pin.
    for relative in (*identity, 'src/cipher_lab/cli.py', 'src/cipher_lab/plugin_cli.py',
                     _CONFIG, '.gitignore'):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, target)
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(('src', 'plugins')),
           'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
    prefix = '''
import sys
class BlockScience:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] in {'torch', 'numpy'}:
            raise AssertionError('scientific import during admission')
sys.meta_path.insert(0, BlockScience())
'''
    checked = subprocess.run(
        [sys.executable, '-B', '-S', '-c', prefix + '''
import sys
from cipher_lab_plugins.direct_block.skinny_r8_peel_pair import cli, config
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
files = cli.source_identity()
assert all(len(v) == 64 for v in files.values())
from cipher_lab.cli import main
raise SystemExit(main())
''', 'check', '--plugin', cli.__name__, '--config', _CONFIG], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=120, check=False)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)['recipe'] == config.recipe()
    pinned = subprocess.run(
        [sys.executable, '-B', '-S', '-c', prefix + '''
import json
from cipher_lab_plugins.direct_block.skinny_r8_peel_pair import cli
files = cli.source_identity()
print(json.dumps({'count': len(files), 'sha256': cli.release_source_sha256(files)}))
'''], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert pinned.returncode == 0, pinned.stderr
    assert json.loads(pinned.stdout) == {'count': len(identity),
                                         'sha256': cli.release_source_sha256(identity)}
    # 100% transitive closure: every cipher_lab.* / cipher_lab_plugins.* module that the
    # full runtime import loads must be pinned by the same identity.
    closure = subprocess.run([sys.executable, '-B', '-c', '''
import os, secrets, sys
from pathlib import Path
os.urandom = lambda n: bytes(n)
secrets.randbits = lambda n: 0
import torch
import numpy.random

def forbidden(*args, **kwargs):
    raise AssertionError('science called in closure import test')
os.urandom = forbidden
for name in ('randbits', 'token_bytes', 'randbelow', 'choice'):
    setattr(secrets, name, forbidden)
for cls in (torch.optim.RMSprop, torch.optim.Adam, torch.optim.SGD):
    cls.__init__ = forbidden
for name in ('init', '_lazy_init', 'device_count', 'get_device_properties'):
    setattr(torch.cuda, name, forbidden)
torch.nn.Module._call_impl = forbidden
torch.Tensor.backward = forbidden
from cipher_lab_plugins.direct_block.skinny_r8_peel_pair import (
    cli, data, runtime, training, report, score,
)
from cipher_lab_plugins.direct_block import skinny_r8_inv_pred
files = cli.source_identity()
root = Path.cwd()
missing = []
for name, module in tuple(sys.modules.items()):
    if not name.startswith(('cipher_lab.', 'cipher_lab_plugins.')):
        continue
    path = getattr(module, '__file__', None)
    if path and Path(path).suffix == '.py':
        relative = Path(path).resolve().relative_to(root).as_posix()
        if relative not in files:
            missing.append((name, relative))
assert not missing, missing
print('CLOSURE_OK', len(files))
'''], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert closure.returncode == 0, closure.stderr
    assert closure.stdout.strip() == f'CLOSURE_OK {len(identity)}'
    assert not list(tmp_path.rglob('__pycache__'))


def test_source_identity_rejects_loaded_shadows(tmp_path: Path) -> None:
    identity = cli.source_identity()
    for relative in identity:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, target)
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(('src', 'plugins'))}
    wrong = tmp_path / 'wrong.py'
    wrong.write_text('', encoding='utf-8')
    for mod_name in (
        'cipher_lab.ciphers.prefix64',
        'cipher_lab_plugins.direct_block.skinny_r8_peel_pair.runtime',
        'cipher_lab_plugins.direct_block.skinny_r8_inv_pred.runtime',
        'cipher_lab_plugins.direct_block.simeck_r3_filtered_arm.runtime',
        'cipher_lab_plugins.innovation1.present_card_fresh.source',
    ):
        shadow = (
            'import sys, types\n'
            'from cipher_lab_plugins.direct_block.skinny_r8_peel_pair import cli\n'
            f'm = types.ModuleType({mod_name!r}); m.__file__ = {str(wrong)!r}\n'
            'sys.modules[m.__name__] = m\n'
            'try: cli.source_identity()\n'
            'except Exception as e:\n'
            "    assert str(e) == 'SOURCE_CHANGED', str(e)\n"
            "else: raise AssertionError('accepted loaded shadow')\n"
        )
        result = subprocess.run([sys.executable, '-B', '-S', '-c', shadow], cwd=tmp_path, env=env,
                                capture_output=True, text=True, timeout=60, check=False)
        assert result.returncode == 0, (mod_name, result.stdout, result.stderr)


def test_source_identity_rejects_shadow_package_dir(tmp_path: Path) -> None:
    identity = cli.source_identity()
    for relative in identity:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, target)
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(('src', 'plugins'))}
    # A second regular `cipher_lab_plugins` tree earlier on sys.path shadows package resolution;
    # admission must reject it rather than silently accepting the shadow tree.
    shadow_pkg = tmp_path / 'shadow' / 'cipher_lab_plugins' / 'direct_block' / 'skinny_r8_peel_pair'
    shadow_pkg.mkdir(parents=True)
    for folder in (tmp_path / 'shadow' / 'cipher_lab_plugins',
                   tmp_path / 'shadow' / 'cipher_lab_plugins' / 'direct_block',
                   shadow_pkg):
        (folder / '__init__.py').write_text('', encoding='utf-8')
    (shadow_pkg / 'runtime.py').write_text('', encoding='utf-8')
    code = (
        'import sys\n'
        'from cipher_lab_plugins.direct_block.skinny_r8_peel_pair import cli\n'
        f'sys.path.insert(0, {str(tmp_path / "shadow")!r})\n'
        'import importlib; importlib.invalidate_caches()\n'
        'sys.modules["cipher_lab_plugins.direct_block.skinny_r8_peel_pair"].__path__ = '
        f'[{str(shadow_pkg)!r}]\n'
        'try: cli.source_identity()\n'
        'except Exception as e:\n'
        "    assert str(e) == 'SOURCE_CHANGED', str(e)\n"
        "else: raise AssertionError('accepted shadow package')\n"
    )
    result = subprocess.run([sys.executable, '-B', '-S', '-c', code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)


# ================================================================ 10. CLI admission


def test_cli_main_check_and_pin_admission(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.main(['check', '--config', str(_ROOT / _CONFIG)]) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'VALID'
    bad = tmp_path / 'bad.json'
    value = config.recipe()
    value['epochs'] = 99
    bad.write_text(json.dumps(value), encoding='utf-8')
    assert cli.main(['check', '--config', str(bad)]) == 2
    from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import config as b1_config

    assert cli.main(['check', '--config', str(
        _ROOT / 'configs' / 'direct-block-skinny-r8-inv-pred.json')]) == 2
    assert config.SOURCE_PIN_ENV != b1_config.SOURCE_PIN_ENV
    capsys.readouterr()
    monkeypatch.delenv(config.SOURCE_PIN_ENV, raising=False)
    run_root = tmp_path / 'run'
    args = ['run', '--config', str(_ROOT / _CONFIG), '--root', str(run_root), '--run-id',
            config.RUN_ID, '--deadline-utc', (NOW + timedelta(hours=1)).isoformat()]
    assert cli.main(args) == 4
    assert json.loads(capsys.readouterr().err)['reason'] == 'SOURCE_PIN_MISSING'
    for pin in ('bad', 'F' * 64):
        monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
        assert cli.main(args) == 4
        assert json.loads(capsys.readouterr().err)['reason'] == 'SOURCE_PIN_INVALID'
    monkeypatch.setenv(config.SOURCE_PIN_ENV, '0' * 64)
    assert cli.main(args) == 4
    assert json.loads(capsys.readouterr().err)['reason'] == 'SOURCE_CHANGED'
    assert not run_root.exists()
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(cli.source_identity()))
    assert cli.main(['run', '--config', str(_ROOT / _CONFIG), '--root', str(run_root),
                     '--run-id', 'other-run', '--deadline-utc',
                     (NOW + timedelta(hours=1)).isoformat()]) == 2


def test_cli_real_main_deadline_margin(tmp_path: Path) -> None:
    """The real ``_main`` accepts now+WALL-60 and rejects now+WALL+300 with exit 2."""
    from cipher_lab_plugins.innovation1.prefix_bridge.cli import _main

    entered: list[str] = []
    cfg = _ROOT / _CONFIG

    def ok_runner(root: Path, run_id: str, recipe: dict[str, object], policy: object,
                  clocks: Clocks) -> int:
        entered.append(run_id)
        return 0

    good = (NOW + timedelta(seconds=config.WALL_SECONDS - 60)).isoformat().replace('+00:00', 'Z')
    assert _main(['run', '--config', str(cfg), '--root', str(tmp_path), '--run-id', config.RUN_ID,
                  '--deadline-utc', good], prog=config.METHOD, recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=lambda: clocks(),
                 runner=ok_runner) == 0
    assert entered == [config.RUN_ID]
    bad = (NOW + timedelta(seconds=config.WALL_SECONDS + 300)).isoformat().replace('+00:00', 'Z')
    entered.clear()
    assert _main(['run', '--config', str(cfg), '--root', str(tmp_path), '--run-id', config.RUN_ID,
                  '--deadline-utc', bad], prog=config.METHOD, recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=lambda: clocks(),
                 runner=ok_runner) == 2
    assert not entered


def test_training_run_rejects_non18_gate_before_entry() -> None:
    with pytest.raises(ValueError, match='invalid public gate count'):
        training.run(Mock(), Mock(), {}, kat_blocks=17, gate=forbidden, make_panels=forbidden,
                     make_predictor=forbidden, make_engine=forbidden)


def test_production_delegates_to_runtime_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config.GPU_UUID)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', config.CUBLAS_WORKSPACE_CONFIG)
    device = {'logical_device': config.GPU_DEVICE, 'physical_gpu_index': 0,
              'uuid': config.GPU_UUID, 'name': config.GPU_NAME, 'total_bytes': 1,
              'visible_count': 1, 'free_bytes': config.GPU_FREE_BYTES}
    runtime_device = Mock(return_value=device)
    configure = Mock(return_value={'device': config.GPU_DEVICE})
    start_run = Mock()
    monkeypatch.setattr(runtime, 'device', runtime_device)
    monkeypatch.setattr(runtime, 'configure', configure)
    monkeypatch.setattr(training, 'run', start_run)
    summary: dict[str, object] = {}
    training.production(Mock(), Mock(), summary)
    assert summary == {'phase': 'RUNTIME', 'device': device, 'runtime': {'device': 'cuda:0'}}
    configure.assert_called_once_with(torch.device(config.GPU_DEVICE))
    start_run.assert_called_once()
    runtime_device.assert_called_once_with()
    runtime_device.side_effect = ValueError('unexpected GPU identity')
    with pytest.raises(ValueError, match='unexpected GPU identity'):
        training.production(Mock(), Mock(), {})
    configure.assert_called_once()


# ================================================================ 11. science


@pytest.mark.science
def test_science_real_kat_wordresnet_and_frozen_inverse_lstm() -> None:
    """Run real KAT (18 blocks), real WordResNet(2) and real frozen InverseSkinnyLSTM."""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(
        str(_ROOT / n) for n in ('src', 'plugins', 'tests'))}
    result = subprocess.run(
        [sys.executable, '-B', str(Path(__file__).resolve()), '--public-science'],
        cwd=_ROOT, env=env, capture_output=True, text=True, timeout=300, check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert 'public_kat_blocks=18; optimizer_updates=0' in result.stdout
    assert 'wordresnet_parameters=85025; rmsprop_updates=6' in result.stdout
    assert 'STAGEB2_PUBLIC_OK' in result.stdout


def _run_standalone_science() -> None:
    """Real public KAT (18 blocks), real WordResNet(2), real frozen InverseSkinnyLSTM."""
    import tempfile

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw_keys = bytes((i * 29 + 11) % 256 for i in range(80))
        key_dir = root / 'archive'
        key_dir.mkdir(mode=0o700)
        key_file = key_dir / 'keys.bin'
        key_file.write_bytes(raw_keys)
        key_file.chmod(0o600)
        key_archive_sha = sha256(raw_keys).hexdigest()
        os.environ[config.KEY_ARCHIVE_ENV] = str(key_file)
        os.environ[config.KEY_ARCHIVE_SHA_ENV] = key_archive_sha
        orig_sha = config.KEY_ARCHIVE_SHA256
        config.KEY_ARCHIVE_SHA256 = key_archive_sha
        try:
            # 1. Real public KAT: 18 blocks, no key archive read.
            m_kat = meter(cap=18)
            assert data.verify_public(m_kat) == 18
            counts(m_kat, 18, 18)
            print('public_kat_blocks=18; optimizer_updates=0')

            # 2. Real frozen InverseSkinnyLSTM checkpoint matching the production descriptor.
            from cipher_lab_plugins.direct_block.cube_compare import checkpoint as _ckpt

            key, key_sha = data.read_key('k01')
            slot = config.PREDICTOR_SLOTS['k01']
            network = inverse_model.build(config.INIT_SEED)
            desc = skinny_r8_inv_pred.identity.descriptor(
                slot, key_sha256=key_sha, source_sha256=config.PREDICTOR_SOURCE_SHA256)
            raw_ckpt = _ckpt.dump(network, identity=skinny_r8_inv_pred.identity.literal(desc),
                                  max_bytes=config.CHECKPOINT_BYTES)
            # The frozen archive size pinned in config must match the real dump exactly.
            assert len(raw_ckpt) == 4_727_045 == config.PREDICTOR_BYTES
            folder = root / 'frozen'
            folder.mkdir()
            (folder / f'{slot}.pt').write_bytes(raw_ckpt)
            config.PREDICTOR_BYTES = len(raw_ckpt)
            config.PREDICTOR_SHA256 = dict.fromkeys(
                config.KEY_IDS, sha256(raw_ckpt).hexdigest())
            os.environ[config.MODEL_ARCHIVE_ENV] = str(folder)
            predict = runtime.load_predictor_for('k01', torch.device('cpu'))

            # 3. Real unmix + real peel on real C_8 under a synthetic key.
            words = data._key_words(key)
            rng = np.random.default_rng(7)
            points = rng.integers(0, 2**64, size=64, dtype=np.uint64)
            s7 = skinny._crypt_batch(points, words, 0, 7)
            c8 = skinny._crypt_batch(s7, words, 7, 8)
            assert np.array_equal(data.public_unmix(c8) & np.uint64(0xFFFFFFFF),
                                  s7 & np.uint64(0xFFFFFFFF))
            frozen = predict(base._binary(c8).astype(np.float32))
            assert frozen.shape == (64, 64) and frozen.dtype == np.float32
            assert np.isfinite(frozen).all()

            config.SPLIT_ROWS = dict(ROWS)
            config.EPOCHS = 2
            config.BATCH_SIZE = 4
            provider = data._production(meter(), 'k01', predict, sizes=ROWS, chunk=16,
                                        batch=16, pack_rows=16)
            provider.prepare('train')
            peel = cast(dict[str, dict[str, int]], provider.audit['peel_exact_blocks'])['train']
            assert peel['total_blocks'] == 20 and 0 <= peel['exact_blocks'] <= 20
            assert peel['exact_blocks'] == peel['half0_exact'] + peel['half1_exact']
            assert 0 <= peel['both_exact_pairs'] <= min(peel['half0_exact'], peel['half1_exact'])
            print(f'peel_exact_blocks_train={peel}')

            # 4. Real WordResNet(2): 85,025 parameters, full expected RMSprop updates + restore.
            arm: dict[str, object] = {}
            engine = runtime.make_engine(torch.device('cpu'), 'k01-peeled-pred-r7', arm)
            assert arm['parameters'] == 85_025 == config.PARAMETERS
            panel = provider.panel('train', 'peeled-pred-r7')
            x, y = panel.batch(np.arange(8, dtype=np.intp))
            assert x.shape == (8, 128) and x.dtype == np.float32 and y.shape == (8, 1)
            for _ in range(config.steps_per_fit(ROWS['train'])):
                loss = engine.train_forward(x)(y)
                assert loss is not None and loss >= 0.
                engine.update()
            dumped = engine.dump()
            assert 0 < len(dumped) <= config.CHECKPOINT_BYTES
            engine.restore(dumped)
            out = engine.predict(x)
            assert out.shape == (8, 1) and np.isfinite(out).all()
            steps = config.steps_per_fit(ROWS['train'])
            print(f'wordresnet_parameters=85025; rmsprop_updates={steps}')
            print('STAGEB2_PUBLIC_OK')
        finally:
            config.KEY_ARCHIVE_SHA256 = orig_sha


if __name__ == '__main__':
    if sys.argv[1:] != ['--public-science']:
        raise SystemExit('expected --public-science')
    _run_standalone_science()
    raise SystemExit(0)


if __name__ == '__main__':  # pragma: no cover
    raise SystemExit('run under pytest')
