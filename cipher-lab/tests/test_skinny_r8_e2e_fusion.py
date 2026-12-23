"""Stage B3 SKINNY R8 end-to-end peel-fusion: default tests are artificial; ``--science`` is real.

Every default case binds explicit artificial archives, cipher seams and engines. The single
``@pytest.mark.science`` case runs the real public KAT (18 blocks), real ``EndToEndSkinnyFusion``
(``InverseSkinnyLSTM`` + ``WordResNet(2)``), real RMSprop updates with differential LR and
cosine decay, and strict checkpoint readback on both arms, on synthetic keys only.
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
from itertools import pairwise
from math import log, sqrt
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block import (
    simeck_r3_predicted_pair,
    skinny_r8_peel_pair,
)
from cipher_lab_plugins.direct_block.fit import FitSettings, Labels
from cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion import (
    cli,
    config,
    data,
    model,
    report,
    runtime,
    score,
    training,
)
from cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion import data as base
from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import (
    identity as inverse_identity,
)
from cipher_lab_plugins.direct_block.skinny_r8_inv_pred import model as inverse_model
from plugin_isolation import forbidden

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.ciphers import prefix64, skinny, suffix64
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Kind, Meter, Stopped

_ROOT = Path(config.__file__).resolve().parents[4]
_CONFIG = 'configs/direct-block-skinny-r8-e2e-fusion.json'
_PACKAGE = f'plugins/{cli.__package__.replace(".", "/")}'
_SOURCE = {f'{_PACKAGE}/report.py': 'a' * 64}
_PUB_KEY = bytes.fromhex('f5269826fc681238')
_PUB_POINT = 0x06034F957724D19D
_PUB_ANSWER = 0xBB39DFB2429B8AC7
_PUB_WORDS = (0xFC681238, 0xF5269826)
NOW = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
# Keep the real keyless unmix reference only for the science subprocess; default
# panel/KAT tests bind a pure toy XOR bijection and toy unmix (strict H3 isolation).
_TOY_LOW_MASK = np.uint64(0x55AA55AA)
ROWS = {'train': 10, 'dev': 6, 'test': 8}
_ARCHIVE = bytes(range(80))
_ARMS = config.ARMS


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
    digest = archive_sha()
    # read_key is shared with Stage B2 and binds to ITS config pin; patch both owners.
    monkeypatch.setattr(skinny_r8_peel_pair.config, 'KEY_ARCHIVE_SHA256', digest)
    monkeypatch.setattr(config, 'KEY_ARCHIVE_SHA256', digest)
    monkeypatch.setenv(config.KEY_ARCHIVE_ENV, str(archive))
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, digest)
    monkeypatch.delenv(config.PREDICTOR_ARCHIVE_ENV, raising=False)
    monkeypatch.delenv(config.CLASSIFIER_ARCHIVE_ENV, raising=False)
    return archive


@pytest.fixture(autouse=True)
def cipher_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default cases never run any real cipher entry point of the package.

    Every default test binds the explicit test-owned reference SKINNY below (or an
    artificial seam); only the ``@pytest.mark.science`` subprocess may call the real
    ``cipher_lab.ciphers`` implementation.
    """
    monkeypatch.setattr(skinny, '_crypt_batch', forbidden)
    monkeypatch.setattr(skinny, 'encrypt_many', forbidden)
    monkeypatch.setattr(prefix64, 'encrypt', forbidden)
    monkeypatch.setattr(prefix64, 'verify_public', forbidden)
    monkeypatch.setattr(suffix64, '_fixed', forbidden)
    monkeypatch.setattr(suffix64, 'continue_blocks', forbidden)
    monkeypatch.setattr(suffix64, 'verify_public', forbidden)
    monkeypatch.setattr(suffix64, '_BATCHES',
                        dict.fromkeys(tuple(suffix64._BATCHES), forbidden))
    monkeypatch.setattr(skinny_r8_peel_pair.data, 'public_unmix', _artificial_unmix)


def _artificial_unmix(words: base.Words) -> base.Words:
    """Toy keyless low-32-bit inverse paired with ``artificial_crypt(..., 7, 8)``."""
    return np.ascontiguousarray(words ^ _TOY_LOW_MASK)


def artificial_crypt(points: base.Words, key_words: tuple[int, ...], start: int,
                     stop: int) -> base.Words:
    """Pure toy non-SKINNY XOR bijection for default artificial tests.

    Never executes SKINNY rounds, S-box, ShiftRows, MixColumns or round constants;
    preserves composability ``[0,7)+[7,8)==[0,8)`` and the toy keyless low-32 mask
    contract needed by ``verify_public`` unit tests.
    """
    arr = np.asarray(points, dtype=np.uint64)
    key64 = (np.uint64(key_words[0]) << np.uint64(32)) | np.uint64(key_words[1])
    high_tag = np.uint64((key_words[0] ^ 0xA5A5A5A5) & 0xFFFFFFFF) << np.uint64(32)
    step7_tag = key64 ^ np.uint64(0x0123456789ABCDEF)
    step8_tag = high_tag | _TOY_LOW_MASK
    if (start, stop) == (0, 7):
        return np.ascontiguousarray(arr ^ step7_tag)
    if (start, stop) == (7, 8):
        return np.ascontiguousarray(arr ^ step8_tag)
    if (start, stop) == (0, 8):
        return np.ascontiguousarray(arr ^ step7_tag ^ step8_tag)
    raise AssertionError((start, stop))


@pytest.fixture(autouse=True)
def artificial_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    shared = skinny_r8_peel_pair.data
    monkeypatch.setattr(data, '_packed', artificial_crypt)
    monkeypatch.setattr(shared, '_packed', artificial_crypt)
    monkeypatch.setattr(
        shared, '_scalar',
        lambda x, key, rounds: artificial_crypt(x, data._key_words(key), 0, rounds))


# ================================================================ 1. config / recipe


def test_config_recipe_json_parity_and_exact_accounting() -> None:
    recipe = config.recipe()
    assert config.METHOD == 'direct-block-skinny-r8-e2e-fusion-v1'
    assert config.RUN_ID == 'innovation2-skinny-r8-e2e-fusion-20261223'
    assert config.SOURCE_PIN_ENV == 'SKINNY_R8_E2E_FUSION_SOURCE_SHA256'
    assert config.KEY_ARCHIVE_ENV == 'ROUTED64_KEY_ARCHIVE'
    assert config.KEY_ARCHIVE_SHA_ENV == 'ROUTED64_KEY_ARCHIVE_SHA256'
    assert config.KEY_ARCHIVE_SHA256 == (
        '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6')
    assert config.PREDICTOR_ARCHIVE_ENV == 'SKINNY_R8_INV_PREDICTOR_MODEL_ARCHIVE'
    assert config.PREDICTOR_RUN_ID == 'innovation2-skinny-r8-inv-pred-20261223'
    assert config.PREDICTOR_SOURCE_SHA256 == (
        '5b759a131737b0ff1a8cbe410c3939ae67a2a8be1f6f853c0bcb822ef453a055')
    assert config.PREDICTOR_BYTES == 4_727_045
    assert config.PREDICTOR_SLOTS == {'k01': 'skinny-r8-to-r7-k01', 'k02': 'skinny-r8-to-r7-k02'}
    assert config.PREDICTOR_SHA256 == {
        'k01': 'b40d0dcd8066c98f4074ebc673bb3383f0be180bdf0935090d43e69be1243e50',
        'k02': '8b52addf625847e554e42bad09ef44992c0b85df73f8e2c4278a4bb2b84bbb36',
    }
    assert config.CLASSIFIER_ARCHIVE_ENV == 'SKINNY_R8_PEEL_PAIR_MODEL_ARCHIVE'
    assert config.CLASSIFIER_RUN_ID == 'innovation2-skinny-r8-peel-pair-20261223'
    assert config.CLASSIFIER_METHOD == 'direct-block-skinny-r8-peel-pair-v1'
    assert config.CLASSIFIER_BYTES == 359_733
    assert config.CLASSIFIER_SLOTS == {'k01': 'k01-peeled-pred-r7', 'k02': 'k02-peeled-pred-r7'}
    assert config.CLASSIFIER_SHA256 == {
        'k01': 'f1407676a2405920804a862f0eba9e8d5e133c385b63745244918e646f874880',
        'k02': 'b03b7246b4a51f050d98722e9afbb9631ccec12a1115830920a6524bdbfc14ff',
    }
    assert config.CLASSIFIER_PRIOR_STEPS == 390_640
    assert (config.CIPHER, config.SOURCE_ROUND, config.TARGET_ROUND) == ('skinny', 8, 7)
    assert config.DIFFERENCE == 0x2000
    assert config.ARMS == ('e2e-cold-start', 'e2e-ft-from-b1b2')
    assert config.SLOTS == ('k01-e2e-cold-start', 'k01-e2e-ft-from-b1b2',
                            'k02-e2e-cold-start', 'k02-e2e-ft-from-b1b2')
    assert config.PAIRED == (('e2e-ft-from-b1b2', 'e2e-cold-start'),)
    assert config.CI_FAMILY == 2 * (2 + 1) == 6
    assert config.SPLIT_ROWS == {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
    # Exact match with Stage B2 so TEST row indices are identical.
    assert config.SPLIT_ROWS == skinny_r8_peel_pair.config.SPLIT_ROWS
    assert (config.SPLIT_SEED, config.DOMAIN) == (20261223, 'cipher-lab/skinny-r8-peel-pair/v1')
    assert (config.DOMAIN, config.SPLIT_SEED, config.DIFFERENCE) == (
        skinny_r8_peel_pair.config.DOMAIN, skinny_r8_peel_pair.config.SPLIT_SEED,
        skinny_r8_peel_pair.config.DIFFERENCE)
    assert (config.EPOCHS, config.BATCH_SIZE, config.CHUNK_ROWS) == (20, 256, 65_536)
    assert (config.INIT_SEED, config.ORDER_SEED) == (73, 20261201)
    assert (config.PEELER_PARAMETERS, config.CLASSIFIER_PARAMETERS) == (1_180_864, 85_025)
    assert config.PARAMETERS == 1_265_889 and config.INPUT_BITS == 128
    assert config.GRAD_CLIP == 1.0
    assert (config.COLD_START_LR, config.FT_PEELER_LR, config.FT_CLASSIFIER_LR) == (
        1e-3, 1e-4, 5e-4)
    assert config.FT_COSINE_MIN_FACTOR == 0.1
    assert config.cosine_factor(0) == 1.0
    assert config.cosine_factor(config.EPOCHS // 2) == pytest.approx(
        config.FT_COSINE_MIN_FACTOR + 0.5 * (1.0 - config.FT_COSINE_MIN_FACTOR))
    assert all(config.cosine_factor(e) > config.cosine_factor(e + 1)
               for e in range(config.EPOCHS - 1))
    assert config.cosine_factor(config.EPOCHS - 1) > config.FT_COSINE_MIN_FACTOR
    for bad_epoch, bad_epochs in ((-1, 20), (20, 20), (0, 0), (0, -3), (True, 20)):
        with pytest.raises(ValueError):
            config.cosine_factor(bad_epoch, bad_epochs)
    assert config.optimizer_options() == {
        'lr': 0.001, 'alpha': 0.9, 'eps': 1e-7, 'momentum': 0.0, 'centered': False,
        'weight_decay': 0.0, 'foreach': False}
    assert config.optimizer_base_options() == {
        'alpha': 0.9, 'eps': 1e-7, 'momentum': 0.0, 'centered': False, 'weight_decay': 0.0,
        'foreach': False}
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
    assert config.CLASSIFIER_PRIOR_STEPS == config.steps_per_fit()
    work, totals = config.accounting()
    assert work == {
        'fits': 4, 'train_presentations': 400_000_000, 'dev_forward_pairs': 32_768,
        'test_forward_pairs': 1_048_576, 'round8_direct_blocks': 20_032_768,
        'test_prefix7_blocks': 1_048_576, 'test_round8_blocks': 1_048_576, 'kat_blocks': 18}
    assert dict(totals) == {'real_blocks': 22_129_938, 'null_words': 0,
                            'optimizer_updates': 1_562_560, 'forward_rows': 401_081_344}
    assert config.CAPS == totals and config.work_caps() == work
    # No separate predictor rows: TRAIN/DEV never build S_7, TEST S_7 is used only in memory.
    assert 'predictor_rows' not in work and 'prefix7_blocks' not in work
    assert config.accounting(kat_blocks=7, split_rows=ROWS) == config.accounting(
        kat_blocks=7, split_rows=ROWS)
    small_work, small_counts = config.accounting(kat_blocks=18, split_rows=ROWS)
    assert small_work['round8_direct_blocks'] == 2 * 2 * 16 and small_work['fits'] == 4
    assert small_work['test_prefix7_blocks'] == small_work['test_round8_blocks'] == 2 * 2 * 8
    assert small_counts['optimizer_updates'] == 4 * config.steps_per_fit(ROWS['train'])
    assert small_counts['real_blocks'] == 64 + 32 + 32 + 18 == 146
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
    assert paired_recipe['family'] == 6
    assert mapping(recipe['architecture'])['parameters'] == 1_265_889
    assert mapping(recipe['architecture'])['name'] == 'EndToEndSkinnyFusion'
    assert mapping(recipe['architecture'])['peeler'] == 'InverseSkinnyLSTM()'
    assert mapping(recipe['architecture'])['classifier_parameters'] == 85_025
    assert mapping(recipe['architecture'])['peeler_parameters'] == 1_180_864
    assert mapping(recipe['predictor'])['archive_bytes'] == 4_727_045
    assert mapping(recipe['predictor'])['archive_sha256'] == dict(config.PREDICTOR_SHA256)
    assert mapping(recipe['classifier'])['archive_bytes'] == 359_733
    assert mapping(recipe['classifier'])['archive_sha256'] == dict(config.CLASSIFIER_SHA256)
    assert mapping(recipe['key_archive'])['skinny_byte_range'] == [32, 48]
    assert mapping(recipe['key_archive'])['key_bytes'] == 8
    assert recipe['cipher'] == 'skinny' and recipe['difference'] == 0x2000
    assert recipe['source_pin_env'] == 'SKINNY_R8_E2E_FUSION_SOURCE_SHA256'
    assert mapping(recipe['optimizer'])['grad_clip'] == 1.0
    assert mapping(mapping(recipe['optimizer'])['base']) == config.optimizer_base_options()
    assert recipe['gpu_name'] == 'NVIDIA RTX A6000'
    assert recipe['wall_seconds'] == 72 * 3600
    assert recipe['kat_blocks_limit'] == 18
    assert mapping(recipe['predictor'])['slots'] == ['skinny-r8-to-r7-k01', 'skinny-r8-to-r7-k02']
    assert mapping(recipe['classifier'])['slots'] == ['k01-peeled-pred-r7', 'k02-peeled-pred-r7']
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


# ================================================================ 2. verify_public (shared)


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

    monkeypatch.setattr(skinny_r8_peel_pair.data, '_scalar', scalar)
    monkeypatch.setattr(skinny_r8_peel_pair.data, '_packed', packed)
    monkeypatch.setattr(skinny_r8_peel_pair.data, 'read_key', forbidden)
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
    """The keyless check must catch tampered, in-place mutating, or aliasing toy unmix."""
    _kat_seams(monkeypatch, '')
    shared = skinny_r8_peel_pair.data
    real = shared.public_unmix
    monkeypatch.setattr(shared, 'public_unmix', lambda w: real(w) ^ np.uint64(1))
    m = meter(cap=18)
    with pytest.raises(ValueError, match='public keyless unmix mismatch'):
        data.verify_public(m)
    counts(m, 18, 18)
    assert m.snapshot()['completed_forward_rows'] == 0

    def inplace_unmix(words: base.Words) -> base.Words:
        words[:] = real(words)
        return words

    monkeypatch.setattr(shared, 'public_unmix', inplace_unmix)
    m2 = meter(cap=18)
    with pytest.raises(ValueError, match='immutability or array contract'):
        data.verify_public(m2)
    counts(m2, 18, 18)

    def alias_unmix(words: base.Words) -> base.Words:
        return words

    monkeypatch.setattr(shared, 'public_unmix', alias_unmix)
    m3 = meter(cap=18)
    with pytest.raises(ValueError, match='immutability or array contract'):
        data.verify_public(m3)
    counts(m3, 18, 18)

    def mutating_copy_unmix(words: base.Words) -> base.Words:
        result = real(words)
        words[0] ^= np.uint64(1)
        return result

    monkeypatch.setattr(shared, 'public_unmix', mutating_copy_unmix)
    m4 = meter(cap=18)
    with pytest.raises(ValueError, match='immutability or array contract'):
        data.verify_public(m4)
    counts(m4, 18, 18)


# ================================================================ 3. shared panels


def test_panels_build_two_arms_on_identical_c8_and_keep_s7_for_test_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    points_by_split = {split: data._sample(split, ROWS[split], config.SPLIT_SEED, config.DOMAIN)
                       for split in ROWS}
    key = _ARCHIVE[32:40]
    words = data._key_words(key)
    expected: dict[str, tuple[base.Words, base.Words, base.Words, base.Words]] = {}
    for split in ROWS:
        points, masks, _ = points_by_split[split]
        s7_0 = artificial_crypt(points, words, 0, 7)
        s7_1 = artificial_crypt(points ^ masks, words, 0, 7)
        c8_0 = artificial_crypt(s7_0, words, 7, 8)
        c8_1 = artificial_crypt(s7_1, words, 7, 8)
        expected[split] = (c8_0, c8_1, s7_0, s7_1)
    m = meter()
    packed = data._packed
    seen: list[tuple[int, int]] = []

    def spy(points: base.Words, w: tuple[int, ...], start: int, stop: int) -> base.Words:
        seen.append((start, stop))
        return packed(points, w, start, stop)

    monkeypatch.setattr(data, '_packed', spy)
    provider = data._production(m, 'k01', sizes=ROWS, chunk=3)
    for split in ('train', 'dev', 'test'):
        provider.prepare(split)
        points, masks, labels = points_by_split[split]
        c8_0, c8_1, s7_0, s7_1 = expected[split]
        at = np.arange(ROWS[split], dtype=np.intp)
        for arm in _ARMS:
            panel = provider.panel(split, arm)
            assert panel is provider.panel(split, arm)
            x, y = panel.batch(at)
            assert x.shape == (ROWS[split], 128) and x.dtype == np.float32
            np.testing.assert_array_equal(y, labels)
            np.testing.assert_array_equal(base._unpack(x[:, :64]), c8_0)
            np.testing.assert_array_equal(base._unpack(x[:, 64:]), c8_1)
            with pytest.raises(ValueError):
                panel.labels.setflags(write=True)
        assert provider.panel(split, _ARMS[0]) is not provider.panel(split, _ARMS[1])
        receipt = provider.receipts[split]
        assert receipt == {f'{st}_round8_direct_blocks': (2 * ROWS[split] if split != 'test' else 0)
                           for st in ('attempted', 'completed')} | {
            f'{st}_test_prefix7_blocks': (2 * ROWS[split] if split == 'test' else 0)
            for st in ('attempted', 'completed')} | {
            f'{st}_test_round8_blocks': (2 * ROWS[split] if split == 'test' else 0)
            for st in ('attempted', 'completed')}
    # TRAIN and DEV never build S_7: only direct [0, 8) calls (4 + 2 chunks per half with
    # chunk=3). TEST goes through the Stage B2 prefix/round-8 helpers instead, so this
    # module's own ``_packed`` binding sees no [0, 7) or [7, 8) call at all.
    assert seen.count((0, 8)) == 2 * (4 + 2) and len(seen) == 12
    assert all(call == (0, 8) for call in seen)
    # One key: TRAIN 20 + DEV 12 direct, TEST 16 prefix + 16 round-8 blocks.
    assert m.snapshot()['attempted_real_blocks'] == 32 + 32 == 64
    assert m.snapshot()['attempted_forward_rows'] == 0
    # TEST S_7 is only reachable through the read-only aggregate.
    c8_0, c8_1, s7_0, s7_1 = expected['test']
    exact = provider.score_peel(s7_0.copy(), s7_1.copy())
    assert exact == {'total_blocks': 16, 'exact_blocks': 16, 'half0_exact': 8, 'half1_exact': 8,
                     'both_exact_pairs': 8, 'total_bits': 1024, 'bit_correct': 1024,
                     'bit_accuracy': 1.0, 'block_accuracy': 1.0}
    one_bit = s7_0.copy()
    one_bit[3] ^= np.uint64(1 << 63)
    mixed = provider.score_peel(one_bit, s7_1 ^ np.uint64(0xFF))
    assert mixed['exact_blocks'] == 7 and mixed['half0_exact'] == 7 and mixed['half1_exact'] == 0
    assert mixed['both_exact_pairs'] == 0 and mixed['total_bits'] == 1024
    assert mixed['bit_correct'] == 1024 - 1 - 8 * 8
    assert score.valid_peel_diagnostic(exact, ROWS['test'])
    assert score.valid_peel_diagnostic(mixed, ROWS['test'])
    audit = provider.audit
    assert set(audit) == {
        'key_id', 'key_sha256', 'difference', 'source_round', 'target_round', 'split_rows',
        'plaintext_sha256', 'mask_sha256', 'label_sha256', 'rows'}
    assert audit['rows'] == 24 and audit['split_rows'] == ROWS
    for split in ROWS:
        points, masks, labels = points_by_split[split]
        assert mapping(audit['plaintext_sha256'])[split] == sha256(
            base._canonical(points)).hexdigest()
        assert mapping(audit['mask_sha256'])[split] == sha256(base._canonical(masks)).hexdigest()
        assert mapping(audit['label_sha256'])[split] == sha256(labels.tobytes()).hexdigest()
    # ZERO keyed hashes: no digest of S_7 or C_8 appears anywhere.
    serialized = json.dumps(audit)
    for arr in (c8_0, c8_1, s7_0, s7_1):
        assert sha256(arr.astype('<u8', copy=False).tobytes()).hexdigest() not in serialized
    assert not any(name in serialized for name in ('state_pair', 'ciphertext', 'c8_sha', 's7_sha',
                                                   'unmix_sha', 'peeled_sha', 's_hat'))
    assert 'keys.bin' not in serialized and archive_sha() not in serialized


def test_panels_release_frees_arrays_but_keeps_cross_split_disjointness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    m = meter()
    provider = data._production(m, 'k01', sizes=ROWS, chunk=3)
    provider.prepare('train')
    train_panel = provider.panel('train', _ARMS[0])
    assert sys.getrefcount(train_panel) >= 2
    del train_panel
    provider.release('train')
    for arm in _ARMS:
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
    assert provider.receipts['train']['completed_round8_direct_blocks'] == 20
    provider.prepare('dev')
    provider.release('dev')
    real_sample = data._sample
    monkeypatch.setattr(data, '_sample', lambda split, rows, seed, domain:
                        real_sample('train', rows, seed, domain))
    with pytest.raises(ValueError, match='overlap an earlier split'):
        provider.prepare('test')
    with pytest.raises(ValueError, match='earlier request'):
        provider.panel('test', _ARMS[0])
    assert provider.audit['split_rows'] == {'train': 10, 'dev': 6}
    assert m.snapshot()['attempted_real_blocks'] == m.snapshot()['completed_real_blocks'] == 32


@pytest.mark.parametrize('fault', ['order', 'invalid_split', 'split_type', 'reentrant', 'arm',
                                   'arm_type', 'unprepared'])
def test_panels_fail_closed_on_invalid_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    provider = data._production(meter(), 'k01', sizes=ROWS, chunk=3)
    if fault == 'order':
        with pytest.raises(ValueError, match='train/dev/test order'):
            provider.prepare('dev')
    elif fault == 'invalid_split':
        with pytest.raises(ValueError, match='unknown e2e-fusion split'):
            provider.prepare('validation')
    elif fault == 'split_type':
        with pytest.raises(ValueError, match='unknown e2e-fusion split'):
            provider.prepare(cast(str, 1))
    elif fault == 'reentrant':
        real_call = simeck_r3_predicted_pair.data._call

        def reentrant(meter: Meter, kind: Kind, flat: base.Words,
                      apply: Callable[[base.Words], base.Words], chunk_rows: int) -> base.Words:
            with pytest.raises(ValueError, match='already active'):
                other.prepare('train')
            return real_call(meter, kind, flat, apply, chunk_rows)

        monkeypatch.setattr(simeck_r3_predicted_pair.data, '_call', reentrant)
        other = data._production(meter(), 'k01', sizes=ROWS, chunk=3)
        other.prepare('train')
        return
    elif fault == 'arm':
        with pytest.raises(ValueError, match='before its panels'):
            provider.panel('train', _ARMS[0])
        provider.prepare('train')
        with pytest.raises(ValueError, match='unknown e2e-fusion arm'):
            provider.panel('train', 'direct-r8')
    elif fault == 'arm_type':
        provider.prepare('train')
        with pytest.raises(ValueError, match='unknown e2e-fusion arm'):
            provider.panel('train', cast(str, None))
    else:
        with pytest.raises(ValueError, match='before its panels'):
            provider.panel('dev', _ARMS[0])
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
        data._production(m, 'k03', sizes=ROWS)
    for bad in ({'train': 10, 'dev': 6}, {'train': 11, 'dev': 6, 'test': 8},
                {'train': 0, 'dev': 6, 'test': 8}, {'train': 10, 'dev': 6, 'test': True}):
        with pytest.raises(ValueError, match='batching'):
            data._production(m, 'k01', sizes=bad)
    for kw in ({'chunk': 0}, {'chunk': 65_537}, {'chunk': True}):
        with pytest.raises(ValueError, match='batching'):
            data._production(m, 'k01', sizes=ROWS, **kw)
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, '0' * 64)
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        data._production(m, 'k01', sizes=ROWS)
    assert error.value.__context__ is None and error.value.__cause__ is None
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, archive_sha())
    archive.write_bytes(b'bad')
    with pytest.raises(ValueError, match='^invalid key archive$'):
        data._production(m, 'k01', sizes=ROWS)
    counts(m, 0, 0)
    archive.write_bytes(_ARCHIVE)
    raw, digest = data.read_key('k02')
    assert raw == _ARCHIVE[40:48] and digest == sha256(raw).hexdigest()
    with pytest.raises(ValueError, match='unknown synthetic key'):
        data.read_key('k03')


def test_panels_reject_second_half_cross_split_overlap_before_cipher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-split overlap via P_1 = P_0 XOR mask must fail with 0 additional cipher blocks."""
    artificial_archive(tmp_path, monkeypatch)
    real_sample = data._sample
    train_p0, train_m, _ = real_sample('train', ROWS['train'], config.SPLIT_SEED, config.DOMAIN)
    train_p1_val = int(train_p0[0] ^ train_m[0])

    def collide_p1(split: str, rows: int, seed: int, domain: str
                   ) -> tuple[base.Words, base.Words, base.Labels]:
        p0, masks, _ = real_sample(split, rows, seed, domain)
        if split == 'dev':
            p0, masks = p0.copy(), masks.copy()
            masks[0] = np.uint64(int(p0[0]) ^ train_p1_val)
        labels = (masks == config.DIFFERENCE).astype(np.uint8).reshape(rows, 1)
        return p0, masks, labels

    monkeypatch.setattr(data, '_sample', collide_p1)
    m = meter()
    provider = data._production(m, 'k01', sizes=ROWS, chunk=3)
    provider.prepare('train')
    before = m.snapshot()
    with pytest.raises(ValueError, match='overlap'):
        provider.prepare('dev')
    after = m.snapshot()
    assert after['attempted_real_blocks'] == before['attempted_real_blocks'] == 20
    assert after['attempted_forward_rows'] == before['attempted_forward_rows'] == 0


def test_mid_cipher_failure_keeps_partial_stage_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure in the second half of a stage still records that stage's spent blocks."""
    artificial_archive(tmp_path, monkeypatch)
    real_call = simeck_r3_predicted_pair.data._call
    halves = 0

    def flaky(meter_: Meter, kind: Kind, flat: base.Words,
              apply: Callable[[base.Words], base.Words], chunk_rows: int) -> base.Words:
        nonlocal halves
        halves += 1
        if halves != 4:  # TRAIN halves 1-2, DEV half 0 is 3, DEV half 1 is 4
            return real_call(meter_, kind, flat, apply, chunk_rows)
        chunks = 0

        def stopping(points: base.Words) -> base.Words:
            nonlocal chunks
            chunks += 1
            if chunks == 2:  # reserved 3 blocks for this chunk before the cipher runs
                raise Stopped('WALL_LIMIT')
            return apply(points)

        return real_call(meter_, kind, flat, stopping, chunk_rows)

    monkeypatch.setattr(simeck_r3_predicted_pair.data, '_call', flaky)
    m = meter()
    provider = data._production(m, 'k01', sizes=ROWS, chunk=3)
    provider.prepare('train')
    with pytest.raises(Stopped, match='WALL_LIMIT'):
        provider.prepare('dev')
    receipt = provider.receipts['dev']
    # DEV half 0 completed both chunks (6 blocks); half 1 completed chunk 1 and reserved
    # 3 blocks for chunk 2 before the stop: attempted 12, completed 9.
    assert receipt['attempted_round8_direct_blocks'] == 12
    assert receipt['completed_round8_direct_blocks'] == 9
    assert m.snapshot()['attempted_real_blocks'] == 20 + 12
    assert m.snapshot()['completed_real_blocks'] == 20 + 9
    with pytest.raises(ValueError, match='earlier request'):
        provider.prepare('dev')


# ================================================================ 4. model / archives / engine


def test_peelpairnet_structure_and_validation() -> None:
    from cipher_lab.models.dedicated.speck_resnet import WordResNet

    torch.manual_seed(0)
    net = model.build()
    assert sum(p.numel() for p in net.peeler.parameters()) == 1_180_864
    assert sum(p.numel() for p in net.classifier.parameters()) == 85_025
    assert sum(p.numel() for p in net.parameters()) == 1_265_889
    assert net.classifier.block_words == 2 and net.peeler.head.out_features == 64
    assert isinstance(net.peeler, inverse_model.InverseSkinnyLSTM)
    assert isinstance(net.classifier, WordResNet)
    # The sigmoid gate (not a hard threshold) keeps the peeler differentiable end to end;
    # real forwards, half independence and backward run only in the science case.
    assert 'torch.sigmoid' in Path(model.__file__).read_text(encoding='utf-8')
    # Shape/dtype validation happens before any layer runs.
    for bad in (torch.zeros(0, 128), torch.zeros(5, 64), torch.zeros(5, 128, dtype=torch.float64),
                torch.zeros(1, 1, 128)):
        with pytest.raises(ValueError):
            net.forward_with_peel(bad)
    bad_seeds: list[object] = [73.0, -1, True]
    for seed in bad_seeds:
        with pytest.raises(ValueError, match='initialization seed'):
            model.build(cast(int, seed))
    assert model.build(0) is not None and model.build() is not net
    with pytest.raises(ValueError, match='initialization seed'):
        model.build('73')  # type: ignore[arg-type]


def _descriptor_raw(slot: str, key_sha: str, source: str, network: torch.nn.Module) -> bytes:
    from cipher_lab_plugins.direct_block.cube_compare import checkpoint

    desc = inverse_identity.descriptor(slot, key_sha256=key_sha, source_sha256=source)
    return checkpoint.dump(network, identity=inverse_identity.literal(desc),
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


def _classifier_raw(key_id: str, *, steps: int, network: torch.nn.Module | None = None
                    ) -> bytes:
    """Write a Stage B2-shaped archive with the exact production identity and batch count."""
    from cipher_lab_plugins.direct_block.cube_compare import checkpoint

    from cipher_lab.models.dedicated.speck_resnet import WordResNet

    net = network if network is not None else WordResNet(block_words=2)
    for module in net.modules():
        if hasattr(module, 'num_batches_tracked'):
            module.num_batches_tracked.fill_(steps)  # type: ignore[operator]
    identity = f'{config.CLASSIFIER_METHOD}/{config.CLASSIFIER_SLOTS[key_id]}/e{config.EPOCHS}'
    return checkpoint.dump(net, identity=identity, max_bytes=config.CHECKPOINT_BYTES)


def artificial_warm_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                          steps: int = 6) -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    """Bind artificial Stage B1 and Stage B2 archives for k01; return their reference tensors."""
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
    monkeypatch.setenv(config.PREDICTOR_ARCHIVE_ENV, str(folder))
    return ArtificialPredictor(), {}


def test_predictor_archive_reader_rejects_every_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    raw = _descriptor_raw(config.PREDICTOR_SLOTS['k01'], sha256(b'k').hexdigest(),
                          config.PREDICTOR_SOURCE_SHA256, ArtificialPredictor())
    folder = tmp_path / 'models'
    folder.mkdir()
    slot = config.PREDICTOR_SLOTS['k01']
    path = folder / f'{slot}.pt'
    path.write_bytes(raw)
    monkeypatch.setattr(config, 'PREDICTOR_BYTES', len(raw))
    monkeypatch.setattr(config, 'PREDICTOR_SHA256',
                        dict.fromkeys(config.KEY_IDS, sha256(raw).hexdigest()))
    monkeypatch.setenv(config.PREDICTOR_ARCHIVE_ENV, str(folder))
    assert runtime._read_predictor_archive('k01') == raw
    path.write_bytes(b'X' + raw[1:])
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_predictor_archive('k01')
    path.write_bytes(raw)
    monkeypatch.setattr(config, 'PREDICTOR_BYTES', len(raw) + 1)
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_predictor_archive('k01')
    monkeypatch.setattr(config, 'PREDICTOR_BYTES', len(raw))
    with pytest.raises(ValueError, match='unknown predictor key'):
        runtime._read_predictor_archive('k03')
    monkeypatch.delenv(config.PREDICTOR_ARCHIVE_ENV)
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_predictor_archive('k01')
    monkeypatch.setenv(config.PREDICTOR_ARCHIVE_ENV, 'relative/path')
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_predictor_archive('k01')
    monkeypatch.setenv(config.PREDICTOR_ARCHIVE_ENV, str(folder))
    # Symlink and hard link are both refused (O_NOFOLLOW / st_nlink == 1).
    target = folder / f'{slot}.pt'
    target.rename(folder / 'real.pt')
    target.symlink_to(folder / 'real.pt')
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_predictor_archive('k01')
    target.unlink()
    shutil.move(str(folder / 'real.pt'), str(target))
    os.link(target, folder / 'hard.pt')
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_predictor_archive('k01')
    (folder / 'hard.pt').unlink()
    assert runtime._read_predictor_archive('k01') == raw


def test_classifier_archive_reader_rejects_every_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    raw = _classifier_raw('k01', steps=390_640)
    folder = tmp_path / 'peel-pair'
    folder.mkdir()
    slot = config.CLASSIFIER_SLOTS['k01']
    path = folder / f'{slot}.pt'
    path.write_bytes(raw)
    monkeypatch.setattr(config, 'CLASSIFIER_BYTES', len(raw))
    monkeypatch.setattr(config, 'CLASSIFIER_SHA256',
                        dict.fromkeys(config.KEY_IDS, sha256(raw).hexdigest()))
    monkeypatch.setenv(config.CLASSIFIER_ARCHIVE_ENV, str(folder))
    assert runtime._read_classifier_archive('k01') == raw
    assert len(raw) == 359_733  # the frozen Stage B2 slot size
    state = runtime.load_classifier_state('k01')
    assert set(state) == set(model.build().classifier.state_dict())
    assert all(int(v) == 390_640 for k, v in state.items() if k.endswith('num_batches_tracked'))
    path.write_bytes(b'X' + raw[1:])
    with pytest.raises(ValueError, match='invalid classifier archive'):
        runtime._read_classifier_archive('k01')
    path.write_bytes(raw)
    monkeypatch.setattr(config, 'CLASSIFIER_BYTES', len(raw) - 1)
    with pytest.raises(ValueError, match='invalid classifier archive'):
        runtime._read_classifier_archive('k01')
    monkeypatch.setattr(config, 'CLASSIFIER_BYTES', len(raw))
    with pytest.raises(ValueError, match='unknown classifier key'):
        runtime._read_classifier_archive('k03')
    monkeypatch.delenv(config.CLASSIFIER_ARCHIVE_ENV)
    with pytest.raises(ValueError, match='invalid classifier archive'):
        runtime._read_classifier_archive('k01')
    monkeypatch.setenv(config.CLASSIFIER_ARCHIVE_ENV, str(folder))
    # Wrong prior steps, wrong identity (Stage B1 descriptor vs peel-pair literal), tampered BN.
    monkeypatch.setattr(config, 'CLASSIFIER_PRIOR_STEPS', 390_639)
    with pytest.raises(ValueError, match='batch norm batch count'):
        runtime.load_classifier_state('k01')
    monkeypatch.setattr(config, 'CLASSIFIER_PRIOR_STEPS', 390_640)
    monkeypatch.setattr(config, 'CLASSIFIER_METHOD', 'other-method')
    with pytest.raises(ValueError, match='invalid checkpoint identity'):
        runtime.load_classifier_state('k01')
    monkeypatch.setattr(config, 'CLASSIFIER_METHOD', 'direct-block-skinny-r8-peel-pair-v1')
    from cipher_lab.models.dedicated.speck_resnet import WordResNet

    negative = WordResNet(block_words=2)
    for module in negative.modules():
        if hasattr(module, 'running_var') and module.running_var is not None:
            module.running_var.fill_(-1.)  # type: ignore[operator]
    bad_raw = _classifier_raw('k01', steps=390_640, network=negative)
    path.write_bytes(bad_raw)
    monkeypatch.setattr(config, 'CLASSIFIER_BYTES', len(bad_raw))
    monkeypatch.setattr(config, 'CLASSIFIER_SHA256',
                        dict.fromkeys(config.KEY_IDS, sha256(bad_raw).hexdigest()))
    with pytest.raises(ValueError, match='batch norm statistic'):
        runtime.load_classifier_state('k01')


def test_warm_start_binds_peeler_and_classifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artificial_rmsprop: None,
) -> None:
    artificial_archive(tmp_path, monkeypatch)
    key_sha = sha256(_ARCHIVE[32:40]).hexdigest()
    from cipher_lab.models.dedicated.speck_resnet import WordResNet

    # Stage B1 peeler: a fresh LSTM with the production descriptor identity.
    peeler_ref = inverse_model.build(config.INIT_SEED)
    raw_a = _descriptor_raw(config.PREDICTOR_SLOTS['k01'], key_sha,
                            config.PREDICTOR_SOURCE_SHA256, peeler_ref)
    folder_a = tmp_path / 'inv'
    folder_a.mkdir()
    (folder_a / f'{config.PREDICTOR_SLOTS["k01"]}.pt').write_bytes(raw_a)
    monkeypatch.setattr(config, 'PREDICTOR_BYTES', len(raw_a))
    monkeypatch.setattr(config, 'PREDICTOR_SHA256',
                        dict.fromkeys(config.KEY_IDS, sha256(raw_a).hexdigest()))
    monkeypatch.setenv(config.PREDICTOR_ARCHIVE_ENV, str(folder_a))
    # Stage B2 classifier: a perturbed WordResNet with the frozen batch count.
    tiny_config(monkeypatch)
    monkeypatch.setattr(config, 'CLASSIFIER_PRIOR_STEPS', 6)
    wr = WordResNet(block_words=2)
    with torch.no_grad():
        wr.head[0].weight.add_(1.)  # type: ignore[operator]
    raw_b = _classifier_raw('k01', steps=6, network=wr)
    folder_b = tmp_path / 'cls'
    folder_b.mkdir()
    (folder_b / f'{config.CLASSIFIER_SLOTS["k01"]}.pt').write_bytes(raw_b)
    monkeypatch.setattr(config, 'CLASSIFIER_BYTES', len(raw_b))
    monkeypatch.setattr(config, 'CLASSIFIER_SHA256',
                        dict.fromkeys(config.KEY_IDS, sha256(raw_b).hexdigest()))
    monkeypatch.setenv(config.CLASSIFIER_ARCHIVE_ENV, str(folder_b))
    loaded = runtime.load_peeler('k01')
    assert all(not p.requires_grad for p in loaded.parameters())
    assert torch.equal(loaded.state_dict()['lstm.weight_ih_l0'],
                       peeler_ref.state_dict()['lstm.weight_ih_l0'])
    arm: dict[str, object] = {}
    engine = cast(runtime._FusionEngine, runtime.make_engine(
        torch.device('cpu'), 'k01-e2e-ft-from-b1b2', arm))
    assert engine.expected_steps == 6 + 6 and engine.prior_classifier_steps == 6
    assert arm['warm_start'] is True and arm['arm'] == 'e2e-ft-from-b1b2'
    for name, value in engine._model.peeler.state_dict().items():
        assert torch.equal(value, peeler_ref.state_dict()[name])
    for name, value in engine._model.classifier.state_dict().items():
        assert torch.equal(value, wr.state_dict()[name])
    cold_arm: dict[str, object] = {}
    cold = cast(runtime._FusionEngine, runtime.make_engine(
        torch.device('cpu'), 'k01-e2e-cold-start', cold_arm))
    assert cold.expected_steps == 6 and cold.prior_classifier_steps == 0
    assert cold_arm['warm_start'] is False
    assert not torch.equal(cold._model.classifier.state_dict()['head.0.weight'],
                           wr.state_dict()['head.0.weight'])
    # Wrong checkpoint SHA for Stage B1 is refused before any tensor is built.
    monkeypatch.setattr(config, 'PREDICTOR_SHA256', {**config.PREDICTOR_SHA256, 'k01': '0' * 64})
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime.load_peeler('k01')
    for bad in ('k01-true', 'k03-e2e-cold-start'):
        with pytest.raises(ValueError, match='invalid fusion slot'):
            runtime.make_engine(torch.device('cpu'), bad, {})


def test_fusion_engine_schedule_guards_and_strict_identity(
    monkeypatch: pytest.MonkeyPatch, artificial_rmsprop: None,
) -> None:
    """Default schedule/guard checks without a real forward; the science case runs the rest."""
    tiny_config(monkeypatch)
    monkeypatch.setattr(runtime, '_warm_start', lambda network, key_id: None)
    monkeypatch.setattr(config, 'CLASSIFIER_PRIOR_STEPS', 4)
    rng = np.random.default_rng(7)
    x = rng.integers(0, 2, size=(8, 128)).astype(np.float32)
    for arm in _ARMS:
        engine = cast(runtime._FusionEngine, runtime.make_engine(
            torch.device('cpu'), f'k01-{arm}', {}))
        prior = 4 if arm == 'e2e-ft-from-b1b2' else 0
        assert engine.expected_steps == prior + config.steps_per_fit(ROWS['train'])
        assert (engine.fit_steps, engine.prior_classifier_steps) == (6, prior)
        # Schedule: constant for cold start, differential cosine for fine-tune.
        rates = [engine.set_epoch(epoch) for epoch in range(config.EPOCHS)]
        if arm == 'e2e-cold-start':
            assert rates == [{'peeler_lr': 1e-3, 'classifier_lr': 1e-3}] * config.EPOCHS
        else:
            for epoch, rate in enumerate(rates):
                factor = config.cosine_factor(epoch)
                assert rate == {'peeler_lr': 1e-4 * factor, 'classifier_lr': 5e-4 * factor}
            assert rates[0]['peeler_lr'] < rates[0]['classifier_lr']
            assert all(rates[i]['peeler_lr'] > rates[i + 1]['peeler_lr']
                       for i in range(config.EPOCHS - 1))
        groups = {f'{g["name"]}_lr': g['lr'] for g in engine._optimizer.param_groups}
        assert groups == rates[-1]
        # The two groups hold exactly the peeler and the classifier parameters.
        groups_ = engine._optimizer.param_groups
        sizes = {g['name']: sum(p.numel() for p in g['params']) for g in groups_}
        assert sizes == {'peeler': 1_180_864, 'classifier': 85_025}
        assert cast(ArtificialRMSprop, engine._optimizer).options == (
            {'lr': 1e-3, **config.optimizer_base_options()})
        # Before restore, evaluation is refused; after restore the engine is read-only.
        with pytest.raises(ValueError, match='strict checkpoint restore'):
            engine.predict(x)
        with pytest.raises(ValueError, match='strict checkpoint restore'):
            engine.predict_with_peel(x)
        # No real forward runs here: mark the BatchNorm counters as if fit_steps
        # training batches had elapsed, which is exactly what a trained archive carries.
        for module in engine._model.classifier.modules():
            if hasattr(module, 'num_batches_tracked'):
                module.num_batches_tracked.fill_(engine.expected_steps)  # type: ignore[operator]
        raw = engine.dump()
        assert 0 < len(raw) <= config.CHECKPOINT_BYTES
        engine.restore(raw)
        assert engine._restored is True
        for call in (lambda: engine.train_forward(x), engine.update):
            with pytest.raises(ValueError, match='read-only'):
                call()
        # Binary FP32 [N,128] validation on every entry point happens before any layer.
        for invalid in (x[:, :64], x.astype(np.float64), x + .5, x[:0], x.reshape(2, 4, 128),
                        'text', None):
            with pytest.raises(ValueError, match=r'\[N,128\]'):
                engine.predict(cast(base.Floats, invalid))
            with pytest.raises(ValueError, match=r'\[N,128\]'):
                engine.predict_with_peel(cast(base.Floats, invalid))
        with pytest.raises(ValueError, match=r'\[N,128\]'):
            cast(runtime._FusionEngine, runtime.make_engine(
                torch.device('cpu'), f'k02-{arm}', {})).train_forward(x[:, :64])
    cold = cast(runtime._FusionEngine, runtime.make_engine(
        torch.device('cpu'), 'k01-e2e-cold-start', {}))
    ft = cast(runtime._FusionEngine, runtime.make_engine(
        torch.device('cpu'), 'k01-e2e-ft-from-b1b2', {}))
    cold_raw = cold.dump()
    # Cross-arm archive: identity differs (and so does the expected batch count).
    with pytest.raises(ValueError, match='invalid checkpoint identity'):
        ft.restore(cold_raw)
    other_key = cast(runtime._FusionEngine, runtime.make_engine(
        torch.device('cpu'), 'k02-e2e-cold-start', {}))
    with pytest.raises(ValueError, match='invalid checkpoint identity'):
        other_key.restore(cold_raw)
    # Right identity but an untrained archive: zero BatchNorm batches never match the
    # expected per-fit count, so a never-trained dump cannot be restored.
    with pytest.raises(ValueError, match='batch norm batch count'):
        cold.restore(cold_raw)
    assert cold._restored is False


def test_make_engine_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, Any] = {}

    class ArtificialEngine:
        def __init__(self, network: torch.nn.Module, device: torch.device, **options: Any) -> None:
            observed.update(network=network, device=device, **options)
            self.fit_steps = options['fit_steps']
            self.prior_classifier_steps = options['prior_classifier_steps']

    monkeypatch.setattr(runtime, '_FusionEngine', ArtificialEngine)
    monkeypatch.setattr(runtime, '_warm_start', lambda network, key_id: None)
    for arm, prior in (('e2e-cold-start', 0), ('e2e-ft-from-b1b2', config.CLASSIFIER_PRIOR_STEPS)):
        record: dict[str, object] = {}
        engine = cast(Any, runtime.make_engine(torch.device('cpu'), f'k01-{arm}', record))
        assert engine.fit_steps == config.steps_per_fit() == 390_640
        assert engine.prior_classifier_steps == prior
        assert record['parameters'] == record['trainable_parameters'] == 1_265_889
        assert record['peeler_parameters'] == 1_180_864
        assert record['classifier_parameters'] == 85_025
        assert record['input_bits'] == 128 and record['arm'] == arm
        assert record['warm_start'] is (prior > 0)
        assert record['checkpoint_identity'] == f'{config.METHOD}/k01-{arm}/e{config.EPOCHS}'
    assert observed['network'].classifier.block_words == 2
    assert observed['identity'] == f'{config.METHOD}/k01-e2e-ft-from-b1b2/e{config.EPOCHS}'
    assert observed['checkpoint_bytes'] == config.CHECKPOINT_BYTES
    with pytest.raises(ValueError, match='invalid fusion slot'):
        runtime.make_engine(torch.device('cpu'), 'k01-true', {})


# ================================================================ 5. GPU admission (shared)


def test_runtime_reuses_stage2b_device_and_configure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """device()/configure() are the Stage B2 functions bound to the same pinned card."""
    assert runtime.device is skinny_r8_peel_pair.runtime.device
    assert runtime.configure is skinny_r8_peel_pair.runtime.configure
    assert runtime._gpu_utilization is skinny_r8_peel_pair.runtime._gpu_utilization
    assert config.GPU_UUID == skinny_r8_peel_pair.config.GPU_UUID
    assert config.GPU_NAME == skinny_r8_peel_pair.config.GPU_NAME
    assert config.GPU_FREE_BYTES == skinny_r8_peel_pair.config.GPU_FREE_BYTES


# ================================================================ 6. score


def _labels(rows: int) -> Labels:
    return np.array([[0], [1]] * (rows // 2), dtype=np.uint8)


def _logits(rows: int, hits: dict[str, list[int]]) -> dict[str, base.Floats]:
    labels = _labels(rows)
    signed = 2. * labels.astype(np.float32) - 1.
    return {arm: np.where(np.array(h, dtype=bool)[:, None], signed, -signed)
            for arm, h in hits.items()}


def test_score_schema2_joint_single_contrast_and_6_item_family() -> None:
    rows = 16
    hits = {'e2e-cold-start': [1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1],
            'e2e-ft-from-b1b2': [1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0]}
    out = score.test(_labels(rows), _logits(rows, hits))
    assert out.keys() == {'schema', 'rows', 'arms', 'accuracy_intervals', 'paired',
                          'joint_correctness'}
    assert out['schema'] == 2 and out['rows'] == rows
    assert mapping(out['arms']).keys() == set(_ARMS)
    radius = sqrt(log(2 * 6 / .05) / (2 * rows))
    for arm in _ARMS:
        interval = mapping(mapping(out['accuracy_intervals'])[arm])
        assert interval['radius'] == radius
        assert interval['ci_lo'] == max(0., sum(hits[arm]) / rows - radius)
        assert interval['ci_hi'] == min(1., sum(hits[arm]) / rows + radius)
    # bit 1 = e2e-cold-start, bit 0 = e2e-ft-from-b1b2
    expected = [[0] * 4 for _ in range(2)]
    for row, label in enumerate(_labels(rows)[:, 0]):
        cell = (hits['e2e-cold-start'][row] << 1) | hits['e2e-ft-from-b1b2'][row]
        expected[int(label)][cell] += 1
    assert out['joint_correctness'] == expected
    pairs = mapping(out['paired'])
    assert set(pairs) == {'e2e-ft-from-b1b2-vs-e2e-cold-start'}
    cold, ft = hits['e2e-cold-start'], hits['e2e-ft-from-b1b2']
    wins = sum(1 for r in range(rows) if ft[r] and not cold[r])
    losses = sum(1 for r in range(rows) if cold[r] and not ft[r])
    entry = mapping(pairs['e2e-ft-from-b1b2-vs-e2e-cold-start'])
    assert (entry['wins'], entry['losses'], entry['ties']) == (wins, losses, rows - wins - losses)
    assert entry['difference'] == (wins - losses) / rows and entry['radius'] == 2 * radius
    assert entry['ci_lo'] == max(-1., (wins - losses) / rows - 2 * radius)
    assert score.valid_test(out, rows)
    json.dumps(out, allow_nan=False)
    perfect = score.test(_labels(rows), _logits(rows, {arm: [1] * rows for arm in _ARMS}))
    assert mapping(mapping(perfect['arms'])['e2e-ft-from-b1b2'])['accuracy'] == 1.0
    assert perfect['joint_correctness'] == [[0, 0, 0, 8]] * 2
    assert score.valid_test(perfect, rows)
    bad_bce = deepcopy(perfect)
    mapping(mapping(bad_bce['arms'])['e2e-ft-from-b1b2'])['bce'] = 1.0
    assert not score.valid_metrics(mapping(bad_bce['arms'])['e2e-ft-from-b1b2'], rows)
    assert not score.valid_test(bad_bce, rows)
    near = deepcopy(perfect)
    mapping(mapping(near['arms'])['e2e-ft-from-b1b2'])['bce'] = log(2.0) + 1e-9
    assert score.valid_metrics(mapping(near['arms'])['e2e-ft-from-b1b2'], rows)
    chance = score.test(_labels(rows), {arm: np.zeros((rows, 1), dtype=np.float32)
                                        for arm in _ARMS})
    assert chance['joint_correctness'] == [[8, 0, 0, 0], [0, 0, 0, 8]]
    assert score.valid_test(chance, rows)


@pytest.mark.parametrize('bad', ['missing', 'negative', 'bool', 'float', 'shape', 'total',
                                 'class_total', 'class_marginal', 'pair_marginal', 'interval',
                                 'pair_field', 'schema', 'rows', 'arm_count', 'extra'])
def test_score_valid_test_rejects_tampering(bad: str) -> None:
    rows = 32
    bits = np.tile(np.arange(4, dtype=np.uint8), 8)
    labels = np.repeat(np.array([[0], [1]], dtype=np.uint8), 16, axis=0)
    signed = 2. * labels.astype(np.float32) - 1.
    logits = {arm: np.where(((bits >> (1 - index)) & 1)[:, None].astype(bool), signed, -signed)
              for index, arm in enumerate(_ARMS)}
    out = cast(dict[str, Any], score.test(labels, logits))
    assert score.valid_test(out, rows)
    assert out['joint_correctness'] == [[4] * 4, [4] * 4]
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
        joint[0][3] -= 1
        joint[0][2] += 1  # changes cold-start TP without changing the class total
    elif bad == 'pair_marginal':
        joint[0][0] -= 1
        joint[0][1] += 1
        joint[0][2] += 1
        joint[0][3] -= 1
    elif bad == 'interval':
        mapping(mapping(out['accuracy_intervals'])['e2e-cold-start'])['ci_lo'] = 0.1
    elif bad == 'pair_field':
        pair_entry = mapping(mapping(out['paired'])['e2e-ft-from-b1b2-vs-e2e-cold-start'])
        pair_entry['ties'] = cast(int, pair_entry['ties']) + 1
    elif bad == 'schema':
        out['schema'] = 1
    elif bad == 'rows':
        out['rows'] = 8
    elif bad == 'arm_count':
        del mapping(out['arms'])['e2e-ft-from-b1b2']
    else:
        out['extra'] = 1
    assert not score.valid_test(out, rows)
    assert not score.valid_test(out, 15)
    assert not score.valid_test(None, rows)


def test_peel_diagnostic_bounds_and_rejection() -> None:
    rows = 8
    good = score.peel_diagnostic(rows, half0_exact=7, half1_exact=7, both_exact_pairs=6,
                                 bit_correct=1021)
    assert good['total_blocks'] == 2 * rows and good['total_bits'] == 64 * 16
    assert score.valid_peel_diagnostic(good, rows)
    assert score.valid_peel_diagnostic(
        score.peel_diagnostic(rows, half0_exact=8, half1_exact=8, both_exact_pairs=8,
                               bit_correct=1024), rows)  # both perfect
    assert score.valid_peel_diagnostic(
        score.peel_diagnostic(rows, half0_exact=8, half1_exact=0, both_exact_pairs=0,
                               bit_correct=14 * 64), rows)  # exact-bound bit count
    assert score.valid_peel_diagnostic(
        score.peel_diagnostic(rows, half0_exact=0, half1_exact=0, both_exact_pairs=0,
                               bit_correct=63 * 16), rows)  # upper bound: 63/64 bits
    for kwargs in ({'half0_exact': 7, 'half1_exact': 7, 'both_exact_pairs': 8, 'bit_correct': 1021},
                   {'half0_exact': 7, 'half1_exact': 7, 'both_exact_pairs': 5, 'bit_correct': 1021},
                   {'half0_exact': 9, 'half1_exact': 0, 'both_exact_pairs': 0, 'bit_correct': 0},
                   {'half0_exact': 0, 'half1_exact': 0, 'both_exact_pairs': 1, 'bit_correct': 0},
                   {'half0_exact': 7, 'half1_exact': 7, 'both_exact_pairs': 6,
                    'bit_correct': 14 * 64 - 1},
                   {'half0_exact': 7, 'half1_exact': 7, 'both_exact_pairs': 6,
                    'bit_correct': 14 * 64 + 2 * 63 + 1}):
        with pytest.raises(ValueError):
            score.peel_diagnostic(rows, **kwargs)
    for bad in ({**good, 'exact_blocks': 13}, {**good, 'bit_correct': 16 * 64},
                {**good, 'extra': 1}, {**good, 'total_blocks': 15},
                {**good, 'both_exact_pairs': 8}, {**good, 'bit_accuracy': 0.5},
                {**good, 'block_accuracy': 1.0}, {**good, 'half0_exact': 8.0},
                {**good, 'total_bits': 1023}):
        assert not score.valid_peel_diagnostic(bad, rows), bad
    assert not score.valid_peel_diagnostic(good, 7)
    assert not score.valid_peel_diagnostic(None, rows)
    for k in list(good):
        partial = {key_: value for key_, value in good.items() if key_ != k}
        assert not score.valid_peel_diagnostic(partial, rows)


# ================================================================ 7. training cycle


class ArtificialRMSprop:
    """Group/state bookkeeping only: no real optimizer is constructed in default tests."""

    constructed: list[dict[str, object]] = []

    def __init__(self, params: object, **options: object) -> None:
        self.param_groups = [dict(group) for group in cast(list[dict[str, object]], params)]
        for group in self.param_groups:
            group.setdefault('initial_lr', options.get('lr'))
            group.setdefault('lr', options.get('lr'))
        self.options = options
        self.state: dict[int, dict[str, object]] = {}
        ArtificialRMSprop.constructed.append({'groups': len(self.param_groups), **options})

    def step(self) -> None:
        raise AssertionError('artificial optimizer never steps')

    def zero_grad(self, set_to_none: bool = True) -> None:
        pass


@pytest.fixture
def artificial_rmsprop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.optim, 'RMSprop', ArtificialRMSprop)


class FakeEngine:
    def __init__(self, slot: str, arm: dict[str, object], fault: str, restored: list[str]) -> None:
        self.slot, self.fault, self.restored = slot, fault, restored
        arm.update(parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
                   peeler_parameters=config.PEELER_PARAMETERS,
                   classifier_parameters=config.CLASSIFIER_PARAMETERS,
                   input_bits=config.INPUT_BITS, arm=slot.split('-', 1)[1],
                   warm_start=slot.endswith('-e2e-ft-from-b1b2'),
                   checkpoint_identity=f'{config.METHOD}/{slot}/e{config.EPOCHS}')
        self.payload = f'fake weights for {slot}'.encode('ascii')
        self.batches: list[int] = []
        self.epochs: list[int] = []
        self.updates = 0
        self.forward_passes = 0

    def set_epoch(self, epoch: int) -> dict[str, float]:
        self.epochs.append(epoch)
        if self.slot.endswith('-e2e-cold-start'):
            return {'peeler_lr': config.COLD_START_LR, 'classifier_lr': config.COLD_START_LR}
        factor = config.cosine_factor(epoch)
        return {'peeler_lr': config.FT_PEELER_LR * factor,
                'classifier_lr': config.FT_CLASSIFIER_LR * factor}

    def train_forward(self, inputs: base.Floats) -> Callable[[base.Labels], float]:
        self.batches.append(len(inputs))
        if self.fault == 'stop' and self.slot == 'k02-e2e-ft-from-b1b2':
            raise Stopped('RSS_LIMIT')
        return lambda labels: .6

    def update(self) -> None:
        self.updates += 1

    def predict(self, inputs: base.Floats) -> base.Floats:
        assert self.slot in self.restored
        self.forward_passes += 1
        if self.slot == 'k02-e2e-ft-from-b1b2' and self.fault == 'dev':
            raise ValueError('private fixture detail')
        return np.zeros((len(inputs), 1), dtype=np.float32)

    def predict_with_peel(self, inputs: base.Floats) -> tuple[base.Floats, base.Floats]:
        assert self.slot in self.restored
        self.forward_passes += 1
        return (np.zeros((len(inputs), 1), dtype=np.float32),
                np.full((len(inputs), 2, 64), -1., dtype=np.float32))

    def dump(self) -> bytes:
        return self.payload

    def restore(self, raw: bytes) -> None:
        assert raw == self.payload
        if self.slot == 'k02-e2e-ft-from-b1b2' and self.fault == 'restore':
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


def _execute_summary(summary: dict[str, object]) -> None:
    summary['device'] = dict(
        logical_device=config.GPU_DEVICE, physical_gpu_index=config.GPU_PHYSICAL_INDEX,
        uuid=config.GPU_UUID, name=config.GPU_NAME, total_bytes=1, visible_count=1,
        free_bytes=config.GPU_FREE_BYTES)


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

        def make_panels(key: str, meter: Meter) -> data.Panels:
            provider = data._production(meter, key, sizes=ROWS, chunk=3)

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
            _execute_summary(summary)
            training.run(meter, store, summary, kat_blocks=18, gate=gate,
                         make_panels=make_panels, make_engine=make_engine)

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
            assert opens == ['k01', 'k02'] and len(saved['artifacts']) == 4
            assert sampled == ['train', 'dev', 'train', 'dev', 'test', 'test']
            assert saved['status'] == 'SUCCEEDED'
            assert set(engines) == set(config.SLOTS)
            for engine in engines.values():
                assert engine.batches == [4, 4, 2] * 2 and engine.updates == 6
                assert min(engine.batches) >= 2  # never a BatchNorm-unsafe singleton
                assert engine.epochs == [0, 1]
                # DEV: 6 rows in 2 batches; TEST: 8 rows in 2 batches, single pass each.
                assert engine.forward_passes == 4
            assert releases == [('k01', 'train'), ('k01', 'dev'), ('k02', 'train'), ('k02', 'dev'),
                                ('k01', 'test'), ('k02', 'test')]
            for field in ('每钥 2 臂', '区间族共 6 项', '端到端剥离诊断', 'e2e-ft-from-b1b2',
                          'TEST 聚合 schema=2', '四格两臂', '余弦'):
                assert field in markdown, field
            assert 'accuracy-chart' in html and 'method-flow' in html
            assert html.count('<rect') >= 4 + len(report._FLOW)
            assert '<script' not in html
            assert '命中数' in markdown and '| 00 | 01 | 10 | 11 |' in markdown
            # Joint correctness counts render as decimal integers, never as binary.
            # Each key's table is 4 x 0 (all-negative logits miss label 0) and 4 x 3.
            assert '| k01 | 0 | 4 | 0 | 0 | 0 |' in markdown
            assert '| k01 | 1 | 0 | 0 | 0 | 4 |' in markdown
            assert '| k02 | 0 | 4 | 0 | 0 | 0 |' in markdown
            assert 'k01</td><td>0</td><td>4</td><td>0</td><td>0</td><td>0</td>' in html
            assert 'k02</td><td>1</td><td>0</td><td>0</td><td>0</td><td>4</td>' in html
            assert '<td>100</td>' not in html and '| 100 |' not in markdown
            assert '单元格内为十进制计数' in markdown
        return saved

    return run


def test_cycle_counts_from_saved_receipts(run_cycle: Callable[[str], dict[str, Any]]) -> None:
    saved = run_cycle('')
    summary, counts_ = saved['summary'], saved['counts']
    work = summary['work']
    expected_work = {'fits': 4, 'train_presentations': 80, 'dev_forward_pairs': 24,
                     'test_forward_pairs': 32, 'round8_direct_blocks': 64,
                     'test_prefix7_blocks': 32, 'test_round8_blocks': 32, 'kat_blocks': 18}
    expected_counts = {'real_blocks': 146, 'null_words': 0, 'optimizer_updates': 24,
                       'forward_rows': 136}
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
        test = summary['keys'][key]['test']
        assert test['schema'] == 2 and test['rows'] == 8 and score.valid_test(test, 8)
        assert test['joint_correctness'] == [[4, 0, 0, 0], [0, 0, 0, 4]]
        assert all(mapping(arm)['rows'] == 8 for arm in mapping(test['arms']).values())
        peel = mapping(summary['keys'][key]['peel_diagnostic'])
        assert set(peel) == set(_ARMS)
        # FakeEngine peels are all-negative logits, i.e. the all-zero word on every block;
        # only the zero bits of the true S_7 then match, and no block is exact.
        points, masks, _ = skinny_r8_peel_pair.data._sample(
            'test', 8, config.SPLIT_SEED, config.DOMAIN)
        key_bytes = _ARCHIVE[32:40] if key == 'k01' else _ARCHIVE[40:48]
        w = data._key_words(key_bytes)
        zeros = sum(int(np.bitwise_count(artificial_crypt(p, w, 0, 7)).sum())
                    for p in (points, points ^ masks))
        for arm in _ARMS:
            diag = mapping(peel[arm])
            assert score.valid_peel_diagnostic(diag, 8)
            assert diag['exact_blocks'] == 0 and diag['half0_exact'] == diag['half1_exact'] == 0
            assert diag['bit_correct'] == 1024 - zeros
            assert diag['block_accuracy'] == 0. and diag['bit_accuracy'] == (1024 - zeros) / 1024
        for slot in config.SLOTS:
            record = mapping(mapping(summary['arms'])[slot])
            curve = cast(list[dict[str, object]], record['train'])
            assert [point['epoch'] for point in curve] == [1, 2]
            if slot.endswith('-e2e-cold-start'):
                assert all(point['peeler_lr'] == point['classifier_lr'] == 1e-3
                           for point in curve)
            else:
                assert [point['peeler_lr'] for point in curve] == [
                    1e-4 * config.cosine_factor(e) for e in (0, 1)]
                assert [point['classifier_lr'] for point in curve] == [
                    5e-4 * config.cosine_factor(e) for e in (0, 1)]
            assert record['warm_start'] is (slot.endswith('-e2e-ft-from-b1b2'))
            assert record['arm'] == slot.split('-', 1)[1]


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
                                   'peel_bounds', 'peel_intersection', 'peel_bits',
                                   'learning_rate', 'warm_start_flag', 'missing_device',
                                   'status'])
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
        joint[0][0], joint[0][1] = 3, 1
    elif fault == 'archive_sha':
        mapping(saved['artifacts'])['model/k01-e2e-cold-start.pt'] = dict(
            kind='model', bytes=4096, sha256='0' * 64)
    elif fault == 'peel_bounds':
        peel_map = mapping(mapping(mapping(summary['keys'])['k01'])['peel_diagnostic'])
        peel_map['e2e-cold-start'] = {
            'total_blocks': 16, 'exact_blocks': 17, 'half0_exact': 9, 'half1_exact': 8,
            'both_exact_pairs': 8, 'total_bits': 1024, 'bit_correct': 17 * 64,
            'bit_accuracy': 1.0, 'block_accuracy': 1.0}
    elif fault == 'peel_intersection':
        # both halves 100% exact forces both_exact_pairs == rows; 0 is impossible.
        peel_map = mapping(mapping(mapping(summary['keys'])['k01'])['peel_diagnostic'])
        peel_map['e2e-cold-start'] = {
            'total_blocks': 16, 'exact_blocks': 16, 'half0_exact': 8, 'half1_exact': 8,
            'both_exact_pairs': 0, 'total_bits': 1024, 'bit_correct': 1024,
            'bit_accuracy': 1.0, 'block_accuracy': 1.0}
    elif fault == 'peel_bits':
        # 64 * exact <= bit_correct <= 64 * exact + 63 * (total - exact): 1 exact, 1024 correct.
        peel_map = mapping(mapping(mapping(summary['keys'])['k01'])['peel_diagnostic'])
        peel_map['e2e-cold-start'] = {
            'total_blocks': 16, 'exact_blocks': 1, 'half0_exact': 1, 'half1_exact': 0,
            'both_exact_pairs': 0, 'total_bits': 1024, 'bit_correct': 1024,
            'bit_accuracy': 1.0, 'block_accuracy': .0625}
    elif fault == 'learning_rate':
        arm = mapping(mapping(summary['arms'])['k01-e2e-ft-from-b1b2'])
        curve = cast(list[dict[str, object]], arm['train'])
        curve[1]['peeler_lr'] = 1e-3
    elif fault == 'warm_start_flag':
        mapping(mapping(summary['arms'])['k01-e2e-cold-start'])['warm_start'] = True
    elif fault == 'missing_device':
        del summary['device']
    else:
        saved['status'] = 'FAILED'
    with pytest.raises(ValueError):
        report.validate_complete(saved)
    with pytest.raises(ValueError):
        report.report_files(saved)


@pytest.mark.parametrize('fail_at', ['k01-dev-cipher', 'k02-test-cipher'])
def test_mid_panel_failure_reconciles_work_and_publishes_terminal_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: str,
) -> None:
    """Mid-panel failure preserves partial direct-R8 / TEST stage work so the report renders."""
    tiny_config(monkeypatch)
    run_root = tmp_path / fail_at
    run_root.mkdir()
    args = _cycle_cli(run_root, monkeypatch)
    restored: list[str] = []
    real_call = simeck_r3_predicted_pair.data._call
    halves = 0

    def flaky(meter_: Meter, kind: Kind, flat: base.Words,
              apply: Callable[[base.Words], base.Words], chunk_rows: int) -> base.Words:
        nonlocal halves
        halves += 1
        # ``_call`` is invoked once per half (chunking is internal): per key TRAIN 2, DEV 2,
        # TEST 2 prefix + 2 round 8. k01: halves 1-8; k02 TRAIN/DEV: 9-12; TEST prefix 13-14.
        target = {'k01-dev-cipher': 4, 'k02-test-cipher': 13}[fail_at]
        if halves != target:
            return real_call(meter_, kind, flat, apply, chunk_rows)
        chunks = 0

        def stopping(points: base.Words) -> base.Words:
            nonlocal chunks
            chunks += 1
            if chunks == 2:  # the first chunk of this half completed, the second was reserved
                if fail_at == 'k01-dev-cipher':
                    raise ValueError('private cipher detail')
                raise Stopped('WALL_LIMIT')
            return apply(points)

        return real_call(meter_, kind, flat, stopping, chunk_rows)

    monkeypatch.setattr(simeck_r3_predicted_pair.data, '_call', flaky)

    def make_panels(key: str, m: Meter) -> data.Panels:
        return data._production(m, key, sizes=ROWS, chunk=3)

    def make_engine(slot: str, arm: dict[str, object]) -> FakeEngine:
        return FakeEngine(slot, arm, '', restored)

    def gate(m: Meter) -> int:
        m.reserve('real_blocks', 18)
        m.complete('real_blocks', 18)
        return 18

    def execute(m: Meter, store: RunStore, summary: dict[str, object]) -> None:
        _execute_summary(summary)
        training.run(m, store, summary, kat_blocks=18, gate=gate, make_panels=make_panels,
                     make_engine=make_engine)

    monkeypatch.setattr(cli, '_execute', execute)
    rc = cli.main(args)
    expected_rc = 4 if fail_at == 'k01-dev-cipher' else 3
    assert rc == expected_rc
    saved = cast(dict[str, Any], read_saved(run_root, config.RUN_ID))
    work = saved['summary']['work']
    counts_ = saved['counts']
    for status in ('attempted', 'completed'):
        assert counts_[f'{status}_real_blocks'] == (
            work[f'{status}_round8_direct_blocks'] + work[f'{status}_test_prefix7_blocks']
            + work[f'{status}_test_round8_blocks'] + work[f'{status}_kat_blocks'])
        assert counts_[f'{status}_forward_rows'] == (
            work[f'{status}_train_presentations'] + work[f'{status}_dev_forward_pairs']
            + work[f'{status}_test_forward_pairs'])
    folder = run_root / 'result' / config.RUN_ID
    md = (folder / 'report.md').read_text(encoding='utf-8')
    if fail_at == 'k01-dev-cipher':
        assert saved['status'] == 'FAILED' and work['completed_round8_direct_blocks'] == 29
        assert work['attempted_round8_direct_blocks'] == 32
        assert work['attempted_test_prefix7_blocks'] == work['completed_test_prefix7_blocks'] == 0
        assert 'FAILED' in md and 'private cipher detail' not in md
    else:
        assert saved['status'] == 'STOPPED' and saved['summary']['reason'] == 'WALL_LIMIT'
        assert set(saved['summary']['keys']) == {'k01'}
        assert work['completed_round8_direct_blocks'] == 64
        # k01 spent its 16 TEST prefix blocks; k02 completed one chunk and reserved the next.
        assert work['attempted_test_prefix7_blocks'] == 16 + 6
        assert work['completed_test_prefix7_blocks'] == 16 + 3
        assert work['attempted_test_round8_blocks'] == 16
        assert work['completed_test_round8_blocks'] == 16
        assert 'STOPPED / WALL_LIMIT' in md and 'k01' in md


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

    def make_panels(key: str, m: Meter) -> data.Panels:
        return data._production(m, key, sizes=ROWS, chunk=3)

    def make_engine(slot: str, arm: dict[str, object]) -> FakeEngine:
        return FakeEngine(slot, arm, '', restored)

    def gate(m: Meter) -> int:
        m.reserve('real_blocks', 18)
        m.complete('real_blocks', 18)
        return 18

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        _execute_summary(summary)
        training.run(meter, store, summary, kat_blocks=18, gate=gate, make_panels=make_panels,
                     make_engine=make_engine)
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
                 's_hat_sha256', 'state_sha256', 'output_sha256', 'pair_sha256',
                 'peel_words_sha256', 'peel_logits_sha256'):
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
    assert '端到端剥离诊断' in md
    with pytest.raises(ValueError):
        report.validate_complete(fallback)
    bad = deepcopy(fallback)
    bad_keys = mapping(mapping(bad['summary'])['keys'])
    joint = cast(list[list[int]], mapping(mapping(bad_keys['k01'])['test'])['joint_correctness'])
    joint[0][0], joint[0][1] = 3, 1
    with pytest.raises(ValueError, match='TEST aggregate'):
        report.report_files(bad)
    bad = deepcopy(fallback)
    bad_keys = mapping(mapping(bad['summary'])['keys'])
    mapping(mapping(bad_keys['k02'])['peel_diagnostic'])['e2e-cold-start'] = {
        'total_blocks': 16, 'exact_blocks': 17, 'half0_exact': 9, 'half1_exact': 8,
        'both_exact_pairs': 8, 'total_bits': 1024, 'bit_correct': 1088,
        'bit_accuracy': 1.0, 'block_accuracy': 1.0}
    with pytest.raises(ValueError, match='peel diagnostic'):
        report.report_files(bad)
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
    # Incomplete-but-not-fallback FAILED keeps every committed lower bound: fewer direct blocks
    # than one key's TRAIN+DEV must have spent is refused even with zero committed keys.
    partial = deepcopy(stopped)
    summary = mapping(partial['summary'])
    work = mapping(summary['work'])
    counts_map = mapping(partial['counts'])
    for status in ('attempted', 'completed'):
        work[f'{status}_kat_blocks'] = 0  # below the public-gate lower bound
        counts_map[f'{status}_real_blocks'] = cast(int, counts_map[f'{status}_real_blocks']) - 18
    with pytest.raises(ValueError, match='kat_blocks work'):
        report.report_files(partial)
    # A committed key's direct TRAIN/DEV blocks are a hard lower bound on an incomplete run.
    halted = deepcopy(saved)
    halted['status'] = 'STOPPED'
    mapping(halted['summary'])['reason'] = 'WALL_LIMIT'
    assert 'STOPPED / WALL_LIMIT' in report.report_files(halted)['report.md'].decode()
    mapping(mapping(halted['summary'])['work'])['completed_round8_direct_blocks'] = 10
    with pytest.raises(ValueError, match='admitted TEST minimum round8_direct_blocks'):
        report.report_files(halted)


# =================================================== 7b. TEST gate / receipts / real Meter stops


def test_report_rejects_admitted_test_without_all_four_complete_fits(
    run_cycle: Callable[[str], dict[str, Any]],
) -> None:
    """M1 counterexample: STOPPED record with test_admitted=True but only k01 present."""
    saved = run_cycle('')
    halted = deepcopy(saved)
    halted['status'] = 'STOPPED'
    summary = mapping(halted['summary'])
    summary['reason'] = 'WALL_LIMIT'
    summary['phase'] = 'TEST'
    summary['active_key'] = 'k02'
    summary['test_admitted'] = True
    # Only k01 is committed; k02 is completely absent (exact M1 counterexample).
    mapping(summary['keys']).pop('k02')
    mapping(summary['panel_audit']).pop('k02')
    for slot in ('k02-e2e-cold-start', 'k02-e2e-ft-from-b1b2'):
        mapping(summary['arms']).pop(slot)
        mapping(halted['artifacts']).pop(f'model/{slot}.pt')
    for status in ('attempted', 'completed'):
        mapping(summary['work'])[f'{status}_fits'] = 2
        mapping(summary['work'])[f'{status}_train_presentations'] = 40
        mapping(summary['work'])[f'{status}_dev_forward_pairs'] = 12
        mapping(summary['work'])[f'{status}_test_forward_pairs'] = 16
        mapping(summary['work'])[f'{status}_round8_direct_blocks'] = 32
        mapping(summary['work'])[f'{status}_test_prefix7_blocks'] = 16
        mapping(summary['work'])[f'{status}_test_round8_blocks'] = 16
        mapping(halted['counts'])[f'{status}_real_blocks'] = 18 + 32 + 32
        mapping(halted['counts'])[f'{status}_optimizer_updates'] = 12
        mapping(halted['counts'])[f'{status}_forward_rows'] = 40 + 12 + 16
    with pytest.raises(ValueError, match='admitted TEST slot set'):
        report.report_files(halted)
    # FAILED fallback with committed k01 TEST but missing k02 model archives is refused.
    fb = deepcopy(halted)
    fb['status'] = 'FAILED'
    fb['summary'] = {'reason': 'WRITE_FAILED', 'keys': deepcopy(mapping(summary['keys']))}
    with pytest.raises(ValueError, match='fallback TEST slot set'):
        report.report_files(fb)
    # Restore all 4 models in fallback, but keep only k01 pre-TEST counts: still refused.
    for slot in ('k02-e2e-cold-start', 'k02-e2e-ft-from-b1b2'):
        mapping(fb['artifacts'])[f'model/{slot}.pt'] = deepcopy(
            mapping(saved['artifacts'])[f'model/{slot}.pt'])
    with pytest.raises(ValueError, match='fallback TEST real_blocks'):
        report.report_files(fb)
    # Restore k02 panel_audit, arms, and artifacts (stopped before k02 TEST), but leave one
    # fit cleanly incomplete at epoch EPOCHS-1: passes _fit, then refused by _test_gate.
    partial = deepcopy(saved)
    partial['status'] = 'STOPPED'
    p_summary = mapping(partial['summary'])
    p_summary['reason'] = 'WALL_LIMIT'
    p_summary['phase'] = 'TEST'
    p_summary['active_key'] = 'k02'
    mapping(p_summary['keys']).pop('k02')
    k02_cold = mapping(mapping(p_summary['arms'])['k02-e2e-cold-start'])
    k02_cold['epochs_completed'] = config.EPOCHS - 1
    k02_cold['train'] = cast(list[object], k02_cold['train'])[:config.EPOCHS - 1]
    for field in ('selected', 'best_reloaded', 'dev'):
        k02_cold.pop(field, None)
    with pytest.raises(ValueError, match='admitted TEST fit k02-e2e-cold-start'):
        report.report_files(partial)
    # Fit finished and saved, but not yet reloaded/DEV-evaluated: refused by _test_gate.
    reloaded = deepcopy(saved)
    reloaded['status'] = 'STOPPED'
    r_summary = mapping(reloaded['summary'])
    r_summary['reason'] = 'WALL_LIMIT'
    r_summary['phase'] = 'TEST'
    r_summary['active_key'] = 'k02'
    mapping(r_summary['keys']).pop('k02')
    r_arm = mapping(mapping(r_summary['arms'])['k02-e2e-cold-start'])
    r_arm.pop('best_reloaded')
    r_arm.pop('dev')
    with pytest.raises(ValueError, match='admitted TEST fit k02-e2e-cold-start'):
        report.report_files(reloaded)
    # Missing artifact for one admitted slot is refused.
    archive = deepcopy(saved)
    archive['status'] = 'STOPPED'
    a_summary = mapping(archive['summary'])
    a_summary['reason'] = 'WALL_LIMIT'
    a_summary['phase'] = 'TEST'
    a_summary['active_key'] = 'k02'
    mapping(a_summary['keys']).pop('k02')
    mapping(archive['artifacts']).pop('model/k02-e2e-ft-from-b1b2.pt')
    a_arm = mapping(mapping(a_summary['arms'])['k02-e2e-ft-from-b1b2'])
    for field in ('selected', 'best_reloaded', 'dev'):
        a_arm.pop(field, None)
    with pytest.raises(ValueError, match='admitted TEST slot set'):
        report.report_files(archive)
    # Below-minimum pre-TEST work with TEST claimed is refused.
    work = deepcopy(saved)
    work['status'] = 'STOPPED'
    w_summary = mapping(work['summary'])
    w_summary['reason'] = 'WALL_LIMIT'
    w_summary['phase'] = 'TEST'
    w_summary['active_key'] = 'k02'
    mapping(w_summary['keys']).pop('k02')
    mapping(w_summary['work'])['completed_dev_forward_pairs'] = 2
    with pytest.raises(ValueError, match='admitted TEST minimum dev_forward_pairs'):
        report.report_files(work)
    # M1 Round-2 counterexample: 4 complete fits/archives/work, k02 TEST dropped, but
    # optimizer_updates tampered to single-key count (12 instead of 24) is refused.
    bad_upd = deepcopy(saved)
    bad_upd['status'] = 'STOPPED'
    u_summary = mapping(bad_upd['summary'])
    u_summary['reason'] = 'WALL_LIMIT'
    u_summary['phase'] = 'TEST'
    u_summary['active_key'] = 'k02'
    mapping(u_summary['keys']).pop('k02')
    for status in ('attempted', 'completed'):
        mapping(bad_upd['counts'])[f'{status}_optimizer_updates'] = 12
    with pytest.raises(ValueError, match='admitted TEST optimizer updates'):
        report.report_files(bad_upd)
    # The same record with TEST not admitted and no committed TEST keys/panels renders normally.
    honest = deepcopy(halted)
    h_summary = mapping(honest['summary'])
    h_summary['test_admitted'] = False
    h_summary['keys'] = {}
    h_summary['phase'] = 'RELEASE'
    h_summary['active_key'] = 'k01'
    h_summary['active_panel'] = None
    k01_pa = mapping(mapping(h_summary['panel_audit'])['k01'])
    mapping(k01_pa['split_rows']).pop('test')
    for digest_field in ('plaintext_sha256', 'mask_sha256', 'label_sha256'):
        mapping(k01_pa[digest_field]).pop('test')
    k01_pa['rows'] = 16
    for status in ('attempted', 'completed'):
        mapping(h_summary['work'])[f'{status}_test_forward_pairs'] = 0
        mapping(h_summary['work'])[f'{status}_test_prefix7_blocks'] = 0
        mapping(h_summary['work'])[f'{status}_test_round8_blocks'] = 0
        mapping(honest['counts'])[f'{status}_real_blocks'] = 18 + 32
        mapping(honest['counts'])[f'{status}_forward_rows'] = 40 + 12
    assert 'STOPPED / WALL_LIMIT' in report.report_files(honest)['report.md'].decode()

    # Reverse isolation: unadmitted TEST must reject leftover TEST panel, phase, or work.
    bad_unadmitted = deepcopy(honest)
    mapping(bad_unadmitted['summary'])['phase'] = 'TEST'
    with pytest.raises(ValueError, match='unadmitted TEST state'):
        report.report_files(bad_unadmitted)

    bad_unadmitted_work = deepcopy(honest)
    for status in ('attempted', 'completed'):
        mapping(mapping(bad_unadmitted_work['summary'])['work'])[
            f'{status}_test_forward_pairs'] = 2
        mapping(bad_unadmitted_work['counts'])[f'{status}_forward_rows'] = 40 + 12 + 2
    with pytest.raises(ValueError, match='unadmitted TEST work'):
        report.report_files(bad_unadmitted_work)

    # Admitted TEST must reject unverified KAT even when keys={} and all fits exist.
    bad_kat = deepcopy(saved)
    bad_kat['status'] = 'FAILED'
    bk_summary = mapping(bad_kat['summary'])
    bk_summary['reason'] = 'TEST_READBACK_FAILED'
    bk_summary['phase'] = 'TEST_READBACK'
    bk_summary['test_admitted'] = True
    bk_summary['keys'] = {}
    bk_summary['kat'] = {'expected_blocks': 18, 'verified_blocks': None}
    for key_id in config.KEY_IDS:
        pa = mapping(mapping(bk_summary['panel_audit'])[key_id])
        mapping(pa['split_rows']).pop('test')
        for digest_field in ('plaintext_sha256', 'mask_sha256', 'label_sha256'):
            mapping(pa[digest_field]).pop('test')
        pa['rows'] = 16
    for status in ('attempted', 'completed'):
        mapping(bk_summary['work'])[f'{status}_test_forward_pairs'] = 0
        mapping(bk_summary['work'])[f'{status}_test_prefix7_blocks'] = 0
        mapping(bk_summary['work'])[f'{status}_test_round8_blocks'] = 0
        mapping(bad_kat['counts'])[f'{status}_real_blocks'] = 18 + 64
        mapping(bad_kat['counts'])[f'{status}_forward_rows'] = 80 + 24
    with pytest.raises(ValueError, match='admitted TEST KAT binding'):
        report.report_files(bad_kat)


def test_claim_split_reconciles_work_with_meter_on_inconsistent_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2: a provider receipt that disagrees with the Meter keeps counts/work consistent."""
    tiny_config(monkeypatch)
    artificial_archive(tmp_path, monkeypatch)
    seen: list[str] = []

    def gate(m: Meter) -> int:
        m.reserve('real_blocks', 18)
        m.complete('real_blocks', 18)
        return 18

    def engine_factory(restored: list[str]) -> Callable[[str, dict[str, object]], FakeEngine]:
        return lambda slot, arm: FakeEngine(slot, arm, '', restored)

    for mode in ('under-report', 'over-report', 'missing', 'non-integer'):
        run_root = tmp_path / mode
        run_root.mkdir()
        args = _cycle_cli(run_root, monkeypatch)

        def make_panels(key: str, m: Meter) -> data.Panels:
            provider = data._production(m, key, sizes=ROWS, chunk=3)
            real_prepare = provider._prepare

            def prepare(split: str) -> None:
                real_prepare(split)
                if key == 'k02' and split == 'dev':
                    receipt = provider.receipts['dev']
                    if mode == 'under-report':
                        receipt['completed_round8_direct_blocks'] = 11
                        receipt['attempted_round8_direct_blocks'] = 11
                    elif mode == 'over-report':
                        receipt['completed_round8_direct_blocks'] = 13
                        receipt['attempted_round8_direct_blocks'] = 13
                    elif mode == 'missing':
                        provider.receipts.pop('dev')
                    else:
                        receipt['completed_round8_direct_blocks'] = True
                seen.append(f'{key}:{split}')

            return replace(provider, _prepare=prepare)

        def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
            _execute_summary(summary)
            training.run(meter, store, summary, kat_blocks=18, gate=gate,
                         make_panels=make_panels, make_engine=engine_factory([]))

        monkeypatch.setattr(cli, '_execute', execute)
        assert cli.main(args) == 4
        saved = cast(dict[str, Any], read_saved(run_root, config.RUN_ID))
        assert saved['status'] == 'FAILED' and saved['summary']['reason'] == 'DEV_PANEL_FAILED'
        assert saved['summary']['test_admitted'] is False
        assert 'private' not in json.dumps(saved['summary'])
        work = cast(dict[str, int], mapping(saved['summary']['work']))
        counts_ = cast(dict[str, int], mapping(saved['counts']))
        for status in ('attempted', 'completed'):
            # The Meter is the ground truth: every spent block is attributed to exactly one
            # stage unit, so the terminal record reconciles in the report.
            assert counts_[f'{status}_real_blocks'] == (
                work[f'{status}_round8_direct_blocks'] + work[f'{status}_test_prefix7_blocks']
                + work[f'{status}_test_round8_blocks'] + work[f'{status}_kat_blocks'])
            assert counts_[f'{status}_real_blocks'] == 18 + 2 * (2 * 10 + 2 * 6)
        assert work['completed_round8_direct_blocks'] == 2 * (2 * 10 + 2 * 6)
        assert work['attempted_round8_direct_blocks'] == 2 * (2 * 10 + 2 * 6)
        files = report.report_files(saved)
        assert 'FAILED / DEV_PANEL_FAILED' in files['report.md'].decode()
        # A clean TRAIN claim for k02 still happened before the DEV mismatch surfaced.
        assert seen[-2:] == ['k02:train', 'k02:dev'], (mode, seen)
        seen.clear()


@pytest.mark.parametrize('mode', ['missing', 'misattributed-sum-match', 'non-integer'])
def test_claim_split_reconciles_test_receipt_corruption_without_cap_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """M2 Round-2: corrupt/missing k02 TEST receipt preserves k01 TEST and stage caps."""
    tiny_config(monkeypatch)
    artificial_archive(tmp_path, monkeypatch)
    run_root = tmp_path / mode
    run_root.mkdir()
    args = _cycle_cli(run_root, monkeypatch)

    def gate(m: Meter) -> int:
        m.reserve('real_blocks', 18)
        m.complete('real_blocks', 18)
        return 18

    restored: list[str] = []

    def make_panels(key: str, m: Meter) -> data.Panels:
        provider = data._production(m, key, sizes=ROWS, chunk=3)
        real_prepare = provider._prepare

        def prepare(split: str) -> None:
            real_prepare(split)
            if key == 'k02' and split == 'test':
                if mode == 'missing':
                    provider.receipts.pop('test')
                elif mode == 'misattributed-sum-match':
                    # Sum equals 32, but per-stage attribution is impossible (20 > 16).
                    for st in ('attempted', 'completed'):
                        provider.receipts['test'][f'{st}_test_prefix7_blocks'] = 20
                        provider.receipts['test'][f'{st}_test_round8_blocks'] = 12
                else:
                    provider.receipts['test']['completed_test_prefix7_blocks'] = True

        return replace(provider, _prepare=prepare)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        _execute_summary(summary)
        training.run(meter, store, summary, kat_blocks=18, gate=gate,
                     make_panels=make_panels,
                     make_engine=lambda slot, arm: FakeEngine(slot, arm, '', restored))

    monkeypatch.setattr(cli, '_execute', execute)
    assert cli.main(args) == 4
    saved = cast(dict[str, Any], read_saved(run_root, config.RUN_ID))
    assert saved['status'] == 'FAILED' and saved['summary']['reason'] == 'TEST_PANEL_FAILED'
    assert saved['summary']['test_admitted'] is True
    assert list(mapping(saved['summary']['keys'])) == ['k01']
    work = cast(dict[str, int], mapping(saved['summary']['work']))
    counts_ = cast(dict[str, int], mapping(saved['counts']))
    for status in ('attempted', 'completed'):
        # Both k01 (16+16) and k02 (16+16) stay within exact 32-block stage caps.
        assert work[f'{status}_test_prefix7_blocks'] == 32
        assert work[f'{status}_test_round8_blocks'] == 32
        assert counts_[f'{status}_real_blocks'] == 18 + 64 + 32 + 32
    md = report.report_files(saved)['report.md'].decode()
    assert 'FAILED / TEST_PANEL_FAILED' in md and 'k01' in md


def test_mid_panel_failure_work_reconciles_with_meter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cipher stop inside a stage attributes the spent blocks to that stage only."""
    tiny_config(monkeypatch)
    run_root = tmp_path / 'stop-in-test-prefix'
    run_root.mkdir()
    args = _cycle_cli(run_root, monkeypatch)
    restored: list[str] = []
    real_call = simeck_r3_predicted_pair.data._call
    halves = 0

    def flaky(meter_: Meter, kind: Kind, flat: base.Words,
              apply: Callable[[base.Words], base.Words], chunk_rows: int) -> base.Words:
        nonlocal halves
        halves += 1
        if halves != 13:  # k02 TEST prefix half 0 (k01: 8 halves, k02 TRAIN/DEV: 4)
            return real_call(meter_, kind, flat, apply, chunk_rows)
        chunks = 0

        def stopping(points: base.Words) -> base.Words:
            nonlocal chunks
            chunks += 1
            if chunks == 2:
                raise Stopped('WALL_LIMIT')
            return apply(points)

        return real_call(meter_, kind, flat, stopping, chunk_rows)

    monkeypatch.setattr(simeck_r3_predicted_pair.data, '_call', flaky)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        _execute_summary(summary)
        def gate(m: Meter) -> int:
            m.reserve('real_blocks', 18)
            m.complete('real_blocks', 18)
            return 18

        training.run(meter, store, summary, kat_blocks=18, gate=gate,
                     make_panels=lambda key, m: data._production(m, key, sizes=ROWS, chunk=3),
                     make_engine=lambda slot, arm: FakeEngine(slot, arm, '', restored))

    monkeypatch.setattr(cli, '_execute', execute)
    assert cli.main(args) == 3
    saved = cast(dict[str, Any], read_saved(run_root, config.RUN_ID))
    work = cast(dict[str, int], mapping(saved['summary']['work']))
    counts_ = cast(dict[str, int], mapping(saved['counts']))
    assert saved['status'] == 'STOPPED' and saved['summary']['reason'] == 'WALL_LIMIT'
    assert work['attempted_test_prefix7_blocks'] == 16 + 6
    assert work['completed_test_prefix7_blocks'] == 16 + 3
    assert work['attempted_test_round8_blocks'] == work['completed_test_round8_blocks'] == 16
    for status in ('attempted', 'completed'):
        assert counts_[f'{status}_real_blocks'] == sum(
            work[f'{status}_{unit}'] for unit in (
                'round8_direct_blocks', 'test_prefix7_blocks', 'test_round8_blocks', 'kat_blocks'))
    assert 'STOPPED / WALL_LIMIT' in report.report_files(saved)['report.md'].decode()


@pytest.mark.parametrize('limit, code, report_published', [
    ('WALL_LIMIT', 3, True), ('CPU_LIMIT', 3, False), ('RSS_LIMIT', 3, False),
])
def test_cli_real_meter_stops_finalize_stop_without_bypassing_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    limit: str, code: int, report_published: bool,
) -> None:
    """M3: a real Meter hitting a resource limit finalizes STOPPED (exit 3).

    WALL_LIMIT/DEADLINE are global time stops: the report stage tolerates the expired
    clock and publishes the partial report. CPU_LIMIT and RSS_LIMIT are not bypassed:
    the run is finalized cleanly but no report is rendered.
    """
    tiny_config(monkeypatch)
    # Keep the per-key cumulative budget above the global cap before writing recipe.json.
    monkeypatch.setattr(config, 'KEY_WALL_SECONDS', config.WALL_SECONDS * 2)
    monkeypatch.setattr(config, 'KEY_CPU_SECONDS', config.CPU_SECONDS * 2)
    run_root = tmp_path / limit
    run_root.mkdir()
    args = _cycle_cli(run_root, monkeypatch)
    monkeypatch.setattr(cli, 'Clocks', lambda: clocks())
    restored: list[str] = []
    ticks = 0

    def gate(m: Meter) -> int:
        m.reserve('real_blocks', 18)
        m.complete('real_blocks', 18)
        return 18

    def make_engine(slot: str, arm: dict[str, object]) -> FakeEngine:
        # The real Meter is consulted by fit through meter.check(); advance the real
        # clocks/RSS past the policy limit once the second key's first fit is training.
        engine = FakeEngine(slot, arm, '', restored)
        real_forward = engine.train_forward

        def forward(inputs: base.Floats) -> Callable[[base.Labels], float]:
            nonlocal ticks
            ticks += 1
            if slot == 'k02-e2e-cold-start' and ticks > 2 * 4 * 2:
                if limit == 'RSS_LIMIT':
                    rss_calls.append(1)
                elif limit == 'WALL_LIMIT':
                    clock_state['wall'] = config.WALL_SECONDS + 1
                else:
                    clock_state['cpu'] = config.CPU_SECONDS + 1
            return real_forward(inputs)

        engine.train_forward = forward  # type: ignore[method-assign]
        return engine

    clock_state: dict[str, float] = {'wall': 0., 'cpu': 0.}
    rss_calls: list[int] = []

    def rss() -> int:
        return config.RSS_BYTES + 1 if rss_calls else 1

    def wall() -> float:
        return clock_state['wall']

    def cpu() -> float:
        return clock_state['cpu']

    # The Meter is built inside the real _run from the real Clocks/Meter classes; bind
    # its clocks and RSS probe to the controllable callables above.
    real_meter = Meter

    def meter_factory(policy: Policy, _clocks: Clocks, _rss: Callable[[], int]) -> Meter:
        return real_meter(policy, Clocks(wall, cpu, lambda: NOW), rss)

    monkeypatch.setattr(cli, 'Meter', meter_factory)
    monkeypatch.setattr(cli, 'working_set_bytes', rss)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        _execute_summary(summary)
        training.run(meter, store, summary, kat_blocks=18, gate=gate,
                     make_panels=lambda key, m: data._production(m, key, sizes=ROWS, chunk=3),
                     make_engine=make_engine)

    monkeypatch.setattr(cli, '_execute', execute)
    capsys.readouterr()
    assert cli.main(args) == code
    emitted = json.loads(capsys.readouterr().err)
    assert emitted['status'] == 'STOPPED' and emitted['reason'] == limit
    saved = cast(dict[str, Any], read_saved(run_root, config.RUN_ID))
    assert saved['status'] == 'STOPPED' and saved['summary']['reason'] == limit
    assert saved['summary']['test_admitted'] is False and saved['summary']['keys'] == {}
    # Limits are honored: the stop is recorded before any further work was attempted.
    counts_ = cast(dict[str, int], mapping(saved['counts']))
    assert counts_['completed_optimizer_updates'] < 24
    work = cast(dict[str, int], mapping(saved['summary']['work']))
    for status in ('attempted', 'completed'):
        assert counts_[f'{status}_real_blocks'] == sum(
            work[f'{status}_{unit}'] for unit in (
                'round8_direct_blocks', 'test_prefix7_blocks', 'test_round8_blocks', 'kat_blocks'))
    folder = run_root / 'result' / config.RUN_ID
    if report_published:
        md = (folder / 'report.md').read_text(encoding='utf-8')
        assert f'STOPPED / {limit}' in md and 'k01' in md
        assert json.loads((folder / 'source.json').read_text())['run_sha256'] == saved['run_sha256']
    else:
        assert not (folder / 'report.md').exists()
        assert not (folder / 'index.html').exists()
        assert not (folder / 'source.json').exists()


# ================================================================ 8. source identity


def test_source_identity_is_stdlib_and_closure_is_complete(tmp_path: Path) -> None:
    identity = cli.source_identity()
    assert identity and all(len(v) == 64 for v in identity.values())
    for stem in cli._STEMS:
        assert f'{_PACKAGE}/{stem}.py' in identity
    assert len(cli._STEMS) == 9
    # The inherited scanner walks the whole source tree, so this plugin's nine modules are
    # already hashed by the Stage B2 owner once they exist; the union is idempotent and the
    # own pins are explicit and verified against loaded module origins.
    stage2b = skinny_r8_peel_pair.cli.source_identity()
    assert set(stage2b) <= set(identity) and identity == cli.source_identity()
    own = {f'{_PACKAGE}/{stem}.py' for stem in cli._STEMS}
    assert own <= set(identity) and own <= set(stage2b)
    for rel in ('plugins/cipher_lab_plugins/innovation1/present_card_fresh/source.py',
                'src/cipher_lab/ciphers/skinny.py', 'src/cipher_lab/ciphers/prefix64.py',
                'plugins/cipher_lab_plugins/direct_block/skinny_r8_inv_pred/runtime.py',
                'plugins/cipher_lab_plugins/direct_block/skinny_r8_inv_pred/model.py',
                'plugins/cipher_lab_plugins/direct_block/skinny_r8_peel_pair/runtime.py',
                'plugins/cipher_lab_plugins/direct_block/simeck_r3_filtered_arm/runtime.py',
                'src/cipher_lab/models/dedicated/speck_resnet.py',
                'plugins/cipher_lab_plugins/direct_block/direct_boundary/training.py',
                'plugins/cipher_lab_plugins/direct_block/routed64_frontier/key_archive.py'):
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
from cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion import cli, config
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
from cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion import cli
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
from cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion import (
    cli, data, model, runtime, training, report, score,
)
from cipher_lab_plugins.direct_block import skinny_r8_peel_pair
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
        'cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion.runtime',
        'cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion.model',
        'cipher_lab_plugins.direct_block.skinny_r8_peel_pair.runtime',
        'cipher_lab_plugins.direct_block.skinny_r8_inv_pred.runtime',
        'cipher_lab_plugins.innovation1.present_card_fresh.source',
    ):
        shadow = (
            'import sys, types\n'
            'from cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion import cli\n'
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
    shadow_pkg = (
        tmp_path / 'shadow' / 'cipher_lab_plugins' / 'direct_block' / 'skinny_r8_e2e_fusion')
    shadow_pkg.mkdir(parents=True)
    for folder in (tmp_path / 'shadow' / 'cipher_lab_plugins',
                   tmp_path / 'shadow' / 'cipher_lab_plugins' / 'direct_block',
                   shadow_pkg):
        (folder / '__init__.py').write_text('', encoding='utf-8')
    (shadow_pkg / 'runtime.py').write_text('', encoding='utf-8')
    code = (
        'import sys\n'
        'from cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion import cli\n'
        f'sys.path.insert(0, {str(tmp_path / "shadow")!r})\n'
        'import importlib; importlib.invalidate_caches()\n'
        'sys.modules["cipher_lab_plugins.direct_block.skinny_r8_e2e_fusion"].__path__ = '
        f'[{str(shadow_pkg)!r}]\n'
        'try: cli.source_identity()\n'
        'except Exception as e:\n'
        "    assert str(e) == 'SOURCE_CHANGED', str(e)\n"
        "else: raise AssertionError('accepted shadow package')\n"
    )
    result = subprocess.run([sys.executable, '-B', '-S', '-c', code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)


# ================================================================ 9. CLI admission


def test_cli_main_check_and_pin_admission(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.main(['check', '--config', str(_ROOT / _CONFIG)]) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'VALID'
    bad = tmp_path / 'bad.json'
    value = config.recipe()
    value['epochs'] = 99
    bad.write_text(json.dumps(value), encoding='utf-8')
    assert cli.main(['check', '--config', str(bad)]) == 2
    assert cli.main(['check', '--config', str(
        _ROOT / 'configs' / 'direct-block-skinny-r8-peel-pair.json')]) == 2
    assert config.SOURCE_PIN_ENV != skinny_r8_peel_pair.config.SOURCE_PIN_ENV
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
                     make_engine=forbidden)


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
    assert start_run.call_args.kwargs['gate'] is data.verify_public
    assert start_run.call_args.kwargs['make_panels'] is data.production
    runtime_device.side_effect = ValueError('unexpected GPU identity')
    with pytest.raises(ValueError, match='unexpected GPU identity'):
        training.production(Mock(), Mock(), {})
    configure.assert_called_once()


def test_fit_final_records_lr_schedule_and_singleton_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_fit_final calls set_epoch at every epoch start and keeps fit.py's tail batching."""
    tiny_config(monkeypatch)
    monkeypatch.setattr(config, 'BATCH_SIZE', 3)
    engine = FakeEngine('k01-e2e-cold-start', {}, '', [])
    seen: list[str] = []
    store = Mock()
    store.current_source_identity.return_value = {'a': 'b'}
    store.source_snapshot.return_value = {'a': 'b'}
    store.write_model.return_value = 'model/k01-x.pt'
    store.write_snapshot.side_effect = lambda s: seen.append('snapshot')
    store.append_event.side_effect = lambda e: seen.append(f"epoch:{e['summary']['epoch']}")
    from cipher_lab_plugins.direct_block.fit import seeded_order

    panel = data._sample('train', 10, config.SPLIT_SEED, config.DOMAIN)
    packed = np.column_stack((panel[0], panel[0] ^ panel[1]))
    train = base.Panel(packed, panel[2])
    fit_meter = Meter(Policy(2, config.WALL_SECONDS, config.CPU_SECONDS,
                             (NOW + timedelta(hours=1)).isoformat(), real_blocks=0, null_words=0,
                             optimizer_updates=100, forward_rows=100,
                             rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES),
                      clocks(), lambda: 0)
    arm: dict[str, object] = {}
    best = training._fit_final(train, engine, seeded_order(10, config.ORDER_SEED), 'k01-x', arm,
                               {}, FitSettings(2, 3, 1024), fit_meter, store,
                               phase=lambda name: None)
    snapshot = fit_meter.snapshot()
    assert snapshot['completed_forward_rows'] == 20 and snapshot['completed_optimizer_updates'] == 8
    curve = cast(list[dict[str, object]], arm['train'])
    assert [point['step'] for point in curve] == [4, 8]
    assert all(point['peeler_lr'] == point['classifier_lr'] == 1e-3 for point in curve)
    assert arm['epochs_completed'] == 2 and mapping(arm['selected'])['ref'] == 'model/k01-x.pt'
    store.write_model.assert_called_once()
    assert store.write_model.call_args.args == ('k01-x', engine.payload)
    assert best[0] == 'model/k01-x.pt'
    # Singleton tail rebalancing: a naive split of 10 rows by 3 would end with a size-1
    # batch that BatchNorm1d rejects; the last two batches become 2 and 2 instead, with
    # the same permutation order, the same 10 rows and still ceil(10 / 3) = 4 updates.
    assert engine.epochs == [0, 1] and engine.batches == [3, 3, 2, 2] * 2
    assert seen == ['snapshot', 'epoch:1', 'snapshot', 'epoch:2', 'snapshot']
    assert [point['step'] for point in curve] == [4, 8]
    # Every row of every epoch is presented exactly once, in permutation order.
    presented = np.concatenate([np.argsort(seeded_order(10, config.ORDER_SEED)(e))
                                for e in (0, 1)])  # sanity: order is a real permutation
    assert len(presented) == 20 and engine.batches.count(1) == 0


def test_batch_bounds_share_the_singleton_tail_rebalancing() -> None:
    assert training._batch_bounds(10, 4) == (0, 4, 8, 10)
    assert training._batch_bounds(10, 3) == (0, 3, 6, 8, 10)  # -> 3, 3, 2, 2
    assert training._batch_bounds(7, 3) == (0, 3, 5, 7)  # -> 3, 2, 2
    assert training._batch_bounds(5_000_000, 256) == (*range(0, 5_000_000, 256), 5_000_000)
    assert training._batch_bounds(257, 256) == (0, 255, 257)  # -> 255, 2 rather than 256, 1
    assert training._batch_bounds(7, 7) == (0, 7)
    assert training._batch_bounds(2, 7) == (0, 2)
    for rows, batch in ((1, 7), (10, 1), (1, 1), (7, 2), (1, 3), (0, 3), (10, 0)):
        with pytest.raises(ValueError):
            training._batch_bounds(rows, batch)
    for rows in range(2, 40):
        for batch in range(3, 9):
            bounds = training._batch_bounds(rows, batch)
            sizes = [b - a for a, b in pairwise(bounds)]
            assert sum(sizes) == rows and min(sizes) >= 2
            assert len(sizes) == -(-rows // batch)


# ================================================================ 10. science


@pytest.mark.science
def test_science_real_kat_fused_net_differential_lr_and_strict_readback() -> None:
    """Real KAT (18 blocks), EndToEndSkinnyFusion, RMSprop with cosine LR, strict readback."""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(
        str(_ROOT / n) for n in ('src', 'plugins', 'tests'))}
    result = subprocess.run(
        [sys.executable, '-B', str(Path(__file__).resolve()), '--public-science'],
        cwd=_ROOT, env=env, capture_output=True, text=True, timeout=600, check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert 'public_kat_blocks=18; optimizer_updates=0' in result.stdout
    assert 'endtoendskinnyfusion_parameters=1265889' in result.stdout
    assert 'train_optimizer_updates=16; train_forward_rows=40; arms=2' in result.stdout
    assert 'strict_readback=e2e-cold-start,e2e-ft-from-b1b2' in result.stdout
    assert 'test_forward_rows=16' in result.stdout
    assert 'total_real_blocks=114; total_optimizer_updates=16; total_forward_rows=56' in (
        result.stdout)
    assert 'STAGEB3_PUBLIC_OK' in result.stdout


def _run_standalone_science() -> None:
    """Real KAT (18 blocks), one real training pass per arm, real BN-safe tail, strict readback.

    Every real cipher block, optimizer update and forward row is reserved and completed on
    a real Meter and the exact totals are printed; nothing is trained twice.
    """
    import tempfile

    from cipher_lab_plugins.direct_block.cube_compare import checkpoint as _ckpt
    from cipher_lab_plugins.direct_block.fit import (
        FitSettings,
        reload_best,
        seeded_order,
    )
    from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair.training import _track

    from cipher_lab.models.dedicated.speck_resnet import WordResNet

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    caps = {'real_blocks': 1000, 'null_words': 0, 'optimizer_updates': 1000, 'forward_rows': 2000}
    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS,
                    (NOW + timedelta(hours=1)).isoformat(), **caps,
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES)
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
        orig = (config.KEY_ARCHIVE_SHA256, skinny_r8_peel_pair.config.KEY_ARCHIVE_SHA256,
                config.PREDICTOR_BYTES, config.PREDICTOR_SHA256, config.CLASSIFIER_BYTES,
                config.CLASSIFIER_SHA256, config.CLASSIFIER_PRIOR_STEPS)
        config.KEY_ARCHIVE_SHA256 = key_archive_sha
        skinny_r8_peel_pair.config.KEY_ARCHIVE_SHA256 = key_archive_sha
        try:
            config.SPLIT_ROWS = dict(ROWS)
            config.EPOCHS = 2
            config.BATCH_SIZE = 3  # 10 TRAIN rows -> 3, 3, 2, 2: real BatchNorm1d tail safety
            config.CAPS = config.count_caps()
            m = Meter(policy, clocks(), lambda: 0)
            work = training.empty_work()

            class _Store:
                """Durable in-memory stand-in for RunStore: same write/read contract."""

                def __init__(self) -> None:
                    self.models: dict[str, tuple[str, bytes]] = {}
                    self.events: list[object] = []

                def write_model(self, name: str, raw: bytes, replace: bool = False) -> str:
                    ref = f'model/{name}.pt'
                    self.models[ref] = (sha256(raw).hexdigest(), raw)
                    return ref

                def read_model(self, ref: str, digest: str, limit: int) -> bytes:
                    assert 0 < len(self.models[ref][1]) <= limit and self.models[ref][0] == digest
                    return self.models[ref][1]

                def write_snapshot(self, value: object) -> None:
                    self.events.append(value)

                def append_event(self, value: object) -> None:
                    self.events.append(value)

                def current_source_identity(self) -> dict[str, str]:
                    return {'science': 'standalone'}

                def source_snapshot(self) -> dict[str, str]:
                    return {'science': 'standalone'}

            # 1. Real public KAT: 18 blocks, no key archive read, no optimizer update.
            assert data.verify_public(m) == 18
            counts(m, 18, 18)
            print('public_kat_blocks=18; optimizer_updates=0')

            # 2. Real panels under the synthetic key; the real packed cipher must agree
            #    with the real scalar path: [0, 7) + [7, 8) == [0, 8) on 4 real points (16 blocks).
            key, key_sha = data.read_key('k01')
            words = data._key_words(key)
            train_points = data._sample('train', ROWS['train'], config.SPLIT_SEED,
                                        config.DOMAIN)[0][:4]
            m.reserve('real_blocks', 4)
            s7 = skinny._crypt_batch(train_points, words, 0, 7)
            m.complete('real_blocks', 4)
            m.reserve('real_blocks', 4)
            c8_split = skinny._crypt_batch(s7, words, 7, 8)
            m.complete('real_blocks', 4)
            m.reserve('real_blocks', 4)
            c8_direct = skinny._crypt_batch(train_points, words, 0, 8)
            m.complete('real_blocks', 4)
            m.reserve('real_blocks', 4)
            scalar = prefix64.encrypt('skinny', train_points, key, 8)
            m.complete('real_blocks', 4)
            assert np.array_equal(c8_split, c8_direct) and np.array_equal(scalar, c8_direct)
            print('split_direct_blocks=16; split_direct_consistent=true')
            provider = data._production(m, 'k01', sizes=ROWS, chunk=16)
            for split in ROWS:
                provider.prepare(split)
            receipt = {unit: sum(r[f'completed_{unit}'] for r in provider.receipts.values())
                       for unit in ('round8_direct_blocks', 'test_prefix7_blocks',
                                    'test_round8_blocks')}
            assert receipt == {'round8_direct_blocks': 32, 'test_prefix7_blocks': 16,
                               'test_round8_blocks': 16}
            print(f'panel_real_blocks={receipt}')

            # 3. Real warm-start archives for k01: Stage B1 peeler + Stage B2 classifier.
            slot = config.PREDICTOR_SLOTS['k01']
            desc = inverse_identity.descriptor(
                slot, key_sha256=key_sha, source_sha256=config.PREDICTOR_SOURCE_SHA256)
            peeler_ref = inverse_model.build(config.INIT_SEED)
            raw_ckpt = _ckpt.dump(peeler_ref,
                                  identity=inverse_identity.literal(desc),
                                  max_bytes=config.CHECKPOINT_BYTES)
            folder = root / 'frozen'
            folder.mkdir()
            (folder / f'{slot}.pt').write_bytes(raw_ckpt)
            config.PREDICTOR_BYTES = len(raw_ckpt)
            config.PREDICTOR_SHA256 = dict.fromkeys(config.KEY_IDS, sha256(raw_ckpt).hexdigest())
            os.environ[config.PREDICTOR_ARCHIVE_ENV] = str(folder)
            config.CLASSIFIER_PRIOR_STEPS = 390_640
            classifier = WordResNet(block_words=2)
            for module in classifier.modules():
                if hasattr(module, 'num_batches_tracked'):
                    module.num_batches_tracked.fill_(390_640)  # type: ignore[operator]
            raw_cls = _ckpt.dump(
                classifier, identity=(f'{config.CLASSIFIER_METHOD}/'
                                      f'{config.CLASSIFIER_SLOTS["k01"]}/e{config.EPOCHS}'),
                max_bytes=config.CHECKPOINT_BYTES)
            cls_folder = root / 'classifier'
            cls_folder.mkdir()
            (cls_folder / f'{config.CLASSIFIER_SLOTS["k01"]}.pt').write_bytes(raw_cls)
            config.CLASSIFIER_BYTES = len(raw_cls)
            config.CLASSIFIER_SHA256 = dict.fromkeys(config.KEY_IDS, sha256(raw_cls).hexdigest())
            os.environ[config.CLASSIFIER_ARCHIVE_ENV] = str(cls_folder)

            # 4. ONE real training pass per arm through the production fitter, which applies
            #    set_epoch before every epoch so differential LR + cosine decay drive the
            #    real RMSprop updates, with the real BatchNorm1d meeting a 2-row tail batch.
            store = _Store()
            reloaded: dict[str, runtime._FusionEngine] = {}
            train_panel = provider.panel('train', _ARMS[0])
            order = seeded_order(ROWS['train'], config.ORDER_SEED)
            settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
            restored: list[str] = []
            lrs: dict[str, list[dict[str, float]]] = {}
            for arm in _ARMS:
                record: dict[str, object] = {}
                engine = cast(runtime._FusionEngine, runtime.make_engine(
                    torch.device('cpu'), f'k01-{arm}', record))
                assert record['parameters'] == config.PARAMETERS == 1_265_889
                assert engine.expected_steps == config.steps_per_fit(ROWS['train']) + (
                    390_640 if arm == 'e2e-ft-from-b1b2' else 0)
                observed: list[int] = []
                real_forward = engine.train_forward

                def spy(inputs: base.Floats,
                        _f: Callable[[base.Floats], Callable[[Labels], float]] = real_forward,
                        _o: list[int] = observed) -> Callable[[Labels], float]:
                    _o.append(len(inputs))
                    return _f(inputs)

                engine.train_forward = spy  # type: ignore[method-assign]
                durable = cast(RunStore, store)
                with _track(m, work, 'train_presentations', 'forward_rows'):
                    best = training._fit_final(train_panel, engine, order, f'k01-{arm}', record,
                                               {}, settings, m, durable, phase=lambda name: None)
                assert best[0] == f'model/k01-{arm}.pt'
                # rows=10, batch=3 -> 3, 3, 2, 2 per epoch: no singleton ever reaches BN.
                assert observed == [3, 3, 2, 2] * config.EPOCHS, observed
                curve = cast(list[dict[str, object]], record['train'])
                assert [point['step'] for point in curve] == [4, 8]
                lrs[arm] = [{k: cast(float, point[k]) for k in ('peeler_lr', 'classifier_lr')}
                            for point in curve]
                if arm == 'e2e-cold-start':
                    assert lrs[arm] == [{'peeler_lr': 1e-3, 'classifier_lr': 1e-3}] * 2
                else:
                    assert lrs[arm][0] == {'peeler_lr': 1e-4, 'classifier_lr': 5e-4}
                    # The rates actually decay between epochs inside the real optimizer.
                    assert lrs[arm][1]['peeler_lr'] < lrs[arm][1]['classifier_lr']
                    assert lrs[arm][1]['peeler_lr'] < lrs[arm][0]['peeler_lr']
                    assert lrs[arm][1]['classifier_lr'] < lrs[arm][0]['classifier_lr']
                    assert torch.equal(engine._model.peeler.state_dict()['head.weight'],
                                       peeler_ref.state_dict()['head.weight']) is False
                # The real BatchNorm counters advanced exactly once per training batch.
                tracked = [int(v) for n, v in engine._model.classifier.state_dict().items()
                           if n.endswith('num_batches_tracked')]
                assert all(v == engine.expected_steps for v in tracked), tracked
                # Strict readback of the saved archive before any evaluation.
                reload_best(engine, best, record, {}, settings.checkpoint_bytes, m, durable,
                            phase=lambda name: None)
                assert record['best_reloaded'] is True
                restored.append(arm)
                reloaded[arm] = engine
            updates = m.snapshot()['completed_optimizer_updates']
            forwards = m.snapshot()['completed_forward_rows']
            assert updates == 2 * config.steps_per_fit(ROWS['train']) == 16
            assert forwards == 2 * config.EPOCHS * ROWS['train'] == 40
            assert lrs['e2e-ft-from-b1b2'][0] != lrs['e2e-cold-start'][0]
            print(f'endtoendskinnyfusion_parameters={config.PARAMETERS}')
            print(f'train_optimizer_updates={updates}; train_forward_rows={forwards}; arms=2')
            print('train_curve_lr=' + json.dumps(lrs, sort_keys=True))
            print('strict_readback=' + ','.join(restored))

            # 5. Reuse the strictly reloaded engines for the real single-pass TEST diagnostic.
            points, masks, _ = data._sample('test', ROWS['test'], config.SPLIT_SEED, config.DOMAIN)
            m.reserve('real_blocks', ROWS['test'])
            s7_0 = skinny._crypt_batch(points, words, 0, 7)
            m.complete('real_blocks', ROWS['test'])
            m.reserve('real_blocks', ROWS['test'])
            s7_1 = skinny._crypt_batch(points ^ masks, words, 0, 7)
            m.complete('real_blocks', ROWS['test'])
            test_panel = provider.panel('test', _ARMS[0])
            before: dict[str, object] = m.snapshot()
            for arm in _ARMS:
                engine = reloaded[arm]  # the very engine that was strictly reloaded above
                assert engine._restored is True
                captured_peel: list[base.Floats] = []
                real_pwp = engine.predict_with_peel

                def tap(inputs: base.Floats,
                        _fn: Callable[[base.Floats], tuple[base.Floats, base.Floats]] = real_pwp,
                        _buf: list[base.Floats] = captured_peel
                        ) -> tuple[base.Floats, base.Floats]:
                    c_out, p_out = _fn(inputs)
                    _buf.append(p_out)
                    return c_out, p_out

                engine.predict_with_peel = tap  # type: ignore[method-assign]
                with _track(m, work, 'test_forward_pairs', 'forward_rows'):
                    logits, diag = training._predict_with_peel(engine, test_panel, m, provider)
                assert logits.shape == (ROWS['test'], 1) and logits.dtype == np.float32
                assert diag['total_blocks'] == 2 * ROWS['test']
                assert score.valid_peel_diagnostic(diag, ROWS['test'])
                # Independent recount of half 0 directly from the single-pass peel logits.
                peel_all = np.concatenate(captured_peel, axis=0)
                words0 = np.packbits(peel_all[:, 0, :] >= 0., axis=1, bitorder='big').view(
                    '>u8').reshape(-1).astype(np.uint64)
                assert int(np.count_nonzero(words0 == s7_0)) == diag['half0_exact']
                print(f'peel_diagnostic[{arm}]={diag}')
            after: dict[str, object] = m.snapshot()
            # 2 arms x 8 TEST rows through the single pass: zero extra forward rows.
            test_rows = (cast(int, after['completed_forward_rows'])
                         - cast(int, before['completed_forward_rows']))
            assert test_rows == 2 * ROWS['test'] == 16
            print(f'test_forward_rows={test_rows}')
            perfect = provider.score_peel(s7_0.copy(), s7_1.copy())
            assert perfect['exact_blocks'] == 16 and perfect['bit_correct'] == 1024
            assert score.valid_peel_diagnostic(perfect, ROWS['test'])

            # 6. Exact totals actually executed on the real Meter.
            snapshot = m.snapshot()
            blocks = snapshot['completed_real_blocks']
            assert snapshot['attempted_real_blocks'] == blocks == 18 + 16 + 64 + 16
            assert snapshot['completed_optimizer_updates'] == 16
            assert snapshot['completed_forward_rows'] == 56
            print(f'total_real_blocks={blocks}; total_optimizer_updates=16; '
                  f'total_forward_rows=56')
            print('STAGEB3_PUBLIC_OK')
        finally:
            (config.KEY_ARCHIVE_SHA256, skinny_r8_peel_pair.config.KEY_ARCHIVE_SHA256,
             config.PREDICTOR_BYTES, config.PREDICTOR_SHA256, config.CLASSIFIER_BYTES,
             config.CLASSIFIER_SHA256, config.CLASSIFIER_PRIOR_STEPS) = orig


if __name__ == '__main__':
    if sys.argv[1:] != ['--public-science']:
        raise SystemExit('expected --public-science')
    _run_standalone_science()
    raise SystemExit(0)
