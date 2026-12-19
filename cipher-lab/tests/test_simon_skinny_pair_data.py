"""Artificial data-layer checks: two ciphers, filter, split domains and KAT gate."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import simon_skinny_pair_fakes as fakes
from cipher_lab_plugins.direct_block.simon_skinny_pair import audit, config, data
from cipher_lab_plugins.direct_block.simon_skinny_pair import data as base
from plugin_isolation import forbidden

from cipher_lab.ciphers import simon, skinny, suffix64

if TYPE_CHECKING:
    from pathlib import Path

    from cipher_lab.execution import Meter


def test_frozen_matrix_is_two_ciphers_two_keys_three_arms() -> None:
    assert config.CELL_IDS == ('simon-r12-k01', 'simon-r12-k02',
                               'skinny-r7-k01', 'skinny-r7-k02')
    assert len(config.SLOTS) == 12
    assert config.SLOTS[:6] == tuple(
        f'simon-r12-k0{key}-{arm}' for key in (1, 2)
        for arm in ('true', 'predicted', 'predicted-correct'))
    assert config.SLOTS[6:] == tuple(
        f'skinny-r7-k0{key}-{arm}' for key in (1, 2)
        for arm in ('true', 'predicted', 'predicted-correct'))
    assert config.CIPHER_SPECS['simon']['anchor_round'] == 3
    assert config.CIPHER_SPECS['simon']['d'] == 12
    assert config.CIPHER_SPECS['simon']['suffix_round_range'] == (3, 15)
    assert config.CIPHER_SPECS['simon']['difference'] == 0x40
    assert config.CIPHER_SPECS['skinny']['anchor_round'] == 1
    assert config.CIPHER_SPECS['skinny']['d'] == 7
    assert config.CIPHER_SPECS['skinny']['suffix_round_range'] == (1, 8)
    assert config.CIPHER_SPECS['skinny']['difference'] == 0x2000
    assert config.SPLIT_ROWS == {'train': 5_000_000, 'dev': 8_192, 'test': 262_144}
    assert config.KAT_BLOCK_LIMIT == 28
    assert config.CI_FAMILY == 24


def test_old80_archive_slices_follow_plan_offsets(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fakes.artificial_archive(tmp_path, monkeypatch)
    expected = {
        'simon-r12-k01': bytes(range(0, 16)),
        'simon-r12-k02': bytes(range(16, 32)),
        'skinny-r7-k01': bytes(range(32, 40)),
        'skinny-r7-k02': bytes(range(40, 48)),
    }
    for cell, raw in expected.items():
        key, digest = data.read_key(cell)
        assert key == raw and digest == sha256(raw).hexdigest()
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, '0' * 64)
    with pytest.raises(ValueError, match='invalid key archive'):
        data.read_key('simon-r12-k01')
    with pytest.raises(ValueError, match='unknown synthetic key'):
        data.read_key('speck-r7-k01')


@pytest.mark.parametrize('cell', config.CELL_IDS)
def test_exact_match_filters_train_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        cell: str) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', fakes.ROWS)
    fakes.artificial_archive(tmp_path, monkeypatch)
    spec = config.CELL_SPECS[cell]
    cipher, d = spec['cipher'], spec['d']
    meter = fakes.meter()
    provider = data._production(meter, cell, fakes.predictor(cell), seams=fakes.seams())
    for split in fakes.ROWS:
        provider.prepare(split)
        with pytest.raises(ValueError, match='unknown filtered-arm endpoint'):
            provider.panel(split, d + 1, 'true')
        points, masks, labels = fakes.sample(cipher, split)
        errors = fakes.MISSED[cell] if split == 'train' else (0, 1)
        keep = np.array([i for i in range(len(points)) if split != 'train' or i not in errors])
        filtered = provider.panel(split, d, 'predicted-correct')
        predicted = provider.panel(split, d, 'predicted')
        true = provider.panel(split, d, 'true')
        expected = len(keep)
        assert len(filtered) == expected and len(true) == len(predicted) == len(points)
        filtered_x, filtered_y = filtered.batch(np.arange(expected, dtype=np.intp))
        at = np.arange(len(points), dtype=np.intp)
        true_x, true_y = true.batch(at)
        pred_x, pred_y = predicted.batch(at)
        np.testing.assert_array_equal(true_y, labels)
        np.testing.assert_array_equal(pred_y, labels)
        np.testing.assert_array_equal(filtered_y, labels[keep])
        arm_points = pred_x if split != 'train' else true_x
        np.testing.assert_array_equal(filtered_x, arm_points[keep])
        assert np.flatnonzero(np.any(true_x != pred_x, axis=1)).tolist() == list(errors)
        np.testing.assert_array_equal(base._unpack(filtered_x[:, :64])
                                      ^ base._unpack(filtered_x[:, 64:]), masks[keep])
        assert provider.panel(split, d, 'predicted-correct') is filtered
        if split == 'train':
            assert len(set(filtered_y[:, 0])) == 2
            order = np.array([8, 0, 3, 4, 6, 1, 7, 9, 5, 2], dtype=np.intp)
            rank = {row: index for index, row in enumerate(keep)}
            np.testing.assert_array_equal(provider.project_train_order(order),
                                          [rank[row] for row in order if row in rank])
    assert provider.audit['filtered_train_rows'] == {
        'true': 10, 'predicted': 10, 'predicted-correct': fakes.KEPT[cell]}
    pairs = cast(dict[str, dict[str, str]], provider.audit['state_pair_sha256'])
    assert pairs['train'][f'd{d}-predicted-correct'] != pairs['train'][f'd{d}-true']
    for split in ('dev', 'test'):
        assert pairs[split][f'd{d}-predicted-correct'] == pairs[split][f'd{d}-predicted']
    counts = meter.snapshot()
    expected_blocks = 24 + 2 * (20 + fakes.KEPT[cell] + 3 * 14)
    assert counts['completed_real_blocks'] == expected_blocks
    assert counts['completed_forward_rows'] == 24  # one predictor pass per base row


@pytest.mark.parametrize('cell', ['simon-r12-k01', 'skinny-r7-k01'])
def test_all_correct_train_keeps_every_row_and_endpoint_round(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell: str) -> None:
    fakes.tiny_config(monkeypatch)
    fakes.artificial_archive(tmp_path, monkeypatch)
    spec = config.CELL_SPECS[cell]
    cipher, d, endpoint = spec['cipher'], spec['d'], spec['endpoint_round']
    provider = data._production(fakes.meter(), cell, lambda x: x - np.float32(1.),
                                seams=fakes.seams())
    provider.prepare('train')
    points, masks, labels = fakes.sample(cipher, 'train')
    at = np.arange(len(points), dtype=np.intp)
    order = np.array([8, 0, 3, 4, 6, 1, 7, 9, 5, 2], dtype=np.intp)
    np.testing.assert_array_equal(provider.project_train_order(order), order)
    assert provider.audit['filtered_train_rows'] == dict.fromkeys(config.ANCHOR_ARMS, len(at))
    panel = provider.panel('train', d, config.FILTER_ARM)
    assert len(panel) == len(at)
    for indices in (at, order):
        x, y = panel.batch(indices)
        np.testing.assert_array_equal(base._unpack(x[:, :64]), points[indices] ^ endpoint)
        np.testing.assert_array_equal(base._unpack(x[:, 64:]),
                                      points[indices] ^ masks[indices] ^ endpoint)
        np.testing.assert_array_equal(y, labels[indices])
    assert provider.audit['suffix_round_range'] == list(spec['suffix_round_range'])


def test_half_open_round_trace_uses_planned_wiring(
        monkeypatch: pytest.MonkeyPatch) -> None:
    simon_key = bytes.fromhex('00112233445566778899aabbccddeeff')
    skinny_key = bytes.fromhex('0011223344556677')
    points = np.array([0x1111111122222222, 0x3333333344444444], dtype=np.uint64)
    calls: list[tuple[str, int, int]] = []

    def batch(cipher: str) -> Callable[[base.Words, tuple[int, ...], int, int], base.Words]:
        def call(x: base.Words, words: tuple[int, ...], start: int, stop: int) -> base.Words:
            calls.append((cipher, start, stop))
            if cipher == 'simon':
                assert words == (0xccddeeff, 0x8899aabb, 0x44556677, 0x00112233)
                scale = np.uint64(0x10)
            else:
                assert words == (0x44556677, 0x00112233)
                scale = np.uint64(0x100)
            out = x.copy()
            for index in range(start, stop):
                out ^= np.uint64(index + 1) * scale
            return out
        return call

    def continue_blocks(cipher: str, states: base.Words, key: bytes, rounds: int) -> base.Words:
        calls.append((cipher, 3, rounds))
        assert cipher == 'simon' and rounds == 15 and len(key) == 16
        return states ^ np.uint64(0x15)

    monkeypatch.setattr(suffix64, 'continue_blocks', continue_blocks)
    monkeypatch.setattr(simon, '_crypt_batch', batch('simon'))
    monkeypatch.setattr(skinny, '_crypt_batch', batch('skinny'))
    assert data._key_words('simon', simon_key) == (0xccddeeff, 0x8899aabb, 0x44556677, 0x00112233)
    assert data._key_words('skinny', skinny_key) == (0x44556677, 0x00112233)
    simon_anchor = data._anchor('simon', points, simon_key)
    data._resume('simon', simon_anchor, simon_key, 15)
    skinny_anchor = data._anchor('skinny', points, skinny_key)
    data._resume('skinny', skinny_anchor, skinny_key, 8)
    assert calls == [('simon', 0, 3), ('simon', 3, 15), ('skinny', 0, 1), ('skinny', 1, 8)]
    monkeypatch.setattr(suffix64, 'continue_blocks', forbidden)
    for bad in (7, 14, 16, True):
        with pytest.raises(ValueError, match='15'):
            data._resume('simon', simon_anchor, simon_key, bad)
    for bad in (3, 7, 9, True):
        with pytest.raises(ValueError, match='8'):
            data._resume('skinny', skinny_anchor, skinny_key, bad)


@pytest.mark.parametrize('cell', ['simon-r12-k01', 'skinny-r7-k02'])
@pytest.mark.parametrize('retained', [0, 1])
def test_no_matches_or_singleton_fails_after_receipt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell: str, retained: int) -> None:
    fakes.tiny_config(monkeypatch)
    fakes.artificial_archive(tmp_path, monkeypatch)
    cipher = config.CELL_SPECS[cell]['cipher']
    points = fakes.sample(cipher, 'train')[0]
    target = points[:retained]

    def predict(inputs: base.Floats) -> base.Floats:
        logits = inputs - np.float32(1.)
        wrong = ~np.isin(base._unpack(inputs), target)
        logits[wrong, 0] = -1. - logits[wrong, 0]
        return logits

    provider = data._production(fakes.meter(), cell, predict, seams=fakes.seams())
    expected_reason = ('FILTERED_TRAIN_EMPTY' if retained == 0
                       else 'FILTERED_TRAIN_SINGLETON')
    with pytest.raises(audit.FilteredTrainError, match=expected_reason):
        provider.prepare('train')
    with pytest.raises(ValueError, match='earlier request'):
        provider.prepare('train')
    with pytest.raises(ValueError, match='earlier request'):
        provider.panel('train', config.CELL_SPECS[cell]['d'], 'true')
    receipt = provider.audit
    assert receipt['split_rows'] == {'train': 10}
    assert audit.train_rows(receipt, cell, admit=False) == {
        'true': 10, 'predicted': 10, 'predicted-correct': retained}
    assert receipt['filtered_train_rows_sha256'] == audit.filtered_rows_digest(receipt)


def test_5m_train_counts_with_chunked_predictor(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fakes.artificial_archive(tmp_path, monkeypatch)
    cell = 'simon-r12-k01'
    cipher = 'simon'
    rows = 5_000_000
    assert config.SPLIT_ROWS['train'] == rows
    sample = fakes.sample(cipher, 'train')
    points = sample[0]
    monkeypatch.setattr(data, '_sample', lambda *args: sample)
    pack = base._predict_words
    packed_rows: list[int] = []

    def pack_chunk(meter: Meter, predict: base.Predict, chunk: base.Words,
                   batch: int) -> base.Words:
        assert len(chunk) <= config.CHUNK_ROWS
        packed_rows.append(len(chunk))
        return pack(meter, predict, chunk, batch)

    monkeypatch.setattr(base, '_predict_words', pack_chunk)

    def predict(inputs: base.Floats) -> base.Floats:
        assert 0 < len(inputs) <= config.BATCH_SIZE
        logits = inputs - np.float32(1.)
        missed = np.all(inputs[:, :11] == 0., axis=1)
        logits[missed, 63] = -1. - logits[missed, 63]
        return logits

    meter = fakes.meter()
    panel = data._production(meter, cell, predict, seams=fakes.seams())
    panel.prepare('train')
    retained = int(np.count_nonzero(points >> np.uint64(64 - 11)))
    assert 4_990_000 < retained < rows
    assert panel.audit['filtered_train_rows'] == {
        'true': rows, 'predicted': rows, 'predicted-correct': retained}
    assert meter.snapshot()['completed_real_blocks'] == rows
    assert meter.snapshot()['completed_forward_rows'] == rows
    assert sum(packed_rows) == rows


@pytest.mark.parametrize('fault', ['', 'simon-kat', 'skinny-kat', 'simon-suffix', 'skinny-suffix'])
def test_public_gate_actual_calls_and_partial_receipt(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    meter = fakes.meter()
    calls: list[tuple[str, str, int]] = []
    tags = {
        'simon': (bytes.fromhex('1b1a1918131211100b0a090803020100'), 0x656B696C20646E75,
                  44, 0x44C8FC20B9DFA07A, 3, 15),
        'skinny': (bytes.fromhex('f5269826fc681238'), 0x06034F957724D19D,
                   32, 0xBB39DFB2429B8AC7, 1, 8),
    }

    def prefix(cipher: str, x: base.Words, key: bytes, rounds: int) -> base.Words:
        calls.append((cipher, 'prefix', rounds))
        public_key, point, full, answer, anchor_r, endpoint = tags[cipher]
        assert key == public_key
        if rounds == full:
            return np.array([0 if cipher == 'simon' and fault == 'simon-kat'
                             else answer], dtype=np.uint64)
        assert rounds == endpoint
        return x ^ np.uint64(endpoint)

    def batch(cipher: str, x: base.Words, key: bytes, start: int, stop: int) -> base.Words:
        calls.append((cipher, f'batch-{start}', stop))
        public_key, point, full, answer, anchor_r, endpoint = tags[cipher]
        assert key == public_key
        if (start, stop) == (0, full):
            if cipher == 'simon' and fault == 'simon-kat':
                return np.array([0], dtype=np.uint64)
            if cipher == 'skinny' and fault == 'skinny-kat':
                return np.array([0], dtype=np.uint64)
            return np.array([answer], dtype=np.uint64)
        assert (start, stop) == (0, anchor_r)
        return x ^ np.uint64(anchor_r)

    def resume(cipher: str, x: base.Words, key: bytes, endpoint: int) -> base.Words:
        calls.append((cipher, 'resume', endpoint))
        public_key, point, full, answer, anchor_r, expected_endpoint = tags[cipher]
        assert key == public_key and endpoint == expected_endpoint
        expected = np.uint64(expected_endpoint)
        if (cipher == 'simon' and fault == 'simon-suffix') or (
                cipher == 'skinny' and fault == 'skinny-suffix'):
            expected = np.uint64(0)
        return x ^ (expected ^ np.uint64(anchor_r))

    monkeypatch.setattr(data, '_prefix', prefix)
    monkeypatch.setattr(data, '_batch', batch)
    monkeypatch.setattr(data, '_resume', resume)
    monkeypatch.setattr(data, '_anchor',
                        lambda cipher, x, key: x ^ np.uint64(tags[cipher][4]))
    monkeypatch.setattr(data, 'read_key', forbidden)
    if fault:
        with pytest.raises(ValueError, match='public'):
            data.verify_public(meter)
    else:
        assert data.verify_public(meter) == 28
    expected_count = {
        '': 28,
        'simon-kat': 2,
        'skinny-kat': 16,
        'simon-suffix': 14,
        'skinny-suffix': 28,
    }[fault]
    assert meter.snapshot()['attempted_real_blocks'] == expected_count
    assert meter.snapshot()['completed_real_blocks'] == expected_count
    assert meter.snapshot()['completed_forward_rows'] == 0
    assert all(call[0] in ('simon', 'skinny') for call in calls)
