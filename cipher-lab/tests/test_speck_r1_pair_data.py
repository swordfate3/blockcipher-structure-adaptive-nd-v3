"""The filter uses whole-word equality, only for TRAIN, with no replacement."""
from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import speck_r1_pair_fakes as fakes
from cipher_lab_plugins.direct_block.speck_r1_pair import audit, config, data
from cipher_lab_plugins.direct_block.speck_r1_pair import data as base

if TYPE_CHECKING:
    from pathlib import Path

    from cipher_lab.execution import Meter


def test_frozen_matrix_is_d7_three_arms_per_key() -> None:
    assert config.D_ROUNDS == (7,)
    assert config.ANCHOR_ARMS == ('true', 'predicted', 'predicted-correct')
    assert config.SPLIT_ROWS == {'train': 5_000_000, 'dev': 8_192, 'test': 262_144}
    assert config.SLOTS == tuple(f'{key}-d7-{arm}' for key in ('k01', 'k02')
                                 for arm in config.ANCHOR_ARMS)
    assert len(config.SLOTS) == 6


@pytest.mark.parametrize('key_id', ['k01', 'k02'])
def test_exact_match_filters_train_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        key_id: str) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', fakes.ROWS)
    fakes.artificial_archive(tmp_path, monkeypatch)
    meter = fakes.meter()
    provider = data._production(meter, key_id, fakes.predictor(key_id), seams=fakes.seams())
    for split in fakes.ROWS:
        provider.prepare(split)
        with pytest.raises(ValueError, match='unknown filtered-arm endpoint'):
            provider.panel(split, 12, 'true')
        points, masks, labels = fakes.sample(split)
        errors = fakes.MISSED[key_id] if split == 'train' else (0, 1)
        keep = np.array([i for i in range(len(points)) if split != 'train' or i not in errors])
        for d in config.D_ROUNDS:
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
                # Odd, naturally imbalanced TRAIN survives without rebalance or padding.
                assert expected % 2 == 1 and len(set(filtered_y[:, 0])) == 2
                order = np.array([8, 0, 3, 4, 6, 1, 7, 9, 5, 2], dtype=np.intp)
                rank = {row: index for index, row in enumerate(keep)}
                np.testing.assert_array_equal(provider.project_train_order(order),
                                              [rank[row] for row in order if row in rank])
    assert provider.audit['filtered_train_rows'] == {
        'true': 10, 'predicted': 10, 'predicted-correct': fakes.KEPT[key_id]}
    pairs = cast(dict[str, dict[str, str]], provider.audit['state_pair_sha256'])
    for d in config.D_ROUNDS:
        assert pairs['train'][f'd{d}-predicted-correct'] != pairs['train'][f'd{d}-true']
        for split in ('dev', 'test'):
            assert pairs[split][f'd{d}-predicted-correct'] == pairs[split][f'd{d}-predicted']
    counts = meter.snapshot()
    expected_blocks = 24 + 2 * (20 + fakes.KEPT[key_id] + 3 * 14)
    assert counts['completed_real_blocks'] == expected_blocks
    assert counts['completed_forward_rows'] == 24  # one predictor pass per base row


def test_all_correct_train_keeps_every_row(tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    fakes.tiny_config(monkeypatch)
    fakes.artificial_archive(tmp_path, monkeypatch)
    provider = data._production(fakes.meter(), 'k01', lambda x: x - np.float32(1.),
                                seams=fakes.seams())
    provider.prepare('train')
    points, masks, labels = fakes.sample('train')
    at = np.arange(len(points), dtype=np.intp)
    order = np.array([8, 0, 3, 4, 6, 1, 7, 9, 5, 2], dtype=np.intp)
    projected = provider.project_train_order(order)
    np.testing.assert_array_equal(projected, order)
    assert provider.audit['filtered_train_rows'] == dict.fromkeys(config.ANCHOR_ARMS, len(at))
    for d in config.D_ROUNDS:
        panel = provider.panel('train', d, config.FILTER_ARM)
        assert len(panel) == len(at)
        end = np.uint64(config.ANCHOR_ROUND + d)
        for indices in (at, projected):
            x, y = panel.batch(indices)
            np.testing.assert_array_equal(base._unpack(x[:, :64]), points[indices] ^ end)
            np.testing.assert_array_equal(base._unpack(x[:, 64:]),
                                          points[indices] ^ masks[indices] ^ end)
            np.testing.assert_array_equal(y, labels[indices])


def test_no_matches_fails_instead_of_inventing_train_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fakes.tiny_config(monkeypatch)
    fakes.artificial_archive(tmp_path, monkeypatch)
    provider = data._production(fakes.meter(), 'k01', lambda x: -x, seams=fakes.seams())
    with pytest.raises(audit.EmptyTrainError, match='FILTERED_TRAIN_EMPTY'):
        provider.prepare('train')
    with pytest.raises(ValueError, match='earlier request'):
        provider.prepare('train')
    with pytest.raises(ValueError, match='earlier request'):
        provider.prepare('dev')
    with pytest.raises(ValueError, match='earlier request'):
        provider.panel('train', 7, 'true')
    assert provider.audit['split_rows'] == {'train': 10}
    assert audit.train_rows(provider.audit, 'k01', admit=False) == {
        'true': 10, 'predicted': 10, 'predicted-correct': 0}
    assert (provider.audit['filtered_train_rows_sha256']
            == audit.filtered_rows_digest(provider.audit))


def test_5m_train_counts_with_chunked_artificial_predictors(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fakes.artificial_archive(tmp_path, monkeypatch)
    rows = 5_000_000
    assert config.SPLIT_ROWS['train'] == rows
    sample = fakes.sample('train')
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
    for key_id, bit in (('k01', 11), ('k02', 10)):
        packed_rows.clear()

        def predict(inputs: base.Floats, bits: int = bit) -> base.Floats:
            assert 0 < len(inputs) <= config.BATCH_SIZE
            logits = inputs - np.float32(1.)
            missed = np.all(inputs[:, :bits] == 0., axis=1)
            logits[missed, 63] = -1. - logits[missed, 63]
            return logits

        meter = fakes.meter()
        panel = data._production(meter, key_id, predict, seams=fakes.seams())
        panel.prepare('train')
        retained = int(np.count_nonzero(points >> np.uint64(64 - bit)))
        assert 4_990_000 < retained < rows
        assert panel.audit['filtered_train_rows'] == {
            'true': rows, 'predicted': rows, 'predicted-correct': retained}
        assert meter.snapshot()['completed_real_blocks'] == rows
        assert meter.snapshot()['completed_forward_rows'] == rows
        assert sum(packed_rows) == rows
