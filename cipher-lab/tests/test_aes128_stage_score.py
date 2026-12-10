from __future__ import annotations

import copy
import json
from math import log, sqrt
from typing import cast

import numpy as np
import pytest

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, _encode


def _fixture(rows: int = 256) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.uint8]],
                                       np.ndarray[tuple[int, ...], np.dtype[np.float32]]]:
    # Handcrafted deterministic labels and one error per row, distributed across all positions.
    labels = np.zeros((rows, 128), dtype=np.uint8)
    logits = np.full((rows, 128), -1., dtype=np.float32)
    logits[np.arange(rows), np.arange(rows) % 128] = 1.
    return labels, logits


def test_model_positions_only_full_order_denominators_and_interval_families() -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import score as old
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import score

    labels, logits = _fixture()
    result = score.measure(labels, logits, positive_counts=[0] * 128, train_rows=256)
    model = cast(dict[str, object], result['model'])
    constant = cast(dict[str, object], result['constant'])
    assert 'positions' not in constant
    assert constant == old.measure(labels, logits, positive_counts=[0] * 128,
                                   train_rows=256)['constant']
    positions = cast(list[dict[str, object]], model['positions'])
    assert len(positions) == 128
    radius = sqrt(log(2 * 256 / .05) / (2 * 256))
    assert positions == [{'correct_bits': 254, 'total_bits': 256, 'accuracy': 254 / 256,
                          'ci_lo': max(0., 254 / 256 - radius),
                          'ci_hi': min(1., 254 / 256 + radius)}] * 128
    assert sum(cast(int, p['correct_bits']) for p in positions) == model['correct_bits']
    assert model['correct_bits'] == 256 * 127 and model['correct_blocks'] == 0
    center = 127 / 128
    radius = sqrt(log(2 * 2 / .05) / (2 * 256))
    assert model['ci_lo'] == max(0., center - radius)
    assert model['ci_hi'] == min(1., center + radius)
    assert score.valid_metrics(json.loads(json.dumps(result)), 256)
    public = json.dumps(result)
    forbidden = ('labels', 'positive_counts', 'label_sha', 'key_path')
    assert all(name not in public for name in forbidden)


def test_shared_family_default_unchanged_explicit_two_and_validation() -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import score as old

    labels, logits = _fixture()
    args: dict[str, object] = {'positive_counts': [0] * 128, 'train_rows': 256}
    # Explicit kwargs below keep the TRAIN statistics solely in the scoring call.
    original = old.measure(labels, logits, positive_counts=args['positive_counts'], train_rows=256)
    eight = old.measure(labels, logits, positive_counts=[0] * 128, train_rows=256, family=8)
    two = old.measure(labels, logits, positive_counts=[0] * 128, train_rows=256, family=2)
    assert original == eight and two != eight
    assert old.valid_metrics(original, 256) and old.valid_metrics(two, 256, family=2)
    assert not old.valid_metrics(two, 256)
    assert old._interval(.5, 256) == old._interval(.5, 256, family=8)
    for invalid in (0, -1, True, 2.0):
        with pytest.raises(ValueError, match='family'):
            old.measure(labels, logits, positive_counts=[0] * 128, train_rows=256,
                        family=cast(int, invalid))
        assert not old.valid_metrics(two, 256, family=cast(int, invalid))


@pytest.fixture
def saved() -> dict[str, object]:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import score

    labels, logits = _fixture()
    return score.measure(labels, logits, positive_counts=[0] * 128, train_rows=256)


@pytest.mark.parametrize('mutation', [
    'missing', 'extra', 'length', 'denominator', 'bool', 'accuracy', 'ci', 'family',
    'byte', 'total', 'blocks', 'constant_positions', 'positive_counts', 'gain', 'bce',
])
def test_valid_metrics_reconciles_every_saved_aggregate(
    saved: dict[str, object], mutation: str,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import score

    model = cast(dict[str, object], saved['model'])
    constant = cast(dict[str, object], saved['constant'])
    positions = cast(list[dict[str, object]], model['positions'])
    if mutation == 'missing':
        del model['positions']
    elif mutation == 'extra':
        positions[0]['label'] = 0
    elif mutation == 'length':
        positions.pop()
    elif mutation == 'denominator':
        positions[0]['total_bits'] = 255
    elif mutation == 'bool':
        positions[0]['correct_bits'] = True
    elif mutation == 'accuracy':
        positions[0]['accuracy'] = .5
    elif mutation == 'ci':
        positions[0]['ci_hi'] = 0.
    elif mutation == 'family':
        model['ci_lo'] = max(0., 127 / 128 - sqrt(log(320) / 512))
    elif mutation == 'byte':
        # Preserve the overall sum, but swap two unequal positions across byte groups.
        positions[0], positions[8] = copy.deepcopy(positions[0]), copy.deepcopy(positions[8])
        for index, hits in ((0, 253), (8, 255)):
            center = hits / 256
            radius = sqrt(log(10240) / 512)
            positions[index].update(correct_bits=hits, accuracy=center,
                                    ci_lo=max(0., center - radius), ci_hi=min(1., center + radius))
    elif mutation == 'total':
        model['correct_bits'] = 0
    elif mutation == 'blocks':
        model.update(correct_blocks=255, block_accuracy=255 / 256)
    elif mutation == 'constant_positions':
        constant['positions'] = positions
    elif mutation == 'positive_counts':
        saved['positive_counts'] = [0] * 128
    elif mutation == 'gain':
        saved['bce_gain'] = 0.
    else:
        constant['bce'] = float('nan')
    assert not score.valid_metrics(saved, 256)


@pytest.mark.parametrize('rows', [0, -1, True, 256., 255, None])
def test_valid_metrics_bad_rows(saved: dict[str, object], rows: object) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import score

    assert not score.valid_metrics(saved, rows)


def test_positions_remain_in_original_msb0_order_not_sorted_by_accuracy() -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import score

    labels = np.zeros((256, 128), dtype=np.uint8)
    logits = np.full((256, 128), -1., dtype=np.float32)
    logits[:1, 0] = 1.
    logits[:8, 7] = 1.
    logits[:16, 8] = 1.
    logits[:128, 127] = 1.
    result = score.measure(labels, logits, positive_counts=[0] * 128, train_rows=256)
    model = cast(dict[str, object], result['model'])
    positions = cast(list[dict[str, object]], model['positions'])
    expected = [256] * 128
    expected[0], expected[7], expected[8], expected[127] = 255, 248, 240, 128
    assert [p['correct_bits'] for p in positions] == expected
    assert [p['total_bits'] for p in positions] == [256] * 128
    assert score.valid_metrics(result, 256)


def test_bad_inputs_still_use_shared_strict_validation() -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import score

    labels, logits = _fixture()
    for counts, rows in (([True] * 128, 1), ([0] * 127, 1), ([0] * 128, True)):
        with pytest.raises(ValueError):
            score.measure(labels, logits, positive_counts=counts, train_rows=rows)
    with pytest.raises(ValueError, match='labels'):
        score.measure(labels.astype(np.int8), logits, positive_counts=[0] * 128, train_rows=256)
    with pytest.raises(ValueError, match='logits'):
        score.measure(labels, logits.astype(np.float64), positive_counts=[0] * 128, train_rows=256)


@pytest.mark.parametrize('arm', ['model', 'constant'])
def test_wrong_bit_bce_zero_rejected_even_with_consistent_gain(arm: str) -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import score as old
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import score

    labels, logits = _fixture()
    # Each arm has exactly one wrong bit per row; constant predicts bit zero as one.
    result = score.measure(labels, logits, positive_counts=[256] + [0] * 127, train_rows=256)
    assert score.valid_metrics(result, 256)
    fields = cast(dict[str, object], result[arm])
    assert cast(int, fields['total_bits']) - cast(int, fields['correct_bits']) == 256
    fields['bce'] = 0.
    model = cast(dict[str, object], result['model'])
    constant = cast(dict[str, object], result['constant'])
    result['bce_gain'] = cast(float, constant['bce']) - cast(float, model['bce'])
    assert not score.valid_metrics(result, 256)
    # The old validator's behavior is deliberately unchanged by this new guard.
    legacy = {**result, 'model': {k: v for k, v in model.items() if k != 'positions'}}
    assert old.valid_metrics(legacy, 256, family=2)


@pytest.mark.parametrize('arm', ['model', 'constant'])
@pytest.mark.parametrize('deficit, accepted', [(1e-12, True), (1e-8, False)])
def test_bce_lower_bound_has_only_small_numerical_tolerance(
    arm: str, deficit: float, accepted: bool,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import score

    labels, logits = _fixture()
    result = score.measure(labels, logits, positive_counts=[256] + [0] * 127, train_rows=256)
    fields = cast(dict[str, object], result[arm])
    fields['bce'] = log(2) / 128 - deficit
    model = cast(dict[str, object], result['model'])
    constant = cast(dict[str, object], result['constant'])
    result['bce_gain'] = cast(float, constant['bce']) - cast(float, model['bce'])
    assert score.valid_metrics(result, 256) is accepted


def test_confident_correct_predictions_keep_actual_tiny_positive_bce_valid() -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import score

    labels = np.zeros((2, 128), dtype=np.uint8)
    logits = np.full((2, 128), -100., dtype=np.float32)
    result = score.measure(labels, logits, positive_counts=[0] * 128, train_rows=256)
    model = cast(dict[str, object], result['model'])
    assert model['correct_bits'] == model['total_bits'] == 256
    assert 0. < cast(float, model['bce']) < 1e-40
    assert score.valid_metrics(result, 2)


@pytest.mark.parametrize('near_random', [False, True])
def test_two_full_cells_compact_evidence_under_unchanged_runstore_ceiling(
    near_random: bool,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config, score

    cells: dict[str, object] = {}
    for target in config.TARGETS:
        cell: dict[str, object] = {'panel_audit': {
            split: {'rows': rows, 'plaintext_sha256': config.PLAINTEXT_SHA256[split]}
            for split, rows in config.SPLIT_ROWS.items()}}
        for split, rows in config.SPLIT_ROWS.items():
            labels, logits = _fixture(rows)
            if near_random:
                # Non-clipped, long decimal intervals and varying per-position accuracies.
                predictions = np.arange(rows)[:, None] % 257 >= (np.arange(128) % 11 + 124)
                logits[:] = np.where(predictions, 1., -1.)
            cell[split] = score.measure(labels, logits, positive_counts=[0] * 128,
                                        train_rows=config.SPLIT_ROWS['train'])
            assert score.valid_metrics(cell[split], rows)
        cells[target] = cell
    encoded = _encode({'cells': cells})
    print(f'near_random={near_random} compact_two_cells_bytes={len(encoded)} '
          f'ceiling={_MAX_FAILURE_EVIDENCE}')
    assert _MAX_FAILURE_EVIDENCE == 128 * 1024
    assert len(encoded) < _MAX_FAILURE_EVIDENCE
