"""Frozen CHAM extension recipe and saved-score boundary fixtures."""
from __future__ import annotations

import json
from math import log, sqrt
from pathlib import Path

import pytest
from cipher_lab_plugins.direct_block.direct_boundary_cham import config, score

from cipher_lab.artifacts import ArtifactError


def test_recipe() -> None:
    recipe = config.recipe()
    assert recipe == json.loads(
        Path('configs/direct-block-direct-boundary-cham.json').read_text(encoding='utf8'))
    assert recipe['run_id'] == 'innovation2-cham-boundary-20261220'
    assert recipe['method'] == 'direct-block-direct-boundary-cham-v1'
    assert recipe['source_pin_env'] == 'DIRECT_BOUNDARY_CHAM_SOURCE_SHA256'
    assert recipe['fits'] == 12
    assert recipe['slots'] == [f'cham-r{r}-k{k}' for r in range(27, 33) for k in ('01', '02')]
    assert recipe['rounds'] == {'cham': [27, 28, 29, 30, 31, 32]}
    assert recipe['differences'] == {'cham': 0x8000400000000000}
    assert recipe['cham_variant'] == 'original CHAM-64/128'
    assert recipe['split_rows'] == {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
    test_ci = recipe['test_ci']
    assert isinstance(test_ci, dict) and test_ci['family'] == 12
    assert config.CI_FAMILY == len(config.SLOTS) == 12
    gpu = recipe['gpu']
    assert isinstance(gpu, dict) and gpu['physical_index'] == 0
    assert isinstance(gpu, dict) and gpu['uuid'] == 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
    assert config.WALL_SECONDS == config.CPU_SECONDS == 72 * 3600
    assert config.work_caps() == {
        'fits': 12, 'train_presentations': 1_200_000_000,
        'optimizer_updates': 4_687_680, 'dev_forward_pairs': 98_304,
        'test_forward_pairs': 3_145_728, 'panel_blocks': 126_488_064,
        'kat_blocks': 34,
    }
    assert config.work_caps(test=False)['test_forward_pairs'] == 0
    assert config.CAPS == dict(real_blocks=126_488_098, null_words=0,
                               optimizer_updates=4_687_680, forward_rows=1_203_244_032)


def test_boundary_prev_above_candidate_and_next_equivalent() -> None:
    rows = config.SPLIT_ROWS['test']
    expected_radius = sqrt(log(2 * 12 / .05) / (2 * rows))
    chance = score.interval(rows // 2, rows)
    assert chance['radius'] == pytest.approx(expected_radius, rel=0., abs=1e-15)
    assert chance['ci_lo'] == pytest.approx(.5 - expected_radius, rel=0., abs=1e-15)
    assert chance['ci_hi'] == pytest.approx(.5 + expected_radius, rel=0., abs=1e-15)
    intervals = {slot: score.interval(rows // 2, rows) for slot in config.SLOTS}
    for slot in ('cham-r27-k01', 'cham-r27-k02'):
        intervals[slot] = score.interval(140_000, rows)
    decision = score.boundaries(intervals)['cham']
    assert decision == {'boundary': 28, 'reason': 'BRACKETED',
                        'suggested_predictor_offset': 27}
    # The next round must also be equivalent for both keys.
    intervals['cham-r29-k02'] = score.interval(140_000, rows)
    assert score.boundaries(intervals)['cham']['boundary'] is None
    # A later candidate brackets only when the earlier rounds were above chance too.
    intervals = {slot: score.interval(rows // 2, rows) for slot in config.SLOTS}
    for r in (27, 28, 29, 30):
        for key in ('k01', 'k02'):
            intervals[f'cham-r{r}-{key}'] = score.interval(140_000, rows)
    decision = score.boundaries(intervals)['cham']
    assert decision == {'boundary': 31, 'reason': 'BRACKETED',
                        'suggested_predictor_offset': 30}
    # A single-key interval that straddles the upper equivalence edge is neither
    # equivalent nor above chance, and must not be classified as a reversal.
    straddle = score.interval(131_727, rows)
    assert straddle['ci_lo'] < .5 < .505 < straddle['ci_hi']
    for candidate in ('r28', 'r29'):
        intervals = {slot: score.interval(rows // 2, rows) for slot in config.SLOTS}
        for key in ('k01', 'k02'):
            intervals[f'cham-r27-{key}'] = score.interval(140_000, rows)
        intervals[f'cham-{candidate}-k02'] = straddle
        assert score.boundaries(intervals)['cham'] == {
            'boundary': None, 'reason': 'UNBRACKETED', 'suggested_predictor_offset': None,
        }


def test_boundary_incomplete_and_contradictory() -> None:
    rows = config.SPLIT_ROWS['test']
    intervals = {slot: score.interval(rows // 2, rows) for slot in config.SLOTS}
    del intervals['cham-r32-k02']
    assert score.boundaries(intervals)['cham'] == {
        'boundary': None, 'reason': 'INCOMPLETE', 'suggested_predictor_offset': None,
    }
    intervals = {slot: score.interval(rows // 2, rows) for slot in config.SLOTS}
    intervals['cham-r27-k01'] = score.interval(140_000, rows)
    intervals['cham-r29-k01'] = score.interval(140_000, rows)
    assert score.boundaries(intervals)['cham'] == {
        'boundary': None, 'reason': 'CONTRADICTORY', 'suggested_predictor_offset': None,
    }
    assert score.interval(131_072, rows)['radius'] == pytest.approx(
        score.interval(rows // 2, rows)['radius'])
    with pytest.raises(ValueError, match='invalid TEST counts'):
        score.interval(1, 0)
    with pytest.raises(ValueError, match='invalid TEST counts'):
        score.interval(-1, 4)
    assert isinstance(ArtifactError, type)
