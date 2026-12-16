"""Frozen recipe and saved-score boundary fixtures."""
from __future__ import annotations

import json
from pathlib import Path

from cipher_lab_plugins.direct_block.direct_boundary import config, score


def test_recipe() -> None:
    recipe = config.recipe()
    assert recipe == json.loads(Path('configs/direct-block-direct-boundary.json').read_text())
    assert recipe['run_id'] == 'innovation2-direct-boundary-20261216'
    assert recipe['fits'] == 40
    assert recipe['split_rows'] == {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
    assert 'simon-r12-k01' in recipe['slots']  # type: ignore[operator]
    assert config.WALL_SECONDS == config.CPU_SECONDS == 72 * 3600
    assert config.work_caps()['train_presentations'] == 4_000_000_000
    assert config.CAPS == dict(real_blocks=421_627_050, null_words=0,
                               optimizer_updates=15_625_600, forward_rows=4_010_813_440)


def test_boundary() -> None:
    rows = config.SPLIT_ROWS['test']
    intervals = {slot: score.interval(rows // 2, rows) for slot in config.SLOTS}
    for slot in ('simon-r12-k01', 'simon-r12-k02'):
        intervals[slot] = score.interval(140_000, rows)
    assert score.boundaries(intervals)['simon']['boundary'] == 13
    assert score.boundaries(intervals)['skinny']['boundary'] is None
    intervals['simon-r15-k02'] = score.interval(140_000, rows)
    assert score.boundaries(intervals)['simon']['boundary'] is None
    del intervals['skinny-r7-k01']
    assert all(entry['boundary'] is None for entry in score.boundaries(intervals).values())


def test_single_key_equivalence_reversal() -> None:
    rows = 262_144
    intervals = {slot: score.interval(131_072, rows) for slot in config.SLOTS}
    for slot in ('simon-r12-k02', 'simon-r13-k01', 'simon-r13-k02'):
        intervals[slot] = score.interval(140_000, rows)
    assert score.boundaries(intervals)['simon'] == {
        'boundary': None, 'reason': 'CONTRADICTORY', 'suggested_predictor_offset': None,
    }
    intervals['simon-r12-k01'] = score.interval(140_000, rows)
    assert score.boundaries(intervals)['simon']['boundary'] == 14
