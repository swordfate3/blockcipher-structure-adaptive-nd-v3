"""Saved-only report fixtures, including compact failure evidence."""
from __future__ import annotations

import json
from copy import deepcopy
from typing import cast

_RUN = 'innovation2-skinny-r3-fixed-xor-20261207'
_SLOTS = ('skinny-r3-k01', 'skinny-r3-k02')
_REFERENCE = '59330c45caa6a1b18f03cab126d2beed75db7c663484a94240adf3812ad3de46'


def _saved(*, success: bool) -> dict[str, object]:
    model = dict(rows=2, correct_bits=80, correct_blocks=1, total_bits=128, accuracy=.625,
                 block_accuracy=.5, bce=.62123456, ci_lo=.61, ci_hi=.64)
    constant = {**model, 'bce': .69123456}
    groups = {f'row{i}': {'start': i * 16, 'stop': (i + 1) * 16,
                          'model': {'correct_bits': 20, 'total_bits': 32, 'accuracy': .625},
                          'constant': {'correct_bits': 20, 'total_bits': 32, 'accuracy': .625}}
              for i in range(4)}
    entry = {'model': model, 'constant': constant, 'bce_gain': .07, 'groups': groups,
             'comparison': {'run_id': 'innovation2-routed64-r3-20261206', 'run_sha256': _REFERENCE,
                            'rows': 2, 'total_bits': 128, 'correct_bits': 64, 'correct_blocks': 0,
                            'accuracy': .5, 'block_accuracy': 0., 'bce': .75123456,
                            'accuracy_delta': .125, 'delta_ci_lo': .1, 'delta_ci_hi': .15}}
    # A future/uncommitted entry must not appear, even if its metrics are present.
    test = {'keys': dict.fromkeys(_SLOTS, entry),
            'activated': {slot: success or i == 0 for i, slot in enumerate(_SLOTS)},
            'boundary': {'decision': 'IMPROVED'}}
    summary = {'phase': 'COMPLETE' if success else 'TEST_SCORE', 'test': test,
               'retry_count': 0, 'dev_selections': 0}
    if success:
        bridge = {'shape': [1, 16, 4], 'abs_soft': {'finite_count': 64, 'mean': .123456, 'max': .9},
                  'abs_grad': {'finite_count': 64, 'mean': .000031, 'max': .0005}}
        summary['arms'] = {_SLOTS[0]: {
            'train': [{'epoch': 1, 'step': 1, 'train_bce': .71},
                      {'epoch': 100, 'step': 100, 'train_bce': .61}],
            'soft_xor': {'first': {'step': 1, 'bridges': [bridge, bridge]}},
        }}
    if not success:
        summary['arms'] = {_SLOTS[0]: {'soft_xor': {'first': {'step': 1, 'bridges': [
            {'shape': [1, 16, 4], 'abs_soft': {'finite_count': 64, 'mean': .2, 'max': .8},
             'abs_grad': None},
        ]}}}}
    return {'status': 'SUCCEEDED' if success else 'FAILED', 'run_id': _RUN,
            'run_ref': f'data/{_RUN}/run.json', 'run_sha256': 'a' * 64, 'summary': summary,
            'recipe': {'comparison': {'run_id': 'innovation2-routed64-r3-20261206',
                                      'run_sha256': _REFERENCE}},
            'counts': {'wall_elapsed_seconds': 3.25, 'cpu_elapsed_seconds': 2.5, 'rss_bytes': 12345,
                       'attempted_optimizer_updates': 200, 'completed_optimizer_updates': 199}}


def test_saved_report_trio_and_comparison() -> None:
    from cipher_lab_plugins.direct_block.skinny_r3_xor.report import report_files

    saved = _saved(success=True)
    before = deepcopy(saved)
    files = report_files(saved)
    assert saved == before
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    assert json.loads(files['source.json']) == {
        'schema': 1, 'run_id': _RUN, 'run_ref': saved['run_ref'], 'run_sha256': saved['run_sha256'],
    }
    md, html = (files[name].decode() for name in ('report.md', 'index.html'))
    for field in ('IMPROVED', '0.62123456', '0.69123456', '0.75123456', '80/128', '1/2',
                  '64/128', '+12.5000%', 'row0', 'row3', '3.25', '2.50', '12,345',
                  '.123456', _REFERENCE, '探索性'):
        assert field in md and field in html
    for name in ('method-flow', 'fixed-xor', 'train-curves'):
        assert f'id="{name}"' in html and f'index.html#{name}' in md


def test_failure_keeps_only_committed_slots_and_hides_decision() -> None:
    from cipher_lab_plugins.direct_block.skinny_r3_xor.report import report_files

    saved = _saved(success=False)
    md = report_files(saved)['report.md'].decode()
    assert 'FAILED' in md and 'TEST_SCORE' in md and 'IMPROVED' not in md
    assert _SLOTS[0] in md and _SLOTS[1] not in md
    assert '0.75123456' in md and '未记录在线 TRAIN BCE' in md
    assert 'TRAIN 前向序号' in md and '| first | 1 |' in md and '| last |' not in md
    assert '| 0.2 | 0.8 | — | — | — |' in md
    saved['status'] = 'SUCCEEDED'
    cast(dict[str, object], saved['summary'])['phase'] = 'COMPLETE'
    assert 'IMPROVED' not in report_files(saved)['report.md'].decode()
