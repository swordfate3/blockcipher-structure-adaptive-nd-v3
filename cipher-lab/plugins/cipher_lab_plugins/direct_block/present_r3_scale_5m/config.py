"""Frozen expanded TRAIN recipe and inherited K01 pins. Stdlib only."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ..present_r3_group_diagnostic import config as diagnostic
from ..present_r3_group_diagnostic.config import PanelPin as PanelPin
from ..present_r3_group_diagnostic.config import Trial as Trial
from ..present_r3_key_control import config as parent

METHOD = 'direct-block-present80-r3-scale-5m-v1'
RUN_ID = 'innovation2-present80-r3-scale-5m-20261202'
PARENT_RUN_ID = 'innovation2-present80-r3-group-diagnostic-20261202'
WALL_SECONDS = 8100
CPU_SECONDS = diagnostic.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = diagnostic.RSS_BYTES, diagnostic.OUTPUT_BYTES
KEY_ID, WIRING_SHA256, PREFLIGHT = diagnostic.KEY_ID, diagnostic.WIRING_SHA256, diagnostic.PREFLIGHT
TRAIN_PREFIX, TEST = diagnostic.TRAIN, diagnostic.TEST
TRAIN_ROWS, WINDOW_ROWS = 5_000_000, TRAIN_PREFIX.rows
TEST_ROWS, PREFIX_ROWS = TEST.rows, TRAIN_PREFIX.rows
EPOCHS, BATCH_SIZE, ORDER_SEED = parent.EPOCHS, parent.BATCH_SIZE, parent.ORDER_SEED
PANEL_SHA256 = 'e05fe6ca865ceeb009449412d9e6c689bb3c86c2ffef9464765430061e6f5143'
TRAIN_PANEL_SHA256 = '0484ab78aea71e4cdef720288b81cb72a8e3e56dfa08ad4dd4f9ad9131395ae0'
TEST_PANEL_SHA256, PREFIX_PANEL_SHA256 = parent.TEST_PANEL_SHA256, parent.TRAIN_PANEL_SHA256
CAPS = Counts(real_blocks=parent.KAT_BLOCKS + TRAIN_ROWS + TEST_ROWS, null_words=0,
              optimizer_updates=diagnostic.CAPS['optimizer_updates'],
              forward_rows=diagnostic.CAPS['forward_rows'])

TRIALS = {trial.run_id: trial for trial in (
    Trial(f'{RUN_ID}-s{old.seed}', old.slot, old.seed) for old in diagnostic.TRIALS.values()
)}


def panel_metadata() -> dict[str, object]:
    return {'sha256': PANEL_SHA256, 'train_sha256': TRAIN_PANEL_SHA256,
            'test_sha256': TEST_PANEL_SHA256, 'train_rows': TRAIN_ROWS,
            'test_rows': TEST_ROWS, 'encoding': parent.PANEL_ENCODING, 'unique': True,
            'prefix_rows': PREFIX_ROWS, 'prefix_sha256': PREFIX_PANEL_SHA256}


def recipe(trial: Trial) -> dict[str, object]:
    old_trial = diagnostic.TRIALS[f'{PARENT_RUN_ID}-s{trial.seed}']
    value = diagnostic.recipe(old_trial)
    train_presentations = EPOCHS * WINDOW_ROWS
    complete_passes, partial_pass_rows = divmod(train_presentations, TRAIN_ROWS)
    value.update(
        method=METHOD, run_id=trial.run_id, parent_run_id=PARENT_RUN_ID,
        panel={**panel_metadata(), 'domain': parent.PANEL_DOMAIN, 'seed': parent.PANEL_SEED},
        label_sha256={'train_prefix': TRAIN_PREFIX.label_sha256, 'test': TEST.label_sha256},
        labeled_panel_sha256={'train_prefix': TRAIN_PREFIX.panel_sha256, 'test': TEST.panel_sha256},
        sampling='legacy TRAIN followed by the SHAKE256 stream after the unchanged TEST split',
        order=('concatenate full TRAIN permutations from '
               'SeedSequence([order_seed, zero_based_pass])'),
        selection='final recording window only, no DEV',
        train_rows=TRAIN_ROWS, window_rows=WINDOW_ROWS, complete_passes=complete_passes,
        partial_pass_rows=partial_pass_rows, count_caps=dict(CAPS), wall_seconds=WALL_SECONDS,
    )
    return value


counts = diagnostic.counts
