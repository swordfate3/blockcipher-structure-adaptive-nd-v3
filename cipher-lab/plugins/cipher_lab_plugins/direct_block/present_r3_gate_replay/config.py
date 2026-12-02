"""Frozen K01 TRAIN replay recipes and meter limits. Stdlib only."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ..present_r3_group_diagnostic import config as diagnostic
from ..present_r3_scale_5m import config as parent
from ..present_r3_scale_5m.config import PanelPin as PanelPin
from ..present_r3_scale_5m.config import Trial as Trial

METHOD = 'direct-block-present80-r3-gate-replay-v1'
RUN_ID = 'innovation2-present80-r3-gate-replay-20261202'
PARENT_RUN_ID = parent.RUN_ID
WALL_SECONDS = 3600
CPU_SECONDS = diagnostic.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = diagnostic.RSS_BYTES, diagnostic.OUTPUT_BYTES
KEY_ID, WIRING_SHA256, PREFLIGHT = parent.KEY_ID, parent.WIRING_SHA256, parent.PREFLIGHT
TRAIN_ROWS, WINDOW_ROWS = parent.TRAIN_ROWS, parent.WINDOW_ROWS
BATCH_SIZE, ORDER_SEED = parent.BATCH_SIZE, parent.ORDER_SEED
EPOCHS = 16
UPDATES_PER_WINDOW = (WINDOW_ROWS + BATCH_SIZE - 1) // BATCH_SIZE
UPDATES = EPOCHS * UPDATES_PER_WINDOW
TRAIN_PRESENTATIONS = EPOCHS * WINDOW_ROWS
CAPS = Counts(real_blocks=parent.CAPS['real_blocks'] - parent.TEST_ROWS, null_words=0,
              optimizer_updates=UPDATES, forward_rows=TRAIN_PRESENTATIONS)

TRAIN_PREFIX = parent.TRAIN_PREFIX
# Both canonical 5M run summaries pin the same full K01 TRAIN identities.
TRAIN = PanelPin(TRAIN_ROWS,
                 'c609282b94e44fb3516f3aea529441ebe9d6d796da3a78526ad305ebb7e72ef1',
                 '0f68ba550c025d25f9508fb4ea0e3683ed8bdc5cb4eb771599ac5fd84b52d27c')

# Each step is the number of updates completed before the probed batch.
PROBE_STEPS = tuple(sorted(
    set(range(0, UPDATES, UPDATES_PER_WINDOW))
    | {1, 4, 16, 64, 256, 1024, UPDATES - 1}
    | set(range(10 * UPDATES_PER_WINDOW, UPDATES, 256))
))

TRIALS = {trial.run_id: trial for trial in (
    Trial(f'{RUN_ID}-s{old.seed}', old.slot, old.seed) for old in parent.TRIALS.values()
)}

panel_metadata = parent.panel_metadata
counts = parent.counts


def recipe(trial: Trial) -> dict[str, object]:
    value = parent.recipe(parent.TRIALS[f'{PARENT_RUN_ID}-s{trial.seed}'])
    complete_passes, partial_pass_rows = divmod(TRAIN_PRESENTATIONS, TRAIN_ROWS)
    # Keep the excluded plaintext slice in panel metadata for identity verification.
    del value['test_rows'], value['constant']
    value.update(
        method=METHOD, run_id=trial.run_id, parent_run_id=PARENT_RUN_ID,
        label_sha256={'train_prefix': TRAIN_PREFIX.label_sha256, 'train': TRAIN.label_sha256},
        labeled_panel_sha256={'train_prefix': TRAIN_PREFIX.panel_sha256,
                              'train': TRAIN.panel_sha256},
        train_group_correct_bits=value.pop('prediction'),
        test_admission='disabled (fixed TEST plaintext segment excluded from TRAIN)',
        selection=f'final recording window {EPOCHS} only, no DEV', epochs=EPOCHS,
        complete_passes=complete_passes, partial_pass_rows=partial_pass_rows,
        updates_per_fit=UPDATES, train_presentations_per_fit=TRAIN_PRESENTATIONS,
        probe_steps=list(PROBE_STEPS), probe_batches=len(PROBE_STEPS),
        probe_rows=sum(min(BATCH_SIZE, WINDOW_ROWS - step % UPDATES_PER_WINDOW * BATCH_SIZE)
                       for step in PROBE_STEPS),
        count_caps=dict(CAPS), wall_seconds=WALL_SECONDS,
    )
    return value
