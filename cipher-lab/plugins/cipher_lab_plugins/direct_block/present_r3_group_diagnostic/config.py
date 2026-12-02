"""Frozen seed-specific recipes and prior K01 receipt pins. Stdlib only."""
from __future__ import annotations

from dataclasses import dataclass

from ...innovation1.prefix_bridge.config import Counts
from ..present_r3_key_control import config as parent

METHOD = 'direct-block-present80-r3-group-diagnostic-v1'
PARENT_RUN_ID = parent.RUN_ID
WALL_SECONDS = 7200
CPU_SECONDS, RSS_BYTES, OUTPUT_BYTES = parent.CPU_SECONDS, parent.RSS_BYTES, parent.OUTPUT_BYTES
KEY_ID = 'K01'


@dataclass(frozen=True, slots=True)
class Trial:
    run_id: str
    slot: str
    seed: int


TRIALS = {trial.run_id: trial for trial in (
    Trial(f'innovation2-present80-r3-group-diagnostic-20261202-s{seed}', f'k01-s{seed}', seed)
    for seed in (73, 71)
)}


@dataclass(frozen=True, slots=True)
class PanelPin:
    rows: int
    label_sha256: str
    panel_sha256: str


# Both K01 arms in the verified parent receipt have these exact identities.
TRAIN = PanelPin(parent.TRAIN_ROWS,
                 'fd41881a7089ce651b4d328dc6bbac377ca5dc513ba352691f7402cbb6086827',
                 '327e92f62aad168c20c993e08ed6b9402773807b4d3e620440b0a427f43c8c8e')
TEST = PanelPin(parent.TEST_ROWS,
                '59375ea03bac8f6842e97ccf02234b95d4b71e1765caf369ec211e59262bf785',
                '811182c638d3c4c34a06e3804db6ac6638181fd0c0ff0faf3b52067ec79309e2')
WIRING_SHA256 = '2836fd50e39ad2f2a20e7776fd23a5803a7f28a2fed8d9f5274519fea6fe934b'
CAPS = parent.counts(fits=1, kat=True, train_panels=1, test_panels=1, predictions=1)

# The inherited artificial determinism gate deliberately uses seed 71 in both
# processes. It has its own ledger and does not inspect or initialize the fit.
PREFLIGHT: dict[str, object] = {
    'status': 'PASSED', 'init_seed': 71, 'replays': 2, 'batch_rows': parent.BATCH_SIZE,
    'state_equal': True, 'output_equal': True,
    'attempted_optimizer_updates': 2, 'completed_optimizer_updates': 2,
    'attempted_forward_rows': 4 * parent.BATCH_SIZE,
    'completed_forward_rows': 4 * parent.BATCH_SIZE,
}


def panel_metadata() -> dict[str, object]:
    return {'sha256': parent.PANEL_SHA256, 'train_sha256': parent.TRAIN_PANEL_SHA256,
            'test_sha256': parent.TEST_PANEL_SHA256, 'train_rows': parent.TRAIN_ROWS,
            'test_rows': parent.TEST_ROWS, 'encoding': parent.PANEL_ENCODING, 'unique': True}


def recipe(trial: Trial) -> dict[str, object]:
    value = parent.recipe()
    del value['paired']
    value.update(
        method=METHOD, run_id=trial.run_id, parent_run_id=PARENT_RUN_ID,
        slots=[trial.slot], fits=1,
        arms={trial.slot: {'key_id': KEY_ID, 'init_seed': trial.seed}},
        key_policy='original synthetic K01 from the pinned batch, label-side only',
        label_sha256={'train': TRAIN.label_sha256, 'test': TEST.label_sha256},
        labeled_panel_sha256={'train': TRAIN.panel_sha256, 'test': TEST.panel_sha256},
        wiring_sha=WIRING_SHA256,
        initialization='one fresh fit per process, using the bound initialization seed',
        test_admission='after the final checkpoint strictly reloads',
        group_train='observe detached TRAIN logits from the existing batch forward',
        preflight={key: PREFLIGHT[key] for key in (
            'init_seed', 'replays', 'batch_rows', 'attempted_optimizer_updates',
            'attempted_forward_rows',
        )},
        count_caps=dict(CAPS), wall_seconds=WALL_SECONDS,
    )
    return value


def counts(*, real_blocks: int = 0, updates: int = 0, forwards: int = 0) -> Counts:
    return Counts(real_blocks=real_blocks, null_words=0, optimizer_updates=updates,
                  forward_rows=forwards)
