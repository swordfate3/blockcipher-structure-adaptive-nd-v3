"""Frozen two-arm R6 recipe, importable with only stdlib."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import cast

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..present_r3_key_control import config as historical
from ..present_r45_transfer import config as r45

METHOD = 'direct-block-present80-r6-transfer-v1'
RUN_ID = 'innovation2-present80-r6-transfer-20261203'
ROUNDS = (6,)
ARMS = {'r6-warm': (6, 'warm'), 'r6-cold': (6, 'cold')}
SLOTS = tuple(ARMS)
PARAMETERS = {6: 8_332_864}
KEY_ID, KEY_BATCH_ID, KEY_BATCH_SHA256 = r45.KEY_ID, r45.KEY_BATCH_ID, r45.KEY_BATCH_SHA256
WIDTH, KAT_BLOCKS = r45.WIDTH, r45.KAT_BLOCKS
TRAIN_ROWS, TEST_ROWS = 524_288, 131_072
EPOCHS, BATCH_SIZE, ORDER_SEED = r45.EPOCHS, r45.BATCH_SIZE, r45.ORDER_SEED
INIT_SEED = 73
TEST_DOMAIN, TEST_SEED = 'cipher-lab/present80/r6-transfer/test/v1', 20261203
PREVIOUS_TEST_SHA256 = '4ff3765c48e1335370560b88977960ecfd37f187981db742ea650de5a51a8a9a'
WALL_SECONDS, CPU_SECONDS = 18_000, r45.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = r45.RSS_BYTES, r45.OUTPUT_BYTES
CHECKPOINT_BYTES = r45.CHECKPOINT_BYTES
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = r45.GPU_DEVICE, r45.GPU_UUID, r45.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = r45.CUBLAS_WORKSPACE_CONFIG
optimizer_options = r45.optimizer_options

WARM_SOURCE_ENV = 'PRESENT_R6_R5_CHECKPOINT'
WARM_SOURCE_RUN_ID = r45.RUN_ID
WARM_SOURCE_SLOT = 'r5-warm'
WARM_SOURCE_REF = PurePosixPath('work/models', WARM_SOURCE_RUN_ID, f'{WARM_SOURCE_SLOT}.pt')
WARM_SOURCE_SHA256 = 'd57ccc208fe8b5487b86ce50a95b8276b86320c82b3bc124c8f5b394a74ac9b4'
WARM_SOURCE_IDENTITY = f'{r45.METHOD}/{WARM_SOURCE_SLOT}/{r45.WARM_SOURCE_SHA256}'
PREFIX_BLOCKS = 5
ALPHA, CI_FAMILY = .05, 4
EQUIV_LOW, EQUIV_HIGH, MAX_BCE_GAIN = .49, .51, .005


def warm_source() -> dict[str, object]:
    return {'run_id': WARM_SOURCE_RUN_ID, 'ref': WARM_SOURCE_REF.as_posix(),
            'sha256': WARM_SOURCE_SHA256, 'checkpoint_identity': WARM_SOURCE_IDENTITY,
            'rounds': 5, 'slot': WARM_SOURCE_SLOT, 'prefix_blocks': PREFIX_BLOCKS,
            'path_env': WARM_SOURCE_ENV}


def steps_per_epoch() -> int:
    return (TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE


def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
           test_panels: int = 0, predictions: int = 0) -> Counts:
    blocks = KAT_BLOCKS * kat + train_panels * TRAIN_ROWS + test_panels * TEST_ROWS
    return Counts(real_blocks=blocks, null_words=0,
                  optimizer_updates=fits * EPOCHS * steps_per_epoch(),
                  forward_rows=fits * EPOCHS * TRAIN_ROWS + predictions * TEST_ROWS)


CAPS = counts(len(SLOTS), kat=True, train_panels=1, test_panels=1, predictions=len(SLOTS))


def work_summary(actual: Mapping[str, object], arms: Mapping[str, object]) -> dict[str, object]:
    work: dict[str, object] = {'dev_selections': 0}
    train_cap = len(SLOTS) * EPOCHS * TRAIN_ROWS
    for stage in ('attempted', 'completed'):
        forwards = cast(int, actual[f'{stage}_forward_rows'])
        work[f'{stage}_fits'] = sum(isinstance(arm, dict) and arm.get(f'fit_{stage}') is True
                                    for arm in arms.values())
        work[f'{stage}_train_presentations'] = min(forwards, train_cap)
        work[f'{stage}_test_forward_rows'] = max(0, forwards - train_cap)
    return work


def recipe() -> dict[str, object]:
    return {
        **r45.recipe(),
        'method': METHOD, 'run_id': RUN_ID, 'rounds': list(ROUNDS), 'slots': list(SLOTS),
        'fits': len(SLOTS),
        'arms': {slot: {'rounds': rounds, 'arm': arm, 'parameters': PARAMETERS[rounds],
                        'init_seed': INIT_SEED} for slot, (rounds, arm) in ARMS.items()},
        'warm_source': warm_source(),
        'initialization': ('independent arms start from the same seed; warm replaces only blocks '
                           '1–5 with the checked R5 prefix; block 6 and readout start equal; '
                           'all weights trainable'),
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'test_panel': {'domain': TEST_DOMAIN, 'seed': TEST_SEED, 'xof': 'SHAKE256',
                       'sampling': ('deterministic unique words excluding original TRAIN '
                                    'and R3/R45 TEST'),
                       'r3_test_sha256': historical.TEST_PANEL_SHA256,
                       'r45_test_sha256': PREVIOUS_TEST_SHA256},
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'test_admission': 'after both final checkpoints strictly reload and both engines activate',
        'paired': {'contrast': 'warm-cold', 'metric': 'overall bit accuracy', 'alpha': ALPHA,
                   'unit': 'plaintext', 'method': 'two-sided simultaneous Hoeffding–Bonferroni',
                   'family': CI_FAMILY,
                   'intervals': ['warm', 'cold', 'TRAIN majority', 'warm-cold'],
                   'coverage': 'conditional on K01, initialization seed and fitted models'},
        'boundary': {'accuracy_low': EQUIV_LOW, 'accuracy_high': EQUIV_HIGH,
                     'max_bce_gain': MAX_BCE_GAIN, 'bce_comparison': 'point estimates',
                     'predictable': ('at least one model has accuracy lower bound strictly above '
                                     'accuracy_high and TEST BCE below TRAIN Jeffreys baseline '
                                     'BCE'),
                     'near_random': ('all three accuracy intervals are contained in the band and '
                                     'both model BCE gains are at most max_bce_gain'),
                     'otherwise': 'INCONCLUSIVE'},
        'count_caps': dict(CAPS), 'updates_per_fit': EPOCHS * steps_per_epoch(),
        'train_presentations_per_fit': EPOCHS * TRAIN_ROWS,
        'train_presentations_cap': len(SLOTS) * EPOCHS * TRAIN_ROWS,
        'wall_seconds': WALL_SECONDS, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
    }
