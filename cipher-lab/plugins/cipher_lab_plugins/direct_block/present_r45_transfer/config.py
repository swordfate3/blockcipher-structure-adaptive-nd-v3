"""Frozen four-arm transfer recipe, importable with only stdlib."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import cast

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..present_r3_key_control import config as parent
from ..present_r3_residual_stability import config as residual

METHOD = 'direct-block-present80-r45-transfer-v1'
RUN_ID = 'innovation2-present80-r45-transfer-20261203'
ROUNDS = (4, 5)
ARMS = {f'r{rounds}-{arm}': (rounds, arm) for rounds in ROUNDS for arm in ('warm', 'cold')}
SLOTS = tuple(ARMS)
PARAMETERS = {4: 5_443_264, 5: 6_888_064}
KEY_ID = 'K01'
KEY_BATCH_ID, KEY_BATCH_SHA256 = parent.KEY_BATCH_ID, parent.KEY_BATCH_SHA256
WIDTH, KAT_BLOCKS = parent.WIDTH, parent.KAT_BLOCKS
TRAIN_ROWS, TEST_ROWS = parent.TRAIN_ROWS, parent.TEST_ROWS
EPOCHS, BATCH_SIZE, ORDER_SEED = parent.EPOCHS, parent.BATCH_SIZE, parent.ORDER_SEED
INIT_SEED = 73
TEST_DOMAIN, TEST_SEED = 'cipher-lab/present80/r45-transfer/test/v1', 20261203
WALL_SECONDS, CPU_SECONDS = 28_800, parent.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = parent.RSS_BYTES, parent.OUTPUT_BYTES
CHECKPOINT_BYTES = parent.CHECKPOINT_BYTES
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = parent.GPU_DEVICE, parent.GPU_UUID, parent.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = parent.CUBLAS_WORKSPACE_CONFIG
optimizer_options = parent.optimizer_options

WARM_SOURCE_ENV = 'PRESENT_R45_R3_CHECKPOINT'
WARM_SOURCE_RUN_ID = residual.RUN_ID
WARM_SOURCE_SLOT = 'k01-s73-residual'
WARM_SOURCE_REF = PurePosixPath('work/models', WARM_SOURCE_RUN_ID, f'{WARM_SOURCE_SLOT}.pt')
WARM_SOURCE_SHA256 = '6816cf8ec7edd3572e3b49d50cf5632a41164a86b3d5e9f7aa578ab45e239168'
WARM_SOURCE_IDENTITY = f'{residual.METHOD}/{WARM_SOURCE_SLOT}'


def warm_source() -> dict[str, object]:
    return {'run_id': WARM_SOURCE_RUN_ID, 'ref': WARM_SOURCE_REF.as_posix(),
            'sha256': WARM_SOURCE_SHA256, 'checkpoint_identity': WARM_SOURCE_IDENTITY,
            'rounds': 3, 'slot': WARM_SOURCE_SLOT, 'prefix_blocks': 3, 'path_env': WARM_SOURCE_ENV}


def steps_per_epoch() -> int:
    return (TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE


def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
           test_panels: int = 0, predictions: int = 0) -> Counts:
    blocks = KAT_BLOCKS * kat + train_panels * TRAIN_ROWS + test_panels * TEST_ROWS
    return Counts(real_blocks=blocks, null_words=0,
                  optimizer_updates=fits * EPOCHS * steps_per_epoch(),
                  forward_rows=fits * EPOCHS * TRAIN_ROWS + predictions * TEST_ROWS)


CAPS = counts(len(SLOTS), kat=True, train_panels=2, test_panels=2, predictions=len(SLOTS))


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
        'method': METHOD, 'run_id': RUN_ID, 'rounds': list(ROUNDS), 'slots': list(SLOTS),
        'fits': len(SLOTS), 'key_id': KEY_ID, 'key_batch_id': KEY_BATCH_ID,
        'key_batch_sha256': KEY_BATCH_SHA256,
        'key_policy': 'retained synthetic K01, label-side only',
        'cipher': 'PRESENT-80', 'bits': WIDTH, 'key_bits': 80,
        'model_input': '16x4 MSB0 plaintext bits only',
        'label': 'same-round absolute ciphertext with final whitening, MSB0',
        'architecture': ('one width-300 two-layer unidirectional LSTM per round, PRESENT P-layer '
                         'routes, per-token residual from block 3, Linear(300,64) readout'),
        'arms': {slot: {'rounds': rounds, 'arm': arm, 'parameters': PARAMETERS[rounds],
                        'init_seed': INIT_SEED} for slot, (rounds, arm) in ARMS.items()},
        'warm_source': warm_source(),
        'initialization': ('both arms start from the same seed per round; warm replaces only the '
                           'first three blocks with the checked R3 prefix; all weights trainable'),
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'train_panel': {'domain': parent.PANEL_DOMAIN, 'seed': parent.PANEL_SEED,
                        'train_sha256': parent.TRAIN_PANEL_SHA256,
                        'encoding': parent.PANEL_ENCODING},
        'test_panel': {'domain': TEST_DOMAIN, 'seed': TEST_SEED,
                       'sampling': ('deterministic unique words excluding both R3 plaintext '
                                    'panels (TRAIN and TEST) used for the source checkpoint '
                                    '(residual-stability, shared with '
                                    'fixed-plaintext-key-control)')},
        'order_seed': ORDER_SEED, 'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'loss': 'mean BCE with logits over all 64 ciphertext bits', 'dtype': 'FP32',
        'amp': False, 'tf32': False, 'grad_clip': None,
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'deterministic': True, 'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'selection': 'final epoch only, no DEV', 'dev_selections': 0,
        'test_admission': 'after all four strict reloads and activation of each scored pair',
        'prediction': 'logits >= 0; ties predict 1', 'groups': 'MSB0 bit index modulo 4',
        'constant': 'TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'paired': {'contrast': 'warm-cold', 'metric': 'overall bit accuracy', 'alpha': .05,
                   'unit': 'plaintext', 'method': 'two-sided simultaneous Hoeffding', 'family': 2},
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS),
        'updates_per_fit': EPOCHS * steps_per_epoch(),
        'train_presentations_per_fit': EPOCHS * TRAIN_ROWS,
        'train_presentations_cap': len(SLOTS) * EPOCHS * TRAIN_ROWS,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES, 'retry_count': 0,
    }
