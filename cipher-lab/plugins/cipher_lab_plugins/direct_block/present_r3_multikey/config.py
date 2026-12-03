"""Fixed single-fit recipe and budget, importable with only stdlib."""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from ...innovation1.prefix_bridge.config import Counts
from ..present_r3_key_control import config as native

METHOD = 'direct-block-present80-r3-multikey-v1'
RUN_ID = 'innovation2-present80-r3-multikey-20261203'
SLOT = 'r3-mixed'
SLOTS = (SLOT,)
TRAIN_IDS = tuple(f'T{i:02d}' for i in range(1, 17))
HOLDOUT_IDS = tuple(f'H{i:02d}' for i in range(1, 17))
ROUNDS, WIDTH, KAT_BLOCKS = 3, 64, 16
TRAIN_ROWS, TEST_ROWS = 524_288, 8_192
EPOCHS, BATCH_SIZE = 100, 250
INIT_SEED, ORDER_SEED = 73, 20261201
PARAMETERS = 3_998_464
WALL_SECONDS, CPU_SECONDS = 7_200, native.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = native.RSS_BYTES, native.OUTPUT_BYTES
CHECKPOINT_BYTES = native.CHECKPOINT_BYTES
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = native.GPU_DEVICE, native.GPU_UUID, native.GPU_FREE_BYTES
GPU_PHYSICAL_INDEX = native.GPU_PHYSICAL_INDEX
CUBLAS_WORKSPACE_CONFIG = native.CUBLAS_WORKSPACE_CONFIG
optimizer_options = native.optimizer_options


def steps_per_epoch() -> int:
    return (TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE


def counts(*, kat: bool = False, train: bool = False, fit: bool = False,
           prediction: bool = False, test_keys: int = 0) -> Counts:
    return Counts(real_blocks=kat * KAT_BLOCKS + train * TRAIN_ROWS + test_keys * TEST_ROWS,
                  null_words=0, optimizer_updates=fit * EPOCHS * steps_per_epoch(),
                  forward_rows=fit * EPOCHS * TRAIN_ROWS + prediction * TEST_ROWS)


CAPS = counts(kat=True, train=True, fit=True, prediction=True,
              test_keys=len(TRAIN_IDS) + len(HOLDOUT_IDS))


def work_summary(actual: Mapping[str, object], arms: Mapping[str, object]) -> dict[str, object]:
    """Split the ledger at this recipe's single completed TRAIN forward budget."""
    work: dict[str, object] = {'dev_selections': 0}
    arm = arms.get(SLOT)
    train_cap = EPOCHS * TRAIN_ROWS
    for stage in ('attempted', 'completed'):
        forwards = cast(int, actual[f'{stage}_forward_rows'])
        work[f'{stage}_fits'] = int(isinstance(arm, dict) and arm.get(f'fit_{stage}') is True)
        work[f'{stage}_train_presentations'] = min(forwards, train_cap)
        work[f'{stage}_test_forward_rows'] = max(0, forwards - train_cap)
    return work


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': 1,
        'cipher': 'PRESENT-80', 'rounds': ROUNDS, 'bits': WIDTH, 'key_bits': 80,
        'arms': {SLOT: {'rounds': ROUNDS, 'variant': 'residual', 'init_seed': INIT_SEED,
                        'parameters': PARAMETERS}},
        'train_ids': list(TRAIN_IDS), 'holdout_ids': list(HOLDOUT_IDS),
        'key_policy': 'distinct synthetic keys, label-side only',
        'train_rows': TRAIN_ROWS, 'train_rows_per_key': TRAIN_ROWS // len(TRAIN_IDS),
        'test_rows': TEST_ROWS, 'test_rows_shared': True,
        'sampling': ('distinct plaintexts with one balanced TRAIN assignment; '
                     'disjoint shared TEST plaintexts for every key'),
        'model_input': 'MSB0 plaintext bits only',
        'label': 'absolute ciphertext with final whitening, MSB0',
        'architecture': ('three width-300 two-layer LSTMs, two public PRESENT P-layer routes, '
                         'residual at the final readout'),
        'initialization': 'single fit from scratch',
        'order_seed': ORDER_SEED, 'order': 'SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'tail_batch_rows': TRAIN_ROWS % BATCH_SIZE,
        'loss': 'mean BCE with logits over all 64 ciphertext bits', 'dtype': 'FP32',
        'amp': False, 'tf32': False, 'grad_clip': None,
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'deterministic': True, 'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'selection': 'final epoch only, no DEV', 'dev_selections': 0,
        'test_admission': 'after strict final checkpoint reload and activation',
        'prediction': 'logits >= 0; ties predict 1',
        'constant': 'TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS),
        'updates_per_fit': EPOCHS * steps_per_epoch(),
        'train_presentations_per_fit': EPOCHS * TRAIN_ROWS,
        'train_presentations_cap': EPOCHS * TRAIN_ROWS,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES, 'retry_count': 0,
    }
