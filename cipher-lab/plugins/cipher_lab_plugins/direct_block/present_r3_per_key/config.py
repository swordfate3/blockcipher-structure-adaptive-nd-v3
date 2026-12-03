"""Fixed two-fit recipe and budget, importable with only stdlib."""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from ...innovation1.prefix_bridge.config import Counts
from ..present_r3_multikey import config as mixed

METHOD = 'direct-block-present80-r3-per-key-v1'
RUN_ID = 'innovation2-present80-r3-per-key-20261203'
SLOTS = ('r3-k01', 'r3-k02')
ROUNDS, WIDTH, KAT_BLOCKS = 3, 64, 16
TRAIN_ROWS, TEST_ROWS = 524_288, 65_536
EPOCHS, BATCH_SIZE = 100, 250
INIT_SEED, ORDER_SEED = 73, 20261201
PARAMETERS = mixed.PARAMETERS
TRAIN_DOMAIN = 'cipher-lab/present80/r3-per-key/train/v1'
TEST_DOMAIN = 'cipher-lab/present80/r3-per-key/test/v1'
SPLIT_SEED = 20261203
WALL_SECONDS, CPU_SECONDS = 10_800, mixed.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = mixed.RSS_BYTES, mixed.OUTPUT_BYTES
CHECKPOINT_BYTES = mixed.CHECKPOINT_BYTES
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = mixed.GPU_DEVICE, mixed.GPU_UUID, mixed.GPU_FREE_BYTES
GPU_PHYSICAL_INDEX = mixed.GPU_PHYSICAL_INDEX
CUBLAS_WORKSPACE_CONFIG = mixed.CUBLAS_WORKSPACE_CONFIG
optimizer_options = mixed.optimizer_options


def steps_per_epoch() -> int:
    return (TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE


def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
           test_panels: int = 0, predictions: int = 0) -> Counts:
    return Counts(
        real_blocks=kat * KAT_BLOCKS + train_panels * TRAIN_ROWS + test_panels * TEST_ROWS,
        null_words=0, optimizer_updates=fits * EPOCHS * steps_per_epoch(),
        forward_rows=fits * EPOCHS * TRAIN_ROWS + predictions * TEST_ROWS,
    )


CAPS = counts(len(SLOTS), kat=True, train_panels=len(SLOTS), test_panels=len(SLOTS),
              predictions=len(SLOTS))


def work_summary(actual: Mapping[str, object], arms: Mapping[str, object]) -> dict[str, object]:
    """Split each ledger at the full TRAIN budget, which must precede TEST."""
    work: dict[str, object] = {'dev_selections': 0}
    train_cap = len(SLOTS) * EPOCHS * TRAIN_ROWS
    for stage in ('attempted', 'completed'):
        forwards = cast(int, actual[f'{stage}_forward_rows'])
        work[f'{stage}_fits'] = sum(
            isinstance(arm, dict) and arm.get(f'fit_{stage}') is True
            for arm in (arms.get(slot) for slot in SLOTS)
        )
        work[f'{stage}_train_presentations'] = min(forwards, train_cap)
        work[f'{stage}_test_forward_rows'] = max(0, forwards - train_cap)
    return work


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'cipher': 'PRESENT-80', 'rounds': ROUNDS, 'bits': WIDTH, 'key_bits': 80,
        'arms': {slot: {'rounds': ROUNDS, 'variant': 'residual', 'init_seed': INIT_SEED,
                        'parameters': PARAMETERS} for slot in SLOTS},
        'key_policy': 'distinct synthetic keys, label-side only',
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'train_rows_shared': True, 'test_rows_shared': True,
        'sampling': 'distinct shared TRAIN plaintexts and disjoint shared TEST plaintexts',
        'panel': {'encoding': 'little-endian uint64', 'seed': SPLIT_SEED,
                  'train_domain': TRAIN_DOMAIN, 'test_domain': TEST_DOMAIN},
        'model_input': 'MSB0 plaintext bits only',
        'label': 'same-key absolute ciphertext with final whitening, MSB0',
        'architecture': ('three width-300 two-layer LSTMs, two public PRESENT P-layer routes, '
                         'residual at the final readout'),
        'initialization': 'independent fit from scratch for each key',
        'order_seed': ORDER_SEED, 'order': 'SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'tail_batch_rows': TRAIN_ROWS % BATCH_SIZE,
        'loss': 'mean BCE with logits over all 64 ciphertext bits', 'dtype': 'FP32',
        'amp': False, 'tf32': False, 'grad_clip': None,
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'deterministic': True, 'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'selection': 'final epoch only, no DEV', 'dev_selections': 0,
        'test_admission': 'after both final checkpoints strictly reload',
        'prediction': 'logits >= 0; ties predict 1',
        'constant': 'same-key TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'primary_metric': 'exact block accuracy per key and equal-weight mean',
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS),
        'updates_per_fit': EPOCHS * steps_per_epoch(),
        'train_presentations_per_fit': EPOCHS * TRAIN_ROWS,
        'train_presentations_cap': len(SLOTS) * EPOCHS * TRAIN_ROWS,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES, 'retry_count': 0,
    }
