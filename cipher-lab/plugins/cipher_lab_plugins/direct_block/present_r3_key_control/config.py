"""Frozen four-arm recipe and count caps, importable with only stdlib."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX as GPU_PHYSICAL_INDEX
from ..present_r34_transfer import config as transfer
from ..routed_lstm import cross_key_config

METHOD = 'direct-block-present80-r3-key-control-v1'
RUN_ID = 'innovation2-present80-r3-fixed-plaintext-key-control-20261201'
SLOTS = ('k01-s71', 'k02-s71', 'k02-s73', 'k01-s73')
ARMS = {
    'k01-s71': ('K01', 71),
    'k02-s71': ('K02', 71),
    'k02-s73': ('K02', 73),
    'k01-s73': ('K01', 73),
}
ROUNDS = 3
KEY_BATCH_ID = cross_key_config.KEY_BATCH_ID
KEY_BATCH_SHA256 = cross_key_config.EXPECTED_KEY_BATCH_SHA256
KEY_COUNT = cross_key_config.KEY_COUNT

PANEL_DOMAIN = 'cipher-lab/present80/r3/fixed-plaintext-key-control/v1'
PANEL_SEED = 20261202
PANEL_SHA256 = '4e85cebeda2463f84cd706e7b578ab97b0d28f1a8f22db965a09a02d449e46ad'
TRAIN_PANEL_SHA256 = 'ed8c4808a05dcd933510cf41c2208a87aa28b0d5e8f92d0601f77a0f6db92446'
TEST_PANEL_SHA256 = '08c3445fb6b322c431b3164bede68d5b046d2df57539476a40387b3c205c7b29'
PANEL_ENCODING = 'little-endian uint64'

WIDTH, KAT_BLOCKS = transfer.WIDTH, transfer.KAT_BLOCKS
TRAIN_ROWS, TEST_ROWS = transfer.TRAIN_ROWS, transfer.TEST_ROWS
EPOCHS, BATCH_SIZE, ORDER_SEED = transfer.EPOCHS, transfer.BATCH_SIZE, transfer.ORDER_SEED
WALL_SECONDS, CPU_SECONDS = transfer.WALL_SECONDS, transfer.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = transfer.RSS_BYTES, transfer.OUTPUT_BYTES
CHECKPOINT_BYTES = transfer.CHECKPOINT_BYTES
GPU_DEVICE, GPU_UUID = transfer.GPU_DEVICE, transfer.GPU_UUID
GPU_FREE_BYTES = transfer.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = ':16:8'
optimizer_options = transfer.optimizer_options


def fit_counts() -> Counts:
    return Counts(real_blocks=0, null_words=0,
                  optimizer_updates=EPOCHS * ((TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE),
                  forward_rows=EPOCHS * TRAIN_ROWS)


def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
           test_panels: int = 0, predictions: int = 0) -> Counts:
    fit = fit_counts()
    real_blocks = KAT_BLOCKS * kat + train_panels * TRAIN_ROWS + test_panels * TEST_ROWS
    return Counts(real_blocks=real_blocks, null_words=0,
                  optimizer_updates=fits * fit['optimizer_updates'],
                  forward_rows=fits * fit['forward_rows'] + predictions * TEST_ROWS)


CAPS = counts(len(SLOTS), kat=True, train_panels=2, test_panels=2, predictions=len(SLOTS))


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID,
        'key_batch_id': KEY_BATCH_ID, 'key_batch_sha256': KEY_BATCH_SHA256,
        'cipher': 'PRESENT-80', 'rounds': ROUNDS, 'bits': WIDTH, 'key_bits': 80,
        'slots': list(SLOTS), 'fits': len(SLOTS),
        'arms': {slot: {'key_id': ARMS[slot][0], 'init_seed': ARMS[slot][1]} for slot in SLOTS},
        'model_input': 'MSB0 plaintext bits only',
        'label': 'absolute ciphertext with final whitening, MSB0',
        'architecture': ('three two-layer width-300 LSTMs, '
                         'two public PRESENT P-layer wiring stages'),
        'sampling': 'one frozen, distinct SHAKE256 plaintext stream shared across keys',
        'panel': {'encoding': PANEL_ENCODING, 'domain': PANEL_DOMAIN, 'seed': PANEL_SEED,
                  'sha256': PANEL_SHA256, 'train_sha256': TRAIN_PANEL_SHA256,
                  'test_sha256': TEST_PANEL_SHA256},
        'key_policy': 'original synthetic K01 and K02 from the pinned batch, label-side only',
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'order_seed': ORDER_SEED, 'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'loss': 'mean BCE with logits over all ciphertext bits', 'dtype': 'FP32',
        'amp': False, 'tf32': False, 'grad_clip': None,
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'deterministic': True, 'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'initialization': 'independent fit from scratch for each arm',
        'selection': 'final epoch only, no DEV',
        'test_admission': 'after all four final checkpoints strictly reload',
        'prediction': 'logits >= 0; ties predict 1',
        'groups': 'MSB0 output bit index modulo 4',
        'constant': 'TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'paired': {'contrast': 'K02-K01 within initialization seed',
                   'metric': 'overall bit accuracy', 'alpha': .05, 'unit': 'plaintext',
                   'coverage': 'simultaneous across both seeds'},
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS),
        'updates_per_fit': fit_counts()['optimizer_updates'],
        'train_presentations_per_fit': fit_counts()['forward_rows'],
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES, 'retry_count': 0,
    }
