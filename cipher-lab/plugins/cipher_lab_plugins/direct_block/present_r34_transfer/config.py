"""Frozen transfer recipe and exact count caps, importable with only stdlib."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..routed_lstm import config as routed
from ..routed_lstm.cross_key_config import KEY_BATCH_ID as KEY_BATCH_ID

METHOD = 'direct-block-present80-r34-transfer-v1'
RUN_ID = 'innovation2-present80-r3-r4-same-key-20261201'
KEY_ID = 'K01'
ROUNDS = (3, 4)
SLOTS = ('r3-pretrain', 'r4-warm', 'r4-cold')
WIDTH = 64
TRAIN_ROWS, TEST_ROWS = 524288, 65536
EPOCHS, BATCH_SIZE, KAT_BLOCKS = 100, 250, 16
INIT_SEED, ORDER_SEED = 71, 20261201
WALL_SECONDS, CPU_SECONDS = 14400, routed.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = routed.RSS_BYTES, routed.OUTPUT_BYTES
CHECKPOINT_BYTES = routed.CHECKPOINT_BYTES
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = routed.GPU_DEVICE, routed.GPU_UUID, routed.GPU_FREE_BYTES

optimizer_options = routed.optimizer_options


def fit_counts() -> Counts:
    return Counts(real_blocks=0, null_words=0,
                  optimizer_updates=EPOCHS * ((TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE),
                  forward_rows=EPOCHS * TRAIN_ROWS)


def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
           test_panels: int = 0, predictions: int = 0) -> Counts:
    """Count complete boundaries. R4 direct scores reuse the R3 prediction."""
    fit = fit_counts()
    real_blocks = KAT_BLOCKS * kat + train_panels * TRAIN_ROWS + test_panels * TEST_ROWS
    return Counts(real_blocks=real_blocks,
                  null_words=0, optimizer_updates=fits * fit['optimizer_updates'],
                  forward_rows=fits * fit['forward_rows'] + predictions * TEST_ROWS)


CAPS = counts(len(SLOTS), kat=True, train_panels=2, test_panels=2, predictions=len(SLOTS))


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'key_batch_id': KEY_BATCH_ID, 'key_id': KEY_ID,
        'cipher': 'PRESENT-80', 'rounds': list(ROUNDS), 'bits': WIDTH, 'key_bits': 80,
        'slots': list(SLOTS), 'fits': len(SLOTS),
        'model_input': 'MSB0 plaintext bits only',
        'label': 'absolute ciphertext with final whitening, MSB0',
        'architecture': ('three two-layer width-300 LSTMs, '
                         'two public PRESENT P-layer wiring stages'),
        'sampling': ('one disjoint uniform without-replacement TRAIN/TEST split '
                     'shared across rounds'),
        'key_policy': 'fixed synthetic key shared across rounds, label-side only',
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'loss': 'mean BCE with logits over all ciphertext bits', 'dtype': 'FP32',
        'amp': False, 'tf32': False, 'grad_clip': None,
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'selection': 'final epoch only, no DEV',
        'initialization': {
            'r3-pretrain': 'seeded from scratch',
            'r4-warm': ('strictly load all r3-pretrain final weights, '
                        'fresh RMSprop, all weights trainable'),
            'r4-cold': 'same seed as r3-pretrain, from scratch',
        },
        'test_admission': {
            'r3': 'after the final r3-pretrain checkpoint strictly reloads',
            'r4': 'after both final R4 checkpoints strictly reload',
        },
        'direct': 'score the original R3 TEST logits against the R4 TEST labels',
        'prediction': 'logits >= 0; ties predict 1',
        'groups': 'MSB0 output bit index modulo 4',
        'constant': 'TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'paired': {'contrast': 'warm-cold', 'metric': 'overall bit accuracy', 'alpha': .05,
                   'unit': 'plaintext', 'method': 'two-sided Hoeffding'},
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS),
        'updates_per_fit': fit_counts()['optimizer_updates'],
        'train_presentations_per_fit': fit_counts()['forward_rows'],
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES, 'retry_count': 0,
    }
