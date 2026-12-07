"""Frozen public recipe and count caps, importable with only stdlib."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import DIFFERENCE, Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..present_r45_transfer import config as r45

METHOD = 'direct-block-present80-r3-predicted-window-v1'
RUN_ID = 'innovation2-present-r3-predicted-window-20261207'
SOURCE_PIN_ENV = 'PRESENT_R3_PREDICTED_WINDOW_SOURCE_SHA256'
SLOTS = ('true', 'predicted')
SPLIT_ROWS = {'train': 32768, 'dev': 8192, 'test': 65536}
SPLIT_SEED = 20261207
WINDOW_BITS = 16
INPUT_BITS = 2 * WINDOW_BITS
HIDDEN = 128
PARAMETERS = 20_865
EPOCHS, BATCH_SIZE = 20, 256
INIT_SEED, ORDER_SEED = r45.INIT_SEED, r45.ORDER_SEED
KEY_ID = r45.KEY_ID
KEY_BATCH_ID, KEY_BATCH_SHA256 = r45.KEY_BATCH_ID, r45.KEY_BATCH_SHA256
WIDTH, KAT_BLOCKS = r45.WIDTH, r45.KAT_BLOCKS
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = r45.GPU_DEVICE, r45.GPU_UUID, r45.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = r45.CUBLAS_WORKSPACE_CONFIG
WALL_SECONDS, CPU_SECONDS = 3600, 14_400
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = r45.RSS_BYTES, r45.OUTPUT_BYTES, r45.CHECKPOINT_BYTES
optimizer_options = r45.optimizer_options


def predictor_source() -> dict[str, object]:
    source = r45.warm_source()
    del source['prefix_blocks']
    return {**source, 'epoch': 100, 'weights': 'complete network', 'updates': 0}


def steps_per_fit() -> int:
    return EPOCHS * ((SPLIT_ROWS['train'] + BATCH_SIZE - 1) // BATCH_SIZE)


def work_caps() -> dict[str, int]:
    endpoints = 2 * sum(SPLIT_ROWS.values())
    return {'fits': len(SLOTS), 'train_presentations': len(SLOTS) * EPOCHS * SPLIT_ROWS['train'],
            'dev_forward_pairs': len(SLOTS) * SPLIT_ROWS['dev'],
            'test_forward_pairs': 3 * SPLIT_ROWS['test'],
            'frozen_predictor_endpoints': endpoints, 'label_blocks': KAT_BLOCKS + endpoints}


def count_caps() -> Counts:
    work = work_caps()
    return Counts(real_blocks=work['label_blocks'], null_words=0,
                  optimizer_updates=len(SLOTS) * steps_per_fit(),
                  forward_rows=sum(work[name] for name in ('train_presentations',
                                   'dev_forward_pairs', 'test_forward_pairs',
                                   'frozen_predictor_endpoints')))


CAPS = count_caps()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'cipher': 'PRESENT-80', 'rounds': 3, 'key_id': KEY_ID,
        'key_batch_id': KEY_BATCH_ID, 'key_batch_sha256': KEY_BATCH_SHA256,
        'scope': 'exploratory model fidelity on one retained synthetic key and paired panel',
        'label': 'balanced same-round pair classes; true windows include final whitening',
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'difference': DIFFERENCE,
        'sampling': ('public SHAKE domains; independent negative endpoints subject to rejection; '
                     'distinct endpoints across all splits, excluding historical TRAIN/TEST'),
        'window_bits': WINDOW_BITS, 'window_positions_msb0': [0, WINDOW_BITS - 1],
        'classifier_input': 'left window followed by right window, hard bits only',
        'predictor_input': 'one plaintext per example, 64 MSB0 bits, FP32',
        'predictor_source': predictor_source(),
        'arms': {'A': {'slot': 'true', 'train': 'true', 'test': 'true'},
                 'B': {'slot': 'predicted', 'train': 'predicted', 'test': 'predicted'},
                 'C': {'slot': 'true', 'train': None, 'test': 'predicted'}},
        'architecture': [INPUT_BITS, HIDDEN, HIDDEN, 1], 'hidden_activation': 'ReLU',
        'parameters': PARAMETERS, 'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'loss': 'mean BCE with logits',
        'optimizer': {'name': 'RMSprop', **optimizer_options()}, 'grad_clip': None,
        'dtype': 'FP32', 'amp': False, 'tf32': False, 'deterministic': True,
        'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'prediction': 'logits >= 0; ties predict 1',
        'selection': 'e20 only; one diagnostic DEV per fit', 'dev_selections': 0,
        'test_admission': 'both e20 checkpoints strictly restored and both DEV diagnostics saved',
        'intervals': {'method': 'Hoeffding–Bonferroni', 'alpha': .05, 'family': 6,
                      'unit': 'pair', 'equivalence_margin': .02,
                      'conditional_on': 'one synthetic key, sampling and fitted models'},
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS), 'work_caps': work_caps(),
        'updates_per_fit': steps_per_fit(), 'retry_count': 0, 'source_pin_env': SOURCE_PIN_ENV,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS, 'rss_bytes': RSS_BYTES,
        'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'gpu_free_bytes_min': GPU_FREE_BYTES,
        'physical_gpu_index': GPU_PHYSICAL_INDEX,
    }
