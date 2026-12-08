"""Frozen W(3,10) recipe and count caps; importable with only stdlib."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..present_r3_matched import config as matched
from ..present_r45_transfer import config as r45

METHOD = 'direct-block-present80-w3-10-v1'
RUN_ID = 'innovation2-present-w3-10-20261207'
SOURCE_PIN_ENV = 'PRESENT_W3_10_SOURCE_SHA256'

SPLIT_ROWS = {'source_train': 32768, 'train': 32768, 'dev': 8192, 'test': 65536}
SPLIT_SEED = 2026120710
DOMAIN = 'cipher-lab/present80/w3-10/v1'
BATCH_SIZE = 256
WINDOW_BITS = 16
WIDTH = 64
SOURCE_SLOT = 'score3'
DOWNSTREAM_SLOTS = ('diff10', 'score3-only', 'joint')
SLOTS = (SOURCE_SLOT, *DOWNSTREAM_SLOTS)
KAT_BLOCKS = 18
EPOCHS = 20
HIDDEN = 128
INIT_SEED, ORDER_SEED = 73, r45.ORDER_SEED
PARAMETERS = {SOURCE_SLOT: 18_817, **{slot: 25_089 for slot in DOWNSTREAM_SLOTS}}
KEY_ID = r45.KEY_ID
KEY_BATCH_ID, KEY_BATCH_SHA256 = r45.KEY_BATCH_ID, r45.KEY_BATCH_SHA256
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = r45.GPU_DEVICE, r45.GPU_UUID, r45.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = r45.CUBLAS_WORKSPACE_CONFIG
WALL_SECONDS, CPU_SECONDS = 3600, 14_400
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = (
    r45.RSS_BYTES, r45.OUTPUT_BYTES, r45.CHECKPOINT_BYTES)
optimizer_options = matched.optimizer_options


def predictor_source() -> dict[str, object]:
    source = r45.warm_source()
    del source['prefix_blocks']
    return {**source, 'epoch': 100, 'weights': 'complete network', 'updates': 0}


def _steps(rows: int) -> int:
    return (rows + BATCH_SIZE - 1) // BATCH_SIZE


def steps_per_fit() -> int:
    return EPOCHS * _steps(SPLIT_ROWS['train'])


def _updates() -> int:
    return EPOCHS * (_steps(SPLIT_ROWS['source_train']) + 3 * _steps(SPLIT_ROWS['train']))


def work_caps() -> dict[str, int]:
    sizes = SPLIT_ROWS
    downstream_labels = sizes['train'] + sizes['dev'] + sizes['test']
    return {
        'fits': len(SLOTS),
        'train_presentations': EPOCHS * (sizes['source_train'] + 3 * sizes['train']),
        'dev_forward_pairs': len(DOWNSTREAM_SLOTS) * sizes['dev'],
        'test_forward_pairs': len(DOWNSTREAM_SLOTS) * sizes['test'],
        'frozen_predictor_endpoints': 2 * sum(sizes.values()),
        'score3_predicted_pairs': downstream_labels,
        'score3_true_pairs': sizes['test'],
        'label_blocks': (KAT_BLOCKS + 2 * downstream_labels + 2 * sizes['test']),
    }


def count_caps() -> Counts:
    work = work_caps()
    forward = sum(work[name] for name in (
        'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
        'frozen_predictor_endpoints', 'score3_predicted_pairs', 'score3_true_pairs'))
    return Counts(real_blocks=work['label_blocks'], null_words=0,
                  optimizer_updates=_updates(), forward_rows=forward)


CAPS = count_caps()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'model_order': list(SLOTS), 'cipher': 'PRESENT-80', 'rounds': 10,
        'key_id': KEY_ID, 'key_batch_id': KEY_BATCH_ID, 'key_batch_sha256': KEY_BATCH_SHA256,
        'key_policy': 'retained synthetic K01, label-side only',
        'scope': 'one synthetic key and one aligned paired panel; exploratory only',
        'label': ('balanced same-key pair classes; D10 is the cumulative ten-round output '
                  'XOR including final whitening; TEST diff3 is the true three-round XOR'),
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'sampling': ('public SHAKE domains; distinct endpoints across all four splits, '
                     'excluding historical TRAIN/TEST; score3 fit endpoints excluded from '
                     'downstream panels'),
        'source_slot': SOURCE_SLOT, 'downstream_slots': list(DOWNSTREAM_SLOTS),
        'source_train': {
            'rows': SPLIT_ROWS['source_train'],
            'features': 'frozen R3 absolute predictions on both endpoints, first 16 MSB0 '
                        'logit signs XORed to hard bits',
            'label': 'balanced pair class',
            'real_diff': None,
            'timing': 'fitted and strictly reloaded before any downstream s3 scoring',
        },
        'downstream': {
            'diff10': 'D10 in columns 0..63; the s3 column is zero',
            'score3-only': 'D10 columns are zero; column 64 is continuous frozen s3 logit',
            'joint': 'D10 in columns 0..63 and continuous frozen s3 logit in column 64',
        },
        'window_bits': WINDOW_BITS, 'window_positions_msb0': [0, WINDOW_BITS - 1],
        'width': WIDTH, 'classifier_input': '16-dimensional source or 65-dimensional downstream',
        'predictor_input': 'one plaintext endpoint per row, 64 MSB0 bits, FP32',
        'predictor_source': predictor_source(),
        'architecture': {'score3': [WINDOW_BITS, HIDDEN, HIDDEN, 1],
                         'downstream': [WIDTH + 1, HIDDEN, HIDDEN, 1]},
        'hidden_activation': 'ReLU', 'parameters': dict(PARAMETERS),
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'loss': 'mean BCE with logits',
        'optimizer': {'name': 'RMSprop', **optimizer_options()}, 'grad_clip': None,
        'dtype': 'FP32', 'amp': False, 'tf32': False, 'deterministic': True,
        'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'prediction': 'logits >= 0; ties predict 1',
        'selection': 'fixed e20 strict restore; three downstream models share init and order',
        'dev_selections': 0, 'retry_count': 0,
        'test_admission': ('after all four e20 checkpoints are durably saved, strictly restored '
                           'and SHA-verified and all three downstream DEV diagnostics are saved'),
        'supervision': 'original pair class only; no confidence filtering',
        'intervals': {'method': 'Hoeffding-Bonferroni', 'alpha': .05, 'family': 6,
                      'unit': 'pair', 'paired_width': 2,
                      'conditional_on': 'one synthetic key, panel sampling and fitted models'},
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS), 'work_caps': work_caps(),
        'updates_per_fit': steps_per_fit(),
        'train_presentations_per_fit': EPOCHS * SPLIT_ROWS['train'],
        'source_pin_env': SOURCE_PIN_ENV, 'wall_seconds': WALL_SECONDS,
        'cpu_seconds': CPU_SECONDS, 'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES, 'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID,
        'physical_gpu_index': GPU_PHYSICAL_INDEX, 'gpu_free_bytes_min': GPU_FREE_BYTES,
    }
