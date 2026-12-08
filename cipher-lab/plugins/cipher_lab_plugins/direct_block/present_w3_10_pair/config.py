"""Frozen paired PRESENT W(3,10) recipe, bound sources and count caps."""
from __future__ import annotations

from pathlib import PurePosixPath

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..present_r3_predicted_window import config as old_b
from ..present_r45_transfer import config as r45

METHOD = 'direct-block-present80-w3-10-pair-v1'
RUN_ID = 'innovation2-present-w3-10-pair-20261208'
SOURCE_PIN_ENV = 'PRESENT_W3_10_PAIR_SOURCE_SHA256'

SPLIT_ROWS = {'train': 32768, 'dev': 8192, 'test': 65536}
SPLIT_SEED = 2026120810
DOMAIN = 'cipher-lab/present80/w3-10-pair/v1'
SLOTS = ('baseline', 'assisted')
WIDTH = 64
WINDOW_BITS = 16
INPUT_BITS = 2 * WIDTH + 1
BATCH_SIZE = 256
KAT_BLOCKS = 18
HIDDEN = 128
PARAMETERS = {slot: 33_281 for slot in SLOTS}
EPOCHS = 20
INIT_SEED = 73
ORDER_SEED = 20261201

HISTORICAL_PANEL_SHA256 = {
    'train': 'bce2c7c079a3e96f954da7570feedef0d5f57a7f72c7dba252f371c805d94748',
    'dev': '00e0253d43370e8e7f73ee367f72ba545397450f3f9d9831e132162ce2cdbea4',
    'test': '7ea3d986bf6681308bb4832ba3fe254e5006a67afcfae547f8144f68cb980096',
}

KEY_ID = r45.KEY_ID
KEY_BATCH_ID, KEY_BATCH_SHA256 = r45.KEY_BATCH_ID, r45.KEY_BATCH_SHA256
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = r45.GPU_DEVICE, r45.GPU_UUID, r45.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = r45.CUBLAS_WORKSPACE_CONFIG
WALL_SECONDS, CPU_SECONDS = 3600, 14_400
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = (
    r45.RSS_BYTES, r45.OUTPUT_BYTES, r45.CHECKPOINT_BYTES)
optimizer_options = r45.optimizer_options

SCORE3_SOURCE_ENV = 'PRESENT_W3_10_PAIR_SCORE3_CHECKPOINT'
SCORE3_SOURCE_RUN_ID = old_b.RUN_ID
SCORE3_SOURCE_REF = PurePosixPath(
    'work/models', SCORE3_SOURCE_RUN_ID, 'predicted.pt')
SCORE3_SOURCE_SHA256 = (
    '274327f38d75f53ee5a77ce8e647c0dc85f96529573e3a15db0cf5d161b3b6ef')
SCORE3_SOURCE_IDENTITY = f'{old_b.METHOD}/predicted/e{old_b.EPOCHS}'
SCORE3_EPOCH = old_b.EPOCHS


def predictor_source() -> dict[str, object]:
    """The frozen absolute R3 predictor reused through its retained loader."""
    source = r45.warm_source()
    del source['prefix_blocks']
    return {**source, 'epoch': 100, 'weights': 'complete network', 'updates': 0}


def score3_source() -> dict[str, object]:
    """The frozen old-B e20 classifier over concatenated absolute windows."""
    return {
        'run_id': SCORE3_SOURCE_RUN_ID, 'ref': SCORE3_SOURCE_REF.as_posix(),
        'sha256': SCORE3_SOURCE_SHA256, 'checkpoint_identity': SCORE3_SOURCE_IDENTITY,
        'epoch': SCORE3_EPOCH, 'slot': 'predicted', 'rounds': 3,
        'input': 'left then right 16-bit absolute predicted hard windows',
        'weights': 'complete network', 'updates': 0, 'path_env': SCORE3_SOURCE_ENV,
    }


def source_binding() -> dict[str, object]:
    return {'predictor': predictor_source(), 'score3': score3_source()}


def _steps(rows: int) -> int:
    return (rows + BATCH_SIZE - 1) // BATCH_SIZE


def steps_per_fit() -> int:
    return EPOCHS * _steps(SPLIT_ROWS['train'])


def work_caps() -> dict[str, int]:
    rows = SPLIT_ROWS
    endpoints = 2 * sum(rows.values())
    return {
        'fits': len(SLOTS),
        'train_presentations': EPOCHS * len(SLOTS) * rows['train'],
        'dev_forward_pairs': len(SLOTS) * rows['dev'],
        'test_forward_pairs': len(SLOTS) * rows['test'],
        'frozen_predictor_endpoints': endpoints,
        'frozen_score_pairs': sum(rows.values()),
        'label_blocks': KAT_BLOCKS + endpoints,
    }


def count_caps() -> Counts:
    work = work_caps()
    return Counts(
        real_blocks=work['label_blocks'], null_words=0,
        optimizer_updates=work['fits'] * steps_per_fit(),
        forward_rows=sum(work[name] for name in (
            'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
            'frozen_predictor_endpoints', 'frozen_score_pairs')))


CAPS = count_caps()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'model_order': list(SLOTS), 'cipher': 'PRESENT-80', 'rounds': 10,
        'key_id': KEY_ID, 'key_batch_id': KEY_BATCH_ID, 'key_batch_sha256': KEY_BATCH_SHA256,
        'key_policy': 'retained synthetic K01, label-side only',
        'scope': ('one synthetic key and one aligned paired panel; exploratory measurement '
                  'conditional on the fixed synthetic key, test-visible same-pair derived '
                  'score, current panel and fitted models'),
        'label': ('balanced original plaintext-pair class; both ciphertexts are the complete '
                  'MSB0 ten-round outputs including final whitening'),
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'sampling': ('public SHAKE domains; distinct endpoints across all splits, excluding '
                     'the R3 absolute predictor TRAIN/TEST history and the replayed old-B '
                     'TRAIN/DEV/TEST panels'),
        'historical_panel_sha256': dict(HISTORICAL_PANEL_SHA256),
        'slots_order': list(SLOTS),
        'features': {'baseline': '[C10, C10\', 0]',
                     'assisted': '[C10, C10\', s3]'},
        'feature_columns': 'left C10 [0..63], right C10 [64..127], score [128]',
        'shared_columns': 'columns 0..127 and labels are identical across both arms',
        'score3_feature': ('frozen old-B FP32 logit on the left-then-right concatenation of '
                           'the two absolute 16-bit predicted windows'),
        'window_bits': WINDOW_BITS, 'window_positions_msb0': [0, WINDOW_BITS - 1],
        'width': WIDTH, 'input_bits': INPUT_BITS,
        'classifier_input': '129-dimensional FP32 paired ciphertext and optional score',
        'predictor_input': 'one plaintext endpoint per row, 64 MSB0 bits, FP32',
        'predictor_source': predictor_source(), 'score3_source': score3_source(),
        'architecture': [INPUT_BITS, HIDDEN, HIDDEN, 1], 'hidden_activation': 'ReLU',
        'parameters': dict(PARAMETERS), 'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'loss': 'mean BCE with logits',
        'optimizer': {'name': 'RMSprop', **optimizer_options()}, 'grad_clip': None,
        'dtype': 'FP32', 'amp': False, 'tf32': False, 'deterministic': True,
        'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'prediction': 'logits >= 0; ties predict 1',
        'selection': 'fixed e20 strict restore; both arms share init and order',
        'dev_selections': 0, 'retry_count': 0,
        'test_admission': ('after both e20 checkpoints are durably saved, strictly restored '
                           'and SHA-verified and both DEV diagnostics are saved'),
        'supervision': 'original pair class only; no confidence filtering',
        'source_runtime': ('frozen absolute R3 predictor and frozen old-B e20 checkpoint; '
                           'optimizer-free inference only'),
        'reference': ('frozen three-round direct decision is descriptive and reuses the same '
                      'score3 forward'),
        'paired': {'contrast': 'assisted-baseline', 'metric': 'pair classification accuracy',
                   'alpha': .05, 'unit': 'pair', 'method': 'two-sided Hoeffding',
                   'paired_width': 2,
                   'criterion': 'reference lower bound > 0',
                   'conditional_on': ('one synthetic key, panel sampling, test-visible '
                                      'same-pair score and fitted models')},
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS), 'work_caps': work_caps(),
        'updates_per_fit': steps_per_fit(),
        'train_presentations_per_fit': EPOCHS * SPLIT_ROWS['train'],
        'source_pin_env': SOURCE_PIN_ENV, 'score3_source_env': SCORE3_SOURCE_ENV,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES, 'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID,
        'physical_gpu_index': GPU_PHYSICAL_INDEX, 'gpu_free_bytes_min': GPU_FREE_BYTES,
    }
