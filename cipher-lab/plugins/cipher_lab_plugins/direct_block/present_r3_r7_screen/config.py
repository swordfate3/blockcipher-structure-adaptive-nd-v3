"""Frozen R3R7 screening recipe, absolute predictor source and exact count caps."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..present_w3_10_distill import config as previous
from ..present_w3_10_pair import config as previous_pair

METHOD = 'direct-block-present80-r3-r7-screen-v1'
RUN_ID = 'innovation2-present-r3-r7-screen-20261208'
SOURCE_PIN_ENV = 'PRESENT_R3_R7_SCREEN_SOURCE_SHA256'

# The TRAIN classifier rows and the larger candidate pool are distinct budgets.
SPLIT_ROWS = {'train': 32768, 'dev': 8192, 'test': 65536}
TRAIN_CANDIDATES = 34_816
SPLIT_SEED = 2026120812
DOMAIN = 'cipher-lab/present80/r3-r7-screen/v1'
SLOTS = ('baseline', 'screened')
WIDTH = 64
INPUT_BITS = 2 * WIDTH
HIDDEN = 128
PARAMETERS = 33_153
EPOCHS = 20
BATCH_SIZE = 256
INIT_SEED = 73
ORDER_SEED = 20261201
SELECT_PER_CLASS = 16_384
KAT_BLOCKS = 24

# The previous pair panel replayed through its retained sampler.
PREVIOUS_PAIR_PANEL_SHA256 = dict(previous_pair.HISTORICAL_PANEL_SHA256)
# The previous distilled panel, replayed with its original seed and domain.
PREVIOUS_DISTILL_PANEL_SHA256 = {
    'train': 'adac4f1013f9f6aa63370f4f746602b93e62a7db11ad4ee61502bf892c396e81',
    'dev': 'fb2c63b9a0c443142ead060b30ac0124ab557c941647115a2274f0e53595faf2',
    'test': '4de23302759c495aa41cf077534cfbd403328e3adb046b6c5135aba645707290',
}

KEY_ID = previous.KEY_ID
KEY_BATCH_ID, KEY_BATCH_SHA256 = previous.KEY_BATCH_ID, previous.KEY_BATCH_SHA256
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = (
    previous.GPU_DEVICE, previous.GPU_UUID, previous.GPU_FREE_BYTES)
CUBLAS_WORKSPACE_CONFIG = previous.CUBLAS_WORKSPACE_CONFIG
WALL_SECONDS, CPU_SECONDS = previous.WALL_SECONDS, previous.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = (
    previous.RSS_BYTES, previous.OUTPUT_BYTES, previous.CHECKPOINT_BYTES)
optimizer_options = previous.optimizer_options

PREDICTOR_SOURCE_ENV = str(previous.predictor_source()['path_env'])
predictor_source = previous.predictor_source


def source_binding() -> dict[str, object]:
    """Record only the frozen absolute three-round predictor; there is no scorer."""
    return {'predictor': predictor_source()}


def _steps(rows: int) -> int:
    return (rows + BATCH_SIZE - 1) // BATCH_SIZE


def steps_per_fit() -> int:
    return EPOCHS * _steps(SPLIT_ROWS['train'])


def work_caps() -> dict[str, int]:
    endpoints = 2 * TRAIN_CANDIDATES
    return {
        'fits': len(SLOTS),
        'train_presentations': EPOCHS * len(SLOTS) * SPLIT_ROWS['train'],
        'dev_forward_pairs': len(SLOTS) * SPLIT_ROWS['dev'],
        'test_forward_pairs': len(SLOTS) * SPLIT_ROWS['test'],
        'frozen_predictor_endpoints': endpoints,
        'reference_r3_blocks': endpoints,
        'direct_r7_blocks': 2 * (TRAIN_CANDIDATES + SPLIT_ROWS['dev']
                                 + SPLIT_ROWS['test']),
        'resumed_r7_blocks': endpoints,
        'kat_blocks': KAT_BLOCKS,
    }


def count_caps() -> Counts:
    work = work_caps()
    return Counts(
        real_blocks=(work['reference_r3_blocks'] + work['direct_r7_blocks']
                     + work['resumed_r7_blocks'] + work['kat_blocks']),
        null_words=0,
        optimizer_updates=work['fits'] * steps_per_fit(),
        forward_rows=sum(work[name] for name in (
            'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
            'frozen_predictor_endpoints')))


CAPS = count_caps()


def recipe() -> dict[str, object]:
    work = work_caps()
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'model_order': list(SLOTS), 'cipher': 'PRESENT-80', 'rounds': 7,
        'key_id': KEY_ID, 'key_batch_id': KEY_BATCH_ID,
        'key_batch_sha256': KEY_BATCH_SHA256,
        'key_policy': 'retained synthetic K01, label-side only',
        'scope': ('one synthetic key and one aligned paired panel; exploratory measurement '
                  'conditional on the fixed synthetic key, the screened TRAIN recipe, the '
                  'shared direct seven-round DEV/TEST panel and fitted models'),
        'label': ('balanced original plaintext-pair class; both ciphertexts are the complete '
                  'MSB0 seven-round outputs including final whitening'),
        'split_rows': dict(SPLIT_ROWS), 'train_candidates': TRAIN_CANDIDATES,
        'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'sampling': ('public SHAKE domains; distinct endpoints across the candidate, DEV and '
                     'TEST splits, excluding the R3 absolute predictor history, the replayed '
                     'old-B panels, the replayed previous pair panels and the replayed previous '
                     'distilled panels'),
        'previous_pair_panel_sha256': dict(PREVIOUS_PAIR_PANEL_SHA256),
        'previous_distill_panel_sha256': dict(PREVIOUS_DISTILL_PANEL_SHA256),
        'slots_order': list(SLOTS),
        'features': {
            'baseline': '[C7, C7\'] for the first equal quota of candidate pairs per class',
            'screened': ('[C7, C7\'] for the first equal quota of candidate pairs per class '
                         'whose two predicted three-round endpoints both match the true '
                         'three-round endpoints'),
        },
        'feature_columns': 'left C7 [0..63], right C7 [64..127]',
        'shared_columns': ('all 128 ciphertext columns, feature construction and hard labels '
                           'use the same layout in both arms'),
        'screening': {
            'rule': ('both complete 64-bit predicted three-round endpoints equal the true '
                     'three-round endpoints'),
            'scope': 'TRAIN membership only; DEV/TEST stay unscreened',
            'quota_per_class': SELECT_PER_CLASS,
            'predictor': 'frozen absolute three-round predictor; no teacher or score input',
        },
        'width': WIDTH, 'input_bits': INPUT_BITS,
        'classifier_input': '128-dimensional FP32 complete paired seven-round ciphertext bits',
        'predictor_input': 'one plaintext endpoint per row, 64 MSB0 bits, FP32',
        'predictor_source': predictor_source(),
        'source_binding': source_binding(),
        'architecture': [INPUT_BITS, HIDDEN, HIDDEN, 1],
        'hidden_activation': 'ReLU', 'parameters': PARAMETERS,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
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
        'supervision': ('original hard pair class only; screening changes TRAIN membership, '
                        'never labels or ciphertext construction'),
        'source_runtime': ('frozen absolute R3 predictor on TRAIN candidate endpoints only; '
                           'optimizer-free inference, no teacher score on any split'),
        'reference': ('both arms share the same unscreened direct seven-round DEV and TEST '
                      'panels built from one fresh candidate source'),
        'paired': {
            'contrast': 'screened-baseline', 'metric': 'pair classification accuracy',
            'alpha': .05, 'unit': 'pair', 'method': 'two-sided Hoeffding',
            'paired_width': 2, 'criterion': 'reference lower bound > 0',
            'conditional_on': ('one synthetic key, panel sampling, the screening rule and '
                               'fitted models'),
        },
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS), 'work_caps': work,
        'updates_per_fit': steps_per_fit(),
        'train_presentations_per_fit': EPOCHS * SPLIT_ROWS['train'],
        'source_pin_env': SOURCE_PIN_ENV, 'predictor_source_env': PREDICTOR_SOURCE_ENV,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES, 'gpu_device': GPU_DEVICE,
        'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES,
    }
