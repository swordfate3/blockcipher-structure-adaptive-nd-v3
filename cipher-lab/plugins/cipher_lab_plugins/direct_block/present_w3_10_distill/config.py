"""Frozen distilled W(3,10) recipe, teacher sources and exact count caps."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..present_w3_10_pair import config as previous

METHOD = 'direct-block-present80-w3-10-distill-v1'
RUN_ID = 'innovation2-present-w3-10-distill-20261208'
SOURCE_PIN_ENV = 'PRESENT_W3_10_DISTILL_SOURCE_SHA256'

SPLIT_ROWS = {'train': 32768, 'dev': 8192, 'test': 65536}
SPLIT_SEED = 2026120811
DOMAIN = 'cipher-lab/present80/w3-10-distill/v1'
SLOTS = ('baseline', 'distilled')
WIDTH = 64
WINDOW_BITS = 16
INPUT_BITS = 2 * WIDTH
HIDDEN = 128
PARAMETERS = 33_153
EPOCHS = 20
BATCH_SIZE = 256
INIT_SEED = 73
ORDER_SEED = 20261201
KAT_BLOCKS = 18

# The previous 129-wide pair panel, replayed from its own frozen sampler.
HISTORICAL_PANEL_SHA256 = {
    'train': 'f70596bd3a5c3d94aeee0b1d61194ee29f54252f984d99129aa8b735e1aca9bc',
    'dev': '4e8377eeb0be4ff9923694756792d0b2622acd948c3a451ff0c7bb3c7e887a05',
    'test': 'f8454876c02f06aedea69c676738cb9746e33ca1ee11b027ed885898cad3e57f',
}
PREVIOUS_PANEL_SHA256 = HISTORICAL_PANEL_SHA256

KEY_ID = previous.KEY_ID
KEY_BATCH_ID, KEY_BATCH_SHA256 = previous.KEY_BATCH_ID, previous.KEY_BATCH_SHA256
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = (
    previous.GPU_DEVICE, previous.GPU_UUID, previous.GPU_FREE_BYTES)
CUBLAS_WORKSPACE_CONFIG = previous.CUBLAS_WORKSPACE_CONFIG
WALL_SECONDS, CPU_SECONDS = previous.WALL_SECONDS, previous.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = (
    previous.RSS_BYTES, previous.OUTPUT_BYTES, previous.CHECKPOINT_BYTES)
optimizer_options = previous.optimizer_options

# Reuse the exact frozen providers and loader admitted by the previous pair.
TEACHER_LOADER = (
    'cipher_lab_plugins.direct_block.present_w3_10_pair.runtime.load_sources')
TEACHER_PREDICTOR_SOURCE_ENV = str(previous.predictor_source()['path_env'])
TEACHER_SCORE3_SOURCE_ENV = previous.SCORE3_SOURCE_ENV
PREDICTOR_SOURCE_ENV = TEACHER_PREDICTOR_SOURCE_ENV
SCORE3_SOURCE_ENV = TEACHER_SCORE3_SOURCE_ENV
LOAD_SOURCES = TEACHER_LOADER
score3_source = previous.score3_source
predictor_source = previous.predictor_source


def source_binding() -> dict[str, object]:
    """Record both frozen teacher sources exactly as the previous pair did."""
    return {
        'predictor': previous.predictor_source(),
        'score3': previous.score3_source(),
    }


def _steps(rows: int) -> int:
    return (rows + BATCH_SIZE - 1) // BATCH_SIZE


def steps_per_fit() -> int:
    return EPOCHS * _steps(SPLIT_ROWS['train'])


def work_caps() -> dict[str, int]:
    rows = SPLIT_ROWS
    endpoints = 2 * sum(rows.values())
    teacher_endpoints = 2 * rows['train']
    return {
        'fits': len(SLOTS),
        'train_presentations': EPOCHS * len(SLOTS) * rows['train'],
        'dev_forward_pairs': len(SLOTS) * rows['dev'],
        'test_forward_pairs': len(SLOTS) * rows['test'],
        'frozen_predictor_endpoints': teacher_endpoints,
        'frozen_score_pairs': rows['train'],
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
                  'conditional on the fixed synthetic key, the equal-weight TRAIN teacher '
                  'recipe, current panel and fitted models'),
        'label': ('balanced original plaintext-pair class; both ciphertexts are the complete '
                  'MSB0 ten-round outputs including final whitening'),
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'sampling': ('public SHAKE domains; distinct endpoints across all splits, excluding '
                     'the R3 absolute predictor TRAIN/TEST history, the replayed old-B '
                     'TRAIN/DEV/TEST panels and the replayed previous 129-wide pair '
                     'TRAIN/DEV/TEST panels'),
        'historical_panel_sha256': dict(HISTORICAL_PANEL_SHA256),
        'slots_order': list(SLOTS),
        'features': {'baseline': '[C10, C10\']',
                     'distilled': '[C10, C10\'] with a TRAIN-only soft target'},
        'feature_columns': 'left C10 [0..63], right C10 [64..127]',
        'shared_columns': 'all 128 input columns and hard labels are identical across both arms',
        'teacher_target': ('q = 0.5*y + 0.5*sigmoid(s3), temperature 1, equal weight; '
                           'TRAIN backpropagation only'),
        'teacher_flow': ('each TRAIN endpoint predicted once, first 16 MSB0 hard window bits '
                         'from each side concatenated left then right and scored once'),
        'window_bits': WINDOW_BITS, 'window_positions_msb0': [0, WINDOW_BITS - 1],
        'width': WIDTH, 'input_bits': INPUT_BITS,
        'classifier_input': '128-dimensional FP32 complete paired ten-round ciphertext bits',
        'predictor_input': 'one plaintext endpoint per row, 64 MSB0 bits, FP32',
        'source_binding': source_binding(),
        'predictor_source': predictor_source(),
        'score3_source': score3_source(),
        'source_loader': TEACHER_LOADER,
        'predictor_source_env': TEACHER_PREDICTOR_SOURCE_ENV,
        'score3_source_env': TEACHER_SCORE3_SOURCE_ENV,
        'architecture': [INPUT_BITS, HIDDEN, HIDDEN, 1], 'hidden_activation': 'ReLU',
        'parameters': PARAMETERS, 'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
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
        'supervision': ('baseline: original hard pair class; distilled: equal-weight soft '
                        'target on TRAIN only; DEV and TEST use the original hard class'),
        'source_runtime': ('frozen absolute R3 predictor and frozen old-B e20 checkpoint; '
                           'optimizer-free inference only, no teacher on DEV or TEST'),
        'reference': ('only the two aligned TEST arms are scored; the frozen teacher targets '
                      'TRAIN only and has no TEST forward'),
        'paired': {'contrast': 'distilled-baseline', 'metric': 'pair classification accuracy',
                   'alpha': .05, 'unit': 'pair', 'method': 'two-sided Hoeffding',
                   'paired_width': 2,
                   'criterion': 'reference lower bound > 0',
                   'conditional_on': ('one synthetic key, panel sampling, the fixed '
                                      'equal-weight teacher recipe and fitted models')},
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS), 'work_caps': work_caps(),
        'updates_per_fit': steps_per_fit(),
        'train_presentations_per_fit': EPOCHS * SPLIT_ROWS['train'],
        'source_pin_env': SOURCE_PIN_ENV, 'teacher_loader': TEACHER_LOADER,
        'teacher_predictor_source_env': TEACHER_PREDICTOR_SOURCE_ENV,
        'teacher_score3_source_env': TEACHER_SCORE3_SOURCE_ENV,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES, 'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID,
        'physical_gpu_index': GPU_PHYSICAL_INDEX, 'gpu_free_bytes_min': GPU_FREE_BYTES,
    }
