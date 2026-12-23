"""Frozen recipe, per-fit batch counts and admission ceilings. Stdlib only."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TypedDict

from ..simeck_r3_predicted_pair import config as base


class RMSpropBase(TypedDict):
    alpha: float
    eps: float
    momentum: float
    centered: bool
    weight_decay: float
    foreach: bool

METHOD = 'direct-block-skinny-r8-e2e-fusion-v1'
RUN_ID = 'innovation2-skinny-r8-e2e-fusion-20261223'
SOURCE_PIN_ENV = 'SKINNY_R8_E2E_FUSION_SOURCE_SHA256'
KEY_ARCHIVE_ENV = 'ROUTED64_KEY_ARCHIVE'
KEY_ARCHIVE_SHA_ENV = 'ROUTED64_KEY_ARCHIVE_SHA256'
KEY_ARCHIVE_SHA256 = '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'
# Stage B1 predictor archive (reused read-only for the e2e-ft-from-b1b2 warm start).
PREDICTOR_ARCHIVE_ENV = 'SKINNY_R8_INV_PREDICTOR_MODEL_ARCHIVE'
PREDICTOR_RUN_ID = 'innovation2-skinny-r8-inv-pred-20261223'
PREDICTOR_SOURCE_SHA256 = '5b759a131737b0ff1a8cbe410c3939ae67a2a8be1f6f853c0bcb822ef453a055'
# Measured exactly: len(checkpoint.dump(skinny_r8_inv_pred.model.build(), identity=...)) with
# the production descriptor identity (fixed-length literal, so the size is descriptor-invariant).
PREDICTOR_BYTES = 4_727_045
PREDICTOR_SLOTS = {'k01': 'skinny-r8-to-r7-k01', 'k02': 'skinny-r8-to-r7-k02'}
PREDICTOR_SHA256 = {
    'k01': 'b40d0dcd8066c98f4074ebc673bb3383f0be180bdf0935090d43e69be1243e50',
    'k02': '8b52addf625847e554e42bad09ef44992c0b85df73f8e2c4278a4bb2b84bbb36',
}
# Stage B2 classifier archive (reused read-only for the e2e-ft-from-b1b2 warm start).
CLASSIFIER_ARCHIVE_ENV = 'SKINNY_R8_PEEL_PAIR_MODEL_ARCHIVE'
CLASSIFIER_RUN_ID = 'innovation2-skinny-r8-peel-pair-20261223'
CLASSIFIER_METHOD = 'direct-block-skinny-r8-peel-pair-v1'
# Measured exactly: len(checkpoint.dump(WordResNet(block_words=2), identity=...)) with the
# production Stage B2 literal identity '<method>/<slot>/e20'.
CLASSIFIER_BYTES = 359_733
CLASSIFIER_SLOTS = {'k01': 'k01-peeled-pred-r7', 'k02': 'k02-peeled-pred-r7'}
CLASSIFIER_SHA256 = {
    'k01': 'f1407676a2405920804a862f0eba9e8d5e133c385b63745244918e646f874880',
    'k02': 'b03b7246b4a51f050d98722e9afbb9631ccec12a1115830920a6524bdbfc14ff',
}
CLASSIFIER_PRIOR_STEPS = 390_640

CIPHER = 'skinny'
SOURCE_ROUND, TARGET_ROUND = 8, 7
DIFFERENCE = 0x2000
KEY_IDS = base.KEY_IDS
ARMS = ('e2e-cold-start', 'e2e-ft-from-b1b2')
SLOTS = tuple(f'{key}-{arm}' for key in KEY_IDS for arm in ARMS)
PAIRED = (('e2e-ft-from-b1b2', 'e2e-cold-start'),)
# Simultaneous interval family: two arm accuracies and one paired contrast per key.
CI_FAMILY = len(KEY_IDS) * (len(ARMS) + len(PAIRED))
EPOCHS, BATCH_SIZE, CHUNK_ROWS = base.EPOCHS, base.BATCH_SIZE, base.CHUNK_ROWS
# Identical to Stage B2 so both stages score exactly the same TEST row indices.
SPLIT_ROWS = {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
SPLIT_SEED, DOMAIN = 20261223, 'cipher-lab/skinny-r8-peel-pair/v1'
INIT_SEED, ORDER_SEED = base.INIT_SEED, base.ORDER_SEED
PEELER_PARAMETERS = 1_180_864
CLASSIFIER_PARAMETERS = 85_025
PARAMETERS = PEELER_PARAMETERS + CLASSIFIER_PARAMETERS
INPUT_BITS = 128
# Two full 32-round KAT paths, a 7-round prefix pair, an [7, 8) continuation pair and a
# direct R8 pair over four public points. Each actual block call is charged separately.
KAT_BLOCK_LIMIT = 18
GRAD_CLIP = 1.0
COLD_START_LR = 1e-3
FT_PEELER_LR = 1e-4
FT_CLASSIFIER_LR = 5e-4
FT_COSINE_MIN_FACTOR = 0.1
GPU_PHYSICAL_INDEX = 0
GPU_UUID = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
GPU_DEVICE = 'cuda:0'
GPU_NAME = 'NVIDIA RTX A6000'
GPU_FREE_BYTES = 24000 * 2**20
CUBLAS_WORKSPACE_CONFIG = ':16:8'
GPU_UTILIZATION_MAX_PERCENT = 30
WALL_SECONDS = CPU_SECONDS = 72 * 3600
KEY_WALL_SECONDS = KEY_CPU_SECONDS = 72 * 3600
RSS_BYTES, OUTPUT_BYTES = 8 * 2**30, 2 * 2**30
CHECKPOINT_BYTES = 64 * 2**20


def cosine_factor(epoch: int, epochs: int = EPOCHS) -> float:
    """Cosine decay multiplier from 1.0 at epoch 0 to ``FT_COSINE_MIN_FACTOR`` near the end.

    The denominator is the full epoch count, so the last epoch still sits above the floor
    and every epoch of the fine-tune receives a strictly defined, reproducible LR.
    """
    if type(epoch) is not int or not 0 <= epoch < epochs:
        raise ValueError('epoch must satisfy 0 <= epoch < epochs')
    if type(epochs) is not int or epochs < 1:
        raise ValueError('epochs must be a positive integer')
    return FT_COSINE_MIN_FACTOR + 0.5 * (1.0 - FT_COSINE_MIN_FACTOR) * (
        1.0 + math.cos(math.pi * epoch / epochs))


def optimizer_base_options() -> RMSpropBase:
    return dict(alpha=0.9, eps=1e-7, momentum=0.0, centered=False,
                weight_decay=0.0, foreach=False)


def optimizer_options() -> base.RMSpropOptions:
    return dict(lr=COLD_START_LR, alpha=0.9, eps=1e-7, momentum=0.0, centered=False,
                weight_decay=0.0, foreach=False)


def steps_per_fit(train_rows: int | None = None) -> int:
    """Optimizer updates of one fit; the default resolves the frozen TRAIN size at call time."""
    rows = SPLIT_ROWS['train'] if train_rows is None else train_rows
    return EPOCHS * ((rows + BATCH_SIZE - 1) // BATCH_SIZE)


def accounting(*, kat_blocks: int = KAT_BLOCK_LIMIT,
               split_rows: Mapping[str, int] | None = None) -> tuple[dict[str, int], base.Counts]:
    """Derive the work ledger and Meter expectation from the frozen split sizes."""
    sizes = SPLIT_ROWS if split_rows is None else split_rows
    # TRAIN and DEV are encrypted directly to R8: no S_7 is ever built for them.
    round8_direct_blocks = 2 * len(KEY_IDS) * (sizes['train'] + sizes['dev'])
    # TEST alone needs the true S_7 for the read-only post-hoc peel diagnostic.
    test_prefix7_blocks = 2 * len(KEY_IDS) * sizes['test']
    test_round8_blocks = 2 * len(KEY_IDS) * sizes['test']
    fits = len(SLOTS)
    train_presentations = fits * EPOCHS * sizes['train']
    dev_forward_pairs = fits * sizes['dev']
    test_forward_pairs = fits * sizes['test']
    work = {
        'fits': fits, 'train_presentations': train_presentations,
        'dev_forward_pairs': dev_forward_pairs, 'test_forward_pairs': test_forward_pairs,
        'round8_direct_blocks': round8_direct_blocks, 'test_prefix7_blocks': test_prefix7_blocks,
        'test_round8_blocks': test_round8_blocks, 'kat_blocks': kat_blocks,
    }
    counts = base.Counts(
        real_blocks=round8_direct_blocks + test_prefix7_blocks + test_round8_blocks + kat_blocks,
        null_words=0, optimizer_updates=fits * steps_per_fit(sizes['train']),
        forward_rows=train_presentations + dev_forward_pairs + test_forward_pairs,
    )
    return work, counts


def work_caps() -> dict[str, int]:
    return accounting()[0]


def count_caps() -> base.Counts:
    return accounting()[1]


CAPS = count_caps()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'source_pin_env': SOURCE_PIN_ENV,
        'cipher': CIPHER, 'slots': list(SLOTS), 'key_ids': list(KEY_IDS),
        'design': ('SKINNY-64/64 R8 ciphertext pair, end-to-end fused peeler+classifier; two '
                   'arms per key sharing plaintext pairs, masks, labels and TEST indices with '
                   'Stage B2'),
        'arms': list(ARMS), 'paired_contrasts': [list(pair) for pair in PAIRED],
        'source_round': SOURCE_ROUND, 'target_round': TARGET_ROUND, 'difference': DIFFERENCE,
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'chunk_rows': CHUNK_ROWS,
        'sampling': ('fixed SHAKE plaintext anchors, masks and labels per split; both arms '
                     'share the ordered rows and labels of one panel; identical to Stage B2'),
        'label': ('balanced hard labels; positive pairs differ by the fixed XOR difference, '
                  'negative masks exclude zero and the positive difference'),
        'arm_inputs': {
            'e2e-cold-start': ('actual R8 ciphertext pair [C_8^0, C_8^1] through a freshly '
                               'initialized fused EndToEndSkinnyFusion; constant LR'),
            'e2e-ft-from-b1b2': ('actual R8 ciphertext pair [C_8^0, C_8^1] through '
                                 'EndToEndSkinnyFusion warm-started from the Stage B1 peeler '
                                 'and Stage B2 classifier; differential LR with cosine decay'),
        },
        'key_archive': {'id': 'routed64-v1', 'bytes': 80, 'sha256': KEY_ARCHIVE_SHA256,
                        'archive_env': KEY_ARCHIVE_ENV, 'sha256_env': KEY_ARCHIVE_SHA_ENV,
                        'skinny_byte_range': [32, 48], 'key_bytes': 8},
        'predictor': {'run_id': PREDICTOR_RUN_ID, 'source_sha256': PREDICTOR_SOURCE_SHA256,
                      'archive_env': PREDICTOR_ARCHIVE_ENV,
                      'slots': [PREDICTOR_SLOTS[key] for key in KEY_IDS],
                      'archive_bytes': PREDICTOR_BYTES,
                      'archive_sha256': dict(PREDICTOR_SHA256),
                      'descriptor': ('direct-block-skinny-r8-inv-pred-v1/'
                                     'checkpoint-v1/<descriptor SHA256>'),
                      'architecture': {'lstm_layers': 2, 'lstm_width': 300, 'dropout': 0,
                                       'input_tokens': 4, 'token_bits': 16,
                                       'parameters': PEELER_PARAMETERS,
                                       'readout': 'head(output[:, :, :])'},
                      # Stage B1 weights are read and validated on CPU, then copied into
                      # EndToEndSkinnyFusion on GPU0 and jointly fine-tuned by e2e-ft-from-b1b2.
                      'archive_device': 'cpu', 'frozen_during_training': False,
                      'weights_only': True,
                      'input_bits': 64, 'threshold': 'raw logit >= 0',
                      'packing': 'MSB0 64-bit words',
                      'application': ('independent per half inside the fused network; never '
                                      'sees labels or the other half'),
                      'role': 'warm start of the fused peeler for e2e-ft-from-b1b2 only'},
        'classifier': {'run_id': CLASSIFIER_RUN_ID, 'method': CLASSIFIER_METHOD,
                       'archive_env': CLASSIFIER_ARCHIVE_ENV,
                       'slots': [CLASSIFIER_SLOTS[key] for key in KEY_IDS],
                       'archive_bytes': CLASSIFIER_BYTES,
                       'archive_sha256': dict(CLASSIFIER_SHA256),
                       'prior_steps': CLASSIFIER_PRIOR_STEPS,
                       'architecture': 'WordResNet(2)', 'parameters': CLASSIFIER_PARAMETERS,
                       'identity': f'{CLASSIFIER_METHOD}/<slot>/e{EPOCHS}',
                       'role': 'warm start of the fused classifier for e2e-ft-from-b1b2 only'},
        'state_encoding': ('row-major MS-nibble-first 4x4 nibble state; two low-first uint32 '
                           'key words unpacked as unpack(">2I", key)[::-1]'),
        'pair': ('plaintext pair (P_0, P_1 = P_0 XOR mask), encrypted to C_8 directly for '
                 'TRAIN and DEV; TEST builds S_7 via [0,7) then C_8 via [7,8) so the true S_7 '
                 'stays in memory for the read-only post-hoc peel aggregate'),
        'classifier_input': 'FP32 [N,128], left block then right block in MSB0 order',
        'architecture': {'name': 'EndToEndSkinnyFusion', 'peeler': 'InverseSkinnyLSTM()',
                         'classifier': 'WordResNet(block_words=2)',
                         'peeler_parameters': PEELER_PARAMETERS,
                         'classifier_parameters': CLASSIFIER_PARAMETERS,
                         'parameters': PARAMETERS, 'input_bits': INPUT_BITS,
                         'peel_gate': 'sigmoid(peel_logits) per half, strictly independent',
                         'peel_shape': '[N, 1, 2, 64] FP32 fed to WordResNet(2)'},
        'fits': len(SLOTS), 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared full TRAIN permutation across both arms of one key',
        'optimizer': {'name': 'RMSprop', 'base': {
            'alpha': 0.9, 'eps': 1e-7, 'momentum': 0.0, 'centered': False,
            'weight_decay': 0.0, 'foreach': False}, 'grad_clip': GRAD_CLIP,
            'cold_start_lr': COLD_START_LR,
            'ft_peeler_lr': FT_PEELER_LR, 'ft_classifier_lr': FT_CLASSIFIER_LR,
            'ft_cosine_min_factor': FT_COSINE_MIN_FACTOR,
            'schedule': ('e2e-cold-start: constant COLD_START_LR for all parameters; '
                         'e2e-ft-from-b1b2: peeler group FT_PEELER_LR * cosine_factor(epoch), '
                         'classifier group FT_CLASSIFIER_LR * cosine_factor(epoch)')},
        'loss': 'mean BCE with logits', 'dtype': 'FP32', 'amp': False, 'tf32': False,
        'deterministic': True, 'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'prediction': 'logits >= 0; ties predict 1',
        'selection': 'fixed final epoch strict restore',
        'retry_count': 0, 'dev_selections': 0,
        'test_admission': (f'global, after all {len(SLOTS)} weights pass strict restore '
                           'and DEV is validated'),
        'paired': {'metric': 'pair classification accuracy',
                   'contrasts': [list(pair) for pair in PAIRED],
                   'aggregate_schema': 2,
                   'joint_correctness': ('labels 0/1 x cells 00..11 in arms order; '
                                         '1=correct'),
                   'family': CI_FAMILY, 'alpha': .05,
                   'method': 'simultaneous two-sided Hoeffding with Bonferroni correction'},
        'panel_audit': {'plaintext_sha256': 'per split', 'mask_sha256': 'per split',
                        'label_sha256': 'per split',
                        'peel_diagnostic': ('TEST only: total_blocks, exact_blocks, '
                                            'half0_exact, half1_exact, both_exact_pairs, '
                                            'total_bits, bit_correct, bit_accuracy, '
                                            'block_accuracy; from the same single forward '
                                            'pass as the classification logits'),
                        'keyed_state_hashes': 'none'},
        'count_caps': dict(count_caps()), 'work_caps': work_caps(),
        'updates_per_fit_cap': steps_per_fit(SPLIT_ROWS['train']),
        'kat_blocks_limit': KAT_BLOCK_LIMIT,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'key_wall_seconds': KEY_WALL_SECONDS, 'key_cpu_seconds': KEY_CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'gpu_name': GPU_NAME,
        'physical_gpu_index': GPU_PHYSICAL_INDEX, 'gpu_free_bytes_min': GPU_FREE_BYTES,
        'gpu_utilization_max_percent': GPU_UTILIZATION_MAX_PERCENT,
        'claim_scope': ('fixed reduced-round keys/panels/models only; describes end-to-end '
                        'peel+classification utility on the same pairs; no full-cipher or '
                        'key-recovery inference'),
    }
