"""Frozen recipe, per-fit batch counts and admission ceilings. Stdlib only."""
from __future__ import annotations

from collections.abc import Mapping

from ..simeck_r3_predicted_pair import config as base

METHOD = 'direct-block-speck-r8-aux-s7-v1'
RUN_ID = 'innovation2-speck-r8-aux-s7-20261223'
SOURCE_PIN_ENV = 'SPECK_R8_AUX_S7_SOURCE_SHA256'
KEY_ARCHIVE_ENV = 'ROUTED64_KEY_ARCHIVE'
KEY_ARCHIVE_SHA_ENV = 'ROUTED64_KEY_ARCHIVE_SHA256'
KEY_ARCHIVE_SHA256 = '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'

CIPHER = 'speck'
SOURCE_ROUND, TARGET_ROUND = 8, 7
DIFFERENCE = 0x0000008080000000
KEY_IDS = base.KEY_IDS
ARMS = ('aux-s7-w1', 'aux-s7-w5')
AUX_WEIGHTS = {'aux-s7-w1': 1.0, 'aux-s7-w5': 5.0}
SLOTS = tuple(f'{key}-{arm}' for key in KEY_IDS for arm in ARMS)
PAIRED = (('aux-s7-w5', 'aux-s7-w1'),)
# Simultaneous interval family: two arm accuracies and one paired contrast per key.
CI_FAMILY = len(KEY_IDS) * (len(ARMS) + len(PAIRED))
EPOCHS, BATCH_SIZE, CHUNK_ROWS = base.EPOCHS, base.BATCH_SIZE, base.CHUNK_ROWS
SPLIT_ROWS = {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
SPLIT_SEED, DOMAIN = 20261222, 'cipher-lab/speck-r8-peel-pair/v1'
INIT_SEED, ORDER_SEED = base.INIT_SEED, base.ORDER_SEED
CLASSIFIER_PARAMETERS = 85_025
AUX_HEAD_PARAMETERS = 131_200
PARAMETERS = CLASSIFIER_PARAMETERS + AUX_HEAD_PARAMETERS
INPUT_BITS, AUX_BITS = 128, 128
GRAD_CLIP = None
# Two full 27-round KAT paths, a 7-round prefix pair, an [7, 8) continuation pair and a
# direct R8 pair over four public points. Each actual block call is charged separately.
KAT_BLOCK_LIMIT = 18
GPU_PHYSICAL_INDEX = 0
GPU_UUID = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
GPU_DEVICE = 'cuda:0'
GPU_NAME = 'NVIDIA RTX A6000'
GPU_FREE_BYTES = 24000 * 2**20
CUBLAS_WORKSPACE_CONFIG = ':16:8'
GPU_UTILIZATION_MAX_PERCENT = 30
WALL_SECONDS = CPU_SECONDS = 48 * 3600
KEY_WALL_SECONDS = KEY_CPU_SECONDS = 48 * 3600
RSS_BYTES, OUTPUT_BYTES = 8 * 2**30, 2 * 2**30
CHECKPOINT_BYTES = 16 * 2**20


def optimizer_options() -> base.RMSpropOptions:
    return dict(lr=0.001, alpha=0.9, eps=1e-7, momentum=0.0, centered=False,
                weight_decay=0.0, foreach=False)


def steps_per_fit(train_rows: int | None = None) -> int:
    """Optimizer updates of one fit; the default resolves the frozen TRAIN size at call time."""
    rows = SPLIT_ROWS['train'] if train_rows is None else train_rows
    return EPOCHS * ((rows + BATCH_SIZE - 1) // BATCH_SIZE)


def accounting(*, kat_blocks: int = KAT_BLOCK_LIMIT,
               split_rows: Mapping[str, int] | None = None) -> tuple[dict[str, int], base.Counts]:
    """Derive the work ledger and Meter expectation from the frozen split sizes."""
    sizes = SPLIT_ROWS if split_rows is None else split_rows
    total_pairs = len(KEY_IDS) * sum(sizes.values())
    # Every split builds S_7 via [0, 7) and then C_8 via [7, 8); each block is charged once.
    prefix7_blocks = 2 * total_pairs
    round8_blocks = 2 * total_pairs
    fits = len(SLOTS)
    train_presentations = fits * EPOCHS * sizes['train']
    dev_forward_pairs = fits * sizes['dev']
    test_forward_pairs = fits * sizes['test']
    work = {
        'fits': fits, 'train_presentations': train_presentations,
        'dev_forward_pairs': dev_forward_pairs, 'test_forward_pairs': test_forward_pairs,
        'prefix7_blocks': prefix7_blocks, 'round8_blocks': round8_blocks,
        'kat_blocks': kat_blocks,
    }
    counts = base.Counts(
        real_blocks=prefix7_blocks + round8_blocks + kat_blocks, null_words=0,
        optimizer_updates=fits * steps_per_fit(sizes['train']),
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
        'design': ('SPECK64/128 R8 ciphertext pair with training-time 128-bit S_7 auxiliary '
                   'supervision on 85,025-parameter WordResNet(2) and zero inference overhead; '
                   'two auxiliary weights per key sharing plaintext pairs, masks, labels and '
                   'TEST indices with Stage 2B'),
        'arms': list(ARMS), 'paired_contrasts': [list(pair) for pair in PAIRED],
        'aux_weights': dict(AUX_WEIGHTS),
        'source_round': SOURCE_ROUND, 'target_round': TARGET_ROUND, 'difference': DIFFERENCE,
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'chunk_rows': CHUNK_ROWS,
        'sampling': ('fixed SHAKE plaintext anchors, masks and labels per split; both arms '
                     'share the ordered rows, labels and auxiliary targets of one panel; '
                     'identical to Stage 2B'),
        'label': ('balanced hard labels; positive pairs differ by the fixed XOR difference, '
                  'negative masks exclude zero and the positive difference'),
        'arm_inputs': {
            arm: ('actual R8 ciphertext pair [C_8^0, C_8^1] through AuxStateWordResNet with '
                  f'training-only S_7 auxiliary weight {AUX_WEIGHTS[arm]:.1f}') for arm in ARMS
        },
        'key_archive': {'id': 'routed64-v1', 'bytes': 80, 'sha256': KEY_ARCHIVE_SHA256,
                        'archive_env': KEY_ARCHIVE_ENV, 'sha256_env': KEY_ARCHIVE_SHA_ENV,
                        'speck_byte_range': [48, 80], 'key_bytes': 16},
        'state_encoding': 'high-X/low-Y uint64; ROR8/ROL3; low-word-first key schedule',
        'pair': ('plaintext pair (P_0, P_1 = P_0 XOR mask), encrypted to S_7 via [0,7) and '
                 'then to C_8 via [7,8); model inputs are only [C_8^0, C_8^1]; S_7 is a '
                 'TRAIN auxiliary target and a TEST post-hoc aggregate only'),
        'classifier_input': 'FP32 [N,128], left block then right block in MSB0 order',
        'aux_target': ('FP32 [N,128] binary [S_7^0, S_7^1] in MSB0 order; TRAIN loss only; '
                       'never a model input and never exposed on DEV or in panel_audit'),
        'architecture': {
            'name': 'AuxStateWordResNet',
            'classifier': 'WordResNet(block_words=2)',
            'aux_head': 'Linear(1024,128,bias=True), training-only',
            'classifier_parameters': CLASSIFIER_PARAMETERS,
            'aux_head_parameters': AUX_HEAD_PARAMETERS,
            'parameters': PARAMETERS, 'input_bits': INPUT_BITS, 'aux_bits': AUX_BITS,
            'inference_export': ('WordResNet(2) only; aux_head dropped; exported classifier '
                                 'logits bit-for-bit equal to forward'),
        },
        'fits': len(SLOTS), 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared full TRAIN permutation across both arms of one key',
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'grad_clip': GRAD_CLIP,
        'loss': ('mean classification BCE with logits + aux_weight * mean S_7 auxiliary BCE '
                 'with logits; aux_weight per arm'),
        'dtype': 'FP32', 'amp': False, 'tf32': False, 'deterministic': True,
        'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'prediction': 'logits >= 0; ties predict 1',
        'selection': 'fixed final epoch strict restore',
        'retry_count': 0, 'dev_selections': 0,
        'test_admission': (f'global, after all {len(SLOTS)} weights pass strict restore '
                           'and DEV is validated'),
        'paired': {'metric': 'pair classification accuracy',
                   'contrasts': [list(pair) for pair in PAIRED],
                   'aggregate_schema': 2,
                   'joint_correctness': ('labels 0/1 x cells 00..11 in arms order; 1=correct'),
                   'family': CI_FAMILY, 'alpha': .05,
                   'method': 'simultaneous two-sided Hoeffding with Bonferroni correction'},
        'panel_audit': {'plaintext_sha256': 'per split', 'mask_sha256': 'per split',
                        'label_sha256': 'per split',
                        'aux_diagnostic': ('TEST only: total_blocks, exact_blocks, '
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
        'claim_scope': ('fixed reduced-round keys/panels/models only; describes training-time '
                        'S_7 auxiliary supervision utility on the same pairs; no full-cipher '
                        'or key-recovery inference'),
    }
