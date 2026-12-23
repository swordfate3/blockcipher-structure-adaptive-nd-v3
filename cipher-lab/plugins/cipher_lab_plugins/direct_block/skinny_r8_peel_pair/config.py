"""Frozen recipe, per-fit batch counts and admission ceilings. Stdlib only."""
from __future__ import annotations

from collections.abc import Mapping

from ..simeck_r3_predicted_pair import config as base

METHOD = 'direct-block-skinny-r8-peel-pair-v1'
RUN_ID = 'innovation2-skinny-r8-peel-pair-20261223'
SOURCE_PIN_ENV = 'SKINNY_R8_PEEL_PAIR_SOURCE_SHA256'
KEY_ARCHIVE_ENV = 'ROUTED64_KEY_ARCHIVE'
KEY_ARCHIVE_SHA_ENV = 'ROUTED64_KEY_ARCHIVE_SHA256'
KEY_ARCHIVE_SHA256 = '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'
MODEL_ARCHIVE_ENV = 'SKINNY_R8_INV_PREDICTOR_MODEL_ARCHIVE'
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
optimizer_options = base.optimizer_options

CIPHER = 'skinny'
SOURCE_ROUND, TARGET_ROUND = 8, 7
DIFFERENCE = 0x2000
KEY_IDS = base.KEY_IDS
ARMS = ('direct-r8', 'public-unmix-r8', 'peeled-pred-r7', 'oracle-true-r7')
SLOTS = tuple(f'{key}-{arm}' for key in KEY_IDS for arm in ARMS)
PAIRED = (('peeled-pred-r7', 'direct-r8'), ('peeled-pred-r7', 'public-unmix-r8'),
          ('peeled-pred-r7', 'oracle-true-r7'), ('public-unmix-r8', 'direct-r8'),
          ('oracle-true-r7', 'direct-r8'))
# Simultaneous interval family: four arm accuracies and five paired contrasts per key.
CI_FAMILY = len(KEY_IDS) * (len(ARMS) + len(PAIRED))
EPOCHS, BATCH_SIZE, CHUNK_ROWS = base.EPOCHS, base.BATCH_SIZE, base.CHUNK_ROWS
SPLIT_ROWS = {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
SPLIT_SEED, DOMAIN = 20261223, 'cipher-lab/skinny-r8-peel-pair/v1'
INIT_SEED, ORDER_SEED = base.INIT_SEED, base.ORDER_SEED
PARAMETERS, INPUT_BITS = base.PARAMETERS, base.INPUT_BITS
# Two full 32-round KAT paths, a 7-round prefix pair, an [7, 8) continuation pair and a
# direct R8 pair over four public points. Each actual block call is charged separately.
KAT_BLOCK_LIMIT = 18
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


def steps_per_fit(train_rows: int | None = None) -> int:
    """Optimizer updates of one fit; the default resolves the frozen TRAIN size at call time."""
    rows = SPLIT_ROWS['train'] if train_rows is None else train_rows
    return EPOCHS * ((rows + BATCH_SIZE - 1) // BATCH_SIZE)


def accounting(*, kat_blocks: int = KAT_BLOCK_LIMIT,
               split_rows: Mapping[str, int] | None = None) -> tuple[dict[str, int], base.Counts]:
    """Derive the work ledger and Meter expectation from the frozen split sizes."""
    sizes = SPLIT_ROWS if split_rows is None else split_rows
    total_pairs = len(KEY_IDS) * sum(sizes.values())
    prefix7_blocks = 2 * total_pairs
    round8_blocks = 2 * total_pairs
    predictor_rows = 2 * total_pairs
    fits = len(SLOTS)
    train_presentations = fits * EPOCHS * sizes['train']
    dev_forward_pairs = fits * sizes['dev']
    test_forward_pairs = fits * sizes['test']
    work = {
        'fits': fits, 'train_presentations': train_presentations,
        'dev_forward_pairs': dev_forward_pairs, 'test_forward_pairs': test_forward_pairs,
        'prefix7_blocks': prefix7_blocks, 'round8_blocks': round8_blocks,
        'predictor_rows': predictor_rows, 'kat_blocks': kat_blocks,
    }
    counts = base.Counts(
        real_blocks=prefix7_blocks + round8_blocks + kat_blocks,
        null_words=0, optimizer_updates=fits * steps_per_fit(sizes['train']),
        forward_rows=train_presentations + dev_forward_pairs + test_forward_pairs + predictor_rows,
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
        'design': ('SKINNY-64/64 R8 ciphertext pair, four arms per key sharing plaintext pairs, '
                   'masks, labels and TEST indices'),
        'arms': list(ARMS), 'paired_contrasts': [list(pair) for pair in PAIRED],
        'source_round': SOURCE_ROUND, 'target_round': TARGET_ROUND, 'difference': DIFFERENCE,
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'chunk_rows': CHUNK_ROWS,
        'sampling': ('fixed SHAKE plaintext anchors, masks and labels per split; all four arms '
                     'share the ordered rows and labels of one panel'),
        'label': ('balanced hard labels; positive pairs differ by the fixed XOR difference, '
                  'negative masks exclude zero and the positive difference'),
        'arm_inputs': {
            'direct-r8': 'actual R8 ciphertext pair [C_8^0, C_8^1]',
            'public-unmix-r8': ('keyless exact inverse of round 8 on the two unkeyed nibble '
                                'rows: the low 32 bits of S_7 are recovered exactly, the top '
                                '32 bits stay in the un-inverted keyed domain'),
            'peeled-pred-r7': ('frozen CPU inverse predictor G_psi: C_8 -> S_hat_7 applied '
                               'independently to each half; no keyed suffix call'),
            'oracle-true-r7': 'actual R7 state pair [S_7^0, S_7^1]',
        },
        'public_unmix': {'round_index': 7, 'round_constant': 59, 'add_constants': [11, 3, 2],
                         'inv_mix_columns': 'a=m1, c=m1^m3, b=m2^c, d=m0^m3',
                         'inv_shift_rows': [0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14],
                         'inv_sbox_rows': [2, 3], 'keyless': True, 'cipher_blocks': 0,
                         'low_word_exact': True},
        'key_archive': {'id': 'routed64-v1', 'bytes': 80, 'sha256': KEY_ARCHIVE_SHA256,
                        'archive_env': KEY_ARCHIVE_ENV, 'sha256_env': KEY_ARCHIVE_SHA_ENV,
                        'skinny_byte_range': [32, 48], 'key_bytes': 8},
        'predictor': {'run_id': PREDICTOR_RUN_ID, 'source_sha256': PREDICTOR_SOURCE_SHA256,
                      'archive_env': MODEL_ARCHIVE_ENV,
                      'slots': [PREDICTOR_SLOTS[key] for key in KEY_IDS],
                      'archive_bytes': PREDICTOR_BYTES,
                      'archive_sha256': dict(PREDICTOR_SHA256),
                      'descriptor': ('direct-block-skinny-r8-inv-pred-v1/'
                                     'checkpoint-v1/<descriptor SHA256>'),
                      'architecture': {'lstm_layers': 2, 'lstm_width': 300, 'dropout': 0,
                                       'input_tokens': 4, 'token_bits': 16,
                                       'parameters': 1_180_864,
                                       'readout': 'head(output[:, :, :])'},
                      'device': 'cpu', 'weights_only': True, 'frozen': True,
                      'input_bits': 64, 'threshold': 'raw logit >= 0',
                      'packing': 'MSB0 64-bit words',
                      'application': 'independent per half; never sees labels or the other half'},
        'state_encoding': ('row-major MS-nibble-first 4x4 nibble state; two low-first uint32 '
                           'key words unpacked as unpack(">2I", key)[::-1]'),
        'pair': ('plaintext pair (P_0, P_1 = P_0 XOR mask), encrypted to S_7 via [0,7) '
                 'and C_8 via [7,8); classifier reads both halves'),
        'classifier_input': 'FP32 [N,128], left block then right block in MSB0 order',
        'architecture': 'WordResNet(2)', 'parameters': PARAMETERS, 'input_bits': INPUT_BITS,
        'fits': len(SLOTS), 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared full TRAIN permutation across all arms of one key',
        'optimizer': {'name': 'RMSprop', **optimizer_options()}, 'grad_clip': None,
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
                   'joint_correctness': ('labels 0/1 x cells 0000..1111 in arms order; '
                                         '1=correct'),
                   'family': CI_FAMILY, 'alpha': .05,
                   'method': 'simultaneous two-sided Hoeffding with Bonferroni correction'},
        'panel_audit': {'plaintext_sha256': 'per split', 'mask_sha256': 'per split',
                        'label_sha256': 'per split',
                        'unmix_low_word_exact_blocks': 'per split, expected 2*rows',
                        'peel_exact_blocks': ('per split: total_blocks, exact_blocks, '
                                              'half0_exact, half1_exact, both_exact_pairs'),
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
        'claim_scope': ('fixed reduced-round keys/panels/models only; describes R7 peel '
                        'utility on the same pairs; no full-cipher or key-recovery inference'),
    }
