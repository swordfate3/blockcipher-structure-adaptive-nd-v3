"""Frozen recipe, per-fit batch counts and admission ceilings. Stdlib only."""
from __future__ import annotations

from collections.abc import Mapping

from ..simeck_r3_predicted_pair import config as base

METHOD = 'direct-block-present-r8-peel-pair-v1'
RUN_ID = 'innovation2-present-r8-peel-pair-20261227'
SOURCE_PIN_ENV = 'PRESENT_R8_PEEL_PAIR_SOURCE_SHA256'
KEY_ARCHIVE_ENV = 'ROUTED64_KEY_ARCHIVE'
KEY_ARCHIVE_SHA_ENV = 'ROUTED64_KEY_ARCHIVE_SHA256'
KEY_ARCHIVE_SHA256 = '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'
MODEL_ARCHIVE_ENV = 'PRESENT_R8_INV_PREDICTOR_MODEL_ARCHIVE'
PREDICTOR_RUN_ID = 'innovation2-present-r8-inv-pred-20261226'
PREDICTOR_SOURCE_SHA256 = '614a5707e13ae0dc64cf8be4414726eb080498eb768e1b4bb9a8901aace1962e'
PREDICTOR_BYTES = 16_001_813
PREDICTOR_PARAMETERS = 3_998_464
PEEL_ARMS = ('peeled-inv-1r', 'peeled-inv-2r', 'peeled-inv-3r')
PEEL_TARGET_ROUND = {'peeled-inv-1r': 7, 'peeled-inv-2r': 6, 'peeled-inv-3r': 5}
PREDICTOR_SLOTS: dict[str, dict[str, str]] = {
    'k01': {
        'peeled-inv-1r': 'present-r8-to-r7-k01',
        'peeled-inv-2r': 'present-r8-to-r6-k01',
        'peeled-inv-3r': 'present-r8-to-r5-k01',
    },
    'k02': {
        'peeled-inv-1r': 'present-r8-to-r7-k02',
        'peeled-inv-2r': 'present-r8-to-r6-k02',
        'peeled-inv-3r': 'present-r8-to-r5-k02',
    },
}
PREDICTOR_SHA256: dict[str, dict[str, str]] = {
    'k01': {
        'peeled-inv-1r': '698ca43158e10a3a05825d5e963185647ae31b92dc2f3f60ce5026ee1f468e90',
        'peeled-inv-2r': '6cec31d2d3661519a250cd4546e077cc129fc5d70f63c9be9cd8df7932c35850',
        'peeled-inv-3r': 'ac956b17e749c8ca311cb56d63287684141c027aa7a810162942ce4757be842c',
    },
    'k02': {
        'peeled-inv-1r': 'c9aaa444ac56544b5cf4fcfd47059ad8ae8804ab657adb83d3dbff2d233cdfbf',
        'peeled-inv-2r': '873b693ef73790118db2fb9ca9c4c52f4032c9f0d30951da0cb7de74f91eef7d',
        'peeled-inv-3r': '53fd40387c9afe42ec0f648685dace891aaa38af8d8d3b221dc32087d6664899',
    },
}
optimizer_options = base.optimizer_options

CIPHER = 'present'
SOURCE_ROUND = 8
TARGET_ROUNDS = (7, 6, 5)
ORACLE_ROUND = 5
DIFFERENCE = 0x0000_0000_00D0_0000
KEY_IDS = base.KEY_IDS
ARMS = (
    'direct-r8',
    'public-unmix-r8',
    'peeled-inv-1r',
    'peeled-inv-2r',
    'peeled-inv-3r',
    'oracle-true-r5',
)
SLOTS = tuple(f'{key}-{arm}' for key in KEY_IDS for arm in ARMS)
PAIRED = (
    ('peeled-inv-1r', 'direct-r8'),
    ('peeled-inv-2r', 'direct-r8'),
    ('peeled-inv-3r', 'direct-r8'),
    ('peeled-inv-3r', 'public-unmix-r8'),
    ('peeled-inv-3r', 'oracle-true-r5'),
    ('peeled-inv-3r', 'peeled-inv-1r'),
    ('public-unmix-r8', 'direct-r8'),
)
# Simultaneous interval family: six arm accuracies and seven paired contrasts per key.
CI_FAMILY = len(KEY_IDS) * (len(ARMS) + len(PAIRED))
EPOCHS, BATCH_SIZE, CHUNK_ROWS = base.EPOCHS, base.BATCH_SIZE, base.CHUNK_ROWS
PREDICTOR_BATCH_SIZE = 4096
SPLIT_ROWS = {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
SPLIT_SEED, DOMAIN = 20261227, 'cipher-lab/present-r8-peel-pair/v1'
INIT_SEED, ORDER_SEED = base.INIT_SEED, base.ORDER_SEED
PARAMETERS, INPUT_BITS = base.PARAMETERS, base.INPUT_BITS
# Four official CHES 2007 31-round KAT vectors via present.encrypt_many and
# present_prefix.encrypt_prefixes (8 blocks), plus three public points cross-checked
# across rounds (5, 6, 7, 8) (3 + 12 = 15 blocks): 23 real blocks total.
KAT_BLOCK_LIMIT = 23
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
    prefix_blocks = 2 * total_pairs
    predictor_rows = 2 * len(PEEL_ARMS) * total_pairs
    fits = len(SLOTS)
    train_presentations = fits * EPOCHS * sizes['train']
    dev_forward_pairs = fits * sizes['dev']
    test_forward_pairs = fits * sizes['test']
    work = {
        'fits': fits,
        'train_presentations': train_presentations,
        'dev_forward_pairs': dev_forward_pairs,
        'test_forward_pairs': test_forward_pairs,
        'prefix_blocks': prefix_blocks,
        'predictor_rows': predictor_rows,
        'kat_blocks': kat_blocks,
    }
    counts = base.Counts(
        real_blocks=prefix_blocks + kat_blocks,
        null_words=0,
        optimizer_updates=fits * steps_per_fit(sizes['train']),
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
        'method': METHOD,
        'run_id': RUN_ID,
        'source_pin_env': SOURCE_PIN_ENV,
        'cipher': CIPHER,
        'slots': list(SLOTS),
        'key_ids': list(KEY_IDS),
        'design': ('PRESENT-80 R8 whitened ciphertext pair, six arms per key sharing plaintext '
                   'pairs, masks, labels and TEST indices'),
        'arms': list(ARMS),
        'peel_arms': list(PEEL_ARMS),
        'peel_target_rounds': dict(PEEL_TARGET_ROUND),
        'paired_contrasts': [list(pair) for pair in PAIRED],
        'source_round': SOURCE_ROUND,
        'target_rounds': list(TARGET_ROUNDS),
        'oracle_round': ORACLE_ROUND,
        'difference': DIFFERENCE,
        'split_rows': dict(SPLIT_ROWS),
        'split_seed': SPLIT_SEED,
        'domain': DOMAIN,
        'chunk_rows': CHUNK_ROWS,
        'predictor_batch_size': PREDICTOR_BATCH_SIZE,
        'sampling': ('fixed SHAKE plaintext anchors, masks and labels per split; all six arms '
                     'share the ordered rows and labels of one panel'),
        'label': ('balanced hard labels; positive pairs differ by the fixed XOR difference, '
                  'negative masks exclude zero and the positive difference'),
        'arm_inputs': {
            'direct-r8': 'actual whitened R8 ciphertext pair [C_8^0, C_8^1]',
            'public-unmix-r8': ('keyless exact inverse P-layer applied independently to each half '
                                'of C_8; K_9 post-whitening blocks keyless inverse S-box'),
            'peeled-inv-1r': ('frozen GPU FP32 inverse predictor C_8 -> S_hat_7 applied '
                              'independently to each half'),
            'peeled-inv-2r': ('frozen GPU FP32 inverse predictor C_8 -> S_hat_6 applied '
                              'independently to each half'),
            'peeled-inv-3r': ('frozen GPU FP32 inverse predictor C_8 -> S_hat_5 applied '
                              'independently to each half'),
            'oracle-true-r5': 'actual whitened R5 state pair [S_5^0, S_5^1]',
        },
        'public_unmix': {
            'inv_p_layer': 'LSB0 bit j -> 4*j mod 63 (bit 63 fixed); MSB0 gather 16*d mod 63',
            'keyless': True,
            'cipher_blocks': 0,
            'sbox_inverted': False,
        },
        'key_archive': {
            'id': 'routed64-v1',
            'bytes': 80,
            'sha256': KEY_ARCHIVE_SHA256,
            'archive_env': KEY_ARCHIVE_ENV,
            'sha256_env': KEY_ARCHIVE_SHA_ENV,
            'present_byte_slices': [[0, 10], [16, 26]],
            'key_bytes': 10,
        },
        'predictor': {
            'run_id': PREDICTOR_RUN_ID,
            'source_sha256': PREDICTOR_SOURCE_SHA256,
            'archive_env': MODEL_ARCHIVE_ENV,
            'slots': {k: dict(v) for k, v in PREDICTOR_SLOTS.items()},
            'archive_bytes': PREDICTOR_BYTES,
            'archive_sha256': {k: dict(v) for k, v in PREDICTOR_SHA256.items()},
            'descriptor': ('direct-block-present-r8-inv-pred-v1/'
                           'checkpoint-v1/<descriptor SHA256>'),
            'architecture': {
                'lstm_blocks': 3,
                'lstm_layers': 2,
                'lstm_width': 300,
                'dropout': 0,
                'input_tokens': 16,
                'token_bits': 4,
                'parameters': PREDICTOR_PARAMETERS,
                'readout': 'head(hidden[-1] + final_inputs[:, -1, :])',
            },
            'device': GPU_DEVICE,
            'weights_only': True,
            'frozen': True,
            'input_bits': 64,
            'threshold': 'raw logit >= 0',
            'packing': 'MSB0 64-bit words',
            'application': 'independent per half; never sees labels or the other half',
        },
        'state_encoding': ('MSB0 64-bit whitened PRESENT-80 states; 80-bit key unpacked as '
                           'low-first (uint32, uint32, uint16)'),
        'pair': ('plaintext pair (P_0, P_1 = P_0 XOR mask), encrypted once via '
                 'encrypt_prefixes(..., (5, 6, 7, 8)); classifier reads both halves'),
        'classifier_input': 'FP32 [N,128], left block then right block in MSB0 order',
        'architecture': 'WordResNet(2)',
        'parameters': PARAMETERS,
        'input_bits': INPUT_BITS,
        'fits': len(SLOTS),
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'init_seed': INIT_SEED,
        'order_seed': ORDER_SEED,
        'order': 'shared full TRAIN permutation across all arms of one key',
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'grad_clip': None,
        'loss': 'mean BCE with logits',
        'dtype': 'FP32',
        'amp': False,
        'tf32': False,
        'deterministic': True,
        'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'prediction': 'logits >= 0; ties predict 1',
        'selection': 'final epoch only, no DEV selection',
        'dev_selections': 0,
        'test_admission': ('global gate: all 12 final checkpoints read back, SHA-verified and '
                           'DEV-scored before any TEST panel'),
        'ci_method': 'Hoeffding-Bonferroni simultaneous two-sided 95% intervals',
        'ci_family': CI_FAMILY,
        'ci_alpha': 0.05,
        'kat_real_blocks': KAT_BLOCK_LIMIT,
        'work_caps': work_caps(),
        'count_caps': dict(CAPS),
        'wall_seconds': WALL_SECONDS,
        'cpu_seconds': CPU_SECONDS,
        'key_wall_seconds': KEY_WALL_SECONDS,
        'key_cpu_seconds': KEY_CPU_SECONDS,
        'rss_bytes': RSS_BYTES,
        'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES,
        'retry_count': 0,
        'gpu_device': GPU_DEVICE,
        'gpu_uuid': GPU_UUID,
        'gpu_name': GPU_NAME,
        'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES,
        'gpu_utilization_max_percent': GPU_UTILIZATION_MAX_PERCENT,
    }
