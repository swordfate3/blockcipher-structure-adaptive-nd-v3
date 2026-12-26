"""Fixed six-slot PRESENT-80 R8 peel recipe; stdlib imports only."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

from ...innovation1.prefix_bridge.config import Counts
from ..routed64_frontier import config as frontier
from ..simeck_r3_filtered_arm import config as hardware

METHOD = 'direct-block-present-r8-inv-pred-v1'
RUN_ID = 'innovation2-present-r8-inv-pred-20261226'
SOURCE_PIN_ENV = 'PRESENT_R8_INV_PRED_SOURCE_SHA256'
CIPHER, CIPHER_VARIANT = 'present', 'PRESENT-80'
SOURCE_ROUND = 8
TARGET_ROUNDS = (7, 6, 5)
KEYS = (1, 2)
CELLS: dict[str, tuple[str, int, int]] = {
    f'present-r{SOURCE_ROUND}-to-r{target}-k{key:02d}': (CIPHER, target, key)
    for target in TARGET_ROUNDS for key in KEYS
}
SLOTS = tuple(CELLS)
KEY_ARCHIVE_ID = 'routed64-v1'
KEY_ARCHIVE_BYTES = 80
KEY_ARCHIVE_SHA256 = '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'
TRAIN_ROWS, TEST_ROWS = 524288, 65536
EPOCHS, BATCH_SIZE, WIDTH = 100, 256, 64
INIT_SEED, ORDER_SEED, SPLIT_SEED = 73, 20261201, 20261226
TRAIN_DOMAIN = 'cipher-lab/present-r8-inv-pred/train/v1'
TEST_DOMAIN = 'cipher-lab/present-r8-inv-pred/test/v1'
TRAIN_PLAINTEXT_SHA256 = (
    '12a9d27e0a27e4373f7609412aaed71d06b4969878c5b20c76a8b2e1038e217b'
)
TEST_PLAINTEXT_SHA256 = (
    'f091b64383be9bf8e1d173787a7c74a7bd14f01d674ca4aecfd282191c85e4d5'
)
# Four official Bogdanov et al. CHES 2007 PRESENT-80 31-round vectors on both
# scalar and prefix paths (8 blocks); three public points cross-checked across
# rounds 5..8 once in prefix (3 blocks) and four scalar calls (12 blocks).
KAT_BLOCKS = 23
PARAMETERS = 3_998_464
MODEL_IDENTITY = 'present80-r8-inv-routed-lstm-w300-l6-res-v1'
ENCODING = ('MSB0 ciphertext C_8 bits; fixed inverse-P gather '
            'g[dest]=16*dest mod 63 (dest 0..62, 63 fixed), then 16 tokens of '
            '4 bits (token t = aligned bits 4t..4t+3); target=MSB0 S_target bits')
CI_FAMILY_SIZE, CI_ALPHA = 12, 0.05
USABLE_BLOCK_ACCURACY = 0.98
WALL_SECONDS = CPU_SECONDS = 43200
RSS_BYTES, OUTPUT_BYTES = 8 * 2**30, 2 * 2**30
CHECKPOINT_BYTES = 64 * 2**20
# Physical GPU0 is the simeck_r3_filtered_arm card; routed64_frontier pins GPU1.
GPU_DEVICE, GPU_PHYSICAL_INDEX = hardware.GPU_DEVICE, hardware.GPU_PHYSICAL_INDEX
GPU_UUID = hardware.GPU_UUID
GPU_NAME = 'NVIDIA RTX A6000'
GPU_FREE_BYTES = 24000 * 2**20
CUBLAS_WORKSPACE_CONFIG = hardware.CUBLAS_WORKSPACE_CONFIG


class RMSpropOptions(TypedDict):
    lr: float
    alpha: float
    eps: float
    momentum: float
    centered: bool
    weight_decay: float


def optimizer_options() -> RMSpropOptions:
    return {'lr': 0.001, 'alpha': 0.9, 'eps': 1e-7, 'momentum': 0.0, 'centered': False,
            'weight_decay': 0.0}


def steps_per_epoch() -> int:
    return (TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE


def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
           test_panels: int = 0, predictions: int = 0) -> Counts:
    """Each panel row calls one prefix request that emits both S_target and C_8."""
    return Counts(
        real_blocks=kat * KAT_BLOCKS
        + train_panels * TRAIN_ROWS + test_panels * TEST_ROWS,
        null_words=0, optimizer_updates=fits * EPOCHS * steps_per_epoch(),
        forward_rows=fits * EPOCHS * TRAIN_ROWS + predictions * TEST_ROWS,
    )


CAPS = counts(len(SLOTS), kat=True, train_panels=len(SLOTS), test_panels=len(SLOTS),
              predictions=len(SLOTS))


def work_summary(actual: Mapping[str, object], arms: Mapping[str, object], *,
                 test_forwards: Mapping[str, int]) -> dict[str, object]:
    return frontier.work_summary(actual, arms, test_forwards=test_forwards)


def recipe() -> dict[str, object]:
    """Return detached public constants, never an archive location or runtime pin."""
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'ciphers': {CIPHER: CIPHER_VARIANT},
        'source_round': SOURCE_ROUND, 'target_rounds': list(TARGET_ROUNDS),
        'peel_depths': [SOURCE_ROUND - target for target in TARGET_ROUNDS],
        'bits': WIDTH,
        'arms': {slot: {'cipher': cipher, 'source_round': SOURCE_ROUND,
                        'target_round': target, 'peel_rounds': SOURCE_ROUND - target,
                        'key': key, 'init_seed': INIT_SEED, 'parameters': PARAMETERS}
                 for slot, (cipher, target, key) in CELLS.items()},
        'key_archive': {'id': KEY_ARCHIVE_ID, 'bytes': KEY_ARCHIVE_BYTES,
                        'sha256': KEY_ARCHIVE_SHA256},
        'key_policy': ('reuse bytes [0, 10) and [16, 26) of the original 80-byte '
                       'routed64-v1 archive as two disjoint synthetic PRESENT-80 keys '
                       'in place; never read, require or prepare any 64-byte archive; '
                       'no overwrite, deletion, copying, rekey or raw-key metadata'),
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'train_rows_shared': True, 'test_rows_shared': True,
        'panel': {'encoding': 'SHAKE_LE64', 'seed': SPLIT_SEED, 'train_domain': TRAIN_DOMAIN,
                  'test_domain': TEST_DOMAIN, 'disjoint': True,
                  'train_plaintext_sha256': TRAIN_PLAINTEXT_SHA256,
                  'test_plaintext_sha256': TEST_PLAINTEXT_SHA256},
        'model_input': ('MSB0 ciphertext C_8 bits; fixed inverse-P gather then '
                        '16 four-bit tokens'),
        'label': ('same-key absolute state S_target after the slot target round '
                  '(MSB0 64-bit), emitted with C_8 by one prefix call; '
                  'one use per slot/split'),
        'label_blocks_per_row': 1, 'encoding': ENCODING, 'model_identity': MODEL_IDENTITY,
        'architecture': {'lstm_blocks': 3, 'lstm_layers': 2, 'lstm_width': 300, 'dropout': 0,
                         'input_tokens': 16, 'token_bits': 4,
                         'routes': 'two fixed public inverse-P MSB0 gather bridges',
                         'readout': 'head(hidden[-1] + final_inputs[:, -1, :])'},
        'initialization': 'independent cold start per slot',
        'order_seed': ORDER_SEED, 'order': 'SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'tail_batch_rows': TRAIN_ROWS % BATCH_SIZE,
        'loss': 'mean BCE with logits over all 64 state bits', 'dtype': 'FP32',
        'amp': False, 'tf32': False, 'grad_clip': None,
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'deterministic': True, 'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'selection': 'final epoch only, no DEV', 'dev_selections': 0,
        'test_admission': 'per-slot strict e100 checkpoint readback and CPU restore',
        'prediction': 'logits >= 0; ties predict 1',
        'constant': 'TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'primary_metric': 'per-key bit accuracy with per-plaintext Hoeffding intervals',
        'ci_family': CI_FAMILY_SIZE, 'ci_alpha': CI_ALPHA,
        'usable_block_accuracy': USABLE_BLOCK_ACCURACY,
        'k_usable_rule': ('for each peel depth k in 1..3 both keys TEST whole-block '
                          'point accuracy >= 0.98; k_usable is the highest passing depth '
                          'or 0'),
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS),
        'updates_per_fit': EPOCHS * steps_per_epoch(),
        'train_presentations_per_fit': EPOCHS * TRAIN_ROWS,
        'train_presentations_cap': len(SLOTS) * EPOCHS * TRAIN_ROWS,
        'test_forward_rows_cap': len(SLOTS) * TEST_ROWS,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS, 'rss_bytes': RSS_BYTES,
        'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES, 'retry_count': 0,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES,
    }
