"""Fixed evaluation recipe. Importable without scientific dependencies."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from . import config as routed

CHECKPOINT_BYTES, INIT_SEED = routed.CHECKPOINT_BYTES, routed.INIT_SEED
CPU_SECONDS, RSS_BYTES, OUTPUT_BYTES = routed.CPU_SECONDS, routed.RSS_BYTES, routed.OUTPUT_BYTES
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = routed.GPU_DEVICE, routed.GPU_UUID, routed.GPU_FREE_BYTES

METHOD = 'direct-block-routed-lstm-cross-key-v1'
RUN_ID = KEY_BATCH_ID = 'innovation2-present80-r3-cross-key-20261201'
CHECKPOINT_IDENTITY = 'direct-block-routed-lstm-v1/present-routed'
CHECKPOINT_SHA256 = '01be41813d99cc3932315edd8dd8be8520ff0f0f8c3f35ad8527a4316acb363f'
CHECKPOINT_SIZE = 16_001_749
ORIGINAL_RUN_SHA256 = '61148cbb9ab1c53e1ca999120188ff938aac935016e5cce2f2860d9ec3dc59ba'
ORIGINAL_COMMIT = '0d5c951069597d69f27869924d06c480ab529a2b'
EXPECTED_KEY_BATCH_SHA256 = 'a37bf7ad88a0d34bbf27609724a65bcf846ea61eac24ab920c8034f6f4fc49bc'
ROWS, KEY_COUNT, WIDTH, ROUNDS = 65_536, 64, 64, 3
KAT_BLOCKS, BATCH_SIZE, WALL_SECONDS = 16, 250, 900


def counts(keys: int = 0, *, kat: bool = False, predicted: bool = False) -> Counts:
    return Counts(real_blocks=KAT_BLOCKS * kat + ROWS * keys, null_words=0,
                  optimizer_updates=0, forward_rows=ROWS * predicted)


CAPS = counts(KEY_COUNT, kat=True, predicted=True)


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'key_batch_id': KEY_BATCH_ID,
        'cipher': 'PRESENT-80', 'rounds': ROUNDS, 'bits': WIDTH, 'key_bits': 80,
        'model_input': 'MSB0 plaintext bits only',
        'label': 'absolute ciphertext with final whitening, MSB0',
        'sampling': 'one fresh uniform without-replacement plaintext panel shared across keys',
        'key_policy': 'fixed batch of distinct synthetic keys, label-side only',
        'rows': ROWS, 'key_count': KEY_COUNT, 'batch_size': BATCH_SIZE,
        'keep_tail_batch': True, 'init_seed': INIT_SEED,
        'prediction': 'logits >= 0; ties predict 1', 'dtype': 'FP32', 'amp': False, 'tf32': False,
        'checkpoint_identity': CHECKPOINT_IDENTITY, 'checkpoint_sha256': CHECKPOINT_SHA256,
        'checkpoint_size': CHECKPOINT_SIZE, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'original_run_sha256': ORIGINAL_RUN_SHA256, 'original_commit': ORIGINAL_COMMIT,
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS),
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES, 'retry_count': 0,
    }
