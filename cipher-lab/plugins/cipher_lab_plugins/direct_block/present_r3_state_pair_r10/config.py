"""Frozen R10 endpoint recipe over the completed R7 state-pair geometry."""
from __future__ import annotations

from ..present_r3_state_pair_r7 import config as r7

METHOD = 'direct-block-present80-r3-state-pair-r10-v1'
RUN_ID = 'innovation2-present-r3-state-pair-r10-20261209'
SOURCE_PIN_ENV = 'PRESENT_R3_STATE_PAIR_R10_SOURCE_SHA256'
ROUNDS = 10

DOMAIN, SPLIT_SEED, DIFFERENCE = r7.DOMAIN, r7.SPLIT_SEED, r7.DIFFERENCE
SLOTS, SPLIT_ROWS = r7.SLOTS, r7.SPLIT_ROWS
WIDTH, INPUT_BITS = r7.WIDTH, r7.INPUT_BITS
EPOCHS, BATCH_SIZE = r7.EPOCHS, r7.BATCH_SIZE
INIT_SEED, ORDER_SEED = r7.INIT_SEED, r7.ORDER_SEED
KAT_BLOCKS = r7.KAT_BLOCKS
PARAMETERS, CHECKPOINT_BYTES = r7.PARAMETERS, r7.CHECKPOINT_BYTES
WALL_SECONDS, CPU_SECONDS = r7.WALL_SECONDS, r7.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = r7.RSS_BYTES, r7.OUTPUT_BYTES
KEY_ID, KEY_BATCH_ID, KEY_BATCH_SHA256 = r7.KEY_ID, r7.KEY_BATCH_ID, r7.KEY_BATCH_SHA256
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = r7.GPU_DEVICE, r7.GPU_UUID, r7.GPU_FREE_BYTES
GPU_PHYSICAL_INDEX = r7.GPU_PHYSICAL_INDEX
CUBLAS_WORKSPACE_CONFIG = r7.CUBLAS_WORKSPACE_CONFIG
PREDICTOR_SOURCE_ENV = r7.PREDICTOR_SOURCE_ENV
predictor_source = r7.predictor_source
source_binding = r7.source_binding
optimizer_options = r7.optimizer_options

# The block count is independent of the endpoint. The shared lifecycle still
# calls its continuation ledger entry `resumed_r7_blocks`.
CAPS = r7.CAPS
count_caps = r7.count_caps
steps_per_fit = r7.steps_per_fit
work_caps = r7.work_caps


def recipe() -> dict[str, object]:
    return {
        **r7.recipe(),
        'method': METHOD, 'run_id': RUN_ID, 'rounds': ROUNDS, 'source_pin_env': SOURCE_PIN_ENV,
        'state_pairing': ('both TRAIN arms use aligned plaintext anchors, masks and labels; '
                          'pairs and XOR differences are defined on K4-whitened R3 states. '
                          'The seven-round suffix consumes those states and returns '
                          'K11-whitened R10 ciphertexts'),
        'classifier_input': 'FP32 [N,1,2,64], left then right complete C10 bits in MSB0 order',
        'r7_reference': {
            'run_id': r7.RUN_ID,
            'run_sha256': '388a9b2150036b45e37b2a3e650e51b8992070b7db9afa5b8563bfc06c778b09',
            'test_state_pair_sha256': (
                '71caac2f6b8f24cda7b39d9c190e63a3007e0e3f92d75f65e0ce5b66775649a5'),
            'arms': {
                'true': {
                    'accuracy': 0.9929656982421875, 'bce': 0.0322297589219578, 'correct': 65075,
                    'fn': 202, 'fp': 259, 'negative_recall': 0.992095947265625,
                    'positive_recall': 0.99383544921875, 'rows': 65536, 'tn': 32509, 'tp': 32566,
                },
                'predicted': {
                    'accuracy': 0.992950439453125, 'bce': 0.031533523112124755, 'correct': 65074,
                    'fn': 174, 'fp': 288, 'negative_recall': 0.9912109375,
                    'positive_recall': 0.99468994140625, 'rows': 65536, 'tn': 32480, 'tp': 32594,
                },
            },
        },
    }
