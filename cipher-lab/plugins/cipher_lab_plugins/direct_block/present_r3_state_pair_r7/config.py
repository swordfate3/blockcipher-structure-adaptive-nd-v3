"""Frozen stdlib recipe and budgets for the R3 state-pair benchmark."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ...innovation1.present_card_fresh import config as card
from ..cube_compare.config import GPU_PHYSICAL_INDEX as GPU_PHYSICAL_INDEX
from ..present_r3_r7_screen import config as screen
from ..present_r3_r7_screen_sharedm_1m import config as shared

METHOD = 'direct-block-present80-r3-state-pair-r7-v1'
RUN_ID = 'innovation2-present-r3-state-pair-r7-20261209'
SOURCE_PIN_ENV = 'PRESENT_R3_STATE_PAIR_R7_SOURCE_SHA256'

DOMAIN = 'cipher-lab/present80/r3-state-pair-r7/v1'
SPLIT_SEED = 20261209
DIFFERENCE = 0xD00000
SLOTS: tuple[str, ...] = ('true', 'predicted')
SPLIT_ROWS = {'train': 500_000, 'dev': 8192, 'test': 65_536}
WIDTH, INPUT_BITS = shared.WIDTH, shared.INPUT_BITS
EPOCHS, BATCH_SIZE = shared.EPOCHS, shared.BATCH_SIZE
INIT_SEED, ORDER_SEED = shared.INIT_SEED, shared.ORDER_SEED
KAT_BLOCKS = shared.KAT_BLOCKS
PARAMETERS, CHECKPOINT_BYTES = shared.PARAMETERS, shared.CHECKPOINT_BYTES
WALL_SECONDS, CPU_SECONDS = shared.WALL_SECONDS, shared.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = shared.RSS_BYTES, shared.OUTPUT_BYTES
optimizer_options = shared.optimizer_options

KEY_ID = screen.KEY_ID
KEY_BATCH_ID, KEY_BATCH_SHA256 = screen.KEY_BATCH_ID, screen.KEY_BATCH_SHA256
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = screen.GPU_DEVICE, screen.GPU_UUID, screen.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = screen.CUBLAS_WORKSPACE_CONFIG
PREDICTOR_SOURCE_ENV = screen.PREDICTOR_SOURCE_ENV
predictor_source = screen.predictor_source
source_binding = screen.source_binding


def steps_per_fit() -> int:
    return EPOCHS * ((SPLIT_ROWS['train'] + BATCH_SIZE - 1) // BATCH_SIZE)


def work_caps() -> dict[str, int]:
    train = SPLIT_ROWS['train']
    held_out = SPLIT_ROWS['dev'] + SPLIT_ROWS['test']
    return {
        'fits': len(SLOTS),
        'train_presentations': EPOCHS * len(SLOTS) * train,
        'dev_forward_pairs': len(SLOTS) * SPLIT_ROWS['dev'],
        'test_forward_pairs': len(SLOTS) * SPLIT_ROWS['test'],
        'frozen_predictor_endpoints': train,
        'reference_r3_blocks': train + held_out,
        'direct_r7_blocks': 0,
        'resumed_r7_blocks': 2 * (len(SLOTS) * train + held_out),
        'kat_blocks': KAT_BLOCKS,
    }


def count_caps() -> Counts:
    work = work_caps()
    return Counts(
        real_blocks=sum(work[unit] for unit in (
            'kat_blocks', 'reference_r3_blocks', 'direct_r7_blocks', 'resumed_r7_blocks')),
        null_words=0,
        optimizer_updates=work['fits'] * steps_per_fit(),
        forward_rows=sum(work[unit] for unit in (
            'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
            'frozen_predictor_endpoints')),
    )


CAPS = count_caps()


def recipe() -> dict[str, object]:
    layout = card.recipe()
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'model_order': list(SLOTS), 'cipher': 'PRESENT-80', 'rounds': 7, 'anchor_rounds': 3,
        'key_id': KEY_ID, 'key_batch_id': KEY_BATCH_ID, 'key_batch_sha256': KEY_BATCH_SHA256,
        'key_policy': 'retained synthetic K01, label-side only',
        'scope': ('exploratory classification conditional on one fixed synthetic key, '
                  'aligned state-pair panels and fitted models'),
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'difference': DIFFERENCE,
        'sampling': ('public SHAKE domains with reserved plaintext history and '
                     'state endpoints isolated across splits'),
        'label': ('balanced hard labels; positive uses the fixed R3 state XOR difference, '
                  'negative uses a mask distinct from zero and the positive difference'),
        'features': {
            'true': 'TRAIN pairs from the true R3 anchor and its masked partner',
            'predicted': 'TRAIN pairs from the predicted R3 anchor and its masked partner',
            'dev_test': 'shared pairs from true R3 anchors and their masked partners',
        },
        'state_pairing': ('both TRAIN arms use aligned plaintext anchors, masks and labels; '
                          'pairs and XOR differences are defined on K4-whitened R3 states. '
                          'The four-round suffix consumes those states and returns '
                          'K8-whitened R7 ciphertexts'),
        'width': WIDTH, 'input_bits': INPUT_BITS,
        'classifier_input': 'FP32 [N,1,2,64], left then right complete C7 bits in MSB0 order',
        'predictor_input': 'one TRAIN plaintext anchor per row, 64 MSB0 bits, FP32',
        'predictor_source': predictor_source(), 'source_binding': source_binding(),
        'architecture': {
            'kind': 'original single-pair Shared-M Card',
            'framework': 'PyTorch', 'layout': '[N,128] -> [N,1,2,64]',
            'model_reference': layout['model_reference'], 'nibble_sha256': layout['nibble_sha256'],
            'word_geometry': layout['word_geometry'], 'route': layout['route'],
            'router_frozen': layout['router_frozen'], 'readout': layout['readout'],
            'auxiliary': layout['auxiliary'], 'parameters': PARAMETERS,
        },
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
        'paired': {
            'contrasts': ['true minus chance', 'predicted minus chance', 'predicted minus true'],
            'metric': 'pair classification accuracy', 'unit': 'pair', 'alpha': .05,
            'method': 'simultaneous two-sided Hoeffding with Bonferroni correction',
        },
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS), 'work_caps': work_caps(),
        'updates_per_fit': steps_per_fit(),
        'train_presentations_per_fit': EPOCHS * SPLIT_ROWS['train'],
        'train_tail_rows': SPLIT_ROWS['train'] % BATCH_SIZE,
        'source_pin_env': SOURCE_PIN_ENV, 'predictor_source_env': PREDICTOR_SOURCE_ENV,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES, 'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID,
        'physical_gpu_index': GPU_PHYSICAL_INDEX, 'gpu_free_bytes_min': GPU_FREE_BYTES,
    }
