"""Fixed recipe constants and cooperative caps, with a stdlib-only check path."""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare import config as gpu
from ..present_r3_matched import config as matched

CIPHERS = ("simon", "skinny", "speck")
ROUNDS = (3,)
KEYS = (1, 2)
CELLS: dict[str, tuple[str, int, int]] = {
    f"{cipher}-r{rounds}-k{key:02d}": (cipher, rounds, key)
    for cipher in CIPHERS for rounds in ROUNDS for key in KEYS
}
SLOTS = tuple(CELLS)
METHOD = "direct-block-routed64-r3-v1"
RUN_ID = "innovation2-routed64-r3-20261206"
R4_RUN_ID = "innovation2-routed64-r4-20261206"
KEY_ARCHIVE_SHA256 = '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'
TRAIN_PLAINTEXT_SHA256 = 'e2fc03fa9bd4dfb5cbf0572977c039f52e9ae5ce376236491e9d23afd03255d8'
TEST_PLAINTEXT_SHA256 = 'f7f7390e1d8ae7716575f855ec8459f42f428d26f81d373da6266a022979dc1e'
TRAIN_ROWS = 524_288
TEST_ROWS = 65_536
KAT_BLOCKS = 3
EPOCHS = 100
BATCH_SIZE = 250
WIDTH = 64
INIT_SEED = 73
ORDER_SEED = 20261201
SPLIT_SEED = 20261204
TRAIN_DOMAIN = 'cipher-lab/routed64-frontier/train/v1'
TEST_DOMAIN = 'cipher-lab/routed64-frontier/test/v1'
WALL_SECONDS = 12 * 3600
CPU_SECONDS = 144 * 3600
RSS_BYTES = 8 * 2**30
OUTPUT_BYTES = 2**30
CHECKPOINT_BYTES = 64 * 2**20
GPU_DEVICE, GPU_PHYSICAL_INDEX = gpu.GPU_DEVICE, gpu.GPU_PHYSICAL_INDEX
GPU_UUID, GPU_FREE_BYTES = gpu.GPU_UUID, gpu.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = ':16:8'
optimizer_options = matched.optimizer_options

# A two-layer width-300 LSTM has 1200 * (input_width + 302) + 722400
# parameters. Each bridge has its own affine layers, and the readout has 19264.
_BRIDGE_PARAMETERS = {'simon': 67_650, 'skinny': 630_900, 'speck': 203_100}
PARAMETERS = {
    (cipher, rounds): (1_089_600 if cipher == 'skinny' else 1_087_200)
    + (rounds - 1) * (1_444_800 + _BRIDGE_PARAMETERS[cipher]) + 19_264
    for cipher in CIPHERS for rounds in ROUNDS
}


def steps_per_epoch() -> int:
    return (TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE


def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
           test_panels: int = 0, predictions: int = 0) -> Counts:
    return Counts(
        real_blocks=kat * KAT_BLOCKS + train_panels * TRAIN_ROWS + test_panels * TEST_ROWS,
        null_words=0, optimizer_updates=fits * EPOCHS * steps_per_epoch(),
        forward_rows=fits * EPOCHS * TRAIN_ROWS + predictions * TEST_ROWS,
    )


CAPS = counts(len(SLOTS), kat=True, train_panels=len(SLOTS), test_panels=len(SLOTS),
              predictions=len(SLOTS))


def work_summary(actual: Mapping[str, object], arms: Mapping[str, object], *,
                 test_forwards: Mapping[str, int]) -> dict[str, object]:
    work: dict[str, object] = {'dev_selections': 0}
    for stage in ('attempted', 'completed'):
        forwards = cast(int, actual[f'{stage}_forward_rows'])
        test_rows = test_forwards.get(stage, 0)
        work[f'{stage}_fits'] = sum(
            isinstance(arm, dict) and arm.get(f'fit_{stage}') is True for arm in arms.values()
        )
        work[f'{stage}_train_presentations'] = forwards - test_rows
        work[f'{stage}_test_forward_rows'] = test_rows
    return work


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'ciphers': {'simon': 'SIMON64/128', 'skinny': 'SKINNY-64/64', 'speck': 'SPECK64/128'},
        'rounds': list(ROUNDS), 'bits': WIDTH,
        'arms': {slot: {'cipher': cipher, 'rounds': rounds, 'key': key, 'init_seed': INIT_SEED,
                        'parameters': PARAMETERS[cipher, rounds]}
                 for slot, (cipher, rounds, key) in CELLS.items()},
        'key_policy': ('reuse the two synthetic keys per cipher from R4, '
                       'verify the archive and both plaintext panels before TRAIN, '
                       'and retain the archive SHA-256 with committed TEST evidence'),
        'matched_r4': {'run_id': R4_RUN_ID, 'key_archive_sha256': KEY_ARCHIVE_SHA256,
                       'train_plaintext_sha256': TRAIN_PLAINTEXT_SHA256,
                       'test_plaintext_sha256': TEST_PLAINTEXT_SHA256},
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'train_rows_shared': True, 'test_rows_shared': True,
        'panel': {'encoding': 'SHAKE_LE64', 'seed': SPLIT_SEED, 'train_domain': TRAIN_DOMAIN,
                  'test_domain': TEST_DOMAIN, 'disjoint': True},
        'model_input': 'MSB0 plaintext bits only',
        'label': 'same-key R3 absolute ciphertext, MSB0',
        'architecture': {'lstm_layers': 2, 'lstm_width': 300, 'blocks': 'one per cipher round',
                         'bridges': 'cipher-specific public wiring between blocks',
                         'readout': 'last hidden state plus last block input token, then linear'},
        'initialization': 'independent cold start per slot',
        'order_seed': ORDER_SEED, 'order': 'SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'tail_batch_rows': TRAIN_ROWS % BATCH_SIZE,
        'loss': 'mean BCE with logits over all 64 ciphertext bits', 'dtype': 'FP32',
        'amp': False, 'tf32': False, 'grad_clip': None,
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'deterministic': True, 'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'selection': 'final epoch only, no DEV', 'dev_selections': 0,
        'test_admission': 'per-slot strict e100 checkpoint readback and CPU restore',
        'prediction': 'logits >= 0; ties predict 1',
        'constant': 'TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'primary_metric': 'per-key bit accuracy with per-plaintext Hoeffding intervals',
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
