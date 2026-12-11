"""Fixed 28-fit completion recipe and cooperative caps; stdlib imports only."""
from __future__ import annotations

from collections.abc import Mapping

from ...innovation1.prefix_bridge.config import Counts
from ..routed64_frontier import config as old
from .geometry import ENCODING, MODEL_IDENTITY, parameter_count, wiring_sha

CIPHERS = ('simon', 'skinny', 'speck', 'simeck', 'cham')
NEW_ROUNDS = {cipher: (1, 2) if i < 3 else (1, 2, 3, 4)
              for i, cipher in enumerate(CIPHERS)}
KEYS = (1, 2)
CELLS: dict[str, tuple[str, int, int]] = {
    f'{cipher}-r{rounds}-k{key:02d}': (cipher, rounds, key)
    for cipher in CIPHERS for rounds in NEW_ROUNDS[cipher] for key in KEYS
}
SLOTS = tuple(CELLS)
METHOD = 'direct-block-routed64-completion-v1'
RUN_ID = 'innovation2-routed64-prediction-completion-20261211'
SOURCE_PIN_ENV = 'ROUTED64_COMPLETION_SOURCE_SHA256'
KEY_ARCHIVE_SHA256 = old.KEY_ARCHIVE_SHA256
TRAIN_PLAINTEXT_SHA256 = old.TRAIN_PLAINTEXT_SHA256
TEST_PLAINTEXT_SHA256 = old.TEST_PLAINTEXT_SHA256
TRAIN_ROWS, TEST_ROWS = 524288, 65536
EPOCHS, BATCH_SIZE, WIDTH = 100, 250, 64
INIT_SEED, ORDER_SEED, SPLIT_SEED = 73, 20261201, 20261204
TRAIN_DOMAIN, TEST_DOMAIN = old.TRAIN_DOMAIN, old.TEST_DOMAIN
KAT_BLOCKS = 170
WALL_SECONDS = CPU_SECONDS = 172800
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = 8 * 2**30, 2 * 2**30, 64 * 2**20
GPU_DEVICE, GPU_PHYSICAL_INDEX = old.GPU_DEVICE, old.GPU_PHYSICAL_INDEX
GPU_UUID = old.GPU_UUID
GPU_FREE_BYTES = 24000 * 2**20
CUBLAS_WORKSPACE_CONFIG = ':16:8'
optimizer_options = old.optimizer_options
PARAMETERS = {(cipher, rounds): parameter_count(cipher, rounds)
              for cipher in CIPHERS for rounds in NEW_ROUNDS[cipher]}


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
    return old.work_summary(actual, arms, test_forwards=test_forwards)


def recipe() -> dict[str, object]:
    """Return detached public constants, never an archive location or runtime new pin."""
    return {
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'ciphers': {'simon': 'SIMON64/128', 'skinny': 'SKINNY-64/64', 'speck': 'SPECK64/128',
                    'simeck': 'SIMECK64/128', 'cham': 'CHAM64/128-original-80-round'},
        'new_rounds': {cipher: list(rounds) for cipher, rounds in NEW_ROUNDS.items()},
        'bits': WIDTH,
        'arms': {slot: {'cipher': cipher, 'rounds': rounds, 'key': key, 'init_seed': INIT_SEED,
                        'parameters': PARAMETERS[cipher, rounds]}
                 for slot, (cipher, rounds, key) in CELLS.items()},
        'key_archives': {
            'routed64-v1': {'bytes': 80, 'sha256': KEY_ARCHIVE_SHA256},
            'simeck-cham-v1': {'bytes': 64, 'format': 'simeck-cham-2x2x16-v1'},
        },
        'key_policy': ('reuse original old80 archive in place; exclusively prepare new64 once; '
                       'retain both archives and all e100 weights for future same-key research; '
                       'no overwrite, deletion, copying, rekey or raw-key metadata'),
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'train_rows_shared': True, 'test_rows_shared': True,
        'panel': {'encoding': 'SHAKE_LE64', 'seed': SPLIT_SEED, 'train_domain': TRAIN_DOMAIN,
                  'test_domain': TEST_DOMAIN, 'disjoint': True,
                  'train_plaintext_sha256': TRAIN_PLAINTEXT_SHA256,
                  'test_plaintext_sha256': TEST_PLAINTEXT_SHA256},
        'model_input': 'MSB0 plaintext bits only',
        'label': 'same-key complete prefix absolute ciphertext, MSB0; one use per slot/split',
        'encoding': ENCODING, 'model_identity': MODEL_IDENTITY,
        'wiring_sha256': {cipher: wiring_sha(cipher) for cipher in CIPHERS},
        'r1_readout': 'head(hidden[-1]); no residual or projection',
        'architecture': {'lstm_layers': 2, 'lstm_width': 300, 'dropout': 0,
                         'blocks': 'one per cipher round',
                         'bridges': 'cipher-specific learned public routing, not exact states',
                         'r2_plus_readout': 'head(hidden[-1] + last routed input token)'},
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
        'ci_family': 56, 'ci_alpha': .05,
        'r_usable': 'both keys TEST whole-block point accuracy >= 0.98; no monotonicity assumed',
        'historical_r3_r4': 'saved old-three aggregates only; not re-evaluated in this batch',
        'future_nd_suffix_rounds': {'simon': 13, 'skinny': 8, 'speck': 8,
                                   'simeck': 16, 'cham': 25},
        'future_nd_authorized': False,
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
