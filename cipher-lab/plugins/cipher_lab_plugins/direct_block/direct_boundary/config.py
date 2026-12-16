"""Frozen recipe and exact Meter accounting."""
from __future__ import annotations

from ..cross_structure_state_pair.config import DIFFERENCES as DIFFERENCES
from ..simeck_r3_filtered_arm import config as hardware
from ..simeck_r3_predicted_pair.config import Counts
from ..simeck_r3_predicted_pair.config import optimizer_options as optimizer_options

METHOD = 'direct-block-direct-boundary-v1'
RUN_ID = 'innovation2-direct-boundary-20261216'
SOURCE_PIN_ENV = 'DIRECT_BOUNDARY_SOURCE_SHA256'
ROUNDS = {'simeck': (15, 16, 17, 18), 'simon': (12, 13, 14, 15),
          'skinny': (7, 8, 9, 10), 'speck': (7, 8, 9, 10), 'cham': (24, 25, 26, 27)}
KEY_IDS = ('k01', 'k02')
CELLS = {f'{cipher}-r{rounds}-{key}': (cipher, rounds, key)
         for cipher, levels in ROUNDS.items() for rounds in levels for key in KEY_IDS}
SLOTS = tuple(CELLS)
SPLIT_ROWS = {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
DOMAIN, SPLIT_SEED = 'cipher-lab/direct-boundary/v1', 20261213
EPOCHS, BATCH_SIZE, CHUNK_ROWS = 20, 256, 65_536
INIT_SEED, ORDER_SEED = 73, 20261201
INPUT_BITS, PARAMETERS = 128, 85_025
WALL_SECONDS = CPU_SECONDS = 72 * 3600
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = 8 * 2**30, 512 * 2**20, 16 * 2**20
KAT_BLOCKS_PER_CIPHER = 34
CI_FAMILY, ALPHA, EQUIVALENCE = len(SLOTS), .05, (.495, .505)


def work_caps(*, test: bool = True) -> dict[str, int]:
    fits = len(SLOTS)
    train, dev, heldout = (SPLIT_ROWS[k] for k in ('train', 'dev', 'test'))
    heldout = heldout if test else 0
    return dict(fits=fits, train_presentations=fits * EPOCHS * train,
                optimizer_updates=fits * EPOCHS * ((train + BATCH_SIZE - 1) // BATCH_SIZE),
                dev_forward_pairs=fits * dev, test_forward_pairs=fits * heldout,
                panel_blocks=2 * fits * (train + dev + heldout),
                kat_blocks=len(ROUNDS) * KAT_BLOCKS_PER_CIPHER)


def counts(*, test: bool = True) -> Counts:
    work = work_caps(test=test)
    return Counts(real_blocks=work['panel_blocks'] + work['kat_blocks'], null_words=0,
                  optimizer_updates=work['optimizer_updates'],
                  forward_rows=sum(work[k] for k in (
                      'train_presentations', 'dev_forward_pairs', 'test_forward_pairs')))


CAPS = counts()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'source_pin_env': SOURCE_PIN_ENV,
        'fits': len(SLOTS), 'slots': list(SLOTS), 'key_ids': list(KEY_IDS),
        'rounds': {cipher: list(levels) for cipher, levels in ROUNDS.items()},
        'cham_variant': 'original CHAM-64/128',
        'differences': dict(DIFFERENCES), 'split_rows': dict(SPLIT_ROWS),
        'split_seed': SPLIT_SEED, 'domain': DOMAIN, 'chunk_rows': CHUNK_ROWS,
        'sampling': 'SHAKE per cipher, split and purpose, balanced; negative masks exclude 0 and Δ',
        'input': 'single ciphertext pair from plaintext round zero, left then right, MSB0 FP32',
        'archives': {'ROUTED64_KEY_ARCHIVE': 80, 'ROUTED64_COMPLETION_KEY_ARCHIVE': 64},
        'archive_digest_suffix': '_SHA256',
        'architecture': 'WordResNet(2)', 'parameters': PARAMETERS,
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'init_seed': INIT_SEED,
        'order_seed': ORDER_SEED, 'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'loss': 'mean BCE with logits', 'dtype': 'FP32', 'amp': False, 'tf32': False,
        'checkpoint': 'fixed final epoch; strict restore then one DEV diagnostic per slot',
        'test_gate': 'all final checkpoints restored, DEV complete, global readback and accounting',
        'test_ci': {'method': 'Hoeffding–Bonferroni', 'family': CI_FAMILY, 'alpha': ALPHA,
                    'equivalence': list(EQUIVALENCE)},
        'gpu': {'physical_index': hardware.GPU_PHYSICAL_INDEX, 'device': hardware.GPU_DEVICE,
                'uuid': hardware.GPU_UUID, 'minimum_free_bytes': hardware.GPU_FREE_BYTES,
                'cublas_workspace_config': hardware.CUBLAS_WORKSPACE_CONFIG},
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS, 'rss_bytes': RSS_BYTES,
        'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'caps': dict(CAPS), 'work_caps': work_caps(), 'retry_count': 0,
    }
