"""Frozen scope for the matched data-scale experiment."""
from ..bit_frontier.config import DENSE
from ..bit_structure import config as bit
from ..cube_compare import config as runtime
from ..split8.config import Counts

METHOD = 'direct-block-simon32-r4-mlp-10m-v1'
ROUNDS, REPEATS = 4, bit.REPEATS
TRAIN_SMALL, TRAIN_LARGE = 65_536, 10_000_000
DEV, TEST, BATCH = bit.DEV, bit.TEST, bit.BATCH
STEPS = (TRAIN_LARGE + BATCH - 1) // BATCH
DEV_STEPS = (256, 2048, 4608, 7680, 16384, 32768, STEPS)
DATA_SEED, ORDER_SEED, INIT_SEEDS = 2026113004, 2026113005, bit.INIT_SEEDS
ARMS = ('small', 'large')
SLOTS = tuple(f'r{i + 1}-{arm}' for i in range(REPEATS) for arm in ARMS)
PARAMS = DENSE[0]
KAT_BLOCKS, CHECKPOINT_BYTES = bit.KAT_BLOCKS, bit.CHECKPOINT_BYTES
WALL_SECONDS, CPU_SECONDS = 3600, 14400
RSS_BYTES, OUTPUT_BYTES = bit.RSS_BYTES, bit.OUTPUT_BYTES


def counts(*, test: bool = True) -> Counts:
    return Counts(real_blocks=KAT_BLOCKS + REPEATS * (TRAIN_LARGE + DEV + (TEST if test else 0)),
                  null_words=0, optimizer_updates=len(SLOTS) * STEPS,
                  forward_rows=len(SLOTS) * (TRAIN_LARGE + len(DEV_STEPS) * DEV
                                             + (TEST if test else 0)))


CAPS = counts()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'cipher': 'SIMON32/64', 'rounds': ROUNDS, 'plaintext_bits': 32,
        'target_column_msb0': 0, 'label': 'absolute-cipher-bit', 'slots': list(SLOTS),
        'fits': len(SLOTS), 'repeats': REPEATS, 'dense_layers': [32, 128, 187, 1],
        'parameters': PARAMS, 'train_unique_rows': {'small': TRAIN_SMALL, 'large': TRAIN_LARGE},
        'train_presentations_per_fit': TRAIN_LARGE, 'updates_per_fit': STEPS,
        'dev_rows': DEV, 'test_rows': TEST, 'batch_size': BATCH, 'allow_partial_batch': True,
        'dev_steps': list(DEV_STEPS), 'selection': 'single-bit-DEV-BCE/earliest-min',
        'key_policy': 'one-distinct-synthetic-key-per-repeat/data-only',
        'sampling': 'unique-uint32/cross-panel-and-split-unique/small-train-prefix-of-large',
        'order': 'same-first-65536/large-sequential-as-drawn/small-repeat-permutations',
        'data_seed': DATA_SEED, 'order_seed': ORDER_SEED, 'init_seeds': list(INIT_SEEDS),
        'test_admission': 'after-all-four-strict-disk-restores',
        'optimizer': 'Adam', 'lr': runtime.LR, 'betas': list(runtime.BETAS), 'eps': runtime.EPS,
        'clip': runtime.CLIP, 'weight_decay': runtime.WEIGHT_DECAY, 'dtype': 'FP32',
        'tf32': False, 'amp': False, 'baseline': 'per-arm TRAIN frequency and majority/tie-zero',
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS), 'wall_seconds': WALL_SECONDS,
        'cpu_seconds': CPU_SECONDS, 'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES, 'gpu_device': runtime.GPU_DEVICE,
        'gpu_uuid': runtime.GPU_UUID, 'retry_count': 0,
    }
