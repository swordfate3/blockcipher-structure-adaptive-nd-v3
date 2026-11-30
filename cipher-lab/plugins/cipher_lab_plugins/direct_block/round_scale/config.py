"""Frozen one-panel, two-round experiment with the four-round model width."""
from ..bit_scale import config as scale
from ..split8.config import Counts

METHOD = 'direct-block-simon32-r56-mlp-10m-v1'
ROUNDS, MODEL_ROUNDS = (5, 6), 4
SLOTS = tuple(f'r{depth}' for depth in ROUNDS)
TRAIN, DEV, TEST, BATCH = scale.TRAIN_LARGE, scale.DEV, scale.TEST, scale.BATCH
STEPS, DEV_STEPS = scale.STEPS, scale.DEV_STEPS
DATA_SEED, INIT_SEED = 2026113056, scale.INIT_SEEDS[0]
PARAMS, KAT_BLOCKS = scale.PARAMS, scale.KAT_BLOCKS
CHECKPOINT_BYTES = scale.CHECKPOINT_BYTES
RSS_BYTES, OUTPUT_BYTES = scale.RSS_BYTES, scale.OUTPUT_BYTES
WALL_SECONDS, CPU_SECONDS = 1800, 7200


def counts(*, test: bool = True) -> Counts:
    test_rows = TEST if test else 0
    return Counts(real_blocks=KAT_BLOCKS + len(ROUNDS) * (TRAIN + DEV + test_rows),
                  null_words=0, optimizer_updates=len(ROUNDS) * STEPS,
                  forward_rows=len(ROUNDS) * (TRAIN + len(DEV_STEPS) * DEV + test_rows))


CAPS = counts()


def recipe() -> dict[str, object]:
    old = scale.recipe()
    return {
        **{key: old[key] for key in ('cipher', 'plaintext_bits', 'target_column_msb0', 'label',
                                    'dense_layers', 'optimizer', 'lr', 'betas', 'eps', 'clip',
                                    'weight_decay', 'dtype', 'tf32', 'amp', 'gpu_device',
                                    'gpu_uuid', 'retry_count')},
        'method': METHOD, 'rounds': list(ROUNDS), 'model_rounds_for_width': MODEL_ROUNDS,
        'slots': list(SLOTS), 'fits': len(SLOTS), 'panels': 1, 'parameters': PARAMS,
        'train_unique_rows': TRAIN, 'train_presentations_per_fit': TRAIN,
        'updates_per_fit': STEPS, 'dev_rows': DEV, 'test_rows': TEST, 'batch_size': BATCH,
        'allow_partial_batch': True, 'dev_steps': list(DEV_STEPS),
        'selection': 'single-bit-DEV-BCE/earliest-min',
        'key_policy': 'one-fixed-synthetic-key/shared-by-rounds/data-only',
        'sampling': 'unique-uint32/disjoint-splits/reused-across-rounds',
        'order': 'same-as-drawn-once-per-round', 'data_seed': DATA_SEED, 'init_seed': INIT_SEED,
        'test_admission': 'after-both-strict-disk-restores',
        'baseline': 'per-round TRAIN frequency and majority/tie-zero',
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS), 'wall_seconds': WALL_SECONDS,
        'cpu_seconds': CPU_SECONDS, 'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES,
    }
