"""Fixed single-panel Shared-M recipe, with no scientific imports."""
from . import config as baseline

METHOD = 'direct-block-simon32-r56-sharedm-10m-v1'
DATA_SEED = 2026113057
PARAMS = 872_578
CHECKPOINT_BYTES = 8 * 1024**2
WALL_SECONDS, CPU_SECONDS = 18_000, 21_600
CHANNELS, NORM_GROUPS, HEAD_HIDDEN = 96, 8, 64
KERNELS = (3, 5, 7, 9, 11)
WORD_OFFSETS = (0, 1, 8, 2, -5, -2, -1, 5)


def recipe() -> dict[str, object]:
    value = baseline.recipe()
    del value['dense_layers'], value['model_rounds_for_width']
    value.update(method=METHOD, data_seed=DATA_SEED, parameters=PARAMS,
                 wall_seconds=WALL_SECONDS, cpu_seconds=CPU_SECONDS,
                 checkpoint_bytes=CHECKPOINT_BYTES, route={'nibble': .5, 'word': .5},
                 input_channels='MSB0 plaintext plus two zero channels',
                 word_bits=16, word_offsets=list(WORD_OFFSETS),
                 word_cross_slot='same bit in the other word',
                 nibble_offsets=[-1, 0, 1], channels=CHANNELS, norm_groups=NORM_GROUPS,
                 suffix_kernels=list(KERNELS), head_hidden=HEAD_HIDDEN,
                 head='single-bit linear plus residual',
                 stem_init='same weights across both stems')
    return value
