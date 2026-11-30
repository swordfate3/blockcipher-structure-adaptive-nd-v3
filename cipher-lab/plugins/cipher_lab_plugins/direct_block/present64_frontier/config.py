"""Frozen matrix and resource accounting; no scientific imports."""
from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare import config as cube

METHOD = 'direct-block-present64-frontier-v1'
ROUNDS = tuple(range(1, 8))
REPEATS = 2
TRAIN, DEV, TEST = 16384, 4096, 65536
BATCH, EPOCHS, KAT_BLOCKS = 128, 8, 16
INIT_SEEDS = (71, 73)
ORDER_SEED = 20261130
SLOTS = tuple(f'c{depth}-r{i + 1}' for depth in ROUNDS for i in range(REPEATS))
WALL_SECONDS, CPU_SECONDS = 3600, 14400
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = cube.RSS_BYTES, cube.OUTPUT_BYTES, cube.CHECKPOINT_BYTES


LSTM_METHOD = 'direct-block-present64-lstm-v1'


def lstm_recipe() -> dict[str, object]:
    result = recipe()
    del result['route']
    result.update(method=LSTM_METHOD, input='64 MSB0 plaintext bit steps',
                  model='DirectLSTM64: unidirectional, two layers of width 128',
                  head='final hidden state to 64-bit linear output')
    return result


def counts(completed: int) -> Counts:
    if type(completed) is not int or not 0 <= completed <= len(ROUNDS):
        raise ValueError('invalid completed rounds')
    fits = completed * REPEATS
    return Counts(real_blocks=KAT_BLOCKS + fits * (TRAIN + DEV + TEST), null_words=0,
                  optimizer_updates=fits * EPOCHS * (TRAIN // BATCH),
                  forward_rows=fits * (EPOCHS * (TRAIN + DEV) + TEST))


CAPS = counts(len(ROUNDS))


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'cipher': 'PRESENT-80', 'rounds': list(ROUNDS), 'slots': list(SLOTS),
        'fits': len(SLOTS), 'repeats': REPEATS, 'plaintext_bits': 64, 'output_bits': 64,
        'label': 'absolute-ciphertext-with-final-whitening/MSB0',
        'input': 'MSB0 plaintext plus two zero channels', 'route': {'nibble': .5, 'word': .5},
        'head': '64-bit linear plus 64-bit residual',
        'key_policy': 'two independent synthetic keys fixed across rounds',
        'panels': 'disjoint plaintexts; shared TRAIN/DEV across rounds; separate TEST per round',
        'train_rows': TRAIN, 'dev_rows': DEV, 'test_rows': TEST, 'epochs': EPOCHS,
        'init_seeds': list(INIT_SEEDS), 'order_seed': ORDER_SEED, 'batch_size': BATCH,
        'order': 'SeedSequence([order_seed, zero_based_repeat, zero_based_epoch])',
        'optimizer': 'Adam', 'lr': cube.LR, 'betas': list(cube.BETAS), 'eps': cube.EPS,
        'clip': cube.CLIP, 'weight_decay': cube.WEIGHT_DECAY, 'dtype': 'FP32', 'tf32': False,
        'amp': False, 'selection': 'all-bit DEV BCE; earliest minimum',
        'test_admission': 'after both strict disk restores for the current round',
        'ci': {'method': 'Hoeffding-Bonferroni', 'alpha': .05, 'family': 14, 'unit': 'plaintext'},
        'positive': 'both round-one lower bounds > .51',
        'near_random': 'both intervals contained in [.49,.51]; finish fixed matrix',
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS), 'wall_seconds': WALL_SECONDS,
        'cpu_seconds': CPU_SECONDS, 'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES, 'gpu_uuid': cube.GPU_UUID,
        'gpu_device': cube.GPU_DEVICE, 'retry_count': 0,
    }
