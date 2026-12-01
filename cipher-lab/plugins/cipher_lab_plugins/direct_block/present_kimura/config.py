"""Frozen public recipe and resource accounting, importable with only stdlib."""
from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare import config as cube

METHOD = 'direct-block-present80-kimura-lstm-v1'
ROUNDS = (1, 3, 4)
SLOTS = tuple(f'r{depth}-final' for depth in ROUNDS)
TRAIN_ROWS = {1: 32768, 3: 524288, 4: 524288}
ARCHITECTURES = {1: (5, 400, 'Adam', .001), 3: (6, 300, 'RMSprop', .001),
                 4: (4, 300, 'Adam', .01)}
TEST_ROWS, BATCH_SIZE, EPOCHS, KAT_BLOCKS = 65536, 250, 100, 16
INIT_SEED, ORDER_SEED = 71, 20261201
WALL_SECONDS, CPU_SECONDS = 21600, 86400
RSS_BYTES, OUTPUT_BYTES = cube.RSS_BYTES, cube.OUTPUT_BYTES
CHECKPOINT_BYTES = 32 * 2**20
GPU_DEVICE, GPU_UUID = cube.GPU_DEVICE, cube.GPU_UUID
GPU_FREE_BYTES = 16 * 2**30


def _updates(rows: int) -> int:
    return EPOCHS * ((rows + BATCH_SIZE - 1) // BATCH_SIZE)


def counts(completed: int = len(ROUNDS)) -> Counts:
    """Cumulative counts after the public gate and a prefix of complete rounds."""
    if type(completed) is not int or not 0 <= completed <= len(ROUNDS):
        raise ValueError('invalid completed rounds')
    train = [TRAIN_ROWS[depth] for depth in ROUNDS[:completed]]
    return Counts(real_blocks=KAT_BLOCKS + sum(train) + completed * TEST_ROWS, null_words=0,
                  optimizer_updates=sum(map(_updates, train)),
                  forward_rows=EPOCHS * sum(train) + completed * TEST_ROWS)


CAPS = counts()


def recipe() -> dict[str, object]:
    matrix = {}
    for depth in ROUNDS:
        layers, width, optimizer, lr = ARCHITECTURES[depth]
        train = TRAIN_ROWS[depth]
        matrix[str(depth)] = dict(layers=layers, width=width, optimizer=optimizer, lr=lr,
                                  train_rows=train, updates=_updates(train))
    return {
        'method': METHOD, 'reference': 'ePrint 2021/401 tables 7 and 12, appendix C.2',
        'cipher': 'PRESENT-80', 'rounds': list(ROUNDS), 'slots': list(SLOTS), 'fits': len(SLOTS),
        'matrix': matrix, 'plaintext_bits': 64, 'output_bits': 64,
        'label': 'absolute-ciphertext-with-final-whitening/MSB0',
        'sampling': ('uniform without replacement, disjoint TRAIN/TEST, '
                     'shared TRAIN prefix and TEST'),
        'key_policy': 'one OS-entropy synthetic 80-bit key, fixed across rounds, label-side only',
        'test_rows': TEST_ROWS, 'test_denominator_bits': 64 * TEST_ROWS,
        'input': '16 consecutive MSB0 steps with 4 plaintext bits each',
        'model': 'unidirectional LSTM; final hidden state to 64 independent linear logits',
        'init_seed': INIT_SEED, 'initialization': 'PyTorch defaults',
        'order_seed': ORDER_SEED, 'order': 'SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'loss': 'BCE with logits over all 64 bits', 'dtype': 'FP32', 'amp': False, 'tf32': False,
        'optimizer_settings': {'Adam': {'betas': [.9, .999], 'eps': 1e-7},
                               'RMSprop': {'alpha': .9, 'momentum': 0., 'centered': False,
                                           'eps': 1e-7}},
        'weight_decay': 0., 'grad_clip': None,
        'selection': 'final epoch only; no DEV',
        'test_admission': 'after final model write, SHA verification and strict reload',
        'prediction': 'logits >= 0; ties predict 1',
        'primary': 'block_accuracy', 'block_accuracy': 'correct_blocks / rows',
        'accuracy': 'correct_bits / total_bits',
        'paper_threshold': 'block_accuracy > 1/(2^64 - q); at least one block on this TEST',
        'ci': {'method': 'Hoeffding-Bonferroni', 'alpha': .05, 'family': 3, 'unit': 'plaintext'},
        'constant': 'TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'positive_control': 'stop after round 1 if there are zero correct blocks',
        'round_4_admission': 'independent of the round 3 scientific result',
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(CAPS),
        'train_presentations': EPOCHS * sum(TRAIN_ROWS.values()),
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID,
        'physical_gpu_index': cube.GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES, 'retry_count': 0,
    }
