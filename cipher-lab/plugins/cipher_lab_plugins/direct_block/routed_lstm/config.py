"""Frozen routed-LSTM recipe and cooperative count caps. Stdlib only."""
from __future__ import annotations

from math import log, sqrt

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..present_kimura import config as kimura
from ..present_r3_matched import config as matched

METHOD = 'direct-block-routed-lstm-v1'
CIPHERS = ('present', 'simon')
ARMS = ('baseline', 'routed', 'scrambled')
SLOTS = tuple(f'{cipher}-{arm}' for cipher in CIPHERS for arm in ARMS)
ROUNDS = {'present': 3, 'simon': 4}
WIDTHS = {'present': 64, 'simon': 32}
TRAIN_ROWS, TEST_ROWS = 524288, 65536
BATCH_SIZE, EPOCHS, KAT_BLOCKS = 250, 100, 16
INIT_SEED, ORDER_SEED = 71, 20261201
WALL_SECONDS, CPU_SECONDS = 28800, kimura.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = kimura.RSS_BYTES, kimura.OUTPUT_BYTES
CHECKPOINT_BYTES = kimura.CHECKPOINT_BYTES
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = kimura.GPU_DEVICE, kimura.GPU_UUID, kimura.GPU_FREE_BYTES

optimizer_options = matched.optimizer_options


def fit_counts() -> Counts:
    return Counts(real_blocks=0, null_words=0,
                  optimizer_updates=EPOCHS * ((TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE),
                  forward_rows=EPOCHS * TRAIN_ROWS)


def counts(cells: int, *, kat: bool = False, train: bool = False, fits: int = 0,
           test: bool = False, predictions: int = 0) -> Counts:
    """Count a complete prefix and the finished boundaries of the next cell."""
    fit = fit_counts()
    total_fits = cells * len(ARMS) + fits
    return Counts(real_blocks=(cells + kat) * KAT_BLOCKS + (cells + train) * TRAIN_ROWS
                              + (cells + test) * TEST_ROWS,
                  null_words=0, optimizer_updates=total_fits * fit['optimizer_updates'],
                  forward_rows=total_fits * fit['forward_rows']
                               + (cells * len(ARMS) + predictions) * TEST_ROWS)


CAPS = counts(len(CIPHERS))


def paired_radius(rows: int) -> float:
    return sqrt(2 * log(480) / rows)  # two-sided, family of 12, alpha .05, range [-1, 1]


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'ciphers': list(CIPHERS), 'arms': list(ARMS),
        'matrix': {
            'present': {'cipher': 'PRESENT-80', 'rounds': ROUNDS['present'],
                        'bits': WIDTHS['present'], 'key_bits': 80,
                        'label': 'absolute ciphertext with final whitening, MSB0',
                        'tokens': '16 consecutive nibbles', 'wiring': 'public P-layer, MSB0',
                        'groups': ['bit index 0 mod 4', 'remaining bits']},
            'simon': {'cipher': 'SIMON32/64', 'rounds': ROUNDS['simon'],
                      'bits': WIDTHS['simon'], 'key_bits': 64,
                      'label': 'absolute ciphertext, high word then low word, MSB0',
                      'tokens': '16 pairs of same-position high/low word bits',
                      'wiring': 'public rotations 1/8/2 and cross-word copy',
                      'groups': ['high word', 'low word']},
        },
        'architectures': {
            'baseline': 'six-layer width-300 unidirectional LSTM, last hidden state readout',
            'routed': 'three two-layer width-300 LSTMs, two public wiring stages',
            'scrambled': 'same routed architecture, fixed conjugation of public wiring',
        },
        'sampling': 'one disjoint uniform without-replacement TRAIN/TEST panel per cipher',
        'key_policy': ('one OS-entropy synthetic key per cipher, '
                       'shared across arms, label-side only'),
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'loss': 'mean BCE with logits over all ciphertext bits', 'dtype': 'FP32',
        'amp': False, 'tf32': False, 'grad_clip': None,
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'selection': 'final epoch only; no DEV',
        'test_admission': 'after all three final checkpoints for the cipher strictly reload',
        'prediction': 'logits >= 0; ties predict 1',
        'constant': 'TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'paired': {'contrasts': ['routed minus baseline', 'routed minus scrambled'],
                   'metrics': ['overall', 'two focus groups per cipher'],
                   'method': 'Hoeffding-Bonferroni', 'alpha': .05, 'family': 12,
                   'unit': 'plaintext', 'range': [-1, 1],
                   'radius': round(paired_radius(TEST_ROWS), 15)},
        'kat_real_blocks_per_cipher': KAT_BLOCKS, 'count_caps': dict(CAPS),
        'updates_per_fit': fit_counts()['optimizer_updates'],
        'train_presentations_per_fit': fit_counts()['forward_rows'],
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES, 'retry_count': 0,
    }
