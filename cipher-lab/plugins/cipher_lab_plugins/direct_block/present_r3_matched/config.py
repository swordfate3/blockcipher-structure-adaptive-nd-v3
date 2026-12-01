"""Frozen recipe and cooperative count caps. This module needs only stdlib."""
from __future__ import annotations

from math import log, sqrt
from typing import TypedDict

from ...innovation1.prefix_bridge.config import Counts
from ..cube_compare.config import GPU_PHYSICAL_INDEX
from ..present_kimura import config as kimura

METHOD = 'direct-block-present80-r3-matched-v1'
ROUNDS = 3
ARMS = ('sharedm', 'lstm')
SLOTS = ('sharedm-final', 'lstm-final')
TRAIN_ROWS = 524288
TEST_ROWS, BATCH_SIZE, EPOCHS, KAT_BLOCKS = 65536, 250, 100, 16
INIT_SEED, ORDER_SEED = 71, 20261201
LSTM_LAYERS, LSTM_WIDTH = 6, 300
LR, ALPHA, EPS = .001, .9, 1e-7
WALL_SECONDS, CPU_SECONDS = kimura.WALL_SECONDS, kimura.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = kimura.RSS_BYTES, kimura.OUTPUT_BYTES
CHECKPOINT_BYTES = kimura.CHECKPOINT_BYTES
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = kimura.GPU_DEVICE, kimura.GPU_UUID, kimura.GPU_FREE_BYTES


class RMSpropOptions(TypedDict):
    lr: float
    alpha: float
    eps: float
    momentum: float
    centered: bool
    weight_decay: float
    foreach: bool


def optimizer_options() -> RMSpropOptions:
    return dict(lr=LR, alpha=ALPHA, eps=EPS, momentum=0., centered=False,
                weight_decay=0., foreach=False)


def fit_counts() -> Counts:
    return Counts(real_blocks=0, null_words=0,
                  optimizer_updates=EPOCHS * ((TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE),
                  forward_rows=EPOCHS * TRAIN_ROWS)


def counts(fits: int, *, train: bool = True, test: bool = False) -> Counts:
    fit = fit_counts()
    return Counts(real_blocks=KAT_BLOCKS + train * TRAIN_ROWS + test * TEST_ROWS, null_words=0,
                  optimizer_updates=fits * fit['optimizer_updates'],
                  forward_rows=fits * fit['forward_rows'] + test * len(ARMS) * TEST_ROWS)


CAPS = counts(len(ARMS), test=True)


def paired_radius(rows: int) -> float:
    # Range [-1, 1], two two-sided intervals at familywise alpha .05.
    return sqrt(2 * log(80) / rows)


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'cipher': 'PRESENT-80', 'rounds': ROUNDS,
        'slots': list(SLOTS), 'fits': len(ARMS),
        'architectures': {
            'sharedm': 'historical PRESENT full-block Shared-M (present64_frontier.model)',
            'lstm': {'steps': 16, 'bits_per_step': 4, 'layers': LSTM_LAYERS, 'width': LSTM_WIDTH,
                     'readout': 'last hidden state to 64 linear logits'},
        },
        'plaintext_bits': 64, 'output_bits': 64,
        'label': 'absolute-ciphertext-with-final-whitening/MSB0',
        'sampling': 'one uniform without-replacement panel split into disjoint TRAIN and TEST',
        'key_policy': 'one OS-entropy synthetic 80-bit key, label-side only',
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'keep_tail_batch': True,
        'loss': 'mean BCE with logits over all 64 bits', 'dtype': 'FP32',
        'amp': False, 'tf32': False, 'grad_clip': None,
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'selection': 'final epoch only; no DEV',
        'test_admission': 'after both final checkpoints are written, SHA-verified and reloaded',
        'prediction': 'logits >= 0; ties predict 1',
        'groups': 'MSB0 output bit index modulo 4',
        'constant': 'TRAIN bitwise majority (ties 0); BCE uses TRAIN Jeffreys frequencies',
        'paired': {'contrast': 'Shared-M minus LSTM', 'metrics': ['overall', 'group0'],
                   'method': 'Hoeffding-Bonferroni', 'alpha': .05, 'family': 2,
                   'unit': 'plaintext', 'range': [-1, 1],
                   # Canonical config comparison is independent of libm rounding.
                   'radius': round(paired_radius(TEST_ROWS), 15)},
        'kat_real_blocks': KAT_BLOCKS, 'count_caps': dict(counts(len(ARMS), test=True)),
        'updates_per_fit': fit_counts()['optimizer_updates'],
        'train_presentations_per_fit': fit_counts()['forward_rows'],
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID,
        'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES, 'retry_count': 0,
    }
