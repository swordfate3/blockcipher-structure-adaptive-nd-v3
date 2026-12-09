"""Frozen AES-128 prediction recipe and Meter caps. Stdlib only."""
from __future__ import annotations

from typing import TypedDict

RUN_ID = 'innovation2-aes128-prediction-frontier-20261209'
METHOD = 'direct-block-aes128-prediction-frontier-v1'
SOURCE_PIN_ENV = 'AES128_PREDICTION_FRONTIER_SOURCE_SHA256'

ROUNDS = (1, 2, 3, 4)
KEYS = (1, 2)
CELLS = {f'r{r}-k{k:02d}': (k, r) for r in ROUNDS for k in KEYS}
SLOTS = tuple(CELLS)
SPLIT_ROWS = {'train': 131_072, 'dev': 8192, 'test': 65_536}
SPLIT_SEED = 20261209
DOMAIN = 'cipher-lab/aes128-prediction-frontier/v1'
BLOCK_BYTES = KEY_BYTES = 16
INPUT_BITS = 8 * BLOCK_BYTES
CHUNK_ROWS = 65_536
EPOCHS, BATCH_SIZE = 20, 256
INIT_SEED, ORDER_SEED = 73, 20261201
WALL_SECONDS = 10_800
KAT_BLOCKS = 1  # One public NIST block evaluated at all six standard exits used by the gate.
CHECKPOINT_BYTES = 2**20
GPU_DEVICE, GPU_PHYSICAL_INDEX = 'cuda:0', 1


class RMSpropOptions(TypedDict):
    lr: float
    alpha: float
    eps: float
    momentum: float
    centered: bool
    weight_decay: float
    foreach: bool


class Counts(TypedDict):
    real_blocks: int
    null_words: int
    optimizer_updates: int
    forward_rows: int


def optimizer_options() -> RMSpropOptions:
    return dict(lr=.001, alpha=.9, eps=1e-7, momentum=0., centered=False,
                weight_decay=0., foreach=False)


def steps_per_fit() -> int:
    train_rows = SPLIT_ROWS['train']
    return EPOCHS * ((train_rows + BATCH_SIZE - 1) // BATCH_SIZE)


def work_caps() -> dict[str, int]:
    return {
        'fits': len(SLOTS),
        'train_presentations': len(SLOTS) * EPOCHS * SPLIT_ROWS['train'],
        'dev_forward_rows': len(SLOTS) * SPLIT_ROWS['dev'],
        'test_forward_rows': len(SLOTS) * SPLIT_ROWS['test'],
        'label_blocks': len(SLOTS) * sum(SPLIT_ROWS.values()),
    }


def count_caps(*, kat_blocks: int = 0) -> Counts:
    """Combine the prediction caps with the caller's separately fixed public KAT allowance."""
    if type(kat_blocks) is not int or kat_blocks < 0:
        raise ValueError('invalid KAT allowance')
    work = work_caps()
    return Counts(
        real_blocks=work['label_blocks'] + kat_blocks,
        null_words=0,
        optimizer_updates=work['fits'] * steps_per_fit(),
        forward_rows=sum(work[name] for name in (
            'train_presentations', 'dev_forward_rows', 'test_forward_rows')),
    )


CAPS = count_caps()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'source_pin_env': SOURCE_PIN_ENV,
        'cipher': 'AES-128', 'rounds': list(ROUNDS), 'keys': list(KEYS), 'slots': list(SLOTS),
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'sampling': ('SHAKE256 over ASCII domain, decimal seed, key slot kNN and split '
                     'joined by NUL. Distinct plaintext blocks are shared across rounds.'),
        'panel_digest': 'SHA-256 of ordered plaintext blocks in canonical AES byte order',
        'key_policy': (
            'two distinct synthetic AES-128 keys in a private 32-byte keys.bin archive; '
            'AES128_KEY_ARCHIVE absolute path and AES128_KEY_ARCHIVE_SHA256 lowercase SHA-256 pin; '
            'label-only keys retained privately until later state-pair work ends; '
            'no key content in snapshots'
        ),
        'chunk_rows': CHUNK_ROWS,
        'model_input': 'FP32 MSB0 plaintext bits', 'input_bits': INPUT_BITS,
        'label': 'uint8 MSB0 state after each full non-final round, including MixColumns',
        'architecture': 'lightweight MLP with public AES byte wiring',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'optimizer': {'name': 'RMSprop', **optimizer_options()},
        'loss': 'mean BCE with logits', 'dtype': 'FP32', 'amp': False, 'tf32': False,
        'constant': 'TRAIN bitwise majority and Jeffreys-smoothed per-bit BCE baseline',
        'accuracy_interval': {'alpha': .05, 'family': len(SLOTS), 'unit': 'plaintext row',
                              'sides': 2},
        'near_random': {'accuracy_lower': .49, 'accuracy_upper': .51, 'max_bce_gain': .005},
        'selection': 'fixed e20', 'retry_count': 0, 'dev_selections': 0,
        'test_admission': 'per slot after durable e20 checkpoint restore and valid DEV',
        'kat_blocks': KAT_BLOCKS,
        'kat_accounting': 'separate public block allowance outside prediction caps',
        'count_caps': dict(CAPS), 'work_caps': work_caps(), 'updates_per_fit': steps_per_fit(),
        'wall_seconds': WALL_SECONDS, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
    }
