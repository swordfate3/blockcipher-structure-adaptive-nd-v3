"""Frozen recipe for the five-cipher comparison. Stdlib only."""
from __future__ import annotations

from typing import TypedDict

METHOD = 'direct-block-cross-structure-state-pair-v1'
RUN_ID = 'innovation2-cross-structure-state-pair-20261209'
SOURCE_PIN_ENV = 'CROSS_STRUCTURE_STATE_PAIR_SOURCE_SHA256'

CIPHERS = ('simon', 'skinny', 'simeck', 'speck', 'cham')
ROUNDS = (7, 10)
SLOTS = tuple(f'{cipher}-c{rounds}' for cipher in CIPHERS for rounds in ROUNDS)
DOMAIN = 'cipher-lab/cross-structure-state-pair/v1'
SPLIT_SEED = 20261209
SPLIT_ROWS = {'train': 500_000, 'dev': 8192, 'test': 65_536}
CHUNK_ROWS = 65_536
DIFFERENCES = {
    'simon': 0x40, 'skinny': 0x2000, 'simeck': 0x40,
    'speck': 0x0000008080000000, 'cham': 0x8000400000000000,
}
CI_FAMILY = 15
EPOCHS, BATCH_SIZE = 20, 256
INIT_SEED, ORDER_SEED = 73, 20261201
PARAMETERS, INPUT_BITS = 85_025, 128

WALL_SECONDS, CPU_SECONDS = 21_600, 86_400
CIPHER_WALL_SECONDS, CIPHER_CPU_SECONDS = 4320, 17_280
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = 8 * 2**30, 512 * 2**20, 16 * 2**20
GPU_PHYSICAL_INDEX, GPU_DEVICE = 1, 'cuda:0'
GPU_UUID = 'GPU-f80e8056-5b1a-a0c7-9b34-fb86b20206d5'
GPU_FREE_BYTES = 16 * 2**30
CUBLAS_WORKSPACE_CONFIG = ':16:8'
# Static admission limit. Each receipt must still match the pinned provider's
# exact per-cipher KAT_BLOCKS count.
KAT_BLOCK_LIMIT = 24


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
    return EPOCHS * ((SPLIT_ROWS['train'] + BATCH_SIZE - 1) // BATCH_SIZE)


def work_caps() -> dict[str, int]:
    return {
        'fits': len(SLOTS),
        'train_presentations': len(SLOTS) * EPOCHS * SPLIT_ROWS['train'],
        'dev_forward_pairs': len(SLOTS) * SPLIT_ROWS['dev'],
        'test_forward_pairs': len(SLOTS) * SPLIT_ROWS['test'],
        'suffix_endpoints': 2 * len(SLOTS) * sum(SPLIT_ROWS.values()),
        'kat_blocks': KAT_BLOCK_LIMIT * len(CIPHERS),
    }


def count_caps() -> Counts:
    work = work_caps()
    return Counts(
        real_blocks=work['suffix_endpoints'] + work['kat_blocks'],
        null_words=0,
        optimizer_updates=work['fits'] * steps_per_fit(),
        forward_rows=sum(work[name] for name in (
            'train_presentations', 'dev_forward_pairs', 'test_forward_pairs')),
    )


CAPS = count_caps()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'source_pin_env': SOURCE_PIN_ENV,
        'ciphers': list(CIPHERS), 'slots': list(SLOTS), 'rounds': list(ROUNDS),
        'anchor_rounds': 3, 'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED,
        'domain': DOMAIN, 'chunk_rows': CHUNK_ROWS, 'differences': dict(DIFFERENCES),
        'state_encoding': 'packed unsigned 64-bit MSB0 in canonical cipher word order',
        'sampling': 'uniform R3 anchors with both arms sharing each ordered panel',
        'label': ('balanced hard labels; positive uses the fixed R3 state XOR difference, '
                  'negative uses a mask distinct from zero and the positive difference'),
        'key_policy': 'one fixed synthetic key per cipher, data side only',
        'classifier_input': 'FP32 [N,128], left block then right block in MSB0 order',
        'architecture': 'WordResNet(2)', 'parameters': PARAMETERS, 'input_bits': INPUT_BITS,
        'fits': len(SLOTS), 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared SeedSequence([order_seed, zero_based_epoch])',
        'optimizer': {'name': 'RMSprop', **optimizer_options()}, 'grad_clip': None,
        'loss': 'mean BCE with logits', 'dtype': 'FP32', 'amp': False, 'tf32': False,
        'deterministic': True, 'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'prediction': 'logits >= 0; ties predict 1', 'selection': 'fixed e20 strict restore',
        'retry_count': 0, 'dev_selections': 0,
        'test_admission': 'per cipher after both e20 artifacts strictly restored and DEV valid',
        'paired': {'metric': 'pair classification accuracy', 'contrast': 'C10 minus C7',
                   'family': CI_FAMILY, 'alpha': .05,
                   'method': 'simultaneous two-sided Hoeffding with Bonferroni correction'},
        'count_caps': dict(count_caps()), 'work_caps': work_caps(),
        'updates_per_fit': steps_per_fit(), 'train_tail_rows': SPLIT_ROWS['train'] % BATCH_SIZE,
        'kat_blocks_limit_per_cipher': KAT_BLOCK_LIMIT,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'cipher_wall_seconds': CIPHER_WALL_SECONDS, 'cipher_cpu_seconds': CIPHER_CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES,
    }
