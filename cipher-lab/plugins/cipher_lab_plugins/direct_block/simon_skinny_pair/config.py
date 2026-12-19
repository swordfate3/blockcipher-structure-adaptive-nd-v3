"""Frozen SIMON R3+12 / SKINNY R1+7 three-arm predicted-pair recipe.

Standard library only: the CLI ``check`` path imports this module without Torch
or NumPy, and every public constant is detached from private archive locations.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

METHOD = 'direct-block-simon-skinny-pair-v1'
RUN_ID = 'innovation2-simon3-d12-skinny1-d7-5m-20261219'
SOURCE_PIN_ENV = 'SIMON_SKINNY_PAIR_SOURCE_SHA256'

KEY_ARCHIVE_ENV = 'ROUTED64_KEY_ARCHIVE'
KEY_ARCHIVE_SHA_ENV = 'ROUTED64_KEY_ARCHIVE_SHA256'
KEY_ARCHIVE_SHA256 = '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'
KEY_ARCHIVE_BYTES = 80

SIMON_MODEL_ARCHIVE_ENV = 'SIMON_R3_PREDICTOR_MODEL_ARCHIVE'
SIMON_PREDICTOR_BYTES = 16_534_281
SIMON_PREDICTOR_SHA256 = {
    'k01': '6dd67f386cc3269aee152faa3b8e9d21ddaf8ee059b2cea44357143a947b896a',
    'k02': 'f8ed179eeee7031e922e6936964082421253454277701a4f9b404782da0b0b61',
}
SIMON_R3_PREDICTOR_SOURCE_SHA256 = (
    '30c5168f510d51f6b169236033f083ae53fbda07c69b1d15e1f05f8c3b2566a5')
SIMON_R3_WIRING_SHA256 = (
    '7a3532049f6e050f2ed89cc78f918339193f5504e85ff8684a56638a93a07ae0')
SIMON_R3_CHECKPOINT_IDENTITY = {
    'k01': 'direct-block-routed64-r3-v1/simon-r3-k01',
    'k02': 'direct-block-routed64-r3-v1/simon-r3-k02',
}
SIMON_R3_PREDICTOR_PARAMETERS = 4_131_364
SIMON_R3_READOUT = 'head(hidden[-1] + last routed token residual)'
# 旧 R3 批次源闭包里的实际执行文件；checkpoint literal 不含来源，须在本插件核验。
SIMON_R3_LEGACY_MODEL_FILE_SHA256 = (
    'cda7c3ce02180d1baf980014ddae9702a1cdca12d6a88d88ee63da354263fd85')
SIMON_R3_LEGACY_GEOMETRY_FILE_SHA256 = (
    '1d6aeb1c6855cfa428ee152069f7cbe97bdccb3c5971b4a93133dd653c9cc3f8')
SIMON_R3_LEGACY_CONFIG_FILE_SHA256 = (
    'cf4fe259307525d813e22e3dece543ef1e8957821b27b7a1b92648b0264b8f48')

SKINNY_MODEL_ARCHIVE_ENV = 'SKINNY_R1_PREDICTOR_MODEL_ARCHIVE'
SKINNY_R1_PREDICTOR_BYTES = 4_439_045
SKINNY_R1_PREDICTOR_SHA256 = {
    'k01': '1ecec772f410ba49e9ad7e517dc776739a7adfa678e45f43066f7be638354cfc',
    'k02': 'e2efbc54238471f038c9846ebb8a9ee709a82af71ab9111310cd49c5dd2b3112',
}
# The completion-batch training source pin; never replaced by this batch's pin.
SKINNY_R1_PREDICTOR_SOURCE_SHA256 = (
    '416a53149b85e46dbc888dcd7519d9b08d540fea9985944bf79d5a71414a1fbe')
SKINNY_R1_PREDICTOR_PARAMETERS = 1_108_864

class CipherSpec(TypedDict):
    variant: str
    anchor_round: int
    d: int
    endpoint_round: int
    suffix_round_range: tuple[int, int]
    difference: int
    key_bytes: int
    key_ranges: dict[str, tuple[int, int]]


class CellSpec(CipherSpec):
    cipher: str
    key_id: str


CIPHERS = ('simon', 'skinny')
KEY_IDS = ('k01', 'k02')
CIPHER_SPECS: dict[str, CipherSpec] = {
    'simon': {
        'variant': 'SIMON64/128',
        'anchor_round': 3,
        'd': 12,
        'endpoint_round': 15,
        'suffix_round_range': (3, 15),
        'difference': 0x40,
        'key_bytes': 16,
        'key_ranges': {'k01': (0, 16), 'k02': (16, 32)},
    },
    'skinny': {
        'variant': 'SKINNY-64/64',
        'anchor_round': 1,
        'd': 7,
        'endpoint_round': 8,
        'suffix_round_range': (1, 8),
        'difference': 0x2000,
        'key_bytes': 8,
        'key_ranges': {'k01': (32, 40), 'k02': (40, 48)},
    },
}

CELL_IDS = tuple(
    f'{cipher}-r{CIPHER_SPECS[cipher]["d"]}-{key_id}'
    for cipher in CIPHERS for key_id in KEY_IDS
)
CELL_SPECS: dict[str, CellSpec] = {}
for _cipher in CIPHERS:
    for _key_id in KEY_IDS:
        _cell = f'{_cipher}-r{CIPHER_SPECS[_cipher]["d"]}-{_key_id}'
        _spec = CIPHER_SPECS[_cipher]
        CELL_SPECS[_cell] = {
            'cipher': _cipher, 'key_id': _key_id,
            'variant': _spec['variant'], 'anchor_round': _spec['anchor_round'],
            'd': _spec['d'], 'endpoint_round': _spec['endpoint_round'],
            'suffix_round_range': _spec['suffix_round_range'],
            'difference': _spec['difference'], 'key_bytes': _spec['key_bytes'],
            'key_ranges': dict(_spec['key_ranges']),
        }

ANCHOR_ARMS = ('true', 'predicted', 'predicted-correct')
CONTROL_ARMS: tuple[str, ...] = ()
FILTER_ARM = 'predicted-correct'
SLOTS = tuple(f'{cell}-{arm}' for cell in CELL_IDS for arm in ANCHOR_ARMS)
SLOT_META = {
    f'{cell}-{arm}': (cell, arm) for cell in CELL_IDS for arm in ANCHOR_ARMS
}
PAIRED = (
    ('predicted', 'true'),
    (FILTER_ARM, 'predicted'),
    (FILTER_ARM, 'true'),
)
# Two algorithms x two keys x (three arms + three paired contrasts) = 24.
CI_FAMILY = len(CIPHERS) * len(KEY_IDS) * (len(ANCHOR_ARMS) + len(PAIRED))
CI_ENDPOINTS = tuple(CIPHER_SPECS[cipher]['d'] for cipher in CIPHERS)

EPOCHS, BATCH_SIZE, CHUNK_ROWS = 20, 256, 65_536
SPLIT_ROWS = {'train': 5_000_000, 'dev': 8_192, 'test': 262_144}
SPLIT_SEED, DOMAIN = 20261219, 'cipher-lab/simon-skinny-pair/v1'
INIT_SEED, ORDER_SEED = 73, 20261201
PARAMETERS, INPUT_BITS = 85_025, 128
# Per cipher: two full public KAT blocks plus four public points x
# (anchor, complete endpoint prefix, half-open suffix). 2 * (2 + 3 * 4) = 28.
KAT_BLOCK_LIMIT = 28
GPU_PHYSICAL_INDEX = 0
GPU_DEVICE = 'cuda:0'
GPU_UUID = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
GPU_FREE_BYTES = 25_165_824_000
GPU_UTILIZATION_MAX_PERCENT = 30
CUBLAS_WORKSPACE_CONFIG = ':16:8'
WALL_SECONDS = CPU_SECONDS = 72 * 3600
KEY_WALL_SECONDS = KEY_CPU_SECONDS = WALL_SECONDS
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = 8 * 2**30, 512 * 2**20, 16 * 2**20


class Counts(TypedDict):
    real_blocks: int
    null_words: int
    optimizer_updates: int
    forward_rows: int


class RMSpropOptions(TypedDict):
    lr: float
    alpha: float
    eps: float
    momentum: float
    centered: bool
    weight_decay: float
    foreach: bool


def optimizer_options() -> RMSpropOptions:
    return dict(lr=.001, alpha=.9, eps=1e-7, momentum=0., centered=False,
                weight_decay=0., foreach=False)


def steps_per_fit(train_rows: int) -> int:
    return EPOCHS * ((train_rows + BATCH_SIZE - 1) // BATCH_SIZE)


def cell_slots(cell: str) -> tuple[str, ...]:
    if cell not in CELL_SPECS:
        raise ValueError('unknown cell')
    return tuple(f'{cell}-{arm}' for arm in ANCHOR_ARMS)


def accounting(by_cell: Mapping[str, Mapping[str, int]], *, kat_blocks: int
               ) -> tuple[dict[str, int], Counts]:
    """Derive work and Meter expectations from the supplied per-cell TRAIN rows."""
    fits = [counts[arm] for counts in by_cell.values() for arm in ANCHOR_ARMS]
    train_pairs = sum(fits)
    dev_pairs, test_pairs = (len(fits) * SPLIT_ROWS[split] for split in ('dev', 'test'))
    anchor_rows = len(by_cell) * sum(SPLIT_ROWS.values())
    work = {
        'fits': len(fits), 'train_presentations': EPOCHS * train_pairs,
        'dev_forward_pairs': dev_pairs, 'test_forward_pairs': test_pairs,
        'anchor_blocks': anchor_rows, 'predictor_rows': anchor_rows,
        'suffix_blocks': 2 * (train_pairs + dev_pairs + test_pairs), 'kat_blocks': kat_blocks,
    }
    counts = Counts(
        real_blocks=anchor_rows + work['suffix_blocks'] + kat_blocks,
        null_words=0, optimizer_updates=sum(steps_per_fit(rows) for rows in fits),
        forward_rows=(work['train_presentations'] + dev_pairs + test_pairs + anchor_rows),
    )
    return work, counts


def _unfiltered_cap() -> tuple[dict[str, int], Counts]:
    return accounting(
        {cell: dict.fromkeys(ANCHOR_ARMS, SPLIT_ROWS['train']) for cell in CELL_IDS},
        kat_blocks=KAT_BLOCK_LIMIT,
    )


def work_caps() -> dict[str, int]:
    return _unfiltered_cap()[0]


def count_caps() -> Counts:
    return _unfiltered_cap()[1]


CAPS = count_caps()


def recipe() -> dict[str, object]:
    simon = CIPHER_SPECS['simon']
    skinny = CIPHER_SPECS['skinny']
    cells = {
        cell: {
            'cipher': spec['cipher'], 'key_id': spec['key_id'],
            'anchor_round': spec['anchor_round'], 'd': spec['d'],
            'endpoint_round': spec['endpoint_round'],
            'suffix_round_range': list(spec['suffix_round_range']),
            'difference': spec['difference'],
            'slots': list(cell_slots(cell)),
        }
        for cell, spec in CELL_SPECS.items()
    }
    return {
        'method': METHOD, 'run_id': RUN_ID, 'source_pin_env': SOURCE_PIN_ENV,
        'ciphers': {
            'simon': {
                'variant': 'SIMON64/128', 'anchor_round': 3, 'd_rounds': [12],
                'suffix_round_range': list(simon['suffix_round_range']),
                'difference': simon['difference'], 'key_bytes': 16,
            },
            'skinny': {
                'variant': 'SKINNY-64/64', 'anchor_round': 1, 'd_rounds': [7],
                'suffix_round_range': list(skinny['suffix_round_range']),
                'difference': skinny['difference'], 'key_bytes': 8,
            },
        },
        'slots': list(SLOTS), 'key_ids': list(KEY_IDS), 'key_cells': list(CELL_IDS),
        'cells': cells,
        'design': ('SIMON64/128 R3+12 and SKINNY-64/64 R1+7 state-pair suffix, '
                   'three arms per algorithm-key cell'),
        'anchor_arms': list(ANCHOR_ARMS), 'control_arms': [],
        'anchor_round': {'simon': 3, 'skinny': 1},
        'difference': {'simon': simon['difference'], 'skinny': skinny['difference']},
        'd_rounds': {'simon': [12], 'skinny': [7]},
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'chunk_rows': CHUNK_ROWS,
        'sampling': ('fixed SHAKE plaintext anchors, masks and labels per cipher+split, '
                     'shared across arms; positive fixed delta and negative masks exclude '
                     'zero and the positive delta'),
        'label': ('balanced before filtering; positives use each cipher state XOR difference; '
                  'negatives exclude zero and that positive difference'),
        'anchors': {
            'true': 'actual anchor state: SIMON R3 or SKINNY R1',
            'predicted': 'frozen per-algorithm predictor output including errors',
            FILTER_ARM: 'same as predicted, with TRAIN-only whole-block exact matching',
        },
        'train_filter': {
            'arm': FILTER_ARM, 'split': 'train',
            'condition': 'packed predicted anchor == packed true anchor (all 64 bits)',
            'uses_labels': False, 'replacement': False,
            'audited_count': 'filtered_train_rows',
        },
        'key_archive': {
            'id': 'routed64-v1', 'bytes': KEY_ARCHIVE_BYTES, 'sha256': KEY_ARCHIVE_SHA256,
            'archive_env': KEY_ARCHIVE_ENV, 'sha256_env': KEY_ARCHIVE_SHA_ENV,
            'ranges': {
                'simon': {'k01': [0, 16], 'k02': [16, 32]},
                'skinny': {'k01': [32, 40], 'k02': [40, 48]},
            },
            'key_bytes': {'simon': 16, 'skinny': 8},
        },
        'predictors': {
            'simon': {
                'archive_env': SIMON_MODEL_ARCHIVE_ENV,
                'slots': ['simon-r3-k01', 'simon-r3-k02'],
                'archive_bytes': SIMON_PREDICTOR_BYTES,
                'archive_sha256': dict(SIMON_PREDICTOR_SHA256),
                'checkpoint_identity': dict(SIMON_R3_CHECKPOINT_IDENTITY),
                'parameters': SIMON_R3_PREDICTOR_PARAMETERS,
                'source_closure_sha256': SIMON_R3_PREDICTOR_SOURCE_SHA256,
                'wiring_sha256': SIMON_R3_WIRING_SHA256,
                'binding': ('legacy checkpoint literal carries no source SHA; caller pins '
                            'old source closure and wiring and validates old model structure '
                            'before strict restore'),
                'loader': ('routed64_frontier.model.build(\'simon\', 3, 73) + '
                           'cube_compare.checkpoint.restore(weights_only=True)'),
                'architecture': {
                    'lstm_layers': 2, 'lstm_width': 300, 'dropout': 0, 'rounds': 3,
                    'lanes': 2, 'parameters': SIMON_R3_PREDICTOR_PARAMETERS,
                    'readout': SIMON_R3_READOUT,
                },
                'device': 'cpu', 'weights_only': True, 'frozen': True,
                'input_bits': 64, 'threshold': 'raw logit >= 0',
                'packing': 'MSB0 64-bit words',
            },
            'skinny': {
                'archive_env': SKINNY_MODEL_ARCHIVE_ENV,
                'slots': ['skinny-r1-k01', 'skinny-r1-k02'],
                'archive_bytes': SKINNY_R1_PREDICTOR_BYTES,
                'archive_sha256': dict(SKINNY_R1_PREDICTOR_SHA256),
                'parameters': SKINNY_R1_PREDICTOR_PARAMETERS,
                'descriptor': ('direct-block-routed64-completion-v1/'
                               'checkpoint-v1/<descriptor SHA256>'),
                'source_sha256': SKINNY_R1_PREDICTOR_SOURCE_SHA256,
                'loader': ('routed64_completion.runtime.load_predictor(raw, cpu, '
                           'slot=..., key_sha256=..., source_sha256=old pin)'),
                'architecture': {
                    'lstm_layers': 2, 'lstm_width': 300, 'dropout': 0,
                    'round_blocks': 1, 'lanes': 4, 'tokens': 16,
                    'parameters': SKINNY_R1_PREDICTOR_PARAMETERS,
                    'readout': 'head(hidden[-1]); no residual',
                },
                'device': 'cpu', 'weights_only': True, 'frozen': True,
                'input_bits': 64, 'threshold': 'raw logit >= 0',
                'packing': 'MSB0 64-bit words',
            },
        },
        'state_encoding': ('MSB0 packed uint64 in canonical cipher word order; '
                           'SIMON high-X/low-Y uint32; SKINNY row-major nibbles'),
        'pair': ('[A, A XOR mask] continued over zero-based half-open SIMON [3,15) '
                 'and SKINNY [1,8)'),
        'suffix_round_ranges': {'simon': [3, 15], 'skinny': [1, 8]},
        'classifier_input': 'FP32 [N,128], left block then right block in MSB0 order',
        'architecture': 'WordResNet(2)', 'parameters': PARAMETERS, 'input_bits': INPUT_BITS,
        'fits': len(SLOTS), 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'init_seed': INIT_SEED, 'order_seed': ORDER_SEED,
        'order': 'shared full TRAIN permutation projected onto retained rows in the filtered arm',
        'optimizer': {'name': 'RMSprop', **optimizer_options()}, 'grad_clip': None,
        'loss': 'mean BCE with logits', 'dtype': 'FP32', 'amp': False, 'tf32': False,
        'deterministic': True, 'cublas_workspace_config': CUBLAS_WORKSPACE_CONFIG,
        'prediction': 'logits >= 0; ties predict 1',
        'selection': 'fixed final epoch strict restore',
        'retry_count': 0, 'dev_selections': 0,
        'test_admission': (f'global, after all {len(SLOTS)} weights pass strict restore '
                           'and DEV is validated'),
        'paired': {
            'metric': 'pair classification accuracy',
            'contrasts': [list(contrast) for contrast in PAIRED],
            'aggregate_schema': 2,
            'joint_correctness': ('labels 0/1 x cells 000..111 in anchor_arms order; '
                                  '1=correct'),
            'family': CI_FAMILY, 'alpha': .05,
            'method': 'simultaneous two-sided Hoeffding with Bonferroni correction',
        },
        'count_caps': dict(count_caps()), 'work_caps': work_caps(),
        'train_presentations_expected': 'epochs times actual audited rows per fit',
        'updates_per_fit_cap': steps_per_fit(SPLIT_ROWS['train']),
        'kat_blocks_limit': KAT_BLOCK_LIMIT,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'key_wall_seconds': KEY_WALL_SECONDS, 'key_cpu_seconds': KEY_CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID,
        'physical_gpu_index': GPU_PHYSICAL_INDEX, 'gpu_free_bytes_min': GPU_FREE_BYTES,
        'gpu_utilization_max_percent': GPU_UTILIZATION_MAX_PERCENT,
        'historical_baseline': {
            'run_id': 'innovation2-direct-boundary-20261216',
            'protocol': 'plaintext direct-round boundary scan',
            'paired_with_this_run': False,
            'boundary_bracketed': False,
        },
        'claim_scope': ('fixed reduced-round keys/panels/models only; candidate SIMON R3+12 '
                        'and SKINNY R1+7; r13/r9 boundary not confirmed; no full-cipher '
                        'inference'),
    }
