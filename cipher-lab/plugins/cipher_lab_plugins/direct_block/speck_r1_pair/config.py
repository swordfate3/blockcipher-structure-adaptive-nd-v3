"""Frozen recipe, per-fit batch counts and admission ceilings. Stdlib only."""
from __future__ import annotations

from collections.abc import Mapping

from ..simeck_r3_predicted_pair import config as base

KEY_ARCHIVE_ENV = 'ROUTED64_KEY_ARCHIVE'
KEY_ARCHIVE_SHA_ENV = 'ROUTED64_KEY_ARCHIVE_SHA256'
KEY_ARCHIVE_SHA256 = '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'
MODEL_ARCHIVE_ENV = 'SPECK_R1_PREDICTOR_MODEL_ARCHIVE'
PREDICTOR_SOURCE_SHA256 = base.PREDICTOR_SOURCE_SHA256
PREDICTOR_BYTES = 4_429_445
PREDICTOR_SHA256 = {
    'k01': '6cb87e2fade1ba6ad351b5552f054781796b2cebb9a8479f276bc72e4bc0de57',
    'k02': '954038a6d11f4481494213a8f17c3dd396c9e84c00bb35e85eb28f671f33af42',
}
optimizer_options = base.optimizer_options

METHOD = 'direct-block-speck-r1-pair-v1'
RUN_ID = 'innovation2-speck-r1-d7-5m-20261218'
SOURCE_PIN_ENV = 'SPECK_R1_PAIR_SOURCE_SHA256'
CIPHER, DIFFERENCE, ANCHOR_ROUND = 'speck', 0x0000008080000000, 1
D_ROUNDS = (7,)
KEY_IDS = base.KEY_IDS
FILTER_ARM = 'predicted-correct'
ANCHOR_ARMS = ('true', 'predicted', FILTER_ARM)
SLOTS = tuple(f'{key}-d{d}-{arm}' for key in KEY_IDS for d in D_ROUNDS for arm in ANCHOR_ARMS)
PAIRED = (('predicted', 'true'), (FILTER_ARM, 'predicted'), (FILTER_ARM, 'true'))
CI_FAMILY = len(KEY_IDS) * len(D_ROUNDS) * (len(ANCHOR_ARMS) + len(PAIRED))
EPOCHS, BATCH_SIZE, CHUNK_ROWS = base.EPOCHS, base.BATCH_SIZE, base.CHUNK_ROWS
SPLIT_ROWS = {'train': 5_000_000, 'dev': 8192, 'test': 262_144}
SPLIT_SEED, DOMAIN = 20261218, 'cipher-lab/speck-r1-pair/v1'
INIT_SEED, ORDER_SEED = base.INIT_SEED, base.ORDER_SEED
PARAMETERS, INPUT_BITS = base.PARAMETERS, base.INPUT_BITS
# Two full 27-round KAT paths, four public R1 anchors, four complete R8
# prefixes, four [1,8) continuations. Each actual block call is charged separately.
KAT_BLOCK_LIMIT = 14
GPU_PHYSICAL_INDEX = 0
GPU_UUID = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
GPU_DEVICE = 'cuda:0'
GPU_FREE_BYTES = base.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = base.CUBLAS_WORKSPACE_CONFIG
WALL_SECONDS = CPU_SECONDS = 72 * 3600
KEY_WALL_SECONDS = KEY_CPU_SECONDS = WALL_SECONDS
GPU_UTILIZATION_MAX_PERCENT = 30
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = base.RSS_BYTES, base.OUTPUT_BYTES, base.CHECKPOINT_BYTES


def steps_per_fit(train_rows: int) -> int:
    return EPOCHS * ((train_rows + BATCH_SIZE - 1) // BATCH_SIZE)


def accounting(by_key: Mapping[str, Mapping[str, int]], *, kat_blocks: int
               ) -> tuple[dict[str, int], base.Counts]:
    """Derive work and Meter expectations from the supplied per-key TRAIN row receipts."""
    fits = [counts[arm] for counts in by_key.values() for _ in D_ROUNDS for arm in ANCHOR_ARMS]
    train_pairs = sum(fits)
    dev_pairs, test_pairs = (len(fits) * SPLIT_ROWS[split] for split in ('dev', 'test'))
    anchor_rows = len(by_key) * sum(SPLIT_ROWS.values())
    work = {
        'fits': len(fits), 'train_presentations': EPOCHS * train_pairs,
        'dev_forward_pairs': dev_pairs, 'test_forward_pairs': test_pairs,
        'anchor_blocks': anchor_rows, 'predictor_rows': anchor_rows,
        'suffix_blocks': 2 * (train_pairs + dev_pairs + test_pairs), 'kat_blocks': kat_blocks,
    }
    counts = base.Counts(
        real_blocks=anchor_rows + work['suffix_blocks'] + kat_blocks,
        null_words=0, optimizer_updates=sum(steps_per_fit(rows) for rows in fits),
        forward_rows=work['train_presentations'] + dev_pairs + test_pairs + anchor_rows,
    )
    return work, counts


def _unfiltered_cap() -> tuple[dict[str, int], base.Counts]:
    return accounting({key: dict.fromkeys(ANCHOR_ARMS, SPLIT_ROWS['train']) for key in KEY_IDS},
                      kat_blocks=KAT_BLOCK_LIMIT)


def work_caps() -> dict[str, int]:
    return _unfiltered_cap()[0]


def count_caps() -> base.Counts:
    return _unfiltered_cap()[1]


CAPS = count_caps()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'source_pin_env': SOURCE_PIN_ENV,
        'cipher': CIPHER, 'slots': list(SLOTS), 'key_ids': list(KEY_IDS),
        'design': 'SPECK64/128 R1 + seven-round state-pair suffix, three arms per key',
        'd_rounds': list(D_ROUNDS), 'anchor_arms': list(ANCHOR_ARMS), 'control_arms': [],
        'anchor_round': ANCHOR_ROUND, 'difference': DIFFERENCE,
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'chunk_rows': CHUNK_ROWS,
        'sampling': 'fixed SHAKE plaintext anchors, masks and labels per split, shared across arms',
        'label': ('balanced before filtering; positives use the fixed R1 XOR difference; '
                  'negative masks exclude zero and the positive difference'),
        'anchors': {'true': 'actual R1', 'predicted': 'frozen R1 output including errors',
                    FILTER_ARM: 'same as predicted, with TRAIN-only whole-block exact matching'},
        'train_filter': {'arm': FILTER_ARM, 'split': 'train',
                         'condition': 'packed predicted R1 == packed true R1 (all 64 bits)',
                         'uses_labels': False, 'replacement': False,
                         'audited_count': 'filtered_train_rows'},
        'key_archive': {'id': 'routed64-v1', 'bytes': 80, 'sha256': KEY_ARCHIVE_SHA256,
                        'archive_env': KEY_ARCHIVE_ENV, 'sha256_env': KEY_ARCHIVE_SHA_ENV,
                        'speck_byte_range': [48, 80], 'key_bytes': 16},
        'predictor': {'source_sha256': PREDICTOR_SOURCE_SHA256,
                      'archive_env': MODEL_ARCHIVE_ENV,
                      'slots': [f'speck-r1-{key}' for key in KEY_IDS],
                      'archive_bytes': PREDICTOR_BYTES, 'archive_sha256': dict(PREDICTOR_SHA256),
                      'descriptor': ('direct-block-routed64-completion-v1/'
                                     'checkpoint-v1/<descriptor SHA256>'),
                      'architecture': {'lstm_layers': 2, 'lstm_width': 300, 'dropout': 0,
                                       'round_blocks': 1, 'parameters': 1_106_464,
                                       'readout': 'head(hidden[-1])'},
                      'device': 'cpu', 'weights_only': True, 'frozen': True,
                      'input_bits': 64, 'threshold': 'raw logit >= 0',
                      'packing': 'MSB0 64-bit words'},
        'state_encoding': 'high-X/low-Y uint32; ROR8/ROL3; low-word-first key schedule',
        'pair': '[A, A XOR mask] continued over zero-based half-open [1,8)',
        'suffix_round_range': [1, 8],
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
        'paired': {'metric': 'pair classification accuracy', 'contrasts': [list(p) for p in PAIRED],
                   'aggregate_schema': 2,
                   'joint_correctness': ('labels 0/1 x cells 000..111 in anchor_arms order; '
                                         '1=correct'),
                   'family': CI_FAMILY, 'alpha': .05,
                   'method': 'simultaneous two-sided Hoeffding with Bonferroni correction'},
        'count_caps': dict(count_caps()), 'work_caps': work_caps(),
        'train_presentations_expected': 'epochs times actual audited rows per fit',
        'updates_per_fit_cap': steps_per_fit(SPLIT_ROWS['train']),
        'kat_blocks_limit': KAT_BLOCK_LIMIT,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'key_wall_seconds': KEY_WALL_SECONDS, 'key_cpu_seconds': KEY_CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID,
        'physical_gpu_index': GPU_PHYSICAL_INDEX, 'gpu_free_bytes_min': GPU_FREE_BYTES,
        'gpu_utilization_max_percent': GPU_UTILIZATION_MAX_PERCENT,
        'historical_baseline': {'run_id': 'innovation2-direct-boundary-20261216',
                                'correct': {'k01': 131072, 'k02': 131002},
                                'rows': 262144, 'paired_with_this_run': False},
        'claim_scope': 'fixed reduced-round keys/panels/models only; no full-cipher inference',
    }
