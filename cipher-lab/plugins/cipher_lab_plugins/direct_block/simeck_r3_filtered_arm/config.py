"""Frozen recipe, per-fit batch counts and admission ceilings. Stdlib only."""
from __future__ import annotations

from collections.abc import Mapping

from ..simeck_r3_predicted_pair import config as base

KEY_ARCHIVE_ENV, KEY_ARCHIVE_SHA_ENV = base.KEY_ARCHIVE_ENV, base.KEY_ARCHIVE_SHA_ENV
MODEL_ARCHIVE_ENV = base.MODEL_ARCHIVE_ENV
optimizer_options = base.optimizer_options

METHOD = 'direct-block-simeck-r3-filtered-arm-v1'
RUN_ID = 'innovation2-simeck-r3-filtered-arm-20261213'
SOURCE_PIN_ENV = 'SIMECK_R3_FILTERED_ARM_SOURCE_SHA256'
CIPHER, DIFFERENCE, ANCHOR_ROUND = base.CIPHER, base.DIFFERENCE, base.ANCHOR_ROUND
D_ROUNDS = (12, 16)
KEY_IDS = base.KEY_IDS
FILTER_ARM = 'predicted-correct'
ANCHOR_ARMS = ('true', 'predicted', FILTER_ARM)
SLOTS = tuple(f'{key}-d{d}-{arm}' for key in KEY_IDS for d in D_ROUNDS for arm in ANCHOR_ARMS)
PAIRED = (('predicted', 'true'), (FILTER_ARM, 'predicted'), (FILTER_ARM, 'true'))
CI_FAMILY = len(KEY_IDS) * len(D_ROUNDS) * (len(ANCHOR_ARMS) + len(PAIRED))
EPOCHS, BATCH_SIZE, CHUNK_ROWS = base.EPOCHS, base.BATCH_SIZE, base.CHUNK_ROWS
SPLIT_ROWS = {'train': base.TRAIN_ROWS, 'dev': base.DEV_ROWS, 'test': base.TEST_ROWS}
SPLIT_SEED, DOMAIN = base.SPLIT_SEED, base.DOMAIN  # Same TRAIN and TEST panels as the old run.
INIT_SEED, ORDER_SEED = base.INIT_SEED, base.ORDER_SEED
PARAMETERS, INPUT_BITS = base.PARAMETERS, base.INPUT_BITS
KAT_BLOCK_LIMIT = base.KAT_BLOCK_LIMIT
GPU_PHYSICAL_INDEX = 0
GPU_UUID = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
GPU_DEVICE, GPU_FREE_BYTES = base.GPU_DEVICE, base.GPU_FREE_BYTES
CUBLAS_WORKSPACE_CONFIG = base.CUBLAS_WORKSPACE_CONFIG
WALL_SECONDS, CPU_SECONDS = base.WALL_SECONDS, base.CPU_SECONDS
KEY_WALL_SECONDS, KEY_CPU_SECONDS = base.KEY_WALL_SECONDS, base.KEY_CPU_SECONDS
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
        'design': 'A - independent frozen config',
        'd_rounds': list(D_ROUNDS), 'anchor_arms': list(ANCHOR_ARMS), 'control_arms': [],
        'anchor_round': ANCHOR_ROUND, 'difference': DIFFERENCE,
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'chunk_rows': CHUNK_ROWS,
        'sampling': 'fixed SHAKE plaintext anchors, masks and labels per split, shared across arms',
        'label': ('balanced before filtering; positives use the fixed R3 XOR difference; '
                  'negative masks exclude zero and the positive difference'),
        'anchors': {'true': 'actual R3', 'predicted': 'frozen R3 output including errors',
                    FILTER_ARM: 'same as predicted, with TRAIN-only whole-block exact matching'},
        'train_filter': {'arm': FILTER_ARM, 'split': 'train',
                         'condition': 'packed predicted R3 == packed true R3 (all 64 bits)',
                         'uses_labels': False, 'replacement': False,
                         'audited_count': 'filtered_train_rows'},
        'predictor': {'source_sha256': base.PREDICTOR_SOURCE_SHA256,
                      'archive_env': MODEL_ARCHIVE_ENV,
                      'slots': [f'simeck-r3-{key}' for key in KEY_IDS],
                      'threshold': 'raw logit >= 0', 'packing': 'MSB0 64-bit words'},
        'pair': '[A, A XOR mask] continued from R3 through round 3+d',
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
        'test_admission': 'global, after all 12 weights pass strict restore and DEV is validated',
        'paired': {'metric': 'pair classification accuracy', 'contrasts': [list(p) for p in PAIRED],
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
    }
