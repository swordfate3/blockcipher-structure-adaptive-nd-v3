"""Frozen recipe for the SIMECK R3 predicted-anchor suffix scan. Stdlib only."""
from __future__ import annotations

from typing import TypedDict

METHOD = 'direct-block-simeck-r3-predicted-pair-v1'
RUN_ID = 'innovation2-simeck-r3-predicted-suffix-20261213'
# Pin of THIS batch's own source tree; distinct from PREDICTOR_SOURCE_SHA256, which is
# the provenance of the frozen R3 predictor this batch consumes.
SOURCE_PIN_ENV = 'SIMECK_R3_PREDICTED_PAIR_SOURCE_SHA256'
# Training source of the retained SIMECK R3 absolute-state predictor.
PREDICTOR_SOURCE_SHA256 = '416a53149b85e46dbc888dcd7519d9b08d540fea9985944bf79d5a71414a1fbe'
KEY_ARCHIVE_ENV = 'ROUTED64_COMPLETION_KEY_ARCHIVE'
KEY_ARCHIVE_SHA_ENV = 'ROUTED64_COMPLETION_KEY_ARCHIVE_SHA256'
MODEL_ARCHIVE_ENV = 'SIMECK_PREDICTOR_MODEL_ARCHIVE'
CIPHER = 'simeck'
DIFFERENCE = 0x40
D_ROUNDS = (2, 4, 6, 8, 10, 12, 14, 16)
CONTROL_D = (8, 16)
KEY_IDS = ('k01', 'k02')
ANCHOR_ARMS = ('true', 'predicted')
CONTROL_ARMS = ('plaintext', 'shuffled')
SLOTS = tuple(
    [f'{key}-d{rounds}-{arm}' for key in KEY_IDS for rounds in D_ROUNDS for arm in ANCHOR_ARMS]
    + [f'{key}-d{rounds}-{arm}' for key in KEY_IDS for rounds in CONTROL_D
       for arm in CONTROL_ARMS]
)
EPOCHS, BATCH_SIZE = 20, 256
TRAIN_ROWS, DEV_ROWS, TEST_ROWS = 500_000, 8192, 65_536
CHUNK_ROWS = 65_536
SPLIT_ROWS = {'train': TRAIN_ROWS, 'dev': DEV_ROWS, 'test': TEST_ROWS}
SPLIT_SEED = 20261213
DOMAIN = 'cipher-lab/simeck-r3-predicted-pair/v1'
INIT_SEED, ORDER_SEED = 73, 20261201
PARAMETERS, INPUT_BITS = 85_025, 128
ANCHOR_ROUND = 3
KAT_BLOCK_LIMIT = 22
# Simultaneous interval family: 16 anchor accuracies (8 d x 2 arms), 4 control
# accuracies (2 d x 2 arms) and 8 paired differences per key; both keys share one
# frozen family, so every interval is mapped with the 56-member denominator.
CI_FAMILY_PER_KEY = (len(ANCHOR_ARMS) * len(D_ROUNDS) + len(CONTROL_ARMS) * len(CONTROL_D)
                     + len(D_ROUNDS))
CI_FAMILY = CI_FAMILY_PER_KEY * len(KEY_IDS)
GPU_PHYSICAL_INDEX, GPU_DEVICE = 1, 'cuda:0'
GPU_UUID = 'GPU-f80e8056-5b1a-a0c7-9b34-fb86b20206d5'
# Matches the completed 28-slot batch: 24,000 MiB of free VRAM at admission.
GPU_FREE_BYTES = 25_165_824_000
CUBLAS_WORKSPACE_CONFIG = ':16:8'
# 40 fits at 39,080 updates each. Retain the wall ceilings and cap cumulative
# process CPU time (summed across threads) at the same limits for single-GPU training.
WALL_SECONDS = CPU_SECONDS = 172_800
KEY_WALL_SECONDS = KEY_CPU_SECONDS = 86_400
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = 8 * 2**30, 512 * 2**20, 16 * 2**20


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
    return EPOCHS * ((TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE)


def fits_per_key() -> int:
    return len(ANCHOR_ARMS) * len(D_ROUNDS) + len(CONTROL_ARMS) * len(CONTROL_D)


def work_caps() -> dict[str, int]:
    pairs = sum(SPLIT_ROWS.values())
    return {
        'fits': len(SLOTS),
        'train_presentations': len(SLOTS) * EPOCHS * TRAIN_ROWS,
        'dev_forward_pairs': len(SLOTS) * DEV_ROWS,
        'test_forward_pairs': len(SLOTS) * TEST_ROWS,
        'anchor_blocks': len(KEY_IDS) * pairs,
        'predictor_rows': len(KEY_IDS) * pairs,
        'suffix_blocks': len(KEY_IDS) * fits_per_key() * 2 * pairs,
        'kat_blocks': KAT_BLOCK_LIMIT,
    }


def count_caps() -> Counts:
    work = work_caps()
    return Counts(
        real_blocks=work['anchor_blocks'] + work['suffix_blocks'] + work['kat_blocks'],
        null_words=0,
        optimizer_updates=work['fits'] * steps_per_fit(),
        forward_rows=sum(work[name] for name in (
            'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
            'predictor_rows')),
    )


CAPS = count_caps()


def recipe() -> dict[str, object]:
    return {
        'method': METHOD, 'run_id': RUN_ID, 'source_pin_env': SOURCE_PIN_ENV,
        'cipher': CIPHER, 'slots': list(SLOTS), 'key_ids': list(KEY_IDS),
        'd_rounds': list(D_ROUNDS), 'control_d': list(CONTROL_D),
        'anchor_arms': list(ANCHOR_ARMS), 'control_arms': list(CONTROL_ARMS),
        'anchor_round': ANCHOR_ROUND, 'difference': DIFFERENCE,
        'split_rows': dict(SPLIT_ROWS), 'split_seed': SPLIT_SEED, 'domain': DOMAIN,
        'chunk_rows': CHUNK_ROWS,
        'state_encoding': 'packed unsigned 64-bit MSB0 in canonical cipher word order',
        'sampling': ('fixed SHAKE plaintext anchors and masks per split; both anchor arms '
                     'share the ordered rows and labels of one panel'),
        'label': ('balanced hard labels; positive pairs differ by the fixed R3 state XOR '
                  'difference, negatives exclude zero and the positive difference'),
        'controls': ('plaintext encrypts the same pairs from round zero to 3+d; shuffled '
                     'rotates every bit of each true anchor word left by a fixed 17 bits'),
        'key_policy': ('two fixed synthetic SIMECK keys cut from the pinned 64-byte private '
                       'archive; no key is sampled and none leaves the data layer'),
        'predictor': {'source_sha256': PREDICTOR_SOURCE_SHA256, 'archive_env': MODEL_ARCHIVE_ENV,
                      'slots': ['simeck-r3-k01', 'simeck-r3-k02'],
                      'threshold': 'raw logit >= 0', 'packing': 'MSB0 64-bit words',
                      'errors': 'predicted-anchor mistakes stay in TRAIN, DEV and TEST'},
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
        'test_admission': ('one global claim: only after both keys finish all forty e20 '
                           'artifacts are strictly restored and every DEV aggregate is valid'),
        'paired': {'metric': 'pair classification accuracy', 'contrast': 'predicted minus true',
                   'family': CI_FAMILY, 'ci_family_per_key': CI_FAMILY_PER_KEY,
                   'ci_family_total': CI_FAMILY, 'alpha': .05,
                   'method': 'simultaneous two-sided Hoeffding with Bonferroni correction',
                   'controls': 'plaintext and shuffled are reported per control d'},
        'claim_scope': ('given an R3 state anchor, the d-round suffix length that stays '
                        'distinguishable; not a 3+d round key-recovery claim'),
        'count_caps': dict(count_caps()), 'work_caps': work_caps(),
        'updates_per_fit': steps_per_fit(), 'train_tail_rows': TRAIN_ROWS % BATCH_SIZE,
        'kat_blocks_limit': KAT_BLOCK_LIMIT,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS,
        'key_wall_seconds': KEY_WALL_SECONDS, 'key_cpu_seconds': KEY_CPU_SECONDS,
        'rss_bytes': RSS_BYTES, 'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE, 'gpu_uuid': GPU_UUID, 'physical_gpu_index': GPU_PHYSICAL_INDEX,
        'gpu_free_bytes_min': GPU_FREE_BYTES,
    }
