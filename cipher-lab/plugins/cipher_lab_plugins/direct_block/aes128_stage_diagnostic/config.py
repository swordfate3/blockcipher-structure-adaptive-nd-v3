"""Stdlib-only two-target recipe; identities are not execution authorization."""
from __future__ import annotations

from ..aes128_prediction_frontier import config as original
from ..aes128_prediction_frontier.config import Counts
from ..aes128_routed_lstm import config as model

# Reuse the original recipe's update and sampling semantics, not a second recipe copy.
SPLIT_ROWS = dict(original.SPLIT_ROWS)
SPLIT_SEED, DOMAIN = original.SPLIT_SEED, original.DOMAIN
BLOCK_BYTES, KEY_BYTES, INPUT_BITS = original.BLOCK_BYTES, original.KEY_BYTES, original.INPUT_BITS
CHUNK_ROWS = original.CHUNK_ROWS
EPOCHS, BATCH_SIZE = original.EPOCHS, original.BATCH_SIZE
INIT_SEED, ORDER_SEED = original.INIT_SEED, original.ORDER_SEED
GPU_DEVICE, GPU_PHYSICAL_INDEX = original.GPU_DEVICE, original.GPU_PHYSICAL_INDEX
optimizer_options = original.optimizer_options
RUN_ID = 'innovation2-aes128-stage-diagnostic-20261209'
METHOD = 'direct-block-aes128-stage-diagnostic-v1'
SOURCE_PIN_ENV = 'AES128_STAGE_DIAGNOSTIC_SOURCE_SHA256'
TARGETS = ('initial_ark', 'subbytes')
KEYS = (1,)
WALL_SECONDS = 3600
KAT_BLOCKS = 3
CHECKPOINT_BYTES = 32 * 2**20
MODEL_IDENTITY = model.MODEL_IDENTITY
KEY_BATCH_SHA256 = '7bd9f2b4723d206e55b8160aac4602c1c432eeedaccc970fdef4f6950b0f5de2'
HISTORICAL_RUN_ID = model.RUN_ID
HISTORICAL_RUN_SHA256 = '1bed073588ff603aac72e874935a29118780746256d0ce0c020ad58f096d8aea'
PLAINTEXT_SHA256 = {
    'train': 'd557f2753fea14b90b4fd9767e2c1359f1c84fd38e543d223ac7c3a403193765',
    'dev': '97f197aa2af705978bd441f12cfba3af28723fb0628a73cd4ada8c63ea696de6',
    'test': '367c62a90a4c4ffef5073ca9e54362f1fa1cf5c9d0714b67f9d76b37b9d34a19',
}


def steps_per_fit() -> int:
    # Same ceil-batch rule as the original, evaluated against this recipe's sizes.
    return EPOCHS * ((SPLIT_ROWS['train'] + BATCH_SIZE - 1) // BATCH_SIZE)


def work_caps() -> dict[str, int]:
    fits = len(TARGETS)
    return {
        'fits': fits, 'train_presentations': fits * EPOCHS * SPLIT_ROWS['train'],
        'train_forward_rows': fits * SPLIT_ROWS['train'],
        'dev_forward_rows': fits * SPLIT_ROWS['dev'],
        'test_forward_rows': fits * SPLIT_ROWS['test'],
        'label_blocks': fits * sum(SPLIT_ROWS.values()),
    }


def count_caps(*, kat_blocks: int = 0) -> Counts:
    """Keep public KAT accounting separate, as in the reused original recipe."""
    if type(kat_blocks) is not int or kat_blocks < 0:
        raise ValueError('invalid KAT allowance')
    work = work_caps()
    return Counts(
        real_blocks=work['label_blocks'] + kat_blocks, null_words=0,
        optimizer_updates=work['fits'] * steps_per_fit(),
        forward_rows=sum(work[name] for name in (
            'train_presentations', 'train_forward_rows', 'dev_forward_rows', 'test_forward_rows')),
    )


CAPS = count_caps()


def recipe() -> dict[str, object]:
    result = model.recipe()
    for name in ('rounds', 'slots', 'near_random'):
        del result[name]
    result.update(
        run_id=RUN_ID, method=METHOD, source_pin_env=SOURCE_PIN_ENV,
        targets=list(TARGETS), keys=list(KEYS),
        target_semantics={
            'initial_ark': 'P XOR K0; original byte positions',
            'subbytes': 'S(P XOR K0); original byte positions, before ShiftRows/MixColumns/K1',
        },
        sampling=(
            'SHAKE256 over ASCII domain, decimal seed, key slot kNN and split joined by NUL. '
            'Reuse historical K01 ordered plaintexts across targets; exact split SHA-256 pins.'
        ),
        key_policy=(
            'K01 only from the original pinned private 32-byte two-key archive; '
            'AES128_KEY_ARCHIVE and AES128_KEY_ARCHIVE_SHA256 read only by label closure; '
            'no key paths, labels, label digests or TRAIN positive counts in public summaries'
        ),
        label='uint8 MSB0 target state; target identity is not an AES round alias',
        architecture=str(result['architecture']).replace('target round', 'target'),
        accuracy_interval={'alpha': .05, 'family': 2, 'unit': 'plaintext row', 'sides': 2},
        position_interval={'alpha': .05, 'family': 256, 'unit': 'plaintext row', 'sides': 2,
                           'scope': '128 model positions for each of two targets; descriptive'},
        train_evaluation='reuse retained full TRAIN panel after strict durable e20 restore',
        test_admission='per target after e20 TRAIN and valid DEV, then checkpoint SHA recheck',
        kat_blocks=KAT_BLOCKS,
        kat_accounting='original AES public KAT 1 block plus A/B public target answers 1 each',
        count_caps=dict(CAPS), work_caps=work_caps(), updates_per_fit=steps_per_fit(),
        wall_seconds=WALL_SECONDS, checkpoint_bytes=CHECKPOINT_BYTES,
        key_batch_sha256=KEY_BATCH_SHA256, plaintext_sha256=dict(PLAINTEXT_SHA256),
        historical_reference={
            'run_id': HISTORICAL_RUN_ID, 'run_sha256': HISTORICAL_RUN_SHA256, 'slot': 'r1-k01',
            'policy': 'saved public aggregates only; report owner binds; no weights or rescoring',
        },
        authorization='Recipe only; no execution permission. Exploratory reused K01 panels.',
    )
    # Deliberately reuse the original optimizer and all fixed e20 update semantics.
    result['optimizer'] = {'name': 'RMSprop', **original.optimizer_options()}
    return result
