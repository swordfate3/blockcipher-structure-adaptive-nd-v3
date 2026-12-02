"""Static six-fit recipe and completed-work counts."""
from __future__ import annotations

from ..prefix_bridge.config import Counts
from ..present_card_fresh import config as pure
from ..present_card_per_pair_key import config as paired

METHOD = 'innovation1-present-card-heldout-keys-v1'
RUN_ID = 'innovation1-present-card-heldout-keys-20261202'
TRAIN_ROWS, DEV_ROWS = paired.TRAIN_ROWS, paired.DEV_ROWS
TEST_KEYS, TEST_ROWS_PER_KEY = 64, 2048
TEST_ROWS = TEST_KEYS * TEST_ROWS_PER_KEY
DATA_SEED = 20261202
SEEDS = (26111741, 26111743, 26111745)
FIXED, PER_PAIR = paired.FIXED, paired.PER_PAIR
CONDITIONS = (FIXED, PER_PAIR)
_IDENTITIES = {f's{seed}-{condition}': (seed, condition, repeat)
               for repeat, seed in enumerate(SEEDS, 1) for condition in CONDITIONS}
SLOTS = tuple(_IDENTITIES)
TRAIN_DEV_HASHES = paired.TRAIN_DEV_HASHES
DIFFERENCE, ROUNDS, SWAP_SEED = paired.DIFFERENCE, paired.ROUNDS, paired.SWAP_SEED
KAT_NAME, KAT_BLOCKS = paired.KAT_NAME, paired.KAT_BLOCKS


def slot_identity(slot: str) -> tuple[int, str, int]:
    try:
        return _IDENTITIES[slot]
    except KeyError:
        raise ValueError('INVALID_SLOT') from None


def counts(epochs: tuple[int, ...], *, test: bool = True) -> Counts:
    if (type(test) is not bool or len(epochs) > len(SLOTS)
            or (test and len(epochs) != len(SLOTS)) or any(
                type(n) is not int or not pure.MIN_EPOCHS <= n <= pure.EPOCHS for n in epochs)):
        raise ValueError('INVALID_COMPLETED_EPOCHS')
    test_rows = TEST_ROWS if test else 0
    return Counts(real_blocks=KAT_BLOCKS + 2 * (2 * TRAIN_ROWS + DEV_ROWS + test_rows),
                  null_words=0, optimizer_updates=sum(pure._steps(n) for n in epochs),
                  forward_rows=(TRAIN_ROWS + DEV_ROWS) * sum(epochs) + len(SLOTS) * test_rows)


CAPS = counts((pure.EPOCHS,) * len(SLOTS))


def recipe() -> dict[str, object]:
    base = paired.recipe()
    for field in ('init_seed', 'dev_test_key_policy'):
        del base[field]
    return {
        **base, 'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'parameters': dict.fromkeys(SLOTS, pure.PARAMETERS),
        'objectives': dict.fromkeys(SLOTS, 'classification-bce'),
        'seeds': list(SEEDS), 'shared_initialization': 'within-repeat',
        'conditions': list(CONDITIONS),
        'slot_identities': {slot: dict(seed=seed, condition=condition, repeat=repeat)
                            for slot, (seed, condition, repeat) in _IDENTITIES.items()},
        'train_rows': TRAIN_ROWS, 'dev_rows': DEV_ROWS, 'test_rows': TEST_ROWS,
        'train_ciphertexts': 4 * TRAIN_ROWS, 'test_keys': TEST_KEYS,
        'test_rows_per_key': TEST_ROWS_PER_KEY, 'test_tail_rows': TEST_ROWS % pure.BATCH_SIZE,
        'data_seed': DATA_SEED, 'secret_key_draws': 1 + TRAIN_ROWS + DEV_ROWS + TEST_KEYS,
        'train_key_policy': {FIXED: 'one-synthetic-key', PER_PAIR: 'one-key-per-pair'},
        'dev_key_policy': 'one-synthetic-key-per-pair',
        'test_key_policy': 'contiguous-balanced-groups-of-heldout-synthetic-keys',
        'train_swap_probability': dict.fromkeys(SLOTS, .5),
        'test_admission': 'once-after-all-six-strict-disk-restores-and-activation',
        'test_order': 'original-for-all-slots',
        'count_caps': dict(CAPS), 'trajectories': CAPS['real_blocks'] - KAT_BLOCKS,
        'epoch_dev_cap': len(SLOTS) * pure.EPOCHS,
        'train_presentations_cap': len(SLOTS) * pure.EPOCHS * TRAIN_ROWS,
    }
