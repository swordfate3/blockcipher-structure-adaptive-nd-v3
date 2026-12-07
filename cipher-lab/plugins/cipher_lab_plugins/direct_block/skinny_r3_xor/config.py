"""Fixed SKINNY R3 comparison recipe and cooperative caps."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts as _Counts
from ..routed64_frontier import config as _routed
from ..routed64_frontier.config import work_summary as work_summary

CELLS = {'skinny-r3-k01': ('skinny', 3, 1), 'skinny-r3-k02': ('skinny', 3, 2)}
SLOTS = tuple(CELLS)
METHOD = 'direct-block-skinny-r3-fixed-xor-v1'
RUN_ID = 'innovation2-skinny-r3-fixed-xor-20261207'
PARAMETERS = {('skinny', 3): 4_003_872}
INIT_SEED, ORDER_SEED = _routed.INIT_SEED, _routed.ORDER_SEED
TRAIN_ROWS, TEST_ROWS, WIDTH = _routed.TRAIN_ROWS, _routed.TEST_ROWS, _routed.WIDTH
BATCH_SIZE, EPOCHS = _routed.BATCH_SIZE, _routed.EPOCHS
CHECKPOINT_BYTES, GPU_DEVICE = _routed.CHECKPOINT_BYTES, _routed.GPU_DEVICE
WALL_SECONDS = 4 * 3600
CPU_SECONDS = _routed.CPU_SECONDS * WALL_SECONDS // _routed.WALL_SECONDS
RSS_BYTES, OUTPUT_BYTES = _routed.RSS_BYTES, _routed.OUTPUT_BYTES
_KAT_BLOCKS = 1
_CI_FAMILY_SIZE = len(SLOTS) * 3  # Model, TRAIN constant, and paired accuracy difference.
_BASELINE_RUN_ID = _routed.RUN_ID
_BASELINE_RUN_SHA256 = '59330c45caa6a1b18f03cab126d2beed75db7c663484a94240adf3812ad3de46'


def steps_per_epoch() -> int:
    return (TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE


def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
           test_panels: int = 0, predictions: int = 0) -> _Counts:
    return _Counts(
        real_blocks=kat * _KAT_BLOCKS + train_panels * TRAIN_ROWS + test_panels * TEST_ROWS,
        null_words=0, optimizer_updates=fits * EPOCHS * steps_per_epoch(),
        forward_rows=fits * EPOCHS * TRAIN_ROWS + predictions * TEST_ROWS,
    )


CAPS = counts(len(SLOTS), kat=True, train_panels=len(SLOTS), test_panels=len(SLOTS),
              predictions=len(SLOTS))


def recipe() -> dict[str, object]:
    return {
        **_routed.recipe(),
        'method': METHOD, 'run_id': RUN_ID, 'slots': list(SLOTS), 'fits': len(SLOTS),
        'ciphers': {'skinny': 'SKINNY-64/64'}, 'rounds': [3], 'bits': WIDTH,
        'arms': {slot: {'cipher': cipher, 'rounds': rounds, 'key': key, 'init_seed': INIT_SEED,
                        'parameters': PARAMETERS[cipher, rounds]}
                 for slot, (cipher, rounds, key) in CELLS.items()},
        'key_policy': ('reuse the two R3 synthetic SKINNY keys from the R4 archive, '
                       'verify both plaintext splits and slot key digests before TRAIN, '
                       'and verify each label digest before returning its panel'),
        'comparison': {'run_id': _BASELINE_RUN_ID, 'run_sha256': _BASELINE_RUN_SHA256,
                       'exploratory': True, 'ci_family_size': _CI_FAMILY_SIZE},
        'architecture': {'lstm_layers': 2, 'lstm_width': 300, 'blocks': 'one per cipher round',
                         'bridges': '300→4→tanh→ShiftRows→fixed per-bit soft XOR→4→300',
                         'readout': 'last hidden state plus last block input token, then linear'},
        'initialization': 'independent cold start per slot with matched LSTM and readout values',
        'train_rows': TRAIN_ROWS, 'test_rows': TEST_ROWS, 'order_seed': ORDER_SEED,
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'tail_batch_rows': TRAIN_ROWS % BATCH_SIZE,
        'primary_metric': ('per-key bit accuracy and paired accuracy difference with 95% '
                           'per-plaintext Hoeffding–Bonferroni simultaneous intervals'),
        'kat_real_blocks': _KAT_BLOCKS, 'count_caps': dict(CAPS),
        'updates_per_fit': EPOCHS * steps_per_epoch(),
        'train_presentations_per_fit': EPOCHS * TRAIN_ROWS,
        'train_presentations_cap': len(SLOTS) * EPOCHS * TRAIN_ROWS,
        'test_forward_rows_cap': len(SLOTS) * TEST_ROWS,
        'wall_seconds': WALL_SECONDS, 'cpu_seconds': CPU_SECONDS, 'rss_bytes': RSS_BYTES,
        'output_bytes': OUTPUT_BYTES, 'checkpoint_bytes': CHECKPOINT_BYTES,
        'gpu_device': GPU_DEVICE,
    }
