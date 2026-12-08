"""Frozen same-panel ResNet recipe, public MLP reference and exact count caps.

The panel, candidate pool, predictor source and work ledger are copied from the
checked-in screened MLP owner. Only the method identity, the student network and
the descriptive same-panel reference are replaced.
"""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import DIFFERENCE as DIFFERENCE
from ...innovation1.prefix_bridge.config import Counts
from ..present_r3_r7_screen import config as previous

METHOD = 'direct-block-present80-r3-r7-screen-resnet-v1'
RUN_ID = 'innovation2-present-r3-r7-screen-resnet-20261208'
SOURCE_PIN_ENV = 'PRESENT_R3_R7_SCREEN_RESNET_SOURCE_SHA256'

# Public aggregate identities of the completed MLP run, verified from its
# received run.json. The candidate, DEV and TEST panels are intentionally the
# same endpoint panels; only the two student arms differ.
PANEL_SHA256 = {
    'train': '4ba570b897e24891be9c46c9d2d6015c2b1c0799d115646a4affb9645b8a61fb',
    'dev': 'b1e03b01594c6b8e88bdecea270036167d8ebb9b7799a04989689d304d6976f6',
    'test': 'f5380fa659e5c6c79b0e56868ceeeae9f998a422599c5cecc07ef157ad10a6ac',
}
TRAIN_SHA256 = {
    'baseline': '84a144c3e3f2c8513d4fc92acf32f2e01588c51aae66ade4c16414732cda532e',
    'screened': 'ce5d242d636064fccf660e5c07213d898f094ee3427fcf561498f8f53f79a123',
}
HISTORY_PANEL_SHA256 = {
    'old_b': {
        'train': 'bce2c7c079a3e96f954da7570feedef0d5f57a7f72c7dba252f371c805d94748',
        'dev': '00e0253d43370e8e7f73ee367f72ba545397450f3f9d9831e132162ce2cdbea4',
        'test': '7ea3d986bf6681308bb4832ba3fe254e5006a67afcfae547f8144f68cb980096',
    },
    'previous_pair': {
        'train': 'f70596bd3a5c3d94aeee0b1d61194ee29f54252f984d99129aa8b735e1aca9bc',
        'dev': '4e8377eeb0be4ff9923694756792d0b2622acd948c3a451ff0c7bb3c7e887a05',
        'test': 'f8454876c02f06aedea69c676738cb9746e33ca1ee11b027ed885898cad3e57f',
    },
    'previous_distill': {
        'train': 'adac4f1013f9f6aa63370f4f746602b93e62a7db11ad4ee61502bf892c396e81',
        'dev': 'fb2c63b9a0c443142ead060b30ac0124ab557c941647115a2274f0e53595faf2',
        'test': '4de23302759c495aa41cf077534cfbd403328e3adb046b6c5135aba645707290',
    },
}
HISTORY_AUDIT = {
    'encoding': 'little-endian uint64',
    'sha256': '4e85cebeda2463f84cd706e7b578ab97b0d28f1a8f22db965a09a02d449e46ad',
    'test_rows': 65_536,
    'test_sha256': '08c3445fb6b322c431b3164bede68d5b046d2df57539476a40387b3c205c7b29',
    'train_rows': 524_288,
    'train_sha256': 'ed8c4808a05dcd933510cf41c2208a87aa28b0d5e8f92d0601f77a0f6db92446',
    'unique': True,
}
SCREENING_CLASSES = {
    'positive': {
        'candidates': 17_408, 'correct_endpoints': 34_785, 'correct_pairs': 17_381,
        'consistent_r7_pairs': 17_381, 'baseline_selected': 16_384,
        'screened_selected': 16_384, 'selected_overlap': 16_360,
    },
    'negative': {
        'candidates': 17_408, 'correct_endpoints': 34_767, 'correct_pairs': 17_359,
        'consistent_r7_pairs': 17_359, 'baseline_selected': 16_384,
        'screened_selected': 16_384, 'selected_overlap': 16_339,
    },
}

_MLP_RUN_ID = 'innovation2-present-r3-r7-screen-20261208'
_MLP_RUN_SHA256 = (
    '6ea26dd7137dcd562cd600d405a49a5c9ba0418ca13e9dba9f8d64e1793a9584')
# The MLP reference TEST digest is historical evidence of a completed run. It is
# pinned here independently of the current ``PANEL_SHA256`` so that editing today's
# panel contract can never silently rebind what that run actually evaluated.
_MLP_TEST_ENDPOINTS_SHA256 = (
    'f5380fa659e5c6c79b0e56868ceeeae9f998a422599c5cecc07ef157ad10a6ac')
_MLP_ARMS: dict[str, dict[str, object]] = {
    'baseline': {
        'accuracy': 0.49993896484375, 'bce': 0.9925477031020015, 'correct': 32_764,
        'fn': 26_731, 'fp': 6_041, 'negative_recall': 0.815643310546875,
        'positive_recall': 0.184234619140625, 'rows': 65_536, 'tn': 26_727,
        'tp': 6_037,
    },
    'screened': {
        'accuracy': 0.5028533935546875, 'bce': 0.8646453560002524, 'correct': 32_955,
        'fn': 18_056, 'fp': 14_525, 'negative_recall': 0.556732177734375,
        'positive_recall': 0.448974609375, 'rows': 65_536, 'tn': 18_243,
        'tp': 14_712,
    },
}

# One-dimensional residual student. The 8-channel half-byte layout feeds a
# pointwise 8->32 stem (kernel/stride 1), then one 32-channel residual block with
# two padded three-wide convolutions keeps the sixteen positions. The residual
# addition leaves 32*16 values for the 512/48/32/1 head.
CHANNELS = 32
STEM_IN = 8
STEM_KERNEL = 1
STEM_STRIDE = 1
RESIDUAL_CONVOLUTIONS = 2
CONV_KERNEL = 3
CONV_STRIDE = 1
CONV_PADDING = 1
TOTAL_CONVOLUTIONS = 3
BATCH_NORM_LAYERS = 3
RESIDUAL_ADDITIONS = 1
FLATTEN = 512
HEAD_HIDDEN = 48
HEAD_WIDTH = 32
PARAMETERS = 32_817
ARCHITECTURE: dict[str, object] = {
    'kind': 'one-dimensional residual CNN',
    'layout': '[N,128] -> [N,8,16]',
    'channels': CHANNELS,
    'stem': {
        'in_channels': STEM_IN, 'out_channels': CHANNELS, 'kernel': STEM_KERNEL,
        'stride': STEM_STRIDE, 'padding': 0, 'bias': False,
        'batch_norm_layers': 1, 'activation': 'ReLU',
    },
    'residual_block': {
        'count': 1, 'convolutions': RESIDUAL_CONVOLUTIONS, 'kernel': CONV_KERNEL,
        'stride': CONV_STRIDE, 'padding': CONV_PADDING, 'bias': False,
        'batch_norm_layers': 2, 'residual_additions': RESIDUAL_ADDITIONS,
        'activation': 'ReLU',
    },
    'totals': {
        'convolutions': TOTAL_CONVOLUTIONS,
        'batch_norm_layers': BATCH_NORM_LAYERS,
        'residual_additions': RESIDUAL_ADDITIONS,
    },
    'flatten': FLATTEN,
    'head': [FLATTEN, HEAD_HIDDEN, HEAD_WIDTH, 1],
    'parameters': PARAMETERS,
}

SPLIT_ROWS = dict(previous.SPLIT_ROWS)
TRAIN_CANDIDATES = previous.TRAIN_CANDIDATES
SPLIT_SEED = previous.SPLIT_SEED
DOMAIN = previous.DOMAIN
SLOTS: tuple[str, ...] = previous.SLOTS
WIDTH = previous.WIDTH
INPUT_BITS = previous.INPUT_BITS
SELECT_PER_CLASS = previous.SELECT_PER_CLASS
EPOCHS = previous.EPOCHS
BATCH_SIZE = previous.BATCH_SIZE
INIT_SEED = previous.INIT_SEED
ORDER_SEED = previous.ORDER_SEED
KAT_BLOCKS = previous.KAT_BLOCKS
PREVIOUS_PAIR_PANEL_SHA256 = dict(previous.PREVIOUS_PAIR_PANEL_SHA256)
PREVIOUS_DISTILL_PANEL_SHA256 = dict(previous.PREVIOUS_DISTILL_PANEL_SHA256)
KEY_ID = previous.KEY_ID
KEY_BATCH_ID, KEY_BATCH_SHA256 = previous.KEY_BATCH_ID, previous.KEY_BATCH_SHA256
GPU_DEVICE, GPU_UUID, GPU_FREE_BYTES = (
    previous.GPU_DEVICE, previous.GPU_UUID, previous.GPU_FREE_BYTES)
CUBLAS_WORKSPACE_CONFIG = previous.CUBLAS_WORKSPACE_CONFIG
WALL_SECONDS, CPU_SECONDS = previous.WALL_SECONDS, previous.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES, CHECKPOINT_BYTES = (
    previous.RSS_BYTES, previous.OUTPUT_BYTES, previous.CHECKPOINT_BYTES)
optimizer_options = previous.optimizer_options
PREDICTOR_SOURCE_ENV = previous.PREDICTOR_SOURCE_ENV
predictor_source = previous.predictor_source
source_binding = previous.source_binding
steps_per_fit = previous.steps_per_fit
work_caps = previous.work_caps
count_caps = previous.count_caps
CAPS: Counts = count_caps()


def mlp_reference() -> dict[str, object]:
    """Return the exact completed MLP aggregates used only as description."""
    return {
        'run_id': _MLP_RUN_ID,
        'run_sha256': _MLP_RUN_SHA256,
        'arms': {name: dict(values) for name, values in _MLP_ARMS.items()},
        'test_endpoints_sha256': _MLP_TEST_ENDPOINTS_SHA256,
    }


def recipe() -> dict[str, object]:
    """Copy the old screened recipe and replace only identity, net and references."""
    value = previous.recipe()
    value.update({
        'method': METHOD,
        'run_id': RUN_ID,
        'source_pin_env': SOURCE_PIN_ENV,
        'scope': ('one synthetic key and one aligned paired panel; exploratory ResNet '
                  'measurement conditional on the fixed synthetic key, the same screened '
                  'TRAIN recipe, the same shared direct seven-round DEV/TEST panel and '
                  'fitted models'),
        'architecture': dict(ARCHITECTURE),
        'parameters': PARAMETERS,
        'panel_sha256': dict(PANEL_SHA256),
        'train_sha256': dict(TRAIN_SHA256),
        'history_panel_sha256': {name: dict(panel)
                                 for name, panel in HISTORY_PANEL_SHA256.items()},
        'history': dict(HISTORY_AUDIT),
        'screening_classes': {name: dict(values)
                              for name, values in SCREENING_CLASSES.items()},
        'mlp_reference': mlp_reference(),
        'reference': ('both ResNet arms share the same unscreened direct seven-round DEV '
                      'and TEST panels as the completed MLP reference run'),
    })
    return value
