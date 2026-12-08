"""Stdlib recipe for the nested million-endpoint Shared-M screen."""
from __future__ import annotations

from ...innovation1.prefix_bridge.config import Counts
from ...innovation1.present_card_fresh import config as card
from ..present_r3_r7_screen import config as screen
from ..present_r3_r7_screen_resnet import config as old_resnet

METHOD = 'direct-block-present80-r3-r7-screen-sharedm-1m-v1'
RUN_ID = 'innovation2-present-r3-r7-screen-sharedm-1m-20261208'
SOURCE_PIN_ENV = 'PRESENT_R3_R7_SCREEN_SHAREDM_1M_SOURCE_SHA256'

TRAIN_CANDIDATES = 512_000
SELECT_PER_CLASS = 250_000
APPEND_CANDIDATES = TRAIN_CANDIDATES - screen.TRAIN_CANDIDATES
APPEND_DOMAIN = 'cipher-lab/present80/r3-r7-screen/sharedm-1m/append/v1'
SPLIT_ROWS = {**screen.SPLIT_ROWS, 'train': 2 * SELECT_PER_CLASS}
SLOTS: tuple[str, ...] = screen.SLOTS
WIDTH, INPUT_BITS = screen.WIDTH, screen.INPUT_BITS
EPOCHS, BATCH_SIZE = screen.EPOCHS, screen.BATCH_SIZE
INIT_SEED, ORDER_SEED = screen.INIT_SEED, screen.ORDER_SEED
KAT_BLOCKS = screen.KAT_BLOCKS

PARAMETERS = card.PARAMETERS
WALL_SECONDS, CPU_SECONDS = screen.WALL_SECONDS, screen.CPU_SECONDS
RSS_BYTES = max(screen.RSS_BYTES, card.RSS_BYTES)
OUTPUT_BYTES = screen.OUTPUT_BYTES
CHECKPOINT_BYTES = card.CHECKPOINT_BYTES
optimizer_options = screen.optimizer_options
mlp_reference = old_resnet.mlp_reference

_RESNET_RUN_SHA256 = '1bc863164cbc9ead380673fbc2f4d392b2949047084a6e9e3972d3455645ba2b'
_RESNET_TEST_ENDPOINTS_SHA256 = (
    'f5380fa659e5c6c79b0e56868ceeeae9f998a422599c5cecc07ef157ad10a6ac')
_RESNET_ARMS: dict[str, dict[str, object]] = {
    'baseline': {
        'accuracy': 0.49951171875, 'bce': 0.9074501002712076, 'correct': 32_736,
        'fn': 22_707, 'fp': 10_093, 'negative_recall': 0.691986083984375,
        'positive_recall': 0.307037353515625, 'rows': 65_536, 'tn': 22_675, 'tp': 10_061,
    },
    'screened': {
        'accuracy': 0.503326416015625, 'bce': 0.8643316385347868, 'correct': 32_986,
        'fn': 13_571, 'fp': 18_979, 'negative_recall': 0.420806884765625,
        'positive_recall': 0.585845947265625, 'rows': 65_536, 'tn': 13_789, 'tp': 19_197,
    },
}


def resnet_reference() -> dict[str, object]:
    """Historical TEST aggregates and identities from the verified ResNet record."""
    return {
        'run_id': old_resnet.RUN_ID,
        'run_sha256': _RESNET_RUN_SHA256,
        'arms': {name: dict(values) for name, values in _RESNET_ARMS.items()},
        'test_endpoints_sha256': _RESNET_TEST_ENDPOINTS_SHA256,
    }


def steps_per_fit() -> int:
    return EPOCHS * ((SPLIT_ROWS['train'] + BATCH_SIZE - 1) // BATCH_SIZE)


def work_caps() -> dict[str, int]:
    endpoints = 2 * TRAIN_CANDIDATES
    return {
        'fits': len(SLOTS),
        'train_presentations': EPOCHS * len(SLOTS) * SPLIT_ROWS['train'],
        'dev_forward_pairs': len(SLOTS) * SPLIT_ROWS['dev'],
        'test_forward_pairs': len(SLOTS) * SPLIT_ROWS['test'],
        'frozen_predictor_endpoints': endpoints,
        'reference_r3_blocks': endpoints,
        'direct_r7_blocks': endpoints + 2 * (SPLIT_ROWS['dev'] + SPLIT_ROWS['test']),
        'resumed_r7_blocks': endpoints,
        'kat_blocks': KAT_BLOCKS,
    }


def count_caps() -> Counts:
    work = work_caps()
    return Counts(
        real_blocks=sum(work[name] for name in (
            'reference_r3_blocks', 'direct_r7_blocks', 'resumed_r7_blocks', 'kat_blocks')),
        null_words=0,
        optimizer_updates=work['fits'] * steps_per_fit(),
        forward_rows=sum(work[name] for name in (
            'train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
            'frozen_predictor_endpoints')),
    )


CAPS = count_caps()


def recipe() -> dict[str, object]:
    card_layout = card.recipe()  # Includes the stdlib verification of the public card.
    value = screen.recipe()
    screening = value['screening']
    if not isinstance(screening, dict):
        raise ValueError('invalid base screening recipe')
    value.pop('hidden_activation')
    value.update({
        'method': METHOD,
        'run_id': RUN_ID,
        'source_pin_env': SOURCE_PIN_ENV,
        'scope': ('one synthetic key and one aligned paired panel; exploratory Shared-M Card '
                  'measurement conditional on the fixed key, nested TRAIN expansion, '
                  'shared direct seven-round DEV/TEST panels and fitted models'),
        'split_rows': dict(SPLIT_ROWS),
        'train_candidates': TRAIN_CANDIDATES,
        'sampling': ('retain old candidate order and DEV/TEST; append from an independent domain '
                     'with endpoints disjoint from the old candidate pool, DEV/TEST and '
                     'all previously reserved panels'),
        'expansion': {
            'candidates': TRAIN_CANDIDATES,
            'select_per_class': SELECT_PER_CLASS,
            'append_candidates': APPEND_CANDIDATES,
            'domain': APPEND_DOMAIN,
            'panel_sha256': dict(old_resnet.PANEL_SHA256),
            'train_sha256': dict(old_resnet.TRAIN_SHA256),
        },
        'features': {
            'baseline': 'resumed [C7, C7\'] for the first equal quota per class',
            'screened': ('resumed [C7, C7\'] for the first equal quota per class whose two '
                         'predicted R3 endpoints both match their true R3 endpoints'),
        },
        'screening': {**screening, 'quota_per_class': SELECT_PER_CLASS},
        'classifier_input': 'FP32 [N,1,2,64], left then right complete C7 bits in MSB0 order',
        'architecture': {
            'kind': 'original single-pair Shared-M Card',
            'framework': 'PyTorch',
            'layout': '[N,128] -> [N,1,2,64]',
            'model_reference': card_layout['model_reference'],
            'nibble_sha256': card_layout['nibble_sha256'],
            'word_geometry': card_layout['word_geometry'],
            'route': card_layout['route'],
            'router_frozen': card_layout['router_frozen'],
            'readout': card_layout['readout'],
            'auxiliary': card_layout['auxiliary'],
            'parameters': PARAMETERS,
        },
        'parameters': PARAMETERS,
        'reference': ('both Card arms and the historical MLP and ResNet arms share the same '
                      'unscreened direct seven-round DEV and TEST panels; the Card comparison '
                      'changes both model architecture and TRAIN size'),
        'mlp_reference': mlp_reference(),
        'resnet_reference': resnet_reference(),
        'count_caps': dict(CAPS),
        'work_caps': work_caps(),
        'updates_per_fit': steps_per_fit(),
        'train_presentations_per_fit': EPOCHS * SPLIT_ROWS['train'],
        'train_tail_rows': SPLIT_ROWS['train'] % BATCH_SIZE,
        'wall_seconds': WALL_SECONDS,
        'cpu_seconds': CPU_SECONDS,
        'rss_bytes': RSS_BYTES,
        'output_bytes': OUTPUT_BYTES,
        'checkpoint_bytes': CHECKPOINT_BYTES,
    })
    return value
