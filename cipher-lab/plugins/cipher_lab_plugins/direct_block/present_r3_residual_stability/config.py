"""Exact recipe and the fixed public extract from the accepted key-control run."""
from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from math import log
from typing import cast

from ...innovation1.prefix_bridge.config import Counts
from ..present_r3_key_control import config as parent

METHOD = 'direct-block-present80-r3-residual-stability-v1'
RUN_ID = 'innovation2-present80-r3-residual-stability-20261202'
PAIRS = parent.SLOTS
KEYS = ('K01', 'K02')
VARIANTS = ('original', 'residual')
ARMS = {f'{pair}-{variant}': (*parent.ARMS[pair], variant)
        for pair in PAIRS for variant in VARIANTS}
SLOTS = tuple(ARMS)
HISTORICAL_PASS = frozenset(('k01-s71', 'k02-s73'))
WALL_SECONDS, CPU_SECONDS = 32_400, parent.CPU_SECONDS
RSS_BYTES, OUTPUT_BYTES = parent.RSS_BYTES, parent.OUTPUT_BYTES
CHECKPOINT_BYTES = parent.CHECKPOINT_BYTES
WIDTH, KAT_BLOCKS = parent.WIDTH, parent.KAT_BLOCKS
TRAIN_ROWS, TEST_ROWS = parent.TRAIN_ROWS, parent.TEST_ROWS
EPOCHS, BATCH_SIZE, ORDER_SEED = parent.EPOCHS, parent.BATCH_SIZE, parent.ORDER_SEED
GPU_DEVICE = parent.GPU_DEVICE
PARAMETERS = 3_998_464
KEY_BATCH_ID, KEY_BATCH_SHA256 = parent.KEY_BATCH_ID, parent.KEY_BATCH_SHA256
INVALID_PROBE_REASON = 'INVALID_PROBE_NUMERICS'
RECOVERY_ENCODING = 'zlib+base64/runstore-json-v1'
RECOVERY_MAX_RAW_BYTES = 512 * 1024
PASS_BCE, PASS_ACC = .05, .99
STALL_CENTER, STALL_RADIUS = log(2), .005
STALL_ACC = (.49, .51)
WIRING_SHA = '2836fd50e39ad2f2a20e7776fd23a5803a7f28a2fed8d9f5274519fea6fe934b'


def steps_per_epoch() -> int:
    return (TRAIN_ROWS + BATCH_SIZE - 1) // BATCH_SIZE


def probe_batch_rows(step: int) -> int:
    return min(BATCH_SIZE, TRAIN_ROWS - (step % steps_per_epoch()) * BATCH_SIZE)


PROBE_STEPS = tuple(sorted(set(range(0, EPOCHS * steps_per_epoch(), steps_per_epoch()))
                           | {1, 4, 16, 64, 256, 1024} | set(range(20_980, 125_880, 512))
                           | {EPOCHS * steps_per_epoch() - 1}))
PROBE_ROWS = sum(map(probe_batch_rows, PROBE_STEPS))

BASELINE_RUN_ID = parent.RUN_ID
BASELINE_RUN_SHA256 = '7ab7259e17ec71adb224cdddf083bb8ff75b5c33cf0361123b42f0da18c946b7'
BASELINE_RECEIPT_SHA256 = '1b5646dca8903150fecaf67a6c234e5248adb5511f4fbe0c7896e549e3ce7450'
BASELINE_COMMIT = '5d4615ef20aa2b9a2d99fe334bd68f98babcafa7'
_LABEL_FIELDS = ('train_label_sha256', 'train_panel_sha256',
                 'test_label_sha256', 'test_panel_sha256')
_LABEL_DIGESTS = {
    'K01': ('fd41881a7089ce651b4d328dc6bbac377ca5dc513ba352691f7402cbb6086827',
            '327e92f62aad168c20c993e08ed6b9402773807b4d3e620440b0a427f43c8c8e',
            '59375ea03bac8f6842e97ccf02234b95d4b71e1765caf369ec211e59262bf785',
            '811182c638d3c4c34a06e3804db6ac6638181fd0c0ff0faf3b52067ec79309e2'),
    'K02': ('bb32c3f024dc5383248830a02dec6e0a0800bf9704087eef825eda53bb34f613',
            'dae3c10a96879455558aff3a5596eba5b17111c0e209efef67a5a42aebf5966e',
            '7b1b5fb9c2dd15fd2d700396230feb3623713ad898e40e7fbf3162a7bb0e7f3c',
            '5f4c6cc6cbf1986b4724e0bae4d2a205055585b1e9eb55f6d961ad5c01634ac4'),
}
LABEL_PINS = {key: dict(zip(_LABEL_FIELDS, values, strict=True))
              for key, values in _LABEL_DIGESTS.items()}
_HISTORY_FIELDS = ('checkpoint_sha256', 'train_curve_sha256', 'first_train_bce', 'last_train_bce',
                   'test_accuracy', 'test_bce', 'test_correct_blocks')
_HISTORY = {
    'k01-s71': ('10def32dcebba856613cbba42a472c85132f19f7e940d4be0370d07e0145f2c5',
                '7b24fdbc9b6c95c963c235cce2a45eedecc669ede6e74bb322635c0a1e1c5d8a',
                0.693172380746546, 0.00022820279930571563, 0.9999673366546631,
                0.00018477585565839912, 65441),
    'k02-s71': ('064c94d0fbffa22e52a859c87da0d7595232e3ebb6252b9478969902035c04f8',
                '31e49e9b6ff2d7a82f01b0aaa638f1ae017582b9ec296ec43521777f6c82c3bd',
                0.6931709000525643, 0.6931553031279236, 0.49983906745910645,
                0.6931569203662682, 0),
    'k02-s73': ('654202993ef2ad87780fa99b3ea1006c42206983f9c8864f9532aedcf40d3e8d',
                '3cc32b5897bba644988837ba298ec372c7d3b29d8d1b3ec5621236d8e44e3e2d',
                0.6931708288541358, 0.0003153299874593296, 0.9999866485595703,
                8.850143245389225e-05, 65502),
    'k01-s73': ('dfd66c0389658af80287ba54da9a946e3b9c02944a005c99fc00c6a033fe0e1d',
                '3a1cd10ab413b1e4ee1875b56853733cca2a624da0f45325b255c61870b77344',
                0.6931719397221059, 0.693155341974034, 0.5004804134368896,
                0.6931517044574598, 0),
}


def _history(slot: str, key: str, seed: int, wiring: str, values: dict[str, object],
             pins: dict[str, str]) -> dict[str, object]:
    return {'slot': slot, 'key_id': key, 'init_seed': seed, 'wiring_sha': wiring,
            'expected': 'PASS' if slot in HISTORICAL_PASS else 'STALLED',
            'checkpoint_ref': f'model/{slot}.pt', **values, **pins}


def baseline_source() -> dict[str, object]:
    return {'run_id': BASELINE_RUN_ID, 'run_ref': f'data/{BASELINE_RUN_ID}/run.json',
            'run_sha256': BASELINE_RUN_SHA256, 'receipt_ref': 'verification.json',
            'receipt_sha256': BASELINE_RECEIPT_SHA256, 'commit': BASELINE_COMMIT,
            'native_exit': 0}


def baseline() -> dict[str, dict[str, object]]:
    return {slot: _history(slot, key, seed, WIRING_SHA,
                           dict(zip(_HISTORY_FIELDS, _HISTORY[slot], strict=True)),
                           dict(zip(_LABEL_FIELDS, _LABEL_DIGESTS[key], strict=True)))
            for slot, (key, seed) in parent.ARMS.items()}


def extract_baseline(run_raw: bytes, receipt_raw: bytes) -> dict[str, dict[str, object]]:
    """Reproduce the fixture from two SHA-pinned JSON aggregates only."""
    if (sha256(run_raw).hexdigest() != BASELINE_RUN_SHA256
            or sha256(receipt_raw).hexdigest() != BASELINE_RECEIPT_SHA256):
        raise ValueError('historical aggregate digest mismatch')
    run, receipt = json.loads(run_raw), json.loads(receipt_raw)
    summary = run['summary']
    if (run['run_id'] != BASELINE_RUN_ID or receipt['run_id'] != BASELINE_RUN_ID
            or run['status'] != 'SUCCEEDED' or summary['phase'] != 'COMPLETE'
            or receipt['state'] != 'COMPLETE' or receipt['native_exit_state'] != 'RECORDED'
            or receipt['native_exit'] != 0 or receipt['evidence_gaps']
            or receipt['run'] != {'sha256': BASELINE_RUN_SHA256, 'bytes': len(run_raw)}
            or receipt['release']['commit'] != BASELINE_COMMIT
            or receipt['test'] != summary['test'] or receipt['counts'] != run['counts']
            or summary['panel'] != panel_identity()):
        raise ValueError('historical acceptance mismatch')
    out = {}
    for slot in PAIRS:
        arm = summary['arms'][slot]
        test = summary['test']['arms'][slot]
        curve = arm['train']
        selected = arm['selected']
        if (len(curve) != parent.EPOCHS or not arm['best_reloaded']
                or selected['ref'] != f'model/{slot}.pt'
                or selected['sha256'] != receipt['models'][selected['ref']]['sha256']):
            raise ValueError('historical arm mismatch')
        trace_sha = sha256(json.dumps(curve, sort_keys=True, separators=(',', ':')).encode())
        values = (selected['sha256'], trace_sha.hexdigest(), curve[0]['train_bce'],
                  curve[-1]['train_bce'], test['accuracy'], test['bce'], test['correct_blocks'])
        out[slot] = _history(arm['slot'], arm['key_id'], arm['init_seed'], arm['wiring_sha'],
                             dict(zip(_HISTORY_FIELDS, values, strict=True)),
                             {name: arm[name] for name in _LABEL_FIELDS})
    return out


def panel_identity() -> dict[str, object]:
    return {'sha256': parent.PANEL_SHA256, 'train_sha256': parent.TRAIN_PANEL_SHA256,
            'test_sha256': parent.TEST_PANEL_SHA256, 'train_rows': TRAIN_ROWS,
            'test_rows': TEST_ROWS, 'encoding': parent.PANEL_ENCODING, 'unique': True}


def counts(fits: int = 0, *, kat: bool = False, train_panels: int = 0,
           test_panels: int = 0, predictions: int = 0) -> Counts:
    blocks = KAT_BLOCKS * kat + train_panels * TRAIN_ROWS + test_panels * TEST_ROWS
    return Counts(real_blocks=blocks,
                  null_words=0, optimizer_updates=fits * EPOCHS * steps_per_epoch(),
                  forward_rows=fits * EPOCHS * TRAIN_ROWS + predictions * TEST_ROWS)


CAPS = counts(len(SLOTS), kat=True, train_panels=2, test_panels=2, predictions=len(SLOTS))


def work_summary(actual: Mapping[str, object], arms: Mapping[str, object]) -> dict[str, object]:
    """Split the native ledger at the fixed boundary preceding TEST."""
    result: dict[str, object] = {'dev_selections': 0}
    train_cap = EPOCHS * len(SLOTS) * TRAIN_ROWS
    records = [value for value in arms.values() if isinstance(value, dict)]
    for stage, flag in [('attempted', 'fit_attempted'), ('completed', 'fit_completed')]:
        forwards = cast(int, actual[f'{stage}_forward_rows'])
        result[f'{stage}_fits'] = sum(arm.get(flag) is True for arm in records)
        result[f'{stage}_train_presentations'] = min(forwards, train_cap)
        result[f'{stage}_test_forward_rows'] = max(0, forwards - train_cap)
    return result


def recipe() -> dict[str, object]:
    inherited = parent.recipe()
    inherited.update(
        method=METHOD, run_id=RUN_ID, slots=list(SLOTS), fits=len(SLOTS), wall_seconds=WALL_SECONDS,
        arms={slot: dict(key_id=key, init_seed=seed, variant=variant)
              for slot, (key, seed, variant) in ARMS.items()},
        count_caps=dict(CAPS), train_presentations_cap=len(SLOTS) * EPOCHS * TRAIN_ROWS,
        test_admission='after all eight final checkpoints strictly reload', dev_selections=0,
        residual='head(h + x[:,15,:]); x is the input to the final LSTM after the second wiring',
        residual_coefficient=1, extra_parameters=0, extra_additions_per_row=300,
        parameters=PARAMETERS, wiring_sha=WIRING_SHA,
        paired={'contrast': 'residual-original within key and init seed',
                'metrics': ['accuracy', 'bce'], 'unit': 'equally weighted plaintext'},
        criteria={'pass_train_and_test_bce_max': PASS_BCE, 'pass_test_accuracy_min': PASS_ACC,
                  'stall_bce_center': STALL_CENTER, 'stall_bce_radius': STALL_RADIUS,
                  'stall_test_accuracy': list(STALL_ACC)},
        probes={'axis': 'completed updates before native batch', 'steps': list(PROBE_STEPS),
                'rows_per_fit': PROBE_ROWS, 'batches_per_fit': len(PROBE_STEPS)},
        preflight_caps={'optimizer_updates': 4, 'forward_rows': 2000},
        historical=baseline_source(), label_pins=LABEL_PINS,
    )
    return inherited
