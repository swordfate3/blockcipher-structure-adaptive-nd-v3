"""Stdlib-only pending recipe: reuse AES sampling/e20, never grant execution permission."""
from __future__ import annotations

from ..aes128_prediction_frontier import config as original
from .geometry import wiring_sha256

RUN_ID = 'innovation2-aes128-routed-lstm-20261209'
METHOD = 'direct-block-aes128-routed-lstm-v1'
SOURCE_PIN_ENV = 'AES128_ROUTED_LSTM_SOURCE_SHA256'
CHECKPOINT_BYTES = 33_554_432
MODEL_IDENTITY = ('aes128-routed-residual-lstm-3x2-h300-n32x4-fp32-v1/'
                  f'shiftrows-mixcolumns-msb0-normalized/{wiring_sha256()}')


def recipe() -> dict[str, object]:
    result = original.recipe()
    result.update(
        run_id=RUN_ID, method=METHOD, source_pin_env=SOURCE_PIN_ENV,
        checkpoint_bytes=CHECKPOINT_BYTES, model_identity=MODEL_IDENTITY,
        wiring_sha256=wiring_sha256(),
        architecture=(
            '32 nibble tokens x 4 bits; three independent two-layer hidden-300 LSTM blocks; '
            '4,017,728 parameters; two parameter-free normalized public '
            'ShiftRows/MixColumns hidden-feature bridges (real sums, not GF(2) or AES states); '
            'full sequences between blocks, final-token residual coefficient 1, Linear(300,128); '
            'fresh seed 73, no PRESENT weights; fixed three blocks for every target round'
        ),
        authorization='Pending recipe only; no scientific, GPU, or paired-state permission.',
    )
    return result
