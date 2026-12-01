"""Bind the shared plaintext panel builder to the first retained synthetic key."""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from cipher_lab.execution import Meter

from ..present64_frontier.data import Panel, _sample
from ..present_kimura.data import make_panels
from ..routed_lstm import cross_key_config
from ..routed_lstm.cross_key_data import read_batch
from . import config


def production_panels(meter: Meter) -> Callable[[int, str], Panel]:
    from cipher_lab.ciphers.present_prefix import encrypt_prefixes

    meter.check()
    location = os.environ.get('PRESENT_R3_KEY_BATCH')
    if not location:
        raise ValueError('key batch unavailable')
    value = int.from_bytes(read_batch(Path(location), cross_key_config.EXPECTED_KEY_BATCH_SHA256,
                                      cross_key_config.KEY_COUNT)[:10], 'big')

    def draw(bits: int) -> int:
        if bits != 80:
            raise ValueError('invalid fixed key width')
        return value

    return make_panels(meter, sample=_sample, draw=draw, encrypt=encrypt_prefixes,
                       train_rows=dict.fromkeys(config.ROUNDS, config.TRAIN_ROWS),
                       test_rows=config.TEST_ROWS)
