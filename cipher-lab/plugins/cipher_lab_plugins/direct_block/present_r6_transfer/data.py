"""Bind the six-round plaintext splits to deferred K01 labels."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256

from cipher_lab.execution import Meter

from ..present64_frontier.data import Words
from ..present_r45_transfer import data as r45
from . import config


def _new_test(train: Words, old_test: Words, meter: Meter) -> Words:
    previous = r45._new_test(train, old_test, meter)
    digest = sha256(previous.astype('<u8', copy=False).tobytes()).hexdigest()
    if digest != config.PREVIOUS_TEST_SHA256:
        raise ValueError('invalid R45 TEST plaintext digest')
    return r45._sample_test(meter, exclude=(train, old_test, previous),
                            domain=config.TEST_DOMAIN, seed=config.TEST_SEED,
                            rows=config.TEST_ROWS)


def production(meter: Meter) -> Callable[[int, str], r45.Panel]:
    """Admit the frozen inputs. The runner owns KAT, TEST timing and panel sharing."""
    return r45._production(meter, rounds=config.ROUNDS, train_rows=config.TRAIN_ROWS,
                           test_rows=config.TEST_ROWS, draw_test=_new_test)
