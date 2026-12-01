"""One synthetic key and shared plaintexts, with caller-controlled label access."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from random import SystemRandom
from threading import Lock

import numpy as np

from cipher_lab.execution import Meter

from ..present64_frontier.data import Encrypt, Panel, Words, _binary, _sample
from ..present64_frontier.data import gate as gate

_CHUNK = 65_536


def make_panels(meter: Meter, *, sample: Callable[[int, Meter], Words],
                draw: Callable[[int], int], encrypt: Encrypt, train_rows: Mapping[int, int],
                test_rows: int) -> Callable[[int, str], Panel]:
    """Prepare shared plaintext splits. The trainer decides when to request TEST."""
    sizes = dict(train_rows)
    if (not sizes or type(test_rows) is not int or test_rows <= 0
            or any(type(depth) is not int or not 1 <= depth <= 31
                   or type(rows) is not int or rows <= 0 for depth, rows in sizes.items())):
        raise ValueError('invalid panel sizes')
    max_train = max(sizes.values())
    count = max_train + test_rows
    meter.check()
    sampled = sample(count, meter)
    if (type(sampled) is not np.ndarray or sampled.dtype != np.uint64 or sampled.shape != (count,)
            or np.unique(sampled).size != count):
        raise ValueError('plaintext splits require distinct uint64 words')
    owned = np.frombuffer(sampled.tobytes(), dtype=np.uint64)
    value = draw(80)
    if type(value) is not int or not 0 <= value < 2**80:
        raise ValueError('invalid synthetic key draw')
    key = (value & 0xffffffff, (value >> 32) & 0xffffffff, value >> 64)
    meter.check()
    attempted: set[tuple[int, str]] = set()
    active = Lock()

    def label(depth: int, split: str) -> Panel:
        if not active.acquire(blocking=False):
            raise ValueError('label panel request is not reentrant')
        try:
            if (type(depth) is not int or depth not in sizes or type(split) is not str
                    or split not in ('train', 'test')):
                raise ValueError('invalid label panel')
            identity = depth, split
            if identity in attempted:
                raise ValueError('label panel already requested')
            attempted.add(identity)
            points = owned[:sizes[depth]] if split == 'train' else owned[max_train:]
            labels = np.empty((len(points), 64), dtype=np.uint8)
            for start in range(0, len(points), _CHUNK):
                chunk = points[start:start + _CHUNK]
                meter.reserve('real_blocks', len(chunk))
                result = encrypt(chunk, key, (depth,))
                if (type(result) is not np.ndarray or result.dtype != np.uint64
                        or result.shape != (len(chunk), 1) or not result.flags.c_contiguous
                        or np.shares_memory(result, owned)):
                    raise ValueError('invalid label block response')
                meter.complete('real_blocks', len(chunk))
                labels[start:start + len(chunk)] = _binary(result[:, 0])
            panel = Panel(points, labels)
            meter.check()
            return panel
        finally:
            active.release()

    return label


def production_panels(meter: Meter, train_rows: Mapping[int, int],
                      test_rows: int) -> Callable[[int, str], Panel]:
    from cipher_lab.ciphers.present_prefix import encrypt_prefixes

    return make_panels(meter, sample=_sample, draw=SystemRandom().getrandbits,
                       encrypt=encrypt_prefixes, train_rows=train_rows, test_rows=test_rows)
