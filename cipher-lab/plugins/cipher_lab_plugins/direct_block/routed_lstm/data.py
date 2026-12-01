"""Private panel staging and metered public gates for the two fixed ciphers."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from random import SystemRandom
from threading import Lock
from typing import Protocol

import numpy as np

from cipher_lab.execution import Meter

from ..fit import BatchPanel, Floats, Indices, Labels
from ..present_kimura import data as present
from ..split8 import kat
from ..split8.data import MAX_BATCH, BatchOracle, _draw, _words, input_bits
from ..split8.data import Key as SimonKey
from ..split8.data import Words as SimonWords
from . import config


class Panel(BatchPanel, Protocol):
    @property
    def labels(self) -> Labels: ...
    def digest(self) -> str: ...


class SimonPanel:
    def __init__(self, points: SimonWords, labels: Labels) -> None:
        if not _words(points, len(points)) or labels.dtype != np.uint8 or (
            labels.shape != (len(points), 32) or np.any(labels > 1)
        ):
            raise ValueError('invalid SIMON panel')
        self._points = np.frombuffer(points.tobytes(), dtype=np.uint32)
        self._labels = np.frombuffer(labels.tobytes(), dtype=np.uint8).reshape(-1, 32)

    def __len__(self) -> int:
        return len(self._points)

    @property
    def labels(self) -> Labels:
        return self._labels

    def batch(self, indices: Indices) -> tuple[Floats, Labels]:
        return input_bits(self._points[indices]), self._labels[indices]

    def digest(self) -> str:
        digest = sha256(self._points.astype('>u4', copy=False).tobytes())
        digest.update(self._labels)
        return digest.hexdigest()


def _sample_simon(rows: int, meter: Meter) -> SimonWords:
    meter.check()
    points = np.asarray(SystemRandom().sample(range(2**32), rows), dtype=np.uint32)
    meter.check()
    return points


def make_simon_panels(meter: Meter, *, train_rows: int, test_rows: int,
                      sample: Callable[[int, Meter], SimonWords], draw: Callable[[int], int],
                      encrypt: BatchOracle) -> Callable[[str], Panel]:
    if any(type(rows) is not int or rows <= 0 for rows in (train_rows, test_rows)):
        raise ValueError('invalid SIMON panel sizes')
    total = train_rows + test_rows
    meter.check()
    points = sample(total, meter)
    if not _words(points, total) or np.unique(points).size != total:
        raise ValueError('SIMON panels require disjoint uint32 points')
    owned = np.frombuffer(points.tobytes(), dtype=np.uint32)
    key = _draw(draw)
    meter.check()
    attempted: set[str] = set()
    lock = Lock()

    def label(split: str) -> Panel:
        if not lock.acquire(blocking=False):
            raise ValueError('label panel request is not reentrant')
        try:
            if type(split) is not str or split not in ('train', 'test') or split in attempted:
                raise ValueError('invalid or repeated SIMON split')
            attempted.add(split)
            rows = owned[:train_rows] if split == 'train' else owned[train_rows:]
            labels = np.empty((len(rows), 32), dtype=np.uint8)
            for start in range(0, len(rows), MAX_BATCH):
                section = slice(start, start + MAX_BATCH)
                chunk = rows[section]
                meter.reserve('real_blocks', len(chunk))
                result = encrypt(chunk, key, config.ROUNDS['simon'])
                if not _words(result, len(chunk)) or np.shares_memory(result, owned):
                    raise ValueError('invalid SIMON label response')
                meter.complete('real_blocks', len(chunk))
                octets = result.astype('>u4', copy=False).view(np.uint8).reshape(-1, 4)
                labels[section] = np.unpackbits(octets, axis=1, bitorder='big')
            panel = SimonPanel(rows, labels)
            meter.check()
            return panel
        finally:
            lock.release()

    return label


def simon_gate(meter: Meter, scalar: Callable[[int, SimonKey, int], int],
               batch: BatchOracle) -> None:
    # Official 32-round KAT (two blocks), then seven fixed four-round comparisons
    # (fourteen blocks). The latter verify the label path and high/low packing.
    kat.check(meter, scalar, batch)
    rounds = config.ROUNDS['simon']
    for mask in (0, 1, 0x8000, 0x10000, 0x80000000, 0x55555555, 0xffffffff):
        point = kat._POINT ^ mask
        meter.reserve('real_blocks', 1)
        expected = scalar(point, kat._PUBLIC_KEY, rounds)
        if type(expected) is not int or not 0 <= expected < 2**32:
            raise ValueError('invalid SIMON scalar gate result')
        meter.complete('real_blocks', 1)
        supplied = np.array([point], dtype=np.uint32)
        meter.reserve('real_blocks', 1)
        result = batch(supplied, kat._PUBLIC_KEY, rounds)
        if (not _words(result, 1) or not _words(supplied, 1) or np.shares_memory(result, supplied)
                or int(supplied[0]) != point or int(result[0]) != expected):
            raise ValueError('SIMON four-round gate mismatch')
        meter.complete('real_blocks', 1)
    meter.check()


def gate(cipher: str, meter: Meter) -> None:
    if cipher == 'present':
        present.gate(meter)
    elif cipher == 'simon':
        from cipher_lab.ciphers import simon32

        simon_gate(meter, simon32.encrypt_scalar, simon32.encrypt_batch)
    else:
        raise ValueError('unknown routed-LSTM cipher')


def stage(cipher: str, meter: Meter) -> Callable[[str], Panel]:
    """Stage one cipher's splits and private key after its public gate passes."""
    preceding_cells = config.CIPHERS.index(cipher)
    expected = config.counts(preceding_cells, kat=True)['real_blocks']
    actual = meter.snapshot()
    if any(actual[f'{status}_real_blocks'] != expected for status in ('attempted', 'completed')):
        raise ValueError('public gate required before staging')
    if cipher == 'present':
        rounds = config.ROUNDS[cipher]
        label = present.production_panels(meter, {rounds: config.TRAIN_ROWS}, config.TEST_ROWS)
        return lambda split: label(rounds, split)
    from cipher_lab.ciphers import simon32

    return make_simon_panels(meter, train_rows=config.TRAIN_ROWS, test_rows=config.TEST_ROWS,
                             sample=_sample_simon, draw=SystemRandom().getrandbits,
                             encrypt=simon32.encrypt_batch)
