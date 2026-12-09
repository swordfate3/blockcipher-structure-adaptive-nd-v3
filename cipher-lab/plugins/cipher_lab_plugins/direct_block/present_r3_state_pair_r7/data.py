"""Deterministic R3-state pairs and deferred R7 continuations for PRESENT-80 K01."""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from struct import iter_unpack
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter

from ..present_r3_key_control import config as historical_config
from ..present_r3_key_control import data as historical
from ..present_r3_r7_screen import data as screen
from ..present_w3_10_distill.data import StudentPanel
from ..present_w3_10_pair.data import _draw as _draw
from ..routed_lstm.cross_key_data import read_batch
from . import config

_SPLITS = ('train', 'dev', 'test')
_MAX_REJECTIONS = 4_096
Words = NDArray[np.uint64]
Labels = NDArray[np.uint8]


class StatePairingError(screen.ScreeningError):
    """A materialized state panel failed validation. Public evidence is in audit."""


def _recipe() -> tuple[dict[str, int], int, str, int]:
    sizes, seed, domain = dict(config.SPLIT_ROWS), config.SPLIT_SEED, config.DOMAIN
    difference = config.DIFFERENCE
    if (set(sizes) != set(_SPLITS)
            or any(type(rows) is not int or rows <= 0 or rows % 2 for rows in sizes.values())
            or type(seed) is not int or not 0 <= seed < (1 << 64)
            or type(domain) is not str or not domain or not domain.isascii() or '\0' in domain
            or type(difference) is not int or not 0 < difference < (1 << 64)
            or config.SLOTS != ('true', 'predicted')):
        raise ValueError('invalid R3 state-pair recipe')
    return sizes, seed, domain, difference


def _sample(split: str, rows: int, seen: set[int], meter: Meter, *, seed: int,
            domain: str, difference: int) -> tuple[Words, Words]:
    def accepted(purpose: str, count: int, excluded: set[int], *, unique: bool) -> Words:
        meter.check()
        raw = _draw(split, purpose, seed, count + _MAX_REJECTIONS, domain)
        values = np.empty(count, dtype=np.uint64)
        index = 0
        for attempt, (word,) in enumerate(iter_unpack('<Q', raw)):
            if attempt % 4096 == 0:
                meter.check()
            if word in excluded:
                continue
            values[index] = word
            index += 1
            if unique:
                excluded.add(word)
            if index == count:
                return values
        raise ValueError(f'{split} {purpose} draw ceiling')

    anchors = accepted('anchors', rows, seen, unique=True)
    masks = np.full(rows, difference, dtype=np.uint64)
    masks[rows // 2:] = accepted('negative-mask', rows // 2, {0, difference}, unique=False)
    meter.check()
    ranks = np.frombuffer(_draw(split, 'shuffle', seed, rows, domain), dtype='<u8')
    # Independent ranks interleave the two mask classes while moving each row as a unit.
    order = np.argsort(ranks, kind='stable')
    return anchors[order], masks[order]


def _pair(anchors: Words, masks: Words, difference: int) -> tuple[Words, Labels]:
    states = np.column_stack((anchors, anchors ^ masks))
    state_xor = states[:, :1] ^ states[:, 1:]
    labels = (state_xor == difference).astype(np.uint8)
    if (not np.array_equal(state_xor[:, 0], masks) or np.any(state_xor == 0)
            or np.count_nonzero(labels) != len(masks) // 2):
        raise ValueError('invalid R3 state-pair masks or label balance')
    return states, labels


def production(meter: Meter, work: dict[str, int]) -> screen.Panels:
    """Draw anchors and masks now. Realize states only on a one-shot split request."""
    screen._ledger(work)
    meter.check()
    sizes, seed, domain, difference = _recipe()
    location = os.environ.get('PRESENT_R3_KEY_BATCH')
    if not location:
        raise ValueError('key batch unavailable')
    path = Path(location).absolute()
    pin, count = historical_config.KEY_BATCH_SHA256, historical_config.KEY_COUNT

    def snapshot_key() -> tuple[int, int, int]:
        meter.check()
        # K01 is the first entry in the pinned synthetic archive.
        key = screen._key(read_batch(path, pin, count))
        meter.check()
        return key

    snapshot_key()
    history_audit, history = historical._plaintext(meter)
    seen = {int(point) for split in ('train', 'test') for point in history[split]}
    parts = {split: _sample(split, sizes[split], seen, meter, seed=seed, domain=domain,
                            difference=difference) for split in _SPLITS}
    del seen, history
    meter.check()

    state_digests: dict[str, dict[str, str]] = {}
    audit: dict[str, object] = {
        'split_rows': sizes.copy(),
        'anchor_sha256': {s: screen._digest(p[0]) for s, p in parts.items()},
        'mask_sha256': {s: screen._digest(p[1]) for s, p in parts.items()},
        'key_id': 'K01', 'key_batch_sha256': pin, 'history': history_audit,
        'split_seed': seed, 'split_domain': domain, 'difference': difference,
        'label_boundary': 'r3-state', 'suffix_rounds': [4, 5, 6, 7],
        'state_pair_sha256': state_digests,
    }
    train_audit: dict[str, object] = {}
    claimed: dict[str, dict[str, Words]] = {}
    attempted: set[str] = set()
    active = Lock()

    @contextmanager
    def request(split: str) -> Iterator[None]:
        if not active.acquire(blocking=False):
            raise ValueError('R3 state-pair request is not reentrant')
        try:
            if split in attempted:
                raise ValueError(f'{split} R3 state-pair panel already requested')
            attempted.add(split)
            meter.check()
            yield
            meter.check()
        finally:
            active.release()

    def claim(split: str, slot: str, pairs: Words) -> None:
        meter.check()
        state_digests.setdefault(split, {})[slot] = digest = screen._digest(pairs)
        unique = np.unique(pairs)
        evidence: dict[str, object] = {
            'split': split, 'slot': slot, 'rows': len(pairs), 'state_pair_sha256': digest,
            'unique_endpoints': len(unique),
        }
        failure_audit = {**train_audit, 'state_endpoint_failure': evidence}
        if len(unique) != pairs.size:
            raise StatePairingError(f'{split} {slot} duplicate R3 state endpoints', failure_audit)
        for prior_split, arms in claimed.items():
            if prior_split == split:
                # TRAIN arms intentionally share their correctly predicted pairs.
                continue
            for prior_slot, prior in arms.items():
                meter.check()
                overlap = np.intersect1d(unique, prior, assume_unique=True).size
                if overlap:
                    evidence.update(prior_split=prior_split, prior_slot=prior_slot,
                                    overlapping_endpoints=overlap)
                    raise StatePairingError(f'{split} {slot} R3 state endpoints overlap',
                                            failure_audit)
        claimed.setdefault(split, {})[slot] = unique
        meter.check()

    def train(predict: screen.Predict) -> screen.TrainingBatch:
        if not callable(predict):
            raise ValueError('predict must be callable')
        with request('train'):
            key = snapshot_key()
            points, masks = parts['train']
            true = screen._cipher(meter, work, 'reference_r3_blocks', points, key, (3,))[:, 0]
            true_pairs, labels = _pair(true, masks, difference)
            claim('train', 'true', true_pairs)
            predicted = screen._predict_words(meter, work, predict, points)
            predicted_pairs, predicted_labels = _pair(predicted, masks, difference)
            if not np.array_equal(predicted_labels, labels):
                raise ValueError('TRAIN state-pair labels disagree')
            claim('train', 'predicted', predicted_pairs)
            correct = true == predicted
            positive = int(np.count_nonzero(labels))
            batch_audit: dict[str, object] = {
                'rows': len(points), 'correct_anchors': int(np.count_nonzero(correct)),
                'positive_rows': positive, 'negative_rows': len(points) - positive,
            }
            try:
                true7 = screen._resume(meter, work, true_pairs, key)
                predicted7 = screen._resume(meter, work, predicted_pairs, key)
            except ValueError as error:
                raise StatePairingError('TRAIN continuation failed', batch_audit) from error
            endpoint_equal = (true7 == predicted7).reshape(-1, 2)
            batch_audit['consistent_r7_pairs'] = int(np.count_nonzero(endpoint_equal.all(axis=1)))
            # The same fixed suffix is a permutation and the mask is shared by both arms.
            if not np.all(endpoint_equal == correct[:, None]):
                raise StatePairingError('TRAIN continuation disagrees with R3 anchor equality',
                                        batch_audit)
            index = np.arange(len(points), dtype=np.intp)
            panels: dict[str, StudentPanel] = {}
            for slot, cipher in (('true', true7), ('predicted', predicted7)):
                meter.check()
                panels[slot] = screen._student(index, cipher, labels)
            train_audit.update(batch_audit)
            return screen.TrainingBatch(panels, batch_audit)

    def panel(split: str) -> StudentPanel:
        if type(split) is not str or split not in ('dev', 'test'):
            raise ValueError('invalid R3 state-pair evaluation split')
        with request(split):
            key = snapshot_key()
            points, masks = parts[split]
            true = screen._cipher(meter, work, 'reference_r3_blocks', points, key, (3,))[:, 0]
            pairs, labels = _pair(true, masks, difference)
            claim(split, 'true', pairs)
            cipher = screen._resume(meter, work, pairs, key)
            meter.check()
            return screen._student(np.arange(len(points), dtype=np.intp), cipher, labels)

    return screen.Panels(audit, train, panel)
