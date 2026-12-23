"""Shared R8 panels for end-to-end fusion: direct TRAIN/DEV C_8, S_7 kept only for TEST."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from threading import Lock
from typing import cast

import numpy as np

from cipher_lab.execution import Meter

from ..simeck_r3_predicted_pair import data as base
from ..simeck_r3_predicted_pair.data import Floats as Floats
from ..simeck_r3_predicted_pair.data import Labels as Labels
from ..simeck_r3_predicted_pair.data import Panel as Panel
from ..simeck_r3_predicted_pair.data import Predict as Predict
from ..simeck_r3_predicted_pair.data import Words as Words
from ..skinny_r8_peel_pair.data import _KEY_BYTES as _KEY_BYTES
from ..skinny_r8_peel_pair.data import _immutable_labels as _immutable_labels
from ..skinny_r8_peel_pair.data import _key_words as _key_words
from ..skinny_r8_peel_pair.data import _packed as _packed
from ..skinny_r8_peel_pair.data import _panel as _panel
from ..skinny_r8_peel_pair.data import _prefix7 as _prefix7
from ..skinny_r8_peel_pair.data import _round8 as _round8
from ..skinny_r8_peel_pair.data import _sample as _sample
from ..skinny_r8_peel_pair.data import read_key as read_key
from ..skinny_r8_peel_pair.data import verify_public as verify_public
from . import config

_SPLITS = ('train', 'dev', 'test')
_STATUSES = ('attempted', 'completed')
# Share the public representation/batching primitives, not the old recipe.
_unpack, _binary, _canonical = base._unpack, base._binary, base._canonical
_ARMS = config.ARMS
_UNITS = ('round8_direct_blocks', 'test_prefix7_blocks', 'test_round8_blocks')


def score_peel(peel_words_0: Words, peel_words_1: Words, s7_0: Words, s7_1: Words
               ) -> dict[str, object]:
    """Read-only post-hoc aggregate of peeler exactness against the in-memory true S_7.

    Exposes counts only: whole-block hits per half, the pair intersection and bit-level
    totals. No S_7, S_hat_7, keyed state or digest ever leaves this function.
    """
    rows = len(s7_0)
    for vector in (peel_words_0, peel_words_1, s7_0, s7_1):
        if (type(vector) is not np.ndarray or vector.dtype != np.uint64
                or vector.ndim != 1 or vector.shape != (rows,)):
            raise ValueError('expected aligned UINT64 word vectors')
    if rows < 1:
        raise ValueError('expected a nonempty TEST row count')
    exact_0, exact_1 = peel_words_0 == s7_0, peel_words_1 == s7_1
    half0, half1 = int(np.count_nonzero(exact_0)), int(np.count_nonzero(exact_1))
    both = int(np.count_nonzero(exact_0 & exact_1))
    total_blocks = 2 * rows
    total_bits = 64 * total_blocks
    wrong = int(np.bitwise_count(np.bitwise_xor(peel_words_0, s7_0)).sum()) + int(
        np.bitwise_count(np.bitwise_xor(peel_words_1, s7_1)).sum())
    bit_correct = total_bits - wrong
    return {
        'total_blocks': total_blocks, 'exact_blocks': half0 + half1,
        'half0_exact': half0, 'half1_exact': half1, 'both_exact_pairs': both,
        'total_bits': total_bits, 'bit_correct': bit_correct,
        'bit_accuracy': bit_correct / total_bits, 'block_accuracy': (half0 + half1) / total_blocks,
    }


@dataclass(frozen=True, slots=True)
class Panels:
    """Public audit, one-shot split preparation, per-arm panel access and release.

    ``receipts`` holds the exact per-split Meter deltas (block counts only) so the
    trainer can split ``real_blocks`` into direct-R8, TEST prefix-7 and TEST round-8
    work; it is a pure count ledger and never carries digests or keyed material.
    The true ``S_7`` of TEST is retained strictly in memory for ``score_peel``.
    """

    audit: dict[str, object]
    receipts: dict[str, dict[str, int]]
    _prepare: Callable[[str], None] = field(repr=False, compare=False)
    _panel: Callable[[str, str], base.Panel] = field(repr=False, compare=False)
    _release: Callable[[str], None] = field(repr=False, compare=False)
    _score_peel: Callable[[Words, Words], dict[str, object]] = field(
        repr=False, compare=False)

    def prepare(self, split: str) -> None:
        self._prepare(split)

    def panel(self, split: str, arm: str) -> base.Panel:
        return self._panel(split, arm)

    def train(self, arm: str) -> base.Panel:
        return self._panel('train', arm)

    def release(self, split: str) -> None:
        self._release(split)

    def score_peel(self, peel_words_0: Words, peel_words_1: Words) -> dict[str, object]:
        """Aggregate the thresholded TEST peels against the in-memory true S_7."""
        return self._score_peel(peel_words_0, peel_words_1)


def _production(meter: Meter, key_id: str, *, sizes: dict[str, int] | None = None,
                seed: int = config.SPLIT_SEED, domain: str = config.DOMAIN,
                chunk: int = config.CHUNK_ROWS) -> Panels:
    """Read the pinned key, then admit anchors and ciphertexts on split request."""
    meter.check()
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('invalid e2e-fusion provider identity')
    sizes = dict(config.SPLIT_ROWS) if sizes is None else dict(sizes)
    if (set(sizes) != set(_SPLITS)
            or any(type(n) is not int or n <= 0 or n % 2 for n in sizes.values())
            or type(chunk) is not int or not 0 < chunk <= base._CHUNK_LIMIT):
        raise ValueError('invalid e2e-fusion batching')
    key, key_sha = read_key(key_id)
    if (type(key) is not bytes or len(key) != _KEY_BYTES
            or type(key_sha) is not str or sha256(key).hexdigest() != key_sha):
        raise ValueError('invalid synthetic key')
    words = _key_words(key)
    meter.check()

    panels: dict[tuple[str, str], base.Panel] = {}
    released: set[str] = set()
    seen_points: list[Words] = []
    claimed: dict[str, int] = {}
    digests: dict[str, dict[str, str]] = {
        name: {} for name in ('plaintext_sha256', 'mask_sha256', 'label_sha256')}
    receipts: dict[str, dict[str, int]] = {}
    true_states: dict[str, tuple[Words, Words]] = {}
    # Public receipts only: anchors, masks and labels. No digest of S_7 or C_8 is recorded.
    audit: dict[str, object] = {
        'key_id': key_id, 'key_sha256': key_sha, 'difference': config.DIFFERENCE,
        'source_round': config.SOURCE_ROUND, 'target_round': config.TARGET_ROUND,
        'split_rows': claimed, **digests,
    }
    failed = False
    active = Lock()

    def _delta(before: dict[str, object], after: dict[str, object], status: str) -> int:
        return (cast(int, after[f'{status}_real_blocks'])
                - cast(int, before[f'{status}_real_blocks']))

    def _record(receipt: dict[str, int], unit: str, before: dict[str, object],
                after: dict[str, object]) -> None:
        for status in _STATUSES:
            receipt[f'{status}_{unit}'] = _delta(before, after, status)

    def prepare(split: str) -> None:
        nonlocal failed
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown e2e-fusion split')
        if not active.acquire(blocking=False):
            raise ValueError('e2e-fusion request already active')
        try:
            if failed:
                raise ValueError('e2e-fusion admission failed on an earlier request')
            if split in claimed:
                if split in released:
                    raise ValueError(f'{split} panels were released')
                return
            if split != _SPLITS[len(claimed)]:
                raise ValueError('e2e-fusion splits must be admitted in train/dev/test order')
            failed = True
            points, masks, labels = _sample(split, sizes[split], seed, domain)
            second = points ^ masks
            split_blocks = np.union1d(points, second)
            # Disjointness over BOTH halves is checked before any cipher block is spent.
            if any(np.intersect1d(split_blocks, other, assume_unique=True).size
                   for other in seen_points):
                raise ValueError('plaintext anchors overlap an earlier split')
            receipt = {f'{status}_{unit}': 0 for status in _STATUSES for unit in _UNITS}
            receipts[split] = receipt
            c8_0: Words
            c8_1: Words
            if split != 'test':
                # TRAIN and DEV go straight to C_8; S_7 is never built for them.
                started = meter.snapshot()
                try:
                    c8_0 = base._call(meter, 'real_blocks', points,
                                      lambda x: _packed(x, words, 0, config.SOURCE_ROUND), chunk)
                    c8_1 = base._call(meter, 'real_blocks', second,
                                      lambda x: _packed(x, words, 0, config.SOURCE_ROUND), chunk)
                finally:
                    _record(receipt, 'round8_direct_blocks', started, meter.snapshot())
            else:
                # TEST alone needs the true S_7: [0, 7) prefix then [7, 8) continuation.
                started = meter.snapshot()
                try:
                    s7_0 = base._call(meter, 'real_blocks', points,
                                      lambda x: _prefix7(x, key, config.TARGET_ROUND), chunk)
                    s7_1 = base._call(meter, 'real_blocks', second,
                                      lambda x: _prefix7(x, key, config.TARGET_ROUND), chunk)
                finally:
                    after_prefix = meter.snapshot()
                    _record(receipt, 'test_prefix7_blocks', started, after_prefix)
                try:
                    c8_0 = base._call(meter, 'real_blocks', s7_0,
                                      lambda x: _round8(x, key, config.SOURCE_ROUND), chunk)
                    c8_1 = base._call(meter, 'real_blocks', s7_1,
                                      lambda x: _round8(x, key, config.SOURCE_ROUND), chunk)
                finally:
                    _record(receipt, 'test_round8_blocks', after_prefix, meter.snapshot())
                true_states[split] = (s7_0, s7_1)

            meter.check()
            seen_points.append(split_blocks)
            digests['plaintext_sha256'][split] = sha256(_canonical(points)).hexdigest()
            digests['mask_sha256'][split] = sha256(_canonical(masks)).hexdigest()
            digests['label_sha256'][split] = sha256(labels.tobytes()).hexdigest()
            claimed[split] = sizes[split]
            audit['rows'] = sum(claimed.values())
            shared_labels = _immutable_labels(labels)
            # Both arms read the same (C_8^0, C_8^1); only the network init differs.
            for arm in _ARMS:
                panels[split, arm] = _panel(c8_0, c8_1, shared_labels)
            failed = False
        finally:
            active.release()

    def panel(split: str, arm: str) -> base.Panel:
        if failed:
            raise ValueError('e2e-fusion admission failed on an earlier request')
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown e2e-fusion split')
        if split not in claimed:
            raise ValueError('split must be prepared before its panels')
        if split in released:
            raise ValueError(f'{split} panels were released')
        if type(arm) is not str or arm not in _ARMS:
            raise ValueError('unknown e2e-fusion arm')
        return panels[split, arm]

    def score(peel_words_0: Words, peel_words_1: Words) -> dict[str, object]:
        if failed:
            raise ValueError('e2e-fusion admission failed on an earlier request')
        if 'test' not in true_states:
            raise ValueError('true S_7 is retained in memory for TEST only')
        s7_0, s7_1 = true_states['test']
        return score_peel(peel_words_0, peel_words_1, s7_0, s7_1)

    def release(split: str) -> None:
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown e2e-fusion split')
        if split not in claimed:
            raise ValueError('split must be prepared before its release')
        if split in released:
            raise ValueError(f'{split} panels were already released')
        released.add(split)
        # Keep audit, claimed and seen_points; drop cached panels and the in-memory S_7.
        for arm in _ARMS:
            panels.pop((split, arm), None)
        true_states.pop(split, None)

    return Panels(audit, receipts, prepare, panel, release, score)


def production(key_id: str, meter: Meter) -> Panels:
    """Fixed defaults only: pinned key archive, no fresh key, no early TEST release."""
    return _production(meter, key_id)
