"""Shared R8 panels with keyless unmix and frozen CPU peel for four arms per key."""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from struct import unpack
from threading import Lock
from typing import cast

import numpy as np

from cipher_lab.ciphers import prefix64, speck64
from cipher_lab.execution import Meter, Stopped

from ..routed64_frontier import key_archive
from ..simeck_r3_predicted_pair import data as base
from ..simeck_r3_predicted_pair.data import Floats as Floats
from ..simeck_r3_predicted_pair.data import Labels as Labels
from ..simeck_r3_predicted_pair.data import Panel as Panel
from ..simeck_r3_predicted_pair.data import Predict as Predict
from ..simeck_r3_predicted_pair.data import Words as Words
from . import config

_SPLITS = ('train', 'dev', 'test')
# Share the public representation/batching primitives, not the old cipher or recipe.
_unpack, _binary, _canonical = base._unpack, base._binary, base._canonical
_LOW = np.uint64(0xFFFFFFFF)
_HIGH_SHIFT = np.uint64(32)
_ROT = np.uint32(3)
_WIDTH = np.uint32(32)
_ARMS = config.ARMS


def read_key(key_id: str) -> tuple[bytes, str]:
    """Read old80 in place; SPECK K01/K02 occupy [48,64)/[64,80)."""
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown synthetic key id')
    try:
        location = os.environ.get(config.KEY_ARCHIVE_ENV, '')
        pin = os.environ.get(config.KEY_ARCHIVE_SHA_ENV, '')
        if not location or pin != config.KEY_ARCHIVE_SHA256:
            raise ValueError('invalid key binding')
        raw = key_archive.read(Path(location), pin)
        if type(raw) is not bytes or len(raw) != 80 or sha256(raw).hexdigest() != pin:
            raise ValueError('invalid key binding')
        offset = 48 + 16 * config.KEY_IDS.index(key_id)
        key = raw[offset:offset + 16]
    except Stopped:
        raise
    except Exception:
        pass
    else:
        if type(key) is bytes and len(key) == 16:
            return key, sha256(key).hexdigest()
    raise ValueError('invalid key archive')


def _key_words(key: bytes) -> tuple[int, ...]:
    if type(key) is not bytes or len(key) != 16:
        raise ValueError('expected a 16-byte SPECK key')
    return unpack('>4I', key)[::-1]


def public_unmix(words: Words) -> Words:
    """Keyless inverse of the SPECK low word for round 8: ``y_7 = ROR3(y_8 ^ x_8)``.

    The high word ``x_8`` is returned unchanged. Zero cipher blocks are spent, the
    result is a fresh contiguous array that never aliases the input, and no key,
    schedule or round-key material is consulted.
    """
    if (type(words) is not np.ndarray or words.dtype != np.uint64 or words.ndim != 1
            or not len(words) or not words.flags.c_contiguous):
        raise ValueError('expected a nonempty contiguous UINT64 word vector')
    x8 = (words >> _HIGH_SHIFT).astype(np.uint32)
    y8 = words.astype(np.uint32)
    t = y8 ^ x8
    y7 = (t >> _ROT) | (t << (_WIDTH - _ROT))
    return np.ascontiguousarray((x8.astype(np.uint64) << _HIGH_SHIFT) | y7.astype(np.uint64))


def _scalar(points: Words, key: bytes, rounds: int) -> Words:
    return prefix64.encrypt(config.CIPHER, points, key, rounds)


def _packed(points: Words, words: tuple[int, ...], start: int, stop: int) -> Words:
    return speck64._crypt_batch(points, words, start, stop)


def _prefix7(points: Words, key: bytes, rounds: int) -> Words:
    if type(rounds) is not int or rounds != config.TARGET_ROUND:
        raise ValueError('SPECK prefix must be [0, 7)')
    return _packed(points, _key_words(key), 0, rounds)


def _round8(states: Words, key: bytes, rounds: int) -> Words:
    if type(rounds) is not int or rounds != config.SOURCE_ROUND:
        raise ValueError('SPECK round-8 step must be half-open [7, 8)')
    return _packed(states, _key_words(key), config.TARGET_ROUND, rounds)


@dataclass(frozen=True, slots=True)
class _Seams:
    """Explicit cipher/key seams; production always builds the fixed defaults."""

    prefix7: Callable[[Words, bytes, int], Words]
    round8: Callable[[Words, bytes, int], Words]


def _seams() -> _Seams:
    return _Seams(prefix7=_prefix7, round8=_round8)


def _peel_words(meter: Meter, predict: Predict, words: Words, batch: int,
                pack_rows: int) -> Words:
    """Apply the frozen CPU predictor to one half; raw logits in, MSB0 words out.

    The predictor sees exactly one half at a time and never receives labels. Each
    ``forward_rows`` charge is one predictor row; the threshold is exactly ``>= 0``.
    Packs directly into the pre-allocated uint64 vector per batch to avoid a full
    [N, 64] boolean allocation.
    """
    out = np.empty(len(words), dtype=np.uint64)
    for start in range(0, len(words), pack_rows):
        stop = min(start + pack_rows, len(words))
        for at in range(start, stop, batch):
            end = min(at + batch, stop)
            rows = end - at
            inputs = _binary(words[at:end]).astype(np.float32)
            meter.check()
            meter.reserve('forward_rows', rows)
            try:
                result = predict(inputs)
            except Stopped:
                raise
            except Exception:
                raise ValueError('peel predictor failed') from None
            if (type(result) is not np.ndarray or result.dtype != np.float32
                    or result.shape != (rows, 64) or not np.isfinite(result).all()):
                raise ValueError('invalid peel predictor response')
            meter.complete('forward_rows', rows)
            out[at:end] = base._words(result >= 0.)
    return out


def _sample(split: str, rows: int, seed: int, domain: str) -> tuple[Words, Words, Labels]:
    """One fixed SHAKE stream per split; masks are balanced and rows reordered once."""
    if split not in _SPLITS or type(rows) is not int or rows <= 0 or rows % 2:
        raise ValueError('invalid split sample size')
    half = rows // 2

    def draw(purpose: str, size: int) -> Words:
        return np.frombuffer(base._draw(split, purpose, seed, size, domain),
                             dtype='<u8').astype(np.uint64)

    points = draw('anchors', rows)
    if np.unique(points).size != rows:
        raise ValueError('duplicate plaintext anchor')
    candidates = draw('masks', half + 8)
    valid = candidates[(candidates != 0) & (candidates != config.DIFFERENCE)]
    if len(valid) < half:
        raise ValueError('negative mask draw ceiling')
    masks = np.empty(rows, dtype=np.uint64)
    masks[:half], masks[half:] = config.DIFFERENCE, valid[:half]
    order = np.argsort(draw('order', rows), kind='stable')
    labels = (masks == config.DIFFERENCE).astype(np.uint8).reshape(rows, 1)
    return points[order], masks[order], labels[order]


def verify_public(meter: Meter) -> int:
    """Two full KAT paths, R7/[7,8)/R8 split-versus-direct and keyless unmix; 18 blocks.

    Every path reserves and completes independently, so partial failure preserves
    spent calls rather than falsely crediting an all-or-nothing bulk receipt.
    No private archive or neural model is accessed.
    """
    key = bytes.fromhex('1b1a1918131211100b0a090803020100')
    one = np.array([0x3B7265747475432D], dtype=np.uint64)
    words = _key_words(key)
    scalar = base._call(meter, 'real_blocks', one, lambda x: _scalar(x, key, 27),
                        config.CHUNK_ROWS)
    packed = base._call(meter, 'real_blocks', one, lambda x: _packed(x, words, 0, 27),
                        config.CHUNK_ROWS)
    if scalar.tolist() != [0x8C6FA548454E028B] or not np.array_equal(scalar, packed):
        raise ValueError('public SPECK KAT mismatch')
    points = np.array([one[0], 0, 2**64 - 1, 0xF0010000ABCD7890], dtype=np.uint64)
    s7_packed = base._call(meter, 'real_blocks', points,
                           lambda x: _packed(x, words, 0, config.TARGET_ROUND),
                           config.CHUNK_ROWS)
    s7_scalar = base._call(meter, 'real_blocks', points,
                           lambda x: _scalar(x, key, config.TARGET_ROUND), config.CHUNK_ROWS)
    if not np.array_equal(s7_packed, s7_scalar):
        raise ValueError('public SPECK R7 prefix mismatch')
    c8_split = base._call(meter, 'real_blocks', s7_packed,
                          lambda x: _packed(x, words, config.TARGET_ROUND, config.SOURCE_ROUND),
                          config.CHUNK_ROWS)
    c8_direct = base._call(meter, 'real_blocks', points,
                           lambda x: _scalar(x, key, config.SOURCE_ROUND), config.CHUNK_ROWS)
    if not np.array_equal(c8_split, c8_direct):
        raise ValueError('public SPECK split/direct R8 mismatch')
    u = public_unmix(c8_split)
    if (not np.array_equal(u & _LOW, s7_packed & _LOW)
            or not np.array_equal(u >> _HIGH_SHIFT, c8_split >> _HIGH_SHIFT)):
        raise ValueError('public keyless unmix mismatch')
    meter.check()
    return config.KAT_BLOCK_LIMIT


def _immutable_labels(labels: Labels) -> Labels:
    """Bytes backing the view keep the shared ordered labels immutable."""
    return np.frombuffer(labels.tobytes(), dtype=np.uint8).reshape(-1, 1)


def _panel(h0: Words, h1: Words, immutable_labels: Labels) -> base.Panel:
    outputs = np.ascontiguousarray(np.column_stack((h0, h1)))
    outputs.flags.writeable = False
    return base.Panel(outputs, immutable_labels)


@dataclass(frozen=True, slots=True)
class Panels:
    """Public audit, one-shot split preparation, per-arm panel access and release.

    ``receipts`` holds the exact per-split Meter deltas (block and row counts only) so
    the trainer can split ``real_blocks`` into prefix-7 and round-8 work; it is a pure
    count ledger and never carries digests or keyed material.
    """

    audit: dict[str, object]
    receipts: dict[str, dict[str, int]]
    _prepare: Callable[[str], None] = field(repr=False, compare=False)
    _panel: Callable[[str, str], base.Panel] = field(repr=False, compare=False)
    _release: Callable[[str], None] = field(repr=False, compare=False)

    def prepare(self, split: str) -> None:
        self._prepare(split)

    def panel(self, split: str, arm: str) -> base.Panel:
        return self._panel(split, arm)

    def train(self, arm: str) -> base.Panel:
        return self._panel('train', arm)

    def release(self, split: str) -> None:
        self._release(split)


def _production(meter: Meter, key_id: str, predict: Predict, *,
                seams: _Seams | None = None, sizes: dict[str, int] | None = None,
                seed: int = config.SPLIT_SEED, domain: str = config.DOMAIN,
                chunk: int = config.CHUNK_ROWS, batch: int = config.BATCH_SIZE,
                pack_rows: int = config.CHUNK_ROWS) -> Panels:
    """Read the pinned key, then admit anchors, ciphertexts and peels on split request."""
    meter.check()
    if type(key_id) is not str or key_id not in config.KEY_IDS or not callable(predict):
        raise ValueError('invalid peel-pair provider identity')
    sizes = dict(config.SPLIT_ROWS) if sizes is None else dict(sizes)
    if (set(sizes) != set(_SPLITS)
            or any(type(n) is not int or n <= 0 or n % 2 for n in sizes.values())
            or type(chunk) is not int or not 0 < chunk <= base._CHUNK_LIMIT
            or type(batch) is not int or batch <= 0
            or type(pack_rows) is not int or pack_rows <= 0):
        raise ValueError('invalid peel-pair batching')
    seam = _seams() if seams is None else seams
    key, key_sha = read_key(key_id)
    if (type(key) is not bytes or len(key) != base._KEY_BYTES
            or type(key_sha) is not str or sha256(key).hexdigest() != key_sha):
        raise ValueError('invalid synthetic key')
    meter.check()

    panels: dict[tuple[str, str], base.Panel] = {}
    released: set[str] = set()
    seen_points: list[Words] = []
    claimed: dict[str, int] = {}
    digests: dict[str, dict[str, str]] = {
        name: {} for name in ('plaintext_sha256', 'mask_sha256', 'label_sha256')}
    unmix_exact: dict[str, int] = {}
    peel_exact: dict[str, dict[str, int]] = {}
    receipts: dict[str, dict[str, int]] = {}
    # Public receipts only: anchors, masks, labels and aggregate exactness counts.
    # No digest of S_7, C_8, S_hat_7 or unmix(C_8) is ever recorded.
    audit: dict[str, object] = {
        'key_id': key_id, 'key_sha256': key_sha, 'difference': config.DIFFERENCE,
        'source_round': config.SOURCE_ROUND, 'target_round': config.TARGET_ROUND,
        'split_rows': claimed, **digests,
        'unmix_low_word_exact_blocks': unmix_exact, 'peel_exact_blocks': peel_exact,
    }
    failed = False
    active = Lock()

    def prepare(split: str) -> None:
        nonlocal failed
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown peel-pair split')
        if not active.acquire(blocking=False):
            raise ValueError('peel-pair request already active')
        try:
            if failed:
                raise ValueError('peel-pair admission failed on an earlier request')
            if split in claimed:
                if split in released:
                    raise ValueError(f'{split} panels were released')
                return
            if split != _SPLITS[len(claimed)]:
                raise ValueError('peel-pair splits must be admitted in train/dev/test order')
            failed = True
            points, masks, labels = _sample(split, sizes[split], seed, domain)
            second = points ^ masks
            split_blocks = np.union1d(points, second)
            if any(np.intersect1d(split_blocks, other, assume_unique=True).size
                   for other in seen_points):
                raise ValueError('plaintext anchors overlap an earlier split')
            split_receipt = {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
                             for unit in ('prefix7_blocks', 'round8_blocks', 'predictor_rows')}
            receipts[split] = split_receipt

            started = meter.snapshot()
            try:
                s7_0 = base._call(meter, 'real_blocks', points,
                                  lambda x: seam.prefix7(x, key, config.TARGET_ROUND), chunk)
                s7_1 = base._call(meter, 'real_blocks', second,
                                  lambda x: seam.prefix7(x, key, config.TARGET_ROUND), chunk)
            finally:
                after_prefix = meter.snapshot()
                for status in ('attempted', 'completed'):
                    split_receipt[f'{status}_prefix7_blocks'] = (
                        cast(int, after_prefix[f'{status}_real_blocks'])
                        - cast(int, started[f'{status}_real_blocks']))

            try:
                c8_0 = base._call(meter, 'real_blocks', s7_0,
                                  lambda x: seam.round8(x, key, config.SOURCE_ROUND), chunk)
                c8_1 = base._call(meter, 'real_blocks', s7_1,
                                  lambda x: seam.round8(x, key, config.SOURCE_ROUND), chunk)
            finally:
                after_round8 = meter.snapshot()
                for status in ('attempted', 'completed'):
                    split_receipt[f'{status}_round8_blocks'] = (
                        cast(int, after_round8[f'{status}_real_blocks'])
                        - cast(int, after_prefix[f'{status}_real_blocks']))

            unmix_0, unmix_1 = public_unmix(c8_0), public_unmix(c8_1)
            if (not np.array_equal(unmix_0 & _LOW, s7_0 & _LOW)
                    or not np.array_equal(unmix_1 & _LOW, s7_1 & _LOW)):
                raise ValueError('keyless unmix disagrees with the true R7 low word')

            # Independent per-half peel: no cross-half batch coupling and no label input.
            try:
                peeled_0 = _peel_words(meter, predict, c8_0, batch, pack_rows)
                peeled_1 = _peel_words(meter, predict, c8_1, batch, pack_rows)
            finally:
                finished = meter.snapshot()
                for status in ('attempted', 'completed'):
                    split_receipt[f'{status}_predictor_rows'] = (
                        cast(int, finished[f'{status}_forward_rows'])
                        - cast(int, after_round8[f'{status}_forward_rows']))

            meter.check()
            exact_0, exact_1 = peeled_0 == s7_0, peeled_1 == s7_1
            seen_points.append(split_blocks)
            digests['plaintext_sha256'][split] = sha256(_canonical(points)).hexdigest()
            digests['mask_sha256'][split] = sha256(_canonical(masks)).hexdigest()
            digests['label_sha256'][split] = sha256(labels.tobytes()).hexdigest()
            unmix_exact[split] = 2 * len(points)
            peel_exact[split] = {
                'total_blocks': 2 * len(points),
                'exact_blocks': int(np.count_nonzero(exact_0)) + int(np.count_nonzero(exact_1)),
                'half0_exact': int(np.count_nonzero(exact_0)),
                'half1_exact': int(np.count_nonzero(exact_1)),
                'both_exact_pairs': int(np.count_nonzero(exact_0 & exact_1)),
            }
            claimed[split] = sizes[split]
            audit['rows'] = sum(claimed.values())
            shared_labels = _immutable_labels(labels)
            # Every arm is built from the same (P_0, M, Y) while the halves are live.
            for arm, (h0, h1) in (('direct-r8', (c8_0, c8_1)),
                                  ('public-unmix-r8', (unmix_0, unmix_1)),
                                  ('peeled-pred-r7', (peeled_0, peeled_1)),
                                  ('oracle-true-r7', (s7_0, s7_1))):
                panels[split, arm] = _panel(h0, h1, shared_labels)
            failed = False
        finally:
            active.release()

    def panel(split: str, arm: str) -> base.Panel:
        if failed:
            raise ValueError('peel-pair admission failed on an earlier request')
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown peel-pair split')
        if split not in claimed:
            raise ValueError('split must be prepared before its panels')
        if split in released:
            raise ValueError(f'{split} panels were released')
        if type(arm) is not str or arm not in _ARMS:
            raise ValueError('unknown peel-pair arm')
        return panels[split, arm]

    def release(split: str) -> None:
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown peel-pair split')
        if split not in claimed:
            raise ValueError('split must be prepared before its release')
        if split in released:
            raise ValueError(f'{split} panels were already released')
        released.add(split)
        # Keep audit, claimed and seen_points; drop the cached panels.
        for arm in _ARMS:
            panels.pop((split, arm), None)

    return Panels(audit, receipts, prepare, panel, release)


def production(key_id: str, meter: Meter, predict: Predict) -> Panels:
    """Fixed defaults only: pinned key archive, no fresh key, no early TEST release."""
    return _production(meter, key_id, predict)
