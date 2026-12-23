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

from cipher_lab.ciphers import prefix64, skinny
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
_ARMS = config.ARMS
# routed64-v1 layout: simon 2x16, skinny 2x8, speck 2x16 bytes.
_SKINNY_OFFSET = 32
_KEY_BYTES = 8
_ARCHIVE_BYTES = 80
# Round index 7 (the eighth round) of SKINNY-64/64 uses the LFSR constant 59.
_ROUND_INDEX = 7
_ROUND_CONSTANT = 59
_CONSTANT_0 = np.uint8(_ROUND_CONSTANT & 15)
_CONSTANT_4 = np.uint8((_ROUND_CONSTANT >> 4) & 3)
_CONSTANT_8 = np.uint8(2)
_INV_SBOX = (0x3, 0x4, 0x6, 0x8, 0xC, 0xA, 0x1, 0xE,
             0x9, 0x2, 0x5, 0x7, 0x0, 0xB, 0xD, 0xF)
_INV_SHIFT_ROWS = (0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14)
_INV_SBOX_TABLE = np.array(_INV_SBOX, dtype=np.uint8)
_NIBBLE_SHIFTS = np.arange(60, -1, -4, dtype=np.uint64)
_PUBLIC_KEY = 'f5269826fc681238'
_PUBLIC_POINT = 0x06034F957724D19D
_PUBLIC_ANSWER = 0xBB39DFB2429B8AC7


def read_key(key_id: str) -> tuple[bytes, str]:
    """Read old80 in place; SKINNY K01/K02 occupy [32,40)/[40,48)."""
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown synthetic key id')
    try:
        location = os.environ.get(config.KEY_ARCHIVE_ENV, '')
        pin = os.environ.get(config.KEY_ARCHIVE_SHA_ENV, '')
        if not location or pin != config.KEY_ARCHIVE_SHA256:
            raise ValueError('invalid key binding')
        raw = key_archive.read(Path(location), pin)
        if type(raw) is not bytes or len(raw) != _ARCHIVE_BYTES or sha256(raw).hexdigest() != pin:
            raise ValueError('invalid key binding')
        offset = _SKINNY_OFFSET + _KEY_BYTES * config.KEY_IDS.index(key_id)
        key = raw[offset:offset + _KEY_BYTES]
    except Stopped:
        raise
    except Exception:
        pass
    else:
        if type(key) is bytes and len(key) == _KEY_BYTES:
            return key, sha256(key).hexdigest()
    raise ValueError('invalid key archive')


def _key_words(key: bytes) -> tuple[int, ...]:
    """Identical to ``prefix64._key_words('skinny', key)``: two low-first uint32 words."""
    if type(key) is not bytes or len(key) != _KEY_BYTES:
        raise ValueError('expected an 8-byte SKINNY key')
    return unpack('>2I', key)[::-1]


def public_unmix(words: Words) -> Words:
    """Keyless exact inverse of SKINNY-64/64 round 8 on the two unkeyed nibble rows.

    ``AddRoundTweakey`` only touches ``state[:8]``, so rows 2 and 3 (the low 32
    bits) of the state before round 8 are recoverable from ``C_8`` without any key,
    schedule or round-key material: InvMixColumns, InvShiftRows, undo
    ``AddConstants(59)`` and apply the inverse S-box to ``state[:, 8:16]``. The top
    two rows keep the constant XOR but are not un-substituted, because that would
    require the round key. Zero cipher blocks are spent and the result is a fresh
    contiguous array that never aliases the input.
    """
    if (type(words) is not np.ndarray or words.dtype != np.uint64 or words.ndim != 1
            or not len(words) or not words.flags.c_contiguous):
        raise ValueError('expected a nonempty contiguous UINT64 word vector')
    state = ((words[:, None] >> _NIBBLE_SHIFTS) & np.uint64(15)).astype(np.uint8)
    # InvMixColumns of m0 = a^c^d, m1 = a, m2 = b^c, m3 = a^c.
    r0, r1, r2, r3 = state[:, :4], state[:, 4:8], state[:, 8:12], state[:, 12:]
    a = r1
    c = r1 ^ r3
    b = r2 ^ c
    d = r0 ^ r3
    shifted = np.concatenate((a, b, c, d), axis=1)
    state = shifted[:, _INV_SHIFT_ROWS]
    # Undo AddConstants(59); index 8 lies in the keyless bottom half.
    state[:, 0] ^= _CONSTANT_0
    state[:, 4] ^= _CONSTANT_4
    state[:, 8] ^= _CONSTANT_8
    # Only the keyless bottom two rows may be un-substituted.
    state[:, 8:16] = _INV_SBOX_TABLE[state[:, 8:16]]
    packed = np.zeros(len(words), dtype=np.uint64)
    for index in range(16):
        packed = (packed << np.uint64(4)) | state[:, index].astype(np.uint64)
    return np.ascontiguousarray(packed)


def _scalar(points: Words, key: bytes, rounds: int) -> Words:
    return prefix64.encrypt(config.CIPHER, points, key, rounds)


def _packed(points: Words, words: tuple[int, ...], start: int, stop: int) -> Words:
    return skinny._crypt_batch(points, words, start, stop)


def _prefix7(points: Words, key: bytes, rounds: int) -> Words:
    if type(rounds) is not int or rounds != config.TARGET_ROUND:
        raise ValueError('SKINNY prefix must be [0, 7)')
    return _packed(points, _key_words(key), 0, rounds)


def _round8(states: Words, key: bytes, rounds: int) -> Words:
    if type(rounds) is not int or rounds != config.SOURCE_ROUND:
        raise ValueError('SKINNY round-8 step must be half-open [7, 8)')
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


def _checked_unmix(words: Words) -> Words:
    """Call ``public_unmix`` with runtime input-immutability and non-aliasing checks."""
    snapshot = words.tobytes()
    layout = (words.shape, words.dtype, words.strides)
    result = public_unmix(words)
    if (type(result) is not np.ndarray or result.dtype != np.uint64
            or result.shape != words.shape or not result.flags.c_contiguous
            or np.shares_memory(result, words)
            or words.tobytes() != snapshot
            or (words.shape, words.dtype, words.strides) != layout):
        raise ValueError('keyless unmix violated input immutability or array contract')
    return result


def verify_public(meter: Meter) -> int:
    """Two full KAT paths, R7/[7,8)/R8 split-versus-direct and keyless unmix; 18 blocks.

    Every path reserves and completes independently, so partial failure preserves
    spent calls rather than falsely crediting an all-or-nothing bulk receipt.
    No private archive or neural model is accessed.
    """
    key = bytes.fromhex(_PUBLIC_KEY)
    one = np.array([_PUBLIC_POINT], dtype=np.uint64)
    words = _key_words(key)
    scalar = base._call(meter, 'real_blocks', one, lambda x: _scalar(x, key, 32),
                        config.CHUNK_ROWS)
    packed = base._call(meter, 'real_blocks', one, lambda x: _packed(x, words, 0, 32),
                        config.CHUNK_ROWS)
    if scalar.tolist() != [_PUBLIC_ANSWER] or not np.array_equal(scalar, packed):
        raise ValueError('public SKINNY KAT mismatch')
    points = np.array([one[0], 0, 2**64 - 1, 0xF0010000ABCD7890], dtype=np.uint64)
    s7_packed = base._call(meter, 'real_blocks', points,
                           lambda x: _packed(x, words, 0, config.TARGET_ROUND),
                           config.CHUNK_ROWS)
    s7_scalar = base._call(meter, 'real_blocks', points,
                           lambda x: _scalar(x, key, config.TARGET_ROUND), config.CHUNK_ROWS)
    if not np.array_equal(s7_packed, s7_scalar):
        raise ValueError('public SKINNY R7 prefix mismatch')
    c8_split = base._call(meter, 'real_blocks', s7_packed,
                          lambda x: _packed(x, words, config.TARGET_ROUND, config.SOURCE_ROUND),
                          config.CHUNK_ROWS)
    c8_direct = base._call(meter, 'real_blocks', points,
                           lambda x: _scalar(x, key, config.SOURCE_ROUND), config.CHUNK_ROWS)
    if not np.array_equal(c8_split, c8_direct):
        raise ValueError('public SKINNY split/direct R8 mismatch')
    u = _checked_unmix(c8_split)
    if not np.array_equal(u & _LOW, s7_packed & _LOW):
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
    if (type(key) is not bytes or len(key) != _KEY_BYTES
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

            unmix_0, unmix_1 = _checked_unmix(c8_0), _checked_unmix(c8_1)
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
