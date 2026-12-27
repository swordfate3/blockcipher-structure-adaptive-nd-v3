"""Shared PRESENT-80 R8 panels with keyless InvPLayer and frozen multi-round peels."""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import cast

import numpy as np
from numpy.typing import NDArray

from cipher_lab.ciphers import present, present_prefix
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
_binary, _canonical = base._binary, base._canonical
_ARMS = config.ARMS
_PEEL_ARMS = config.PEEL_ARMS
_ARCHIVE_BYTES = 80
_KEY_BYTES = 10
_KEY_OFFSETS = {'k01': 0, 'k02': 16}
_PREFIX_ROUNDS = (5, 6, 7, 8)
_ARM_COL = {'peeled-inv-3r': 0, 'peeled-inv-2r': 1, 'peeled-inv-1r': 2}

# Official Bogdanov et al. (CHES 2007) PRESENT-80 31-round public test vectors.
_KAT_VECTORS: tuple[tuple[int, tuple[int, int, int], int], ...] = (
    (0x0000000000000000, (0x00000000, 0x00000000, 0x0000), 0x5579C1387B228445),
    (0x0000000000000000, (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFF), 0xE72C46C0F5945049),
    (0xFFFFFFFFFFFFFFFF, (0x00000000, 0x00000000, 0x0000), 0xA112FFC72F68417B),
    (0xFFFFFFFFFFFFFFFF, (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFF), 0x3333DCD3213210D2),
)
_PUB_KEY_WORDS: tuple[int, int, int] = (0x11223344, 0x55667788, 0x99AA)
_PUB_POINTS: tuple[int, ...] = (0x0000000000000000, 0x0123456789ABCDEF, 0xFFFFFFFFFFFFFFFF)

type Matrix = NDArray[np.uint64]
type PredictorFactory = Callable[[str], Predict]


def _build_inv_p_tables() -> tuple[NDArray[np.uint64], ...]:
    """Byte-sliced lookup tables for exact keyless PRESENT inverse P-layer (LSB0).

    Forward P sends LSB0 bit ``i`` (0..62) to ``16*i mod 63`` and fixes 63.
    Inverse P sends LSB0 bit ``j`` (0..62) to ``4*j mod 63`` and fixes 63.
    """
    tables: list[NDArray[np.uint64]] = []
    for byte_idx in range(8):
        table = np.zeros(256, dtype=np.uint64)
        base_bit = 8 * byte_idx
        for value in range(256):
            acc = 0
            for b in range(8):
                if (value >> b) & 1:
                    src = base_bit + b
                    dst = 63 if src == 63 else (4 * src) % 63
                    acc |= 1 << dst
            table[value] = np.uint64(acc)
        table.flags.writeable = False
        tables.append(table)
    return tuple(tables)


_INV_P_TABLES = _build_inv_p_tables()


def read_key(key_id: str) -> tuple[bytes, str]:
    """Read routed64-v1 in place; PRESENT K01/K02 occupy [0,10)/[16,26)."""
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
        offset = _KEY_OFFSETS[key_id]
        key = raw[offset:offset + _KEY_BYTES]
        other = raw[_KEY_OFFSETS['k02' if key_id == 'k01' else 'k01']:
                    _KEY_OFFSETS['k02' if key_id == 'k01' else 'k01'] + _KEY_BYTES]
    except Stopped:
        raise
    except Exception:
        pass
    else:
        if type(key) is bytes and len(key) == _KEY_BYTES and key != other:
            return key, sha256(key).hexdigest()
    raise ValueError('invalid key archive')


def key_words(key: bytes) -> tuple[int, int, int]:
    """Unpack 10-byte PRESENT-80 key as low-first (uint32, uint32, uint16)."""
    if type(key) is not bytes or len(key) != _KEY_BYTES:
        raise ValueError('expected a 10-byte PRESENT-80 key')
    return (
        int.from_bytes(key[0:4], 'little'),
        int.from_bytes(key[4:8], 'little'),
        int.from_bytes(key[8:10], 'little'),
    )


def public_unmix(words: Words) -> Words:
    """Exact keyless PRESENT inverse P-layer over a contiguous uint64 vector.

    Standard PRESENT-80 ends with post-whitening ``K_9`` immediately after ``pLayer``;
    ``InvPLayer`` is therefore the exact maximum keyless public inverse on ``C_8``
    (zero cipher blocks, zero key material; inverse S-box is blocked by ``K_9``).
    """
    if (type(words) is not np.ndarray or words.dtype != np.uint64 or words.ndim != 1
            or not len(words) or not words.flags.c_contiguous):
        raise ValueError('expected a nonempty contiguous UINT64 word vector')
    out = np.zeros(len(words), dtype=np.uint64)
    byte = np.empty_like(words)
    for idx, table in enumerate(_INV_P_TABLES):
        np.right_shift(words, np.uint64(8 * idx), out=byte)
        byte &= np.uint64(255)
        out |= table[byte]
    return np.ascontiguousarray(out)


def _checked_unmix(words: Words) -> Words:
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


@dataclass(frozen=True, slots=True)
class _Seams:
    """Explicit cipher seams; production binds present.encrypt_many and encrypt_prefixes."""

    prefixes: Callable[[Words, tuple[int, int, int], tuple[int, ...]], Matrix]
    scalar: Callable[[tuple[int, ...], tuple[int, int, int], int], tuple[int, ...]]


def _seams() -> _Seams:
    return _Seams(prefixes=present_prefix.encrypt_prefixes, scalar=present.encrypt_many)


def _call_prefixes(meter: Meter, points: Words, kw: tuple[int, int, int],
                   rounds: tuple[int, ...], seam: _Seams, chunk: int) -> Matrix:
    """Metered chunked call to ``encrypt_prefixes`` with strict immutability and non-aliasing."""
    out = np.empty((len(points), len(rounds)), dtype=np.uint64)
    for start in range(0, len(points), chunk):
        stop = min(start + chunk, len(points))
        part = np.ascontiguousarray(points[start:stop], dtype=np.uint64)
        snap = part.tobytes()
        rows = len(part)
        meter.check()
        meter.reserve('real_blocks', rows)
        try:
            result = seam.prefixes(part, kw, rounds)
        except Stopped:
            raise
        except Exception:
            raise ValueError('PRESENT prefix encryption failed') from None
        if (type(result) is not np.ndarray or result.dtype != np.uint64
                or result.shape != (rows, len(rounds)) or not result.flags.c_contiguous
                or np.shares_memory(result, part) or part.tobytes() != snap):
            raise ValueError('invalid PRESENT prefix encryption response')
        meter.complete('real_blocks', rows)
        out[start:stop] = result
    return out


def _peel_words(meter: Meter, predict: Predict, words: Words, batch: int,
                pack_rows: int) -> Words:
    """Apply one frozen inverse predictor to one half; raw logits >= 0 -> MSB0 words."""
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


def _verify_public(meter: Meter, seam: _Seams) -> int:
    """Official 4x31-round dual-path KAT + 3-point R5/6/7/8 cross-check + InvPLayer check (23)."""
    for pt, kw, expected in _KAT_VECTORS:
        meter.check()
        meter.reserve('real_blocks', 1)
        got = seam.scalar((pt,), kw, 31)
        if type(got) is not tuple or len(got) != 1 or got[0] != expected:
            raise ValueError('public PRESENT scalar KAT mismatch')
        meter.complete('real_blocks', 1)

        arr = np.array([pt], dtype=np.uint64)
        pref = _call_prefixes(meter, arr, kw, (31,), seam, config.CHUNK_ROWS)
        if int(pref[0, 0]) != expected:
            raise ValueError('public PRESENT prefix KAT mismatch')

    pts = np.array(_PUB_POINTS, dtype=np.uint64)
    mat = _call_prefixes(meter, pts, _PUB_KEY_WORDS, _PREFIX_ROUNDS, seam, config.CHUNK_ROWS)
    for col, rnd in enumerate(_PREFIX_ROUNDS):
        meter.check()
        meter.reserve('real_blocks', len(_PUB_POINTS))
        got_tuple = seam.scalar(_PUB_POINTS, _PUB_KEY_WORDS, rnd)
        if (type(got_tuple) is not tuple or len(got_tuple) != len(_PUB_POINTS)
                or list(got_tuple) != mat[:, col].tolist()):
            raise ValueError(f'public PRESENT round-{rnd} prefix/scalar mismatch')
        meter.complete('real_blocks', len(_PUB_POINTS))

    # Verify InvPLayer is exact inverse of forward pLayer on public words (0 cipher blocks).
    probe = np.array([0x0123456789ABCDEF, 0x8000000000000001, 0x0000000000000002],
                     dtype=np.uint64)
    inv_once = _checked_unmix(probe)
    # Forward pLayer applied to inv_once must equal probe identically (order 3: P^3 = I).
    inv_twice = _checked_unmix(inv_once)
    inv_thrice = _checked_unmix(inv_twice)
    if not np.array_equal(inv_thrice, probe):
        raise ValueError('public PRESENT InvPLayer algebraic order mismatch')
    if int(inv_once[2]) != (1 << 4):
        raise ValueError('public PRESENT InvPLayer bit-1 mapping mismatch')
    meter.check()
    return config.KAT_BLOCK_LIMIT


def verify_public(meter: Meter) -> int:
    return _verify_public(meter, _seams())


def _immutable_labels(labels: Labels) -> Labels:
    return np.frombuffer(labels.tobytes(), dtype=np.uint8).reshape(-1, 1)


def _panel(h0: Words, h1: Words, immutable_labels: Labels) -> base.Panel:
    outputs = np.ascontiguousarray(np.column_stack((h0, h1)))
    outputs.flags.writeable = False
    return base.Panel(outputs, immutable_labels)


@dataclass(frozen=True, slots=True)
class Panels:
    """Public audit, one-shot split preparation, per-arm panel access and release."""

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


def _production(meter: Meter, key_id: str, make_predictor: PredictorFactory, *,
                seams: _Seams | None = None, sizes: dict[str, int] | None = None,
                seed: int = config.SPLIT_SEED, domain: str = config.DOMAIN,
                chunk: int = config.CHUNK_ROWS, batch: int = config.PREDICTOR_BATCH_SIZE,
                pack_rows: int = config.CHUNK_ROWS) -> Panels:
    """Read pinned key, then admit anchors, ciphertexts and multi-round peels on split request."""
    meter.check()
    if type(key_id) is not str or key_id not in config.KEY_IDS or not callable(make_predictor):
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
    kw = key_words(key)
    meter.check()

    panels: dict[tuple[str, str], base.Panel] = {}
    released: set[str] = set()
    seen_points: list[Words] = []
    claimed: dict[str, int] = {}
    digests: dict[str, dict[str, str]] = {
        name: {} for name in ('plaintext_sha256', 'mask_sha256', 'label_sha256')}
    peel_exact: dict[str, dict[str, dict[str, int]]] = {}
    receipts: dict[str, dict[str, int]] = {}
    # Public receipts only: anchors, masks, labels and aggregate exactness counts.
    # No digest of C_8, S_7, S_6, S_5, peeled states or unmix(C_8) is ever recorded.
    audit: dict[str, object] = {
        'key_id': key_id,
        'key_sha256': key_sha,
        'difference': config.DIFFERENCE,
        'source_round': config.SOURCE_ROUND,
        'target_rounds': list(config.TARGET_ROUNDS),
        'oracle_round': config.ORACLE_ROUND,
        'split_rows': claimed,
        **digests,
        'peel_exact_blocks': peel_exact,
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
                             for unit in ('prefix_blocks', 'predictor_rows')}
            receipts[split] = split_receipt

            started = meter.snapshot()
            try:
                mat_0 = _call_prefixes(meter, points, kw, _PREFIX_ROUNDS, seam, chunk)
                mat_1 = _call_prefixes(meter, second, kw, _PREFIX_ROUNDS, seam, chunk)
            finally:
                after_prefix = meter.snapshot()
                for status in ('attempted', 'completed'):
                    split_receipt[f'{status}_prefix_blocks'] = (
                        cast(int, after_prefix[f'{status}_real_blocks'])
                        - cast(int, started[f'{status}_real_blocks']))

            c8_0 = np.ascontiguousarray(mat_0[:, 3])
            c8_1 = np.ascontiguousarray(mat_1[:, 3])
            s5_0 = np.ascontiguousarray(mat_0[:, 0])
            s5_1 = np.ascontiguousarray(mat_1[:, 0])
            unmix_0, unmix_1 = _checked_unmix(c8_0), _checked_unmix(c8_1)

            peeled: dict[str, tuple[Words, Words]] = {}
            split_peel_exact: dict[str, dict[str, int]] = {}
            try:
                for peel_arm in _PEEL_ARMS:
                    predict = make_predictor(peel_arm)
                    if not callable(predict):
                        raise ValueError('invalid peel predictor')
                    p0 = _peel_words(meter, predict, c8_0, batch, pack_rows)
                    p1 = _peel_words(meter, predict, c8_1, batch, pack_rows)
                    del predict
                    peeled[peel_arm] = (p0, p1)
                    col = _ARM_COL[peel_arm]
                    exact_0 = p0 == mat_0[:, col]
                    exact_1 = p1 == mat_1[:, col]
                    split_peel_exact[peel_arm] = {
                        'total_blocks': 2 * len(points),
                        'exact_blocks': (int(np.count_nonzero(exact_0))
                                         + int(np.count_nonzero(exact_1))),
                        'half0_exact': int(np.count_nonzero(exact_0)),
                        'half1_exact': int(np.count_nonzero(exact_1)),
                        'both_exact_pairs': int(np.count_nonzero(exact_0 & exact_1)),
                    }
            finally:
                finished = meter.snapshot()
                for status in ('attempted', 'completed'):
                    split_receipt[f'{status}_predictor_rows'] = (
                        cast(int, finished[f'{status}_forward_rows'])
                        - cast(int, after_prefix[f'{status}_forward_rows']))

            meter.check()
            seen_points.append(split_blocks)
            digests['plaintext_sha256'][split] = sha256(_canonical(points)).hexdigest()
            digests['mask_sha256'][split] = sha256(_canonical(masks)).hexdigest()
            digests['label_sha256'][split] = sha256(labels.tobytes()).hexdigest()
            peel_exact[split] = split_peel_exact
            claimed[split] = sizes[split]
            audit['rows'] = sum(claimed.values())
            shared_labels = _immutable_labels(labels)
            arm_halves: dict[str, tuple[Words, Words]] = {
                'direct-r8': (c8_0, c8_1),
                'public-unmix-r8': (unmix_0, unmix_1),
                'peeled-inv-1r': peeled['peeled-inv-1r'],
                'peeled-inv-2r': peeled['peeled-inv-2r'],
                'peeled-inv-3r': peeled['peeled-inv-3r'],
                'oracle-true-r5': (s5_0, s5_1),
            }
            for arm in _ARMS:
                h0, h1 = arm_halves[arm]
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
        for arm in _ARMS:
            panels.pop((split, arm), None)

    return Panels(audit, receipts, prepare, panel, release)


def production(key_id: str, meter: Meter, make_predictor: PredictorFactory) -> Panels:
    """Fixed defaults only: pinned key archive, no fresh key, no early TEST release."""
    return _production(meter, key_id, make_predictor)
