"""Fixed-key SIMECK R3 anchors: shared pairs, two control arms, deferred suffixes."""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256, shake_256
from pathlib import Path
from struct import pack
from threading import Lock
from typing import cast

import numpy as np
from numpy.typing import NDArray

from cipher_lab.ciphers import prefix64, simeck, suffix64
from cipher_lab.execution import Kind, Meter, Stopped

from ..routed64_completion import key_archive
from . import config

Words = NDArray[np.uint64]
Floats = NDArray[np.float32]
Labels = NDArray[np.uint8]
Indices = NDArray[np.intp]
Predict = Callable[[Floats], Floats]

_SPLITS = ('train', 'dev', 'test')
_BITS = 64
_KEY_BYTES = 16
_ARCHIVE_BYTES = 64
_MASK_SLACK = 8
_SHUFFLE_BITS = 17
_CHUNK_LIMIT = 65_536
_SHA = re.compile('[0-9a-f]{64}')


@dataclass(frozen=True, slots=True)
class Panel:
    """Indexed pairs of packed outputs, unpacked MSB0 only on demand."""

    _outputs: Words = field(repr=False)
    labels: Labels = field(repr=False)

    def __len__(self) -> int:
        return len(self.labels)

    def batch(self, indices: Indices) -> tuple[Floats, Labels]:
        packed = self._outputs[indices].astype('>u8', copy=False)
        bits = np.unpackbits(packed.view(np.uint8), axis=1, bitorder='big')
        return bits.astype(np.float32), self.labels[indices]


@dataclass(frozen=True, slots=True)
class Panels:
    """Public audit, one-shot split preparation, and per-arm panel access."""

    audit: dict[str, object]
    _prepare: Callable[[str], None] = field(repr=False, compare=False)
    _panel: Callable[[str, int, str], Panel] = field(repr=False, compare=False)

    def prepare(self, split: str) -> None:
        self._prepare(split)

    def panel(self, split: str, rounds: int, arm: str) -> Panel:
        return self._panel(split, rounds, arm)

    def train(self, rounds: int, arm: str) -> Panel:
        return self._panel('train', rounds, arm)


@dataclass(frozen=True, slots=True)
class _Seams:
    """Explicit cipher/key seams; production always builds the fixed defaults."""

    read_key: Callable[[str], tuple[bytes, str]]
    anchor: Callable[[Words, bytes], Words]
    prefix: Callable[[Words, bytes, int], Words]
    resume: Callable[[Words, bytes, int], Words]


def _draw(split: str, purpose: str, seed: int, words: int, domain: str) -> bytes:
    frame = f'{domain}/{split}/{purpose}'.encode('ascii') + b'\x00' + pack('<Q', seed)
    return shake_256(frame).digest(8 * words)


def _words(bits: NDArray[np.bool_]) -> Words:
    if (type(bits) is not np.ndarray or bits.dtype != np.bool_ or bits.ndim != 2
            or bits.shape[1] != _BITS or not len(bits)):
        raise ValueError('expected a nonempty boolean [N,64] bit matrix')
    packed = np.packbits(bits, axis=1, bitorder='big')
    return np.ascontiguousarray(packed.view('>u8').reshape(-1).astype(np.uint64))


def _binary(words: Words) -> NDArray[np.uint8]:
    if (type(words) is not np.ndarray or words.dtype != np.uint64 or words.ndim != 1
            or not len(words) or not words.flags.c_contiguous):
        raise ValueError('expected a nonempty contiguous UINT64 word vector')
    packed = words.astype('>u8', copy=False).view(np.uint8).reshape(-1, 8)
    return np.unpackbits(packed, axis=1, bitorder='big')


def _unpack(inputs: Floats) -> Words:
    """Inverse of :func:`_binary`; used to bind predictor input to the anchor rows."""
    if (type(inputs) is not np.ndarray or inputs.dtype != np.float32 or inputs.ndim != 2
            or inputs.shape[1] != _BITS or not len(inputs)
            or not np.isfinite(inputs).all() or np.any((inputs != 0.) & (inputs != 1.))):
        raise ValueError('expected binary FP32 [N,64] rows')
    return _words(inputs == 1.)


def read_key(key_id: str) -> tuple[bytes, str]:
    """Return the pinned 16-byte SIMECK key and its SHA-256; never draw a new one."""
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown synthetic key id')
    try:
        location = os.environ.get(config.KEY_ARCHIVE_ENV, '')
        pin = os.environ.get(config.KEY_ARCHIVE_SHA_ENV, '')
        if not location or type(pin) is not str or _SHA.fullmatch(pin) is None:
            raise ValueError('invalid key archive binding')
        # Layout is SIMECK K01, K02, CHAM K01, K02; only the first 32 bytes are used.
        raw = key_archive.read(Path(location), pin)
        if (type(raw) is not bytes or len(raw) != _ARCHIVE_BYTES
                or sha256(raw).hexdigest() != pin):
            raise ValueError('invalid key archive')
        offset = _KEY_BYTES * config.KEY_IDS.index(key_id)
        key = raw[offset:offset + _KEY_BYTES]
        if len(key) != _KEY_BYTES:
            raise ValueError('invalid synthetic key slice')
        return key, sha256(key).hexdigest()
    except Stopped:
        raise
    except Exception:
        pass
    raise ValueError('invalid key archive')


def _key_words(key: bytes) -> tuple[int, ...]:
    return suffix64._key_words(config.CIPHER, key)


def _anchor(points: Words, key: bytes) -> Words:
    """True R3 state of each plaintext; ``[0, 3)`` in zero-based half-open rounds."""
    return simeck._crypt_batch(points, _key_words(key), 0, config.ANCHOR_ROUND)


def _prefix(points: Words, key: bytes, rounds: int) -> Words:
    return prefix64.encrypt(config.CIPHER, points, key, rounds)


def _resume(states: Words, key: bytes, rounds: int) -> Words:
    return suffix64.continue_blocks(config.CIPHER, states, key, rounds)


def _seams() -> _Seams:
    return _Seams(read_key=read_key, anchor=_anchor, prefix=_prefix, resume=_resume)


def _pair(anchors: Words, masks: Words, difference: int) -> tuple[Words, Labels]:
    """Build one ordered pair column and its label from the shared mask."""
    states = np.column_stack((anchors, anchors ^ masks))
    state_xor = states[:, :1] ^ states[:, 1:]
    labels = (state_xor == difference).astype(np.uint8)
    if (not np.array_equal(state_xor[:, 0], masks) or np.any(state_xor == 0)
            or np.count_nonzero(labels) != len(masks) // 2):
        raise ValueError('invalid R3 pair masks or label balance')
    return states, labels


def _shuffle(anchors: Words) -> Words:
    """Fixed 17-bit left rotation inside every packed word, one row per anchor.

    Row numbers, masks and labels are untouched; the control arm destroys the
    internal 64-bit arrangement of each anchor while every word keeps its exact
    Hamming weight. The rotation is a frozen constant, never a sample.
    """
    if not 0 < _SHUFFLE_BITS < _BITS:
        raise ValueError('shuffle rotation must stay inside one word')
    high = np.left_shift(anchors, _SHUFFLE_BITS).astype(np.uint64, copy=False)
    low = np.right_shift(anchors, _BITS - _SHUFFLE_BITS).astype(np.uint64, copy=False)
    return cast(Words, np.bitwise_or(high, low))


def _sample(split: str, rows: int, seed: int, domain: str) -> tuple[Words, Words, Labels]:
    """One fixed SHAKE stream per split; masks are balanced and rows reordered once."""
    if split not in _SPLITS or type(rows) is not int or rows <= 0 or rows % 2:
        raise ValueError('invalid split sample size')
    half = rows // 2
    anchors = np.frombuffer(_draw(split, 'anchors', seed, rows, domain), dtype='<u8')
    anchors = anchors.astype(np.uint64)
    if np.unique(anchors).size != rows:
        raise ValueError('duplicate plaintext anchor')
    drawn = np.frombuffer(_draw(split, 'masks', seed, half + _MASK_SLACK, domain), dtype='<u8')
    candidates = drawn.astype(np.uint64)
    valid = candidates[(candidates != 0) & (candidates != config.DIFFERENCE)]
    if len(valid) < half:
        raise ValueError('negative mask draw ceiling')
    masks = np.empty(rows, dtype=np.uint64)
    masks[:half] = np.uint64(config.DIFFERENCE)
    masks[half:] = valid[:half]
    ranks = np.frombuffer(_draw(split, 'order', seed, rows, domain), dtype='<u8')
    order = np.argsort(ranks, kind='stable')
    labels = (masks == config.DIFFERENCE).astype(np.uint8).reshape(rows, 1)
    return anchors[order], masks[order], labels[order]


def _canonical(words: Words) -> bytes:
    return np.ascontiguousarray(words).astype('<u8', copy=False).tobytes(order='C')


def _call(meter: Meter, kind: Kind, flat: Words, apply: Callable[[Words], Words],
          chunk_rows: int) -> Words:
    output = np.empty(flat.size, dtype=np.uint64)
    for start in range(0, flat.size, chunk_rows):
        end = min(start + chunk_rows, flat.size)
        snapshot = flat[start:end].tobytes()
        chunk = np.frombuffer(snapshot, dtype=np.uint64)
        rows = end - start
        meter.check()
        meter.reserve(kind, rows)
        try:
            result = apply(chunk)
        except Stopped:
            raise
        except Exception:
            raise ValueError('cipher continuation failed') from None
        if (type(result) is not np.ndarray or result.dtype != np.uint64
                or result.shape != (rows,) or not result.flags.c_contiguous
                or np.shares_memory(result, chunk) or np.shares_memory(result, flat)
                or np.shares_memory(result, output) or chunk.tobytes() != snapshot):
            raise ValueError('invalid cipher response')
        output[start:end] = result
        meter.complete(kind, rows)
    return output


def _predict_words(meter: Meter, predict: Predict, points: Words,
                   batch_size: int) -> Words:
    """Raw logits in, MSB0 words out: the threshold is exactly ``>= 0``."""
    bits = np.empty((len(points), _BITS), dtype=np.bool_)
    for start in range(0, len(points), batch_size):
        end = min(start + batch_size, len(points))
        rows = end - start
        inputs = _binary(points[start:end]).astype(np.float32)
        meter.check()
        meter.reserve('forward_rows', rows)
        result = predict(inputs)
        if (type(result) is not np.ndarray or result.dtype != np.float32
                or result.shape != (rows, _BITS) or not np.isfinite(result).all()):
            raise ValueError('invalid absolute predictor response')
        meter.complete('forward_rows', rows)
        bits[start:end] = result >= 0.
    return _words(bits)


def _recipe() -> tuple[dict[str, int], int, str, int]:
    sizes, seed, domain = dict(config.SPLIT_ROWS), config.SPLIT_SEED, config.DOMAIN
    difference = config.DIFFERENCE
    if (set(sizes) != set(_SPLITS)
            or any(type(rows) is not int or rows <= 0 or rows % 2 for rows in sizes.values())
            or type(seed) is not int or not 0 <= seed < (1 << 64)
            or type(domain) is not str or not domain or not domain.isascii() or '\0' in domain
            or type(difference) is not int or not 0 < difference < (1 << 64)
            or set(config.ANCHOR_ARMS) != {'true', 'predicted'}
            or set(config.CONTROL_ARMS) != {'plaintext', 'shuffled'}
            or not set(config.CONTROL_D) <= set(config.D_ROUNDS)):
        raise ValueError('invalid predicted-pair recipe')
    return sizes, seed, domain, difference


def _production(meter: Meter, key_id: str, predict: Predict, *,
                seams: _Seams | None = None) -> Panels:
    """Read the pinned key, then admit anchors and suffixes only on split request."""
    meter.check()
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown synthetic key id')
    if not callable(predict):
        raise ValueError('predict must be callable')
    sizes, seed, domain, difference = _recipe()
    chunk_rows, batch_size = config.CHUNK_ROWS, config.BATCH_SIZE
    if (type(chunk_rows) is not int or not 0 < chunk_rows <= _CHUNK_LIMIT
            or type(batch_size) is not int or batch_size <= 0):
        raise ValueError('invalid predicted-pair batching')
    seam = _seams() if seams is None else seams
    key, key_sha256 = seam.read_key(key_id)
    if type(key) is not bytes or len(key) != _KEY_BYTES or _SHA.fullmatch(key_sha256) is None:
        raise ValueError('invalid synthetic key')
    meter.check()

    parts: dict[str, tuple[Words, Words, Labels]] = {}
    anchors: dict[str, tuple[Words, Words]] = {}
    panels: dict[tuple[str, int, str], Panel] = {}
    admitted: list[str] = []
    digest_fields: dict[str, dict[str, str]] = {
        name: {} for name in ('plaintext_sha256', 'mask_sha256', 'label_sha256')
    }
    pair_digests: dict[str, dict[str, str]] = {}
    # Only claimed splits are listed, so a mid-run failure still renders a partial audit.
    claimed: dict[str, int] = {}
    audit: dict[str, object] = {
        'key_id': key_id, 'key_sha256': key_sha256, 'difference': difference,
        'anchor_round': config.ANCHOR_ROUND, 'd_rounds': list(config.D_ROUNDS),
        'control_d': list(config.CONTROL_D), 'split_rows': claimed,
        'plaintext_sha256': digest_fields['plaintext_sha256'],
        'mask_sha256': digest_fields['mask_sha256'],
        'label_sha256': digest_fields['label_sha256'],
        'state_pair_sha256': pair_digests,
    }
    failed = False
    active = Lock()

    def prepare(split: str) -> None:
        nonlocal failed
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown predicted-pair split')
        if not active.acquire(blocking=False):
            raise ValueError('predicted-pair request already active')
        try:
            if split in admitted:
                return
            if failed:
                raise ValueError('predicted-pair admission failed on an earlier request')
            earlier = _SPLITS[:_SPLITS.index(split)]
            if any(name not in admitted for name in earlier):
                raise ValueError('predicted-pair splits must be admitted in train/dev/test order')
            failed = True
            points, masks, labels = _sample(split, sizes[split], seed, domain)
            for name in admitted:
                if np.intersect1d(points, parts[name][0], assume_unique=True).size:
                    raise ValueError('plaintext anchors overlap an earlier split')
            true = _call(meter, 'real_blocks', points,
                         lambda chunk: seam.anchor(chunk, key), chunk_rows)
            predicted = _predict_words(meter, predict, points, batch_size)
            meter.check()
            parts[split] = (points, masks, labels)
            anchors[split] = (true, predicted)
            digests = {'plaintext_sha256': sha256(_canonical(points)).hexdigest(),
                       'mask_sha256': sha256(_canonical(masks)).hexdigest(),
                       'label_sha256': sha256(labels.tobytes()).hexdigest()}
            for name, digest in digests.items():
                digest_fields[name][split] = digest
            pair_digests[split] = {}
            claimed[split] = sizes[split]
            admitted.append(split)
            audit['rows'] = sum(claimed.values())
            failed = False
        finally:
            active.release()

    def panel(split: str, rounds: int, arm: str) -> Panel:
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown predicted-pair split')
        if type(rounds) is not int:
            raise ValueError('unknown predicted-pair endpoint')
        if arm in config.ANCHOR_ARMS:
            if rounds not in config.D_ROUNDS:
                raise ValueError('unknown predicted-pair endpoint')
        elif arm in config.CONTROL_ARMS:
            if rounds not in config.CONTROL_D:
                raise ValueError('control arms are limited to the control endpoints')
        else:
            raise ValueError('unknown predicted-pair arm')
        if split not in admitted:
            raise ValueError('split must be prepared before its panels')
        slot = split, rounds, arm
        if slot in panels:
            return panels[slot]
        points, masks, labels = parts[split]
        true, predicted = anchors[split]
        states: Words
        if arm == 'predicted':
            states, arm_labels = _pair(predicted, masks, difference)
            _, reference = _pair(true, masks, difference)
            if not np.array_equal(arm_labels, reference):
                raise ValueError('predicted-anchor labels disagree with the true anchor')
        elif arm == 'true':
            states, arm_labels = _pair(true, masks, difference)
        elif arm == 'shuffled':
            states, arm_labels = _pair(_shuffle(true), masks, difference)
        else:
            states, arm_labels = _pair(points, masks, difference)
        if not np.array_equal(arm_labels, labels):
            raise ValueError('panel labels disagree with the shared split labels')
        if arm == 'plaintext':
            flat = _call(meter, 'real_blocks', states.reshape(-1),
                         lambda chunk: seam.prefix(chunk, key, config.ANCHOR_ROUND + rounds),
                         chunk_rows)
        else:
            flat = _call(meter, 'real_blocks', states.reshape(-1),
                         lambda chunk: seam.resume(chunk, key, config.ANCHOR_ROUND + rounds),
                         chunk_rows)
        meter.check()
        outputs = flat.reshape(len(points), 2)
        outputs.flags.writeable = False
        # Bytes backing the view keep the shared ordered labels immutable.
        shared = np.frombuffer(labels.tobytes(), dtype=np.uint8).reshape(-1, 1)
        pair_digests[split][f'd{rounds}-{arm}'] = sha256(_canonical(states)).hexdigest()
        panels[slot] = result = Panel(outputs, shared)
        return result

    return Panels(audit, prepare, panel)


def production(key_id: str, meter: Meter, predict: Predict) -> Panels:
    """Fixed defaults only: pinned key archive, no fresh key, no early TEST release."""
    return _production(meter, key_id, predict)


def verify_public(meter: Meter) -> int:
    """Credit the 22 public SIMECK suffix KAT blocks, all or nothing."""
    meter.check()
    meter.reserve('real_blocks', config.KAT_BLOCK_LIMIT)
    try:
        blocks = suffix64.verify_public(config.CIPHER)
    except Exception:
        pass
    else:
        if blocks == config.KAT_BLOCK_LIMIT:
            meter.complete('real_blocks', blocks)
            return blocks
    raise ValueError('public suffix gate failed')
