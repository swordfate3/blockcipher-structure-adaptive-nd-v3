"""Fixed-key SIMON R3 and SKINNY R1 anchors with predicted-state pairs.

The two ciphers share the frozen sampling layout but never share a split domain,
anchor round, state difference, key slice or predictor archive. TRAIN filtering
compares packed 64-bit predicted and true anchors for whole-block equality and
never reads labels.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256, shake_256
from pathlib import Path
from struct import pack, unpack
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from cipher_lab.ciphers import prefix64, simon, skinny, suffix64
from cipher_lab.execution import Meter, Stopped

from ..routed64_frontier import key_archive
from . import audit as receipts
from . import config

Words = NDArray[np.uint64]
Floats = NDArray[np.float32]
Labels = NDArray[np.uint8]
Indices = NDArray[np.intp]
Predict = Callable[[Floats], Floats]

_SPLITS = ('train', 'dev', 'test')
_BITS = 64
_MASK_SLACK = 8
_CHUNK_LIMIT = 65_536

# Public full-round KAT vectors and the four parity points used by the gate.
_PUBLIC = {
    'simon': (bytes.fromhex('1b1a1918131211100b0a090803020100'),
              0x656B696C20646E75, 44, 0x44C8FC20B9DFA07A),
    'skinny': (bytes.fromhex('f5269826fc681238'),
               0x06034F957724D19D, 32, 0xBB39DFB2429B8AC7),
}
_PARITY_TAIL = (0, 2**64 - 1, 0xF0010000ABCD7890)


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
    _project: Callable[[Indices], Indices] = field(repr=False, compare=False)

    def prepare(self, split: str) -> None:
        self._prepare(split)

    def panel(self, split: str, rounds: int, arm: str) -> Panel:
        return self._panel(split, rounds, arm)

    def train(self, rounds: int, arm: str) -> Panel:
        return self._panel('train', rounds, arm)

    def project_train_order(self, full_order: Indices) -> Indices:
        """Project one full epoch permutation into the filtered panel's compact indices."""
        return self._project(full_order)


@dataclass(frozen=True, slots=True)
class _Seams:
    """Explicit cipher/key seams; production always builds the fixed defaults."""

    read_key: Callable[[str], tuple[bytes, str]]
    anchor: Callable[[str, Words, bytes], Words]
    prefix: Callable[[str, Words, bytes, int], Words]
    resume: Callable[[str, Words, bytes, int], Words]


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


def _canonical(words: Words) -> bytes:
    return np.ascontiguousarray(words).astype('<u8', copy=False).tobytes(order='C')


def read_key(cell_id: str) -> tuple[bytes, str]:
    """Read the pinned old 80B archive in place and slice one cell's key.

    SIMON K01/K02 occupy [0,16)/[16,32); SKINNY K01/K02 occupy [32,40)/[40,48).
    """
    if type(cell_id) is not str or cell_id not in config.CELL_SPECS:
        raise ValueError('unknown synthetic key id')
    spec = config.CELL_SPECS[cell_id]
    try:
        location = os.environ.get(config.KEY_ARCHIVE_ENV, '')
        pin = os.environ.get(config.KEY_ARCHIVE_SHA_ENV, '')
        if not location or pin != config.KEY_ARCHIVE_SHA256:
            raise ValueError('invalid key binding')
        raw = key_archive.read(Path(location), pin)
        if (type(raw) is not bytes or len(raw) != config.KEY_ARCHIVE_BYTES
                or sha256(raw).hexdigest() != pin):
            raise ValueError('invalid key archive')
        ranges = spec['key_ranges']
        assert isinstance(ranges, dict)
        start, stop = ranges[spec['key_id']]
        key = raw[start:stop]
        if len(key) != spec['key_bytes']:
            raise ValueError('invalid synthetic key slice')
        return key, sha256(key).hexdigest()
    except Stopped:
        raise
    except Exception:
        raise ValueError('invalid key archive') from None


def _key_words(cipher: str, key: bytes) -> tuple[int, ...]:
    if cipher not in config.CIPHER_SPECS:
        raise ValueError('unknown cipher')
    spec = config.CIPHER_SPECS[cipher]
    if type(key) is not bytes or len(key) != spec['key_bytes']:
        raise ValueError('invalid synthetic key')
    return unpack(f'>{len(key) // 4}I', key)[::-1]


def _anchor(cipher: str, points: Words, key: bytes) -> Words:
    """True anchor state: [0,3) for SIMON, [0,1) for SKINNY."""
    spec = config.CIPHER_SPECS[cipher]
    anchor_round = spec['anchor_round']
    words = _key_words(cipher, key)
    if cipher == 'simon':
        return simon._crypt_batch(points, words, 0, anchor_round)
    return skinny._crypt_batch(points, words, 0, anchor_round)


def _batch(cipher: str, points: Words, key: bytes, start: int, stop: int) -> Words:
    """Explicit cipher round range [start, stop), keys scheduled from zero."""
    words = _key_words(cipher, key)
    if cipher == 'simon':
        return simon._crypt_batch(points, words, start, stop)
    return skinny._crypt_batch(points, words, start, stop)


def _prefix(cipher: str, points: Words, key: bytes, rounds: int) -> Words:
    return prefix64.encrypt(cipher, points, key, rounds)


def _resume(cipher: str, states: Words, key: bytes, endpoint: int) -> Words:
    """Apply the planned half-open suffix, never a fixed start=3 helper for R1."""
    if cipher not in config.CIPHER_SPECS:
        raise ValueError('unknown cipher')
    spec = config.CIPHER_SPECS[cipher]
    expected = spec['endpoint_round']
    if type(endpoint) is not int or endpoint != expected:
        raise ValueError(f'{cipher} suffix endpoint must be {expected}')
    anchor_round = spec['anchor_round']
    if cipher == 'simon':
        # Public existing continuation applies [3, endpoint); endpoint 15 is R3+12.
        return suffix64.continue_blocks('simon', states, key, endpoint)
    if type(key) is not bytes or len(key) != spec['key_bytes']:
        raise ValueError('invalid synthetic key')
    # SKINNY R1 starts at round 1; suffix64 only supports start=3 and is forbidden.
    return skinny._crypt_batch(states, _key_words(cipher, key), anchor_round, endpoint)


def _seams() -> _Seams:
    return _Seams(read_key=read_key, anchor=_anchor, prefix=_prefix, resume=_resume)


def _pair(anchors: Words, masks: Words, difference: int) -> tuple[Words, Labels]:
    """Build one ordered pair column and its label from the shared mask."""
    states = np.column_stack((anchors, anchors ^ masks))
    state_xor = states[:, :1] ^ states[:, 1:]
    labels = (state_xor == difference).astype(np.uint8)
    if (not np.array_equal(state_xor[:, 0], masks) or np.any(state_xor == 0)
            or np.count_nonzero(labels) != len(masks) // 2):
        raise ValueError('invalid state pair masks or label balance')
    return states, labels


def _sample(cipher: str, split: str, rows: int, seed: int, domain: str
            ) -> tuple[Words, Words, Labels]:
    """One fixed SHAKE stream per cipher+split; balanced masks, one row order."""
    if cipher not in config.CIPHER_SPECS:
        raise ValueError('unknown cipher')
    if split not in _SPLITS or type(rows) is not int or rows <= 0 or rows % 2:
        raise ValueError('invalid split sample size')
    difference = config.CIPHER_SPECS[cipher]['difference']
    if (type(seed) is not int or not 0 <= seed < (1 << 64)
            or type(domain) is not str or not domain or not domain.isascii()
            or '\0' in domain
            or type(difference) is not int or not 0 < difference < (1 << 64)):
        raise ValueError('invalid sampling recipe')
    half = rows // 2
    anchors = np.frombuffer(_draw(split, 'anchors', seed, rows, domain), dtype='<u8')
    anchors = anchors.astype(np.uint64)
    if np.unique(anchors).size != rows:
        raise ValueError('duplicate plaintext anchor')
    drawn = np.frombuffer(_draw(split, 'masks', seed, half + _MASK_SLACK, domain),
                          dtype='<u8').astype(np.uint64)
    valid = drawn[(drawn != 0) & (drawn != np.uint64(difference))]
    if len(valid) < half:
        raise ValueError('negative mask draw ceiling')
    masks = np.empty(rows, dtype=np.uint64)
    masks[:half] = np.uint64(difference)
    masks[half:] = valid[:half]
    ranks = np.frombuffer(_draw(split, 'order', seed, rows, domain), dtype='<u8')
    order = np.argsort(ranks, kind='stable')
    labels = (masks == np.uint64(difference)).astype(np.uint8).reshape(rows, 1)
    if (np.any(masks == 0) or np.any(masks[half:] == np.uint64(difference))
            or np.count_nonzero(labels) != half):
        raise ValueError('invalid negative masks or label balance')
    return anchors[order], masks[order], labels[order]


def _call(meter: Meter, kind: str, flat: Words, apply: Callable[[Words], Words],
          chunk_rows: int) -> Words:
    output = np.empty(flat.size, dtype=np.uint64)
    for start in range(0, flat.size, chunk_rows):
        end = min(start + chunk_rows, flat.size)
        snapshot = flat[start:end].tobytes()
        chunk = np.frombuffer(snapshot, dtype=np.uint64)
        rows = end - start
        meter.check()
        meter.reserve(kind, rows)  # type: ignore[arg-type]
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
        meter.complete(kind, rows)  # type: ignore[arg-type]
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


def _production(meter: Meter, cell_id: str, predict: Predict, *,
                seams: _Seams | None = None) -> Panels:
    """Read the pinned key, then admit anchors and suffixes only on split request."""
    meter.check()
    if type(cell_id) is not str or cell_id not in config.CELL_SPECS:
        raise ValueError('invalid cell identity')
    if not callable(predict):
        raise ValueError('predict must be callable')
    spec = config.CELL_SPECS[cell_id]
    cipher = spec['cipher']
    assert isinstance(cipher, str)
    sizes, seed, domain = dict(config.SPLIT_ROWS), config.SPLIT_SEED, f'{config.DOMAIN}/{cipher}'
    chunk_rows, batch_size = config.CHUNK_ROWS, config.BATCH_SIZE
    if (set(sizes) != set(_SPLITS)
            or any(type(n) is not int or n <= 0 or n % 2 for n in sizes.values())
            or type(chunk_rows) is not int or not 0 < chunk_rows <= _CHUNK_LIMIT
            or type(batch_size) is not int or batch_size <= 0):
        raise ValueError('invalid predicted-pair batching')
    pack_rows = max(1, chunk_rows // batch_size) * batch_size
    seam = _seams() if seams is None else seams
    key, key_sha = seam.read_key(cell_id)
    if (type(key) is not bytes or len(key) != spec['key_bytes']
            or type(key_sha) is not str or sha256(key).hexdigest() != key_sha):
        raise ValueError('invalid synthetic key')
    meter.check()

    parts: dict[str, tuple[Words, Words, Labels]] = {}
    anchors: dict[str, tuple[Words, Words]] = {}
    panels: dict[tuple[str, int, str], Panel] = {}
    claimed: dict[str, int] = {}
    digests: dict[str, dict[str, str]] = {
        name: {} for name in ('plaintext_sha256', 'mask_sha256', 'label_sha256')}
    pairs: dict[str, dict[str, str]] = {}
    audit: dict[str, object] = {
        'cell_id': cell_id, 'cipher': cipher, 'key_id': spec['key_id'],
        'key_sha256': key_sha, 'difference': spec['difference'],
        'anchor_round': spec['anchor_round'], 'd_rounds': [spec['d']],
        'suffix_round_range': list(spec['suffix_round_range']),
        'split_rows': claimed, 'state_pair_sha256': pairs, **digests,
    }
    kept: Indices | None = None
    ranks: Indices | None = None
    failed = False
    active = Lock()

    def prepare(split: str) -> None:
        nonlocal kept, ranks, failed
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown predicted-pair split')
        if not active.acquire(blocking=False):
            raise ValueError('predicted-pair request already active')
        try:
            if failed:
                raise ValueError('predicted-pair admission failed on an earlier request')
            if split in claimed:
                return
            if split != _SPLITS[len(claimed)]:
                raise ValueError('predicted-pair splits must be admitted in train/dev/test order')
            failed = True
            points, masks, labels = _sample(cipher, split, sizes[split], seed, domain)
            if any(np.intersect1d(points, other[0], assume_unique=True).size
                   for other in parts.values()):
                raise ValueError('plaintext anchors overlap an earlier split')
            true = _call(meter, 'real_blocks', points,
                         lambda chunk: seam.anchor(cipher, chunk, key), chunk_rows)
            predicted = np.empty(len(points), dtype=np.uint64)
            for start in range(0, len(points), pack_rows):
                stop = min(start + pack_rows, len(points))
                predicted[start:stop] = _predict_words(
                    meter, predict, points[start:stop], batch_size)
            meter.check()
            if split == 'train':
                # Each packed word contains precisely the 64 thresholded MSB0 bits.
                kept = np.flatnonzero(predicted == true)
                ranks = np.full(len(true), -1, dtype=np.intp)
                ranks[kept] = np.arange(len(kept), dtype=np.intp)
                audit['filtered_train_rows'] = {
                    arm: len(kept) if arm == config.FILTER_ARM else len(true)
                    for arm in config.ANCHOR_ARMS}
            parts[split], anchors[split] = (points, masks, labels), (true, predicted)
            digests['plaintext_sha256'][split] = sha256(_canonical(points)).hexdigest()
            digests['mask_sha256'][split] = sha256(_canonical(masks)).hexdigest()
            digests['label_sha256'][split] = sha256(labels.tobytes()).hexdigest()
            if split == 'train':
                audit['filtered_train_rows_sha256'] = receipts.filtered_rows_digest(audit)
            pairs[split] = {}
            claimed[split] = sizes[split]
            audit['rows'] = sum(claimed.values())
            if split == 'train':
                # Complete the whole receipt before refusing an unusable selection.
                receipts.train_rows(audit, cell_id)
            failed = False
        finally:
            active.release()

    def panel(split: str, rounds: int, arm: str) -> Panel:
        if failed:
            raise ValueError('predicted-pair admission failed on an earlier request')
        if type(split) is not str or split not in claimed:
            raise ValueError('split must be prepared before its panels')
        if type(rounds) is not int or rounds not in [spec['d']]:
            raise ValueError('unknown filtered-arm endpoint')
        if type(arm) is not str or arm not in config.ANCHOR_ARMS:
            raise ValueError('unknown filtered-arm arm')
        slot = split, rounds, arm
        if slot in panels:
            return panels[slot]
        _, masks, labels = parts[split]
        true, predicted = anchors[split]
        states, arm_labels = _pair(
            true if arm == 'true' else predicted, masks, int(spec['difference']))
        if not np.array_equal(arm_labels, labels):
            raise ValueError('panel labels disagree with the shared split labels')
        if split == 'train' and arm == config.FILTER_ARM:
            if kept is None:
                raise ValueError('missing TRAIN selection')
            states, labels = states[kept], labels[kept]
        endpoint = int(spec['endpoint_round'])
        flat = _call(meter, 'real_blocks', states.reshape(-1),
                     lambda chunk: seam.resume(cipher, chunk, key, endpoint), chunk_rows)
        meter.check()
        outputs = flat.reshape(len(labels), 2)
        outputs.flags.writeable = False
        immutable = np.frombuffer(labels.tobytes(), dtype=np.uint8).reshape(-1, 1)
        pairs[split][f'd{rounds}-{arm}'] = sha256(_canonical(states)).hexdigest()
        panels[slot] = result = Panel(outputs, immutable)
        return result

    def project(full_order: Indices) -> Indices:
        if ranks is None or full_order.shape != ranks.shape or full_order.dtype != np.intp:
            raise ValueError('expected full TRAIN permutation')
        compact = ranks[full_order]
        return compact[compact >= 0]

    return Panels(audit, prepare, panel, project)


def production(cell_id: str, meter: Meter, predict: Predict) -> Panels:
    """Fixed defaults only: pinned key archive, no fresh key, no early TEST release."""
    return _production(meter, cell_id, predict)


def verify_public(meter: Meter) -> int:
    """Check both public KAT vectors and prefix/suffix consistency; 28 actual blocks.

    Each call reserves and completes its own blocks so a partial failure preserves
    spent receipts. No private archive, model or sampling panel is accessed here.
    """
    meter.check()
    for cipher in config.CIPHERS:
        key, point, full_rounds, answer = _PUBLIC[cipher]
        spec = config.CIPHER_SPECS[cipher]
        anchor_round, endpoint = spec['anchor_round'], spec['endpoint_round']
        one = np.array([point], dtype=np.uint64)

        def direct_apply(x: Words) -> Words:
            return _prefix(cipher, x, key, full_rounds)

        def packed_apply(x: Words) -> Words:
            return _batch(cipher, x, key, 0, full_rounds)

        def anchor_apply(x: Words) -> Words:
            return _anchor(cipher, x, key)

        def endpoint_apply(x: Words) -> Words:
            return _prefix(cipher, x, key, endpoint)

        def suffix_apply(x: Words) -> Words:
            return _resume(cipher, x, key, endpoint)

        direct = _call(meter, 'real_blocks', one, direct_apply, config.CHUNK_ROWS)
        packed = _call(meter, 'real_blocks', one, packed_apply, config.CHUNK_ROWS)
        if direct.tolist() != [answer] or packed.tolist() != [answer]:
            raise ValueError(f'public {cipher.upper()} KAT mismatch')
        points = np.array((point, *_PARITY_TAIL), dtype=np.uint64)
        anchor = _call(meter, 'real_blocks', points, anchor_apply, config.CHUNK_ROWS)
        complete = _call(meter, 'real_blocks', points, endpoint_apply, config.CHUNK_ROWS)
        suffix = _call(meter, 'real_blocks', anchor, suffix_apply, config.CHUNK_ROWS)
        if not np.array_equal(complete, suffix):
            raise ValueError(f'public {cipher.upper()} prefix/suffix mismatch')
        assert anchor.shape == (4,) and anchor_round in (1, 3)
    meter.check()
    return config.KAT_BLOCK_LIMIT
