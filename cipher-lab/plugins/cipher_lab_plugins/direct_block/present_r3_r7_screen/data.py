"""Screened TRAIN candidates and shared direct R3R7 panels for PRESENT-80 K01."""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import cast

import numpy as np
from numpy.typing import NDArray

from cipher_lab.ciphers import present_prefix
from cipher_lab.ciphers.present_resume import resume_r3_to_r7
from cipher_lab.execution import Kind, Meter

from ...innovation1.prefix_bridge.config import DIFFERENCE
from ..present_r3_key_control import config as historical_config
from ..present_r3_key_control import data as historical
from ..present_w3_10_distill import config as previous_distill_config
from ..present_w3_10_distill import data as previous_distill
from ..present_w3_10_distill.data import StudentPanel
from ..present_w3_10_pair import data as previous
from ..routed_lstm.cross_key_data import read_batch
from . import config  # type: ignore[attr-defined, unused-ignore]

_SPLIT_ORDER = ('train', 'dev', 'test')
_ARMS = ('baseline', 'screened')
_CHUNK_ROWS = 65_536
_SHA256_HEX = set('0123456789abcdef')
_K01 = (0x06070809, 0x02030405, 0x0001)
_WORK_UNITS = ('frozen_predictor_endpoints', 'reference_r3_blocks',
               'direct_r7_blocks', 'resumed_r7_blocks')

Floats = NDArray[np.float32]
Predict = Callable[[Floats], Floats]


class ScreeningError(ValueError):
    """A class cannot fill its fixed quota; public coverage stays in ``audit``."""

    audit: dict[str, object]

    def __init__(self, message: str, audit: dict[str, object]) -> None:
        super().__init__(message)
        self.audit = audit


@dataclass(frozen=True, slots=True)
class Expansion:
    """Expanded totals, append domain, and the original split and selected TRAIN pins."""

    candidates: int
    select_per_class: int
    domain: str
    panel_sha256: Mapping[str, str]
    train_sha256: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    """Two equal 128-bit TRAIN panels from one candidate pool, plus public audit."""

    panels: dict[str, StudentPanel]
    audit: dict[str, object]


@dataclass(frozen=True, slots=True)
class Panels:
    """Public candidate audit and one-shot TRAIN and DEV/TEST materialisers."""

    audit: dict[str, object]
    train: Callable[[Predict], TrainingBatch]
    panel: Callable[[str], StudentPanel]


def _digest(points: NDArray[np.uint64]) -> str:
    return sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()


def _ledger(work: dict[str, int]) -> None:
    if type(work) is not dict:
        raise ValueError('work must be a mutable ledger')
    for unit in _WORK_UNITS:
        for status in ('attempted', 'completed'):
            key = f'{status}_{unit}'
            if key not in work or type(work[key]) is not int or work[key] < 0:
                raise ValueError('invalid work ledger')


def _attempt(meter: Meter, work: dict[str, int], unit: str,
             kind: Kind, amount: int) -> None:
    meter.reserve(kind, amount)
    work[f'attempted_{unit}'] += amount


def _complete(meter: Meter, work: dict[str, int], unit: str,
              kind: Kind, amount: int) -> None:
    meter.complete(kind, amount)
    work[f'completed_{unit}'] += amount


def _recipe() -> tuple[dict[str, int], int, int, int, str]:
    sizes = dict(config.SPLIT_ROWS)
    candidates, quota = config.TRAIN_CANDIDATES, config.SELECT_PER_CLASS
    seed, domain = config.SPLIT_SEED, config.DOMAIN
    if (set(sizes) != set(_SPLIT_ORDER)
            or any(type(rows) is not int or rows <= 0 or rows % 2
                   for rows in sizes.values())):
        raise ValueError('invalid screening split recipe')
    if (type(candidates) is not int or candidates <= 0 or candidates % 2
            or candidates < sizes['train']
            or type(quota) is not int or quota <= 0 or 2 * quota > candidates):
        raise ValueError('invalid screening candidate recipe')
    if (type(seed) is not int or not 0 <= seed < (1 << 64)
            or type(domain) is not str or not domain):
        raise ValueError('invalid screening split recipe')
    return sizes, candidates, quota, seed, domain


def _replay_distill(meter: Meter, seen: set[int]) -> dict[str, NDArray[np.uint64]]:
    """Replay the previous distilled panel with its original seed and domain."""
    expected = config.PREVIOUS_DISTILL_PANEL_SHA256
    if not isinstance(expected, dict) or set(expected) != set(_SPLIT_ORDER):
        raise ValueError('invalid previous distilled panel digest recipe')
    if any(type(value) is not str or len(value) != 64
           or not set(value) <= _SHA256_HEX for value in expected.values()):
        raise ValueError('invalid previous distilled panel digest recipe')
    sizes = dict(previous_distill_config.SPLIT_ROWS)
    seed, domain = previous_distill_config.SPLIT_SEED, previous_distill_config.DOMAIN
    if (set(sizes) != set(_SPLIT_ORDER)
            or any(type(rows) is not int or rows <= 0 or rows % 2
                   for rows in sizes.values())
            or type(seed) is not int or not 0 <= seed < (1 << 64)
            or type(domain) is not str or not domain):
        raise ValueError('invalid previous distilled panel recipe')
    excluded = set(seen)
    claimed: set[int] = set()
    parts: dict[str, NDArray[np.uint64]] = {}
    for split in _SPLIT_ORDER:
        points = previous._sample(split, seed, sizes[split], seen, meter, domain)
        flat = {int(point) for point in points.reshape(-1)}
        if (len(flat) != points.size or flat & excluded or flat & claimed
                or _digest(points) != expected[split]):
            raise ValueError('previous distilled panel mismatch')
        claimed.update(flat)
        parts[split] = points
    return parts


def _claim(parts: dict[str, NDArray[np.uint64]], excluded: set[int],
           name: str) -> set[int]:
    claimed: set[int] = set()
    for split in _SPLIT_ORDER:
        flat = {int(point) for point in parts[split].reshape(-1)}
        if (len(flat) != parts[split].size or flat & excluded or flat & claimed):
            raise ValueError(f'{name} split endpoints overlap')
        claimed.update(flat)
    return claimed


def _pins(pins: Mapping[str, str], keys: tuple[str, ...], name: str) -> dict[str, str]:
    if not isinstance(pins, Mapping):
        raise ValueError(f'invalid {name} digest recipe')
    snapshot = dict(pins)
    if set(snapshot) != set(keys) or any(
            type(value) is not str or len(value) != 64 or not set(value) <= _SHA256_HEX
            for value in snapshot.values()):
        raise ValueError(f'invalid {name} digest recipe')
    return snapshot


def _append_train(meter: Meter, seen: set[int], seed: int, rows: int,
                  domain: str) -> NDArray[np.uint64]:
    # The sampler mutates seen. Keep a pre-sampling view for the overlap check.
    original_seen = frozenset(seen)
    append = previous._sample('train', seed, rows, seen, meter, domain)
    if append.dtype != np.uint64 or append.shape != (rows, 2):
        raise ValueError('invalid screening append endpoints')
    endpoints = {int(point) for point in append.reshape(-1)}
    if len(endpoints) != append.size or not endpoints.isdisjoint(original_seen):
        raise ValueError('screening append endpoints overlap')
    return append


def _verify_train_prefixes(
        points: NDArray[np.uint64], selected: dict[str, list[NDArray[np.intp]]],
        old_quota: int, old_candidates: int, pins: dict[str, str]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for arm, by_class in selected.items():
        prefixes = [indices[:old_quota] for indices in by_class]
        if any(len(prefix) != old_quota or np.any(prefix >= old_candidates)
               for prefix in prefixes):
            raise ValueError(f'old selected TRAIN {arm} prefix must be within original candidates')
        # Selection inserts the positive class first, then the negative class.
        digest = _digest(points[np.concatenate(prefixes)])
        if digest != pins[arm]:
            raise ValueError(f'old selected TRAIN {arm} digest mismatch')
        digests[arm] = digest
    return digests


def _key(raw: bytes) -> tuple[int, int, int]:
    if len(raw) < 10:
        raise ValueError('invalid key batch')
    value = int.from_bytes(raw[:10], 'big')
    return value & 0xffffffff, (value >> 32) & 0xffffffff, value >> 64


def _cipher(meter: Meter, work: dict[str, int], unit: str,
            points: NDArray[np.uint64], key: tuple[int, int, int],
            rounds: tuple[int, ...]) -> NDArray[np.uint64]:
    flat = points.reshape(-1)
    outputs = np.empty((len(flat), len(rounds)), dtype=np.uint64)
    for start in range(0, len(flat), _CHUNK_ROWS):
        end = min(start + _CHUNK_ROWS, len(flat))
        snapshot = flat[start:end].tobytes()
        chunk = np.frombuffer(snapshot, dtype=np.uint64)
        rows, layout = len(chunk), (chunk.shape, chunk.dtype, chunk.strides)
        _attempt(meter, work, unit, 'real_blocks', rows)
        result = present_prefix.encrypt_prefixes(chunk, key, rounds)
        if (type(result) is not np.ndarray or result.dtype != np.uint64
                or result.shape != (rows, len(rounds))
                or not result.flags.c_contiguous
                or (chunk.shape, chunk.dtype, chunk.strides) != layout
                or np.shares_memory(result, flat) or np.shares_memory(result, chunk)
                or chunk.tobytes() != snapshot):
            raise ValueError('invalid label block response')
        _complete(meter, work, unit, 'real_blocks', rows)
        outputs[start:end] = result
    return outputs


def _words(bits: NDArray[np.uint8]) -> NDArray[np.uint64]:
    packed = np.packbits(bits.astype(np.uint8, copy=False), axis=1, bitorder='big')
    return np.frombuffer(packed.tobytes(), dtype='>u8').astype(np.uint64)


def _predict_words(meter: Meter, work: dict[str, int], predict: Predict,
                   endpoints: NDArray[np.uint64]) -> NDArray[np.uint64]:
    rows = len(endpoints)
    bits = np.empty((rows, config.WIDTH), dtype=np.uint8)
    for start in range(0, rows, config.BATCH_SIZE):
        end = min(start + config.BATCH_SIZE, rows)
        chunk = endpoints[start:end]
        inputs = previous._binary_rows(chunk, config.WIDTH).astype(np.float32)
        amount = end - start
        _attempt(meter, work, 'frozen_predictor_endpoints', 'forward_rows', amount)
        result = predict(inputs)
        if (type(result) is not np.ndarray or result.dtype != np.float32
                or result.shape != (amount, config.WIDTH)
                or not np.isfinite(result).all()):
            raise ValueError('invalid absolute predictor response')
        _complete(meter, work, 'frozen_predictor_endpoints', 'forward_rows', amount)
        bits[start:end] = result >= 0
    return _words(bits)


def _resume(meter: Meter, work: dict[str, int],
            states: NDArray[np.uint64], key: tuple[int, int, int]) -> NDArray[np.uint64]:
    """Continue predicted R3 states in bounded chunks into one dense R7 vector."""
    flat = states.reshape(-1)
    outputs = np.empty(len(flat), dtype=np.uint64)
    for start in range(0, len(flat), _CHUNK_ROWS):
        end = min(start + _CHUNK_ROWS, len(flat))
        snapshot = flat[start:end].tobytes()
        chunk = np.frombuffer(snapshot, dtype=np.uint64)
        rows, layout = len(chunk), (chunk.shape, chunk.dtype, chunk.strides)
        _attempt(meter, work, 'resumed_r7_blocks', 'real_blocks', rows)
        result = resume_r3_to_r7(chunk, key)
        if (type(result) is not np.ndarray or result.dtype != np.uint64
                or result.ndim != 1 or result.shape != (rows,)
                or not result.flags.c_contiguous
                or np.shares_memory(result, states) or np.shares_memory(result, flat)
                or np.shares_memory(result, chunk) or np.shares_memory(result, outputs)
                or (chunk.shape, chunk.dtype, chunk.strides) != layout
                or chunk.tobytes() != snapshot):
            raise ValueError('invalid resumed seven-round response')
        _complete(meter, work, 'resumed_r7_blocks', 'real_blocks', rows)
        outputs[start:end] = result
    return outputs


def _labels(points: NDArray[np.uint64]) -> NDArray[np.uint8]:
    return cast(NDArray[np.uint8],
                ((points[:, :1] ^ points[:, 1:]) == DIFFERENCE).astype(np.uint8))


def _student(index: NDArray[np.intp], cipher: NDArray[np.uint64],
             labels: NDArray[np.uint8]) -> StudentPanel:
    endpoint_rows = np.empty(2 * len(index), dtype=np.intp)
    endpoint_rows[0::2] = 2 * index
    endpoint_rows[1::2] = 2 * index + 1
    blocks = cipher[endpoint_rows]
    features = np.concatenate(
        (previous._binary_rows(blocks[0::2], config.WIDTH),
         previous._binary_rows(blocks[1::2], config.WIDTH)), axis=1)
    return StudentPanel(features.astype(np.float32, copy=False), labels[index].copy())


def production(meter: Meter, work: dict[str, int], *,
               expansion: Expansion | None = None) -> Panels:
    """Replay endpoint histories, optionally extend TRAIN, and defer every cipher."""
    _ledger(work)
    meter.check()
    if expansion is not None and (
            type(expansion.candidates) is not int or expansion.candidates > 512_000):
        raise ValueError('invalid screening expansion recipe')
    location = os.environ.get('PRESENT_R3_KEY_BATCH')
    if not location:
        raise ValueError('key batch unavailable')
    path = Path(location).absolute()
    pin, count = historical_config.KEY_BATCH_SHA256, historical_config.KEY_COUNT
    read_batch(path, pin, count)
    meter.check()
    history_audit, history = historical._plaintext(meter)
    seen = {int(point) for part in ('train', 'test') for point in history[part]}
    history_seen = set(seen)
    old_parts = previous._replay_historical(meter, seen)
    old_seen = _claim(old_parts, history_seen, 'historical B')
    pair_parts = previous_distill._replay_previous(meter, seen)
    pair_seen = _claim(pair_parts, history_seen | old_seen, 'previous pair')
    distill_parts = _replay_distill(meter, seen)
    distill_seen = _claim(distill_parts, history_seen | old_seen | pair_seen,
                          'previous distilled')
    sizes, old_candidates, old_quota, seed, domain = _recipe()
    candidates, selected_quota = old_candidates, old_quota
    panel_pins: dict[str, str] | None = None
    train_pins: dict[str, str] | None = None
    if expansion is not None:
        candidates, selected_quota = expansion.candidates, expansion.select_per_class
        if (candidates <= old_candidates or candidates % 2
                or type(selected_quota) is not int or selected_quota < old_quota
                or 2 * selected_quota > candidates
                or type(expansion.domain) is not str or not expansion.domain
                or not expansion.domain.isascii() or expansion.domain == domain):
            raise ValueError('invalid screening expansion recipe')
        panel_pins = _pins(expansion.panel_sha256, _SPLIT_ORDER, 'old screening panel')
        train_pins = _pins(expansion.train_sha256, _ARMS, 'old selected TRAIN')
    excluded = history_seen | old_seen | pair_seen | distill_seen
    meter.check()
    parts = {
        'train': previous._sample('train', seed, old_candidates, seen, meter, domain),
        'dev': previous._sample('dev', seed, sizes['dev'], seen, meter, domain),
        'test': previous._sample('test', seed, sizes['test'], seen, meter, domain),
    }
    original_endpoints = _claim(parts, excluded, 'new')
    meter.check()
    digests = {split: _digest(points) for split, points in parts.items()}
    expansion_audit: dict[str, object] | None = None
    if expansion is not None:
        if digests != panel_pins:
            raise ValueError('old screening panel digest mismatch')
        seen.update(excluded)
        seen.update(original_endpoints)
        append_count = candidates - old_candidates
        append = _append_train(meter, seen, seed, append_count, expansion.domain)
        meter.check()
        expansion_audit = {
            'old_split_endpoints_sha256': digests.copy(),
            'append_endpoints_sha256': _digest(append),
            'append_domain': expansion.domain,
            'append_candidates': append_count,
        }
        # Preserve every old per-class prefix by retaining the entire old order.
        parts['train'] = np.concatenate((parts['train'], append))
        digests['train'] = _digest(parts['train'])
        sizes['train'] = 2 * selected_quota
    old_digests = {split: _digest(points) for split, points in old_parts.items()}
    pair_digests = {split: _digest(points) for split, points in pair_parts.items()}
    distill_digests = {split: _digest(points) for split, points in distill_parts.items()}
    audit: dict[str, object] = {
        'key_id': 'K01', 'key_batch_sha256': pin, 'history': history_audit,
        'split_rows': sizes, 'train_candidates': candidates,
        'split_seed': seed, 'split_domain': domain,
        'split_endpoints_sha256': digests,
        'candidate_endpoints_sha256': digests['train'],
        'previous_distill_panel_sha256': dict(config.PREVIOUS_DISTILL_PANEL_SHA256),
        'old_b_split_endpoints_sha256': old_digests,
        'previous_pair_split_endpoints_sha256': pair_digests,
        'previous_distill_split_endpoints_sha256': distill_digests,
        'difference': DIFFERENCE, 'width': config.WIDTH,
        'cipher_bits': config.INPUT_BITS, 'slots': list(config.SLOTS),
        'select_per_class': config.SELECT_PER_CLASS if expansion is None else selected_quota,
        'kat_blocks': config.KAT_BLOCKS,
    }
    if expansion_audit is not None:
        audit['expansion'] = expansion_audit
    attempted: set[str] = set()
    active = Lock()

    def snapshot_key() -> tuple[int, int, int]:
        raw = read_batch(path, pin, count)
        return _key(raw)

    def train(predict: Predict) -> TrainingBatch:
        if not active.acquire(blocking=False):
            raise ValueError('screening request is not reentrant')
        try:
            if not callable(predict):
                raise ValueError('predict must be callable')
            if 'train' in attempted:
                raise ValueError('screening train already requested')
            attempted.add('train')
            meter.check()
            key = snapshot_key()
            points = parts['train']
            flat = points.reshape(-1)
            true3 = _cipher(meter, work, 'reference_r3_blocks', flat, key, (3,))
            direct7 = _cipher(meter, work, 'direct_r7_blocks', flat, key, (7,))
            predicted3 = _predict_words(meter, work, predict, flat)
            resumed7 = _resume(meter, work, predicted3, key)
            endpoint_ok = predicted3 == true3[:, 0]
            resume_eq = resumed7 == direct7[:, 0]
            # Rounds four to seven are a permutation at the same key, so the
            # continuation of a predicted R3 block meets the direct R7 block
            # exactly when that prediction matched the true R3 block. Anything
            # else means the two panel sources disagree, so stop before panels.
            if not np.array_equal(resume_eq, endpoint_ok):
                raise ValueError('resumed continuation disagrees with direct R7')
            labels = _labels(points)
            pair_ok = endpoint_ok.reshape(-1, 2).all(axis=1)
            # Observed continuation equality only; endpoint correctness never
            # masks this audit count.
            consistent = resume_eq.reshape(-1, 2).all(axis=1)

            quota = config.SELECT_PER_CLASS if train_pins is None else selected_quota
            classes: dict[str, dict[str, int]] = {}
            baseline_parts: list[NDArray[np.intp]] = []
            screened_parts: list[NDArray[np.intp]] = []
            short = False
            for name, value in (('positive', 1), ('negative', 0)):
                index = np.flatnonzero(labels[:, 0] == value).astype(np.intp)
                endpoint_rows = np.stack((2 * index, 2 * index + 1), axis=1).reshape(-1)
                baseline = index[:quota]
                screened = index[pair_ok[index]][:quota]
                classes[name] = {
                    'candidates': len(index),
                    'correct_endpoints': int(endpoint_ok[endpoint_rows].sum()),
                    'correct_pairs': int(pair_ok[index].sum()),
                    'consistent_r7_pairs': int(consistent[index].sum()),
                    'baseline_selected': len(baseline),
                    'screened_selected': len(screened),
                    'selected_overlap': int(np.intersect1d(
                        baseline, screened, assume_unique=True).size),
                }
                baseline_parts.append(baseline)
                screened_parts.append(screened)
                short |= len(baseline) < quota or len(screened) < quota
            baseline_index = np.concatenate(baseline_parts).astype(np.intp)
            screened_index = np.concatenate(screened_parts).astype(np.intp)
            audit: dict[str, object] = {
                'classes': classes,
                'train_endpoints_sha256': {
                    'baseline': _digest(points[baseline_index]),
                    'screened': _digest(points[screened_index]),
                },
                'candidate_endpoints_sha256': _digest(points),
            }
            if short:
                raise ScreeningError(
                    'screened class quota is not covered by correct endpoint pairs', audit)
            if train_pins is not None:
                audit['expansion'] = {'old_train_endpoints_sha256': _verify_train_prefixes(
                    points, {'baseline': baseline_parts, 'screened': screened_parts},
                    old_quota, old_candidates, train_pins)}
            panels = {
                'baseline': _student(baseline_index, resumed7, labels),
                'screened': _student(screened_index, resumed7, labels),
            }
            meter.check()
            return TrainingBatch(panels, audit)
        finally:
            active.release()

    def panel(split: str) -> StudentPanel:
        if not active.acquire(blocking=False):
            raise ValueError('screening request is not reentrant')
        try:
            if type(split) is not str or split not in ('dev', 'test'):
                raise ValueError('invalid screening panel split')
            if split in attempted:
                raise ValueError('screening panel already requested')
            attempted.add(split)
            meter.check()
            key = snapshot_key()
            points = parts[split]
            cipher = _cipher(meter, work, 'direct_r7_blocks', points, key, (7,))
            labels = _labels(points)
            index = np.arange(len(points), dtype=np.intp)
            meter.check()
            return _student(index, cipher[:, 0], labels)
        finally:
            active.release()

    return Panels(audit, train, panel)


def gate(meter: Meter) -> None:
    """Run the existing 18-block gate plus four R3/R7 and two resume blocks."""
    from ..present_w3_10 import data as w3_data

    w3_data.gate(meter)
    points = np.array([0x0123456789ABCDEF, 0x0123456789ABCDEF ^ DIFFERENCE],
                      dtype=np.uint64)
    meter.reserve('real_blocks', 4)
    result = present_prefix.encrypt_prefixes(points, _K01, (3, 7))
    if (type(result) is not np.ndarray or result.dtype != np.uint64
            or result.shape != (2, 2) or not result.flags.c_contiguous
            or np.shares_memory(result, points)
            or points.tolist() != [0x0123456789ABCDEF,
                                   0x0123456789ABCDEF ^ DIFFERENCE]):
        raise ValueError('public three-and-seven-round batch gate')
    meter.complete('real_blocks', 4)
    states = result[:, 0].copy()
    direct = result[:, 1]
    meter.reserve('real_blocks', 2)
    resumed = resume_r3_to_r7(states, _K01)
    if (type(resumed) is not np.ndarray or resumed.dtype != np.uint64
            or resumed.shape != (2,) or not resumed.flags.c_contiguous
            or np.shares_memory(resumed, states)
            or not np.array_equal(resumed, direct)):
        raise ValueError('public resumed seven-round gate')
    meter.complete('real_blocks', 2)
    meter.check()
