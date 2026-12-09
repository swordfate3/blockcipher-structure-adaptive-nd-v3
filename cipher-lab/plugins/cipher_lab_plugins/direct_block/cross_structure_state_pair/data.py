"""Lazy, aligned R3 state-pair panels for the synthetic benchmark."""
from __future__ import annotations

import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from importlib import import_module
from threading import Lock
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Meter, Stopped

from ..fit import BatchPanel, Floats, Indices, Labels
from . import config

Words = NDArray[np.uint64]
_SPLITS = ('train', 'dev', 'test')
_MAX_REJECTIONS = 4096  # additional candidates per class, per split
_WORD_SPACE = 1 << 64


class _Suffix(Protocol):
    @property
    def KEY_BYTES(self) -> Mapping[str, int]: ...

    def continue_blocks(self, cipher: str, states: Words, key: bytes, rounds: int) -> Words: ...


@dataclass(frozen=True, slots=True)
class Panel(BatchPanel):
    """Indexed pairs of packed outputs, unpacked MSB-first only on demand."""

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
    """Live public audit and a lazy, split-ordered panel accessor."""

    audit: dict[str, object]
    _panel: Callable[[str, int], Panel] = field(repr=False)

    def panel(self, split: str, rounds: int) -> Panel:
        return self._panel(split, rounds)


def _stream(seed: int, domain: str, cipher: str, split: str, purpose: str) -> np.random.Generator:
    message = '\0'.join((domain, str(seed), cipher, split, purpose)).encode('ascii')
    return np.random.Generator(np.random.PCG64(int.from_bytes(sha256(message).digest(), 'little')))


def _sample(
    *, cipher: str, split: str, rows: int, difference: int, chunk_rows: int,
    seed: int, domain: str, prior: set[int], meter: Meter,
) -> tuple[Words, Labels, dict[str, int]]:
    quota = rows // 2
    states = np.empty((rows, 2), dtype=np.uint64)
    labels = np.zeros((rows, 1), dtype=np.uint8)
    labels[:quota] = 1
    # The exclusion set for TEST stays fixed while sampling both classes.
    current: set[int] | None = None if split == 'test' else set()
    prior_rejections = mask_rejections = duplicate_rejections = 0
    for positive, purpose in ((True, 'positive'), (False, 'negative')):
        rng = _stream(seed, domain, cipher, split, purpose)
        start = 0 if positive else quota
        accepted = attempted = 0
        while accepted < quota:
            remaining = quota + _MAX_REJECTIONS - attempted
            if remaining == 0:
                raise ValueError(f'{split} {purpose} draw ceiling')
            meter.check()
            count = min(quota - accepted, chunk_rows, remaining)
            candidates = rng.integers(0, _WORD_SPACE, size=(count, 1 if positive else 2),
                                      dtype=np.uint64)
            attempted += count
            for draw in candidates.tolist():
                left = draw[0]
                mask = difference if positive else draw[1]
                if not positive and mask in (0, difference):
                    mask_rejections += 1
                    continue
                right = left ^ mask
                if left in prior or right in prior:
                    prior_rejections += 1
                    continue
                if current is not None:
                    if left in current or right in current:
                        duplicate_rejections += 1
                        continue
                    current.update((left, right))
                states[start + accepted] = left, right
                accepted += 1
    meter.check()
    order = _stream(seed, domain, cipher, split, 'order').permutation(rows)
    coverage = {
        'positive_rows': quota, 'negative_rows': quota,
        'candidate_rows': rows + prior_rejections + mask_rejections + duplicate_rejections,
        'prior_endpoint_rejections': prior_rejections, 'mask_rejections': mask_rejections,
        'within_split_endpoint_rejections': duplicate_rejections,
    }
    return states[order], labels[order], coverage


def _continue(
    suffix: _Suffix, cipher: str, states: Words, key: bytes, rounds: int,
    chunk_rows: int, meter: Meter,
) -> Words:
    flat = states.reshape(-1)
    output = np.empty_like(flat)
    for start in range(0, len(flat), chunk_rows):
        end = min(start + chunk_rows, len(flat))
        snapshot = flat[start:end].tobytes()
        chunk = np.frombuffer(snapshot, dtype=np.uint64)
        meter.reserve('real_blocks', end - start)
        try:
            result = suffix.continue_blocks(cipher, chunk, key, rounds)
        except Exception:
            raise Stopped('ORACLE_FAILED') from None
        if (type(result) is not np.ndarray or result.shape != (end - start,)
                or result.dtype != np.uint64 or not result.flags.c_contiguous
                or np.shares_memory(result, chunk) or chunk.shape != (end - start,)
                or chunk.dtype != np.uint64 or chunk.tobytes() != snapshot):
            raise ValueError('invalid continuation response')
        output[start:end] = result
        meter.complete('real_blocks', end - start)
    output.flags.writeable = False
    return output.reshape(states.shape)


def _canonical(words: Words) -> bytes:
    return words.astype('<u8', copy=False).tobytes(order='C')


def production(cipher: str, meter: Meter) -> Panels:
    """Hold one synthetic key in memory and admit rows only on their split request."""
    sizes, endpoints = dict(config.SPLIT_ROWS), config.ROUNDS
    chunk_rows, seed, domain = config.CHUNK_ROWS, config.SPLIT_SEED, config.DOMAIN
    if type(cipher) is not str or cipher not in config.DIFFERENCES:
        raise ValueError('unknown state-pair cipher')
    difference = config.DIFFERENCES[cipher]
    if (set(sizes) != set(_SPLITS)
            or any(type(n) is not int or n <= 0 or n % 2 for n in sizes.values())
            or endpoints != (7, 10)
            or type(chunk_rows) is not int or chunk_rows <= 0
            or type(seed) is not int or not 0 <= seed < _WORD_SPACE
            or type(domain) is not str or not domain or not domain.isascii() or '\0' in domain
            or type(difference) is not int or not 0 < difference < _WORD_SPACE):
        raise ValueError('invalid state-pair recipe')
    suffix = cast(_Suffix, import_module('cipher_lab.ciphers.suffix64'))
    key_bytes = suffix.KEY_BYTES[cipher]
    if type(key_bytes) is not int or key_bytes <= 0:
        raise ValueError('invalid state-pair key length')
    meter.check()
    try:
        key = secrets.token_bytes(key_bytes)
    except Exception:
        raise Stopped('RANDOM_UNAVAILABLE') from None
    if type(key) is not bytes or len(key) != key_bytes:
        raise Stopped('RANDOM_UNAVAILABLE')
    meter.check()

    state_hash, label_hash = sha256(), sha256()
    split_rows: dict[str, int] = {}
    output_digests: dict[str, dict[str, str]] = {}
    audit: dict[str, object] = {
        'rows': 0, 'split_rows': split_rows, 'state_pair_sha256': state_hash.hexdigest(),
        'label_sha256': label_hash.hexdigest(),
    }
    prior: set[int] = set()
    pending: dict[str, tuple[Words, Labels]] = {}
    admitted: dict[tuple[str, int], Panel] = {}
    failed = False
    active = Lock()

    def admit(split: str) -> tuple[Words, Labels]:
        states, labels, coverage = _sample(
            cipher=cipher, split=split, rows=sizes[split], difference=difference,
            chunk_rows=chunk_rows, seed=seed, domain=domain, prior=prior, meter=meter,
        )
        # Only earlier splits are exclusions. There is no later split after TEST.
        if split != 'test':
            for start in range(0, len(states), chunk_rows):
                meter.check()
                prior.update(states[start:start + chunk_rows].reshape(-1).tolist())
        else:
            prior.clear()
        state_bytes, label_bytes = _canonical(states), labels.tobytes()
        state_hash.update(state_bytes)
        label_hash.update(label_bytes)
        # Bytes backing the view keep shared ordered labels immutable.
        labels = np.frombuffer(label_bytes, dtype=np.uint8).reshape(-1, 1)
        split_rows[split] = len(states)
        digests: dict[str, str] = {}
        output_digests[split] = digests
        audit[split] = {
            'rows': len(states), 'state_pair_sha256': sha256(state_bytes).hexdigest(),
            'label_sha256': sha256(label_bytes).hexdigest(), 'output_sha256': digests,
            'coverage': coverage,
        }
        audit.update(rows=sum(split_rows.values()), state_pair_sha256=state_hash.hexdigest(),
                     label_sha256=label_hash.hexdigest())
        pending[split] = states, labels
        return states, labels

    def panel(split: str, rounds: int) -> Panel:
        nonlocal failed
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown state-pair split')
        if type(rounds) is not int or rounds not in endpoints:
            raise ValueError('unknown state-pair endpoint')
        if not active.acquire(blocking=False):
            raise ValueError('state-pair request already active')
        try:
            slot = split, rounds
            if slot in admitted:
                return admitted[slot]
            if failed:
                raise ValueError('state-pair admission failed on an earlier request')
            before = _SPLITS[:_SPLITS.index(split)]
            if any(earlier not in split_rows for earlier in before):
                raise ValueError('state-pair splits must be admitted in train/dev/test order')
            # Keep the provider closed if sampling, metering, or continuation fails.
            failed = True
            states, labels = pending[split] if split in pending else admit(split)
            outputs = _continue(suffix, cipher, states, key, rounds, chunk_rows, meter)
            meter.check()
            output_digests[split][f'c{rounds}'] = sha256(_canonical(outputs)).hexdigest()
            admitted[slot] = result = Panel(outputs, labels)
            if all((split, r) in admitted for r in endpoints):
                del pending[split]
            failed = False
            return result
        finally:
            active.release()

    return Panels(audit, panel)
