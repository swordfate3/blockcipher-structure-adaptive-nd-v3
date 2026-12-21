"""Lazy synthetic plaintext pairs, CHAM-only public gate and two archive bindings."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from os import environ
from threading import Lock

import numpy as np

from cipher_lab.execution import Meter

from ..cross_structure_state_pair.data import Panel, Words
from ..fit import Labels
from ..routed64_completion import config as archive_config
from ..routed64_completion import data as binding
from ..routed64_completion import key_archive as new_archive
from ..routed64_frontier import key_archive as old_archive
from ..simeck_r3_predicted_pair.data import _call, _draw, _pair
from . import config

_COMPLETION_SHA256 = 'ff0eea77e9fc6ef3de81ea35492893b1ebf7148a5fc04f12de078bd4b033666a'


@dataclass(frozen=True, slots=True)
class Panels:
    audit: dict[str, object]
    panel: Callable[[str, str], Panel] = field(repr=False)
    admit_test: Callable[[], None] = field(repr=False)


def _sample(cipher: str, split: str, rows: int) -> tuple[Words, Labels]:
    if rows <= 0 or rows % 2:
        raise ValueError('invalid panel size')
    domain = f'{config.DOMAIN}/{cipher}'

    def draw(purpose: str, size: int) -> Words:
        raw = _draw(split, purpose, config.SPLIT_SEED, size, domain)
        return np.frombuffer(raw, dtype='<u8').astype(np.uint64, copy=False)

    half = rows // 2
    delta = config.DIFFERENCES[cipher]
    candidates = draw('masks', half + 8)
    negatives = candidates[(candidates != 0) & (candidates != delta)][:half]
    if len(negatives) != half:
        raise ValueError('negative mask draw ceiling')
    masks = np.empty(rows, dtype=np.uint64)
    masks[:half], masks[half:] = delta, negatives
    order = np.argsort(draw('order', rows), kind='stable')
    return _pair(draw('anchors', rows)[order], masks[order], delta)


def gate(meter: Meter) -> None:
    from cipher_lab.ciphers import prefix64

    meter.check()
    meter.reserve('real_blocks', config.KAT_BLOCKS_PER_CIPHER)
    try:
        verified = prefix64.verify_public('cham')
    except Exception:
        pass
    else:
        if type(verified) is int and verified == config.KAT_BLOCKS_PER_CIPHER:
            meter.complete('real_blocks', config.KAT_BLOCKS_PER_CIPHER)
            meter.check()
            return
    raise ValueError('public gate failed')


def production(meter: Meter) -> Panels:
    if environ.get('ROUTED64_COMPLETION_KEY_ARCHIVE_SHA256') != _COMPLETION_SHA256:
        raise ValueError('invalid key archive')
    api = binding._api()
    old, new, new_sha = binding._archives(meter, binding._Settings(), api)
    if (type(new) is not bytes or len(new) != 64 or new_sha != _COMPLETION_SHA256
            or sha256(new).hexdigest() != _COMPLETION_SHA256):
        raise ValueError('invalid key archive')
    keys: dict[tuple[str, str], bytes] = {}
    archives = ((old, old_archive.KEY_LAYOUT), (new, new_archive.KEY_LAYOUT))
    for raw, layout in archives:
        offset = 0
        for cipher, width in layout:
            for key_id in config.KEY_IDS:
                keys[cipher, key_id] = raw[offset:offset + width]
                offset += width
    audit: dict[str, object] = {
        'key_archives': {'routed64-v1': {'sha256': archive_config.KEY_ARCHIVE_SHA256, 'bytes': 80},
                         'simeck-cham-v1': {'sha256': new_sha, 'bytes': 64}},
        'key_sha256': {cipher: {key: sha256(keys[cipher, key]).hexdigest()
                                for key in config.KEY_IDS} for cipher in config.ROUNDS},
    }
    requested: set[tuple[str, str]] = set()
    finished: set[tuple[str, str]] = set()
    cache: dict[str, tuple[str, Words, Labels]] = {}
    active = Lock()
    admitted = closed = False

    def admit_test() -> None:
        nonlocal admitted
        meter.check()
        if closed or admitted or finished != {(slot, split) for slot in config.SLOTS
                                              for split in ('train', 'dev')}:
            raise ValueError('incomplete global panel gate')
        cache.clear()
        admitted = True

    def panel(slot: str, split: str) -> Panel:
        nonlocal closed
        if not active.acquire(blocking=False):
            closed = True
            raise ValueError('reentrant panel request')
        try:
            if (closed or slot not in config.CELLS or split not in config.SPLIT_ROWS
                    or (slot, split) in requested or (split == 'test') != admitted
                    or (split == 'dev' and (slot, 'train') not in finished)):
                raise ValueError('invalid panel request')
            requested.add((slot, split))
            meter.check()
            cipher, rounds, key_id = config.CELLS[slot]
            cached = cache.get(split)
            if cached is None or cached[0] != cipher:
                points, labels = _sample(cipher, split, config.SPLIT_ROWS[split])
                points.flags.writeable = labels.flags.writeable = False
                cache[split] = cipher, points, labels
            else:
                _, points, labels = cached

            def encrypt(chunk: Words) -> Words:
                if closed:
                    raise ValueError('closed panel provider')
                output = api.encrypt(cipher, chunk, keys[cipher, key_id], rounds)
                if closed:
                    raise ValueError('closed panel provider')
                return output

            encrypted = _call(meter, 'real_blocks', points.reshape(-1), encrypt, config.CHUNK_ROWS)
            meter.check()
            finished.add((slot, split))
            return Panel(encrypted.reshape(-1, 2), labels)
        except BaseException:
            closed = True
            raise
        finally:
            active.release()

    return Panels(audit, panel, admit_test)
