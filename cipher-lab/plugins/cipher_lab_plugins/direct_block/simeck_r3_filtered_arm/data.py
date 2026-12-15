"""Shared R3 panels with exact-match admission for one TRAIN arm."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from threading import Lock

import numpy as np

from cipher_lab.execution import Meter

from ..simeck_r3_predicted_pair import data as base
from ..simeck_r3_predicted_pair.data import _Seams as _Seams
from ..simeck_r3_predicted_pair.data import verify_public as verify_public
from . import audit as receipts
from . import config

_SPLITS = ('train', 'dev', 'test')


@dataclass(frozen=True, slots=True)
class Panels(base.Panels):
    _project: Callable[[base.Indices], base.Indices] = field(repr=False, compare=False)

    def project_train_order(self, full_order: base.Indices) -> base.Indices:
        """Project one full epoch permutation into the filtered panel's compact indices."""
        return self._project(full_order)


def _production(meter: Meter, key_id: str, predict: base.Predict, *,
                seams: _Seams | None = None) -> Panels:
    meter.check()
    if type(key_id) is not str or key_id not in config.KEY_IDS or not callable(predict):
        raise ValueError('invalid filtered-arm provider identity')
    sizes, seed, domain = dict(config.SPLIT_ROWS), config.SPLIT_SEED, config.DOMAIN
    chunk, batch = config.CHUNK_ROWS, config.BATCH_SIZE
    if (set(sizes) != set(_SPLITS)
            or any(type(n) is not int or n <= 0 or n % 2 for n in sizes.values())
            or type(chunk) is not int or not 0 < chunk <= base._CHUNK_LIMIT
            or type(batch) is not int or batch <= 0):
        raise ValueError('invalid filtered-arm batching')
    # The shared packer stages 64 booleans per row. Bound that staging buffer
    # without changing the predictor's original batch boundaries.
    pack_rows = max(1, chunk // batch) * batch
    seam = base._seams() if seams is None else seams
    key, key_sha = seam.read_key(key_id)
    if (type(key) is not bytes or len(key) != base._KEY_BYTES
            or type(key_sha) is not str or sha256(key).hexdigest() != key_sha):
        raise ValueError('invalid synthetic key')
    meter.check()

    parts: dict[str, tuple[base.Words, base.Words, base.Labels]] = {}
    anchors: dict[str, tuple[base.Words, base.Words]] = {}
    panels: dict[tuple[str, int, str], base.Panel] = {}
    claimed: dict[str, int] = {}
    digests: dict[str, dict[str, str]] = {
        name: {} for name in ('plaintext_sha256', 'mask_sha256', 'label_sha256')}
    pairs: dict[str, dict[str, str]] = {}
    audit: dict[str, object] = {
        'key_id': key_id, 'key_sha256': key_sha, 'difference': config.DIFFERENCE,
        'anchor_round': config.ANCHOR_ROUND, 'd_rounds': list(config.D_ROUNDS),
        'split_rows': claimed, 'state_pair_sha256': pairs, **digests,
    }
    kept: base.Indices | None = None
    ranks: base.Indices | None = None
    failed = False
    active = Lock()

    def prepare(split: str) -> None:
        nonlocal kept, ranks, failed
        if type(split) is not str or split not in sizes:
            raise ValueError('unknown filtered-arm split')
        if not active.acquire(blocking=False):
            raise ValueError('filtered-arm request already active')
        try:
            if split in claimed:
                return
            if failed:
                raise ValueError('filtered-arm admission failed on an earlier request')
            if split != _SPLITS[len(claimed)]:
                raise ValueError('filtered-arm splits must be admitted in train/dev/test order')
            failed = True
            points, masks, labels = base._sample(split, sizes[split], seed, domain)
            if any(np.intersect1d(points, other[0], assume_unique=True).size
                   for other in parts.values()):
                raise ValueError('plaintext anchors overlap an earlier split')
            true = base._call(meter, 'real_blocks', points, lambda x: seam.anchor(x, key), chunk)
            predicted = np.empty(len(points), dtype=np.uint64)
            for start in range(0, len(points), pack_rows):
                stop = min(start + pack_rows, len(points))
                predicted[start:stop] = base._predict_words(
                    meter, predict, points[start:stop], batch)
            meter.check()
            if split == 'train':
                # Each packed word contains precisely the 64 thresholded MSB0 bits.
                kept = np.flatnonzero(predicted == true)
                if not len(kept):
                    raise ValueError('no exact TRAIN predictions')
                ranks = np.full(len(true), -1, dtype=np.intp)
                ranks[kept] = np.arange(len(kept), dtype=np.intp)
                audit['filtered_train_rows'] = {arm: len(kept) if arm == config.FILTER_ARM
                                                else len(true) for arm in config.ANCHOR_ARMS}
            parts[split], anchors[split] = (points, masks, labels), (true, predicted)
            digests['plaintext_sha256'][split] = sha256(base._canonical(points)).hexdigest()
            digests['mask_sha256'][split] = sha256(base._canonical(masks)).hexdigest()
            digests['label_sha256'][split] = sha256(labels.tobytes()).hexdigest()
            if split == 'train':
                audit['filtered_train_rows_sha256'] = receipts.filtered_rows_digest(audit)
            pairs[split] = {}
            claimed[split] = sizes[split]
            audit['rows'] = sum(claimed.values())
            failed = False
        finally:
            active.release()

    def panel(split: str, rounds: int, arm: str) -> base.Panel:
        if type(split) is not str or split not in claimed:
            raise ValueError('split must be prepared before its panels')
        if type(rounds) is not int or rounds not in config.D_ROUNDS:
            raise ValueError('unknown filtered-arm endpoint')
        if type(arm) is not str or arm not in config.ANCHOR_ARMS:
            raise ValueError('unknown filtered-arm arm')
        slot = split, rounds, arm
        if slot in panels:
            return panels[slot]
        _, masks, labels = parts[split]
        true, predicted = anchors[split]
        states, arm_labels = base._pair(true if arm == 'true' else predicted,
                                        masks, config.DIFFERENCE)
        if not np.array_equal(arm_labels, labels):
            raise ValueError('panel labels disagree with the shared split labels')
        if split == 'train' and arm == config.FILTER_ARM:
            if kept is None:
                raise ValueError('missing TRAIN selection')
            states, labels = states[kept], labels[kept]
        flat = base._call(meter, 'real_blocks', states.reshape(-1), lambda x: seam.resume(
            x, key, config.ANCHOR_ROUND + rounds), chunk)
        meter.check()
        outputs = flat.reshape(len(labels), 2)
        outputs.flags.writeable = False
        immutable = np.frombuffer(labels.tobytes(), dtype=np.uint8).reshape(-1, 1)
        pairs[split][f'd{rounds}-{arm}'] = sha256(base._canonical(states)).hexdigest()
        panels[slot] = result = base.Panel(outputs, immutable)
        return result

    def project(full_order: base.Indices) -> base.Indices:
        if ranks is None or full_order.shape != ranks.shape or full_order.dtype != np.intp:
            raise ValueError('expected full TRAIN permutation')
        compact = ranks[full_order]
        return compact[compact >= 0]

    return Panels(audit, prepare, panel, project)


def production(key_id: str, meter: Meter, predict: base.Predict) -> Panels:
    return _production(meter, key_id, predict)
