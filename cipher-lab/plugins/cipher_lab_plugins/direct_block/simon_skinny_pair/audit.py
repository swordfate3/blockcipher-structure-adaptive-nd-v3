"""Canonical digest and validation of each cell's TRAIN row-count receipt."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from hashlib import sha256

from . import config

_SHA = re.compile('[0-9a-f]{64}')
_TRAIN_DIGESTS = ('plaintext_sha256', 'mask_sha256', 'label_sha256')


class FilteredTrainError(ValueError):
    """A counted TRAIN selection cannot be admitted for classifier fitting."""


class EmptyTrainError(FilteredTrainError):
    def __init__(self) -> None:
        super().__init__('FILTERED_TRAIN_EMPTY')


class SingletonTrainError(FilteredTrainError):
    """A one-row filtered TRAIN panel cannot fit the BatchNorm classifier."""

    def __init__(self) -> None:
        super().__init__('FILTERED_TRAIN_SINGLETON')


def filtered_rows_digest(panel: Mapping[str, object]) -> str:
    split_digests: dict[str, str] = {}
    for field in _TRAIN_DIGESTS:
        split = panel.get(field)
        digest = split.get('train') if isinstance(split, dict) else None
        if type(digest) is not str or not _SHA.fullmatch(digest):
            raise ValueError('invalid TRAIN panel digest')
        split_digests[field] = digest
    payload = {
        'method': config.METHOD,
        'cell_id': panel['cell_id'],
        'cipher': panel['cipher'],
        'key_id': panel['key_id'],
        'key_sha256': panel['key_sha256'],
        'difference': panel['difference'],
        'anchor_round': panel['anchor_round'],
        'd_rounds': panel['d_rounds'],
        'suffix_round_range': panel['suffix_round_range'],
        'filtered_train_rows': panel['filtered_train_rows'],
        'train_digests': split_digests,
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=True).encode('ascii')).hexdigest()


def train_rows(panel: Mapping[str, object], cell_id: str, *, admit: bool = True) -> dict[str, int]:
    """Verify receipts including 0/1 rows; fitting admission separately rejects them."""
    rows, key_sha = panel.get('filtered_train_rows'), panel.get('key_sha256')
    sizes = panel.get('split_rows')
    if cell_id not in config.CELL_SPECS:
        raise ValueError('invalid filtered TRAIN rows audit')
    spec = config.CELL_SPECS[cell_id]
    full = config.SPLIT_ROWS['train']
    if (panel.get('cell_id') != cell_id
            or panel.get('cipher') != spec['cipher']
            or panel.get('key_id') != spec['key_id']
            or panel.get('difference') != spec['difference']
            or panel.get('anchor_round') != spec['anchor_round']
            or panel.get('d_rounds') != [spec['d']]
            or panel.get('suffix_round_range') != list(spec['suffix_round_range'])
            or type(key_sha) is not str or not _SHA.fullmatch(key_sha)
            or not isinstance(sizes, dict) or type(sizes.get('train')) is not int
            or sizes['train'] != full or type(rows) is not dict
            or rows.keys() != set(config.ANCHOR_ARMS)):
        raise ValueError('invalid filtered TRAIN rows audit')
    result: dict[str, int] = {}
    for arm in config.ANCHOR_ARMS:
        count = rows[arm]
        if type(count) is not int or not 0 <= count <= full:
            raise ValueError('invalid filtered TRAIN row count')
        if arm != config.FILTER_ARM and count != full:
            raise ValueError('unfiltered TRAIN row count changed')
        result[arm] = count
    if panel.get('filtered_train_rows_sha256') != filtered_rows_digest(panel):
        raise ValueError('filtered TRAIN rows digest mismatch')
    if admit and result[config.FILTER_ARM] == 0:
        raise EmptyTrainError()
    if admit and result[config.FILTER_ARM] == 1:
        raise SingletonTrainError()
    return result
