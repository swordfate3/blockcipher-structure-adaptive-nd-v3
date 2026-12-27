"""Standard-library-only public checkpoint descriptors, never secret material."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from hashlib import sha256
from typing import cast

from . import config


def digest(value: object) -> str:
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('invalid public SHA-256')
    return value


def canonical_sha(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                   allow_nan=False).encode()
    ).hexdigest()


def descriptor(slot: str, *, key_sha256: str, source_sha256: str) -> dict[str, object]:
    cipher, target_round, key = config.CELLS[slot]
    return dict(
        method=config.METHOD,
        model_identity=config.MODEL_IDENTITY,
        model_identity_sha256=canonical_sha(config.MODEL_IDENTITY),
        slot=slot,
        cipher=cipher,
        cipher_variant=config.CIPHER_VARIANT,
        source_round=config.SOURCE_ROUND,
        target_round=target_round,
        peel_rounds=config.SOURCE_ROUND - target_round,
        key_id=f'k{key:02d}',
        key_archive_id=config.KEY_ARCHIVE_ID,
        encoding_sha256=canonical_sha(config.ENCODING),
        key_sha256=digest(key_sha256),
        training_source_sha256=digest(source_sha256),
    )


def literal(value: Mapping[str, object]) -> str:
    return f'{config.METHOD}/checkpoint-v1/{canonical_sha(dict(value))}'


def key_digest(audit: Mapping[str, object], slot: str) -> str:
    """Return the public digest of this slot's key, rejecting any non-80B archive.

    Only the original ``routed64-v1`` archive is accepted: an extra 64-byte
    archive, a wrong byte count or a wrong archive SHA-256 fails closed.
    """
    _, _, key = config.CELLS[slot]
    ids = cast(Mapping[str, object], audit['key_archive_ids'])
    archives = cast(Mapping[str, Mapping[str, object]], audit['key_archives'])
    keys = cast(Mapping[str, Mapping[str, object]], audit['key_sha256'])
    if dict(ids) != {config.CIPHER: config.KEY_ARCHIVE_ID}:
        raise ValueError('wrong key archive identity')
    if set(archives) != {config.KEY_ARCHIVE_ID}:
        raise ValueError('unexpected key archive set')
    archive = archives[config.KEY_ARCHIVE_ID]
    if set(archive) != {'sha256', 'bytes'}:
        raise ValueError('wrong key archive format')
    if (type(archive['bytes']) is not int or archive['bytes'] != config.KEY_ARCHIVE_BYTES
            or archive['sha256'] != config.KEY_ARCHIVE_SHA256):
        raise ValueError('wrong key archive format')
    return digest(keys[config.CIPHER][f'k{key:02d}'])
