"""Standard-library-only public checkpoint descriptors, never secret material."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from hashlib import sha256
from typing import cast

from . import config, geometry

VARIANTS = {
    "simon": "SIMON64/128",
    "skinny": "SKINNY-64/64",
    "speck": "SPECK64/128",
    "simeck": "SIMECK64/128",
    "cham": "CHAM64/128-original-80-round",
}
ARCHIVES = {
    c: "routed64-v1" if c in ("simon", "skinny", "speck") else "simeck-cham-v1"
    for c in config.CIPHERS
}


def digest(value: object) -> str:
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("invalid public SHA-256")
    return value


def canonical_sha(value: object) -> str:
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode()
    ).hexdigest()


def descriptor(slot: str, *, key_sha256: str, source_sha256: str) -> dict[str, object]:
    cipher, rounds, key = config.CELLS[slot]
    return dict(
        method=config.METHOD,
        model_identity_sha256=canonical_sha(geometry.MODEL_IDENTITY),
        slot=slot,
        cipher_variant=VARIANTS[cipher],
        rounds=rounds,
        key_id=f"k{key:02d}",
        key_archive_id=ARCHIVES[cipher],
        encoding_sha256=canonical_sha(geometry.ENCODING),
        wiring_sha256=geometry.wiring_sha(cipher),
        key_sha256=digest(key_sha256),
        training_source_sha256=digest(source_sha256),
    )


def literal(value: Mapping[str, object]) -> str:
    return f"{config.METHOD}/checkpoint-v1/{canonical_sha(dict(value))}"


def key_digest(audit: Mapping[str, object], slot: str) -> str:
    cipher, _, key = config.CELLS[slot]
    keys = cast(Mapping[str, Mapping[str, object]], audit["key_sha256"])
    ids = cast(Mapping[str, object], audit["key_archive_ids"])
    archives = cast(Mapping[str, Mapping[str, object]], audit["key_archives"])
    archive = ARCHIVES[cipher]
    if ids[cipher] != archive:
        raise ValueError("wrong key archive identity")
    digest(archives[archive]["sha256"])
    expected_bytes = 80 if archive == "routed64-v1" else 64
    if type(archives[archive]["bytes"]) is not int or archives[archive]["bytes"] != expected_bytes:
        raise ValueError("wrong key archive format")
    if archives["routed64-v1"]["sha256"] != config.KEY_ARCHIVE_SHA256:
        raise ValueError("wrong legacy archive")
    if digest(archives["simeck-cham-v1"]["sha256"]) == config.KEY_ARCHIVE_SHA256:
        raise ValueError("new64 archive cannot reuse old80 identity")
    return digest(keys[cipher][f"k{key:02d}"])
