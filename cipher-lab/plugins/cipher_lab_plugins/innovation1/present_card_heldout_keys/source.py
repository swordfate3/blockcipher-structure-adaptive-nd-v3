"""Bind the heldout owners and their inherited per-pair source closure."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, _source

from ..present_card_per_pair_key.source import source_identity as paired
from ..source import no_reparse

_OWNED = ('__init__', 'cli', 'config', 'data', 'report', 'runtime', 'score', 'source', 'training')


def source_identity() -> dict[str, str]:
    here = Path(__file__).absolute().parent
    root = here.parents[1]
    out = paired()
    try:
        for module in _OWNED:
            path = here / f'{module}.py'
            name = path.relative_to(root).as_posix()
            out[f'{root.name}/{name}'] = sha256(no_reparse(path).read_bytes()).hexdigest()
        _source(out)
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(out.items()))
