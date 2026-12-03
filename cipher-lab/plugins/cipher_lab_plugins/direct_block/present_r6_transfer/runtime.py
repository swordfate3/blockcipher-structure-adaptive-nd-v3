"""Restore the pinned R5 warm prefix and bind the two R6 engines."""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from ..present_r45_transfer import runtime as shared
from . import config

if TYPE_CHECKING:
    from torch import Tensor
    from torch import device as Device

    from ..present_r45_transfer.runtime import _EngineFactory


def load_prefix() -> dict[str, Tensor]:
    """Admit the source by path and SHA-256 before strictly restoring its weights."""
    location = shared._checked_source_location(
        os.environ.get(config.WARM_SOURCE_ENV, ''), ref=config.WARM_SOURCE_REF, source='R5',
    )
    if os.name != 'nt':
        raise ValueError('the R5 checkpoint is only admitted on Windows')
    raw = shared._read_checked_source(
        Path(location), max_bytes=config.CHECKPOINT_BYTES,
        expected_sha256=config.WARM_SOURCE_SHA256, source='R5',
    )

    from ..cube_compare import checkpoint
    from ..present_r45_transfer.model import build

    old = build(5, 73)
    checkpoint.restore(old, raw, identity=config.WARM_SOURCE_IDENTITY,
                       max_bytes=config.CHECKPOINT_BYTES)
    namespaces = tuple(f'blocks.{index}.' for index in range(config.PREFIX_BLOCKS))
    return {name: value.detach().clone() for name, value in old.state_dict().items()
            if name.startswith(namespaces)}


def engine_factory(device: Device) -> _EngineFactory:
    from ..present_r45_transfer.model import build

    seed, prefix_blocks = config.INIT_SEED, config.PREFIX_BLOCKS
    return shared._engine_factory(
        device, arms=config.ARMS, method=config.METHOD, width=config.WIDTH,
        parameters_by_round=config.PARAMETERS, optimizer_options=config.optimizer_options(),
        checkpoint_bytes=config.CHECKPOINT_BYTES, warm_source_sha256=config.WARM_SOURCE_SHA256,
        build_model=lambda rounds, prefix: build(rounds, seed, prefix=prefix,
                                                 prefix_blocks=prefix_blocks),
    )
