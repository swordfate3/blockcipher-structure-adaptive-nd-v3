"""Public model construction and key/source-bound model-only CPU restoration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial

import torch
from torch import nn

from ..cube_compare import checkpoint
from ..routed64_frontier.runtime import RoutedEngine
from . import config, identity, model


def make_engine_factory(
    device: torch.device, public_audit: Mapping[str, object], *, source_sha256: str
) -> Callable[[str, dict[str, object]], RoutedEngine]:
    identity.digest(source_sha256)

    def make(slot: str, arm: dict[str, object]) -> RoutedEngine:
        # Read this reference only now: panels are constructed after this factory.
        key_sha = identity.key_digest(public_audit, slot)
        desc = identity.descriptor(slot, key_sha256=key_sha, source_sha256=source_sha256)
        cipher, rounds, _ = config.CELLS[slot]
        network = model.build(cipher, rounds, config.INIT_SEED)
        parameters = sum(p.numel() for p in network.parameters() if p.requires_grad)
        if parameters != config.PARAMETERS[cipher, rounds]:
            raise ValueError("unexpected completion parameter count")
        name = identity.literal(desc)
        arm.update(
            parameters=parameters,
            checkpoint_identity=name,
            descriptor=desc,
            wiring_sha=desc["wiring_sha256"],
        )
        return RoutedEngine(
            network,
            device,
            identity=name,
            width=config.WIDTH,
            optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
            clip=None,
            checkpoint_bytes=config.CHECKPOINT_BYTES,
        )

    return make


def load_predictor(
    raw: bytes, device: torch.device, *, slot: str, key_sha256: str, source_sha256: str
) -> nn.Module:
    """Caller supplies source SHA verified against a trusted exact checkout.

    No optimizer or training engine is constructed. All checkpoint validation
    precedes tensor mutation; a failed load never exposes a partially loaded model.
    """
    desc = identity.descriptor(slot, key_sha256=key_sha256, source_sha256=source_sha256)
    cipher, rounds, _ = config.CELLS[slot]
    network = model.build(cipher, rounds, config.INIT_SEED).cpu()
    checkpoint.restore(
        network, raw, identity=identity.literal(desc), max_bytes=config.CHECKPOINT_BYTES
    )
    network.requires_grad_(False).eval()
    network.to(device=device, dtype=torch.float32)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return network
