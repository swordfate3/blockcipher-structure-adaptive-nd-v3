"""Public model construction and key/source-bound model-only CPU restoration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from hashlib import sha256
from os import environ

import torch
from torch import nn

from ..cube_compare import checkpoint
from ..routed64_frontier.runtime import RoutedEngine
from ..simeck_r3_filtered_arm import config as hardware
from . import config, identity, model


def device() -> dict[str, object]:
    """Admit exactly the pinned physical GPU0; never fall back to another card."""
    if (environ.get('CUDA_VISIBLE_DEVICES') != hardware.GPU_UUID
            or environ.get('CUBLAS_WORKSPACE_CONFIG') != hardware.CUBLAS_WORKSPACE_CONFIG):
        raise ValueError('unexpected CUDA environment')
    visible = torch.cuda.device_count()
    if type(visible) is not int or visible != 1:
        raise ValueError('unexpected CUDA device count')
    props = torch.cuda.get_device_properties(hardware.GPU_DEVICE)
    if (str(props.uuid).lower().removeprefix('gpu-') != hardware.GPU_UUID.lower()[4:]
            or not isinstance(props.name, str) or props.name != config.GPU_NAME
            or type(props.total_memory) is not int or props.total_memory <= 0):
        raise ValueError('unexpected GPU identity')
    free, _ = torch.cuda.mem_get_info(hardware.GPU_DEVICE)
    if type(free) is not int or free < config.GPU_FREE_BYTES:
        raise ValueError('insufficient CUDA memory')
    return dict(logical_device=hardware.GPU_DEVICE,
                physical_gpu_index=hardware.GPU_PHYSICAL_INDEX,
                uuid=hardware.GPU_UUID, name=props.name, total_bytes=props.total_memory,
                visible_count=visible, free_bytes=free)


def make_engine_factory(
    device_: torch.device, public_audit: Mapping[str, object], *, source_sha256: str
) -> Callable[[str, dict[str, object]], RoutedEngine]:
    identity.digest(source_sha256)

    def make(slot: str, arm: dict[str, object]) -> RoutedEngine:
        # Read this reference only now: panels are constructed after this factory.
        key_sha = identity.key_digest(public_audit, slot)
        desc = identity.descriptor(slot, key_sha256=key_sha, source_sha256=source_sha256)
        network = model.build(config.INIT_SEED)
        parameters = sum(p.numel() for p in network.parameters() if p.requires_grad)
        if parameters != config.PARAMETERS:
            raise ValueError('unexpected inverse PRESENT parameter count')
        name = identity.literal(desc)
        arm.update(parameters=parameters, checkpoint_identity=name, descriptor=desc,
                   encoding_sha=desc['encoding_sha256'])
        return RoutedEngine(
            network,
            device_,
            identity=name,
            width=config.WIDTH,
            optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
            clip=None,
            checkpoint_bytes=config.CHECKPOINT_BYTES,
        )

    return make


def load_predictor(
    raw: bytes, device_: torch.device, *, slot: str, key_sha256: str, source_sha256: str,
    expected_checkpoint_sha256: str,
) -> nn.Module:
    """Stage P1 frozen restoration; no optimizer or training engine is constructed.

    Caller supplies a source SHA verified against a trusted exact checkout and the
    frozen stage P1 checkpoint file SHA-256. All digest and checkpoint validation
    precedes tensor mutation; a failed load never exposes a partially loaded model.
    """
    expected = identity.digest(expected_checkpoint_sha256)
    if type(raw) is not bytes or sha256(raw).hexdigest() != expected:
        raise ValueError('unexpected checkpoint SHA-256')
    desc = identity.descriptor(slot, key_sha256=key_sha256, source_sha256=source_sha256)
    network = model.build(config.INIT_SEED).cpu()
    checkpoint.restore(
        network, raw, identity=identity.literal(desc), max_bytes=config.CHECKPOINT_BYTES
    )
    network.requires_grad_(False).eval()
    network.to(device=device_, dtype=torch.float32)
    if device_.type == 'cuda':
        torch.cuda.synchronize(device_)
    return network
