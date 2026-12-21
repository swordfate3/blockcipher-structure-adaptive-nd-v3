"""Bound the physical GPU and construct a fresh FP32 pair classifier per slot."""
from __future__ import annotations

import os
from functools import partial

import torch

from cipher_lab.models.dedicated.speck_resnet import WordResNet

from ..fit import Engine
from ..present_r3_key_control.runtime import configure as configure
from ..simeck_r3_filtered_arm import config as hardware
from ..simeck_r3_filtered_arm.runtime import _FilteredEngine
from . import config


def device() -> dict[str, object]:
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != hardware.GPU_UUID
            or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != hardware.CUBLAS_WORKSPACE_CONFIG):
        raise ValueError('unexpected CUDA environment')
    visible = torch.cuda.device_count()
    if type(visible) is not int or visible != 1:
        raise ValueError('unexpected CUDA device count')
    props = torch.cuda.get_device_properties(hardware.GPU_DEVICE)
    if (str(props.uuid).lower().removeprefix('gpu-') != hardware.GPU_UUID.lower()[4:]
            or not isinstance(props.name, str) or not props.name
            or type(props.total_memory) is not int or props.total_memory <= 0):
        raise ValueError('unexpected GPU identity')
    free, _ = torch.cuda.mem_get_info(hardware.GPU_DEVICE)
    if type(free) is not int or free < hardware.GPU_FREE_BYTES:
        raise ValueError('insufficient CUDA memory')
    return dict(logical_device=hardware.GPU_DEVICE, physical_gpu_index=hardware.GPU_PHYSICAL_INDEX,
                uuid=hardware.GPU_UUID, name=props.name, total_bytes=props.total_memory,
                visible_count=visible, free_bytes=free)


def make_engine(device_: torch.device, slot: str, arm: dict[str, object]) -> Engine:
    if slot not in config.CELLS or torch.get_default_dtype() != torch.float32:
        raise ValueError('invalid classifier runtime')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(config.INIT_SEED)
        model = WordResNet(block_words=2)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameters != config.PARAMETERS or sum(p.numel() for p in model.parameters()) != parameters:
        raise ValueError('unexpected classifier parameter count')
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    engine = _FilteredEngine(
        model, device_, identity=identity, width=config.INPUT_BITS, clip=None,
        optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
        checkpoint_bytes=config.CHECKPOINT_BYTES,
    )
    engine.expected_steps = config.work_caps()['optimizer_updates'] // len(config.SLOTS)
    arm.update(checkpoint_identity=identity, parameters=parameters, input_bits=config.INPUT_BITS)
    return engine
