"""Finite public assembly for the three Local Structural SPN arms."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from typing import Any, cast

import torch
from cipher_lab_plugins.innovation1.checkpoint import canonical
from cipher_lab_plugins.innovation1.four_single.interleave_config import PRESENT_BUFFER
from cipher_lab_plugins.innovation1.four_single.interleave_runtime import StructureCardM
from cipher_lab_plugins.innovation1.four_single.models import FIXED_BUFFERS
from cipher_lab_plugins.innovation1.models import construct
from cipher_lab_plugins.innovation1.single_train.config import ARCHITECTURE
from torch import Tensor, nn

from cipher_lab.models.local_structural import FIXED_STRUCTURAL_BUFFERS, LocalStructural
from cipher_lab.representations.structural_layout import (
    StructuralLayout,
    layout_identity,
    present_layout,
    skinny_layout,
)
from cipher_lab.representations.tasks import public_features
from cipher_lab.training.steps import initialized_network

from .config import LOCAL_STRUCTURAL_MODES, PRESENT_TASK, SKINNY_TASK, Task

LEGACY_FIXED_BUFFERS = FIXED_BUFFERS | {PRESENT_BUFFER}


def public_layout(mode: str, task: Task) -> StructuralLayout:
    if mode not in LOCAL_STRUCTURAL_MODES:
        raise ValueError('INVALID_STRUCTURAL_ARM')
    if task == PRESENT_TASK:
        return present_layout(miswired=mode == 'miswired')
    if task == SKINNY_TASK:
        return skinny_layout(task.rounds, miswired=mode == 'miswired')
    raise ValueError('INVALID_STRUCTURAL_TASK')


def fixed_names(mode: str) -> frozenset[str]:
    if mode not in LOCAL_STRUCTURAL_MODES:
        raise ValueError('INVALID_STRUCTURAL_ARM')
    return LEGACY_FIXED_BUFFERS if mode == 'legacy' else FIXED_STRUCTURAL_BUFFERS


def _parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def assemble(mode: str, task: Task) -> tuple[nn.Module, Callable[[Tensor], Tensor], dict[str, Any]]:
    """Construct inside the caller's scoped CPU initialization context."""
    layout = public_layout(mode, task)
    legacy = mode == 'legacy'
    model: nn.Module
    graph: dict[str, Any] = dict(
        architecture='structure-card-M-four-single-v1' if legacy else 'local-structural-spn-v1',
        task=dict(cipher=task.cipher, variant=task.variant, rounds=task.rounds,
                  difference=task.difference, word_bits=task.word_bits),
        mode=mode, pair_count=1, router=legacy,
        input_view='identity' if task == PRESENT_TASK else 'skinny-public-backstep-once',
        layout=layout_identity(layout),
        activation_checkpoint=None if legacy else dict(branch='structure', training_only=True,
            use_reentrant=False, preserve_rng_state=False),
    )
    forward: Callable[[Tensor], Tensor]
    if legacy:
        model = StructureCardM(construct(ARCHITECTURE, 'M-best'))
        card = public_features(task.cipher)
        public: Tensor | None = None

        def bound(bits: Tensor) -> Tensor:
            nonlocal public
            if public is None or public.device != bits.device or public.dtype != bits.dtype:
                public = bits.new_tensor(card)
            return cast(Tensor, model(bits, public, rounds=task.rounds))

        forward = bound
        graph.update(public13=card, computation_slots=4, layout_role='selected public geometry')
    else:
        model = LocalStructural(layout)
        forward = cast(Callable[[Tensor], Tensor], model)
        graph.update(anchors=64, channels=96, kernels=(3, 5, 7, 9, 11),
                     table_slots=9, bottleneck=32, head=(6144, 64, 1))
    parameters = _parameter_count(model)
    if parameters != (1087509 if legacy else 1103841):
        raise ValueError('STRUCTURAL_PARAMETER_COUNT')
    names = fixed_names(mode)
    buffers = dict(model.named_buffers())
    state = model.state_dict()
    if buffers.keys() != names or not names <= state.keys():
        raise ValueError('STRUCTURAL_BUFFER_SCHEMA')
    graph.update(parameter_count=parameters,
                 fixed_buffers={name: dict(shape=list(v.shape), dtype=str(v.dtype))
                                for name, v in buffers.items()},
                 mutable_state={name: dict(shape=list(v.shape), dtype=str(v.dtype))
                                for name, v in state.items() if name not in names})
    if legacy:
        graph['legacy_table_sha256'] = {
            name: sha256(value.detach().cpu().numpy().astype('<i8').tobytes()).hexdigest()
            for name, value in buffers.items()}
    graph['sha256'] = sha256(canonical(graph).encode()).hexdigest()
    return model, forward, graph


def initialize_arm(mode: str, task: Task, seed: int
                   ) -> tuple[nn.Module, Callable[[Tensor], Tensor], dict[str, Any]]:
    assembled: list[tuple[nn.Module, Callable[[Tensor], Tensor], dict[str, Any]]] = []

    def factory() -> nn.Module:
        assembled.append(assemble(mode, task))
        return assembled[0][0]

    with torch.device('cpu'):
        initialized_network(factory, seed)
    return assembled[0]
