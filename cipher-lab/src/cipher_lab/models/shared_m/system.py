"""Shared single-view model; public rounds affect representation, not routing."""
from __future__ import annotations

import copy
from typing import cast

import torch
from torch import Tensor, nn

from cipher_lab.models.shared_m.components import GeometryStem, Residual, SharedReadout
from cipher_lab.models.shared_m.router import PublicRouter, Route
from cipher_lab.models.shared_m.spec import STEM_NAMES, SharedMSpec
from cipher_lab.representations.card_m import NamedTables
from cipher_lab.representations.input import InputRepresentation, RepresentedInput, validate_bits


class SharedM(nn.Module):
    def __init__(self, spec: SharedMSpec, *, block_bits: int = 64, pair_count: int = 4,
                 input_view: str = 'legacy', tables: NamedTables | None = None) -> None:
        """Optional public geometry; defaults retain the legacy checkpoint schema.

        ``tables`` is the immutable named tuple from ``card_layout(...).tables``;
        each table is copied once into its stem's fixed integer buffer.
        """
        super().__init__()
        if not isinstance(spec, SharedMSpec):
            raise ValueError("spec must be a Task1 SharedMSpec")
        self.spec = spec
        self.block_bits = block_bits
        self.pair_count = pair_count
        self.input_view = input_view
        self.representation = InputRepresentation(
            block_bits=block_bits, pair_count=pair_count, input_view=input_view)
        by_name = dict(tables) if tables is not None else None
        if by_name is not None and (tuple(by_name) != STEM_NAMES or len(tables or ()) != 3):
            raise ValueError('expected local/word/nibble tables in canonical order')
        self.stems = nn.ModuleDict({name: GeometryStem(
            name, spec, block_bits=block_bits, pair_count=pair_count,
            table=by_name[name] if by_name is not None else None) for name in STEM_NAMES})
        initial = copy.deepcopy(cast(GeometryStem, self.stems["local"]).network.state_dict())
        for name in STEM_NAMES[1:]:
            cast(GeometryStem, self.stems[name]).network.load_state_dict(initial)
        self.router = PublicRouter(spec.router_hidden)
        self.suffix = nn.Sequential(
            *[Residual(k, spec.channels, spec.norm_groups) for k in spec.suffix_kernels])
        self.readout = SharedReadout(spec, block_bits=block_bits, pair_count=pair_count)

    def forward(self, bits: Tensor, public: Tensor, *, rounds: int) -> Tensor:
        validate_bits(bits, block_bits=self.block_bits, pair_count=self.pair_count)
        weight = cast(nn.Conv1d, cast(GeometryStem, self.stems["local"]).network[0]).weight
        if bits.device != weight.device:
            raise ValueError("bits and model must be on the same device")
        represented = cast(RepresentedInput, self.representation(bits, public, rounds=rounds))
        route = cast(Route, self.router(public))
        features = [cast(Tensor, self.stems[STEM_NAMES[index]](
            represented.canonical.to(weight.dtype), represented.channel.to(weight.dtype)))
            for index in route.indices.tolist()]
        mixed = route.weights[0] * features[0] + route.weights[1] * features[1]
        hidden = cast(Tensor, self.suffix(mixed.reshape(-1, self.spec.channels, self.block_bits)))
        logits = cast(Tensor, self.readout(hidden.reshape(
            -1, self.pair_count, self.spec.channels, self.block_bits)))
        if logits.shape != (bits.shape[0], 1) or not bool(torch.isfinite(logits).all()):
            raise ValueError("model produced nonfinite or invalid logits")
        return logits
