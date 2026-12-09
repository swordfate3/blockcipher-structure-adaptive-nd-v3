"""Parametric relation messages composed with an unchanged WordResNet backbone.

Only raw pair bits and immutable public coordinates enter this module. The
12->16->16 shared MLP and zero 16->32 projection add exactly 992 parameters.
Fixed relation buffers are checkpoint identity, unlike mutable backbone BN.
"""
from __future__ import annotations

from typing import Any, cast

import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet, word_channels
from cipher_lab.representations.public_relations import (
    OPCODES,
    CompiledRelations,
    relation_identity,
    validate_relations,
)

FIXED_RELATION_BUFFERS = frozenset({
    'relation_targets', 'relation_ports', 'relation_masks', 'relation_opcodes',
    'relation_counts',
})
FEATURE_ORDER = ('target_C0', 'target_C1', 'port0_C0', 'port0_C1', 'port1_C0', 'port1_C1',
                 'mask0', 'mask1', *OPCODES)


class RelationResNet(nn.Module):
    """FP32 [N,1,2,64] -> raw logits [N,1]; 86,017 trainable parameters.

    Construct the original backbone first, with no preceding RNG draw, so a
    common constructor seed pairs all its parameters and 24 BN buffers with raw.
    No extra RNG is used for miswiring: it is already compiled into the ports.
    """

    relation_targets: Tensor
    relation_ports: Tensor
    relation_masks: Tensor
    relation_opcodes: Tensor
    relation_counts: Tensor

    def __init__(self, relations: CompiledRelations) -> None:
        validate_relations(relations)
        if relations.word_bits != 32 or relations.state_words != 2:
            raise ValueError('RelationResNet requires two 32-bit state words')
        super().__init__()
        self.relations = relations
        self.backbone = WordResNet(block_words=2)
        self.messages = nn.Sequential(nn.Linear(12, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU())
        self.projection = nn.Linear(16, 32, bias=False)
        nn.init.zeros_(self.projection.weight)
        count = len(relations.targets)
        self.register_buffer('relation_targets', torch.tensor(relations.targets, dtype=torch.long))
        self.register_buffer('relation_ports', torch.tensor(relations.ports, dtype=torch.long)
                             .reshape(count, 2))
        self.register_buffer('relation_masks', torch.tensor(relations.masks, dtype=torch.float32)
                             .reshape(count, 2))
        self.register_buffer('relation_opcodes', torch.tensor(
            [[int(opcode == k) for k in range(4)] for opcode in relations.opcodes],
            dtype=torch.float32).reshape(count, 4))
        counts = [0.] * 64
        for target in relations.targets:
            counts[target] += 1.
        self.register_buffer('relation_counts', torch.tensor(counts, dtype=torch.float32))

    def metadata(self) -> dict[str, Any]:
        """Pure stdlib identity, not a state/file read or tensor-to-host operation."""
        return dict(schema='public-relations-resnet-v1',
                    relations=relation_identity(self.relations),
                    input_shape=['N', 1, 2, 64], output_shape=['N', 1],
                    feature_order=list(FEATURE_ORDER), extra_parameters=992,
                    parameters=86_017, backbone_parameters=85_025,
                    fixed_buffers=sorted(FIXED_RELATION_BUFFERS),
                    aggregation='target_mean_then_two_word_mean', injection='after_stem')

    def _relation_features(self, words: Tensor) -> Tensor:
        """[N,4,32] C0L/C0R/C1L/C1R -> [N,E,12], with explicit zero padding."""
        pair = words.reshape(words.shape[0], 2, 64)
        padded = torch.cat((pair, pair.new_zeros((pair.shape[0], 2, 1))), dim=2)
        target = padded.index_select(2, self.relation_targets).transpose(1, 2)
        # [N,pair,E,port] -> [N,E,port,pair], then C0/C1 for port0 before port1.
        sources = padded.index_select(2, self.relation_ports.reshape(-1))
        sources = sources.reshape(pair.shape[0], 2, -1, 2).permute(0, 2, 3, 1)
        sources = sources * self.relation_masks[None, :, :, None]
        return torch.cat((target, sources.flatten(2),
                          self.relation_masks[None].expand(pair.shape[0], -1, -1),
                          self.relation_opcodes[None].expand(pair.shape[0], -1, -1)), dim=2)

    def _relation_hidden(self, words: Tensor) -> Tensor:
        """Target mean (uncovered targets zero), then word mean: [N,16,32]."""
        messages = cast(Tensor, self.messages(self._relation_features(words)))
        totals = messages.new_zeros((words.shape[0], 64, 16))
        totals.index_add_(1, self.relation_targets, messages)
        means = totals / self.relation_counts.clamp_min(1)[None, :, None]
        return means.reshape(words.shape[0], 2, 32, 16).mean(dim=1).transpose(1, 2)

    def forward(self, bits: Tensor) -> Tensor:
        words = word_channels(bits, block_words=2)
        stem = self.backbone.stem(words)
        relations = self._relation_hidden(words).transpose(1, 2)
        hidden = self.backbone.residual(stem + self.projection(relations).transpose(1, 2))
        flat = hidden.transpose(1, 2).reshape(bits.shape[0], 1024)
        return cast(Tensor, self.backbone.head(flat))
