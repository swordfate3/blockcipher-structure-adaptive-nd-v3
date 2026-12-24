"""36-feature typed relation messages on the existing WordResNet backbone."""
from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet, word_channels
from cipher_lab.models.public_relations_resnet import (
    _gather_relation_bits,
    _mean_relation_messages,
    _relation_backbone_output,
)
from cipher_lab.representations.public_relations_v2 import (
    OPCODES,
    CompiledRelationsV2,
    relation_identity,
    validate_relations,
)

FIXED_RELATION_BUFFERS = frozenset({
    'relation_targets', 'relation_ports', 'relation_masks', 'relation_opcodes',
    'relation_payloads', 'relation_counts',
})
FEATURE_ORDER = ('target_C0', 'target_C1',
                 *(f'port{p}_C{c}' for p in range(4) for c in range(2)),
                 *(f'mask{p}' for p in range(4)), *OPCODES,
                 *(f'op_payload{i}' for i in range(16)))


class RelationResNetV2(nn.Module):
    """FP32 [N,1,2,64] to raw logits [N,1] with 86,401 trainable parameters."""

    relation_targets: Tensor
    relation_ports: Tensor
    relation_masks: Tensor
    relation_opcodes: Tensor
    relation_payloads: Tensor
    relation_counts: Tensor

    def __init__(self, relations: CompiledRelationsV2) -> None:
        validate_relations(relations)
        super().__init__()
        self.relations = relations
        # Construct the backbone first to pair its initial state with the raw arm.
        self.backbone = WordResNet(block_words=2)
        self.messages = nn.Sequential(nn.Linear(36, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU())
        self.projection = nn.Linear(16, 32, bias=False)
        nn.init.zeros_(self.projection.weight)

        targets, ports, masks, opcodes, payloads, counts = [], [], [], [], [], [0.] * 64
        for opcode, target, row, mask, payload in relations.records:
            targets.append(target)
            ports.append(row)
            masks.append(mask)
            opcodes.append([int(opcode == i) for i in range(len(OPCODES))])
            payloads.append(payload)
            counts[target] += 1.
        count = len(targets)
        self.register_buffer('relation_targets', torch.tensor(targets, dtype=torch.long))
        self.register_buffer('relation_ports', torch.tensor(ports, dtype=torch.long)
                             .reshape(count, 4))
        self.register_buffer('relation_masks', torch.tensor(masks, dtype=torch.float32)
                             .reshape(count, 4))
        self.register_buffer('relation_opcodes', torch.tensor(opcodes, dtype=torch.float32)
                             .reshape(count, len(OPCODES)))
        self.register_buffer('relation_payloads', torch.tensor(payloads, dtype=torch.float32)
                             .reshape(count, 16))
        self.register_buffer('relation_counts', torch.tensor(counts, dtype=torch.float32))

    def metadata(self) -> dict[str, object]:
        return dict(schema='public-relations-resnet-v2',
                    relations=relation_identity(self.relations),
                    input_shape=['N', 1, 2, 64], output_shape=['N', 1],
                    feature_order=list(FEATURE_ORDER), extra_parameters=1376,
                    parameters=86_401, backbone_parameters=85_025,
                    fixed_buffers=sorted(FIXED_RELATION_BUFFERS),
                    aggregation='target_mean_then_two_half_mean', injection='after_stem')

    def _relation_features(self, words: Tensor) -> Tensor:
        target, sources = _gather_relation_bits(
            words, self.relation_targets, self.relation_ports, self.relation_masks, 4)
        batch = words.shape[0]
        return torch.cat((target, sources.flatten(2),
                          self.relation_masks[None].expand(batch, -1, -1),
                          self.relation_opcodes[None].expand(batch, -1, -1),
                          self.relation_payloads[None].expand(batch, -1, -1)), dim=2)

    def _relation_hidden(self, words: Tensor) -> Tensor:
        messages = cast(Tensor, self.messages(self._relation_features(words)))
        return _mean_relation_messages(messages, self.relation_targets, self.relation_counts,
                                       words.shape[0])

    def forward(self, bits: Tensor) -> Tensor:
        words = word_channels(bits, block_words=2)
        stem = self.backbone.stem(words)
        relations = self._relation_hidden(words).transpose(1, 2)
        return _relation_backbone_output(self.backbone, stem, self.projection(relations),
                                         bits.shape[0])
