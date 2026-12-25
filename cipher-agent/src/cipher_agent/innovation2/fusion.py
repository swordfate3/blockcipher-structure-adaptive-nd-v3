"""Soft-gated end-to-end fusion of inverse peeler and pair classifier."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from cipher_agent.innovation1.encoder import encode_bits
from cipher_agent.schemas.representation import RepresentationSpec


class GeneralizedPeelPairNet(nn.Module):
    """Peel each ciphertext half independently and classify the soft-gated pair.

    The two halves of every input pair are stacked into a single batch of size
    ``2 * N`` before entering the peeler, guaranteeing strict zero cross-half
    information leakage. Peeled logits pass through a differentiable
    ``torch.sigmoid`` soft gate (never a hard threshold) before representation
    encoding and classification.
    """

    def __init__(
        self,
        peeler: nn.Module,
        classifier: nn.Module,
        rep: RepresentationSpec,
        block_bits: int,
    ) -> None:
        super().__init__()
        if block_bits < 1:
            raise ValueError("block_bits must be positive")
        if rep.block_bits != block_bits:
            raise ValueError("representation block_bits mismatch")
        self.peeler = peeler
        self.classifier = classifier
        self.rep = rep
        self.block_bits = block_bits

    def _normalize_inputs(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor):
            raise TypeError("inputs must be a torch.Tensor")
        if inputs.dtype != torch.float32:
            raise ValueError("inputs must be FP32")
        if inputs.ndim == 4:
            if (
                inputs.shape[1] != 1
                or inputs.shape[2] != 2
                or inputs.shape[3] != self.block_bits
            ):
                raise ValueError(
                    "expected inputs [N, 1, 2, block_bits] or [N, 2 * block_bits]"
                )
            flat = inputs.reshape(inputs.shape[0], 2 * self.block_bits)
        elif inputs.ndim == 2:
            if inputs.shape[1] != 2 * self.block_bits:
                raise ValueError(
                    "expected inputs [N, 1, 2, block_bits] or [N, 2 * block_bits]"
                )
            flat = inputs
        else:
            raise ValueError(
                "expected inputs [N, 1, 2, block_bits] or [N, 2 * block_bits]"
            )
        if flat.shape[0] < 1:
            raise ValueError("inputs batch dimension must be positive")
        return flat

    def forward_with_peel(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        flat = self._normalize_inputs(inputs)
        batch = flat.shape[0]
        left = flat[:, : self.block_bits]
        right = flat[:, self.block_bits :]
        combined = torch.cat((left, right), dim=0)
        peeled = self.peeler(combined)
        if peeled.shape != (2 * batch, self.block_bits):
            raise ValueError("peeler produced an unexpected output shape")
        peel_logits = torch.stack((peeled[:batch], peeled[batch:]), dim=1)
        soft_state = torch.sigmoid(peel_logits).unsqueeze(1)
        encoded = encode_bits(soft_state, self.rep)
        cls_logits = self.classifier(encoded)
        if not isinstance(cls_logits, Tensor) or cls_logits.shape != (batch, 1):
            raise ValueError("classifier produced an unexpected output shape")
        return cls_logits, peel_logits

    def forward(self, inputs: Tensor) -> Tensor:
        cls_logits, _ = self.forward_with_peel(inputs)
        return cls_logits


def build_differential_optimizer(
    net: GeneralizedPeelPairNet,
    *,
    base_lr: float = 1e-3,
    peeler_lr_ratio: float = 0.2,
    weight_decay: float = 1e-5,
) -> torch.optim.Optimizer:
    """Build an Adam optimizer with 1:5 peeler/classifier differential LR."""

    if base_lr <= 0.0:
        raise ValueError("base_lr must be positive")
    if peeler_lr_ratio <= 0.0:
        raise ValueError("peeler_lr_ratio must be positive")
    if weight_decay < 0.0:
        raise ValueError("weight_decay must be non-negative")
    peeler_params = [p for p in net.peeler.parameters() if p.requires_grad]
    classifier_params = [p for p in net.classifier.parameters() if p.requires_grad]
    if not peeler_params:
        raise ValueError("peeler has no trainable parameters")
    if not classifier_params:
        raise ValueError("classifier has no trainable parameters")
    groups = [
        {"params": peeler_params, "lr": base_lr * peeler_lr_ratio},
        {"params": classifier_params, "lr": base_lr},
    ]
    return torch.optim.Adam(groups, lr=base_lr, weight_decay=weight_decay)
