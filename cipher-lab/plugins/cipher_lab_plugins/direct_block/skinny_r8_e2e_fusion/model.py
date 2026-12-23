"""Fused R8→R7 peeler and pair classifier; CPU-only FP32 construction."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet

from ..skinny_r8_inv_pred.model import InverseSkinnyLSTM
from . import config

_HALF_BITS = 64


class EndToEndSkinnyFusion(nn.Module):
    """End-to-end differentiable C_8 pair → pair logit with an explicit sigmoidal peel gate.

    Each half of the pair is peeled strictly independently (no cross-half mixing), the
    soft ``S_7`` words are thresholded by a sigmoid (never a hard round, so gradients
    flow into the peeler), and both halves are classified jointly by ``WordResNet(2)``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.peeler = InverseSkinnyLSTM()
        self.classifier = WordResNet(block_words=2)

    def forward_with_peel(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(cls_logits [N, 1], peel_logits [N, 2, 64])`` from one forward pass."""
        if (inputs.dtype != torch.float32 or inputs.ndim != 2
                or inputs.shape[1] != config.INPUT_BITS):
            raise ValueError('EndToEndSkinnyFusion expects FP32 inputs shaped [N, 128]')
        batch = inputs.shape[0]
        if batch < 1:
            raise ValueError('EndToEndSkinnyFusion expects a nonempty batch')
        # Strictly independent per half: reshape to [2N, 64]; the LSTM never sees
        # the other half of a pair, and no label is ever an input.
        peel_logits = self.peeler(inputs.reshape(2 * batch, _HALF_BITS)).reshape(
            batch, 2, _HALF_BITS)
        soft_s7 = torch.sigmoid(peel_logits).unsqueeze(1)
        logits: Tensor = self.classifier(soft_s7)
        return logits, peel_logits

    def forward(self, inputs: Tensor) -> Tensor:
        return self.forward_with_peel(inputs)[0]


def build(seed: int = config.INIT_SEED) -> EndToEndSkinnyFusion:
    """Construct a fresh, natively initialized FP32 model without advancing the caller's RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError('invalid public initialization seed')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        network = EndToEndSkinnyFusion()
    peeler = sum(p.numel() for p in network.peeler.parameters())
    classifier = sum(p.numel() for p in network.classifier.parameters())
    total = sum(p.numel() for p in network.parameters())
    trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
    if (peeler != config.PEELER_PARAMETERS or classifier != config.CLASSIFIER_PARAMETERS
            or total != config.PARAMETERS or trainable != config.PARAMETERS):
        raise ValueError('unexpected EndToEndSkinnyFusion parameter count')
    return network
