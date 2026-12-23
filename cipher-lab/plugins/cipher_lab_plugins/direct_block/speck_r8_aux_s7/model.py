"""WordResNet(2) with a training-only 128-bit S_7 auxiliary head; CPU FP32 construction."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet, word_channels

from . import config

_HIDDEN = 1024


class AuxStateWordResNet(nn.Module):
    """WordResNet(2) classifier plus a strictly training-only ``Linear(1024, 128)`` head.

    The auxiliary head reads the same flattened residual features as the classification
    head and never feeds into ``cls_logits``: dropping it leaves the exact 85,025-parameter
    ``WordResNet(2)`` inference graph with bit-for-bit identical logits.
    """

    def __init__(self) -> None:
        super().__init__()
        self.classifier = WordResNet(block_words=2)
        self.aux_head = nn.Linear(_HIDDEN, config.AUX_BITS, bias=True)

    def forward_with_aux(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(cls_logits [N, 1], aux_logits [N, 128])`` from one forward pass."""
        if (inputs.dtype != torch.float32 or inputs.ndim != 2
                or inputs.shape[1] != config.INPUT_BITS):
            raise ValueError('AuxStateWordResNet expects FP32 inputs shaped [N, 128]')
        batch = inputs.shape[0]
        if batch < 1:
            raise ValueError('AuxStateWordResNet expects a nonempty batch')
        bits = inputs.reshape(batch, 1, 2, 64)
        hidden = self.classifier.residual(
            self.classifier.stem(word_channels(bits, block_words=2)))
        flat = hidden.transpose(1, 2).reshape(batch, _HIDDEN)
        cls_logits: Tensor = self.classifier.head(flat)
        aux_logits: Tensor = self.aux_head(flat)
        return cls_logits, aux_logits

    def forward(self, inputs: Tensor) -> Tensor:
        return self.forward_with_aux(inputs)[0]

    def export_classifier_only(self) -> WordResNet:
        """Return a standalone 85,025-parameter ``WordResNet(2)`` copy of ``classifier``."""
        param = next(self.classifier.parameters())
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            network = WordResNet(block_words=2)
        network = network.to(device=param.device, dtype=param.dtype)
        network.load_state_dict(self.classifier.state_dict(), strict=True)
        network.train(self.classifier.training)
        return network


def build(seed: int = config.INIT_SEED) -> AuxStateWordResNet:
    """Construct a fresh, natively initialized FP32 model without advancing the caller's RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError('invalid public initialization seed')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        network = AuxStateWordResNet()
    classifier = sum(p.numel() for p in network.classifier.parameters())
    aux_head = sum(p.numel() for p in network.aux_head.parameters())
    total = sum(p.numel() for p in network.parameters())
    trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
    if (classifier != config.CLASSIFIER_PARAMETERS or aux_head != config.AUX_HEAD_PARAMETERS
            or total != config.PARAMETERS or trainable != config.PARAMETERS):
        raise ValueError('unexpected AuxStateWordResNet parameter count')
    return network
