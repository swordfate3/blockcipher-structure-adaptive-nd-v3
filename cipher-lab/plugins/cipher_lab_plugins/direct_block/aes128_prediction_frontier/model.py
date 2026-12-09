"""Fixed public byte graph for plaintext-to-block logit prediction."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

BLOCK_BITS = 128
_BYTES = 16
_BYTE_BITS = 8
_BYTE_FEATURES = 32
_COLUMNS = 4
_COLUMN_HIDDEN = 64
_COLUMN_BITS = 32


class ByteGraph(nn.Module):
    """Share byte and column MLPs, with trainable byte roles and a global residual."""

    shift_rows: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.byte_in = nn.Linear(_BYTE_BITS, _BYTE_FEATURES, device='cpu', dtype=torch.float32)
        self.position_bias = nn.Parameter(
            torch.empty(_BYTES, _BYTE_FEATURES, device='cpu', dtype=torch.float32)
        )
        nn.init.uniform_(self.position_bias, -.125, .125)
        self.byte_out = nn.Linear(_BYTE_FEATURES, _BYTE_FEATURES, device='cpu', dtype=torch.float32)
        self.column_in = nn.Linear(4 * _BYTE_FEATURES, _COLUMN_HIDDEN,
                                   device='cpu', dtype=torch.float32)
        self.column_logits = nn.Linear(_COLUMN_HIDDEN, _COLUMN_BITS,
                                       device='cpu', dtype=torch.float32)
        self.global_in = nn.Linear(_COLUMNS * _COLUMN_HIDDEN, BLOCK_BITS,
                                   device='cpu', dtype=torch.float32)
        self.global_logits = nn.Linear(BLOCK_BITS, BLOCK_BITS, device='cpu', dtype=torch.float32)
        # Column-major byte order. Each row of this gather is one shifted column.
        self.register_buffer('shift_rows', torch.tensor([
            0, 5, 10, 15,
            4, 9, 14, 3,
            8, 13, 2, 7,
            12, 1, 6, 11,
        ], dtype=torch.long, device='cpu'))

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != BLOCK_BITS or inputs.dtype != torch.float32:
            raise ValueError('expected FP32 [N,128] plaintext bits')
        bits = inputs.reshape(-1, _BYTES, _BYTE_BITS)
        byte_features = F.gelu(self.byte_in(bits) + self.position_bias)
        byte_features = F.gelu(self.byte_out(byte_features))
        shifted = byte_features.index_select(1, self.shift_rows)
        columns = shifted.reshape(-1, _COLUMNS, 4 * _BYTE_FEATURES)
        hidden: Tensor = F.gelu(self.column_in(columns))
        local: Tensor = self.column_logits(hidden).flatten(1)
        residual: Tensor = self.global_logits(F.gelu(self.global_in(hidden.flatten(1))))
        return local + residual
