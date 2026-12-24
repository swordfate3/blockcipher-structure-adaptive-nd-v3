"""Fixed 306,049-parameter ARX topology; each instance owns independent weights."""
from __future__ import annotations

from typing import ClassVar, cast

import torch
from torch import Tensor, nn

from cipher_lab.representations.arx import ArxWiring, validate_wiring


class ArxNet(nn.Module):
    """One ciphertext pair -> one raw logit, without router or secret inputs."""

    fixed_state_names: ClassVar[frozenset[str]] = frozenset({'valid', 'indices', 'edge_valid'})
    valid: Tensor
    indices: Tensor
    edge_valid: Tensor

    def __init__(self, wiring: ArxWiring) -> None:
        validate_wiring(wiring)
        super().__init__()
        self.register_buffer('valid', torch.tensor(wiring.valid, dtype=torch.bool).clone())
        self.register_buffer('indices', torch.tensor(wiring.indices, dtype=torch.long).clone())
        self.register_buffer('edge_valid',
                             torch.tensor(wiring.edge_valid, dtype=torch.bool).clone())
        self.stem = nn.Linear(3, 32, bias=True)
        self.stem_norm = nn.LayerNorm(32, eps=1e-5, elementwise_affine=True, bias=True)
        self.mixing = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(6):
            self.mixing.append(nn.Linear(224, 32, bias=True))
            self.norms.append(nn.LayerNorm(32, eps=1e-5, elementwise_affine=True, bias=True))
        self.head_hidden = nn.Linear(4096, 64, bias=True)
        self.head_output = nn.Linear(64, 1, bias=True)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if module.weight is not None:
                    nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _mask(self, hidden: Tensor) -> Tensor:
        return torch.where(self.valid.reshape(1, 128, 1), hidden, 0.0)

    def forward(self, bits: Tensor) -> Tensor:
        if (not isinstance(bits, Tensor) or bits.layout != torch.strided
                or bits.dtype != torch.float32 or bits.ndim != 4
                or bits.shape[0] < 1 or bits.shape[1:] != (2, 4, 32)):
            raise ValueError('expected dense FP32 [N,2,4,32], N > 0')
        if bits.device != self.valid.device or bits.dtype != self.stem.weight.dtype:
            raise ValueError('input and FP32 model must share dtype/device')
        # where, never NaN*0; padding is semantically absent even when contaminated.
        clean = torch.where(self.valid.reshape(1, 1, 4, 32), bits, 0.0)
        if not bool((torch.isfinite(clean) & ((clean == 0) | (clean == 1))).all()):
            raise ValueError('valid ciphertext bits must be finite and binary')
        c0, c1 = clean.unbind(1)
        triplet = torch.stack((c0, c1, (c0 != c1).to(bits.dtype)), dim=-1)
        hidden = triplet.reshape(bits.shape[0], 128, 3)
        hidden = self._mask(self.stem(hidden))
        hidden = self._mask(self.stem_norm(hidden))
        hidden = self._mask(torch.relu(hidden))
        for block in range(3):
            residual = self._mask(hidden)
            for offset in range(2):
                layer = 2 * block + offset
                # Zero invalid sources again before adding a fresh sentinel.
                sources = torch.cat((self._mask(hidden), hidden.new_zeros((bits.shape[0], 1, 32))),
                                    dim=1)
                gathered = sources[:, self.indices[layer], :]
                gathered = torch.where(self.edge_valid[layer][None, :, :, None], gathered, 0.0)
                message = gathered.reshape(bits.shape[0], 128, 224)
                hidden = self._mask(self.mixing[layer](message))
                hidden = self._mask(self.norms[layer](hidden))
                if offset == 0:
                    hidden = self._mask(torch.relu(hidden))
                else:
                    hidden = self._mask(hidden + residual)
                    hidden = self._mask(torch.relu(hidden))
        flat = self._mask(hidden).reshape(bits.shape[0], 4096)
        logits = cast(Tensor, self.head_output(torch.relu(self.head_hidden(flat))))
        if logits.shape != (bits.shape[0], 1) or not bool(torch.isfinite(logits).all()):
            raise ValueError('ARX output must be finite [N,1] raw logits')
        return logits
