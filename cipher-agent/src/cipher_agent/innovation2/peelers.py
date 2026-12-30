"""Structure-aligned inverse peelers for Innovation 2.

Each peeler maps FP32 ciphertext bits ``[N, block_bits]`` to FP32 per-bit
logits ``[N, block_bits]`` for the recovered intermediate state. The kind is
selected from the cipher specification and topology diagnosis:

* ``ARXCarryLSTM``: per-word LSTM scanning LSB -> MSB to model modular
  subtraction borrow chains.
* ``SPNGroupLSTM``: column/group LSTM over a 4-row SPN state grid to model
  inverse column mixing.
* ``GenericBitBiLSTM``: generic chunked BiLSTM fallback for Feistel/Hybrid.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn

from cipher_agent.schemas.cipher_spec import CipherSpecIR, WordLayout
from cipher_agent.schemas.experiment import PeelerKind
from cipher_agent.schemas.representation import TopologyDiagnosis


def select_peeler_kind(spec: CipherSpecIR, diagnosis: TopologyDiagnosis) -> PeelerKind:
    """Select the structure-aligned peeler kind for a cipher spec."""

    if spec.family == "ARX" or spec.final_round.has_modular_addition:
        return "arx_carry_lstm"
    if spec.family == "SPN" or spec.final_round.has_linear_mix:
        return "spn_group_lstm"
    return "generic_bit_bilstm"


class ARXCarryLSTM(nn.Module):
    """Per-word bidirectional LSTM over reversed bit order (LSB -> MSB)."""

    def __init__(
        self, block_bits: int, word_layout: WordLayout, hidden: int = 32
    ) -> None:
        super().__init__()
        if word_layout.num_words * word_layout.word_bits != block_bits:
            raise ValueError("word_layout must multiply to block_bits")
        if block_bits < 1 or hidden < 1:
            raise ValueError("block_bits and hidden must be positive")
        self.block_bits = block_bits
        self.num_words = word_layout.num_words
        self.word_bits = word_layout.word_bits
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.block_bits:
            raise ValueError(f"expected inputs [N, {self.block_bits}]")
        batch = inputs.shape[0]
        words = inputs.reshape(batch * self.num_words, self.word_bits).flip(-1)
        sequence = words.unsqueeze(-1)
        hidden, _ = self.lstm(sequence)
        logits = cast(Tensor, self.head(hidden)).squeeze(-1)
        logits = logits.flip(-1)
        return logits.reshape(batch, self.num_words, self.word_bits).reshape(
            batch, self.block_bits
        )


class SPNGroupLSTM(nn.Module):
    """Column/group LSTM over a 4-row SPN state grid."""

    def __init__(
        self, block_bits: int, word_layout: WordLayout, hidden: int = 32
    ) -> None:
        super().__init__()
        if block_bits < 1 or hidden < 1:
            raise ValueError("block_bits and hidden must be positive")
        self.block_bits = block_bits
        self.rows = 4 if block_bits % 4 == 0 else 1
        self.cols = block_bits // self.rows
        self.lstm = nn.LSTM(
            input_size=self.rows,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(2 * hidden, self.rows)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.block_bits:
            raise ValueError(f"expected inputs [N, {self.block_bits}]")
        batch = inputs.shape[0]
        grid = inputs.reshape(batch, self.rows, self.cols).transpose(1, 2).contiguous()
        hidden, _ = self.lstm(grid)
        logits = cast(Tensor, self.head(hidden))
        logits = logits.transpose(1, 2).contiguous()
        return logits.reshape(batch, self.block_bits)


class GenericBitBiLSTM(nn.Module):
    """Generic chunked bidirectional LSTM peeler for Feistel/Hybrid ciphers."""

    def __init__(
        self, block_bits: int, word_layout: WordLayout, hidden: int = 32
    ) -> None:
        super().__init__()
        if block_bits < 1 or hidden < 1:
            raise ValueError("block_bits and hidden must be positive")
        self.block_bits = block_bits
        self.chunk = 4 if block_bits % 4 == 0 else 1
        self.seq_len = block_bits // self.chunk
        self.lstm = nn.LSTM(
            input_size=self.chunk,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(2 * hidden, self.chunk)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.block_bits:
            raise ValueError(f"expected inputs [N, {self.block_bits}]")
        batch = inputs.shape[0]
        sequence = inputs.reshape(batch, self.seq_len, self.chunk)
        hidden, _ = self.lstm(sequence)
        logits = cast(Tensor, self.head(hidden))
        return logits.reshape(batch, self.block_bits)


class FeistelBranchPeeler(nn.Module):
    """Branch-split 1-round Feistel inverse peeler.

    Separates the unchanged (or fixed-key whitened) Feistel half from the
    F-updated half:

    * Unchanged half (``copy_src -> copy_dst``): lightweight per-bit affine
      layer ``scale * (2 * x_copy - 1) + bias`` that learns identity copy or
      constant whitening XOR in one epoch while remaining differentiable.
    * Updated half (``active_src -> active_dst``): dedicated residual MLP +
      circular Conv1d sub-network predicts ``F(x_copy)`` logits and applies the
      exact differentiable XOR identity ``(1 - 2 * x_active) * f_logits``.
    """

    branch_map: Tensor

    def __init__(
        self,
        block_bits: int,
        word_layout: WordLayout,
        hidden: int = 64,
        *,
        copy_src: int = 0,
        copy_dst: int = 0,
    ) -> None:
        super().__init__()
        if block_bits < 2 or block_bits % 2 != 0:
            raise ValueError("FeistelBranchPeeler requires even block_bits >= 2")
        if hidden < 1:
            raise ValueError("hidden must be positive")
        if copy_src not in (0, 1) or copy_dst not in (0, 1):
            raise ValueError("copy_src and copy_dst must be 0 or 1")
        del word_layout
        self.block_bits = block_bits
        self.half_bits = block_bits // 2
        self.register_buffer(
            "branch_map",
            torch.tensor([copy_src, copy_dst], dtype=torch.long),
        )
        # Learnable per-bit identity/whitening XOR path for unchanged half.
        # Initialize at 0 with gain 8.0 so both identity (wk=0) and inverted
        # (wk=1) bits converge to high-confidence logits within a few batches.
        self.copy_scale = nn.Parameter(torch.zeros(self.half_bits))
        self.copy_bias = nn.Parameter(torch.zeros(self.half_bits))

        # Dedicated F(x_copy) predictor: global residual MLP + circular local conv
        width = max(hidden * 2, self.half_bits * 2)
        self.mlp_in = nn.Linear(self.half_bits, width)
        self.mlp_block = nn.Sequential(
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.mlp_out = nn.Linear(width, self.half_bits)

        conv_ch = max(16, min(32, hidden))
        self.conv_net = nn.Sequential(
            nn.Conv1d(1, conv_ch, kernel_size=3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(conv_ch, conv_ch, kernel_size=3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(conv_ch, 1, kernel_size=1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.block_bits:
            raise ValueError(f"expected inputs [N, {self.block_bits}]")
        copy_src = int(self.branch_map[0].item())
        copy_dst = int(self.branch_map[1].item())
        left = inputs[:, : self.half_bits]
        right = inputs[:, self.half_bits :]
        x_copy = left if copy_src == 0 else right
        x_active = right if copy_src == 0 else left

        # Unchanged / whitened branch logits
        copy_logits = 8.0 * self.copy_scale * (2.0 * x_copy - 1.0) + self.copy_bias

        # F(x_copy) prediction combined with differentiable XOR against x_active
        centered = 2.0 * x_copy - 1.0
        h = self.mlp_in(centered)
        h = h + cast(Tensor, self.mlp_block(h))
        f_mlp = cast(Tensor, self.mlp_out(h))
        f_conv = cast(Tensor, self.conv_net(centered.unsqueeze(1))).squeeze(1)
        f_logits = f_mlp + f_conv
        active_logits = (1.0 - 2.0 * x_active) * f_logits

        if copy_dst == 0:
            return torch.cat((copy_logits, active_logits), dim=1)
        return torch.cat((active_logits, copy_logits), dim=1)


def detect_feistel_branch_mapping(
    inputs: Tensor,
    targets: Tensor,
    *,
    sample_cap: int = 512,
    mean_bias_threshold: float = 0.40,
    min_bias_threshold: float = 0.35,
) -> tuple[int, int] | None:
    """Detect a 1-round Feistel linear-copy half mapping ``(copy_src, copy_dst)``.

    Returns ``(copy_src, copy_dst)`` when exactly one half of ``inputs`` matches
    one half of ``targets`` bit-for-bit (up to constant XOR whitening) while the
    complementary half is genuinely nonlinearly updated. Returns ``None`` if no
    single-half linear mapping exists or if both halves are trivially linear.
    """
    if inputs.ndim != 2 or targets.ndim != 2 or inputs.shape != targets.shape:
        return None
    if sample_cap < 1:
        return None
    n, block_bits = int(inputs.shape[0]), int(inputs.shape[1])
    if n < 32 or block_bits < 4 or block_bits % 2 != 0:
        return None
    half = block_bits // 2
    k = min(n, sample_cap)
    x = (inputs[:k].detach().cpu() >= 0.5)
    y = (targets[:k].detach().cpu() >= 0.5)
    x_halves = (x[:, :half], x[:, half:])
    y_halves = (y[:, :half], y[:, half:])

    matched: list[tuple[float, int, int]] = []
    for src in (0, 1):
        for dst in (0, 1):
            eq_prob = (x_halves[src] == y_halves[dst]).to(torch.float32).mean(dim=0)
            biases = torch.abs(eq_prob - 0.5)
            mean_b = float(biases.mean().item())
            min_b = float(biases.min().item())
            if mean_b >= mean_bias_threshold and min_b >= min_bias_threshold:
                matched.append((mean_b, src, dst))

    # Require exactly one half to be a linear copy/whitening (not both halves).
    if len(matched) != 1:
        return None
    _, copy_src, copy_dst = matched[0]
    return copy_src, copy_dst


def build_peeler(
    peeler_kind: PeelerKind,
    block_bits: int,
    word_layout: WordLayout,
    *,
    copy_src: int = 0,
    copy_dst: int = 0,
) -> nn.Module:
    """Instantiate the structure-aligned peeler module for ``peeler_kind``."""

    if peeler_kind == "arx_carry_lstm":
        return ARXCarryLSTM(block_bits, word_layout)
    if peeler_kind == "spn_group_lstm":
        return SPNGroupLSTM(block_bits, word_layout)
    if peeler_kind == "generic_bit_bilstm":
        return GenericBitBiLSTM(block_bits, word_layout)
    if peeler_kind == "feistel_branch_peeler":
        return FeistelBranchPeeler(
            block_bits,
            word_layout,
            copy_src=copy_src,
            copy_dst=copy_dst,
        )
    raise ValueError(f"unsupported peeler kind: {peeler_kind!r}")
