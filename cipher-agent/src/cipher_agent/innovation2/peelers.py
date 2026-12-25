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


def build_peeler(
    peeler_kind: PeelerKind, block_bits: int, word_layout: WordLayout
) -> nn.Module:
    """Instantiate the structure-aligned peeler module for ``peeler_kind``."""

    if peeler_kind == "arx_carry_lstm":
        return ARXCarryLSTM(block_bits, word_layout)
    if peeler_kind == "spn_group_lstm":
        return SPNGroupLSTM(block_bits, word_layout)
    if peeler_kind == "generic_bit_bilstm":
        return GenericBitBiLSTM(block_bits, word_layout)
    raise ValueError(f"unsupported peeler kind: {peeler_kind!r}")
