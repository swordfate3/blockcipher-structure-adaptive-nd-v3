"""Parameterized representation encoder for Innovation 1.

Maps FP32 ciphertext-pair bits ``[B, 1, 2, block_bits]`` (binary ``{0, 1}`` or
continuous probabilities in ``[0, 1]`` such as ``sigmoid`` soft-gate outputs)
into one of the five public structural representations:

* ``R0+``: ``[C, C', delta]`` of shape ``[B, 3, block_bits]``
* ``R1_perm``: ``R0+`` with the last dimension reindexed by a public bijection
* ``R2_fold``: word-folded ``[C_0..C_{m-1}, C'_0..C'_{m-1}, D_0..D_{m-1}]``
* ``R2_rot_fold``: inverse word rotations followed by ``R2_fold``
* ``R3_derived``: ``R2_fold`` plus one key-invariant derived channel

The differential channel always uses the smooth soft-XOR
``c0 + c1 - 2 * c0 * c1``, which equals exact XOR on ``{0, 1}`` and remains
differentiable for continuous probability inputs.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from cipher_agent.schemas.representation import RepresentationSpec


def _soft_xor(c0: Tensor, c1: Tensor) -> Tensor:
    return c0 + c1 - 2.0 * c0 * c1


def _require_word_grid(rep: RepresentationSpec) -> tuple[int, int]:
    grid = rep.word_grid
    if grid is None:
        raise ValueError(f"representation {rep.name!r} requires word_grid")
    rows, cols = grid
    if rows < 1 or cols < 1 or rows * cols != rep.block_bits:
        raise ValueError("word_grid must be a positive factorization of block_bits")
    return rows, cols


def _fold_words(values: Tensor, grid: tuple[int, int]) -> Tensor:
    batch = values.shape[0]
    rows, cols = grid
    return values.reshape(batch, rows, cols)


def _encode_r0_plus(c0: Tensor, c1: Tensor, delta: Tensor) -> Tensor:
    return torch.stack((c0, c1, delta), dim=1)


def _encode_fold(c0: Tensor, c1: Tensor, grid: tuple[int, int]) -> Tensor:
    rows, cols = grid
    c_words = _fold_words(c0, grid)
    cp_words = _fold_words(c1, grid)
    d_words = _soft_xor(c_words, cp_words)
    return torch.cat((c_words, cp_words, d_words), dim=1)


def _encode_rot_fold(
    c0: Tensor,
    c1: Tensor,
    grid: tuple[int, int],
    rotations: list[int],
) -> Tensor:
    rows, cols = grid
    if len(rotations) != rows:
        raise ValueError("inverse_word_rotations length must equal word_grid rows")
    c_words = _fold_words(c0, grid)
    cp_words = _fold_words(c1, grid)
    rolled_c = torch.stack(
        tuple(
            torch.roll(c_words[:, index, :], shifts=int(rotations[index]), dims=-1)
            for index in range(rows)
        ),
        dim=1,
    )
    rolled_cp = torch.stack(
        tuple(
            torch.roll(cp_words[:, index, :], shifts=int(rotations[index]), dims=-1)
            for index in range(rows)
        ),
        dim=1,
    )
    d_words = _soft_xor(rolled_c, rolled_cp)
    return torch.cat((rolled_c, rolled_cp, d_words), dim=1)


def _normalize_derived(
    derived: Tensor,
    *,
    batch: int,
    cols: int,
    device: torch.device,
) -> Tensor:
    if not isinstance(derived, Tensor):
        raise TypeError("derived_fn must return a torch.Tensor")
    derived = derived.to(dtype=torch.float32, device=device)
    if derived.ndim >= 2 and derived.shape[0] == batch and derived.shape[-1] == cols:
        middle = derived.shape[1:-1]
        if all(dim == 1 for dim in middle):
            return derived.reshape(batch, 1, cols)
    raise ValueError(
        "derived_fn output must have shape [B, w] or [B, 1, w] matching word length"
    )


def encode_bits(
    bits: Tensor,
    rep: RepresentationSpec,
    derived_fn: Callable[[Tensor], Tensor] | None = None,
) -> Tensor:
    """Encode FP32 ciphertext-pair bits into a public representation tensor.

    Parameters
    ----------
    bits:
        Dense FP32 tensor of shape ``[B, 1, 2, block_bits]``. Values may be
        binary ``{0, 1}`` or continuous probabilities in ``[0, 1]``.
    rep:
        Public representation specification selecting the transformation.
    derived_fn:
        Optional callable used only by ``R3_derived``; receives ``bits`` and
        returns a derived channel of shape ``[B, w]`` or ``[B, 1, w]``. When
        omitted, the appended derived channel is all zeros.
    """

    if not isinstance(bits, Tensor):
        raise TypeError("bits must be a torch.Tensor")
    if bits.ndim != 4 or bits.shape[1] != 1 or bits.shape[2] != 2:
        raise ValueError("bits must have shape [B, 1, 2, block_bits]")
    if bits.shape[0] < 1:
        raise ValueError("bits batch dimension must be positive")
    if bits.dtype != torch.float32:
        raise ValueError("bits must be FP32")
    if bits.shape[3] != rep.block_bits:
        raise ValueError("bits block_bits does not match representation block_bits")
    if not bool(torch.isfinite(bits).all()):
        raise ValueError("bits must be finite")

    batch = bits.shape[0]
    c0 = bits[:, 0, 0]
    c1 = bits[:, 0, 1]
    delta = _soft_xor(c0, c1)

    kind = rep.kind
    if kind == "R0+":
        encoded = _encode_r0_plus(c0, c1, delta)
    elif kind == "R1_perm":
        if rep.bit_permutation is None:
            raise ValueError("R1_perm requires bit_permutation")
        permutation = rep.bit_permutation
        if len(permutation) != rep.block_bits or sorted(permutation) != list(
            range(rep.block_bits)
        ):
            raise ValueError("bit_permutation must be a bijection of range(block_bits)")
        base = _encode_r0_plus(c0, c1, delta)
        index = torch.tensor(permutation, dtype=torch.long, device=bits.device)
        encoded = base.index_select(-1, index)
    elif kind == "R2_fold":
        grid = _require_word_grid(rep)
        encoded = _encode_fold(c0, c1, grid)
    elif kind == "R2_rot_fold":
        grid = _require_word_grid(rep)
        if rep.inverse_word_rotations is None:
            raise ValueError("R2_rot_fold requires inverse_word_rotations")
        encoded = _encode_rot_fold(c0, c1, grid, rep.inverse_word_rotations)
    elif kind == "R3_derived":
        grid = _require_word_grid(rep)
        rows, cols = grid
        gpd_mode = rep.gpd_mode
        params = rep.gpd_params or {}
        if gpd_mode == "arx_keyless_word_unmix":
            word_a = int(params.get("word_a", 0))
            word_b = int(params.get("word_b", 1))
            replace_word = int(params.get("replace_word", word_b))
            roll_shift = int(params.get("roll_shift", 0))
            c_words = _fold_words(c0, grid)
            cp_words = _fold_words(c1, grid)
            unmixed_c = torch.roll(
                _soft_xor(c_words[:, word_a, :], c_words[:, word_b, :]),
                shifts=roll_shift,
                dims=-1,
            )
            unmixed_cp = torch.roll(
                _soft_xor(cp_words[:, word_a, :], cp_words[:, word_b, :]),
                shifts=roll_shift,
                dims=-1,
            )
            new_c = torch.stack(
                tuple(
                    unmixed_c if idx == replace_word else c_words[:, idx, :]
                    for idx in range(rows)
                ),
                dim=1,
            )
            new_cp = torch.stack(
                tuple(
                    unmixed_cp if idx == replace_word else cp_words[:, idx, :]
                    for idx in range(rows)
                ),
                dim=1,
            )
            d_words = _soft_xor(new_c, new_cp)
            encoded = torch.cat((new_c, new_cp, d_words), dim=1)
        elif gpd_mode == "zero_key_linear_unmix":
            if derived_fn is not None:
                unmixed_bits = derived_fn(bits).to(dtype=torch.float32, device=bits.device)
                if unmixed_bits.shape != bits.shape:
                    raise ValueError(
                        "zero_key_linear_unmix derived_fn must return shape matching bits"
                    )
                encoded = _encode_fold(
                    unmixed_bits[:, 0, 0], unmixed_bits[:, 0, 1], grid
                )
            else:
                encoded = _encode_fold(c0, c1, grid)
        else:
            base = _encode_fold(c0, c1, grid)
            if derived_fn is not None:
                derived = _normalize_derived(
                    derived_fn(bits), batch=batch, cols=cols, device=bits.device
                )
            elif gpd_mode == "feistel_branch_xor":
                branch = int(params.get("branch", 0))
                c_words = _fold_words(c0, grid)
                cp_words = _fold_words(c1, grid)
                derived = _soft_xor(
                    c_words[:, branch, :], cp_words[:, branch, :]
                ).unsqueeze(1)
            elif gpd_mode == "feistel_round_diff":
                upd_word = int(params.get("upd_word", 0))
                c_words = _fold_words(c0, grid)
                cp_words = _fold_words(c1, grid)
                derived = _soft_xor(
                    c_words[:, upd_word, :], cp_words[:, upd_word, :]
                ).unsqueeze(1)
            elif rep.derived_channel_expr == "C_left ^ C'_left":
                c_words = _fold_words(c0, grid)
                cp_words = _fold_words(c1, grid)
                derived = _soft_xor(c_words[:, 0, :], cp_words[:, 0, :]).unsqueeze(1)
            elif rep.derived_channel_expr == "C_right ^ C'_right" and rows >= 2:
                c_words = _fold_words(c0, grid)
                cp_words = _fold_words(c1, grid)
                derived = _soft_xor(c_words[:, 1, :], cp_words[:, 1, :]).unsqueeze(1)
            else:
                derived = torch.zeros(
                    (batch, 1, cols), dtype=torch.float32, device=bits.device
                )
            encoded = torch.cat((base, derived), dim=1)
    else:
        raise ValueError(f"unsupported representation kind: {kind!r}")

    if encoded.shape != (batch, rep.channels, rep.length):
        raise ValueError(
            f"encoded shape {tuple(encoded.shape)} does not match representation "
            f"shape ({batch}, {rep.channels}, {rep.length})"
        )
    if encoded.dtype != torch.float32:
        encoded = encoded.to(dtype=torch.float32)
    return encoded.contiguous()
