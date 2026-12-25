from __future__ import annotations

from collections.abc import Sequence

from cipher_agent.schemas.representation import CovScore, RepresentationSpec


def bit_positions_for_representation(rep: RepresentationSpec) -> list[int]:
    """Map each MSB0 ciphertext bit to its spatial position under ``rep``.

    The returned list ``pi`` satisfies ``pi[b] = position`` for raw ciphertext
    bit ``b`` in ``0..rep.block_bits-1``, where positions are in
    ``0..rep.length-1``.
    """

    block_bits = rep.block_bits
    kind = rep.kind
    if kind == "R0+":
        return list(range(block_bits))

    if kind == "R1_perm":
        permutation = rep.bit_permutation
        if permutation is None:
            raise ValueError("R1_perm requires bit_permutation")
        if len(permutation) != block_bits or sorted(permutation) != list(range(block_bits)):
            raise ValueError("R1_perm bit_permutation must be a bijection of block bits")
        positions = [0] * block_bits
        # encoded[..., pos] = raw[..., perm[pos]] => pi_R[perm[pos]] = pos
        for pos, raw_bit in enumerate(permutation):
            positions[raw_bit] = pos
        return positions

    if kind in ("R2_fold", "R3_derived"):
        grid = rep.word_grid
        if grid is None:
            raise ValueError(f"{kind} requires word_grid")
        rows, width = grid
        if rows * width != block_bits:
            raise ValueError("word_grid product must equal block_bits")
        if rep.length < width:
            raise ValueError("representation length must be at least word_grid width")
        return [bit % width for bit in range(block_bits)]

    if kind == "R2_rot_fold":
        grid = rep.word_grid
        if grid is None:
            raise ValueError("R2_rot_fold requires word_grid")
        rows, width = grid
        if rows * width != block_bits:
            raise ValueError("word_grid product must equal block_bits")
        if rep.length < width:
            raise ValueError("representation length must be at least word_grid width")
        rotations = rep.inverse_word_rotations
        if rotations is None or len(rotations) != rows:
            raise ValueError("R2_rot_fold requires one inverse rotation per word")
        rotated_positions: list[int] = []
        for bit in range(block_bits):
            word_idx, bit_in_word = divmod(bit, width)
            shift = rotations[word_idx]
            rotated_positions.append((bit_in_word + shift) % width)
        return rotated_positions

    raise ValueError(f"unsupported representation kind: {kind}")


def compute_cov_score(
    coupling_pairs: Sequence[tuple[int, int]],
    rep: RepresentationSpec,
) -> CovScore:
    """Compute static receptive-field coverage ``Cov_k1/k3/k7`` and mean distance."""

    pairs = list(coupling_pairs)
    if not pairs:
        return CovScore(
            cov_k1=0.0,
            cov_k3=0.0,
            cov_k7=0.0,
            mean_distance=0.0,
            pair_count=0,
        )

    positions = bit_positions_for_representation(rep)
    block_bits = rep.block_bits
    k1 = 0
    k3 = 0
    k7 = 0
    total_distance = 0
    for first, second in pairs:
        if first < 0 or second < 0 or first >= block_bits or second >= block_bits:
            raise ValueError("coupling pair bit indices must be within block_bits")
        distance = abs(positions[first] - positions[second])
        if distance == 0:
            k1 += 1
        if distance <= 1:
            k3 += 1
        if distance <= 3:
            k7 += 1
        total_distance += distance

    count = len(pairs)
    return CovScore(
        cov_k1=k1 / count,
        cov_k3=k3 / count,
        cov_k7=k7 / count,
        mean_distance=total_distance / count,
        pair_count=count,
    )
