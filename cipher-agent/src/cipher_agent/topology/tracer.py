from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections.abc import Sequence
from itertools import combinations, product
from pathlib import Path
from typing import Any

import numpy as np

from cipher_agent.schemas.cipher_spec import CipherSpecIR

_COUPLING_THRESHOLD = 0.45
_EXHAUSTIVE_SEARCH_LIMIT = 1_000_000


def load_cipher_module(module_path: Path) -> Any:
    """Safely load a verified Python cipher module from ``module_path``."""

    path = Path(module_path)
    if not path.is_file():
        raise FileNotFoundError(f"cipher module not found: {path}")
    resolved = str(path.resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    module_name = f"cipher_agent_verified_{digest}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"failed to build module spec for {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    try:
        loader = module_spec.loader
        loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _coerce_round_output(output: object, expected_shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(output)
    if arr.shape != expected_shape:
        raise ValueError(
            f"encrypt_round returned shape {arr.shape}, expected {expected_shape}"
        )
    if arr.dtype.kind not in ("b", "i", "u"):
        raise ValueError(f"encrypt_round returned dtype {arr.dtype}, expected integer/bool")
    if not bool(np.all((arr == 0) | (arr == 1))):
        raise ValueError("encrypt_round returned values outside {0, 1}")
    return arr.astype(np.uint8)


def _high_frequency_pairs(freq: np.ndarray) -> list[tuple[int, int]]:
    size = int(freq.shape[0])
    pairs: set[tuple[int, int]] = set()
    for input_bit in range(size):
        strong_outputs = [
            output_bit
            for output_bit in range(size)
            if float(freq[input_bit, output_bit]) >= _COUPLING_THRESHOLD
        ]
        for first, second in combinations(strong_outputs, 2):
            pair = (first, second) if first < second else (second, first)
            pairs.add(pair)
    return sorted(pairs)


def _canonical_shift(shift: int, width: int) -> int:
    remainder = shift % width
    if remainder > width // 2:
        remainder -= width
    return remainder


def _score_shifts(
    counts: dict[tuple[int, int], list[int]],
    shifts: Sequence[int],
    width: int,
) -> int:
    total = 0
    for (first_word, second_word), histogram in counts.items():
        offset = (shifts[first_word] - shifts[second_word]) % width
        total += histogram[offset]
    return total


def _optimize_inverse_rotations(
    coupling_pairs: Sequence[tuple[int, int]],
    rows: int,
    width: int,
) -> list[int] | None:
    cross_word_pairs = [
        (first, second)
        for first, second in coupling_pairs
        if first // width != second // width
    ]
    if not cross_word_pairs or rows < 2:
        return None

    counts: dict[tuple[int, int], list[int]] = {}
    for first, second in cross_word_pairs:
        first_word, first_pos = divmod(first, width)
        second_word, second_pos = divmod(second, width)
        if first_word > second_word:
            first_word, first_pos, second_word, second_pos = (
                second_word,
                second_pos,
                first_word,
                first_pos,
            )
        if first_word == second_word:
            continue
        delta = (second_pos - first_pos) % width
        histogram = counts.setdefault((first_word, second_word), [0] * width)
        histogram[delta] += 1

    zero_shifts = [0] * rows
    zero_score = _score_shifts(counts, zero_shifts, width)
    best_score = zero_score
    best_shifts = zero_shifts

    search_space = width ** (rows - 1)
    if search_space <= _EXHAUSTIVE_SEARCH_LIMIT:
        for tail in product(range(width), repeat=rows - 1):
            candidate_shifts = [0, *tail]
            score = _score_shifts(counts, candidate_shifts, width)
            if score > best_score:
                best_score = score
                best_shifts = candidate_shifts
    else:
        shifts = [0] * rows
        current_score = zero_score
        for _ in range(rows * 4):
            improved = False
            for word_idx in range(1, rows):
                best_local = shifts[word_idx]
                for candidate in range(width):
                    shifts[word_idx] = candidate
                    score = _score_shifts(counts, shifts, width)
                    if score > current_score:
                        current_score = score
                        best_local = candidate
                        improved = True
                shifts[word_idx] = best_local
            if not improved:
                break
        best_score = current_score
        best_shifts = shifts

    canonical = [_canonical_shift(shift, width) for shift in best_shifts]
    if best_score <= zero_score or all(shift == 0 for shift in canonical):
        return None
    return canonical


def _greedy_cluster_order(
    coupling_pairs: Sequence[tuple[int, int]],
    block_bits: int,
) -> list[int]:
    adjacency: dict[int, dict[int, int]] = {index: {} for index in range(block_bits)}
    for first, second in coupling_pairs:
        if first == second:
            continue
        adjacency[first][second] = adjacency[first].get(second, 0) + 1
        adjacency[second][first] = adjacency[second].get(first, 0) + 1

    unvisited = set(range(block_bits))
    order: list[int] = []
    while unvisited:
        seed = min(unvisited, key=lambda bit: (-len(adjacency[bit]), bit))
        cluster = [seed]
        unvisited.remove(seed)
        while True:
            aggregate: dict[int, int] = {}
            for member in cluster:
                for neighbor, weight in adjacency[member].items():
                    if neighbor in unvisited:
                        aggregate[neighbor] = aggregate.get(neighbor, 0) + weight
            if not aggregate:
                break
            next_bit = min(aggregate, key=lambda bit: (-aggregate[bit], bit))
            cluster.append(next_bit)
            unvisited.remove(next_bit)
        order.extend(cluster)
    return order


def _positions_from_order(order: Sequence[int]) -> list[int]:
    positions = [0] * len(order)
    for position, bit in enumerate(order):
        positions[bit] = position
    return positions


def _cov_k3(pairs: Sequence[tuple[int, int]], positions: Sequence[int]) -> float:
    if not pairs:
        return 0.0
    hits = sum(
        1 for first, second in pairs if abs(positions[first] - positions[second]) <= 1
    )
    return hits / len(pairs)


def _word_fold_positions(
    block_bits: int,
    word_grid: tuple[int, int],
    rotations: Sequence[int] | None,
) -> list[int]:
    rows, width = word_grid
    shifts = list(rotations) if rotations is not None else [0] * rows
    return [
        ((bit % width) + shifts[bit // width]) % width for bit in range(block_bits)
    ]


def _graph_is_disjoint_cliques(
    coupling_pairs: Sequence[tuple[int, int]],
    block_bits: int,
) -> bool:
    adjacency: dict[int, set[int]] = {index: set() for index in range(block_bits)}
    for first, second in coupling_pairs:
        if first == second:
            continue
        adjacency[first].add(second)
        adjacency[second].add(first)

    non_isolated = [bit for bit in range(block_bits) if adjacency[bit]]
    if not non_isolated:
        return False
    if any(len(adjacency[bit]) < 2 for bit in non_isolated):
        return False
    for first, second in coupling_pairs:
        if first == second:
            continue
        if adjacency[first] | {first} != adjacency[second] | {second}:
            return False

    seen: set[int] = set()
    component_count = 0
    for start in non_isolated:
        if start in seen:
            continue
        component_count += 1
        stack = [start]
        seen.add(start)
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
    return component_count >= 2


def _detect_permutation(
    coupling_pairs: Sequence[tuple[int, int]],
    block_bits: int,
    word_grid: tuple[int, int] | None,
    rotations: Sequence[int] | None,
) -> list[int] | None:
    if not coupling_pairs:
        return None
    order = _greedy_cluster_order(coupling_pairs, block_bits)
    identity_order = list(range(block_bits))
    if order == identity_order:
        return None

    positions = _positions_from_order(order)
    greedy_cov = _cov_k3(coupling_pairs, positions)
    identity_cov = _cov_k3(coupling_pairs, identity_order)
    baseline = identity_cov
    if word_grid is not None:
        word_positions = _word_fold_positions(block_bits, word_grid, rotations)
        word_cov = _cov_k3(coupling_pairs, word_positions)
        if word_cov > baseline:
            baseline = word_cov

    if greedy_cov > baseline + 1e-9:
        return order
    if (
        _graph_is_disjoint_cliques(coupling_pairs, block_bits)
        and greedy_cov > identity_cov + 1e-9
    ):
        return order
    return None


def _compute_word_update_density(
    freq: np.ndarray,
    word_grid: tuple[int, int] | None,
) -> float | None:
    """Fraction of output words driven by multi-bit mixing in the final round.

    A pure wire-copy / passthrough word has every output bit driven by at most
    one input bit (no nonlinear or multi-input mixing). An updated word has at
    least one output bit driven by >= 2 distinct input bits above threshold.
    """
    if word_grid is None:
        return None
    rows, width = word_grid
    if rows < 1 or width < 1 or rows * width != int(freq.shape[1]):
        return None
    updated = 0
    for word_idx in range(rows):
        start = word_idx * width
        end = start + width
        word_cols = freq[:, start:end]
        # Count distinct input bits strongly driving each output bit in this word.
        drivers_per_out = np.count_nonzero(word_cols >= _COUPLING_THRESHOLD, axis=0)
        if int(drivers_per_out.max(initial=0)) >= 2:
            updated += 1
    return float(updated / rows)


def trace_final_round_topology_detailed(
    cipher_module: Any,
    spec: CipherSpecIR,
    *,
    target_rounds: int | None = None,
    probe_samples: int = 32,
    seed: int = 17,
) -> tuple[
    list[tuple[int, int]],
    tuple[int, int] | None,
    list[int] | None,
    list[int] | None,
    float | None,
]:
    """Deterministically trace final-round bit couplings and word update density."""

    if probe_samples < 1:
        raise ValueError("probe_samples must be positive")
    effective_rounds = spec.total_rounds if target_rounds is None else target_rounds
    if effective_rounds < 1 or effective_rounds > spec.total_rounds:
        raise ValueError("target_rounds must be in 1..spec.total_rounds")
    block_bits = spec.block_bits
    rng = np.random.default_rng(seed)
    key_bytes = max(1, spec.key_bits // 8)
    master_key = bytes(
        int(value)
        for value in rng.integers(0, 256, size=key_bytes, dtype=np.uint8)
    )
    round_keys = cipher_module.expand_key(master_key, effective_rounds)
    if len(round_keys) < effective_rounds:
        raise ValueError(
            f"expand_key returned {len(round_keys)} round keys, "
            f"expected at least {effective_rounds}"
        )
    round_idx = effective_rounds - 1
    round_key = round_keys[round_idx]

    states = rng.integers(0, 2, size=(probe_samples, block_bits), dtype=np.uint8)
    expected_shape = (probe_samples, block_bits)
    base_output = _coerce_round_output(
        cipher_module.encrypt_round(states, round_key, round_idx),
        expected_shape,
    )

    freq = np.zeros((block_bits, block_bits), dtype=np.float64)
    for input_bit in range(block_bits):
        flipped = states.copy()
        flipped[:, input_bit] ^= np.uint8(1)
        output = _coerce_round_output(
            cipher_module.encrypt_round(flipped, round_key, round_idx),
            expected_shape,
        )
        freq[input_bit] = (output != base_output).mean(axis=0)

    coupling_pairs = _high_frequency_pairs(freq)

    layout = spec.word_layout
    word_grid: tuple[int, int] | None = None
    if layout.num_words >= 2 and layout.num_words * layout.word_bits == block_bits:
        word_grid = (layout.num_words, layout.word_bits)

    rotations: list[int] | None = None
    if word_grid is not None:
        rotations = _optimize_inverse_rotations(
            coupling_pairs,
            word_grid[0],
            word_grid[1],
        )

    permutation = _detect_permutation(
        coupling_pairs,
        block_bits,
        word_grid,
        rotations,
    )
    update_density = _compute_word_update_density(freq, word_grid)
    return coupling_pairs, word_grid, rotations, permutation, update_density


def trace_final_round_topology(
    cipher_module: Any,
    spec: CipherSpecIR,
    *,
    target_rounds: int | None = None,
    probe_samples: int = 32,
    seed: int = 17,
) -> tuple[
    list[tuple[int, int]],
    tuple[int, int] | None,
    list[int] | None,
    list[int] | None,
]:
    """Deterministically trace final-round bit couplings of ``cipher_module``."""
    pairs, grid, rotations, permutation, _ = trace_final_round_topology_detailed(
        cipher_module,
        spec,
        target_rounds=target_rounds,
        probe_samples=probe_samples,
        seed=seed,
    )
    return pairs, grid, rotations, permutation
