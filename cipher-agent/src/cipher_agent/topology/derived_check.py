from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from cipher_agent.schemas.cipher_spec import CipherSpecIR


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


def verify_key_cancelling_derived_channel(
    cipher_module: Any,
    spec: CipherSpecIR,
    expr_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    num_keys: int = 8,
    num_pairs: int = 16,
    seed: int = 23,
) -> bool:
    """Verify ``expr_fn(C, C')`` is bit-exact key-invariant and non-constant.

    A fixed panel of ``num_pairs`` penultimate-round state pairs ``(S, S')`` is
    encrypted through the final round under ``num_keys`` independent synthetic
    master keys. The expression must produce identical binary output for every
    key, and must not be identically all-zero or all-one.
    """

    if num_keys < 1:
        raise ValueError("num_keys must be positive")
    if num_pairs < 1:
        raise ValueError("num_pairs must be positive")

    block_bits = spec.block_bits
    rng = np.random.default_rng(seed)
    states = rng.integers(0, 2, size=(num_pairs, block_bits), dtype=np.uint8)
    states_alt = rng.integers(0, 2, size=(num_pairs, block_bits), dtype=np.uint8)
    key_bytes = max(1, spec.key_bits // 8)
    round_idx = spec.total_rounds - 1
    expected_shape = (num_pairs, block_bits)

    reference: np.ndarray | None = None
    for _ in range(num_keys):
        master_key = bytes(
            int(value)
            for value in rng.integers(0, 256, size=key_bytes, dtype=np.uint8)
        )
        round_keys = cipher_module.expand_key(master_key, spec.total_rounds)
        if len(round_keys) < spec.total_rounds:
            raise ValueError(
                f"expand_key returned {len(round_keys)} round keys, "
                f"expected at least {spec.total_rounds}"
            )
        round_key = round_keys[round_idx]
        cipher = _coerce_round_output(
            cipher_module.encrypt_round(states, round_key, round_idx),
            expected_shape,
        )
        cipher_alt = _coerce_round_output(
            cipher_module.encrypt_round(states_alt, round_key, round_idx),
            expected_shape,
        )
        value = np.asarray(expr_fn(cipher, cipher_alt))
        if value.ndim == 0 or value.shape[0] != num_pairs or value.size == 0:
            return False
        if not bool(np.all((value == 0) | (value == 1))):
            return False
        value_bits = value.astype(np.uint8)
        if reference is None:
            reference = value_bits
        elif reference.shape != value_bits.shape or not np.array_equal(reference, value_bits):
            return False

    if reference is None:
        return False
    if bool(np.all(reference == 0)):
        return False
    if bool(np.all(reference == 1)):
        return False
    return True
