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


def _sample_final_round_outputs(
    cipher_module: Any,
    spec: CipherSpecIR,
    *,
    target_rounds: int | None = None,
    num_keys: int = 8,
    num_pairs: int = 16,
    seed: int = 29,
) -> tuple[
    int,
    np.ndarray,
    np.ndarray,
    list[tuple[np.ndarray, np.ndarray]],
]:
    effective_rounds = spec.total_rounds if target_rounds is None else target_rounds
    round_idx = effective_rounds - 1
    block_bits = spec.block_bits
    rng = np.random.default_rng(seed)
    states = rng.integers(0, 2, size=(num_pairs, block_bits), dtype=np.uint8)
    states_alt = rng.integers(0, 2, size=(num_pairs, block_bits), dtype=np.uint8)
    key_bytes = max(1, spec.key_bits // 8)
    expected_shape = (num_pairs, block_bits)
    outputs: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(num_keys):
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
        rk = round_keys[round_idx]
        c0 = _coerce_round_output(
            cipher_module.encrypt_round(states, rk, round_idx), expected_shape
        )
        c1 = _coerce_round_output(
            cipher_module.encrypt_round(states_alt, rk, round_idx), expected_shape
        )
        outputs.append((c0, c1))
    return round_idx, states, states_alt, outputs


def _zero_round_key(cipher_module: Any, spec: CipherSpecIR, effective_rounds: int) -> Any:
    key_bytes = max(1, spec.key_bits // 8)
    zero_rks = cipher_module.expand_key(b"\x00" * key_bytes, effective_rounds)
    rk = zero_rks[effective_rounds - 1]
    if isinstance(rk, int):
        return 0
    if isinstance(rk, (bytes, bytearray)):
        return bytes(len(rk))
    if isinstance(rk, np.ndarray):
        return np.zeros_like(rk)
    return rk


def detect_feistel_round_diff(
    cipher_module: Any,
    spec: CipherSpecIR,
    width: int,
    *,
    target_rounds: int | None = None,
    num_keys: int = 8,
    num_pairs: int = 16,
    seed: int = 29,
) -> tuple[str, dict[str, int]] | None:
    """Detect bit-exact key-cancelling Feistel round-function difference channel.

    For an external-XOR 2-branch Feistel (e.g. SIMON/SIMECK) where
    ``W_upd = F(W_pass) ^ S_other ^ k`` and ``W_pass = S_in``, the zero-key
    probe ``F0(x) = encrypt_round(place(x), rk=0)[upd]`` cancels both the round
    key and any round constant in ``ΔW_upd ^ F0(W_pass) ^ F0(W'_pass) == ΔS_other``.
    """
    if width < 1 or 2 * width != spec.block_bits:
        return None
    effective_rounds = spec.total_rounds if target_rounds is None else target_rounds
    round_idx, states, states_alt, outputs = _sample_final_round_outputs(
        cipher_module,
        spec,
        target_rounds=effective_rounds,
        num_keys=num_keys,
        num_pairs=num_pairs,
        seed=seed,
    )
    try:
        zero_rk = _zero_round_key(cipher_module, spec, effective_rounds)
    except Exception:  # noqa: BLE001
        return None

    expected_shape = (num_pairs, spec.block_bits)
    s_words = states.reshape(num_pairs, 2, width)
    s_alt_words = states_alt.reshape(num_pairs, 2, width)

    for pass_word in (0, 1):
        upd_word = 1 - pass_word
        # Identify which input word is passed through unmodified into pass_word.
        matched_in_word: int | None = None
        p_start = pass_word * width
        p_end = (pass_word + 1) * width
        for in_word in (0, 1):
            if all(
                np.array_equal(c0[:, p_start:p_end], s_words[:, in_word, :])
                and np.array_equal(c1[:, p_start:p_end], s_alt_words[:, in_word, :])
                for c0, c1 in outputs
            ):
                matched_in_word = in_word
                break
        if matched_in_word is None:
            continue
        other_in_word = 1 - matched_in_word
        target_diff = s_words[:, other_in_word, :] ^ s_alt_words[:, other_in_word, :]

        # Probe F0(W_pass) by placing W_pass into matched_in_word and 0 into other_in_word.
        def _eval_derived(c0: np.ndarray, c1: np.ndarray) -> np.ndarray | None:
            w0_pass = c0[:, pass_word * width : (pass_word + 1) * width]
            w1_pass = c1[:, pass_word * width : (pass_word + 1) * width]
            w0_upd = c0[:, upd_word * width : (upd_word + 1) * width]
            w1_upd = c1[:, upd_word * width : (upd_word + 1) * width]

            probe0 = np.zeros((num_pairs, 2, width), dtype=np.uint8)
            probe1 = np.zeros((num_pairs, 2, width), dtype=np.uint8)
            probe0[:, matched_in_word, :] = w0_pass
            probe1[:, matched_in_word, :] = w1_pass
            try:
                f0 = _coerce_round_output(
                    cipher_module.encrypt_round(
                        probe0.reshape(num_pairs, spec.block_bits), zero_rk, round_idx
                    ),
                    expected_shape,
                )[:, upd_word * width : (upd_word + 1) * width]
                f1 = _coerce_round_output(
                    cipher_module.encrypt_round(
                        probe1.reshape(num_pairs, spec.block_bits), zero_rk, round_idx
                    ),
                    expected_shape,
                )[:, upd_word * width : (upd_word + 1) * width]
            except Exception:  # noqa: BLE001
                return None
            return np.asarray((w0_upd ^ w1_upd) ^ (f0 ^ f1), dtype=np.uint8)

        all_match = True
        for c0, c1 in outputs:
            derived = _eval_derived(c0, c1)
            if derived is None or not np.array_equal(derived, target_diff):
                all_match = False
                break
        if all_match:
            # Verify it is strictly more informative than raw ΔW_upd (i.e. F is non-trivial).
            raw_upd_diff = (
                outputs[0][0][:, upd_word * width : (upd_word + 1) * width]
                ^ outputs[0][1][:, upd_word * width : (upd_word + 1) * width]
            )
            if not np.array_equal(raw_upd_diff, target_diff):
                expr = (
                    f"ΔW[{upd_word}] ^ F0(W[{pass_word}]) ^ F0(W'[{pass_word}]) "
                    f"== ΔS_prev[{other_in_word}]"
                )
                return expr, {
                    "pass_word": pass_word,
                    "upd_word": upd_word,
                    "in_word": matched_in_word,
                    "round_idx": round_idx,
                }
    return None


def detect_arx_keyless_word_unmix(
    cipher_module: Any,
    spec: CipherSpecIR,
    word_grid: tuple[int, int],
    *,
    target_rounds: int | None = None,
    num_keys: int = 8,
    num_pairs: int = 16,
    seed: int = 31,
) -> tuple[str, dict[str, int]] | None:
    """Detect keyless outer word XOR+rotation unmix (e.g. SPECK y_{r-1} = ROR(x_r ^ y_r, beta)).

    Verifies across ``num_keys`` independent synthetic keys whether some pair
    of distinct output words ``(a, b)`` and bit roll ``s`` recovers a pre-round
    input word ``S_prev[t]`` bit-for-bit without knowing the round key.
    """
    rows, width = word_grid
    if rows < 2 or width < 2 or rows * width != spec.block_bits:
        return None
    effective_rounds = spec.total_rounds if target_rounds is None else target_rounds
    _round_idx, states, _states_alt, outputs = _sample_final_round_outputs(
        cipher_module,
        spec,
        target_rounds=effective_rounds,
        num_keys=num_keys,
        num_pairs=num_pairs,
        seed=seed,
    )
    in_words = states.reshape(num_pairs, rows, width)
    out_words_per_key = [c0.reshape(num_pairs, rows, width) for c0, _ in outputs]

    for word_a in range(rows):
        for word_b in range(rows):
            if word_a == word_b:
                continue
            xored0 = out_words_per_key[0][:, word_a, :] ^ out_words_per_key[0][:, word_b, :]
            for shift in range(width):
                cand0 = np.roll(xored0, shift=shift, axis=-1)
                for target_in in range(rows):
                    if not np.array_equal(cand0, in_words[:, target_in, :]):
                        continue
                    if all(
                        np.array_equal(
                            np.roll(
                                ow[:, word_a, :] ^ ow[:, word_b, :],
                                shift=shift,
                                axis=-1,
                            ),
                            in_words[:, target_in, :],
                        )
                        for ow in out_words_per_key[1:]
                    ):
                        # Canonical signed shift for cleaner display.
                        signed = shift if shift <= width // 2 else shift - width
                        # Prefer replacing the word that matches target_in (e.g. y_r -> y_{r-1})
                        # while keeping (word_a, word_b) a bijection.
                        replace_word = (
                            target_in if target_in in (word_a, word_b) else word_b
                        )
                        expr = (
                            f"W[{replace_word}] <- roll(W[{word_a}] ^ W[{word_b}], {signed}) "
                            f"== S_prev[{target_in}]"
                        )
                        return expr, {
                            "word_a": word_a,
                            "word_b": word_b,
                            "replace_word": replace_word,
                            "roll_shift": signed,
                            "recovered_input_word": target_in,
                        }
    return None


def detect_zero_key_linear_unmix(
    cipher_module: Any,
    spec: CipherSpecIR,
    *,
    target_rounds: int | None = None,
    num_keys: int = 8,
    num_pairs: int = 16,
    seed: int = 37,
) -> tuple[str, dict[str, int]] | None:
    """Detect whether 1-round zero-key decryption yields key-invariant differences.

    Applies to reduced-round ciphers whose final round ends with a keyless
    invertible linear layer (or omits final-round key whitening). Fails cleanly
    when full-state keyed whitening blocks keyless unmixing.
    """
    decrypt_blocks = getattr(cipher_module, "decrypt_blocks", None)
    if not callable(decrypt_blocks):
        return None
    effective_rounds = spec.total_rounds if target_rounds is None else target_rounds
    round_idx, _states, _states_alt, outputs = _sample_final_round_outputs(
        cipher_module,
        spec,
        target_rounds=effective_rounds,
        num_keys=num_keys,
        num_pairs=num_pairs,
        seed=seed,
    )
    key_bytes = max(1, spec.key_bits // 8)
    zero_key = b"\x00" * key_bytes
    expected_shape = (num_pairs, spec.block_bits)

    reference_diff: np.ndarray | None = None
    for c0, c1 in outputs:
        try:
            u0 = _coerce_round_output(decrypt_blocks(c0, zero_key, 1), expected_shape)
            u1 = _coerce_round_output(decrypt_blocks(c1, zero_key, 1), expected_shape)
        except Exception:  # noqa: BLE001
            return None
        unmixed_diff = u0 ^ u1
        raw_diff = c0 ^ c1
        if np.array_equal(unmixed_diff, raw_diff):
            return None
        if reference_diff is None:
            reference_diff = unmixed_diff
        elif not np.array_equal(reference_diff, unmixed_diff):
            return None

    if reference_diff is None or bool(np.all(reference_diff == 0)):
        return None
    return "decrypt_blocks(C, key=0, rounds=1)", {"round_idx": round_idx}
