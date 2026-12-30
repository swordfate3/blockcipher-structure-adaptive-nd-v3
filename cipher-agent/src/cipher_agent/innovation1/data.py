"""Synthetic data generation for Innovation 1.

Runtime synthetic master keys, plaintexts and ciphertext panels stay strictly
inside this module. Callers receive only FP32 pair bits and labels; keys are
never returned, logged or embedded in error messages.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from cipher_agent.schemas.cipher_spec import CipherSpecIR, validate_hex_string

_MODULE_COUNTER = itertools.count()


def load_cipher_module_from_path(module_path: Path) -> Any:
    """Load a generated cipher module from a Python source path."""

    path = Path(module_path)
    if not path.is_file():
        raise FileNotFoundError(f"cipher module not found: {path}")
    resolved = path.resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    module_name = f"_cipher_agent_cipher_{digest}_{next(_MODULE_COUNTER)}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot build import spec for cipher module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _hex_to_bits(hex_str: str, block_bits: int) -> np.ndarray:
    validate_hex_string(hex_str)
    text = hex_str.strip()
    if text.startswith(("0x", "0X")):
        text = text[2:]
    if len(text) % 2 == 1:
        text = "0" + text
    raw = bytes.fromhex(text)
    expected_bytes = block_bits // 8
    if len(raw) > expected_bytes:
        raise ValueError(
            f"input difference must fit in {expected_bytes} bytes for {block_bits}-bit block"
        )
    if len(raw) < expected_bytes:
        raw = b"\x00" * (expected_bytes - len(raw)) + raw
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")
    return bits.astype(np.uint8)


def _bits_to_hex(bits: np.ndarray) -> str:
    arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
    return np.packbits(arr, bitorder="big").tobytes().hex()


def _coerce_encrypt_output(output: object, expected_rows: int, block_bits: int) -> np.ndarray:
    arr = np.asarray(output)
    if arr.shape != (expected_rows, block_bits):
        raise ValueError(
            f"encrypt_blocks returned shape {arr.shape}, expected "
            f"({expected_rows}, {block_bits})"
        )
    if not bool(np.all((arr == 0) | (arr == 1))):
        raise ValueError("encrypt_blocks returned values outside {0, 1}")
    return arr.astype(np.uint8)


def _key_bytes_for_spec(spec: CipherSpecIR) -> int:
    return max(1, (spec.key_bits + 7) // 8)


def probe_best_input_diff(
    cipher_module: Any,
    spec: CipherSpecIR,
    *,
    target_rounds: int | None = None,
    probe_pairs: int = 256,
    seed: int = 17,
) -> str:
    """Select a high-bias input difference when none is provided.

    Delegates to :func:`cipher_agent.innovation1.diff_search.probe_diff_candidates`,
    which combines single-bit, word-boundary, 1-round inverse pullback, and
    multi-bit candidates evaluated at the adaptive critical round using both
    marginal bit bias and truncated word/nibble zero-difference bias.
    """

    from cipher_agent.innovation1.diff_search import probe_diff_candidates

    report = probe_diff_candidates(
        cipher_module,
        spec,
        target_rounds=target_rounds,
        probe_pairs=probe_pairs,
        top_k=5,
        seed=seed,
    )
    return report.selected_diff_hex


def generate_random_key_pair_split(
    cipher_module: Any,
    spec: CipherSpecIR,
    rounds: int,
    input_diff_hex: str,
    count: int,
    seed: int,
    *,
    pairs_per_key: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Generate a random-key positive/negative ciphertext-pair split.

    Positive pairs (``label=1``) encrypt ``(P, P ^ delta)`` under one fresh
    synthetic key; negative pairs (``label=0``) encrypt two independent random
    plaintexts under one fresh synthetic key. Keys are generated internally from
    ``seed`` and never returned, logged, or attached to error messages.

    For small splits (``count <= 4096`` when ``pairs_per_key`` is omitted), each
    pair uses a distinct random key (``pairs_per_key=1``). For large datasets
    (e.g. ``1_000_000`` pairs), pairs are grouped across ``>= 1000`` distinct
    independent synthetic keys and encrypted in vectorized batches so million-scale
    splits generate in seconds instead of tens of minutes.
    """

    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be a positive int")
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive int")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative int")
    if pairs_per_key is not None and (type(pairs_per_key) is not int or pairs_per_key < 1):
        raise ValueError("pairs_per_key must be a positive int")
    validate_hex_string(input_diff_hex)

    block_bits = spec.block_bits
    delta = _hex_to_bits(input_diff_hex, block_bits)
    key_bytes = _key_bytes_for_spec(spec)
    rng = np.random.default_rng(seed)

    labels = np.zeros(count, dtype=np.float32)
    labels[: (count + 1) // 2] = 1.0
    rng.shuffle(labels)

    if pairs_per_key is None:
        if count <= 4096:
            batch_pairs = 1
        else:
            batch_pairs = max(1, (count + 1999) // 2000)
    else:
        batch_pairs = pairs_per_key

    if batch_pairs == 1:
        ciphertexts = np.empty((count, 2, block_bits), dtype=np.uint8)
        for index in range(count):
            key = rng.integers(0, 256, size=key_bytes, dtype=np.uint8).tobytes()
            if labels[index] == 1.0:
                first = rng.integers(0, 2, size=block_bits, dtype=np.uint8)
                second = first ^ delta
            else:
                first = rng.integers(0, 2, size=block_bits, dtype=np.uint8)
                second = rng.integers(0, 2, size=block_bits, dtype=np.uint8)
            plaintexts = np.stack((first, second), axis=0)
            output = _coerce_encrypt_output(
                cipher_module.encrypt_blocks(plaintexts, key, rounds), 2, block_bits
            )
            ciphertexts[index] = output

        bits_tensor = torch.from_numpy(ciphertexts.astype(np.float32)).reshape(
            count, 1, 2, block_bits
        )
        labels_tensor = torch.from_numpy(labels.astype(np.float32)).reshape(count, 1)
        return bits_tensor, labels_tensor

    # Vectorized multi-key batched path for large (e.g. million-scale) datasets.
    bits_tensor = torch.empty((count, 1, 2, block_bits), dtype=torch.float32)
    delta_row = delta.reshape(1, block_bits)
    for start in range(0, count, batch_pairs):
        end = min(count, start + batch_pairs)
        n = end - start
        key = rng.integers(0, 256, size=key_bytes, dtype=np.uint8).tobytes()
        first = rng.integers(0, 2, size=(n, block_bits), dtype=np.uint8)
        second = rng.integers(0, 2, size=(n, block_bits), dtype=np.uint8)
        pos_mask = labels[start:end] == 1.0
        if bool(np.any(pos_mask)):
            second[pos_mask] = first[pos_mask] ^ delta_row
        stacked = np.concatenate((first, second), axis=0)
        enc = _coerce_encrypt_output(
            cipher_module.encrypt_blocks(stacked, key, rounds), 2 * n, block_bits
        )
        c0 = enc[:n]
        c1 = enc[n:]
        pair_arr = np.stack((c0, c1), axis=1).astype(np.float32)
        bits_tensor[start:end, 0] = torch.from_numpy(pair_arr)

    labels_tensor = torch.from_numpy(labels.astype(np.float32)).reshape(count, 1)
    return bits_tensor, labels_tensor
