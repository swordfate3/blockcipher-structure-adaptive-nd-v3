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


def _probe_candidates(spec: CipherSpecIR) -> list[np.ndarray]:
    block_bits = spec.block_bits
    candidates: list[np.ndarray] = []
    for index in range(block_bits):
        mask = np.zeros(block_bits, dtype=np.uint8)
        mask[index] = 1
        candidates.append(mask)
    num_words = spec.word_layout.num_words
    word_bits = spec.word_layout.word_bits
    if num_words >= 1 and word_bits >= 1 and num_words * word_bits == block_bits:
        for word_index in range(num_words):
            mask = np.zeros(block_bits, dtype=np.uint8)
            start = word_index * word_bits
            mask[start : start + word_bits] = 1
            candidates.append(mask)
    return candidates


def probe_best_input_diff(
    cipher_module: Any,
    spec: CipherSpecIR,
    *,
    probe_pairs: int = 256,
    seed: int = 17,
) -> str:
    """Select a high-bias low-round input difference when none is provided.

    If the spec already carries ``recommended_input_diff_hex``, it is returned
    directly. Otherwise single-bit and word-boundary differences are probed at
    ``min(2, total_rounds)`` rounds under independent random synthetic keys,
    ranking candidates by maximum output-difference bit bias (sum of biases as
    a deterministic tie-breaker).
    """

    if spec.recommended_input_diff_hex is not None:
        validate_hex_string(spec.recommended_input_diff_hex)
        return spec.recommended_input_diff_hex
    if type(probe_pairs) is not int or probe_pairs < 1:
        raise ValueError("probe_pairs must be a positive int")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative int")

    block_bits = spec.block_bits
    key_bytes = _key_bytes_for_spec(spec)
    probe_rounds = min(2, spec.total_rounds)
    rng = np.random.default_rng(seed)
    keys = [
        rng.integers(0, 256, size=key_bytes, dtype=np.uint8).tobytes()
        for _ in range(probe_pairs)
    ]
    plaintexts = rng.integers(0, 2, size=(probe_pairs, block_bits), dtype=np.uint8)

    best_score: tuple[float, float] | None = None
    best_mask: np.ndarray | None = None
    for mask in _probe_candidates(spec):
        diff_counts = np.zeros(block_bits, dtype=np.int64)
        for pair_index in range(probe_pairs):
            base = plaintexts[pair_index]
            paired = np.stack((base, base ^ mask), axis=0)
            output = _coerce_encrypt_output(
                cipher_module.encrypt_blocks(paired, keys[pair_index], probe_rounds),
                2,
                block_bits,
            )
            diff_counts += output[0] ^ output[1]
        biases = np.abs(diff_counts.astype(np.float64) / float(probe_pairs) - 0.5)
        score = (float(np.max(biases)), float(np.sum(biases)))
        if best_score is None or score > best_score:
            best_score = score
            best_mask = mask
    if best_mask is None:
        raise RuntimeError("no input difference candidates were evaluated")
    return _bits_to_hex(best_mask)


def generate_random_key_pair_split(
    cipher_module: Any,
    spec: CipherSpecIR,
    rounds: int,
    input_diff_hex: str,
    count: int,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Generate a random-key positive/negative ciphertext-pair split.

    Positive pairs (``label=1``) encrypt ``(P, P ^ delta)`` under one fresh
    synthetic key; negative pairs (``label=0``) encrypt two independent random
    plaintexts under one fresh synthetic key. Every pair receives an
    independent random key generated internally from ``seed``. Keys are never
    returned, logged or attached to error messages.
    """

    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be a positive int")
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive int")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative int")
    validate_hex_string(input_diff_hex)

    block_bits = spec.block_bits
    delta = _hex_to_bits(input_diff_hex, block_bits)
    key_bytes = _key_bytes_for_spec(spec)
    rng = np.random.default_rng(seed)

    labels = np.zeros(count, dtype=np.float32)
    labels[: (count + 1) // 2] = 1.0
    rng.shuffle(labels)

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
