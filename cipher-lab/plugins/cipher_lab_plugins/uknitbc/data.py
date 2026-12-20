"""Balanced synthetic datasets for the uKNIT-BC single-bit prediction task."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cipher_lab_plugins.uknitbc.structure import (
    BITS,
    KEY_MASK,
    ROUNDS,
    UknitStructure,
    encrypt_block,
)

InputBits = NDArray[np.uint8]
Labels = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class BalancedDataset:
    inputs: InputBits
    labels: Labels
    rounds: int
    target_bit: int
    key: int


def key_from_seed(seed: int) -> int:
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    return random.Random(seed).getrandbits(128)


def make_balanced_dataset(
    spec: UknitStructure,
    *,
    rounds: int,
    target_bit: int,
    size: int,
    seed: int,
    key: int,
) -> BalancedDataset:
    if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError('rounds must be in [1, 12]')
    if type(target_bit) is not int or not 0 <= target_bit < BITS:
        raise ValueError('target_bit must be in [0, 63]')
    if type(size) is not int or size <= 0 or size % 2:
        raise ValueError('size must be a positive even integer')
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    if type(key) is not int or not 0 <= key <= KEY_MASK:
        raise ValueError('key must be a 128-bit integer')

    rng = random.Random(seed)
    need = size // 2
    counts = [0, 0]
    pairs: list[tuple[int, int]] = []
    while counts[0] < need or counts[1] < need:
        plaintext = rng.getrandbits(BITS)
        ciphertext = encrypt_block(spec, plaintext, key, rounds=rounds)
        label = (ciphertext >> target_bit) & 1
        if counts[label] < need:
            counts[label] += 1
            pairs.append((plaintext, label))
    rng.shuffle(pairs)
    inputs = np.empty((size, BITS), dtype=np.uint8)
    labels = np.empty((size,), dtype=np.float32)
    for row, (plaintext, label) in enumerate(pairs):
        for bit in range(BITS):
            inputs[row, bit] = (plaintext >> bit) & 1
        labels[row] = float(label)
    return BalancedDataset(
        inputs=inputs,
        labels=labels,
        rounds=rounds,
        target_bit=target_bit,
        key=key,
    )
