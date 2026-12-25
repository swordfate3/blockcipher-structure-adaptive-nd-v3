"""Zero-key public inverse-mixing probe for Innovation 2.

Detects ciphers whose final round contains a key-independent invertible
subspace (similar to SKINNY's public inverse mix) by applying one round of
zero-key inverse decryption and measuring whether a direct distinguisher
still succeeds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from cipher_agent.innovation1.data import generate_random_key_pair_split
from cipher_agent.innovation2.frontier import (
    _derive_seed,
    _resolve_device,
    fit_direct_classifier,
)
from cipher_agent.schemas.cipher_spec import CipherSpecIR, validate_hex_string
from cipher_agent.schemas.experiment import BudgetPolicy
from cipher_agent.schemas.representation import RepresentationSpec


def _apply_zero_key_unmix(
    bits: Tensor,
    decrypt_fn: Any,
    zero_key: bytes,
    block_bits: int,
) -> Tensor:
    flat = bits.reshape(-1, block_bits).detach().cpu().numpy().astype(np.uint8)
    raw = decrypt_fn(flat, zero_key, 1)
    out = np.asarray(raw)
    if out.shape != flat.shape:
        raise ValueError("decrypt_blocks returned an unexpected shape")
    if not bool(np.all((out == 0) | (out == 1))):
        raise ValueError("decrypt_blocks returned values outside {0, 1}")
    return torch.from_numpy(out.astype(np.float32)).reshape(bits.shape)


def probe_public_unmix(
    cipher_module: Any,
    spec: CipherSpecIR,
    rep: RepresentationSpec,
    rounds: int,
    input_diff_hex: str,
    budget: BudgetPolicy,
) -> float | None:
    """Return direct distinguisher accuracy after zero-key 1-round unmixing.

    Returns ``None`` if the cipher module does not expose ``decrypt_blocks`` or
    if the probe fails for any reason. The zero key is a public constant of the
    cipher specification and never derived from runtime secret material.
    """

    decrypt_fn = getattr(cipher_module, "decrypt_blocks", None)
    if not callable(decrypt_fn):
        return None
    try:
        validate_hex_string(input_diff_hex)
        if rep.block_bits != spec.block_bits:
            return None
        if type(rounds) is not int or rounds < 1 or rounds > spec.total_rounds:
            return None
        device = _resolve_device(budget.device)
        zero_key = bytes(spec.key_bits // 8)
        if len(zero_key) < 1:
            return None

        train_bits, train_labels = generate_random_key_pair_split(
            cipher_module,
            spec,
            rounds,
            input_diff_hex,
            budget.scan_train_samples,
            _derive_seed(budget.seed, "innovation2", "unmix", rounds, "train"),
        )
        dev_bits, dev_labels = generate_random_key_pair_split(
            cipher_module,
            spec,
            rounds,
            input_diff_hex,
            budget.scan_dev_samples,
            _derive_seed(budget.seed, "innovation2", "unmix", rounds, "dev"),
        )
        test_bits, test_labels = generate_random_key_pair_split(
            cipher_module,
            spec,
            rounds,
            input_diff_hex,
            budget.scan_test_samples,
            _derive_seed(budget.seed, "innovation2", "unmix", rounds, "test"),
        )
        train_bits = _apply_zero_key_unmix(
            train_bits, decrypt_fn, zero_key, spec.block_bits
        )
        dev_bits = _apply_zero_key_unmix(dev_bits, decrypt_fn, zero_key, spec.block_bits)
        test_bits = _apply_zero_key_unmix(
            test_bits, decrypt_fn, zero_key, spec.block_bits
        )
        fit = fit_direct_classifier(
            rep=rep,
            block_bits=spec.block_bits,
            train_bits=train_bits,
            train_labels=train_labels,
            dev_bits=dev_bits,
            dev_labels=dev_labels,
            test_bits=test_bits,
            test_labels=test_labels,
            epochs=budget.scan_epochs,
            batch_size=budget.batch_size,
            seed=_derive_seed(budget.seed, "innovation2", "unmix_fit", rounds),
            device=device,
        )
        return float(fit.test_acc)
    except Exception:
        return None
