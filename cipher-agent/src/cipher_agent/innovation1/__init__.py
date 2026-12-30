from __future__ import annotations

from cipher_agent.innovation1.data import (
    generate_random_key_pair_split,
    load_cipher_module_from_path,
    probe_best_input_diff,
)
from cipher_agent.innovation1.diff_search import (
    DiffCandidateScore,
    DiffSearchReport,
    probe_diff_candidates,
    select_best_input_diff_two_stage,
)
from cipher_agent.innovation1.encoder import encode_bits
from cipher_agent.innovation1.models import (
    FlexibleUnifiedRepMLP,
    FlexibleUnifiedRepResNet,
    ResidualBlock1D,
    ResidualLinear,
)
from cipher_agent.innovation1.runner import (
    mcnemar_exact_or_cc,
    run_innovation1_experiment,
    wilson_interval,
)

__all__ = [
    "DiffCandidateScore",
    "DiffSearchReport",
    "FlexibleUnifiedRepMLP",
    "FlexibleUnifiedRepResNet",
    "ResidualBlock1D",
    "ResidualLinear",
    "encode_bits",
    "generate_random_key_pair_split",
    "load_cipher_module_from_path",
    "mcnemar_exact_or_cc",
    "probe_best_input_diff",
    "probe_diff_candidates",
    "run_innovation1_experiment",
    "select_best_input_diff_two_stage",
    "wilson_interval",
]
