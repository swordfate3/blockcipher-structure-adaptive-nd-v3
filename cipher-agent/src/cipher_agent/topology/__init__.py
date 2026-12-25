from __future__ import annotations

from cipher_agent.topology.derived_check import verify_key_cancelling_derived_channel
from cipher_agent.topology.metrics import (
    bit_positions_for_representation,
    compute_cov_score,
)
from cipher_agent.topology.planner import diagnose_and_plan_representations
from cipher_agent.topology.tracer import load_cipher_module, trace_final_round_topology

__all__ = [
    "bit_positions_for_representation",
    "compute_cov_score",
    "diagnose_and_plan_representations",
    "load_cipher_module",
    "trace_final_round_topology",
    "verify_key_cancelling_derived_channel",
]
