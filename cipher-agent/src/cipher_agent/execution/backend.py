"""Pluggable execution backends for Innovation 1 and Innovation 2 experiments.

Module-level imports intentionally avoid PyTorch. ``LocalExecutionBackend``
imports the heavy experiment runners lazily inside each method so CLI
``check`` and graph construction stay lightweight and import-safe.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from cipher_agent.schemas.cipher_spec import VerifiedCipherArtifact
from cipher_agent.schemas.experiment import (
    BudgetPolicy,
    Innovation1Result,
    Innovation2Result,
)
from cipher_agent.schemas.representation import RepresentationSpec, TopologyDiagnosis
from cipher_agent.storage.run_store import RunStore


@runtime_checkable
class ExecutionBackend(Protocol):
    """Backend contract for running Innovation 1 / Innovation 2 experiments."""

    def run_innovation1(
        self,
        artifact: VerifiedCipherArtifact,
        diagnosis: TopologyDiagnosis,
        budget: BudgetPolicy,
        store: RunStore,
        *,
        rounds: int | None = None,
        input_diff_hex: str | None = None,
    ) -> Innovation1Result: ...

    def run_innovation2(
        self,
        artifact: VerifiedCipherArtifact,
        diagnosis: TopologyDiagnosis,
        best_rep: RepresentationSpec,
        input_diff_hex: str,
        budget: BudgetPolicy,
        store: RunStore,
        *,
        forced_round: int | None = None,
    ) -> Innovation2Result: ...


class LocalExecutionBackend:
    """Execute experiments in-process via lazy PyTorch runner imports."""

    def run_innovation1(
        self,
        artifact: VerifiedCipherArtifact,
        diagnosis: TopologyDiagnosis,
        budget: BudgetPolicy,
        store: RunStore,
        *,
        rounds: int | None = None,
        input_diff_hex: str | None = None,
    ) -> Innovation1Result:
        from cipher_agent.innovation1.runner import run_innovation1_experiment

        return run_innovation1_experiment(
            artifact,
            diagnosis,
            budget,
            store,
            rounds=rounds,
            input_diff_hex=input_diff_hex,
        )

    def run_innovation2(
        self,
        artifact: VerifiedCipherArtifact,
        diagnosis: TopologyDiagnosis,
        best_rep: RepresentationSpec,
        input_diff_hex: str,
        budget: BudgetPolicy,
        store: RunStore,
        *,
        forced_round: int | None = None,
    ) -> Innovation2Result:
        from cipher_agent.innovation2.runner import run_innovation2_experiment

        return run_innovation2_experiment(
            artifact,
            diagnosis,
            best_rep,
            input_diff_hex,
            budget,
            store,
            forced_round=forced_round,
        )


class RemoteExecutionStub:
    """Documented placeholder for a future remote/SSH GPU execution backend.

    Interface contract for implementers:

    - ``run_innovation1`` receives the verified cipher artifact, topology
      diagnosis, ``BudgetPolicy`` and the active ``RunStore``. It must persist
      ``innovation1_result.json`` and arm checkpoints inside the current
      attempt directory and return a validated ``Innovation1Result``.
    - ``run_innovation2`` additionally receives the selected representation,
      the resolved input difference and an optional forced round. It must
      persist ``innovation2_result.json`` and peeler checkpoints inside the
      current attempt directory and return a validated ``Innovation2Result``.
    - Implementations must never return or persist runtime synthetic keys,
      plaintext/ciphertext panels or per-sample labels outside the data and
      training execution modules.
    """

    _ERROR = (
        "REMOTE_BACKEND_NOT_CONFIGURED: no remote GPU worker is configured; "
        "use LocalExecutionBackend for local execution or configure a remote "
        "backend implementing the ExecutionBackend protocol"
    )

    def run_innovation1(
        self,
        artifact: VerifiedCipherArtifact,
        diagnosis: TopologyDiagnosis,
        budget: BudgetPolicy,
        store: RunStore,
        *,
        rounds: int | None = None,
        input_diff_hex: str | None = None,
    ) -> Innovation1Result:
        raise NotImplementedError(f"{self._ERROR} (run_innovation1)")

    def run_innovation2(
        self,
        artifact: VerifiedCipherArtifact,
        diagnosis: TopologyDiagnosis,
        best_rep: RepresentationSpec,
        input_diff_hex: str,
        budget: BudgetPolicy,
        store: RunStore,
        *,
        forced_round: int | None = None,
    ) -> Innovation2Result:
        raise NotImplementedError(f"{self._ERROR} (run_innovation2)")
