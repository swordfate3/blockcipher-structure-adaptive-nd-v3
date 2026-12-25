"""Cooperative budget metering for LangGraph workflow execution."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from cipher_agent.schemas.experiment import BudgetPolicy


class BudgetStoppedError(RuntimeError):
    """Raised when a cooperative budget guard stops further execution."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class BudgetMeter:
    """Track wall-clock minutes and completed stages against a ``BudgetPolicy``.

    The meter is cooperative: nodes call :meth:`check_or_raise` before launching
    an expensive experiment stage and :meth:`mark_completed` once the stage has
    produced its persisted artifacts. Wall-clock time is measured with
    ``time.monotonic()`` (injectable for deterministic tests).
    """

    def __init__(
        self,
        policy: BudgetPolicy,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.policy = policy
        self._clock = clock or time.monotonic
        self.started_at = self._clock()
        self._completed_stages: list[str] = []
        self.current_stage: str | None = None

    def elapsed_seconds(self) -> float:
        return max(0.0, self._clock() - self.started_at)

    def elapsed_minutes(self) -> float:
        return self.elapsed_seconds() / 60.0

    @property
    def completed_stage_count(self) -> int:
        return len(self._completed_stages)

    @property
    def completed_stages(self) -> tuple[str, ...]:
        return tuple(self._completed_stages)

    def check_or_raise(self, stage: str) -> None:
        """Raise :class:`BudgetStoppedError` if the wall-time cap is exceeded."""

        self.current_stage = stage
        elapsed = self.elapsed_minutes()
        if elapsed > self.policy.max_total_gpu_minutes:
            raise BudgetStoppedError(
                f"budget exceeded before stage {stage}: "
                f"elapsed_minutes={elapsed:.6f} > "
                f"max_total_gpu_minutes={self.policy.max_total_gpu_minutes}"
            )

    def mark_completed(self, stage: str) -> None:
        if stage not in self._completed_stages:
            self._completed_stages.append(stage)

    def summary(self) -> dict[str, Any]:
        return {
            "execution_mode": self.policy.execution_mode,
            "device": self.policy.device,
            "elapsed_minutes": self.elapsed_minutes(),
            "max_total_gpu_minutes": self.policy.max_total_gpu_minutes,
            "completed_stage_count": self.completed_stage_count,
            "completed_stages": list(self._completed_stages),
            "current_stage": self.current_stage,
        }
