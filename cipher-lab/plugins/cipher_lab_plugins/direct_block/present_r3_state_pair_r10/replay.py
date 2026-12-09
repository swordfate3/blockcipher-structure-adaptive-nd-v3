"""Bind the R10 panel and gate to the existing two-arm fixed-epoch lifecycle."""
from __future__ import annotations

from typing import cast

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..present_r3_r7_screen import training
from ..present_r3_state_pair_r7 import score
from . import config, data, runtime


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        work: dict[str, int]) -> None:
    device = runtime.device()
    summary['runtime'] = runtime.configure(device)
    training.run(
        meter, store, summary, config=config, work=work,
        gate=data.gate,
        # The concrete batch holds a dict of StudentPanel implementations.
        make_panels=lambda meter, work: cast(training.Panels, data.production(meter, work)),
        make_engine=lambda slot, arm: runtime.make_engine(device, slot, arm),
        load_predictor=lambda: runtime.load_predictor(device),
        measure=score.measure, score_test=score.test,
        validate_metrics=score.valid_metrics, validate_test=score.valid_test,
        screening_error=data.StatePairingError, state_pairing=True,
    )
