"""Bind the synthetic state-pair providers to the shared fixed-epoch lifecycle."""
from __future__ import annotations

from importlib import import_module

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..present_r3_r7_screen import data as screen_data
from ..present_r3_r7_screen import training
from . import config


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        work: dict[str, int]) -> None:
    data = import_module('.data', __package__)
    runtime = import_module('.runtime', __package__)
    score = import_module('.score', __package__)
    device = runtime.device()
    summary['runtime'] = runtime.configure(device)
    training.run(
        meter, store, summary, config=config, work=work,
        gate=screen_data.gate, make_panels=data.production,
        make_engine=lambda slot, arm: runtime.make_engine(device, slot, arm),
        load_predictor=lambda: runtime.load_predictor(device),
        measure=score.measure, score_test=score.test,
        validate_metrics=score.valid_metrics, validate_test=score.valid_test,
        screening_error=getattr(data, 'StatePairingError', None), state_pairing=True,
    )
