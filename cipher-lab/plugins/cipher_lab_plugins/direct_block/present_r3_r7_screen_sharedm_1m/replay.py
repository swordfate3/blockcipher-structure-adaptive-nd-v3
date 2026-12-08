"""Connect the nested screen and Shared-M runtime to the existing training loop."""
from __future__ import annotations

from importlib import import_module
from typing import cast

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..present_r3_r7_screen import data as screen_data
from ..present_r3_r7_screen import score as screen_score
from ..present_r3_r7_screen import training as screen_training
from ..present_r3_r7_screen_resnet import config as old_resnet
from . import config


def production(meter: Meter, work: dict[str, int]) -> screen_training.Panels:
    """Materialise the expanded panel with both historical digest gates enabled."""
    panels = screen_data.production(meter, work, expansion=screen_data.Expansion(
        candidates=config.TRAIN_CANDIDATES,
        select_per_class=config.SELECT_PER_CLASS,
        domain=config.APPEND_DOMAIN,
        panel_sha256=old_resnet.PANEL_SHA256,
        train_sha256=old_resnet.TRAIN_SHA256,
    ))
    return cast(screen_training.Panels, panels)


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        work: dict[str, int]) -> None:
    runtime = import_module('.runtime', __package__)
    device = runtime.device()
    summary['runtime'] = runtime.configure(device)
    screen_training.run(
        meter, store, summary, config=config, work=work,
        gate=screen_data.gate, make_panels=production,
        make_engine=lambda slot, arm: runtime.make_engine(device, slot, arm),
        load_predictor=lambda: runtime.load_predictor(device),
        measure=screen_score.measure, score_test=screen_score.test,
        validate_metrics=screen_score.valid_metrics, validate_test=screen_score.valid_test,
        screening_error=screen_data.ScreeningError,
    )
