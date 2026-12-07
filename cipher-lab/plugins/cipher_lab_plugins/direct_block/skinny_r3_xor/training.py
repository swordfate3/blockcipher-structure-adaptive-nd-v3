"""Assemble the fixed-XOR providers for the shared Routed64 slot loop."""
from __future__ import annotations

from functools import partial

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..fit import assert_source
from . import config


def production(meter: Meter, store: RunStore, summary: dict[str, object], *,
               test_forwards: dict[str, int]) -> None:
    assert_source(store)
    import torch

    from ..present_r3_key_control.runtime import configure
    from ..routed64_frontier.runtime import engine_factory
    from ..routed64_frontier.training import run
    from . import data, model, observe, score

    assert_source(store)
    meter.check()
    device = torch.device(config.GPU_DEVICE)
    summary['runtime'] = configure(device)
    assert_source(store)
    make = engine_factory(device, build=model.build, wiring_sha=model.wiring_sha, recipe=config,
                          observe=partial(observe.instrument,
                                          last_step=config.EPOCHS * config.steps_per_epoch()))
    run(meter, store, summary, recipe=config, gate=data.gate, make_panels=data.production,
        make=make, measure_slot=score.measure_slot, aggregate=score.aggregate,
        test_forwards=test_forwards)
