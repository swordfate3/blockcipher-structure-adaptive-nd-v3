"""Explicit LSTM assembly with the original AES source-pinned lifecycle owner."""
from __future__ import annotations

from pathlib import Path

from cipher_lab.artifacts import RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _emit, _main
from ..aes128_prediction_frontier import cli as owner
from ..aes128_prediction_frontier import config as original
from ..cube_compare import config as hardware
from . import config

# Resolve these before the recursive scanner, then require and verify the full inventory.
_REQUIRED = tuple(
    f'cipher_lab_plugins/direct_block/aes128_routed_lstm/{name}.py'
    for name in ('__init__', 'geometry', 'model', 'runtime', 'config', 'cli', 'report')
) + tuple(
    f'cipher_lab_plugins/direct_block/{name}.py'
    for name in ('routed_lstm/__init__', 'routed_lstm/model', 'routed_lstm/geometry',
                 'present_kimura/__init__', 'present_kimura/model', 'present_kimura/config')
)
release_source_sha256 = owner.release_source_sha256


def source_identity() -> dict[str, str]:
    return owner.source_identity(required_modules=_REQUIRED)


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..aes128_prediction_frontier import data, training
    from ..cube_compare.engine import configure_runtime
    from .runtime import make_engine

    summary['runtime'] = configure_runtime()
    device = torch.device(original.GPU_DEVICE)
    training.run(meter, store, summary, gate=training.public_kat, make_panels=data.production,
                 make=lambda slot, arm: make_engine(device, slot, arm), require_key_audit=True,
                 checkpoint_bytes=config.CHECKPOINT_BYTES)


def _validate(saved: dict[str, object]) -> None:
    from .report import validate_complete

    validate_complete(saved)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    from .report import report_files

    return report_files(saved)


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    return owner._run_owned(
        root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID,
        method=config.METHOD, source_pin_env=config.SOURCE_PIN_ENV, identity=source_identity,
        execute=_execute, validate=_validate, report=_report, model_identity=config.MODEL_IDENTITY,
    )


def main(argv: list[str]) -> int:
    try:
        return _main(argv, prog='direct-block-aes128-routed-lstm', recipe=config.recipe(),
                     wall=original.WALL_SECONDS, cpu=original.WALL_SECONDS, rss=hardware.RSS_BYTES,
                     output=hardware.OUTPUT_BYTES,
                     caps=original.count_caps(kat_blocks=original.KAT_BLOCKS),
                     clocks_factory=Clocks, runner=_run)
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
