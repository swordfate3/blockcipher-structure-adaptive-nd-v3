"""Stdlib source-pinned entry; reuse the existing AES lifecycle owner callbacks."""
from __future__ import annotations

from pathlib import Path

from cipher_lab.artifacts import RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _emit, _main
from ..aes128_prediction_frontier import cli as owner
from ..cube_compare import config as hardware
from . import config

_REQUIRED = tuple(
    f'cipher_lab_plugins/direct_block/aes128_stage_diagnostic/{stem}.py'
    for stem in ('__init__', 'config', 'data', 'score', 'runtime', 'training', 'cli',
                 'report', 'reference')
) + tuple(
    f'cipher_lab_plugins/direct_block/{stem}.py' for stem in (
        'aes128_routed_lstm/__init__', 'aes128_routed_lstm/geometry',
        'aes128_routed_lstm/model', 'aes128_routed_lstm/config',
        'routed_lstm/__init__', 'routed_lstm/model', 'routed_lstm/geometry',
        'present_kimura/__init__', 'present_kimura/model', 'present_kimura/config'))
release_source_sha256 = owner.release_source_sha256


def source_identity() -> dict[str, str]:
    return owner.source_identity(required_modules=_REQUIRED)


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    from .training import production

    production(meter, store, summary)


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
        execute=_execute, validate=_validate, report=_report, model_identity=config.MODEL_IDENTITY)


def main(argv: list[str]) -> int:
    try:
        return _main(argv, prog='direct-block-aes128-stage-diagnostic', recipe=config.recipe(),
                     wall=config.WALL_SECONDS, cpu=config.WALL_SECONDS, rss=hardware.RSS_BYTES,
                     output=hardware.OUTPUT_BYTES,
                     caps=config.count_caps(kat_blocks=config.KAT_BLOCKS),
                     clocks_factory=Clocks, runner=_run)
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
