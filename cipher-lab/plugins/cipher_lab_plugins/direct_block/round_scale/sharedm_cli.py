"""Bind the Shared-M recipe and model to the round-scale runtime."""
from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from cipher_lab.artifacts import ArtifactError
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks

from ...innovation1.prefix_bridge.cli import _main
from . import cli, config, sharedm_config
from .report import report_files as render

if TYPE_CHECKING:
    from torch import nn

report_files = partial(render, model_name='Shared-M')


def source_identity() -> dict[str, str]:
    result = cli.source_identity()
    prefix = 'cipher_lab_plugins/direct_block/round_scale/'
    names = ('sharedm_cli', 'sharedm_config', 'sharedm_model')
    required = {prefix + name + '.py' for name in names}
    required.add('cipher_lab/models/shared_m/components.py')
    if not required <= result.keys():
        raise ArtifactError('SOURCE_UNAVAILABLE')
    return result


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    def build_model(seed: int) -> nn.Module:
        from .sharedm_model import build

        return build(seed)

    return cli._run_variant(root, run_id, recipe, policy, clocks, build_model=build_model,
                            method=sharedm_config.METHOD, parameters=sharedm_config.PARAMS,
                            checkpoint_bytes=sharedm_config.CHECKPOINT_BYTES,
                            data_seed=sharedm_config.DATA_SEED, source=source_identity,
                            report=report_files)


def main(argv: list[str]) -> int:
    return _main(argv, prog='simon32-r56-sharedm-10m', recipe=sharedm_config.recipe(),
                 wall=sharedm_config.WALL_SECONDS, cpu=sharedm_config.CPU_SECONDS,
                 rss=config.RSS_BYTES, output=config.OUTPUT_BYTES, caps=config.CAPS,
                 clocks_factory=Clocks, runner=_run)
