"""Stdlib admission/source binding; retained r45 owner owns the one finalization."""

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _path, _source
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _emit, _main
from ..aes128_prediction_frontier.cli import _module_path, release_source_sha256
from ..aes128_prediction_frontier.cli import source_identity as _source_identity
from ..cube_compare.resources import working_set_bytes
from ..present_r45_transfer.cli import _run_owned
from . import config, identity

_REQUIRED = tuple(
    f'cipher_lab_plugins/direct_block/skinny_r8_inv_pred/{name}.py'
    for name in (
        '__init__',
        'cli',
        'config',
        'data',
        'identity',
        'model',
        'report',
        'runtime',
        'score',
        'training',
    )
) + (
    'cipher_lab/ciphers/__init__.py',
    'cipher_lab/ciphers/prefix64.py',
    'cipher_lab/ciphers/suffix64.py',
    'cipher_lab/ciphers/skinny.py',
    'cipher_lab/ciphers/simon.py',
    'cipher_lab/ciphers/simeck.py',
    'cipher_lab/ciphers/speck64.py',
    'cipher_lab/ciphers/cham.py',
    'cipher_lab_plugins/direct_block/fit.py',
    'cipher_lab_plugins/direct_block/model.py',
    'cipher_lab_plugins/direct_block/__init__.py',
    'cipher_lab_plugins/direct_block/cube_compare/__init__.py',
    'cipher_lab_plugins/direct_block/cube_compare/checkpoint.py',
    'cipher_lab_plugins/direct_block/cube_compare/config.py',
    'cipher_lab_plugins/direct_block/cube_compare/data.py',
    'cipher_lab_plugins/direct_block/cube_compare/engine.py',
    'cipher_lab_plugins/direct_block/cube_compare/lstm.py',
    'cipher_lab_plugins/direct_block/cube_compare/lstm64.py',
    'cipher_lab_plugins/direct_block/cube_compare/model.py',
    'cipher_lab_plugins/direct_block/present64_frontier/__init__.py',
    'cipher_lab_plugins/direct_block/present64_frontier/data.py',
    'cipher_lab_plugins/direct_block/present64_frontier/model.py',
    'cipher_lab_plugins/direct_block/present64_frontier/metrics.py',
    'cipher_lab_plugins/direct_block/present_kimura/__init__.py',
    'cipher_lab_plugins/direct_block/present_kimura/config.py',
    'cipher_lab_plugins/direct_block/present_kimura/model.py',
    'cipher_lab_plugins/direct_block/present_kimura/score.py',
    'cipher_lab_plugins/direct_block/present_r34_transfer/__init__.py',
    'cipher_lab_plugins/direct_block/present_r34_transfer/config.py',
    'cipher_lab_plugins/direct_block/present_r3_key_control/__init__.py',
    'cipher_lab_plugins/direct_block/present_r3_key_control/cli.py',
    'cipher_lab_plugins/direct_block/present_r3_key_control/config.py',
    'cipher_lab_plugins/direct_block/present_r3_key_control/data.py',
    'cipher_lab_plugins/direct_block/present_r3_key_control/runtime.py',
    'cipher_lab_plugins/direct_block/present_r3_key_control/training.py',
    'cipher_lab_plugins/direct_block/present_r3_matched/__init__.py',
    'cipher_lab_plugins/direct_block/present_r3_matched/config.py',
    'cipher_lab_plugins/direct_block/present_r3_matched/runtime.py',
    'cipher_lab_plugins/direct_block/present_r3_residual_stability/__init__.py',
    'cipher_lab_plugins/direct_block/present_r3_residual_stability/config.py',
    'cipher_lab_plugins/direct_block/present_r45_transfer/__init__.py',
    'cipher_lab_plugins/direct_block/present_r45_transfer/cli.py',
    'cipher_lab_plugins/direct_block/present_r45_transfer/config.py',
    'cipher_lab_plugins/direct_block/present_r45_transfer/data.py',
    'cipher_lab_plugins/direct_block/routed64_frontier/__init__.py',
    'cipher_lab_plugins/direct_block/routed64_frontier/config.py',
    'cipher_lab_plugins/direct_block/routed64_frontier/key_archive.py',
    'cipher_lab_plugins/direct_block/routed64_frontier/runtime.py',
    'cipher_lab_plugins/direct_block/routed64_frontier/training.py',
    'cipher_lab_plugins/direct_block/routed_lstm/__init__.py',
    'cipher_lab_plugins/direct_block/routed_lstm/config.py',
    'cipher_lab_plugins/direct_block/routed_lstm/cross_key_config.py',
    'cipher_lab_plugins/direct_block/routed_lstm/cross_key_data.py',
    'cipher_lab_plugins/direct_block/simeck_r3_filtered_arm/__init__.py',
    'cipher_lab_plugins/direct_block/simeck_r3_filtered_arm/config.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/__init__.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/config.py',
    'cipher_lab_plugins/direct_block/aes128_prediction_frontier/__init__.py',
    'cipher_lab_plugins/direct_block/aes128_prediction_frontier/cli.py',
    'cipher_lab_plugins/direct_block/aes128_prediction_frontier/config.py',
)


_EXTRA_MODULES = (
    'cipher_lab_plugins/innovation1/present_card_fresh/source.py',
)


def source_identity() -> dict[str, str]:
    # AES helper verifies loaded + ordered-finder origins of the inherited inventory;
    # also bind transitive innovation1 modules imported by the retained CLI chain.
    files = _source_identity(required_modules=_REQUIRED)
    plugins_root = Path(__file__).absolute().parents[2]
    try:
        for relative in _EXTRA_MODULES:
            path = _path(plugins_root / relative.removeprefix('cipher_lab_plugins/')).resolve(
                strict=True
            )
            file_digest = sha256(path.read_bytes()).hexdigest()
            name = relative.removesuffix('.py').replace('/', '.')
            try:
                _module_path(name, path, package=False, search=[str(path.parent)])
            except (OSError, ValueError, AttributeError, ImportError, RuntimeError, TypeError):
                raise ArtifactError('SOURCE_CHANGED') from None
            files[relative] = file_digest
        _source(files)
    except ArtifactError as error:
        if str(error) == 'SOURCE_CHANGED':
            raise
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    except (AttributeError, ImportError, RuntimeError, TypeError):
        raise ArtifactError('SOURCE_CHANGED') from None
    return dict(sorted(files.items()))


def _device() -> dict[str, object]:
    from .runtime import device

    return device()


def _execute(
    meter: Meter, store: RunStore, summary: dict[str, object], *, test_forwards: dict[str, int]
) -> None:
    from .training import production

    production(meter, store, summary, test_forwards=test_forwards)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    from .report import report_files

    return report_files(saved)


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    if run_id != config.RUN_ID:
        return _emit('FAILED', 'INVALID_RUN_ID', 2)
    pin = os.environ.get(config.SOURCE_PIN_ENV)
    if pin is None:
        return _emit('FAILED', 'SOURCE_PIN_MISSING', 4)
    try:
        identity.digest(pin)
    except ValueError:
        return _emit('FAILED', 'SOURCE_PIN_INVALID', 4)

    def source() -> dict[str, str]:
        current = source_identity()
        if release_source_sha256(current) != pin:
            raise ArtifactError('SOURCE_CHANGED')
        return current

    def initialize(store: RunStore, summary: dict[str, object]) -> None:
        actual = release_source_sha256(store.source_snapshot())
        if actual != pin:
            raise ArtifactError('SOURCE_CHANGED')
        summary.update(
            model_identity=config.MODEL_IDENTITY,
            source_sha256=actual,
            test=dict(
                method=config.METHOD,
                model_identity=config.MODEL_IDENTITY,
                source_sha256=actual,
                keys={},
                activated={},
                bindings={},
                boundary=None,
            ),
        )
        store._failure_evidence_key = 'test'

    test_forwards: dict[str, int] = {}

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        _execute(meter, store, summary, test_forwards=test_forwards)

    return _run_owned(
        root,
        run_id,
        recipe,
        policy,
        clocks,
        expected_run_id=config.RUN_ID,
        method=config.METHOD,
        slots=config.SLOTS,
        source=source,
        rss=working_set_bytes,
        device=_device,
        execute=execute,
        report=_report,
        work_summary=lambda counts, arms: config.work_summary(
            counts, arms, test_forwards=test_forwards
        ),
        initialize_summary=initialize,
        enforce_failure_report_deadline=False,
        recover_unreadable_run=True,
    )


def main(argv: list[str]) -> int:
    return _main(
        argv,
        prog='direct-block-skinny-r8-inv-pred',
        recipe=config.recipe(),
        wall=config.WALL_SECONDS,
        cpu=config.CPU_SECONDS,
        rss=config.RSS_BYTES,
        output=config.OUTPUT_BYTES,
        caps=config.CAPS,
        clocks_factory=Clocks,
        runner=_run,
    )
