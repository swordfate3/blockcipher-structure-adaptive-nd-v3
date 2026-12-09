"""Stdlib check and source-pinned RunStore owner for the AES-128 benchmark."""
from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from hashlib import sha256
from importlib.machinery import ModuleSpec
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _path, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped, production_rss_bytes

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from .. import source as shared_source
from ..cube_compare import config as hardware
from . import config

_FOLDER = Path(__file__).absolute().parent
_ROOT = _FOLDER.parents[3]
_REQUIRED = ('__init__', 'cli', 'config', 'data', 'key_archive', 'model', 'report',
             'runtime', 'score', 'training')
# The shared fit engine and parser import these outside the direct-block tree.
_SHARED_PLUGINS = (
    '__init__', 'batch', 'checkpoint', 'config', 'contracts', 'models', 'source',
    'four_single/__init__', 'four_single/config', 'layout_probe/__init__', 'layout_probe/config',
    'prefix_bridge/__init__', 'prefix_bridge/cli', 'prefix_bridge/config',
    'present_card_fresh/__init__', 'present_card_fresh/layout', 'present_card_fresh/present_public',
    'single_train/__init__', 'single_train/config', 'single_train/weights',
)


def _module_path(name: str, path: Path, *, package: bool,
                 search: Sequence[str] | None) -> None:
    """Check loaded modules or ordered finders without executing scientific bodies."""
    if name in sys.modules:
        loaded = sys.modules[name]
        origin = loaded.__file__
        if origin is None or Path(origin).resolve(strict=True) != path:
            raise ArtifactError('SOURCE_CHANGED')
        if package and [Path(entry).resolve(strict=True) for entry in loaded.__path__] != [
            path.parent
        ]:
            raise ArtifactError('SOURCE_CHANGED')
        spec = loaded.__spec__
    else:
        spec = None
        for finder in tuple(sys.meta_path):
            find = getattr(finder, 'find_spec', None)
            if find is not None:
                spec = find(name, search)
                if spec is not None:
                    break
    if (not isinstance(spec, ModuleSpec) or spec.name != name or spec.loader is None
            or spec.origin is None or Path(spec.origin).resolve(strict=True) != path):
        raise ArtifactError('SOURCE_CHANGED')
    locations = spec.submodule_search_locations
    if package and (locations is None or [Path(entry).resolve(strict=True)
                                          for entry in locations] != [path.parent]):
        raise ArtifactError('SOURCE_CHANGED')


def _verify_modules(modules: set[str]) -> None:
    # Include every parent even if an inherited inventory omitted its initializer.
    for relative in tuple(modules):
        modules.update(f'{parent.as_posix()}/__init__.py'
                       for parent in Path(relative).parents if parent != Path('.'))
    try:
        for relative in sorted(modules):
            path = _path(_ROOT / ('src' if relative.startswith('cipher_lab/') else 'plugins')
                         / relative).resolve(strict=True)
            package = path.stem == '__init__'
            name = relative.removesuffix('.py').replace('/', '.')
            if package:
                name = name.removesuffix('.__init__')
            parent = path.parent.parent if package else path.parent
            _module_path(name, path, package=package,
                         search=[str(parent)] if '.' in name else None)
    except (OSError, ValueError, AttributeError, ImportError, RuntimeError, TypeError):
        raise ArtifactError('SOURCE_CHANGED') from None


def source_identity(*, required_modules: tuple[str, ...] = ()) -> dict[str, str]:
    # Hash closure and import resolution are separate obligations. In particular,
    # recursive hashing alone cannot detect sys.modules or meta_path shadowing.
    _verify_modules({
        'cipher_lab/__init__.py', 'cipher_lab/ciphers/__init__.py',
        'cipher_lab/ciphers/aes128.py', 'cipher_lab_plugins/__init__.py',
        'cipher_lab_plugins/direct_block/__init__.py',
        *(f'cipher_lab_plugins/direct_block/{_FOLDER.name}/{stem}.py' for stem in _REQUIRED),
        *required_modules,
    })
    # Only after parent resolution is verified may the inherited scanner import
    # from those parents to locate its recursive source roots.
    identity = shared_source.source_identity()
    required = {f'cipher_lab_plugins/direct_block/{_FOLDER.name}/{name}.py' for name in _REQUIRED}
    required.update(required_modules)
    if not required | {'cipher_lab/ciphers/aes128.py'} <= identity.keys():
        raise ArtifactError('SOURCE_UNAVAILABLE')
    try:
        for module in _SHARED_PLUGINS:
            rel = f'innovation1/{module}.py'
            path = _path(_FOLDER.parents[1] / rel)
            identity[f'cipher_lab_plugins/{rel}'] = sha256(path.read_bytes()).hexdigest()
    except OSError:
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    # Bind the entire hashed Python inventory, including shared fit/runtime
    # adapters and transitive imports, without importing scientific bodies.
    _verify_modules({relative for relative in identity if relative.endswith('.py')})
    return dict(sorted(identity.items()))


def release_source_sha256(identity: dict[str, str]) -> str:
    canonical = json.dumps(identity, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return sha256(canonical.encode('utf-8')).hexdigest()


def _rss() -> int:
    if sys.platform == 'win32':
        from ..cube_compare.resources import working_set_bytes

        return working_set_bytes()
    return production_rss_bytes()


def _device() -> dict[str, object]:
    import torch

    from ..cube_compare.resources import device_identity

    if torch.cuda.device_count() != 1:
        raise ValueError('expected one visible CUDA device')
    selected = device_identity()
    if selected['name'] != 'NVIDIA RTX A6000':
        raise ValueError('unexpected GPU model')
    free, _ = torch.cuda.mem_get_info(torch.device(hardware.GPU_DEVICE))
    if free < hardware.GPU_FREE_BYTES:
        raise ValueError('insufficient free device memory')
    return {**selected, 'free_bytes_at_admission': free}


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    from .training import production

    production(meter, store, summary)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    from .report import report_files

    return report_files(saved)


def _validate(saved: dict[str, object]) -> None:
    from .report import validate_complete

    validate_complete(saved)


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    return _run_owned(root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID,
                      method=config.METHOD, source_pin_env=config.SOURCE_PIN_ENV,
                      identity=source_identity, execute=_execute, validate=_validate,
                      report=_report)


def _run_owned(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
               clocks: Clocks, *,
               expected_run_id: str, method: str, source_pin_env: str,
               identity: Callable[[], dict[str, str]],
               execute: Callable[[Meter, RunStore, dict[str, object]], None],
               validate: Callable[[dict[str, object]], None],
               report: Callable[[dict[str, object]], dict[str, bytes]],
               model_identity: str | None = None) -> int:
    if run_id != expected_run_id:
        return _emit('FAILED', 'INVALID_RUN_ID', 2)
    pin = os.environ.get(source_pin_env)
    if pin is None:
        return _emit('FAILED', 'SOURCE_PIN_MISSING', 4)
    if re.fullmatch(r'[0-9a-f]{64}', pin) is None:
        return _emit('FAILED', 'SOURCE_PIN_INVALID', 4)

    def source() -> dict[str, str]:
        current = identity()
        if release_source_sha256(current) != pin:
            raise ArtifactError('SOURCE_CHANGED')
        return current

    try:
        meter = Meter(policy, clocks, _rss)
        store = RunStore.claim(root, run_id, output_bytes=policy.output_bytes, needs_models=True,
                               source_supplier=source)
    except Stopped as error:
        return _emit('STOPPED', error.reason, 3)
    except ArtifactError as error:
        return _emit('FAILED', _artifact_reason(error, 'CLAIM_FAILED'), 4)
    except Exception:
        return _emit('FAILED', 'CLAIM_FAILED', 4)

    summary: dict[str, object] = {
        'method': method, 'phase': 'ADMISSION', 'retry_count': 0, 'dev_selections': 0,
        'source_sha256': pin, 'active_slot': None, 'arms': {}, 'cells': {},
    }
    if model_identity is not None:
        summary['model_identity'] = model_identity
    store._failure_evidence_key = 'cells'
    store._failure_counts_supplier = meter.snapshot
    status, reason, code = 'FAILED', 'RUN_FAILED', 4
    try:
        store.write_snapshot({'recipe': recipe, 'policy': policy.to_dict(),
                              'summary': summary, 'counts': meter.snapshot()})
        meter.check()
        source()
        summary['phase'] = 'DEVICE'
        summary['device'] = _device()
        meter.check()
        source()
        summary['phase'] = 'RUNTIME'
        execute(meter, store, summary)
        source()
        meter.check()
        validate({**read_saved(root, run_id), 'summary': summary,
                  'counts': meter.snapshot()})
        source()
        meter.check()
        status, reason, code = 'SUCCEEDED', 'COMPLETE', 0
    except Stopped as error:
        status, reason, code = 'STOPPED', error.reason, 3
    except ArtifactError as error:
        reason = _artifact_reason(error, 'ARTIFACT_FAILED')
    except KeyboardInterrupt:
        status, reason, code = 'STOPPED', 'INTERRUPTED', 3
    except Exception:
        reason = f'{summary["phase"]}_FAILED'

    try:
        store.finalize({'status': status, 'counts': meter.snapshot(),
                        'summary': {**summary, 'reason': reason}})
    except (ArtifactError, OSError) as error:
        # Storage failures may already have sealed the last committed cell snapshot.
        if not code:
            failure = (_artifact_reason(error, 'ARTIFACT_FAILED') if isinstance(
                error, ArtifactError) else 'WRITE_FAILED')
            return _emit('FAILED', failure, 4, meter)
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3, meter)
    else:
        try:
            if not code:
                meter.check()
            saved = read_saved(root, run_id)
            source()
            files = report(saved)
            source()
            if not code:
                meter.check()
            store.write_report_files(files)
        except Stopped as error:
            if not code:
                return _emit('STOPPED', error.reason, 3, meter)
        except KeyboardInterrupt:
            if not code:
                return _emit('STOPPED', 'INTERRUPTED', 3, meter)
        except ArtifactError as error:
            if not code:
                return _emit('FAILED', _artifact_reason(error, 'REPORT_FAILED'), 4, meter)
        except Exception:
            if not code:
                return _emit('FAILED', 'REPORT_FAILED', 4, meter)
    return _emit(status, reason, code, meter)


def main(argv: list[str]) -> int:
    try:
        return _main(argv, prog='direct-block-aes128-prediction-frontier', recipe=config.recipe(),
                     wall=config.WALL_SECONDS, cpu=config.WALL_SECONDS, rss=hardware.RSS_BYTES,
                     output=hardware.OUTPUT_BYTES,
                     caps=config.count_caps(kat_blocks=config.KAT_BLOCKS),
                     clocks_factory=Clocks, runner=_run)
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
