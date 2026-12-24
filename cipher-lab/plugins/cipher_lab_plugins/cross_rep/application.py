"""Explicit check/run CLI entry for cross_rep. check imports stdlib + config only."""
from __future__ import annotations

import argparse
import os
import stat
import sys
from collections.abc import Sequence
from pathlib import Path, PureWindowsPath
from typing import NoReturn

from .config import Config, load_config, model_slot

REMOTE_ROOT_PREFIX = PureWindowsPath(r'G:\lxy')
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)


def _check_no_reparse(path: Path) -> None:
    if '..' in path.parts or '..' in PureWindowsPath(str(path)).parts:
        raise ValueError('CROSS_REP_UNSAFE_ROOT')
    absolute = path.absolute()
    for part in (*reversed(absolute.parents), absolute):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        attrs = getattr(info, 'st_file_attributes', 0)
        if (stat.S_ISLNK(info.st_mode)
                or bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)
                or not stat.S_ISDIR(info.st_mode)):
            raise ValueError('CROSS_REP_UNSAFE_ROOT')


def validate_output_root(
    root: Path,
    *,
    run_id: str | None = None,
    enforce_windows_boundary: bool | None = None,
    check_filesystem: bool = True,
    require_fresh_root: bool | None = None,
) -> Path:
    """Enforce G:\\lxy boundary, fresh root and non-reparse directory checks."""
    raw_text = str(root)
    if '..' in root.parts or '..' in PureWindowsPath(raw_text).parts:
        raise ValueError('CROSS_REP_UNSAFE_ROOT')
    enforce = (os.name == 'nt') if enforce_windows_boundary is None else enforce_windows_boundary
    if enforce:
        win = PureWindowsPath(raw_text)
        if not win.is_absolute():
            raise ValueError('CROSS_REP_ROOT_OUTSIDE_BOUNDARY')
        parts = tuple(part.lower() for part in win.parts)
        prefix = tuple(part.lower() for part in REMOTE_ROOT_PREFIX.parts)
        if len(parts) <= len(prefix) or parts[: len(prefix)] != prefix:
            raise ValueError('CROSS_REP_ROOT_OUTSIDE_BOUNDARY')
    fresh = enforce if require_fresh_root is None else require_fresh_root
    if check_filesystem:
        targets = [root, root / 'data', root / 'models', root / 'result']
        if run_id is not None:
            targets.extend([
                root / 'data' / run_id,
                root / 'models' / run_id,
                root / 'result' / run_id,
            ])
        for target in targets:
            _check_no_reparse(target)
        if fresh and (root.exists() or os.path.lexists(root)):
            raise ValueError('CROSS_REP_ROOT_ALREADY_EXISTS')
    return root


def _source() -> dict[str, str]:
    from hashlib import sha256

    from cipher_lab_plugins.innovation1.source import no_reparse, source_identity

    result = source_identity()
    plugin_dir = Path(__file__).absolute().parent
    for name in (
        '__init__',
        'config',
        'device_gate',
        'representations',
        'model',
        'oracles',
        'training',
        'report',
        'application',
    ):
        path = no_reparse(plugin_dir / f'{name}.py')
        result[f'cipher_lab_plugins/cross_rep/{name}.py'] = sha256(path.read_bytes()).hexdigest()
    return dict(sorted(result.items()))


def _run(cfg: Config, root: Path, run_id: str) -> int:
    from datetime import UTC, datetime, timedelta
    from hashlib import sha256

    validate_output_root(root, run_id=run_id)
    started = datetime.now(UTC)
    if cfg.device.startswith('cuda'):
        from .device_gate import check_device
        admission = check_device()
    else:
        raise ValueError('CROSS_REP_CUDA_REQUIRED')

    import secrets

    import torch

    from cipher_lab.artifacts import RunStore, read_saved
    from cipher_lab.config import Policy
    from cipher_lab.execution import Clocks, Meter, Stopped
    from cipher_lab_plugins.innovation1.resources import production_rss_bytes

    from .oracles import build_oracle
    from .report import render_bundle
    from .training import finalize_failure, public_reason, run

    oracle = build_oracle(cfg.cipher)

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if cfg.device.startswith('cuda'):
        total_mem = torch.cuda.get_device_properties(cfg.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg.cuda_bytes / total_mem), cfg.device)

    fits = len(cfg.modes)
    slots = tuple(model_slot(cfg.cipher, mode) for mode in cfg.modes)
    policy = Policy(
        schema=2,
        wall_seconds=cfg.wall_seconds,
        cpu_seconds=cfg.cpu_seconds,
        deadline_utc=(started + timedelta(seconds=cfg.wall_seconds)).isoformat(),
        real_blocks=2 * (cfg.train + cfg.dev + cfg.test),
        null_words=0,
        rss_stop_bytes=cfg.rss_bytes,
        output_bytes=cfg.output_bytes,
        optimizer_updates=fits * cfg.epochs * (cfg.train // cfg.batch),
        forward_rows=fits * (cfg.epochs * (cfg.train + cfg.dev) + cfg.test),
    )
    meter = Meter(policy, Clocks(), production_rss_bytes)
    store = RunStore.claim(
        root,
        run_id,
        output_bytes=cfg.output_bytes,
        needs_models=True,
        model_slots=slots,
        source_supplier=_source,
    )
    entered_run = False
    try:
        store.write_snapshot({'policy': policy.to_dict()})
        entered_run = True
        result = run(
            cfg,
            store,
            meter,
            device=cfg.device,
            oracles={cfg.cipher: oracle},
            private_bytes=secrets.token_bytes,
            admission=admission,
            run_id=run_id,
            backend='ciphers',
        )
        if result['status'] == 'SUCCEEDED':
            meter.check()
            run_json_path = root / 'data' / run_id / 'run.json'
            run_sha = sha256(run_json_path.read_bytes()).hexdigest()
            saved = read_saved(root, run_id)
            store.write_report_files(render_bundle(saved, cfg, run_sha256=run_sha))
            meter.check()
            print('CROSS_REP_FINAL_BUDGET_OK')
            return 0
    except Stopped as error:
        reason = public_reason(error)
        if not entered_run:
            finalize_failure(
                store,
                cfg,
                meter,
                status='STOPPED',
                reason=reason,
                run_id=run_id,
                backend='ciphers',
            )
        print(f'cross-rep: {reason}', file=sys.stderr)
        return 3
    except Exception as error:
        reason = public_reason(error)
        if not entered_run:
            finalize_failure(
                store,
                cfg,
                meter,
                status='FAILED',
                reason=reason,
                run_id=run_id,
                backend='ciphers',
            )
        print(f'cross-rep: {reason}', file=sys.stderr)
        return 4
    return 4


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError(message)


def main(argv: Sequence[str]) -> int:
    parser = _Parser(prog='cross-rep', add_help=False)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('check', 'run'):
        cmd = sub.add_parser(name, add_help=False)
        cmd.add_argument('--config', required=True)
        if name == 'run':
            cmd.add_argument('--root', required=True)
            cmd.add_argument('--id', required=True)
    try:
        args = parser.parse_args(list(argv))
        cfg = load_config(Path(args.config))
        if args.command == 'check':
            print(f'cross-rep check ok: {cfg.method} {cfg.cipher} r{cfg.rounds}')
            return 0
        return _run(cfg, Path(args.root), str(args.id))
    except (ValueError, RuntimeError):
        return 4
