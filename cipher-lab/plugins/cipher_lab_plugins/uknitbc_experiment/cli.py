"""Explicit check/run entry for the uKNIT-BC residual-network experiment."""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from cipher_lab_plugins.uknitbc_experiment.config import load, static_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='cipher-lab --plugin cipher_lab_plugins.uknitbc_experiment.cli',
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check', allow_abbrev=False)
    check.add_argument('--config', required=True, type=Path)
    run = commands.add_parser('run', allow_abbrev=False)
    run.add_argument('--config', required=True, type=Path)
    run.add_argument('--root', required=True, type=Path)
    run.add_argument('--id', required=True)
    run.add_argument('--gpu-uuid', default=None)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return 0 if exit_.code == 0 else 2
    try:
        config = load(args.config)
    except (OSError, ValueError):
        print(json.dumps({'status': 'NOT_ATTEMPTED', 'reason': 'INVALID_CONFIG'}))
        return 2
    if args.command == 'check':
        print(json.dumps({'status': 'CHECK_OK', **static_summary(config)},
                         ensure_ascii=False, sort_keys=True))
        return 0
    if args.id != config.run_id or str(args.root) != config.output_root:
        print(json.dumps({'status': 'NOT_ATTEMPTED', 'reason': 'OUTPUT_IDENTITY_MISMATCH'}))
        return 2
    if args.gpu_uuid is not None and args.gpu_uuid != config.gpu_uuid:
        print(json.dumps({'status': 'NOT_ATTEMPTED', 'reason': 'GPU_UUID_MISMATCH'}))
        return 2
    from cipher_lab_plugins.uknitbc_experiment.application import run_experiment

    try:
        saved, report_status = run_experiment(config, args.root, args.id)
    except Exception as error:
        reason = str(error) if isinstance(error, (ValueError, RuntimeError)) else 'EXECUTION_FAILED'
        print(json.dumps({'status': 'FAILED', 'reason': reason}))
        return 4
    if saved is None:
        print(json.dumps({'status': 'UNKNOWN', 'report_status': report_status}))
        return 7
    print(json.dumps({'status': saved.get('status'),
                      'report_status': report_status,
                      'run_sha256': saved.get('run_sha256'),
                      'run_id': saved.get('run_id')}, sort_keys=True))
    if saved.get('status') != 'SUCCEEDED':
        return 4
    return 0 if report_status == 'SAVED' else 6
