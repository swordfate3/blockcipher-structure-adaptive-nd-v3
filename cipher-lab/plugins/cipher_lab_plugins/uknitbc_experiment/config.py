"""Strict stdlib-only configuration for the uKNIT-BC residual-network experiment."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from cipher_lab_plugins.uknitbc_experiment.layout import (
    LAYOUT_SHA256,
    column_scan_table,
    paper_to_internal,
    table_sha256,
)

METHOD = 'uknitbc-r4-nd-1m-v1'
NAMESPACE = 'uknitbc-r4-nd-1m-v1'
_HEX64 = re.compile(r'[0-9a-f]{16}\Z', re.ASCII)
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z', re.ASCII)
_GPU = re.compile(
    r'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z',
    re.ASCII,
)

FIELDS = frozenset({
    'schema', 'method', 'namespace', 'rounds', 'difference_paper', 'difference_internal',
    'log2_probability', 'train', 'dev', 'test', 'epochs', 'batch', 'eval_batch', 'lr',
    'init_seed', 'sample_seed', 'key_seed', 'shuffle_seed', 'device', 'gpu_uuid',
    'wall_seconds', 'cpu_seconds', 'rss_bytes', 'output_bytes', 'cuda_bytes',
    'layout_sha256', 'output_root', 'run_id',
})


@dataclass(frozen=True)
class ExperimentConfig:
    schema: int
    method: str
    namespace: str
    rounds: int
    difference_paper: str
    difference_internal: str
    log2_probability: int
    train: int
    dev: int
    test: int
    epochs: int
    batch: int
    eval_batch: int
    lr: float
    init_seed: int
    sample_seed: int
    key_seed: int
    shuffle_seed: int
    device: str
    gpu_uuid: str
    wall_seconds: float
    cpu_seconds: float
    rss_bytes: int
    output_bytes: int
    cuda_bytes: int
    layout_sha256: str
    output_root: str
    run_id: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('DUPLICATE_FIELD')
        result[key] = value
    return result


def _int(value: object, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'INVALID_{name.upper()}')
    return value


def _float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'INVALID_{name.upper()}')
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f'INVALID_{name.upper()}') from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f'INVALID_{name.upper()}')
    return number


def parse(value: object) -> ExperimentConfig:
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError('INVALID_CONFIG_FIELDS')
    if _int(value['schema'], 'schema', 1, 1) != 1:
        raise ValueError('INVALID_SCHEMA')
    method = value['method']
    namespace = value['namespace']
    if method != METHOD or namespace != NAMESPACE:
        raise ValueError('INVALID_METHOD')
    rounds = _int(value['rounds'], 'rounds', 1, 12)
    if rounds != 4:
        raise ValueError('INVALID_ROUNDS')
    paper = value['difference_paper']
    internal = value['difference_internal']
    if (not isinstance(paper, str) or _HEX64.fullmatch(paper) is None
            or not isinstance(internal, str) or _HEX64.fullmatch(internal) is None):
        raise ValueError('INVALID_DIFFERENCE')
    if paper_to_internal(int(paper, 16)) != int(internal, 16):
        raise ValueError('DIFFERENCE_ORDER_MISMATCH')
    if paper != '0000000000002042' or internal != '2402000000000000':
        raise ValueError('INVALID_DIFFERENCE')
    if _int(value['log2_probability'], 'log2_probability', 0, 1000) != 25:
        raise ValueError('INVALID_LOG2_PROBABILITY')
    train = _int(value['train'], 'train', 2, 2_000_000)
    dev = _int(value['dev'], 'dev', 2, 2_000_000)
    test = _int(value['test'], 'test', 2, 2_000_000)
    if any(size % 2 for size in (train, dev, test)):
        raise ValueError('ODD_SPLIT')
    batch = _int(value['batch'], 'batch', 1, 100_000)
    eval_batch = _int(value['eval_batch'], 'eval_batch', 1, 100_000)
    if train % batch:
        raise ValueError('TRAIN_NOT_DIVISIBLE_BY_BATCH')
    epochs = _int(value['epochs'], 'epochs', 1, 10_000)
    if epochs * (train // batch) < 2:
        raise ValueError('TOO_FEW_UPDATES')
    lr = _float(value['lr'], 'lr')
    if lr > 1:
        raise ValueError('INVALID_LR')
    seeds = {
        name: _int(value[name], name, 0, 2**32 - 1)
        for name in ('init_seed', 'sample_seed', 'key_seed', 'shuffle_seed')
    }
    device = value['device']
    if device not in ('cpu', 'cuda:0'):
        raise ValueError('INVALID_DEVICE')
    gpu_uuid = value['gpu_uuid']
    if not isinstance(gpu_uuid, str):
        raise ValueError('INVALID_GPU_UUID')
    if device == 'cuda:0' and (not gpu_uuid or _GPU.fullmatch(gpu_uuid) is None):
        raise ValueError('INVALID_GPU_UUID')
    if device == 'cpu' and gpu_uuid != '':
        raise ValueError('INVALID_GPU_UUID')
    wall = _float(value['wall_seconds'], 'wall_seconds')
    cpu = _float(value['cpu_seconds'], 'cpu_seconds')
    if wall > 7 * 86400 or cpu > 14 * 86400:
        raise ValueError('BUDGET_TOO_LARGE')
    limits = {
        name: _int(value[name], name, 1, 1 << 40)
        for name in ('rss_bytes', 'output_bytes', 'cuda_bytes')
    }
    layout_sha = value['layout_sha256']
    if (not isinstance(layout_sha, str) or layout_sha != LAYOUT_SHA256
            or table_sha256(column_scan_table()) != layout_sha):
        raise ValueError('INVALID_LAYOUT_SHA256')
    output_root = value['output_root']
    run_id = value['run_id']
    if not isinstance(output_root, str) or not output_root:
        raise ValueError('INVALID_OUTPUT_ROOT')
    if (any(part == '..' for part in PureWindowsPath(output_root).parts)
            or any(part == '..' for part in PurePosixPath(output_root).parts)
            or re.search(r'(^|[\\/])\.\.([\\/]|$)', output_root) is not None
            or re.search(r':\.\.([\\/]|$)', output_root) is not None):
        raise ValueError('INVALID_OUTPUT_ROOT')
    if not isinstance(run_id, str) or _TOKEN.fullmatch(run_id) is None:
        raise ValueError('INVALID_RUN_ID')
    return ExperimentConfig(
        schema=1, method=METHOD, namespace=NAMESPACE, rounds=rounds,
        difference_paper=paper, difference_internal=internal, log2_probability=25,
        train=train, dev=dev, test=test, epochs=epochs, batch=batch,
        eval_batch=eval_batch, lr=lr, init_seed=seeds['init_seed'],
        sample_seed=seeds['sample_seed'], key_seed=seeds['key_seed'],
        shuffle_seed=seeds['shuffle_seed'], device=device, gpu_uuid=gpu_uuid,
        wall_seconds=wall, cpu_seconds=cpu, rss_bytes=limits['rss_bytes'],
        output_bytes=limits['output_bytes'], cuda_bytes=limits['cuda_bytes'],
        layout_sha256=layout_sha, output_root=output_root, run_id=run_id,
    )


def load(path: Path) -> ExperimentConfig:
    try:
        raw = path.read_text(encoding='utf-8')
        value = json.loads(raw, object_pairs_hook=_reject_duplicates)
    except (OSError, ValueError, RecursionError):
        raise ValueError('INVALID_CONFIG_FILE') from None
    return parse(value)


def static_summary(config: ExperimentConfig) -> dict[str, object]:
    updates_per_arm = config.epochs * (config.train // config.batch)
    return {
        'method': config.method, 'rounds': config.rounds,
        'difference_paper': config.difference_paper,
        'difference_internal': config.difference_internal,
        'log2_probability': config.log2_probability,
        'train': config.train, 'dev': config.dev, 'test': config.test,
        'epochs': config.epochs, 'batch': config.batch,
        'optimizer_updates_per_arm': updates_per_arm,
        'optimizer_updates_total': 2 * updates_per_arm,
        'forward_rows_total': 2 * (config.epochs * (config.train + config.dev) + config.test),
        'real_blocks': 2 * (config.train + config.dev + config.test),
        'device': config.device, 'gpu_uuid': config.gpu_uuid,
        'layout_sha256': config.layout_sha256,
        'output_root': config.output_root, 'run_id': config.run_id,
    }
