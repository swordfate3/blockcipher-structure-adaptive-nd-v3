"""Stdlib-only exact formal identity and static launch/budget validation.

Manual recipes remain legal for artificial lifecycle tests, not production admission.
CHAM r25 is a local literature-inspired adaptation, not exact thesis replication.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import PurePath, PureWindowsPath
from typing import Any

from .config import Optimizer, Training, _decode, _unique, canonical

MAX_CONFIG_BYTES = 16384

METHOD = 'innovation1-arx-public-adapter-v1'
_LAYOUTS = {'SPECK': ('SPECK64/128', 2, 32, 27),
            'LEA': ('LEA128/128', 4, 32, 24),
            'CHAM': ('CHAM64/128-80', 4, 16, 80)}


@dataclass(frozen=True)
class ArxTask:
    cipher: str
    variant: str
    rounds: int
    difference: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.cipher) is not str or self.cipher not in _LAYOUTS:
            raise ValueError('ARX_TASK')
        variant, s, w, limit = _LAYOUTS[self.cipher]
        if (type(self.variant) is not str or self.variant != variant
                or type(self.rounds) is not int or not 1 <= self.rounds <= limit
                or type(self.difference) is not tuple or len(self.difference) != s
                or any(type(x) is not int or not 0 <= x < 2**w for x in self.difference)
                or not any(self.difference)):
            raise ValueError('ARX_TASK')

    @property
    def s(self) -> int:
        return _LAYOUTS[self.cipher][1]

    @property
    def w(self) -> int:
        return _LAYOUTS[self.cipher][2]

    @property
    def key_bytes(self) -> int:
        return 16

    @property
    def block_bytes(self) -> int:
        return self.s * self.w // 8

    def to_dict(self) -> dict[str, Any]:
        return dict(json.loads(canonical(asdict(self))))


@dataclass(frozen=True)
class ArxSeeds:
    init: int = 26120411
    sample: int = 26120421
    shuffle: int = 26120431


@dataclass(frozen=True)
class ArxResources:
    precision: str = 'float32'
    device_kind: str = 'UNFROZEN'
    intra_threads: int = 1
    inter_threads: int = 1
    amp: bool = False
    tf32: bool = False
    cudnn_benchmark: bool = False
    gpu_bytes: int = 20 * 1024**3
    rss_bytes: int = 8 * 1024**3
    artifact_bytes: int = 2 * 1024**3
    wall_seconds: int = 28800
    cpu_seconds: int = 57600
    fit_wall_seconds: int = 3600


@dataclass(frozen=True)
class ArxRecipe:
    tasks: tuple[ArxTask, ArxTask, ArxTask]
    method: str = METHOD
    run_id: str = 'UNFROZEN'
    namespace: str = 'UNFROZEN'
    output_root: str = 'UNFROZEN'
    host: str = 'UNFROZEN'
    gpu_identity: str = 'UNFROZEN'
    modes: tuple[str, str] = ('generic', 'wired')
    training: Training = Training(epochs=10, batches_per_epoch=512, batch_groups=2048,
                                  dev_groups=131072, test_groups=262144,
                                  eval_batch_groups=4096, pairs_per_group=1)
    optimizer: Optimizer = Optimizer(schedule='fit-cosine')
    resources: ArxResources = ArxResources()
    seeds: ArxSeeds = ArxSeeds()

    def to_dict(self) -> dict[str, Any]:
        return dict(json.loads(canonical(asdict(self))))


FORMAL_RECIPE: ArxRecipe | None = ArxRecipe(
    tasks=(
        ArxTask('SPECK', 'SPECK64/128', 7, (0x80, 0x80000000)),
        ArxTask('LEA', 'LEA128/128', 10, (0x80000000,) * 3 + (0x80000004,)),
        # Original 80-round variant; i=0..24, local X0..X3 left-to-right,
        # big-endian words/MSB0. Not the revised 88-round cipher or thesis replication.
        ArxTask('CHAM', 'CHAM64/128-80', 25, (0x8000, 0x4000, 0, 0)),
    ),
    run_id='innovation1-arx-public-adapter-20261204-01',
    namespace='innovation1-arx-public-adapter-v1-20261204',
    output_root=r'G:\lxy\shared-m-cipher-nd-runs\20261204-arx-public-adapter-01',
    host='DESKTOP-BBLPACJ',
    gpu_identity='GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7',
    resources=ArxResources(device_kind='cuda'),
)


def validate(recipe: ArxRecipe) -> None:
    """Validate manual geometry, not frozen production identity or device access."""
    if (type(recipe) is not ArxRecipe or type(recipe.tasks) is not tuple
            or len(recipe.tasks) != 3 or any(type(t) is not ArxTask for t in recipe.tasks)
            or tuple(t.cipher for t in recipe.tasks) != ('SPECK', 'LEA', 'CHAM')):
        raise ValueError('ARX_RECIPE')
    for task in recipe.tasks:
        task.__post_init__()
    template = ArxRecipe(tasks=recipe.tasks)
    _decode(recipe.to_dict(), template, 'recipe')
    tr = recipe.training
    # Geometry validation is independent of production admission (including tests).
    resource_contract = replace(template.resources, device_kind=recipe.resources.device_kind)
    if (recipe.method != METHOD or recipe.modes != ('generic', 'wired')
            or any(not value for value in (recipe.run_id, recipe.namespace, recipe.output_root,
                                           recipe.host, recipe.gpu_identity))
            or any(type(x) is not int or x <= 0 for x in (
                tr.epochs, tr.batches_per_epoch, tr.batch_groups, tr.dev_groups,
                tr.test_groups, tr.eval_batch_groups))
            or tr.epochs * tr.batches_per_epoch < 2
            or any(x % 2 for x in (tr.batch_groups * tr.batches_per_epoch,
                                   tr.dev_groups, tr.test_groups))
            or tr.pairs_per_group != 1 or tr.gradient_accumulation != 1 or tr.retries != 0
            or canonical(asdict(recipe.optimizer)) != canonical(asdict(template.optimizer))
            or canonical(asdict(recipe.resources)) != canonical(asdict(resource_contract))
            or recipe.resources.device_kind not in ('UNFROZEN', 'cpu', 'cuda')
            or any(type(s) is not int or not 0 <= s < 2**63
                   for s in asdict(recipe.seeds).values())):
        raise ValueError('ARX_RECIPE')


def task_from_dict(raw: Any) -> ArxTask:
    if (type(raw) is not dict or set(raw) != {'cipher', 'variant', 'rounds', 'difference'}
            or type(raw['difference']) is not list):
        raise ValueError('ARX_TASK')
    return ArxTask(raw['cipher'], raw['variant'], raw['rounds'], tuple(raw['difference']))


def parse_config(content: bytes | str) -> ArxRecipe:
    if (type(content) not in (bytes, str) or len(content) > MAX_CONFIG_BYTES
            or (isinstance(content, str) and len(content.encode('utf-8')) > MAX_CONFIG_BYTES)):
        raise ValueError('ARX_CONFIG_SIZE')
    try:
        raw = json.loads(content, object_pairs_hook=_unique)
        if type(raw) is not dict or type(raw.get('tasks')) is not list or len(raw['tasks']) != 3:
            raise ValueError
        tasks = tuple(task_from_dict(t) for t in raw['tasks'])
        # The explicit length check above establishes the fixed three-task tuple.
        template = ArxRecipe(tasks=(tasks[0], tasks[1], tasks[2]))
        recipe: ArxRecipe = _decode(raw, template, 'recipe')
        validate(recipe)
        # Check raw canonical identity too: _decode accepts JSON numbers for floats.
        if canonical(raw) != canonical(recipe.to_dict()):
            raise ValueError
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        raise ValueError('ARX_CONFIG_INVALID') from None
    return official(recipe, recipe.run_id)


def official(recipe: ArxRecipe, run_id: str) -> ArxRecipe:
    if FORMAL_RECIPE is None:
        raise ValueError('ARX_PROTOCOL_NOT_FROZEN')
    validate(recipe)
    if (type(run_id) is not str or run_id != FORMAL_RECIPE.run_id
            or canonical(recipe.to_dict()) != canonical(FORMAL_RECIPE.to_dict())):
        raise ValueError('ARX_CONFIG_EXACT')
    return recipe


def validate_launch(root: PurePath, gpu_uuid: str, run_id: str, *, recipe: ArxRecipe) -> None:
    """Static identity only: no filesystem, host/device probes or output claims."""
    official(recipe, run_id)
    requested = PureWindowsPath(root)
    if (not requested.is_absolute() or '..' in requested.parts
            or requested != PureWindowsPath(recipe.output_root)):
        raise ValueError('ARX_OUTPUT_ROOT')
    if type(gpu_uuid) is not str or gpu_uuid != recipe.gpu_identity:
        raise ValueError('ARX_GPU_UUID')


def estimate(recipe: ArxRecipe) -> dict[str, int]:
    validate(recipe)
    tr = recipe.training
    updates = tr.epochs * tr.batches_per_epoch
    train = tr.batch_groups * tr.batches_per_epoch
    pairs = 3 * (train + tr.dev_groups + tr.test_groups)
    train_rows = 6 * train * tr.epochs
    dev_rows = 6 * tr.dev_groups * tr.epochs
    test_rows = 6 * tr.test_groups
    return dict(fits=6, retries=0, updates_per_fit=updates, optimizer_updates=6 * updates,
                train_groups_each=train, pairs=pairs, real_blocks=2 * pairs, null_blocks=0,
                train_forward_rows=train_rows, dev_forward_rows=dev_rows,
                test_forward_rows=test_rows, forward_rows=train_rows + dev_rows + test_rows)


def learning_rate(recipe: ArxRecipe, update: int) -> float:
    validate(recipe)
    updates = recipe.training.epochs * recipe.training.batches_per_epoch
    if type(update) is not int or not 0 <= update < updates:
        raise ValueError('ARX_UPDATE_RANGE')
    return .001 * (.1 + .45 * (1 + math.cos(math.pi * update / (updates - 1))))
