"""Static future capability, not authorization; no scientific dependencies."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

METHOD = 'arx-pairs-src-v1'
MODES: tuple[Literal['generic', 'wired'], ...] = ('generic', 'wired')


@dataclass(frozen=True)
class Task:
    cipher: Literal['SPECK', 'LEA', 'CHAM']
    variant: str
    rounds: int
    difference: tuple[int, ...]
    word_bits: int


TASKS = (
    Task('SPECK', 'SPECK64/128', 7, (0x80, 0x80000000), 32),
    Task('LEA', 'LEA128/128', 10, (0x80000000, 0x80000000, 0x80000000, 0x80000004), 32),
    Task('CHAM', 'CHAM64/128-80', 25, (0x8000, 0x4000, 0, 0), 16),
)


@dataclass(frozen=True)
class Config:
    method: str = METHOD
    namespace: str = METHOD
    ciphers: tuple[str, ...] = ('SPECK', 'LEA', 'CHAM')
    train: int = 1048576
    dev: int = 131072
    test: int = 262144
    epochs: int = 10
    batch: int = 2048
    eval_batch: int = 4096
    init_seed: int = 26120411
    sample_seed: int = 26120421
    shuffle_seed: int = 26120431
    lr: float = .001
    device: str = 'cuda:0'
    wall_seconds: float = 28800.
    cpu_seconds: float = 57600.
    rss_bytes: int = 8 * 1024**3
    output_bytes: int = 2 * 1024**3
    cuda_bytes: int = 20 * 1024**3

    @property
    def tasks(self) -> tuple[Task, ...]:
        return tuple(task for task in TASKS if task.cipher in self.ciphers)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if self.ciphers == ('SPECK', 'LEA', 'CHAM'):
            del value['ciphers']  # Preserve the original default saved recipe.
        return {**value, 'tasks': [asdict(task) for task in self.tasks], 'modes': list(MODES)}


def parse(value: object) -> Config:
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(Config)}:
        raise ValueError('INVALID_CONFIG')
    ciphers = value.get('ciphers', ('SPECK', 'LEA', 'CHAM'))
    if (not isinstance(ciphers, (list, tuple)) or not ciphers
            or any(not isinstance(name, str) for name in ciphers)
            or tuple(ciphers) != tuple(task.cipher for task in TASKS if task.cipher in ciphers)):
        raise ValueError('INVALID_CONFIG')
    config = Config(**{**value, 'ciphers': tuple(ciphers)})
    for name in ('train', 'dev', 'test', 'batch', 'eval_batch', 'epochs', 'rss_bytes',
                 'output_bytes', 'cuda_bytes', 'init_seed', 'sample_seed', 'shuffle_seed'):
        v = getattr(config, name)
        if type(v) is not int or not (0 if name.endswith('_seed') else 1) <= v <= 2**63-1:
            raise ValueError('INVALID_CONFIG')
    if (any(getattr(config, s) % 2 for s in ('train', 'dev', 'test'))
            or config.train % config.batch or config.epochs > 100000
            or config.epochs * (config.train // config.batch) < 2
            or config.method != METHOD or config.namespace != METHOD
            or config.device not in ('cpu', 'cuda:0')):
        raise ValueError('INVALID_CONFIG')
    for name in ('lr', 'wall_seconds', 'cpu_seconds'):
        v = getattr(config, name)
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError('INVALID_CONFIG')
    if config.lr > 1:
        raise ValueError('INVALID_CONFIG')
    return config
