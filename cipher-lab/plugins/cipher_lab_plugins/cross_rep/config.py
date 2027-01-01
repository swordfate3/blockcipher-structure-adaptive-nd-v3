"""Standard-library-only configuration schema and task registry for cross_rep."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal

METHOD = 'cross-rep-unified-src-v1'
MLP_METHOD = 'cross-rep-mlp-src-v1'
PROSPECTIVE_4X16_METHOD = 'cross-rep-4x16-src-v1'
PROSPECTIVE_4X16_MLP_METHOD = 'cross-rep-4x16-mlp-src-v1'
PROSPECTIVE_LEA128_METHOD = 'cross-rep-lea128-src-v1'
PROSPECTIVE_LEA128_MLP_METHOD = 'cross-rep-lea128-mlp-src-v1'
PROSPECTIVE_GPD_SPECK_METHOD = 'cross-rep-gpd-speck-src-v1'
PROSPECTIVE_GPD_SPECK_MLP_METHOD = 'cross-rep-gpd-speck-mlp-src-v1'
PROSPECTIVE_GPD_SKINNY_METHOD = 'cross-rep-gpd-skinny-src-v1'
PROSPECTIVE_GPD_SKINNY_MLP_METHOD = 'cross-rep-gpd-skinny-mlp-src-v1'
PROSPECTIVE_CHAM_ROT_METHOD = 'cross-rep-cham-rot-src-v1'
PROSPECTIVE_DBITNET_SKINNY_METHOD = 'cross-rep-dbitnet-skinny-src-v1'
PROSPECTIVE_DBITNET_SPECK_METHOD = 'cross-rep-dbitnet-speck-src-v1'
PROSPECTIVE_DBITNET_FULL40_SKINNY_METHOD = 'cross-rep-dbitnet-full40-skinny-src-v1'
PROSPECTIVE_DBITNET_FULL40_SPECK_METHOD = 'cross-rep-dbitnet-full40-speck-src-v1'
PROSPECTIVE_DBITNET_FULL40_SPECK_BCE_METHOD = 'cross-rep-dbitnet-full40-speck-bce-src-v1'
SUPPORTED_METHODS: tuple[str, ...] = (
    METHOD,
    MLP_METHOD,
    PROSPECTIVE_4X16_METHOD,
    PROSPECTIVE_4X16_MLP_METHOD,
    PROSPECTIVE_LEA128_METHOD,
    PROSPECTIVE_LEA128_MLP_METHOD,
    PROSPECTIVE_GPD_SPECK_METHOD,
    PROSPECTIVE_GPD_SPECK_MLP_METHOD,
    PROSPECTIVE_GPD_SKINNY_METHOD,
    PROSPECTIVE_GPD_SKINNY_MLP_METHOD,
    PROSPECTIVE_CHAM_ROT_METHOD,
    PROSPECTIVE_DBITNET_SKINNY_METHOD,
    PROSPECTIVE_DBITNET_SPECK_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SKINNY_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SPECK_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SPECK_BCE_METHOD,
)
DBITNET_FULL40_METHODS: frozenset[str] = frozenset({
    PROSPECTIVE_DBITNET_FULL40_SKINNY_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SPECK_METHOD,
})
DBITNET_METHODS: frozenset[str] = frozenset({
    PROSPECTIVE_DBITNET_SKINNY_METHOD,
    PROSPECTIVE_DBITNET_SPECK_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SKINNY_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SPECK_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SPECK_BCE_METHOD,
})
MLP_METHODS: frozenset[str] = frozenset({
    MLP_METHOD,
    PROSPECTIVE_4X16_MLP_METHOD,
    PROSPECTIVE_LEA128_MLP_METHOD,
    PROSPECTIVE_GPD_SPECK_MLP_METHOD,
    PROSPECTIVE_GPD_SKINNY_MLP_METHOD,
})
PROSPECTIVE_4X16_METHODS: frozenset[str] = frozenset({
    PROSPECTIVE_4X16_METHOD,
    PROSPECTIVE_4X16_MLP_METHOD,
})
PROSPECTIVE_LEA128_METHODS: frozenset[str] = frozenset({
    PROSPECTIVE_LEA128_METHOD,
    PROSPECTIVE_LEA128_MLP_METHOD,
})
PROSPECTIVE_GPD_SPECK_METHODS: frozenset[str] = frozenset({
    PROSPECTIVE_GPD_SPECK_METHOD,
    PROSPECTIVE_GPD_SPECK_MLP_METHOD,
})
PROSPECTIVE_GPD_SKINNY_METHODS: frozenset[str] = frozenset({
    PROSPECTIVE_GPD_SKINNY_METHOD,
    PROSPECTIVE_GPD_SKINNY_MLP_METHOD,
})
PROSPECTIVE_CHAM_ROT_METHODS: frozenset[str] = frozenset({
    PROSPECTIVE_CHAM_ROT_METHOD,
})
CipherName = Literal['PRESENT', 'SKINNY', 'SIMON', 'SIMECK', 'SPECK', 'CHAM', 'LEA']
FamilyName = Literal['SPN', 'Feistel', 'ARX']
RepMode = Literal[
    'R0',
    'R0+',
    'R1',
    'R2',
    'R3',
    'R2_4x16',
    'R2_rot4x16',
    'R0+_128',
    'R2_4x32',
    'R2_rot4x32',
    'R3_speck_gpd',
    'R3_skinny_gpd',
    'R3_skinny_gpd_flat128',
    'R3_speck_gpd_flat128',
]

MODES: tuple[RepMode, ...] = ('R0', 'R0+', 'R1', 'R2', 'R3')
PROSPECTIVE_4X16_MODES: tuple[RepMode, ...] = ('R0+', 'R2', 'R2_4x16')
PROSPECTIVE_CHAM_ROT_MODES: tuple[RepMode, ...] = ('R0+', 'R2_4x16', 'R2_rot4x16')
PROSPECTIVE_LEA128_MODES: tuple[RepMode, ...] = ('R0+_128', 'R2_4x32', 'R2_rot4x32')
PROSPECTIVE_GPD_SPECK_MODES: tuple[RepMode, ...] = ('R0+', 'R2', 'R3_speck_gpd')
PROSPECTIVE_GPD_SKINNY_MODES: tuple[RepMode, ...] = ('R0+', 'R2_4x16', 'R3_skinny_gpd')
PROSPECTIVE_DBITNET_SKINNY_MODES: tuple[RepMode, ...] = ('R0', 'R0+', 'R2_4x16', 'R3_skinny_gpd')
PROSPECTIVE_DBITNET_SPECK_MODES: tuple[RepMode, ...] = ('R0', 'R0+', 'R2', 'R3_speck_gpd')
PROSPECTIVE_DBITNET_FULL40_SKINNY_MODES: tuple[RepMode, ...] = ('R0', 'R3_skinny_gpd_flat128')
PROSPECTIVE_DBITNET_FULL40_SPECK_MODES: tuple[RepMode, ...] = ('R0',)
PROSPECTIVE_DBITNET_FULL40_SPECK_BCE_MODES: tuple[RepMode, ...] = ('R0', 'R3_speck_gpd_flat128')
_MODE_TOKENS: dict[RepMode, str] = {
    'R0': 'R0',
    'R0+': 'R0plus',
    'R1': 'R1',
    'R2': 'R2',
    'R3': 'R3',
    'R2_4x16': 'R2_4x16',
    'R2_rot4x16': 'R2_rot4x16',
    'R0+_128': 'R0plus128',
    'R2_4x32': 'R2_4x32',
    'R2_rot4x32': 'R2_rot4x32',
    'R3_speck_gpd': 'R3_speck_gpd',
    'R3_skinny_gpd': 'R3_skinny_gpd',
    'R3_skinny_gpd_flat128': 'R3_skinny_gpd_flat128',
    'R3_speck_gpd_flat128': 'R3_speck_gpd_flat128',
}


def is_mlp_method(method: str) -> bool:
    return method in MLP_METHODS


def is_dbitnet_method(method: str) -> bool:
    return method in DBITNET_METHODS


def is_dbitnet_full40_method(method: str) -> bool:
    return method in DBITNET_FULL40_METHODS


def projection_flat_for_method(method: str) -> int:
    return 1024 if method in PROSPECTIVE_LEA128_METHODS else 512


def expected_modes_for_method(method: str) -> tuple[RepMode, ...]:
    if method in PROSPECTIVE_4X16_METHODS:
        return PROSPECTIVE_4X16_MODES
    if method in PROSPECTIVE_CHAM_ROT_METHODS:
        return PROSPECTIVE_CHAM_ROT_MODES
    if method in PROSPECTIVE_LEA128_METHODS:
        return PROSPECTIVE_LEA128_MODES
    if method in PROSPECTIVE_GPD_SPECK_METHODS:
        return PROSPECTIVE_GPD_SPECK_MODES
    if method in PROSPECTIVE_GPD_SKINNY_METHODS:
        return PROSPECTIVE_GPD_SKINNY_MODES
    if method == PROSPECTIVE_DBITNET_SKINNY_METHOD:
        return PROSPECTIVE_DBITNET_SKINNY_MODES
    if method == PROSPECTIVE_DBITNET_SPECK_METHOD:
        return PROSPECTIVE_DBITNET_SPECK_MODES
    if method == PROSPECTIVE_DBITNET_FULL40_SKINNY_METHOD:
        return PROSPECTIVE_DBITNET_FULL40_SKINNY_MODES
    if method == PROSPECTIVE_DBITNET_FULL40_SPECK_METHOD:
        return PROSPECTIVE_DBITNET_FULL40_SPECK_MODES
    if method == PROSPECTIVE_DBITNET_FULL40_SPECK_BCE_METHOD:
        return PROSPECTIVE_DBITNET_FULL40_SPECK_BCE_MODES
    return MODES


CIPHER_ORDER: tuple[CipherName, ...] = (
    'PRESENT', 'SKINNY', 'SIMON', 'SIMECK', 'SPECK', 'CHAM', 'LEA',
)

# Max init_seed leaves headroom for adapter_seed = init_seed + 1000 + arm_index < 2**63.
MAX_INIT_SEED = (1 << 63) - 10_000

# Approved official stage budgets mapped to allowed (cipher, rounds) tasks.
_OFFICIAL_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    # Stage 0 screening (SKINNY r7/r8, optional SIMON r12)
    (1_000_000, 200_000, 262_144, 5, 5_000, 4_096, 3_600, 7_200): frozenset({
        ('SKINNY', 7),
        ('SKINNY', 8),
        ('SIMON', 12),
    }),
    # Stage 1 / Stage 2 main matrix
    (9_000_000, 1_000_000, 262_144, 10, 5_000, 4_096, 14_400, 28_800): frozenset({
        ('PRESENT', 7),
        ('SKINNY', 7),
        ('SKINNY', 8),
        ('SIMON', 12),
        ('SIMON', 13),
        ('SIMECK', 16),
        ('SPECK', 7),
        ('CHAM', 25),
    }),
}
_OFFICIAL_MLP_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 10, 5_000, 4_096, 14_400, 28_800): frozenset({
        ('PRESENT', 7),
        ('SKINNY', 7),
        ('SIMON', 13),
        ('SIMECK', 16),
        ('SPECK', 7),
        ('CHAM', 25),
    }),
}
_OFFICIAL_4X16_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 10, 5_000, 4_096, 14_400, 28_800): frozenset({
        ('SKINNY', 7),
        ('CHAM', 25),
    }),
}
_OFFICIAL_LEA128_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 10, 5_000, 4_096, 14_400, 28_800): frozenset({
        ('LEA', 10),
    }),
}
_OFFICIAL_GPD_SPECK_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 10, 5_000, 4_096, 14_400, 28_800): frozenset({
        ('SPECK', 7),
        ('SPECK', 8),
    }),
}
_OFFICIAL_GPD_SKINNY_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 10, 5_000, 4_096, 14_400, 28_800): frozenset({
        ('SKINNY', 7),
    }),
}
_OFFICIAL_CHAM_ROT_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 10, 5_000, 4_096, 14_400, 28_800): frozenset({
        ('CHAM', 25),
    }),
}
_OFFICIAL_DBITNET_SKINNY_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 10, 5_000, 4_096, 14_400, 28_800): frozenset({
        ('SKINNY', 7),
    }),
}
_OFFICIAL_DBITNET_SPECK_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 10, 5_000, 4_096, 14_400, 28_800): frozenset({
        ('SPECK', 7),
    }),
}
_OFFICIAL_DBITNET_FULL40_SKINNY_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 40, 5_000, 4_096, 28_800, 57_600): frozenset({
        ('SKINNY', 7),
    }),
}
_OFFICIAL_DBITNET_FULL40_SPECK_STAGE_TASKS: dict[
    tuple[int, int, int, int, int, int, int, int], frozenset[tuple[CipherName, int]]
] = {
    (9_000_000, 1_000_000, 262_144, 40, 5_000, 4_096, 28_800, 57_600): frozenset({
        ('SPECK', 7),
    }),
}
_OFFICIAL_LR = 0.001
_OFFICIAL_DBITNET_FULL40_LR = 0.002
_OFFICIAL_WD = 1e-5
_OFFICIAL_RSS = 8_589_934_592
_OFFICIAL_OUTPUT = 2_147_483_648
_OFFICIAL_CUDA = 21_474_836_480


def mode_token(mode: RepMode) -> str:
    return _MODE_TOKENS[mode]


def model_slot(cipher: str, mode: RepMode) -> str:
    return f'{cipher}-{_MODE_TOKENS[mode]}-best'


@dataclass(frozen=True)
class Task:
    cipher: CipherName
    variant: str
    family: FamilyName
    rounds: int
    difference: tuple[int, ...]
    word_bits: int


_TASK_SPECS: dict[CipherName, tuple[str, FamilyName, tuple[int, ...], tuple[int, ...], int]] = {
    'PRESENT': ('PRESENT64/80', 'SPN', (7,), (0, 0xD00000), 32),
    'SKINNY': ('SKINNY64/64', 'SPN', (7, 8), (0, 0x2000), 32),
    'SIMON': ('SIMON64/128', 'Feistel', (12, 13), (0, 0x40), 32),
    'SIMECK': ('SIMECK64/128', 'Feistel', (16,), (0, 0x40), 32),
    'SPECK': ('SPECK64/128', 'ARX', (7, 8), (0x80, 0x80000000), 32),
    'CHAM': ('CHAM64/128-80', 'ARX', (25,), (0x8000, 0x4000, 0, 0), 16),
    'LEA': ('LEA128/128', 'ARX', (10,), (0x80000000, 0x80000000, 0x80000000, 0x80000004), 32),
}


def build_task(cipher: str, rounds: int) -> Task:
    if cipher not in _TASK_SPECS or type(rounds) is not int:
        raise ValueError('INVALID_CROSS_REP_TASK')
    key: CipherName = cipher
    variant, family, allowed_rounds, difference, word_bits = _TASK_SPECS[key]
    if rounds not in allowed_rounds:
        raise ValueError('INVALID_CROSS_REP_ROUNDS')
    return Task(
        cipher=key,
        variant=variant,
        family=family,
        rounds=rounds,
        difference=difference,
        word_bits=word_bits,
    )


def _int(value: object, *, minimum: int = 1, maximum: int = (1 << 63) - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError('INVALID_CROSS_REP_INT')
    return value


def _float(value: object, *, minimum: float, maximum: float, allow_zero: bool = False) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError('INVALID_CROSS_REP_FLOAT')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('INVALID_CROSS_REP_FLOAT')
    if allow_zero:
        if not minimum <= number <= maximum:
            raise ValueError('INVALID_CROSS_REP_FLOAT')
    else:
        if not minimum < number <= maximum:
            raise ValueError('INVALID_CROSS_REP_FLOAT')
    return number


@dataclass(frozen=True)
class Config:
    method: str
    namespace: str
    cipher: CipherName
    rounds: int
    modes: tuple[RepMode, ...]
    train: int
    dev: int
    test: int
    epochs: int
    batch: int
    eval_batch: int
    init_seed: int
    sample_seed: int
    shuffle_seed: int
    lr: float
    weight_decay: float
    device: Literal['cuda:0', 'cpu']
    wall_seconds: int
    cpu_seconds: int
    rss_bytes: int
    output_bytes: int
    cuda_bytes: int

    @property
    def task(self) -> Task:
        return build_task(self.cipher, self.rounds)

    @property
    def domain(self) -> int:
        return CIPHER_ORDER.index(self.cipher)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw['modes'] = list(self.modes)
        return raw


_REQUIRED_KEYS = frozenset(field.name for field in fields(Config))


def parse(raw: object, *, allow_custom_budget: bool = False) -> Config:
    if type(raw) is not dict or raw.keys() != _REQUIRED_KEYS:
        raise ValueError('INVALID_CROSS_REP_SCHEMA')
    method = raw['method']
    namespace = raw['namespace']
    if type(method) is not str or method not in SUPPORTED_METHODS or namespace != method:
        raise ValueError('INVALID_CROSS_REP_METHOD')
    cipher = raw['cipher']
    rounds = raw['rounds']
    task = build_task(cipher, rounds)
    modes_raw = raw['modes']
    expected_modes = expected_modes_for_method(method)
    if type(modes_raw) is not list or tuple(modes_raw) != expected_modes:
        raise ValueError('INVALID_CROSS_REP_MODES')
    train = _int(raw['train'], minimum=2)
    dev = _int(raw['dev'], minimum=2)
    test = _int(raw['test'], minimum=2)
    batch = _int(raw['batch'], minimum=2)
    eval_batch = _int(raw['eval_batch'], minimum=1)
    epochs = _int(raw['epochs'], minimum=1, maximum=100)
    if train % 2 != 0 or dev % 2 != 0 or test % 2 != 0 or train % batch != 0:
        raise ValueError('INVALID_CROSS_REP_SPLITS')
    init_seed = _int(raw['init_seed'], minimum=0, maximum=MAX_INIT_SEED)
    sample_seed = _int(raw['sample_seed'], minimum=0)
    shuffle_seed = _int(raw['shuffle_seed'], minimum=0)
    lr = _float(raw['lr'], minimum=0.0, maximum=1.0, allow_zero=False)
    weight_decay = _float(raw['weight_decay'], minimum=0.0, maximum=1.0, allow_zero=True)
    device = raw['device']
    allowed_devices = ('cuda:0', 'cpu') if allow_custom_budget else ('cuda:0',)
    if type(device) is not str or device not in allowed_devices:
        raise ValueError('INVALID_CROSS_REP_DEVICE')
    wall_seconds = _int(raw['wall_seconds'], minimum=60, maximum=86400)
    cpu_seconds = _int(raw['cpu_seconds'], minimum=60, maximum=172800)
    rss_bytes = _int(raw['rss_bytes'], minimum=1 << 20)
    output_bytes = _int(raw['output_bytes'], minimum=1 << 20)
    cuda_bytes = _int(raw['cuda_bytes'], minimum=1 << 20)

    if not allow_custom_budget:
        profile = (train, dev, test, epochs, batch, eval_batch, wall_seconds, cpu_seconds)
        if method in PROSPECTIVE_4X16_METHODS:
            stage_registry = _OFFICIAL_4X16_STAGE_TASKS
        elif method in PROSPECTIVE_LEA128_METHODS:
            stage_registry = _OFFICIAL_LEA128_STAGE_TASKS
        elif method in PROSPECTIVE_GPD_SPECK_METHODS:
            stage_registry = _OFFICIAL_GPD_SPECK_STAGE_TASKS
        elif method in PROSPECTIVE_GPD_SKINNY_METHODS:
            stage_registry = _OFFICIAL_GPD_SKINNY_STAGE_TASKS
        elif method in PROSPECTIVE_CHAM_ROT_METHODS:
            stage_registry = _OFFICIAL_CHAM_ROT_STAGE_TASKS
        elif method == PROSPECTIVE_DBITNET_SKINNY_METHOD:
            stage_registry = _OFFICIAL_DBITNET_SKINNY_STAGE_TASKS
        elif method == PROSPECTIVE_DBITNET_SPECK_METHOD:
            stage_registry = _OFFICIAL_DBITNET_SPECK_STAGE_TASKS
        elif method == PROSPECTIVE_DBITNET_FULL40_SKINNY_METHOD:
            stage_registry = _OFFICIAL_DBITNET_FULL40_SKINNY_STAGE_TASKS
        elif method == PROSPECTIVE_DBITNET_FULL40_SPECK_METHOD:
            stage_registry = _OFFICIAL_DBITNET_FULL40_SPECK_STAGE_TASKS
        elif method == PROSPECTIVE_DBITNET_FULL40_SPECK_BCE_METHOD:
            stage_registry = _OFFICIAL_DBITNET_FULL40_SPECK_STAGE_TASKS
        elif method == MLP_METHOD:
            stage_registry = _OFFICIAL_MLP_STAGE_TASKS
        else:
            stage_registry = _OFFICIAL_STAGE_TASKS
        allowed_tasks = stage_registry.get(profile)
        expected_lr = (
            _OFFICIAL_DBITNET_FULL40_LR if is_dbitnet_full40_method(method) else _OFFICIAL_LR
        )
        if (allowed_tasks is None
                or (task.cipher, task.rounds) not in allowed_tasks
                or lr != expected_lr
                or weight_decay != _OFFICIAL_WD
                or rss_bytes != _OFFICIAL_RSS
                or output_bytes != _OFFICIAL_OUTPUT
                or cuda_bytes != _OFFICIAL_CUDA):
            raise ValueError('INVALID_CROSS_REP_OFFICIAL_BUDGET')

    return Config(
        method=method,
        namespace=method,
        cipher=task.cipher,
        rounds=task.rounds,
        modes=expected_modes,
        train=train,
        dev=dev,
        test=test,
        epochs=epochs,
        batch=batch,
        eval_batch=eval_batch,
        init_seed=init_seed,
        sample_seed=sample_seed,
        shuffle_seed=shuffle_seed,
        lr=lr,
        weight_decay=weight_decay,
        device=device,  # type: ignore[arg-type]
        wall_seconds=wall_seconds,
        cpu_seconds=cpu_seconds,
        rss_bytes=rss_bytes,
        output_bytes=output_bytes,
        cuda_bytes=cuda_bytes,
    )


def load_config(path: Path) -> Config:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        raise ValueError('INVALID_CROSS_REP_FILE') from None
    return parse(data)
