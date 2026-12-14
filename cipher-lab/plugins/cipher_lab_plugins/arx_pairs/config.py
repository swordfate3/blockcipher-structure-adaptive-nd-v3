"""Static future capability, not authorization; no scientific dependencies."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

METHOD = 'arx-pairs-src-v1'
GIFT_METHOD = 'gift64-spn-pair-src-v1'
GiftMode = Literal['gift-row', 'gift-permutation']
GIFT_MODES: tuple[GiftMode, ...] = ('gift-row', 'gift-permutation')
LED_METHOD = 'led-spn-pair-src-v1'
LED_MODES: tuple[Literal['row', 'column'], ...] = ('row', 'column')
CARD_METHOD = 'card-m-pairs-src-v1'
RESNET_METHOD = 'lea-resnet-pairs-src-v1'
CHAM_RESNET_METHOD = 'cham-resnet-pairs-src-v1'
SPN_RESNET_METHOD = 'spn-resnet-pairs-src-v1'
FEISTEL_RESNET_METHOD = 'feistel-resnet-pairs-src-v1'
FEISTEL_TRIPLE_METHOD = 'feistel-triple-src-v1'
SPECK_RESNET_METHOD = 'speck-resnet-pairs-src-v1'
PUBLIC_RELATIONS_METHOD = 'public-relations-resnet-src-v1'
TYPED_RELATIONS_METHOD = 'public-relations-resnet-src-v2'
LOCAL_STRUCTURAL_METHOD = 'local-structural-spn-src-v1'
WORD_CAPACITY_SPECK_METHOD = 'word-capacity-speck-src-v1'
WORD_CAPACITY_SKINNY_METHOD = 'word-capacity-skinny-src-v1'
SPECK_STRUCTURE_CAPACITY_METHOD = 'speck-structure-capacity-src-v1'
SPECK_GENERIC_CAPACITY_METHOD = 'speck-generic-capacity-src-v1'
SIMON_STRUCTURE_CAPACITY_METHOD = 'simon-structure-capacity-src-v1'
SIMON_GENERIC_CAPACITY_METHOD = 'simon-generic-capacity-src-v1'
SPECK_RAW_CAPACITY_MODES = ('speck-structure', 'speck-generic-word')
SPECK_CAPACITY_MODES = ('capacity', *SPECK_RAW_CAPACITY_MODES)
SIMON_CAPACITY_MODES: tuple[Literal['simon-structure', 'simon-generic-word'], ...] = (
    'simon-structure', 'simon-generic-word')
SpnPairMode = Literal['skinny-row', 'skinny-column', 'present-row', 'present-permutation']
SPN_PAIR_MODES: tuple[SpnPairMode, ...] = (
    'skinny-row', 'skinny-column', 'present-row', 'present-permutation')
SPN_PAIR_METHODS = {f'spn-pair-{mode}-src-v1': mode for mode in SPN_PAIR_MODES}
SPN_SOURCE_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261127-four-task-card-10m-01'
SPN_SOURCE_ID = 'innovation1-four-task-card-10m-20261127-01'
SPN_SOURCE_SHA256 = 'c6dc5c505530a8621cbf7b97dc780d62810d75b0f642309db2bbe4ecdb9f85f7'
RawCapacityMode = SpnPairMode | Literal['raw', 'window', 'structure', 'word', 'speck-structure',
                          'speck-generic-word', 'simon-structure', 'simon-generic-word']
RAW_CAPACITY_METHODS: dict[str, RawCapacityMode] = {
    **SPN_PAIR_METHODS,
    'raw-capacity-resnet-src-v1': 'raw',
    'window-capacity-resnet-src-v1': 'window',
    'structure-capacity-resnet-src-v1': 'structure',
    WORD_CAPACITY_SKINNY_METHOD: 'word',
    SPECK_STRUCTURE_CAPACITY_METHOD: 'speck-structure',
    SPECK_GENERIC_CAPACITY_METHOD: 'speck-generic-word',
    SIMON_STRUCTURE_CAPACITY_METHOD: 'simon-structure',
    SIMON_GENERIC_CAPACITY_METHOD: 'simon-generic-word',
}
# Published Feistel r13 panel pins. Keep the static recipe and the reader on the same pins.
SINGLE_PAIR_ARCHIVE_ID = 'innovation1-four-task-single-pair-20261122-01'
SIMON_PANEL_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261122-four-task-single-pair-01'
SIMON_PANEL_PINS = {
    'train': (153014423, 'e536ccaec7b8cd6a58967e29b000d1df0a18a9919e6685b2d476278e24452459'),
    'dev': (17014421, '038c08cd6fd0a224f898df9c528ecab770b8a266cb854598e649dd024164bea3'),
    'test': (6568696, 'c5718a6bfe1bd1f3488d91ad419ab3c8177fc47c8e1eaf162e6b1ca788f4da83'),
}
RAW_CAPACITY_METHOD = 'raw-capacity-resnet-src-v1'
LOCAL_STRUCTURAL_MODES: tuple[Literal['legacy', 'structural', 'miswired'], ...] = (
    'legacy', 'structural', 'miswired')
LOCAL_FIT_WALL_SECONDS, LOCAL_FIT_CPU_SECONDS = 28800, 57600
SPECK_CURRICULUM_METHOD = 'speck-resnet-curriculum-src-v1'
BACKSTEP_RESNET_METHOD = 'skinny-backstep-resnet-pairs-src-v1'
MODES: tuple[Literal['generic', 'wired'], ...] = ('generic', 'wired')


@dataclass(frozen=True)
class Task:
    cipher: Literal['SPECK', 'LEA', 'CHAM', 'LED', 'GIFT64', 'PRESENT', 'SKINNY', 'SIMON', 'SIMECK']
    variant: str
    rounds: int
    difference: tuple[int, ...]
    word_bits: int


TASKS = (
    Task('SPECK', 'SPECK64/128', 7, (0x80, 0x80000000), 32),
    Task('LEA', 'LEA128/128', 10, (0x80000000, 0x80000000, 0x80000000, 0x80000004), 32),
    Task('CHAM', 'CHAM64/128-80', 25, (0x8000, 0x4000, 0, 0), 16),
)


GIFT_TASK = Task('GIFT64', 'GIFT64/128', 5, (0, 0, 0, 1), 16)
LED_TASK = Task('LED', 'LED64/128', 4, (0, 0, 0, 0x2000), 16)
PRESENT_TASK = Task('PRESENT', 'PRESENT64/80', 7, (0, 0xD00000), 32)
SKINNY_TASK = Task('SKINNY', 'SKINNY64/64', 8, (0, 0x2000), 32)
SIMON_TASK = Task('SIMON', 'SIMON64/128', 13, (0, 0x40), 32)
SPN_PAIR_TASKS = {'skinny-row': SKINNY_TASK, 'skinny-column': SKINNY_TASK,
                  'present-row': PRESENT_TASK, 'present-permutation': PRESENT_TASK}
TYPED_TASKS = (TASKS[0], PRESENT_TASK, SKINNY_TASK)


def _simon_panels() -> dict[str, dict[str, str | int]]:
    return {split: dict(root=SIMON_PANEL_ROOT, run_id=SINGLE_PAIR_ARCHIVE_ID,
                        bytes=size, sha256=digest)
            for split, (size, digest) in SIMON_PANEL_PINS.items()}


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
    lea_rounds: int | None = None
    led_rounds: int | None = None
    led_difference: tuple[int, ...] | None = None

    source_root: str | None = None
    source_run_id: str | None = None
    source_run_sha256: str | None = None

    @property
    def capacity_mode(self) -> RawCapacityMode | Literal['capacity'] | None:
        """The capacity-control arm encoded by the method."""
        if self.method == WORD_CAPACITY_SPECK_METHOD:
            return 'capacity'
        # Equality scan, not a mapping lookup: an unhashable str subclass must reach the
        # same rejection path the old tuple whitelist used.
        for name, arm in RAW_CAPACITY_METHODS.items():
            if self.method == name:
                return arm
        return None

    @property
    def modes(self) -> tuple[GiftMode | RawCapacityMode | Literal[
            'generic', 'wired', 'card', 'resnet', 'relation', 'miswired', 'legacy', 'structural',
            'capacity', 'row', 'column', 'A', 'B', 'C'], ...]:
        if self.method == FEISTEL_TRIPLE_METHOD:
            return ('A', 'B', 'C')
        if self.method == GIFT_METHOD:
            return GIFT_MODES
        if self.method == LED_METHOD:
            return LED_MODES
        arm = self.capacity_mode
        if arm is not None:
            return (arm,)
        if self.method == LOCAL_STRUCTURAL_METHOD:
            return LOCAL_STRUCTURAL_MODES
        if self.method in (PUBLIC_RELATIONS_METHOD, TYPED_RELATIONS_METHOD):
            return ('raw', 'relation', 'miswired')
        if self.method in (RESNET_METHOD, CHAM_RESNET_METHOD, SPN_RESNET_METHOD,
                           BACKSTEP_RESNET_METHOD, FEISTEL_RESNET_METHOD, SPECK_RESNET_METHOD,
                           SPECK_CURRICULUM_METHOD):
            return ('resnet',)
        return ('card',) if self.method == CARD_METHOD else MODES

    @property
    def tasks(self) -> tuple[Task, ...]:
        if self.method == GIFT_METHOD:
            return (GIFT_TASK,)
        if self.method == LED_METHOD:
            return (LED_TASK,)
        arm = self.capacity_mode
        if arm in SPN_PAIR_MODES:
            task = SPN_PAIR_TASKS[arm]
            if self.ciphers != (task.cipher,):
                raise ValueError('INVALID_CONFIG')
            return (task,)
        if arm in SPECK_CAPACITY_MODES:
            if self.ciphers != ('SPECK',):
                raise ValueError('INVALID_CONFIG')
            return (TASKS[0],)
        if arm in SIMON_CAPACITY_MODES:
            if self.ciphers != ('SIMON',):
                raise ValueError('INVALID_CONFIG')
            return (SIMON_TASK,)
        if arm is not None:
            if self.ciphers != ('SKINNY',):
                raise ValueError('INVALID_CONFIG')
            return (SKINNY_TASK,)
        if self.method == PUBLIC_RELATIONS_METHOD:
            return (TASKS[0],)
        if self.method in (TYPED_RELATIONS_METHOD, LOCAL_STRUCTURAL_METHOD):
            allowed = TYPED_TASKS if self.method == TYPED_RELATIONS_METHOD else (
                PRESENT_TASK, SKINNY_TASK)
            for task in allowed:
                if self.ciphers == (task.cipher,):
                    return (task,)
            raise ValueError('INVALID_CONFIG')
        if self.method == SPECK_CURRICULUM_METHOD:
            return tuple(Task('SPECK', 'SPECK64/128', r, (0x80, 0x80000000), 32)
                         for r in range(4, 9))
        if self.method == SPECK_RESNET_METHOD:
            return (Task('SPECK', 'SPECK64/128', 8, (0x80, 0x80000000), 32),)
        if self.method in (FEISTEL_RESNET_METHOD, FEISTEL_TRIPLE_METHOD):
            if self.ciphers not in (('SIMON',), ('SIMECK',)):
                raise ValueError('INVALID_CONFIG')
            return (SIMON_TASK,) if (
                self.ciphers == ('SIMON',)) else (
                    Task('SIMECK', 'SIMECK64/128', 16, (0, 0x40), 32),)
        if self.method in (SPN_RESNET_METHOD, BACKSTEP_RESNET_METHOD):
            return (PRESENT_TASK if self.ciphers == ('PRESENT',) else SKINNY_TASK,)
        if self.method in (CARD_METHOD, RESNET_METHOD):
            lea = TASKS[1]
            tasks = [Task(lea.cipher, lea.variant,
                          lea.rounds if self.lea_rounds is None else self.lea_rounds,
                          lea.difference, lea.word_bits)] if 'LEA' in self.ciphers else []
            if 'LED' in self.ciphers:
                if self.led_rounds is None or self.led_difference is None:
                    raise ValueError('INVALID_CONFIG')
                tasks.append(Task('LED', 'LED64/128', self.led_rounds, self.led_difference, 16))
            return tuple(tasks)
        return tuple(task for task in TASKS if task.cipher in self.ciphers)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if self.ciphers == ('SPECK', 'LEA', 'CHAM'):
            del value['ciphers']  # Preserve the original default saved recipe.
        for name in ('lea_rounds', 'led_rounds', 'led_difference',
                     'source_root', 'source_run_id', 'source_run_sha256'):
            if value[name] is None:
                del value[name]
        if self.capacity_mode in SIMON_CAPACITY_MODES:
            value['panels'] = _simon_panels()
        return {**value, 'tasks': [asdict(task) for task in self.tasks], 'modes': list(self.modes)}


@dataclass(frozen=True)
class GiftConfig(Config):
    gift_rounds: int = GIFT_TASK.rounds
    gift_difference: tuple[int, ...] = GIFT_TASK.difference


GIFT_CONFIG = GiftConfig(method=GIFT_METHOD, namespace=GIFT_METHOD, ciphers=('GIFT64',),
    train=9_000_000, dev=1_000_000, test=262_144, epochs=20, batch=5000, eval_batch=512,
    init_seed=26121341, sample_seed=26121452, shuffle_seed=26121343,
    wall_seconds=21600, cpu_seconds=43200)


LED_CONFIG = Config(method=LED_METHOD, namespace=LED_METHOD, ciphers=('LED',),
    led_rounds=LED_TASK.rounds, led_difference=LED_TASK.difference,
    train=9_000_000, dev=1_000_000, test=262_144, epochs=20, batch=5000, eval_batch=512,
    init_seed=26121341, sample_seed=26121442, shuffle_seed=26121343,
    wall_seconds=21600, cpu_seconds=43200)


FEISTEL_CONFIGS = tuple(Config(method=FEISTEL_TRIPLE_METHOD, namespace=FEISTEL_TRIPLE_METHOD,
    ciphers=(cipher,), train=9_000_000, dev=1_000_000, batch=5000,
    init_seed=26121461, sample_seed=26111742, shuffle_seed=26121463,
    wall_seconds=7200, cpu_seconds=14400, source_root=SPN_SOURCE_ROOT,
    source_run_id=SPN_SOURCE_ID, source_run_sha256=SPN_SOURCE_SHA256)
    for cipher in ('SIMECK', 'SIMON'))


def parse(value: object) -> Config:
    config_fields = {f.name for f in fields(Config)}
    if not isinstance(value, dict):
        raise ValueError('INVALID_CONFIG')
    method = value.get('method', METHOD)
    if method == FEISTEL_TRIPLE_METHOD:
        for candidate in FEISTEL_CONFIGS:
            expected = {k: v for k, v in asdict(candidate).items() if v is not None}
            if json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True):
                return candidate
        raise ValueError('INVALID_CONFIG')
    if method in (LED_METHOD, GIFT_METHOD):
        fixed = GIFT_CONFIG if method == GIFT_METHOD else LED_CONFIG
        expected = {k: v for k, v in asdict(fixed).items() if v is not None}
        if json.dumps(value, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError('INVALID_CONFIG')
        return fixed
    simon_capacity = any(method == name for name in (
        SIMON_STRUCTURE_CAPACITY_METHOD, SIMON_GENERIC_CAPACITY_METHOD))
    if simon_capacity and 'panels' in value:
        panels = value['panels']
        if (panels != _simon_panels()
                or any(type(pin['bytes']) is not int for pin in panels.values())):
            raise ValueError('INVALID_CONFIG')
        value = {k: v for k, v in value.items() if k != 'panels'}
    if set(value) - config_fields:
        raise ValueError('INVALID_CONFIG')
    # Equality-based capacity detection: a set-like mapping lookup would raise TypeError
    # for unhashable str subclasses where the old tuple whitelist raised ValueError, and
    # would also miss UserString, which the old equality checks accepted.
    speck_capacity = any(method == name for name in (
        WORD_CAPACITY_SPECK_METHOD, SPECK_STRUCTURE_CAPACITY_METHOD,
        SPECK_GENERIC_CAPACITY_METHOD))
    paired = next((mode for name, mode in SPN_PAIR_METHODS.items() if method == name), None)
    if paired is not None:
        cipher = SPN_PAIR_TASKS[paired].cipher
        if (value.get('ciphers') not in ([cipher], (cipher,))
                or value.get('source_root') != SPN_SOURCE_ROOT
                or value.get('source_run_id') != SPN_SOURCE_ID
                or value.get('source_run_sha256') != SPN_SOURCE_SHA256):
            raise ValueError('INVALID_CONFIG')
    skinny_capacity = paired is None and not (speck_capacity or simon_capacity) and any(
        method == name for name in RAW_CAPACITY_METHODS)
    capacity = speck_capacity or skinny_capacity or simon_capacity or paired is not None
    if skinny_capacity and value.get('ciphers') not in (['SKINNY'], ('SKINNY',)):
        raise ValueError('INVALID_CONFIG')
    local = method == LOCAL_STRUCTURAL_METHOD
    if (local or capacity) and set(value) != config_fields - {
            'lea_rounds', 'led_rounds', 'led_difference'}:
        raise ValueError('INVALID_CONFIG')
    card = method == CARD_METHOD
    resnet = method == RESNET_METHOD
    cham = method == CHAM_RESNET_METHOD
    backstep = method == BACKSTEP_RESNET_METHOD
    spn = method == SPN_RESNET_METHOD or backstep or local or skinny_capacity or paired is not None
    feistel = method == FEISTEL_RESNET_METHOD or simon_capacity
    speck = speck_capacity or any(method == name for name in (
        SPECK_RESNET_METHOD, SPECK_CURRICULUM_METHOD, PUBLIC_RELATIONS_METHOD))
    typed = method == TYPED_RELATIONS_METHOD
    names = (tuple(t.cipher for t in TYPED_TASKS) if typed else
             ('SPECK',) if speck else ('SIMON',) if simon_capacity else
             ('SIMON', 'SIMECK') if feistel else
             ('SKINNY',) if backstep else ('PRESENT', 'SKINNY') if spn else
             ('CHAM',) if cham else ('LEA',) if resnet else
             ('LEA', 'LED') if card else tuple(t.cipher for t in TASKS))
    ciphers = value.get('ciphers', None if card or resnet or cham or spn or feistel or speck
                        or typed else names)
    if (typed and (not isinstance(ciphers, (list, tuple)) or len(ciphers) != 1)
            or (spn and ciphers not in (['PRESENT'], ['SKINNY'], ('PRESENT',), ('SKINNY',)))
            or (feistel and ciphers not in (['SIMON'], ['SIMECK'], ('SIMON',), ('SIMECK',)))):
        raise ValueError('INVALID_CONFIG')
    if (cham or speck or typed) and {'lea_rounds', 'led_rounds', 'led_difference'} & value.keys():
        raise ValueError('INVALID_CONFIG')
    sources = tuple(value.get(k) for k in ('source_root', 'source_run_id', 'source_run_sha256'))
    if resnet or cham or spn or feistel or speck or typed:
        root, run_id, digest = sources
        if (not isinstance(root, str) or not root.strip()
                or not isinstance(run_id, str)
                or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', run_id) is None
                or not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None
                or (resnet and (type(value.get('lea_rounds')) is not int
                                or value['lea_rounds'] != 10))):
            raise ValueError('INVALID_CONFIG')
    elif any(v is not None for v in sources):
        raise ValueError('INVALID_CONFIG')
    if (not isinstance(ciphers, (list, tuple)) or not ciphers
            or any(not isinstance(name, str) for name in ciphers)
            or tuple(ciphers) != tuple(name for name in names if name in ciphers)):
        raise ValueError('INVALID_CONFIG')
    lea_rounds = value.get('lea_rounds')
    if lea_rounds is not None and (
            not (card or resnet) or 'LEA' not in ciphers or type(lea_rounds) is not int
            or lea_rounds not in (10, 11)):
        raise ValueError('INVALID_CONFIG')
    rounds, difference = value.get('led_rounds'), value.get('led_difference')
    if card and 'LED' in ciphers:
        if (type(rounds) is not int or not 1 <= rounds <= 48
                or not isinstance(difference, (list, tuple)) or len(difference) != 4
                or any(type(word) is not int or not 0 <= word <= 65535 for word in difference)
                or not any(difference)):
            raise ValueError('INVALID_CONFIG')
        difference = tuple(difference)
    elif rounds is not None or difference is not None:
        raise ValueError('INVALID_CONFIG')
    config = Config(**{**value, 'ciphers': tuple(ciphers), 'led_difference': difference})
    for name in ('train', 'dev', 'test', 'batch', 'eval_batch', 'epochs', 'rss_bytes',
                 'output_bytes', 'cuda_bytes', 'init_seed', 'sample_seed', 'shuffle_seed'):
        v = getattr(config, name)
        if type(v) is not int or not (0 if name.endswith('_seed') else 1) <= v <= 2**63-1:
            raise ValueError('INVALID_CONFIG')
    if (any(getattr(config, s) % 2 for s in ('train', 'dev', 'test'))
            or config.train % config.batch or config.epochs > 100000
            or config.epochs * (config.train // config.batch) < 2
            or not any(config.method == name for name in (
                METHOD, CARD_METHOD, RESNET_METHOD, SPN_RESNET_METHOD,
                BACKSTEP_RESNET_METHOD, FEISTEL_RESNET_METHOD,
                CHAM_RESNET_METHOD, SPECK_RESNET_METHOD,
                SPECK_CURRICULUM_METHOD, PUBLIC_RELATIONS_METHOD,
                TYPED_RELATIONS_METHOD, LOCAL_STRUCTURAL_METHOD,
                WORD_CAPACITY_SPECK_METHOD, *RAW_CAPACITY_METHODS))
            or config.namespace != config.method
            or config.device not in ('cpu', 'cuda:0')):
        raise ValueError('INVALID_CONFIG')
    for name in ('lr', 'wall_seconds', 'cpu_seconds'):
        v = getattr(config, name)
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError('INVALID_CONFIG')
    if config.lr > 1:
        raise ValueError('INVALID_CONFIG')
    if config.method in (PUBLIC_RELATIONS_METHOD, TYPED_RELATIONS_METHOD) and (
            (typed and config.device != 'cuda:0')
            or (not typed and config.ciphers != ('SPECK',))
            or (config.train, config.dev, config.test) != (9_000_000, 1_000_000, 262_144)
            or (config.epochs, config.batch, config.eval_batch) != (10, 5000, 512)
            or (config.init_seed, config.sample_seed, config.shuffle_seed)
                != (26111741, 26111742, 26111743)
            or config.lr != .001
            or (config.wall_seconds, config.cpu_seconds) != (10800, 21600)
            or (config.rss_bytes, config.output_bytes, config.cuda_bytes)
                != (8 * 1024**3, 2 * 1024**3, 20 * 1024**3)):
        raise ValueError('INVALID_CONFIG')
    if (local or capacity) and (
            config.device != 'cuda:0'
            or (config.train, config.dev, config.test) != (9_000_000, 1_000_000, 262_144)
            or (config.epochs, config.batch, config.eval_batch)
                != (10 if speck_capacity or simon_capacity else 20, 5000, 512)
            or (config.init_seed, config.sample_seed, config.shuffle_seed)
                != ((26121341, 26111742, 26121343) if paired else (26111741, 26111742, 26111743))
            or config.lr != .001
            or (config.wall_seconds, config.cpu_seconds)
                != ((10200, 20400) if paired else (86400, 172800))
            or (config.rss_bytes, config.output_bytes, config.cuda_bytes)
                != (8 * 1024**3, 2 * 1024**3, 20 * 1024**3)):
        raise ValueError('INVALID_CONFIG')
    return config
