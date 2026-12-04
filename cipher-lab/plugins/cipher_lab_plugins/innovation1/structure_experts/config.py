"""Independent, stdlib-only fixed protocol. Parsing is not launch authorization."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import PurePath, PureWindowsPath
from typing import Any

from ..config import (
    MAX_CONFIG_BYTES,
    Optimizer,
    Recipe,
    Resources,
    Seeds,
    Task,
    Training,
    _unique,
    canonical,
    validate_run_id,
)
from ..contracts import MAX_CHECKPOINT
from ..layout_probe.config import FilePin

METHOD = 'innovation1-three-structure-experts-v1'
RUN_ID = 'innovation1-three-structure-experts-20261203-01'
NAMESPACE = 'innovation1-three-structure-experts-v1-20261203'
ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261203-three-structure-experts-01'
GPU_UUID = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
BACKEND = 'ciphers'
DEVICE = 'cuda:0'
EXPERTS = ('W', 'R', 'S')
SLOTS = ('W-best', 'R-best', 'S-best', 'router-final')
FIT_SECONDS = POSTPROCESS_SECONDS = 7200
PANEL_OVERHEAD = 1 << 20
ROW_BYTES_LIMIT = 1024
BATCH_LEDGER_ROWS = 256
RECORD_REPORT_RESERVE = 32 << 20


@dataclass(frozen=True)
class ExpertTask(Task):
    @property
    def key_bytes(self) -> int:
        return {'SPECK': 16, 'SIMON': 16, 'PRESENT': 10}[self.cipher]


TASKS = (ExpertTask('SPECK', 7, 0x0000008080000000), ExpertTask('SIMON', 13, 0x40),
         ExpertTask('PRESENT', 7, 0xD00000))


@dataclass(frozen=True)
class SourcePin:
    cipher: str
    root: str
    run_id: str
    namespace: str
    record: FilePin
    train: FilePin
    dev: FilePin
    train_digest: str
    dev_digest: str


_FOUR_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261122-four-task-single-pair-01'
_FOUR_ID = 'innovation1-four-task-single-pair-20261122-01'
_FOUR_NS = 'innovation1-four-task-single-pair-v1-20261122'
_FOUR_RECORD = FilePin(77847, '7a4a441ede8144b462cf15e5975240efd84eba1757a78f040c7eec3a3a665ddf')
SOURCES = (
    SourcePin('SPECK',
        r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01',
        'innovation1-speck64-single-pair-r7-diffalign-20261201-01',
        'innovation1-speck64-single-pair-v1-20261201-r7-diffalign',
        FilePin(38948, '9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08'),
        FilePin(153017420, '5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee'),
        FilePin(17017418, '3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533'),
        'ebd2bc6a2336feac860c3df6a21b54b356afdb69a6fa8e76e2a188ee84b664f7',
        '08054f1761aa116ce93229a286b6f0b6622ceaa2fb145f59842244e5ec8c24d8'),
    SourcePin('SIMON', _FOUR_ROOT, _FOUR_ID, _FOUR_NS, _FOUR_RECORD,
        FilePin(153014423, 'e536ccaec7b8cd6a58967e29b000d1df0a18a9919e6685b2d476278e24452459'),
        FilePin(17014421, '038c08cd6fd0a224f898df9c528ecab770b8a266cb854598e649dd024164bea3'),
        '92cf07f8039bbbb4176a5f5f0a965d7494e03dd1a67602b7652aaca44cbf7907',
        '1277f08300ff6c2c9e25d7135d80f9cf6989927101e24e9bbdee95c5e33a6578'),
    SourcePin('PRESENT', _FOUR_ROOT, _FOUR_ID, _FOUR_NS, _FOUR_RECORD,
        FilePin(153014425, '01f4afe40b0a255c89b5c90fd736fd71d60d6f791e38d45dc321510129c5c550'),
        FilePin(17014423, '41169b41eaec52327c5a8158a678468213f4e776d5931e9fbde984c853d06ff4'),
        '3a45229252972bfe61b82b1f3c9ae3e782cb0fa5ec1d1ce785cef0524a138b9f',
        'ca1d897c24addf953147c69dca992d579268bafe477d72aac1063546affe9abf'),
)


@dataclass(frozen=True)
class RouterSettings:
    steps: int = 200
    init_seed: int = 26120312
    learning_rate: float = .01
    hidden: int = 16
    parameters: int = 275
    objective: str = 'mean-task-softmax-expected-calibration-BCE'
    selection: str = 'final-step-only; strict-live-reload; stable-argmax-W-R-S'


def model_spec(expert: str) -> dict[str, Any]:
    if expert not in EXPERTS:
        raise ValueError('EXPERT_IDENTITY')
    index = EXPERTS.index(expert)
    return dict(architecture=('WordExpert', 'RotationExpert', 'NibbleExpert')[index],
        parameters=(85025, 85153, 52897)[index], mac_per_pair=(659520, 663616, 340032)[index],
        channels=(4, 8, 24)[index], positions=(32, 32, 16)[index], filters=32, depth=3,
        kernel_size=3, dense=[64, 1], flatten='position-major-channels-last', output='raw-logit',
        block='conv-BN-ReLU-conv-BN-ReLU-add; no-post-add-ReLU',
        batch_norm=dict(eps=.001, momentum=.01, affine=True, buffers='shared-across-tasks'),
        initialization='Glorot-uniform; bias0; BN-gamma1-beta0-mean0-var1')


@dataclass(frozen=True)
class ExpertsRecipe:
    method: str = METHOD
    run_id: str = RUN_ID
    namespace: str = NAMESPACE
    output_root: str = ROOT
    tasks: tuple[Task, ...] = TASKS
    training: Training = Training(epochs=10, batches_per_epoch=1600, batch_groups=5000,
                                  dev_groups=1_000_000, pairs_per_group=1)
    calibration_groups: int = 1_000_000
    optimizer: Optimizer = Optimizer(schedule='global-update-cosine')
    seeds: Seeds = Seeds(init=26120311, sample=26120321, shuffle=26120331)
    router: RouterSettings = RouterSettings()
    resources: Resources = Resources(wall_seconds=28800, cpu_seconds=115200)
    sources: tuple[SourcePin, ...] = SOURCES

    @property
    def streams(self) -> Recipe:
        # A typed stream carrier only: do not invoke the unrelated four-task validator.
        return Recipe(method=self.method, namespace=self.namespace, tasks=self.tasks,
                      training=self.training, optimizer=self.optimizer, seeds=self.seeds,
                      resources=self.resources)

    def to_dict(self) -> dict[str, Any]:
        value = json.loads(canonical(asdict(self)))
        del value['seeds']['bootstrap']
        value.update(experts_schema=1, backend=BACKEND, device=DEVICE, gpu_uuid=GPU_UUID,
            input=dict(encoding='packed-msb0-single-pair-v1', tensor='FP32[N,1,2,64]',
                       target='FP32[N,1]', key_protocol='pair-internal-same; independent-per-pair',
                       key_bits={t.cipher: t.key_bytes * 8 for t in self.tasks}),
            models=[dict(expert=e, slot=s, spec=model_spec(e))
                    for e, s in zip(EXPERTS, SLOTS[:3], strict=True)],
            initialization=dict(mode='scratch-independent-fork', fits=4, old_weights=False),
            data=dict(protocol='per-class-original-order-prefix-fit-rest-calibration',
                      source_train_groups=self.training.batch_groups
                      * self.training.batches_per_epoch + self.calibration_groups,
                      fit_groups=self.training.batch_groups * self.training.batches_per_epoch,
                      calibration_groups=self.calibration_groups, copy_source_pool=False,
                      view_order='interleave-class0-class1; uint64-big-endian-row-index-SHA256',
                      shuffle_seed=self.seeds.shuffle, replay_start_cycle_each=0),
            selection=dict(metric='equal-task-macro-dev-bce', ties='earliest',
                           interval='epoch-end', early_stopping=False, freeze='including-BN',
                           reload='strict-live-instance; no-optimizer-rewind'),
            test=dict(source='fresh-late-factory', namespace=self.namespace, domain='test',
                      pairs_each=self.training.test_groups, prior_test_reuse=False,
                      scores_each=3, after='all-reloads-freezes-router-and-saved-selections'),
            deadlines=dict(expert_seconds=FIT_SECONDS, postprocess_seconds=POSTPROCESS_SECONDS,
                           native_wall_seconds=self.resources.wall_seconds),
            criteria=dict(complementarity_bce_gain=.001, router_dev_bce_gap=.0005))
        return dict(value)


EXPERIMENT = ExpertsRecipe()


def official(recipe: ExpertsRecipe, run_id: str) -> ExpertsRecipe:
    validate_run_id(run_id)
    if (type(recipe) is not ExpertsRecipe or run_id != RUN_ID or recipe != EXPERIMENT
            or canonical(asdict(recipe)) != canonical(asdict(EXPERIMENT))
            or canonical(recipe.to_dict()) != canonical(EXPERIMENT.to_dict())):
        raise ValueError('CONFIG_EXACT')
    return EXPERIMENT


def parse_config(content: str | bytes) -> ExpertsRecipe:
    """Bounded strict JSON seam for Task3's existing load_config/check dispatch."""
    try:
        if len(content) > MAX_CONFIG_BYTES:
            raise ValueError
        if isinstance(content, bytes):
            content = content.decode('utf-8')
        if len(content.encode('utf-8')) > MAX_CONFIG_BYTES:
            raise ValueError
        raw = json.loads(content, object_pairs_hook=_unique)
        if canonical(raw) == canonical(EXPERIMENT.to_dict()):
            return official(EXPERIMENT, RUN_ID)
    except (ValueError, TypeError, RecursionError):
        pass
    raise ValueError('CONFIG_EXACT')


@dataclass(frozen=True)
class RowGeometry:
    """Only row counts may shrink; fits, batches/epoch, epochs and 200 steps cannot."""
    batch_groups: int
    dev_groups: int
    calibration_groups: int
    test_groups: int
    eval_batch_groups: int


@dataclass(frozen=True)
class FixtureRecipe(ExpertsRecipe):
    """Explicit artificial seam, never accepted by official/parse_config/launch."""


def validate_geometry(recipe: ExpertsRecipe) -> None:
    if type(recipe) is ExpertsRecipe:
        official(recipe, RUN_ID)
        return
    if type(recipe) is not FixtureRecipe:
        raise ValueError('RECIPE_SHAPE')
    tr, full = recipe.training, EXPERIMENT.training
    names = ('batch_groups', 'dev_groups', 'test_groups', 'eval_batch_groups')
    if (any(type(getattr(tr, n)) is not int or not 4 <= getattr(tr, n) <= getattr(full, n)
            or getattr(tr, n) % 4 for n in names)
            or type(recipe.calibration_groups) is not int
            or not 4 <= recipe.calibration_groups <= EXPERIMENT.calibration_groups
            or recipe.calibration_groups % 4
            or tr.test_groups % tr.eval_batch_groups  # Fresh TEST Provider uses only full chunks.
            or tr.batch_groups * tr.batches_per_epoch != 8 * tr.dev_groups
            or recipe.calibration_groups != tr.dev_groups):
        raise ValueError('RECIPE_SHAPE')
    if (all(getattr(tr, n) == getattr(full, n) for n in names)
            and recipe.calibration_groups == EXPERIMENT.calibration_groups):
        raise ValueError('RECIPE_SHAPE')
    normalized = replace(tr, **{n: getattr(full, n) for n in names})
    # Dataclass equality rejects mutable list/tuple aliases; JSON also guards numeric types.
    restored = replace(recipe, training=normalized, calibration_groups=1_000_000,
                       sources=SOURCES)
    if (restored != FixtureRecipe()
            or canonical(asdict(restored)) != canonical(asdict(EXPERIMENT))
            or canonical(restored.to_dict()) != canonical(EXPERIMENT.to_dict())):
        raise ValueError('RECIPE_SHAPE')
    if (type(recipe.sources) is not tuple or len(recipe.sources) != 3
            or any(type(pin) is not SourcePin for pin in recipe.sources)):
        raise ValueError('RECIPE_SHAPE')


def fixture_recipe(rows: RowGeometry, sources: tuple[SourcePin, ...]) -> FixtureRecipe:
    if type(rows) is not RowGeometry:
        raise ValueError('RECIPE_SHAPE')
    recipe = FixtureRecipe(training=replace(EXPERIMENT.training,
        batch_groups=rows.batch_groups, dev_groups=rows.dev_groups, test_groups=rows.test_groups,
        eval_batch_groups=rows.eval_batch_groups), calibration_groups=rows.calibration_groups,
        sources=sources)
    validate_geometry(recipe)
    return recipe


@dataclass(frozen=True)
class ExpertFitRecipe:
    """Duck-typed train_stage/runtime view; no inherited four-task validation or TEST owner."""
    recipe: ExpertsRecipe
    expert: str

    @property
    def tasks(self) -> tuple[Task, ...]:
        return self.recipe.tasks

    @property
    def training(self) -> Training:
        return self.recipe.training

    @property
    def optimizer(self) -> Optimizer:
        return self.recipe.optimizer

    @property
    def resources(self) -> Resources:
        return self.recipe.resources

    @property
    def streams(self) -> Recipe:
        return self.recipe.streams

    def to_dict(self) -> dict[str, Any]:
        return dict(method=self.recipe.method, run_id=self.recipe.run_id, expert=self.expert,
                    view_scope='expert-fit-and-dev-only', tasks=[asdict(t) for t in self.tasks],
                    training=asdict(self.training), optimizer=asdict(self.optimizer),
                    resources=asdict(self.resources), seeds=asdict(self.streams.seeds),
                    sources=[asdict(s) for s in self.recipe.sources], model=model_spec(self.expert))


def fit_recipe(recipe: ExpertsRecipe, expert: str) -> ExpertFitRecipe:
    validate_geometry(recipe)
    model_spec(expert)
    return ExpertFitRecipe(recipe, expert)


def learning_rate(recipe: ExpertsRecipe, cycle: int, task_index: int) -> float:
    """Task3 callback: u=cycle*3+task_index, not one LR repeated per task-cycle."""
    validate_geometry(recipe)
    tr = recipe.training
    if (type(cycle) is not int or not 0 <= cycle < tr.epochs * tr.batches_per_epoch
            or type(task_index) is not int or not 0 <= task_index < 3):
        raise ValueError('UPDATE_OUTSIDE_SCHEDULE')
    u = cycle * 3 + task_index
    return .001 * (.1 + .45 * (1 + math.cos(math.pi * u / 47999)))


def validate_launch(root: PurePath, gpu_uuid: str, *,
                    recipe: ExpertsRecipe = EXPERIMENT) -> None:
    official(recipe, RUN_ID)
    requested = PureWindowsPath(root)
    for pin in recipe.sources:
        source = PureWindowsPath(pin.root)
        if requested.is_relative_to(source) or source.is_relative_to(requested):
            raise ValueError('EXPERTS_SOURCE_ROOT_OVERLAP')
    if (not root.is_absolute() or '..' in root.parts or requested != PureWindowsPath(ROOT)):
        raise ValueError('EXPERTS_OUTPUT_ROOT')
    if type(gpu_uuid) is not str or gpu_uuid.casefold() != GPU_UUID.casefold():
        raise ValueError('EXPERTS_GPU_UUID')


def estimate(recipe: ExpertsRecipe) -> dict[str, int]:
    validate_geometry(recipe)
    tr = recipe.training
    cycles = tr.epochs * tr.batches_per_epoch
    updates_each = 3 * cycles
    updates = 3 * updates_each
    train = updates * tr.batch_groups
    dev = 9 * tr.epochs * tr.dev_groups
    calibration = 9 * recipe.calibration_groups
    test = 9 * tr.test_groups
    expert_rows = train + dev + calibration + test
    router_rows = 3 * recipe.router.steps + 3
    payloads = 3 * tr.epochs * ((3 * tr.batches_per_epoch + BATCH_LEDGER_ROWS - 1)
                              // BATCH_LEDGER_ROWS)
    ledger = updates * ROW_BYTES_LIMIT + 2 * payloads
    panels = 3 * (tr.test_groups * 41 + PANEL_OVERHEAD)  # input/label + 3 float64 columns
    return dict(fits=4, expert_fits=3, router_fits=1, initializations=4,
        optimizer_constructors=4, retries=0, cycles=cycles, expert_updates_each=updates_each,
        expert_optimizer_updates=updates, router_optimizer_updates=recipe.router.steps,
        optimizer_updates=updates + recipe.router.steps, train_rows=train, dev_rows=dev,
        calibration_forward_rows=calibration, test_forward_rows=test,
        expert_forward_rows=expert_rows, router_forward_rows=router_rows,
        forward_rows=expert_rows + router_rows, real_blocks=6 * tr.test_groups, null_words=0,
        fresh_pool_real_blocks=0, test_real_blocks=6 * tr.test_groups,
        source_train_rows_each=tr.batch_groups * tr.batches_per_epoch + recipe.calibration_groups,
        fixed_train_rows_each=tr.batch_groups * tr.batches_per_epoch,
        fixed_dev_rows_each=tr.dev_groups, calibration_rows_each=recipe.calibration_groups,
        test_rows_each=tr.test_groups, dev_tail_rows=tr.dev_groups % tr.eval_batch_groups,
        batch_payloads=payloads, batch_ledger_bound_bytes=ledger, panel_bound_bytes=panels,
        artifact_peak_bound_bytes=panels + ledger + 5 * MAX_CHECKPOINT + RECORD_REPORT_RESERVE)
