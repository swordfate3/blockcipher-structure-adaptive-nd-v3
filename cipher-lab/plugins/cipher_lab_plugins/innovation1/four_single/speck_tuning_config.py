"""Fixed SPECK tuning recipe, source identities, and static bounds."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import PurePath, PureWindowsPath
from typing import Any

from ..config import (
    Optimizer,
    Recipe,
    Resources,
    Task,
    Training,
    canonical,
    validate_run_id,
)
from ..contracts import MAX_CHECKPOINT
from ..layout_probe.config import FilePin
from ..present_neighborhood.config import GPU_UUID
from ..single_train.config import estimate as geometry_estimate
from .config import (
    BATCH_LEDGER_ROWS,
    FOUR_SINGLE,
    PANEL_OVERHEAD,
    RECORD_REPORT_RESERVE,
    ROW_BYTES_LIMIT,
    FourSingleRecipe,
)
from .speck_config import (
    SPECK_R7_DIFFALIGN,
    SpeckPoolSource,
    SpeckRecipe,
    expected_tables,
)

METHOD = 'innovation1-speck64-r6-r7-tuning-v1'
RUN_ID = 'innovation1-speck64-r6-r7-tuning-20261202-01'
NAMESPACE = 'innovation1-speck64-r6-r7-tuning-v1-20261202'
ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261202-speck64-r6-r7-tuning-01'
SCREEN_EPOCHS = 6
HORIZON_EPOCHS = 16
SCREEN_SECONDS = 3300
FINAL_SECONDS = 9600
SCREEN_MIN_REMAINING_SECONDS = 13200
FINAL_MIN_REMAINING_SECONDS = 9900
FINAL_KEY = 'final'
FOREACH: None = None
FUSED: None = None


@dataclass(frozen=True)
class SpeckWeightSource:
    root: str = r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-r5-r7-20epoch-01'
    run_id: str = 'innovation1-speck64-r5-r7-20epoch-20261201-01'
    source_commit: str = 'fcbedff95eec608d25c470a9569fdf24e9dc1536'
    record: FilePin = FilePin(146598,
        '41a0419892287c5257f998d48308a83446b8164cd39e099ace6a516a5863e2bc')
    checkpoint: FilePin = FilePin(4421741,
        '8b04ae0dcc9af2ec51c69a9051c98a47aeb2d625d7e3c8c2c9187a06651159bd')
    checkpoint_ref: str = 'model/M-r6-best.pt'
    checkpoint_slot: str = 'M-r6-best'
    checkpoint_schema: int = 2
    checkpoint_family: str = 'speck64-curriculum-M'
    best_epoch: int = 6
    best_local_updates: int = 10800
    best_global_updates: int = 46800
    best_dev_bce: float = 0.23678025895517982
    stage_end_local_updates: int = 36000
    stage_end_global_updates: int = 72000


def _optimizer_dict(optimizer: Optimizer) -> dict[str, Any]:
    value = asdict(optimizer)
    value.update(betas=list(optimizer.betas), foreach=FOREACH, fused=FUSED)
    return value


@dataclass(frozen=True)
class FitSpec:
    key: str
    optimizer: Optimizer
    epochs: int
    horizon_epochs: int = HORIZON_EPOCHS

    @property
    def checkpoint_slot(self) -> str:
        return f'M-{self.key}-best'

    def to_dict(self) -> dict[str, Any]:
        _validate_fit(self)
        return dict(key=self.key, epochs=self.epochs, horizon_epochs=self.horizon_epochs,
                    checkpoint_slot=self.checkpoint_slot, optimizer=_optimizer_dict(self.optimizer))


_DOSES = (
    ('adam-lr1e4', 1e-4, 1e-5, 0.0125, 0.1),
    ('adam-lr3e4', 3e-4, 3e-5, 0.004166666666666667, 0.03333333333333333),
    ('adam-lr1e3', 1e-3, 1e-4, 0.00125, 0.01),
)
LR_CANDIDATES: tuple[FitSpec, ...] = tuple(
    FitSpec(key, replace(Optimizer(), lr_max=peak, lr_min=floor), SCREEN_EPOCHS)
    for key, peak, floor, _, _ in _DOSES
)
_OPTIMIZER_CANDIDATES = {
    peak: (
        FitSpec('amsgrad', replace(adam.optimizer, amsgrad=True), SCREEN_EPOCHS),
        FitSpec('adamw-mild', replace(adam.optimizer, name='AdamW', weight_decay=mild), SCREEN_EPOCHS),
        FitSpec('adamw-strong', replace(adam.optimizer, name='AdamW', weight_decay=strong), SCREEN_EPOCHS),
    )
    for (_, peak, _, mild, strong), adam in zip(_DOSES, LR_CANDIDATES, strict=True)
}
_REGISTERED_OPTIMIZERS = {
    (key, epochs, fit.optimizer): fit.optimizer
    for adam in LR_CANDIDATES
    for fit in (adam, *_OPTIMIZER_CANDIDATES[adam.optimizer.lr_max])
    for key, epochs in ((fit.key, fit.epochs), (FINAL_KEY, HORIZON_EPOCHS))
}
_OPTIMIZER_TYPES = tuple((f.name, type(getattr(LR_CANDIDATES[0].optimizer, f.name)))
                         for f in fields(Optimizer))


def optimizer_candidates(peak: float) -> tuple[FitSpec, ...]:
    if type(peak) is not float or peak not in _OPTIMIZER_CANDIDATES:
        raise ValueError('FIT_PEAK')
    return _OPTIMIZER_CANDIDATES[peak]


def _validate_fit(fit: FitSpec, *, screen_only: bool = False) -> None:
    # Dataclass equality alone accepts type aliases such as False == 0.0.
    if (type(fit) is not FitSpec or type(fit.key) is not str
            or type(fit.horizon_epochs) is not int or fit.horizon_epochs != HORIZON_EPOCHS
            or type(fit.epochs) is not int or type(fit.optimizer) is not Optimizer
            or any(type(getattr(fit.optimizer, name)) is not kind for name, kind in _OPTIMIZER_TYPES)
            or any(type(beta) is not float for beta in fit.optimizer.betas)):
        raise ValueError('FIT_IDENTITY')
    if screen_only and fit.key == FINAL_KEY:
        raise ValueError('FIT_IDENTITY')
    registered = _REGISTERED_OPTIMIZERS.get((fit.key, fit.epochs, fit.optimizer))
    if registered is None:
        raise ValueError('FIT_IDENTITY')
    # Equality treats signed zeros alike. Only the canonical optimizer encoding is registered.
    if (fit.optimizer is not registered
            and canonical(_optimizer_dict(fit.optimizer)) != canonical(_optimizer_dict(registered))):
        raise ValueError('FIT_IDENTITY')


def final_fit(winner: FitSpec) -> FitSpec:
    _validate_fit(winner, screen_only=True)
    return replace(winner, key=FINAL_KEY, epochs=HORIZON_EPOCHS)


@dataclass(frozen=True)
class SpeckTuningRecipe(FourSingleRecipe):
    method: str = METHOD
    namespace: str = NAMESPACE
    run_id: str = RUN_ID
    output_root: str = ROOT
    tasks: tuple[Task, ...] = SPECK_R7_DIFFALIGN.tasks
    training: Training = replace(FOUR_SINGLE.training, epochs=HORIZON_EPOCHS)
    resources: Resources = replace(FOUR_SINGLE.resources, wall_seconds=28800)
    skinny_source: None = None
    pool_source: SpeckPoolSource = SpeckPoolSource()
    weight_source: SpeckWeightSource = SpeckWeightSource()

    @property
    def reuse_pool(self) -> bool:
        return True

    def to_dict(self) -> dict[str, Any]:
        value = self._common_dict()
        del value['model']['skinny_nibble']
        del value['optimizer']
        value['selection'].update(metric='speck-dev-bce', across_fits='earliest-in-execution-order',
            test='only-final-after-persisted-strict-live-reload')
        historical_namespace = SPECK_R7_DIFFALIGN.namespace
        value.update(tuning_schema=1, output_root=self.output_root, gpu_uuid=GPU_UUID,
            weight_source=asdict(self.weight_source),
            data={'SPECK': dict(protocol='reuse-fixed-stratified-90-10-v1',
                namespace=historical_namespace, shuffle_namespace=historical_namespace,
                shuffle_seed=self.streams.seeds.shuffle, source=asdict(self.pool_source),
                key_protocol='one-independent-128-bit-key-per-pair')},
            test=dict(fit=FINAL_KEY, namespace=self.namespace, domain='test', source='fresh'),
            routing=dict(mode='fixed', weights={'word': .5, 'nibble': .5}, read_tables=expected_tables()),
            lr_candidates=[fit.to_dict() for fit in LR_CANDIDATES],
            optimizer_candidates=[dict(peak=fit.optimizer.lr_max,
                fits=[candidate.to_dict() for candidate in optimizer_candidates(fit.optimizer.lr_max)])
                for fit in LR_CANDIDATES],
            final=dict(key=FINAL_KEY, epochs=HORIZON_EPOCHS, horizon_epochs=HORIZON_EPOCHS,
                checkpoint_slot=SLOTS[-1], optimizer_from='best-of-six-screens'),
            deadlines=dict(screen_seconds=SCREEN_SECONDS, final_seconds=FINAL_SECONDS,
                screen_min_remaining_seconds=SCREEN_MIN_REMAINING_SECONDS,
                final_min_remaining_seconds=FINAL_MIN_REMAINING_SECONDS))
        return value


TUNING = SpeckTuningRecipe()
_FIRST_PEAK = LR_CANDIDATES[0].optimizer.lr_max
SLOTS = tuple(fit.checkpoint_slot for fit in (*LR_CANDIDATES, *optimizer_candidates(_FIRST_PEAK))) + (
    final_fit(LR_CANDIDATES[0]).checkpoint_slot,)


@dataclass(frozen=True)
class TuningFitRecipe(SpeckRecipe):
    """Private TRAIN/DEV replay and optimizer view for one registered fit."""

    fit: FitSpec = field(kw_only=True)

    @property
    def streams(self) -> Recipe:
        _validate_fit(self.fit)
        if type(self.training.epochs) is not int or self.training.epochs != self.fit.epochs:
            raise ValueError('FIT_EPOCHS')
        return replace(super().streams, training=self.training, optimizer=self.fit.optimizer)

    def to_dict(self) -> dict[str, Any]:
        optimizer = self.streams.optimizer
        value = super().to_dict()
        data = value['data']['SPECK']
        data.pop('test_domain', None)
        data.pop('test_namespace', None)
        del value['selection']['test']
        value.update(fit_key=self.fit.key, horizon_epochs=self.fit.horizon_epochs,
                     checkpoint_slot=self.fit.checkpoint_slot, optimizer=_optimizer_dict(optimizer),
                     view_scope='train-dev-only', test_owner='outer-tuning-run')
        return value


def official(recipe: SpeckTuningRecipe, run_id: str) -> SpeckTuningRecipe:
    validate_run_id(run_id)
    if (type(recipe) is not SpeckTuningRecipe or run_id != RUN_ID or recipe != TUNING
            or canonical(recipe.to_dict()) != canonical(TUNING.to_dict())):
        raise ValueError('CONFIG_EXACT')
    return TUNING


_GEOMETRY = ('batches_per_epoch', 'batch_groups', 'dev_groups', 'test_groups', 'eval_batch_groups')


def _validate_geometry(recipe: SpeckTuningRecipe) -> None:
    tr = recipe.training
    maxima = TUNING.training
    if any(type(getattr(tr, name)) is not int or not 1 <= getattr(tr, name) <= getattr(maxima, name)
           for name in _GEOMETRY):
        raise ValueError('RECIPE_SHAPE')
    normalized = replace(tr, **{name: getattr(maxima, name) for name in _GEOMETRY})
    official(replace(recipe, training=normalized), RUN_ID)
    geometry_estimate(recipe)


def fit_recipe(recipe: SpeckTuningRecipe, fit: FitSpec) -> TuningFitRecipe:
    _validate_fit(fit)
    _validate_geometry(recipe)
    return TuningFitRecipe(method=recipe.method, namespace=SPECK_R7_DIFFALIGN.namespace,
        run_id=recipe.run_id, output_root=recipe.output_root, tasks=recipe.tasks,
        training=replace(recipe.training, epochs=fit.epochs), resources=recipe.resources,
        pool_source=recipe.pool_source, fit=fit)


def learning_rate(fit: FitSpec, cycle: int, *, batches_per_epoch: int = 1800) -> float:
    """Fit-local cosine with a 16-epoch horizon and a separate execution limit."""
    _validate_fit(fit)
    if (type(batches_per_epoch) is not int or not 1 <= batches_per_epoch <= TUNING.training.batches_per_epoch
            or type(cycle) is not int or not 0 <= cycle < fit.epochs * batches_per_epoch):
        raise ValueError('FIT_CYCLE')
    end = fit.horizon_epochs * batches_per_epoch - 1
    return fit.optimizer.lr_max * (0.1 + 0.45 * (1 + math.cos(math.pi * cycle / end)))


def validate_launch(root: PurePath, gpu_uuid: str, *, recipe: SpeckTuningRecipe = TUNING) -> None:
    official(recipe, RUN_ID)
    requested = PureWindowsPath(root)
    for source_root in (recipe.pool_source.root, recipe.weight_source.root):
        source = PureWindowsPath(source_root)
        if requested.is_relative_to(source) or source.is_relative_to(requested):
            raise ValueError('TUNING_SOURCE_ROOT_OVERLAP')
    if not root.is_absolute() or requested != PureWindowsPath(ROOT) or '..' in root.parts:
        raise ValueError('TUNING_OUTPUT_ROOT')
    if type(gpu_uuid) is not str or gpu_uuid.casefold() != GPU_UUID.casefold():
        raise ValueError('TUNING_GPU_UUID')


def estimate(recipe: SpeckTuningRecipe) -> dict[str, int]:
    _validate_geometry(recipe)
    tr = recipe.training
    screen_fits = len(SLOTS) - 1
    epochs = screen_fits * SCREEN_EPOCHS + HORIZON_EPOCHS
    updates = epochs * tr.batches_per_epoch
    train = updates * tr.batch_groups
    dev = epochs * tr.dev_groups
    test = tr.test_groups
    batches = epochs * ((tr.batches_per_epoch + BATCH_LEDGER_ROWS - 1) // BATCH_LEDGER_ROWS)
    ledger = updates * ROW_BYTES_LIMIT + batches * 2
    panels = test * 25 + PANEL_OVERHEAD
    return dict(fits=len(SLOTS), screen_fits=screen_fits, epochs=epochs,
        initializations=len(SLOTS), optimizer_constructors=len(SLOTS), retries=0,
        optimizer_updates=updates, screen_updates_each=SCREEN_EPOCHS * tr.batches_per_epoch,
        final_updates=HORIZON_EPOCHS * tr.batches_per_epoch, train_rows=train, dev_rows=dev,
        test_rows=test, fixed_train_rows_each=tr.batches_per_epoch * tr.batch_groups,
        fixed_dev_rows_each=tr.dev_groups, dev_tail_rows=tr.dev_groups % tr.eval_batch_groups,
        forward_rows=train + dev + test, fresh_pool_real_blocks=0, test_real_blocks=2 * test,
        real_blocks=2 * test, null_words=0, batch_payloads=batches, expected_payloads=batches + len(SLOTS) + 1,
        panel_bound_bytes=panels, batch_ledger_bound_bytes=ledger,
        artifact_peak_bound_bytes=panels + ledger + (len(SLOTS) + 1) * MAX_CHECKPOINT + RECORD_REPORT_RESERVE)
