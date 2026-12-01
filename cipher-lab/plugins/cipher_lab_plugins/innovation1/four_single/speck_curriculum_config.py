"""One frozen SPECK 5→6→7 chain. Stdlib-only, never a launch authorization."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import PurePath, PureWindowsPath
from typing import Any, Literal, cast

from ..config import Resources, Task, Training, canonical, validate_run_id
from ..contracts import MAX_CHECKPOINT
from ..present_neighborhood.config import GPU_UUID
from .config import (
    BATCH_LEDGER_ROWS,
    FOUR_SINGLE,
    PANEL_OVERHEAD,
    RECORD_REPORT_RESERVE,
    ROW_BYTES_LIMIT,
    FourSingleRecipe,
)
from .speck_config import SPECK_R7_DIFFALIGN, SpeckPoolSource, SpeckRecipe, expected_tables

METHOD = 'innovation1-speck64-curriculum-v1'
RUN_ID = 'innovation1-speck64-r5-r7-20epoch-20261201-01'
NAMESPACE = 'innovation1-speck64-curriculum-v1-20261201-r5-r7-20epoch'
ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-r5-r7-20epoch-01'
SLOTS = ('M-r5-best', 'M-r6-best', 'M-best')
PROGRESS_LIMIT = 96 * 1024
StageKey = Literal['r5', 'r6', 'r7']


@dataclass(frozen=True)
class SpeckStage:
    key: StageKey
    task: Task
    namespace: str
    shuffle_namespace: str
    checkpoint_slot: str


STAGES = tuple(SpeckStage(cast(StageKey, key), replace(SPECK_R7_DIFFALIGN.tasks[0], rounds=rounds),
                         ns, ns, slot)
               for key, rounds, ns, slot in (
                   ('r5', 5, NAMESPACE + '-r5', SLOTS[0]),
                   ('r6', 6, NAMESPACE + '-r6', SLOTS[1]),
                   ('r7', 7, SPECK_R7_DIFFALIGN.namespace, SLOTS[2])))


@dataclass(frozen=True)
class SpeckCurriculumRecipe(FourSingleRecipe):
    method: str = METHOD
    namespace: str = NAMESPACE
    run_id: str = RUN_ID
    output_root: str = ROOT
    tasks: tuple[Task, ...] = SPECK_R7_DIFFALIGN.tasks
    training: Training = replace(FOUR_SINGLE.training, epochs=20)
    resources: Resources = replace(FOUR_SINGLE.resources, wall_seconds=43200)
    skinny_source: None = None
    pool_source: SpeckPoolSource = SpeckPoolSource()
    stages: tuple[SpeckStage, ...] = STAGES

    def to_dict(self) -> dict[str, Any]:
        value = self._common_dict()
        del value['model']['skinny_nibble']
        value['optimizer']['schedule_scope'] = 'stage-local-cycle-0-to-35999-restart'
        value['selection'].update(metric='stage-local-speck-dev-bce',
            test='only-r7-after-persisted-strict-live-reload',
            transition='stage-best-weights-with-stage-end-live-Adam')
        data = {}
        for stage in self.stages:
            entry: dict[str, Any] = dict(protocol='fresh-fixed-stratified-90-10-v1',
                namespace=stage.namespace, shuffle_namespace=stage.shuffle_namespace,
                shuffle_seed=self.streams.seeds.shuffle,
                key_protocol='one-independent-128-bit-key-per-pair')
            if stage.key == 'r7':
                entry.update(protocol='reuse-fixed-stratified-90-10-v1',
                             source=asdict(self.pool_source))
            data[stage.key] = entry
        value.update(curriculum_schema=1, stages=[asdict(s) for s in self.stages],
            output_root=self.output_root, gpu_uuid=GPU_UUID, data=data,
            test=dict(stage='r7', namespace=self.namespace, domain='test', source='fresh'),
            routing=dict(mode='fixed', weights={'word': .5, 'nibble': .5},
                         read_tables=expected_tables()))
        return value


CURRICULUM = SpeckCurriculumRecipe()


def official(recipe: SpeckCurriculumRecipe, run_id: str) -> SpeckCurriculumRecipe:
    validate_run_id(run_id)
    if (type(recipe) is not SpeckCurriculumRecipe or run_id != RUN_ID or recipe != CURRICULUM
            or canonical(recipe.to_dict()) != canonical(CURRICULUM.to_dict())):
        raise ValueError('CONFIG_EXACT')
    return CURRICULUM


def stage_recipe(recipe: SpeckCurriculumRecipe, stage: SpeckStage) -> SpeckRecipe:
    """Private data/replay view, never admitted as an independent CLI candidate."""
    if stage not in recipe.stages:
        raise ValueError('STAGE_IDENTITY')
    return SpeckRecipe(namespace=stage.namespace, run_id=recipe.run_id,
                       output_root=recipe.output_root, tasks=(stage.task,),
                       training=recipe.training, resources=recipe.resources,
                       pool_source=recipe.pool_source if stage.key == 'r7' else None)


def validate_launch(root: PurePath, gpu_uuid: str, *,
                    recipe: SpeckCurriculumRecipe = CURRICULUM) -> None:
    requested, source = PureWindowsPath(root), PureWindowsPath(recipe.pool_source.root)
    if requested.is_relative_to(source) or source.is_relative_to(requested):
        raise ValueError('POOL_ROOT_OVERLAP')
    if (not root.is_absolute() or requested != PureWindowsPath(recipe.output_root)
            or '..' in root.parts):
        raise ValueError('CURRICULUM_OUTPUT_ROOT')
    if gpu_uuid.casefold() != GPU_UUID.casefold():
        raise ValueError('CURRICULUM_GPU_UUID')


def estimate(recipe: SpeckCurriculumRecipe) -> dict[str, int]:
    from ..single_train.config import estimate as geometry_estimate

    if (type(recipe) is not SpeckCurriculumRecipe or recipe.stages != STAGES
            or recipe.tasks != CURRICULUM.tasks or recipe.skinny_source is not None):
        raise ValueError('POOL_RECIPE')
    # Geometry may be scaled only by direct artificial fixtures; official() remains exact.
    n = geometry_estimate(stage_recipe(recipe, recipe.stages[0]))
    tr, cycles = recipe.training, n['cycles']
    updates = 3 * cycles
    panels = 2 * n['pool_groups'] * 17 + tr.test_groups * 25 + 5 * PANEL_OVERHEAD
    ledger = updates * ROW_BYTES_LIMIT + (updates // BATCH_LEDGER_ROWS + 3 * tr.epochs) * 2
    batches = 3 * tr.epochs * ((tr.batches_per_epoch + BATCH_LEDGER_ROWS - 1) // BATCH_LEDGER_ROWS)
    fresh, test = 4 * n['pool_groups'], 2 * tr.test_groups
    return dict(fits=1, stage_fits=3, initializations=1, adam_constructors=1, retries=0,
        cycles=cycles, optimizer_updates=updates, updates_each=cycles,
        train_rows=3 * n['train_groups'], fixed_train_rows_each=n['train_groups_per_epoch'],
        fixed_dev_rows_each=tr.dev_groups, test_rows_each=tr.test_groups,
        dev_tail_rows=tr.dev_groups % tr.eval_batch_groups,
        fresh_pool_real_blocks=fresh, test_real_blocks=test, real_blocks=fresh + test,
        null_words=0, forward_rows=3 * (n['train_groups'] + tr.epochs * tr.dev_groups)
        + tr.test_groups, panel_bound_bytes=panels, batch_ledger_bound_bytes=ledger,
        batch_payloads=batches, expected_payloads=batches + 8,
        artifact_peak_bound_bytes=panels + ledger + 4 * MAX_CHECKPOINT + RECORD_REPORT_RESERVE)
