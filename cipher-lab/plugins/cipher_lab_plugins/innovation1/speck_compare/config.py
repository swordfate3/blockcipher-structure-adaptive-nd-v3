"""Strict stdlib-only contract for the fixed scratch M → ResNet comparison."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import PurePath, PureWindowsPath
from typing import Any

from ..config import Recipe, Resources, Task, Training, canonical, validate_run_id
from ..contracts import MAX_CHECKPOINT
from ..four_single.config import (
    BATCH_LEDGER_ROWS,
    FOUR_SINGLE,
    PANEL_OVERHEAD,
    RECORD_REPORT_RESERVE,
    ROW_BYTES_LIMIT,
    FourSingleRecipe,
)
from ..four_single.speck_config import (
    SPECK_R7_DIFFALIGN,
    SpeckPoolSource,
    SpeckRecipe,
    expected_tables,
)
from ..present_neighborhood.config import GPU_UUID
from ..single_train.config import estimate as geometry_estimate

METHOD = 'innovation1-speck64-r7-matched-resnet-v1'
RUN_ID = 'innovation1-speck64-r7-matched-resnet-20261203-01'
NAMESPACE = 'innovation1-speck64-r7-matched-resnet-v1-20261203'
ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261203-speck64-r7-matched-resnet-01'
ARMS = ('M', 'ResNet')
SLOTS = ('M-best', 'ResNet-best')
FIT_SECONDS = 10800


def model_spec(arm: str) -> dict[str, Any]:
    if arm == 'M':
        spec = SPECK_R7_DIFFALIGN.to_dict()['model']
        return dict(spec, architecture='SpeckM', initialization='existing-shared-M',
            routing=dict(word=.5, nibble=.5), read_tables=expected_tables(),
            unused_branches='retained-unfrozen', zero_relation_projection='retained-executed')
    if arm == 'ResNet':
        return dict(architecture='author-resnet-connected-v1', parameters=85025,
            input='N,1,2,64 -> N,4,32; C0L,C0R,C1L,C1R; MSB-first',
            filters=32, depth=3, kernel_size=3, conv_bias=True, dense_bias=True,
            block='conv-BN-ReLU-conv-BN-ReLU-add; no-post-add-ReLU',
            flatten='position-major-channels-last', dense=[64, 1], output='logits',
            batch_norm=dict(eps=.001, momentum=.01, affine=True, running_buffers='learned'),
            initialization='Glorot-uniform; bias0; BN-gamma1-beta0-mean0-var1',
            upstream_commit='4ada48d3db3d1351ed26a157bac16f6a601e03b7',
            connected_dense_note=(
                'only the final ds branch is connected; not two serial Dense layers'))
    raise ValueError('COMPARE_ARM')


@dataclass(frozen=True)
class CompareRecipe(FourSingleRecipe):
    method: str = METHOD
    namespace: str = NAMESPACE
    run_id: str = RUN_ID
    output_root: str = ROOT
    tasks: tuple[Task, ...] = SPECK_R7_DIFFALIGN.tasks
    training: Training = FOUR_SINGLE.training
    resources: Resources = replace(FOUR_SINGLE.resources, wall_seconds=28800)
    skinny_source: None = None
    pool_source: SpeckPoolSource = SpeckPoolSource()

    @property
    def reuse_pool(self) -> bool:
        return True

    @property
    def streams(self) -> Recipe:
        return replace(super().streams, training=self.training)

    def to_dict(self) -> dict[str, Any]:
        value = self._common_dict()
        del value['model']
        historical = SPECK_R7_DIFFALIGN.namespace
        value['selection'].update(metric='per-model-full-dev-bce',
            test='after-two-complete-fits-and-two-persisted-strict-live-best-reloads')
        value.update(compare_schema=1, output_root=self.output_root, gpu_uuid=GPU_UUID,
            models=[dict(arm=arm, slot=slot, spec=model_spec(arm))
                    for arm, slot in zip(ARMS, SLOTS, strict=True)],
            initialization=dict(mode='scratch-each', seed=self.streams.seeds.init,
                fits=2, initializations=2, optimizer_constructors=2, old_weights=False),
            data={'SPECK': dict(protocol='reuse-fixed-stratified-90-10-v1',
                namespace=historical, shuffle_namespace=historical,
                shuffle_seed=self.streams.seeds.shuffle, replay_start_cycle_each=0,
                source=asdict(self.pool_source),
                key_protocol='one-independent-128-bit-key-per-pair')},
            test=dict(source='fresh', namespace=self.namespace, domain='test',
                shared=True, pairs=self.training.test_groups, prior_test_reuse=False,
                scores_each=1),
            deadlines=dict(fit_seconds=FIT_SECONDS,
                           native_wall_seconds=self.resources.wall_seconds))
        return value


COMPARE = CompareRecipe()


@dataclass(frozen=True)
class CompareFitRecipe(SpeckRecipe):
    """Historical replay identity, never the owner of fresh TEST."""

    arm: str = 'M'

    @property
    def streams(self) -> Recipe:
        return replace(super().streams, training=self.training)

    def to_dict(self) -> dict[str, Any]:
        value = super().to_dict()
        for key in ('test_domain', 'test_namespace'):
            value['data']['SPECK'].pop(key, None)
        del value['selection']['test']
        value.update(arm=self.arm, view_scope='train-dev-only', test_owner='outer-compare-run',
                     model=model_spec(self.arm))
        return value


def official(recipe: CompareRecipe, run_id: str) -> CompareRecipe:
    validate_run_id(run_id)
    if (type(recipe) is not CompareRecipe or run_id != RUN_ID or recipe != COMPARE
            or canonical(recipe.to_dict()) != canonical(COMPARE.to_dict())):
        raise ValueError('CONFIG_EXACT')
    return COMPARE


_GEOMETRY = ('batches_per_epoch', 'batch_groups', 'dev_groups', 'test_groups', 'eval_batch_groups')


def validate_geometry(recipe: CompareRecipe) -> None:
    """Direct artificial tests may scale rows, not fit count/epochs/semantics."""
    tr, maxima = recipe.training, COMPARE.training
    if any(type(getattr(tr, name)) is not int or not 1 <= getattr(tr, name) <= getattr(maxima, name)
           for name in _GEOMETRY):
        raise ValueError('RECIPE_SHAPE')
    normalized = replace(tr, **{name: getattr(maxima, name) for name in _GEOMETRY})
    official(replace(recipe, training=normalized), RUN_ID)
    geometry_estimate(recipe)


def fit_recipe(recipe: CompareRecipe, arm: str) -> CompareFitRecipe:
    model_spec(arm)
    validate_geometry(recipe)
    return CompareFitRecipe(method=recipe.method, namespace=SPECK_R7_DIFFALIGN.namespace,
        run_id=recipe.run_id, output_root=recipe.output_root, tasks=recipe.tasks,
        training=recipe.training, resources=recipe.resources,
        pool_source=recipe.pool_source, arm=arm)


def validate_launch(root: PurePath, gpu_uuid: str, *, recipe: CompareRecipe = COMPARE) -> None:
    official(recipe, RUN_ID)
    requested, source = PureWindowsPath(root), PureWindowsPath(recipe.pool_source.root)
    if requested.is_relative_to(source) or source.is_relative_to(requested):
        raise ValueError('COMPARE_SOURCE_ROOT_OVERLAP')
    if not root.is_absolute() or requested != PureWindowsPath(ROOT) or '..' in root.parts:
        raise ValueError('COMPARE_OUTPUT_ROOT')
    if type(gpu_uuid) is not str or gpu_uuid.casefold() != GPU_UUID.casefold():
        raise ValueError('COMPARE_GPU_UUID')


def estimate(recipe: CompareRecipe) -> dict[str, int]:
    validate_geometry(recipe)
    tr = recipe.training
    epochs = 2 * tr.epochs
    updates = epochs * tr.batches_per_epoch
    train, dev, test = updates * tr.batch_groups, epochs * tr.dev_groups, tr.test_groups
    batches = epochs * ((tr.batches_per_epoch + BATCH_LEDGER_ROWS - 1) // BATCH_LEDGER_ROWS)
    ledger = updates * ROW_BYTES_LIMIT + 2 * batches
    panel = test * 33 + PANEL_OVERHEAD  # one input/labels, two float64 logits
    return dict(fits=2, epochs=epochs, initializations=2, optimizer_constructors=2, retries=0,
        optimizer_updates=updates, updates_each=updates // 2, train_rows=train, dev_rows=dev,
        test_rows_each=test, fixed_train_rows_each=tr.batches_per_epoch * tr.batch_groups,
        fixed_dev_rows_each=tr.dev_groups, dev_tail_rows=tr.dev_groups % tr.eval_batch_groups,
        forward_rows=train + dev + 2 * test, real_blocks=2 * test, null_words=0,
        fresh_pool_real_blocks=0, test_real_blocks=2 * test, batch_payloads=batches,
        expected_payloads=batches + 3, panel_bound_bytes=panel, batch_ledger_bound_bytes=ledger,
        artifact_peak_bound_bytes=panel + ledger + 3 * MAX_CHECKPOINT + RECORD_REPORT_RESERVE)
