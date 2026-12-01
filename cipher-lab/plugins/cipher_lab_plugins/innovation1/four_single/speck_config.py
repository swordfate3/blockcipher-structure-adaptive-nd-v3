"""Pinned fresh SPECK64/128 single-pair contract. Static checks need only stdlib."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import PurePath, PureWindowsPath
from typing import Any

from cipher_lab.representations.speck import SPECK_WORD_SHA256

from ..config import Resources, Task, Training, canonical
from ..layout_probe.config import FilePin, PoolSource
from ..present_neighborhood.config import GPU_UUID
from ..present_neighborhood.layout import DEFAULT_SHA256
from .config import FOUR_SINGLE, FourSingleRecipe

METHOD = 'innovation1-speck64-single-pair-v1'
RUN_ID = 'innovation1-speck64-single-pair-20261130-01'
ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-01'
NAMESPACE = 'innovation1-speck64-single-pair-v1-20261130'
WORD_BUFFER = 'speck_word'
NIBBLE_BUFFER = 'shared.stems.nibble.indices'


@dataclass(frozen=True)
class SpeckTask(Task):
    @property
    def key_bytes(self) -> int:
        return 16


TASK = SpeckTask('SPECK', 6, 0x0000008000000000)


def expected_tables() -> dict[str, dict[str, dict[str, str]]]:
    return {'SPECK': {'word': dict(buffer=WORD_BUFFER, sha256=SPECK_WORD_SHA256),
                      'nibble': dict(buffer=NIBBLE_BUFFER, sha256=DEFAULT_SHA256)}}


@dataclass(frozen=True)
class SpeckPoolSource:
    root: str = r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01'
    run_id: str = 'innovation1-speck64-single-pair-r7-diffalign-20261201-01'
    record: FilePin = FilePin(38948,
        '9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08')
    train: FilePin = FilePin(153017420,
        '5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee')
    dev: FilePin = FilePin(17017418,
        '3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533')
    train_digest: str = 'ebd2bc6a2336feac860c3df6a21b54b356afdb69a6fa8e76e2a188ee84b664f7'
    dev_digest: str = '08054f1761aa116ce93229a286b6f0b6622ceaa2fb145f59842244e5ec8c24d8'


@dataclass(frozen=True)
class SpeckRecipe(FourSingleRecipe):
    method: str = METHOD
    namespace: str = NAMESPACE
    run_id: str = RUN_ID
    tasks: tuple[Task, ...] = (TASK,)
    output_root: str = ROOT
    training: Training = replace(FOUR_SINGLE.training, batches_per_epoch=180, dev_groups=100_000)
    resources: Resources = replace(FOUR_SINGLE.resources, wall_seconds=3600)
    skinny_source: PoolSource | None = None
    pool_source: SpeckPoolSource | None = None

    @property
    def reuse_pool(self) -> bool:
        return self.pool_source is not None

    def to_dict(self) -> dict[str, Any]:
        value = self._common_dict()
        del value['model']['skinny_nibble']
        value['selection']['metric'] = 'speck-dev-bce'
        value.update(output_root=self.output_root, gpu_uuid=GPU_UUID,
                     data={'SPECK': dict(protocol='fresh-fixed-stratified-90-10-v1',
                                         namespace=self.namespace, test_domain='test',
                                         key_protocol='one-independent-128-bit-key-per-pair')},
                     routing=dict(mode='fixed', weights={'word': .5, 'nibble': .5},
                                  read_tables=expected_tables()))
        if self.pool_source is not None:
            value['data']['SPECK'].update(
                protocol='reuse-fixed-stratified-90-10-v1', source=asdict(self.pool_source),
                namespace=SPECK_R7_DIFFALIGN.namespace,
                shuffle_namespace=SPECK_R7_DIFFALIGN.namespace,
                shuffle_seed=self.streams.seeds.shuffle, test_namespace=self.namespace)
        return value


SPECK = SpeckRecipe()
SPECK_RECIPES = (SPECK, *(
    replace(SPECK, tasks=(replace(TASK, rounds=rounds),),
            namespace=f'{NAMESPACE}-r{rounds}',
            run_id=f'innovation1-speck64-single-pair-r{rounds}-20261130-01',
            output_root=rf'G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r{rounds}-01')
    for rounds in (8, 9)
))

SPECK_R8_10M = replace(
    SPECK_RECIPES[1], namespace=f'{NAMESPACE}-r8-10m',
    run_id='innovation1-speck64-single-pair-r8-10m-20261130-01',
    output_root=r'G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-10m-01',
    training=FOUR_SINGLE.training, resources=replace(SPECK.resources, wall_seconds=8400),
)
SPECK_R8_DIFFALIGN = replace(
    SPECK_R8_10M, tasks=(replace(SPECK_R8_10M.tasks[0], difference=0x0000008080000000),),
    namespace=f'{NAMESPACE}-r8-diffalign',
    run_id='innovation1-speck64-single-pair-r8-diffalign-20261130-01',
    output_root=r'G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-diffalign-01',
)
SPECK_R7_DIFFALIGN = replace(
    SPECK_R8_DIFFALIGN, tasks=(replace(SPECK_R8_DIFFALIGN.tasks[0], rounds=7),),
    namespace='innovation1-speck64-single-pair-v1-20261201-r7-diffalign',
    run_id='innovation1-speck64-single-pair-r7-diffalign-20261201-01',
    output_root=r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01',
)
SPECK_R7_40EPOCH = replace(
    SPECK_R7_DIFFALIGN,
    namespace='innovation1-speck64-single-pair-v1-20261201-r7-40epoch',
    run_id='innovation1-speck64-single-pair-r7-40epoch-20261201-01',
    output_root=r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-40epoch-01',
    training=replace(SPECK_R7_DIFFALIGN.training, epochs=40),
    resources=replace(SPECK_R7_DIFFALIGN.resources, wall_seconds=28800),
    pool_source=SpeckPoolSource(),
)
SPECK_RECIPES += (SPECK_R8_10M, SPECK_R8_DIFFALIGN, SPECK_R7_DIFFALIGN, SPECK_R7_40EPOCH)


def official(recipe: SpeckRecipe, run_id: str) -> SpeckRecipe:
    for expected in SPECK_RECIPES:
        if (type(recipe) is SpeckRecipe and run_id == expected.run_id and recipe == expected
                and canonical(recipe.to_dict()) == canonical(expected.to_dict())):
            return expected
    raise ValueError('CONFIG_EXACT')


def validate_launch(root: PurePath, gpu_uuid: str, *, recipe: SpeckRecipe = SPECK) -> None:
    if not root.is_absolute() or PureWindowsPath(root) != PureWindowsPath(recipe.output_root):
        raise ValueError('SPECK_OUTPUT_ROOT')
    if gpu_uuid.casefold() != GPU_UUID.casefold():
        raise ValueError('SPECK_GPU_UUID')
