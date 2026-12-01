"""Pinned fresh SPECK64/128 single-pair contract. Static checks need only stdlib."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import PurePath, PureWindowsPath
from typing import Any

from cipher_lab.representations.speck import SPECK_WORD_SHA256

from ..config import Resources, Task, Training, canonical
from ..layout_probe.config import PoolSource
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
class SpeckRecipe(FourSingleRecipe):
    method: str = METHOD
    namespace: str = NAMESPACE
    run_id: str = RUN_ID
    tasks: tuple[Task, ...] = (TASK,)
    output_root: str = ROOT
    training: Training = replace(FOUR_SINGLE.training, batches_per_epoch=180, dev_groups=100_000)
    resources: Resources = replace(FOUR_SINGLE.resources, wall_seconds=3600)
    skinny_source: PoolSource | None = None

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
SPECK_RECIPES += (SPECK_R8_10M, SPECK_R8_DIFFALIGN, SPECK_R7_DIFFALIGN)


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
