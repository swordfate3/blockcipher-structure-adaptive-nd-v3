"""Finite r5/r6/r7 JSON binding and lazy inputs; r8 composes the existing binder.

No training, source writes, source weights or low-round TEST access. Fixed native
sibling roots only; reparse/known aliases rejected, not a general SUBST sandbox.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
from cipher_lab_plugins.innovation1.checkpoint import canonical
from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_DIFFALIGN
from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import CURRICULUM
from cipher_lab_plugins.innovation1.layout_probe.config import FilePin
from cipher_lab_plugins.innovation1.layout_probe.reuse import MAX_METADATA, _pinned
from cipher_lab_plugins.innovation1.source import no_reparse
from numpy.typing import NDArray

from cipher_lab.artifacts import _decode, _encode, _validate

from .config import SPECK_CURRICULUM_METHOD, SPECK_RESNET_METHOD, Config
from .saved_spn import (
    SpnSavedPanels,
    _artifact,
    _check,
    _require,
    _root,
    decode_panel,
)

R56_ID = 'innovation1-speck64-r5-r7-20epoch-20261201-01'
R56_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-r5-r7-20epoch-01'
R56_PIN = FilePin(146598, '41a0419892287c5257f998d48308a83446b8164cd39e099ace6a516a5863e2bc')
R7_ID = 'innovation1-speck64-single-pair-r7-diffalign-20261201-01'
R7_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01'
R7_PIN = FilePin(38948, '9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08')
R5_TRAIN = FilePin(
    153020750, 'fabea37f00e4918854fb5fc41e72ae8b8d2eb2a36c9eef87eb5dfb702001ef16')
R5_DEV = FilePin(17020748, '8a9901a2b4462c6280d4f568b0f60540bb27d239bdab7781d6f4d3895121b944')
R6_TRAIN = FilePin(
    153020750, '383c2556f2577282185f2dcf809eeb8fa27a9a31a69113e9e063d72c4fbaa594')
R6_DEV = FilePin(17020748, 'a20acf23685e23db98022028abc893b62d855bd72429414e46f070546d65d037')
R7_TRAIN = FilePin(
    153017420, '5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee')
R7_DEV = FilePin(17017418, '3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533')


def _destination(roots: tuple[Path, ...], destination: Path, run_id: str) -> None:
    """Reject lexical / stat-known aliases before JSON or destination claim."""
    targets = (destination, *(no_reparse(destination / kind / run_id)
                             for kind in ('data', 'models', 'result')))
    if run_id.casefold() in (R56_ID.casefold(), R7_ID.casefold()):
        raise ValueError('SOURCE_DESTINATION_ALIAS')
    for root in roots:
        for target in targets:
            if root == target or root in target.parents or target in root.parents:
                raise ValueError('SOURCE_DESTINATION_ALIAS')
            pairs = [(root, ancestor) for ancestor in (target, *target.parents)]
            pairs.extend((ancestor, target) for ancestor in root.parents)
            for left, right in pairs:
                try:
                    alias = left.samefile(right)
                except FileNotFoundError:
                    continue
                if alias:
                    raise ValueError('SOURCE_DESTINATION_ALIAS')


@dataclass(frozen=True)
class CurriculumPanels:
    records: tuple[tuple[Path, str], ...]
    refs: dict[tuple[int, str], tuple[Path, FilePin, int, str]]
    r8: SpnSavedPanels
    _reuse_json: str

    @property
    def reuse(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self._reuse_json))

    @classmethod
    def bind(cls, config: Config, destination_root: Path,
             destination_id: str) -> CurriculumPanels:
        _require(config.method == SPECK_CURRICULUM_METHOD and config.ciphers == ('SPECK',))
        roots = (_root(R56_ROOT), _root(R7_ROOT))
        destination = no_reparse(destination_root)
        _destination(roots, destination, destination_id)
        # Scratch identity is ONLY a view for the original input binder, never a run.
        scratch = replace(config, method=SPECK_RESNET_METHOD, namespace=SPECK_RESNET_METHOD)
        r8 = SpnSavedPanels.bind(scratch, destination_root, destination_id)
        refs: dict[tuple[int, str], tuple[Path, FilePin, int, str]] = {}
        records = []
        stages: dict[str, Any] = {}
        for root, run_id, record_pin, method, rounds in (
            (roots[0], R56_ID, R56_PIN, 'innovation1-speck64-curriculum-v1', (5, 6)),
            (roots[1], R7_ID, R7_PIN, 'innovation1-speck64-single-pair-v1', (7,)),
        ):
            # The r5/r6 record has stage-local pools, no top-level pool_status.
            # Read JSON only, not read_saved (which would open historical binaries).
            with _pinned(no_reparse(root / 'data' / run_id / 'run.json'), record_pin,
                         1 << 20, _check) as stream:
                content = stream.read()
            record = cast(dict[str, Any], _validate(_decode(content), run_id))
            recipe, summary = record['recipe'], record['summary']
            expected_recipe = CURRICULUM if rounds == (5, 6) else SPECK_R7_DIFFALIGN
            _require(content == _encode(record)
                     and canonical(recipe) == canonical(expected_recipe.to_dict())
                     and record['status'] == 'SUCCEEDED' and recipe['method'] == method
                     and recipe['run_id'] == run_id and recipe['backend'] == 'ciphers'
                     and summary['method'] == method and summary['backend_identity'] == 'ciphers'
                     and summary['synthetic'] is False and summary['scientific_validation'] is False
                     and summary['reason'] == 'COMPLETE'
                     and (rounds == (5, 6) or summary['pool_status'] == 'READY'))
            training = recipe['training']
            _require(training['pairs_per_group'] == 1 and (config.train, config.dev) == (
                training['batch_groups'] * training['batches_per_epoch'], training['dev_groups']))
            records.append((root, run_id))
            for r in rounds:
                key = f'r{r}'
                task = dict(cipher='SPECK', rounds=r, difference=551903297536)
                stage = (next((s for s in recipe['stages'] if s['key'] == key), None)
                         if r < 7 else None)
                if r < 7:
                    _require(stage is not None and stage['task'] == task)
                    pools = summary.get('progress', {}).get('stages', {}).get(key)
                    _require(isinstance(pools, dict) and pools.get('rounds') == r
                             and pools.get('status') == 'COMPLETE'
                             and isinstance(pools.get('pools'), dict))
                    pools = pools['pools']
                else:
                    _require(recipe['tasks'] == [task])
                    pools = summary.get('pools', {}).get('SPECK')
                    _require(isinstance(pools, dict))
                data = recipe['data'][key if r < 7 else 'SPECK']
                namespace = stage['namespace'] if stage else recipe['namespace']
                _require(data['key_protocol'] == 'one-independent-128-bit-key-per-pair'
                         and data['protocol'] == 'fresh-fixed-stratified-90-10-v1'
                         and data['namespace'] == namespace)
                panels: dict[str, Any] = {}
                pins = (R5_TRAIN, R5_DEV) if r == 5 else (R6_TRAIN, R6_DEV) if r == 6 else (
                    R7_TRAIN, R7_DEV)
                for split, pin in zip(('train', 'dev'), pins, strict=True):
                    rows, info = getattr(config, split), pools[split]
                    ref = f'dataset/{split}-r{r}-SPECK.npz' if r < 7 else (
                        f'dataset/{split}-SPECK.npz')
                    _artifact(record, info, ref, pin)
                    _require(info['origin'] == 'fresh' and info['groups'] == rows
                             and info['namespace'] == namespace)
                    expected = dict(schema=2 if r < 7 else 1, method=method, run_id=run_id,
                        recipe=recipe, backend='ciphers', source=record['source'], cipher='SPECK',
                        split=split, namespace=namespace, digest=info['digest'], rows=rows,
                        encoding='packed-msb0-single-pair-v1')
                    if stage:
                        expected.update(stage=stage, task=task)
                    refs[r, split] = (no_reparse(root / 'data' / run_id / ref), pin, rows,
                                      canonical(expected))
                    panels[split] = dict(root=str(root), run_id=run_id, **info)
                stages[key] = dict(root=str(root), run_id=run_id, record=asdict(record_pin),
                    source_recipe=recipe, source=record['source'], task=task, panels=panels)
        r8_source = r8.reuse
        stages['r8'] = {key: r8_source[key] for key in (
            'source_run_id', 'source_run_sha256', 'source_records', 'source_recipe',
            'source', 'task', 'panels', 'test_previously_observed', 'comparison')}
        stages['r8'].update(source_method=r8_source['source_recipe']['method'],
                            binder_method=scratch.method, bound_as='panel-identity-only')
        reuse = dict(stages=stages, test_previously_observed=True,
            comparison='non-matched-budget exploratory, not blind; no source weights/logits')
        return cls(tuple(records), refs, r8, canonical(reuse))

    def panel(self, rounds: int, split: str
              ) -> tuple[bytes, NDArray[np.uint8], NDArray[np.uint8], str]:
        if (type(rounds) is not int or rounds not in (5, 6, 7, 8)
                or split not in (('train', 'dev', 'test') if rounds == 8 else ('train', 'dev'))):
            raise ValueError('INVALID_SPLIT')
        if rounds == 8:
            return self.r8.panel(split)
        for root, run_id in self.records:
            no_reparse(root / 'data' / run_id / 'run.json')
        path, pin, rows, expected = self.refs[rounds, split]
        with _pinned(no_reparse(path), pin, rows*25 + MAX_METADATA + 8192, _check) as stream:
            raw = stream.read()
        ciphertext, labels = decode_panel(raw, rows, split, json.loads(expected))
        return raw, ciphertext, labels, pin.sha256
