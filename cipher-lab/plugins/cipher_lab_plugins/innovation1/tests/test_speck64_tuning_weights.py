from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from cipher_lab_plugins.innovation1.config import canonical
from cipher_lab_plugins.innovation1.four_single.speck_config import expected_tables
from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import (
    CURRICULUM,
)
from cipher_lab_plugins.innovation1.four_single.speck_tuning_config import (
    TUNING,
    SpeckWeightSource,
)
from cipher_lab_plugins.innovation1.four_single.speck_tuning_weights import (
    WeightSourceError,
    load_weight_source,
)
from cipher_lab_plugins.innovation1.layout_probe.config import FilePin

from cipher_lab.artifacts import _encode

SOURCE = {'artificial/curriculum.py': 'a' * 64}
SOURCE_SHA = sha256(canonical(SOURCE).encode('ascii')).hexdigest()
R5_SHA = '1004a45831ad65565b1bd30d42f95c7a952020cf71dfff5073a27c183c096fa0'
GEOMETRY = {
    'shared.stems.local.indices': '31dc94cc78168cbe158d6330a2c7d4b95af6a956637a75f6dba9e5e002dbadc3',
    'shared.stems.nibble.indices': '8e83f4f7e30d817d7f161c67bf85a8320477bd537097d8f241db3add56d38122',
    'shared.stems.word.indices': '986953c34a7a4234a5cf7558d0f69e40a225ae46ffb21ff0a40ed7983d2c3e29',
    'skinny_column': '227afc280e23f090ee6cb1e4a95a83af527bc49f09d852ed783bb8536def2418',
    'speck_word': 'e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf',
}
ROUTES = {'SPECK': {'word': .5, 'nibble': .5}}
R6_BCE = .23678025895517982


def source_metadata() -> dict[str, Any]:
    stage = CURRICULUM.stages[1]
    return dict(schema=2, method='innovation1-speck64-curriculum-v1',
        run_id='innovation1-speck64-r5-r7-20epoch-20261201-01', recipe=CURRICULUM.to_dict(),
        source=deepcopy(SOURCE), backend='ciphers', slot='M-r6-best', epoch=6, score=R6_BCE,
        family='speck64-curriculum-M', task=asdict(stage.task), stage=asdict(stage),
        pools={split: dict(origin='fresh', ref=f'dataset/{split}-r6-SPECK.npz',
            sha256=digit * 64, digest=(digit * 63) + '0', bytes=groups * 17 + 2048,
            groups=groups, namespace=stage.namespace) for split, groups, digit in (
                ('train', 9_000_000, 'b'), ('dev', 1_000_000, 'c'))},
        upstream_sha256=R5_SHA, geometry=dict(GEOMETRY))


def source_archive(root: Path, checkpoint: bytes,
                   mutate: Callable[[dict[str, Any]], None] | None = None) -> tuple[
                       SpeckWeightSource, Path, Path]:
    meta = source_metadata()
    checkpoint_sha = sha256(checkpoint).hexdigest()
    best = dict(slot='M-r6-best', ref='model/M-r6-best.pt', sha256=checkpoint_sha,
        bytes=len(checkpoint), epoch=6, local_updates=10800, global_updates=46800,
        dev_bce=R6_BCE)
    stage_end = dict(local_updates=36000, global_updates=72000)
    reload = dict(best, source_stage='r6', source_rounds=6, stage_end=stage_end,
        entering_global_updates=72000, routes=ROUTES, read_tables=expected_tables(),
        model_preserved=True, optimizer_preserved=True, optimizer_rebuilt=False,
        optimizer_rewound=False, parameter_bindings_preserved=True,
        optimizer_signature_before='e' * 64, optimizer_signature_after='e' * 64,
        parameters_with_state=64, parameters_without_state=13)
    def curve(epoch: int, bce: float) -> dict[str, Any]:
        return dict(epoch=epoch, local_updates=epoch * 1800, global_updates=36000 + epoch * 1800,
            macro_dev_bce=bce, train_bce={'SPECK': .3},
            dev={'SPECK': dict(bce=bce, groups=1_000_000, accuracy=.75)},
            routes=ROUTES, read_tables=expected_tables())

    r5 = dict(status='COMPLETE', best=dict(slot='M-r5-best', ref='model/M-r5-best.pt',
        sha256=R5_SHA, bytes=4421613, epoch=6, local_updates=10800, global_updates=10800,
        dev_bce=.020901101046764497))
    r6 = dict(stage_index=2, status='COMPLETE', rounds=6, pools=meta['pools'],
        updates=dict(attempted=36000, completed=36000), completed_dev_epochs=20,
        curves=[curve(epoch, R6_BCE if epoch == 6 else .3 + epoch / 100)
                for epoch in range(1, 21)], best=best, stage_end=stage_end, persisted_reload=reload)
    artifacts = {v['ref']: dict(kind='dataset', bytes=v['bytes'], sha256=v['sha256'])
                 for v in meta['pools'].values()}
    artifacts.update({'model/M-r5-best.pt': dict(kind='model', bytes=4421613, sha256=R5_SHA),
        'model/M-r6-best.pt': dict(kind='model', bytes=len(checkpoint), sha256=checkpoint_sha),
        'model/M-best.pt': dict(kind='model', bytes=20, sha256='f' * 64),
        'dataset/test-r7-SPECK.npz': dict(kind='dataset', bytes=20, sha256='f' * 64)})
    record = dict(schema=2, run_id=meta['run_id'], recipe=meta['recipe'], source=meta['source'],
        status='SUCCEEDED', artifacts=artifacts, counts={}, policy={},
        environment=dict(python_implementation='CPython', python_version='3.12.15',
                         architecture='x86_64', os='Artificial'),
        summary=dict(curriculum_schema=1, method=meta['method'], backend_identity='ciphers',
            synthetic=False, reason='COMPLETE', models={'M-best': dict(parameters=1087509,
                buffers=2880, state_bytes=4373076, manual_state_only=False, geometry=meta['geometry'])},
            progress=dict(stages=dict(r5=r5, r6=r6, r7=dict(status='COMPLETE')),
                transitions=[dict(target_stage='r6'), dict(reload, target_stage='r7', target_rounds=7)]),
            test={'r7': dict(panel={'ref': 'dataset/test-r7-SPECK.npz'})}))
    if mutate is not None:
        mutate(record)
    raw = _encode(record)
    owner = root / 'data' / meta['run_id'] / 'run.json'
    weights = root / 'models' / meta['run_id'] / 'M-r6-best.pt'
    owner.parent.mkdir(parents=True)
    weights.parent.mkdir(parents=True)
    owner.write_bytes(raw)
    weights.write_bytes(checkpoint)
    return replace(TUNING.weight_source, root=str(root),
        record=FilePin(len(raw), sha256(raw).hexdigest()),
        checkpoint=FilePin(len(checkpoint), checkpoint_sha)), owner, weights


def test_source_owner_binding_returns_unmodified_raw_and_original_checkpoint_identity(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    raw = b'opaque artificial archive bytes'
    pin, owner, weights = source_archive(tmp_path, raw)
    original_open = Path.open
    opened = []

    def allowed(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path in (owner, weights) and args == ('rb',) and not kwargs
        opened.append(path)
        return original_open(path, *args, **kwargs)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail('owner validation must not deserialize checkpoint tensors')

    monkeypatch.setattr(Path, 'open', allowed)
    monkeypatch.setattr(torch, 'load', forbidden)
    with pytest.raises(WeightSourceError):
        load_weight_source(lambda: None, pin=pin)  # production SHA cannot be derived from this owner
    assert opened == [owner]
    opened.clear()
    result = load_weight_source(lambda: None, pin=pin, source_sha256=SOURCE_SHA)
    assert opened == [owner, weights]
    assert result.raw == raw
    assert canonical(result.metadata) == canonical(source_metadata())
    assert result.evidence == dict(source_commit='fcbedff95eec608d25c470a9569fdf24e9dc1536',
        run_id=pin.run_id, record_ref=f'data/{pin.run_id}/run.json', record=asdict(pin.record),
        source_sha256=SOURCE_SHA, checkpoint_ref='model/M-r6-best.pt', checkpoint=asdict(pin.checkpoint),
        checkpoint_schema=2, checkpoint_family='speck64-curriculum-M', checkpoint_slot='M-r6-best',
        best_epoch=6, best_local_updates=10800, best_global_updates=46800, best_dev_bce=R6_BCE,
        stage_end_local_updates=36000, stage_end_global_updates=72000, upstream_sha256=R5_SHA)


def test_each_fit_rechecks_checkpoint_raw_pin(tmp_path: Path) -> None:
    pin, _, weights = source_archive(tmp_path, b'a' * 16)
    assert load_weight_source(lambda: None, pin=pin, source_sha256=SOURCE_SHA).raw == b'a' * 16
    weights.write_bytes(b'b' * 16)
    with pytest.raises(WeightSourceError):
        load_weight_source(lambda: None, pin=pin, source_sha256=SOURCE_SHA)


@pytest.mark.parametrize('fault', [
    'source', 'recipe', 'status', 'geometry', 'upstream', 'registration', 'pool',
    'r6-status', 'best', 'earlier-tie', 'not-minimum', 'curve-coordinates', 'stage-end',
    'best-as-reload', 'reload-mutated', 'reload-signature', 'tables', 'transition',
])
def test_semantic_owner_faults_rejected_even_after_repinning(
        fault: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def mutate(record: dict[str, Any]) -> None:
        summary = record['summary']
        stages = summary['progress']['stages']
        r6 = stages['r6']
        early = r6['curves'][0]
        if fault in ('earlier-tie', 'not-minimum'):
            value = R6_BCE if fault == 'earlier-tie' else .1
            early['macro_dev_bce'] = early['dev']['SPECK']['bce'] = value
            return
        changes: dict[str, tuple[dict[str, Any], str, Any]] = {
            'source': (record['source'], 'artificial/curriculum.py', '0' * 64),
            'recipe': (record['recipe'], 'namespace', 'wrong'),
            'status': (record, 'status', 'FAILED'),
            'geometry': (summary['models']['M-best']['geometry'], 'skinny_column', 'f' * 64),
            'upstream': (stages['r5']['best'], 'sha256', '0' * 64),
            'registration': (record['artifacts']['model/M-r6-best.pt'], 'sha256', '1' * 64),
            'pool': (r6['pools']['dev'], 'ref', 'dataset/test-r7-SPECK.npz'),
            'r6-status': (r6, 'status', 'RELOADING'),
            'best': (r6['best'], 'global_updates', 10800),
            'curve-coordinates': (early, 'local_updates', 3600),
            'stage-end': (r6['stage_end'], 'global_updates', 46800),
            'best-as-reload': (r6, 'persisted_reload', r6['best']),
            'reload-mutated': (r6['persisted_reload'], 'optimizer_rewound', True),
            'reload-signature': (r6['persisted_reload'], 'optimizer_signature_after', 'f' * 64),
            'tables': (r6['persisted_reload'], 'read_tables', {}),
            'transition': (summary['progress']['transitions'][1], 'target_rounds', 8),
        }
        obj, key, value = changes[fault]
        obj[key] = value

    pin, owner, _ = source_archive(tmp_path, b'artificial archive', mutate)
    original_open = Path.open
    opened = []

    def only_owner(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path == owner
        opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', only_owner)
    with pytest.raises(WeightSourceError):
        load_weight_source(lambda: None, pin=pin, source_sha256=SOURCE_SHA)
    assert opened == [owner]
