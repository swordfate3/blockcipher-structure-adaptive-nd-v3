"""Finite public archive compatibility: JSON binding, explicit lazy split reads only."""
from __future__ import annotations

import io
import json
import math
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

import numpy as np
from cipher_lab_plugins.innovation1.checkpoint import canonical
from cipher_lab_plugins.innovation1.contracts import MAX_CHECKPOINT
from cipher_lab_plugins.innovation1.four_single.speck_config import (
    SPECK_R7_DIFFALIGN,
    SPECK_R8_DIFFALIGN,
)
from cipher_lab_plugins.innovation1.layout_probe.config import FilePin
from cipher_lab_plugins.innovation1.layout_probe.reuse import MAX_METADATA, _array, _pinned
from cipher_lab_plugins.innovation1.source import no_reparse
from numpy.typing import NDArray

from cipher_lab.artifacts import _decode, _encode, _validate

from .config import (
    BACKSTEP_RESNET_METHOD,
    FEISTEL_RESNET_METHOD,
    LOCAL_STRUCTURAL_METHOD,
    PUBLIC_RELATIONS_METHOD,
    RAW_CAPACITY_METHODS,
    SIMON_CAPACITY_MODES,
    SIMON_PANEL_PINS,
    SIMON_PANEL_ROOT,
    SINGLE_PAIR_ARCHIVE_ID,
    SPECK_CAPACITY_MODES,
    SPECK_RESNET_METHOD,
    SPN_PAIR_MODES,
    SPN_RESNET_METHOD,
    SPN_SOURCE_ID,
    SPN_SOURCE_ROOT,
    SPN_SOURCE_SHA256,
    TYPED_RELATIONS_METHOD,
    Config,
)

# Exact public records, not a generic registry. A/K roots come only from pinned M JSON.
M_ID = SPN_SOURCE_ID
M_ROOT = SPN_SOURCE_ROOT
A_ID = SINGLE_PAIR_ARCHIVE_ID
K_ID = 'innovation1-skinny-fixed-mse-20261121-01'
M_PIN = FilePin(135468, SPN_SOURCE_SHA256)
A_PIN = FilePin(77847, '7a4a441ede8144b462cf15e5975240efd84eba1757a78f040c7eec3a3a665ddf')
K_PIN = FilePin(48314, '5c6c96d95ef39d941b841d051c3d3df22584bda1cc675ef74791c20e5e66c1d7')
P_TRAIN = FilePin(153014425, '01f4afe40b0a255c89b5c90fd736fd71d60d6f791e38d45dc321510129c5c550')
P_DEV = FilePin(17014423, '41169b41eaec52327c5a8158a678468213f4e776d5931e9fbde984c853d06ff4')
P_TEST = FilePin(6568698, '6e8ea523326fddebf61d997e91c75c72517fbc1edcbd63621553f85e93b05143')
K_TRAIN = FilePin(153012425, '78e6d1a219d3a20f5c3746ae5c45bfb14f33028f09a6cd13fa4f81287739637d')
K_DEV = FilePin(17012423, 'ed8792908f1ddca0842e97a55153f02a1efe2467d2a588ae69feae199145441a')
K_TEST = FilePin(6568697, '3a845204b3ccf3afb77b73625219fcd78b107155a9526406fe3693935f1f3c27')
SIMON_TRAIN = FilePin(*SIMON_PANEL_PINS['train'])
SIMON_DEV = FilePin(*SIMON_PANEL_PINS['dev'])
SIMON_TEST = FilePin(*SIMON_PANEL_PINS['test'])
SIMECK_TRAIN = FilePin(
    153014424, '7aeb70d2a5b3512955e3736e2f02f2cc95676b0f5e0078c2513a2001f5cf0d26')
SIMECK_DEV = FilePin(17014422, '90997079f8f66cf1f8166a8bf972353df3961b508537fa94a710803be89980f2')
SIMECK_TEST = FilePin(6568697, 'dace641997120a921e04da97d0afa409b2c7ae1fda8f38619212500a62f8e574')
SPECK_ID = 'innovation1-speck64-single-pair-r8-diffalign-20261130-01'
SPECK_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-diffalign-01'
SPECK_PIN = FilePin(38954, 'df41369af222589eaa0305fc4a030b0a1823c6c946aab0e19d419f16addd9502')
SPECK_TRAIN = FilePin(
    153017420, '7f1384eace44ee3e83e65060f75d1011362142175b6cc6a97595dc33617f0907')
SPECK_DEV = FilePin(
    17017418, 'b749d5bede9d52a739cadf5a0c63f882d95296482502451b98f2773b7076d7aa')
SPECK_TEST = FilePin(
    6571720, '57564b9179c812b4864384de90a314ceafda7188a1bd7c0e55f9ca5d475d9efe')
SPECK_R7_ID = 'innovation1-speck64-single-pair-r7-diffalign-20261201-01'
SPECK_R7_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01'
SPECK_R7_PIN = FilePin(38948, '9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08')
SPECK_R7_TRAIN = FilePin(
    153017420, '5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee')
SPECK_R7_DEV = FilePin(
    17017418, '3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533')
SPECK_R7_TEST = FilePin(
    6571720, '686fd195e533770f53daf307579f4df31a810d3cd27fa71581b8138123575252')
SPLITS = ('train', 'dev', 'test')
RAW_ID = 'spn-resnet-pairs-src-v1-skinny-r8-20261207-01'
RAW_PIN = FilePin(28524, 'aee90ae5f4f832a03bcd3f6dd75aaeb1951558ab6281607c90cd66acc6e6ed08')
RAW_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261207-resnet-skinny-r8-01'


def _check() -> None:
    """Inert boundary callback: no resource probes or scientific providers."""


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError('INVALID_SPN_SOURCE')


def _root(value: Any) -> Path:
    _require(isinstance(value, str) and bool(value.strip()))
    path = Path(value)
    _require(path.is_absolute())  # Native absolute paths only; never reinterpret drive paths.
    return no_reparse(path)


def _protect_destination(root: Path, destination: Path, source_id: str,
                         destination_id: str) -> None:
    if (root == destination or root in destination.parents or destination in root.parents
            or destination_id.casefold() == source_id.casefold()):
        raise ValueError('SOURCE_DESTINATION_ALIAS')
    outputs = tuple(no_reparse(destination / kind / destination_id)
                    for kind in ('data', 'models', 'result'))
    # Compare physical endpoints to ancestors, allowing siblings with a shared parent.
    for target in (destination, *outputs):
        pairs = [(root, ancestor) for ancestor in (target, *target.parents)]
        pairs.extend((ancestor, target) for ancestor in root.parents)
        for left, right in pairs:
            try:
                alias = left.samefile(right)
            except FileNotFoundError:
                continue  # Missing fresh output descendants are expected.
            if alias:
                raise ValueError('SOURCE_DESTINATION_ALIAS')


def _record(root: Path, run_id: str, pin: FilePin, method: str, status: str) -> dict[str, Any]:
    with _pinned(no_reparse(root / 'data' / run_id / 'run.json'), pin, 1 << 20, _check) as raw:
        record = cast(dict[str, Any], _validate(_decode(raw.read()), run_id))
    recipe, summary = record['recipe'], record['summary']
    _require(record['status'] == status and recipe['method'] == method
             and recipe['run_id'] == run_id and recipe['backend'] == 'ciphers'
             and summary['method'] == method and summary['backend_identity'] == 'ciphers'
             and summary['pool_status'] == 'READY' and summary['synthetic'] is False
             and summary['scientific_validation'] is False)
    return record


def _artifact(record: dict[str, Any], info: dict[str, Any], ref: str, pin: FilePin) -> None:
    _require(record['artifacts'].get(ref) == dict(kind='dataset', **asdict(pin))
             and info['ref'] == ref and info['sha256'] == pin.sha256
             and info.get('bytes', pin.bytes) == pin.bytes)


def _source_record(info: dict[str, Any], run_id: str, pin: FilePin, root: str) -> None:
    _require(info['run_id'] == run_id and info['record'] == asdict(pin)
             and info['root'] == root
             and info.get('record_ref', f'data/{run_id}/run.json') == f'data/{run_id}/run.json')


def _raw_baseline(config: Config, root: Path, reuse: dict[str, Any]) -> dict[str, Any]:
    """Bind only the pinned public JSON, never read_saved (which opens binaries)."""
    with _pinned(no_reparse(root / 'data' / RAW_ID / 'run.json'),
                 RAW_PIN, 1 << 20, _check) as stream:
        raw = cast(dict[str, Any], _validate(_decode(stream.read()), RAW_ID))
    recipe = dict(config.to_dict(), method=SPN_RESNET_METHOD, namespace=SPN_RESNET_METHOD)
    summary = raw['summary']
    _require(raw['status'] == 'SUCCEEDED' and canonical(raw['recipe']) == canonical(recipe)
             and summary['method'] == SPN_RESNET_METHOD)
    graph = dict(architecture='author-resnet-connected-spn-v1', block_words=2,
        input_channels=4, word_bits=32, filters=32, depth=3, kernel_size=3,
        stem_kernel_size=1, batch_norm=dict(eps=.001, momentum=.01, affine=True,
        track_running_stats=True), flatten='position-major/channel-minor', hidden=64,
        parameter_count=85025, cipher='SKINNY', variant='SKINNY64/64', input_view='raw',
        xor=False, permutation=False, skinny_backstep=False)
    graph['sha256'] = sha256(canonical(graph).encode()).hexdigest()
    _require(summary['models'] == {'SKINNY-resnet-best': graph}
             and canonical(summary['reuse']) == canonical(reuse))
    updates = config.epochs * (config.train // config.batch)
    rows = config.epochs * (config.train + config.dev) + config.test
    _require(all(raw['counts'][f'{phase}_{name}'] == count
                 for phase in ('attempted', 'completed')
                 for name, count in (('optimizer_updates', updates), ('forward_rows', rows),
                                     ('real_blocks', 0), ('null_words', 0))))
    for split in SPLITS:
        panel = reuse['panels'][split]
        _require(raw['artifacts'].get(f'dataset/SKINNY-{split}.npz') == dict(
            kind='dataset', bytes=panel['bytes'], sha256=panel['sha256']))
    fits = summary['fits']
    _require(len(fits) == 1 and fits[0]['id'] == 'SKINNY-resnet-best'
             and type(fits[0]['best_epoch']) is int
             and 1 <= fits[0]['best_epoch'] <= config.epochs
             and len(fits[0]['curves']) == config.epochs
             and summary['test']['SKINNY']['groups'] == config.test)
    best = fits[0]
    _require(best['ref'] == 'model/SKINNY-resnet-best.pt'
             and raw['artifacts'][best['ref']]['kind'] == 'model'
             and raw['artifacts'][best['ref']]['sha256'] == best['sha256'])
    return dict(root=str(root), run_id=RAW_ID, record=asdict(RAW_PIN),
                source=raw['source'], recipe=raw['recipe'], model=graph,
                best={key: best[key] for key in ('id', 'best_epoch', 'best_bce', 'ref', 'sha256')},
                curves=best['curves'], test=summary['test']['SKINNY'])


@dataclass(frozen=True)
class SpnSavedPanels:
    """Frozen selected references / detached provenance; no source weights or logits."""

    records: tuple[tuple[Path, str], ...]
    refs: tuple[tuple[Path, FilePin, int, str], ...]
    _reuse_json: str

    @property
    def reuse(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self._reuse_json))

    @classmethod
    def bind(cls, config: Config, destination_root: Path, destination_id: str) -> SpnSavedPanels:
        typed = config.method == TYPED_RELATIONS_METHOD
        capacity_mode = config.capacity_mode
        if (config.method in (SPECK_RESNET_METHOD, PUBLIC_RELATIONS_METHOD)
                or capacity_mode in SPECK_CAPACITY_MODES
                or (typed and config.ciphers == ('SPECK',))):
            return cls._bind_speck(config, destination_root, destination_id)
        local = config.method == LOCAL_STRUCTURAL_METHOD
        capacity = capacity_mode is not None
        strict = typed or local or capacity
        backstep = config.method == BACKSTEP_RESNET_METHOD
        simon_capacity = capacity_mode in SIMON_CAPACITY_MODES
        feistel = config.method == FEISTEL_RESNET_METHOD or simon_capacity
        _require(any(config.method == name for name in (
                                   SPN_RESNET_METHOD, BACKSTEP_RESNET_METHOD,
                                   FEISTEL_RESNET_METHOD, TYPED_RELATIONS_METHOD,
                                   LOCAL_STRUCTURAL_METHOD, *RAW_CAPACITY_METHODS))
                 and (not simon_capacity or config.ciphers == ('SIMON',))
                 and (capacity_mode in SPN_PAIR_MODES
                      or not (backstep or (capacity and not simon_capacity))
                      or config.ciphers == ('SKINNY',))
                 and len(config.tasks) == 1
                 and config.ciphers in ((('SIMON',), ('SIMECK',)) if feistel else
                                        (('PRESENT',), ('SKINNY',)))
                 and config.source_run_id == M_ID and config.source_run_sha256 == M_PIN.sha256
                 and config.source_root is not None)
        mroot = (_root(config.source_root) if strict else
                 no_reparse(Path(cast(str, config.source_root))))
        destination = no_reparse(destination_root)
        if strict:
            _require(mroot == _root(M_ROOT))
            _protect_destination(mroot, destination, M_ID, destination_id)
        rawroot = _root(RAW_ROOT) if backstep else None
        if (destination == mroot or destination_id in (M_ID, A_ID, K_ID)
                or (backstep and (destination == rawroot or destination_id == RAW_ID))):
            raise ValueError('SOURCE_DESTINATION_ALIAS')
        m = _record(mroot, M_ID, M_PIN, 'innovation1-four-task-card-10m-v1', 'SUCCEEDED')
        cipher = config.ciphers[0]
        pointer = m['summary']['test'][cipher]['panel']['reused_input']['source_record']
        aroot = _root(pointer['root'])
        if simon_capacity:
            _require(aroot == _root(SIMON_PANEL_ROOT))
        # All historical roots are read-only, including unopened K for PRESENT/Feistel.
        # Validate M's explicit K pointer without opening K's record or datasets.
        ks = m['summary']['pools']['SKINNY']['pool_source']
        skinny_source = m['recipe']['data']['skinny_source']
        _source_record(ks, K_ID, K_PIN, skinny_source['root'])
        _source_record(skinny_source, K_ID, K_PIN, ks['root'])
        _require(ks['method'] == 'innovation1-skinny-layout-fixed-mse-v1'
                 and ks['namespace'] == 'innovation1-skinny-layout-fixed-mse-v1-20261120'
                 and ks['status'] == 'RUNNING' and ks['pool_status'] == 'READY'
                 and all(ks[split] == skinny_source[split] == asdict(pin)
                         for split, pin in (('train', K_TRAIN), ('dev', K_DEV))))
        roots = [mroot, aroot, _root(ks['root'])]
        skinny = cipher == 'SKINNY'
        if (destination in roots or len(set(roots)) != len(roots)
                or (backstep and rawroot in roots)):
            raise ValueError('SOURCE_DESTINATION_ALIAS')
        if strict:
            for root, run_id in zip(roots[1:], (A_ID, K_ID), strict=True):
                _protect_destination(root, destination, run_id, destination_id)
        a = _record(aroot, A_ID, A_PIN, 'innovation1-four-task-single-pair-v1', 'SUCCEEDED')
        mr, ms, ar, ass = m['recipe'], m['summary'], a['recipe'], a['summary']
        task = config.tasks[0]
        expected_task = dict(cipher=task.cipher, rounds=task.rounds, difference=task.difference[1])
        _require(expected_task in mr['tasks'] and expected_task in ar['tasks']
                 and ms['best'] == ms['persisted_reload'] and ms['best']['epoch'] == 10
                 and ms['training_termination']['completed_epochs'] == 18
                 and mr['optimizer']['cosine_epochs'] == 30
                 and mr['selection']['metric'] == 'equal-macro-dev-bce')
        archive = mr['data']['archive']
        _source_record(archive, A_ID, A_PIN, pointer['root'])
        refs: list[tuple[Path, FilePin, int, str]] = []
        panels: dict[str, Any] = {}
        records = [(mroot, M_ID), (aroot, A_ID)]
        k: dict[str, Any] | None = None
        if skinny:
            k = _record(roots[2], K_ID, K_PIN, 'innovation1-skinny-layout-fixed-mse-v1', 'RUNNING')
            _require(k['recipe']['task'] == expected_task)
            _require(ks['method'] == k['recipe']['method']
                     and ks['namespace'] == k['recipe']['namespace'])
            for evidence in (mr['data']['skinny_source'], ar['data']['SKINNY']['source']):
                _source_record(evidence, K_ID, K_PIN, ks['root'])
                _require(all(evidence[s] == asdict(p) for s, p in (
                    ('train', K_TRAIN), ('dev', K_DEV))))
            records.append((roots[2], K_ID))
        pins = ((SIMON_TRAIN, SIMON_DEV, SIMON_TEST) if cipher == 'SIMON' else
                (SIMECK_TRAIN, SIMECK_DEV, SIMECK_TEST) if cipher == 'SIMECK' else
                (K_TRAIN, K_DEV, K_TEST) if skinny else (P_TRAIN, P_DEV, P_TEST))
        for split, pin in zip(SPLITS, pins, strict=True):
            rows = getattr(config, split)
            ref = f'dataset/{split}-{task.cipher}.npz'
            if split == 'test' or not skinny:
                record, root, run_id = a, aroot, A_ID
                info = ass['test'][task.cipher]['panel'] if split == 'test' else (
                    ass['pools'][task.cipher][split])
                _require(info['origin'] == 'fresh' and info['groups'] == rows)
                expected = dict(schema=1, method=ar['method'], run_id=A_ID, recipe=ar,
                    backend='ciphers', source=a['source'], cipher=task.cipher, split=split,
                    namespace=info['namespace'], digest=info['digest'], rows=rows,
                    encoding='packed-msb0-single-pair-v1')
                if split == 'test':
                    _require(ass['best'] == ass['persisted_reload'])
                    expected['best'] = ass['persisted_reload']
                    rescored = ms['test'][task.cipher]['panel']
                    reused = rescored['reused_input']
                    _require(rescored['origin'] == 'rescored' and reused['origin'] == 'reused'
                             and all(rescored[key] == info[key] for key in (
                                 'digest', 'groups', 'namespace', 'ref'))
                             and m['artifacts'].get(ref) == dict(kind='dataset',
                                 bytes=rescored['bytes'], sha256=rescored['sha256'])
                             and ms['test'][task.cipher]['scores']['groups'] == rows
                             and reused['source_best'] == {key: ass['best'][key]
                                                          for key in ('epoch', 'ref', 'sha256')})
                    _source_record(reused['source_record'], A_ID, A_PIN, archive['root'])
                    _require(all(reused[key] == info[key] for key in (
                        'bytes', 'sha256', 'digest', 'groups', 'namespace', 'ref')))
                else:
                    reused = ms['pools'][task.cipher][split]
                    _require(reused['origin'] == 'reused' and all(
                        reused[key] == info[key] for key in (
                            'bytes', 'sha256', 'digest', 'groups', 'namespace', 'ref')))
                    _source_record(reused['source_record'], A_ID, A_PIN, archive['root'])
            else:
                assert k is not None
                record, root, run_id = k, roots[2], K_ID
                info = k['summary'][split+'_panel']
                reused = ms['pools']['SKINNY'][split+'_panel']
                _require(reused == ass['pools']['SKINNY'][split+'_panel']
                         and reused['origin'] == 'reused' and reused['groups'] == rows
                         and reused['source_run_id'] == K_ID and reused['bytes'] == pin.bytes
                         and all(reused[key] == info[key] for key in ('digest', 'ref', 'sha256'))
                         and ms['pools']['SKINNY']['pool_source'][split] == asdict(pin))
                expected = dict(schema=3, method=k['recipe']['method'], run_id=K_ID,
                    recipe=k['recipe'], source=k['source'], backend='ciphers', split=split,
                    digest=info['digest'], encoding='packed-msb0-single-pair-v1',
                    slots=['A-row-best', 'A-prime-column-best'])
            _artifact(record, info, ref, pin)
            path = no_reparse(root / 'data' / run_id / ref)
            refs.append((path, pin, rows, canonical(expected)))
            panels[split] = dict(root=str(root), run_id=run_id, ref=ref, **asdict(pin),
                                 digest=info['digest'], groups=rows)
            if strict:
                panels[split].update(namespace=info.get('namespace', record['recipe']['namespace']),
                                     origin=info.get('origin', 'fresh'))
        reuse = dict(source_run_id=M_ID, source_run_sha256=M_PIN.sha256,
            source_records=dict(M=dict(root=str(mroot), run_id=M_ID, **asdict(M_PIN)),
                                A=dict(root=str(aroot), run_id=A_ID, **asdict(A_PIN)),
                                **({'K': dict(root=str(roots[2]), run_id=K_ID, **asdict(K_PIN))}
                                   if skinny else {})),
            task=asdict(task), panels=panels, test_previously_observed=True,
            comparison='matched-input, non-matched-budget exploratory, not blind')
        if local:
            reuse['comparison'] = 'matched L/B/C inputs, historical runs have different budgets'
        elif typed:
            reuse.update(source_recipe=dict(M=mr, A=ar, **({'K': k['recipe']} if k else {})),
                         comparison='matched A/B/C, historical source is context only, exploratory')
        else:
            reuse['baseline'] = dict(id='M-best', best=ms['best'],
                test=ms['test'][task.cipher]['scores'],
                training_termination=ms['training_termination'],
                selection=mr['selection'], optimizer=mr['optimizer'], tasks=mr['tasks'])
        if backstep:
            assert rawroot is not None
            reuse['raw_baseline'] = _raw_baseline(config, rawroot, reuse)
            records.append((rawroot, RAW_ID))
        return cls(tuple(records), tuple(refs), canonical(reuse))

    @classmethod
    def _bind_speck(cls, config: Config, destination_root: Path,
                    destination_id: str) -> SpnSavedPanels:
        """One fixed single-SPECK M JSON; no A/K, source model or logits access."""
        typed = config.method == TYPED_RELATIONS_METHOD
        relations = config.method == PUBLIC_RELATIONS_METHOD or typed
        speck_capacity = config.capacity_mode in SPECK_CAPACITY_MODES
        if relations or speck_capacity:
            source_id, source_root, owner_pin = SPECK_R7_ID, SPECK_R7_ROOT, SPECK_R7_PIN
            source_recipe = SPECK_R7_DIFFALIGN
            pins = SPECK_R7_TRAIN, SPECK_R7_DEV, SPECK_R7_TEST
        else:
            source_id, source_root, owner_pin = SPECK_ID, SPECK_ROOT, SPECK_PIN
            source_recipe = SPECK_R8_DIFFALIGN
            pins = SPECK_TRAIN, SPECK_DEV, SPECK_TEST
        _require(config.ciphers == ('SPECK',)
                 and config.source_run_id == source_id
                 and config.source_run_sha256 == owner_pin.sha256)
        root, destination = _root(config.source_root), no_reparse(destination_root)
        _protect_destination(root, destination, source_id, destination_id)
        _require(root == _root(source_root))
        base = root / 'data' / source_id
        with _pinned(no_reparse(base / 'run.json'), owner_pin, 1 << 20, _check) as stream:
            content = stream.read()
        record = cast(dict[str, Any], _validate(_decode(content), source_id))
        recipe, summary = record['recipe'], record['summary']
        _require(content == _encode(record)
                 and canonical(recipe) == canonical(source_recipe.to_dict())
                 and record['status'] == 'SUCCEEDED' and summary['reason'] == 'COMPLETE'
                 and summary['method'] == recipe['method']
                 and summary['backend_identity'] == 'ciphers' and summary['synthetic'] is False
                 and summary['scientific_validation'] is False and summary['pool_status'] == 'READY'
                 and set(summary['pools']) == set(summary['test']) == {'SPECK'}
                 and set(summary['pools']['SPECK']) == {'train', 'dev'})
        training = recipe['training']
        _require((config.train, config.dev, config.test) == (
            training['batch_groups'] * training['batches_per_epoch'],
            training['dev_groups'], training['test_groups']))
        best = summary['persisted_reload']
        _require(canonical(best) == canonical(summary['best']))
        if not (relations or speck_capacity):
            curves = summary['curves']
            model = record['artifacts']['model/M-best.pt']  # JSON only.
            _require(set(summary['models']) == {'M-best'}
                     and type(summary['models']['M-best']['parameters']) is int
                     and summary['models']['M-best']['parameters'] == 1087509
                     and best['ref'] == 'model/M-best.pt' and model['kind'] == 'model'
                     and best['sha256'] == model['sha256'] and 0 < model['bytes'] <= MAX_CHECKPOINT
                     and type(best['epoch']) is int and len(curves) == training['epochs']
                     and best['routes'] == {'SPECK': recipe['routing']['weights']}
                     and best['read_tables'] == recipe['routing']['read_tables']
                     and summary['training_termination'] == dict(
                         completed_epochs=training['epochs'], reason='EPOCH_CEILING'))
            for epoch, curve in enumerate(curves, 1):
                score = curve['dev']['SPECK']
                _require(curve['epoch'] == epoch and set(curve['dev']) == {'SPECK'}
                         and score['groups'] == config.dev
                         and type(curve['macro_dev_bce']) in (int, float)
                         and math.isfinite(curve['macro_dev_bce']) and curve['macro_dev_bce'] >= 0
                         and score['bce'] == curve['macro_dev_bce']
                         and curve['routes'] == best['routes']
                         and curve['read_tables'] == best['read_tables'])
            selected = min(curves, key=lambda c: (c['macro_dev_bce'], c['epoch']))
            _require(best['epoch'] == selected['epoch']
                     and best['macro_dev_bce'] == selected['macro_dev_bce']
                     and summary['test']['SPECK']['scores']['groups'] == config.test)
            baseline = dict(id='M-best', best=best, curves=curves,
                model=summary['models']['M-best'], test=summary['test']['SPECK']['scores'],
                training_termination=summary['training_termination'], selection=recipe['selection'],
                optimizer=recipe['optimizer'], tasks=recipe['tasks'])
        refs: list[tuple[Path, FilePin, int, str]] = []
        panels: dict[str, Any] = {}
        for split, pin in zip(SPLITS, pins, strict=True):
            rows = getattr(config, split)
            ref = f'dataset/{split}-SPECK.npz'
            info = (summary['test']['SPECK']['panel'] if split == 'test' else
                    summary['pools']['SPECK'][split])
            _artifact(record, info, ref, pin)
            _require(info['origin'] == 'fresh' and info['groups'] == rows
                     and info['namespace'] == recipe['namespace'])
            expected = dict(schema=1, method=recipe['method'], run_id=source_id, recipe=recipe,
                backend='ciphers', source=record['source'], cipher='SPECK', split=split,
                namespace=info['namespace'], digest=info['digest'], rows=rows,
                encoding='packed-msb0-single-pair-v1')
            if split == 'test':
                expected['best'] = best  # Private schema check only; never used to fit/score.
            refs.append((no_reparse(base / ref), pin, rows, canonical(expected)))
            if relations or speck_capacity:
                fields = ('ref', 'bytes', 'sha256', 'digest', 'groups', 'namespace', 'origin')
                info = {name: info[name] for name in fields}
            panels[split] = dict(root=str(root), run_id=source_id, **info)
        reuse = dict(source_run_id=source_id, source_run_sha256=owner_pin.sha256,
            source_records={'S' if typed else 'M':
                            dict(root=str(root), run_id=source_id, **asdict(owner_pin))},
            source_recipe={'S': recipe} if typed else recipe, task=asdict(config.tasks[0]),
            panels=panels,
            test_previously_observed=True,
            comparison=('matched A/B/C, historical source is context only, exploratory'
                        if relations else
                        'matched-input, non-matched-budget exploratory, not blind'))
        if not (relations or speck_capacity):
            reuse.update(source=record['source'], baseline=baseline)
        if speck_capacity:
            reuse.update(panel_rounds=7,
                         comparison='same SPECK r7 panels as the 85k raw baseline, exploratory')
        return cls(((root, source_id),), tuple(refs), canonical(reuse))

    def panel(self, split: str) -> tuple[bytes, NDArray[np.uint8], NDArray[np.uint8], str]:
        if split not in SPLITS:
            raise ValueError('INVALID_SPLIT')
        for root, run_id in self.records:
            no_reparse(root / 'data' / run_id / 'run.json')
        path, pin, rows, expected = self.refs[SPLITS.index(split)]
        with _pinned(no_reparse(path), pin, rows*25 + MAX_METADATA + 8192, _check) as stream:
            raw = stream.read()
        ciphertext, labels = decode_panel(raw, rows, split, json.loads(expected))
        return raw, ciphertext, labels, pin.sha256


def decode_panel(raw: bytes, rows: int, split: str, expected: dict[str, Any]
                 ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Only three input arrays are opened; TEST's old logits member is opaque."""
    _require(type(rows) is int and rows >= 2 and rows % 2 == 0 and split in SPLITS
             and len(raw) <= rows*25 + MAX_METADATA + 8192)
    with ZipFile(io.BytesIO(raw)) as archive:
        names = ['ciphertext.npy', 'labels.npy', 'metadata.npy']
        if split == 'test':
            names.append('logits.npy')
        _require(sorted(archive.namelist()) == sorted(names) and not archive.comment)
        metadata = _decode(_array(archive, 'metadata', None, MAX_METADATA).tobytes())
        _require(canonical(metadata) == canonical(expected))
        x = _array(archive, 'ciphertext', (rows, 1, 2, 8), rows*16)
        y = _array(archive, 'labels', (rows, 1), rows)
    _require(bool(((y == 0) | (y == 1)).all()) and int(y.sum()) == rows//2)
    if split == 'dev':
        _require(not bool(y[::2].any()) and bool((y[1::2] == 1).all()))
    digest = sha256(canonical([expected.get('namespace', expected['recipe']['namespace']),
                               split, 0, rows]).encode('ascii'))
    digest.update(x)
    digest.update(y)
    _require(digest.hexdigest() == expected['digest'])
    return x.reshape(rows, 2, 8), y
