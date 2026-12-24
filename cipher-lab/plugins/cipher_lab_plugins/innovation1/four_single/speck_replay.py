"""Pinned SPECK TRAIN/DEV replay; no generation or old TEST/weight loading API."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast
from zipfile import BadZipFile, ZipFile

from cipher_lab.artifacts import ArtifactError, _decode, _encode, _validate

from ..config import Task, canonical, validate_run_id
from ..contracts import MAX_CHECKPOINT
from ..data import BlockMeter, Oracle, PrivateSource
from ..layout_probe.reuse import MAX_RECORD, PoolSourceError, _array, _pinned
from ..single_train.config import BACKEND
from ..single_train.data import FixedPairReplay, PairBatch
from .config import PANEL_OVERHEAD, PARAMETERS, SLOT
from .data import Pools
from .replay import _panel_pin, _PanelPin
from .speck_config import SPECK_R7_DIFFALIGN, SpeckRecipe, expected_tables


class SpeckReplay:
    """Only three explicit read-only paths: owner JSON, TRAIN, DEV. No old model/TEST."""

    def __init__(self, recipe: SpeckRecipe, check: Callable[[], None]) -> None:
        if recipe.pool_source is None:
            raise PoolSourceError
        self.recipe, self.pin, self._check = recipe, recipe.pool_source, check
        self._base = Path(self.pin.root) / 'data' / self.pin.run_id
        self._train: FixedPairReplay | None = None
        self._started = self._ready = self._released = False
        self.source_record = dict(**asdict(self.pin),
                                  record_ref=f'data/{self.pin.run_id}/run.json')

    def _read(self, record: dict[str, Any], split: str, pin: _PanelPin) -> PairBatch:
        groups = pin.groups
        expected = dict(schema=1, method=record['recipe']['method'], run_id=record['run_id'],
            recipe=record['recipe'], backend=BACKEND, source=record['source'], cipher='SPECK',
            split=split, namespace=pin.namespace, digest=pin.digest, rows=groups,
            encoding='packed-msb0-single-pair-v1')
        with (_pinned(self._base / pin.ref, pin.file, groups * 17 + PANEL_OVERHEAD,
                      self._check) as raw, ZipFile(raw) as archive):
            if sorted(archive.namelist()) != ['ciphertext.npy', 'labels.npy', 'metadata.npy']:
                raise PoolSourceError
            meta = _decode(_array(archive, 'metadata', None, PANEL_OVERHEAD).tobytes())
            if canonical(meta) != canonical(expected):
                raise PoolSourceError
            self._check()
            x = _array(archive, 'ciphertext', (groups, 1, 2, 8), groups * 16)
            self._check()
            y = _array(archive, 'labels', (groups, 1), groups)
        panel = PairBatch(x, y, split, 0, pin.namespace)
        if (panel.digest != pin.digest
                or split == 'dev' and (y[::2].any() or not (y[1::2] == 1).all())):
            raise PoolSourceError
        self._check()
        return panel

    def bind(self, visit: Callable[[str], None]) -> tuple[dict[str, PairBatch], dict[str, Any]]:
        if self._started:
            raise ValueError('POOL_ORDER')
        self._started = True
        try:
            validate_run_id(self.pin.run_id)
            if (not Path(self.pin.root).is_absolute()
                    or self.pin.run_id != SPECK_R7_DIFFALIGN.run_id
                    or self.recipe.tasks != SPECK_R7_DIFFALIGN.tasks):
                raise PoolSourceError
            # Only direct artificial tests scale geometry. Production admission
            # requires the whole exact recipe, including all immutable pins.
            old = replace(SPECK_R7_DIFFALIGN, training=replace(
                self.recipe.training, epochs=SPECK_R7_DIFFALIGN.training.epochs))
            visit('SPECK')
            with _pinned(self._base / 'run.json', self.pin.record, MAX_RECORD, self._check) as raw:
                content = raw.read()
            record = cast(dict[str, Any], _validate(_decode(content), self.pin.run_id))
            summary = record['summary']
            best = summary['best']
            model = record['artifacts'][f'model/{SLOT}.pt']  # JSON only; never open its path.
            if (content != _encode(record) or record['status'] != 'SUCCEEDED'
                    or canonical(record['recipe']) != canonical(old.to_dict())
                    or summary['method'] != old.method or summary['backend_identity'] != BACKEND
                    or summary['synthetic'] is not False or summary['reason'] != 'COMPLETE'
                    or summary['pool_status'] != 'READY' or set(summary['pools']) != {'SPECK'}
                    or set(summary['pools']['SPECK']) != {'train', 'dev'}
                    or set(summary['models']) != {SLOT}
                    or type(summary['models'][SLOT]['parameters']) is not int
                    or summary['models'][SLOT]['parameters'] != PARAMETERS
                    or not 0 < model['bytes'] <= MAX_CHECKPOINT
                    or best['ref'] != f'model/{SLOT}.pt' or best['sha256'] != model['sha256']
                    or type(best['epoch']) is not int
                    or not 1 <= best['epoch'] <= old.training.epochs
                    or type(best['macro_dev_bce']) not in (int, float) or best['macro_dev_bce'] < 0
                    or best['routes'] != {'SPECK': {'word': .5, 'nibble': .5}}
                    or best['read_tables'] != expected_tables()
                    or canonical(best) != canonical(summary['persisted_reload'])):
                raise PoolSourceError
            panels, refs = {}, {}
            tr = self.recipe.training
            for split, file, digest, groups in (
                ('train', self.pin.train, self.pin.train_digest,
                 tr.batch_groups * tr.batches_per_epoch),
                ('dev', self.pin.dev, self.pin.dev_digest, tr.dev_groups),
            ):
                panel_pin = _panel_pin(record, summary['pools']['SPECK'][split], old.tasks[0],
                                       split, groups, old.namespace)
                if panel_pin.file != file or panel_pin.digest != digest:
                    raise PoolSourceError
                panels[split] = self._read(record, split, panel_pin)
                refs[split] = dict(origin='reused', ref=panel_pin.ref, **asdict(file),
                    digest=digest, groups=groups, namespace=old.namespace,
                    source_record=self.source_record)
            self._train = FixedPairReplay(panels['train'], tr, old.streams, old.tasks[0],
                                           old.namespace, self._check)
            return {'SPECK': panels['dev']}, {'SPECK': refs}
        except (ArtifactError, OSError, ValueError, BadZipFile, EOFError, KeyError, TypeError,
                SyntaxError, AttributeError):
            self._train = None
            raise PoolSourceError('POOL_SOURCE_INVALID') from None

    def activate(self) -> None:
        if self._ready or self._released or self._train is None:
            raise ValueError('POOL_NOT_READY')
        self._ready = True

    def train(self, task: Task, cycle: int) -> PairBatch:
        if not self._ready or self._released or self._train is None or task != self.recipe.tasks[0]:
            raise ValueError('POOL_NOT_READY')
        return self._train.train(cycle)

    def release_train(self) -> None:
        self._train = None
        self._released = True


class SpeckPools(Pools):
    """Replay setup only; Pools.test retains its existing fresh Provider path."""

    def __init__(self, recipe: SpeckRecipe, oracle: Oracle, private: PrivateSource,
                 meter: BlockMeter) -> None:
        self.recipe, self.oracles = recipe, {'SPECK': oracle}
        self.private, self.meter = private, meter
        self._reader = SpeckReplay(recipe, meter.check)
        self._released = False
        self._test = set()

    def bind(self, visit: Callable[[str], None]) -> tuple[dict[str, PairBatch], dict[str, Any]]:
        return self._reader.bind(visit)

    def activate(self) -> None:
        self._reader.activate()

    def train(self, task: Task, cycle: int) -> PairBatch:
        return self._reader.train(task, cycle)

    def release_train(self) -> None:
        self._reader.release_train()
        self._released = True
