"""Verify the original six-round owner, then strictly load its state once on CPU.

No trainer, optimizer, cipher, entropy, source-pool or TEST payload access. Expected
metadata comes from the raw-hash-pinned owner, never from the checkpoint itself.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from cipher_lab.artifacts import ArtifactError, _decode, _encode, _validate

from ..config import canonical, validate_run_id
from ..contracts import MAX_CHECKPOINT
from ..layout_probe.reuse import MAX_RECORD, _pinned
from ..single_train.config import BACKEND
from ..single_train.weights import bound_identity
from .config import PARAMETERS, SLOT
from .models import SinglePairM, geometry, load_state
from .speck_config import SPECK, WeightSource, expected_tables


class WeightSourceError(ValueError):
    """An invalid source cannot fall back to random initialization."""


def load_initialization(model: SinglePairM, pin: WeightSource,
                        check: Callable[[], None]) -> dict[str, Any]:
    try:
        validate_run_id(pin.run_id)
        root = Path(pin.root)
        if (not root.is_absolute() or pin.run_id != SPECK.run_id
                or pin.release != WeightSource().release):
            raise WeightSourceError
        with _pinned(root / 'data' / pin.run_id / 'run.json', pin.record, MAX_RECORD, check) as raw:
            content = raw.read()
        record = cast(dict[str, Any], _validate(_decode(content), pin.run_id))
        summary = record['summary']
        best = summary['best']
        model_ref = f'model/{SLOT}.pt'
        if (content != _encode(record) or record['status'] != 'SUCCEEDED'
                or canonical(record['recipe']) != canonical(SPECK.to_dict())
                or summary['method'] != SPECK.method or summary['backend_identity'] != BACKEND
                or summary['synthetic'] is not False or summary['reason'] != 'COMPLETE'
                or summary['pool_status'] != 'READY' or set(summary['models']) != {SLOT}
                or type(summary['models'][SLOT]['parameters']) is not int
                or summary['models'][SLOT]['parameters'] != PARAMETERS
                or summary['models'][SLOT]['geometry'] != geometry(model)
                or set(summary['pools']) != {'SPECK'}
                or set(summary['pools']['SPECK']) != {'train', 'dev'}
                or record['artifacts'][model_ref] != dict(kind='model', **asdict(pin.model))
                or best['ref'] != model_ref or best['sha256'] != pin.model.sha256
                or type(best['epoch']) is not int or best['epoch'] != pin.epoch
                or type(best['macro_dev_bce']) not in (float, int)
                or best['macro_dev_bce'] != pin.score
                or best['routes'] != {'SPECK': {'word': .5, 'nibble': .5}}
                or best['read_tables'] != expected_tables()
                or canonical(best) != canonical(summary['persisted_reload'])):
            raise WeightSourceError
        expected = dict(bound_identity(SPECK, record['source'], BACKEND, SLOT,
            best['epoch'], best['macro_dev_bce'], slots=(SLOT,), fixed=SPECK, schema=1,
            method=SPECK.method, run_id=pin.run_id), family='speck64-single-pair-M',
            pools=summary['pools'], geometry=summary['models'][SLOT]['geometry'])
        # Keep every source identity field, including original recipe/source/pools.
        with _pinned(root / 'models' / pin.run_id / f'{SLOT}.pt', pin.model,
                     MAX_CHECKPOINT, check) as raw:
            load_state(model, raw.read(), expected)
        check()
        return dict(protocol='strict-pinned-state-only-v1', status='LOADED_STRICT',
            source=asdict(pin), source_metadata=expected, before_optimizer=True,
            optimizer='fresh-Adam', optimizer_state_inherited=False)
    except (ArtifactError, OSError, ValueError, EOFError, KeyError, TypeError, AttributeError):
        raise WeightSourceError('INITIALIZATION_SOURCE_INVALID') from None
