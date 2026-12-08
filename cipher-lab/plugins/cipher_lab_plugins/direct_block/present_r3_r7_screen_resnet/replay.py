"""Replay the old panel once, then gate both selected TRAIN maps by public hashes."""
from __future__ import annotations

from importlib import import_module
from typing import Any, cast

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..present_r3_r7_screen import data as screen_data
from ..present_r3_r7_screen import score as screen_score
from ..present_r3_r7_screen import training as screen_training
from ..present_w3_10_distill.data import StudentPanel
from . import config

_PANEL_FIELDS = (
    ('key_id', config.KEY_ID),
    ('key_batch_sha256', config.KEY_BATCH_SHA256),
    ('split_rows', config.SPLIT_ROWS),
    ('train_candidates', config.TRAIN_CANDIDATES),
    ('split_seed', config.SPLIT_SEED),
    ('split_domain', config.DOMAIN),
    ('difference', config.DIFFERENCE),
    ('width', config.WIDTH),
    ('cipher_bits', config.INPUT_BITS),
    ('slots', list(config.SLOTS)),
    ('select_per_class', config.SELECT_PER_CLASS),
    ('kat_blocks', config.KAT_BLOCKS),
)


def _expect(actual: object, expected: object, name: str) -> None:
    if actual != expected:
        raise ValueError(f'{name} mismatch')


def _validate_panel(value: object) -> dict[str, object]:
    """Check the complete old panel and its replayed source identities first."""
    if not isinstance(value, dict):
        raise ValueError('panel audit must be a public mapping')
    for name, expected in _PANEL_FIELDS:
        _expect(value.get(name), expected, f'panel {name}')
    _expect(value.get('split_endpoints_sha256'), config.PANEL_SHA256,
            'panel split digest')
    _expect(value.get('candidate_endpoints_sha256'), config.PANEL_SHA256['train'],
            'panel candidate digest')
    _expect(value.get('history'), config.HISTORY_AUDIT, 'panel history digest')
    _expect(value.get('old_b_split_endpoints_sha256'),
            config.HISTORY_PANEL_SHA256['old_b'], 'old-B panel digest')
    _expect(value.get('previous_pair_split_endpoints_sha256'),
            config.HISTORY_PANEL_SHA256['previous_pair'], 'previous pair panel digest')
    _expect(value.get('previous_distill_split_endpoints_sha256'),
            config.HISTORY_PANEL_SHA256['previous_distill'],
            'previous distilled panel digest')
    _expect(value.get('previous_distill_panel_sha256'),
            config.PREVIOUS_DISTILL_PANEL_SHA256, 'previous distilled recipe digest')
    return value


def _validate_train(value: object, panel: dict[str, object]) -> None:
    """Bind the screening audit to the same candidate and both selected maps."""
    if not isinstance(value, dict):
        raise ValueError('screening audit must be a public mapping')
    _expect(set(value), {'classes', 'train_endpoints_sha256',
                         'candidate_endpoints_sha256'}, 'screening audit keys')
    candidate = value.get('candidate_endpoints_sha256')
    _expect(candidate, panel.get('candidate_endpoints_sha256'),
            'screening candidate digest')
    _expect(candidate, config.PANEL_SHA256['train'], 'screening candidate digest')
    _expect(value.get('train_endpoints_sha256'), config.TRAIN_SHA256,
            'screening selected TRAIN digest')
    _expect(value.get('classes'), config.SCREENING_CLASSES,
            'screening per-class aggregate')


class Panels:
    """Validated one-shot TRAIN and deferred DEV/TEST materialisers."""

    __slots__ = ('audit', '_base', '_panel_audit', '_selected')

    def __init__(self, base: screen_data.Panels, audit: dict[str, object]) -> None:
        self.audit = audit
        self._base = base
        self._panel_audit = audit
        self._selected = False

    def train(self, predict: screen_data.Predict) -> screen_data.TrainingBatch:
        batch = self._base.train(predict)
        _validate_train(batch.audit, self._panel_audit)
        panels = batch.panels
        if not isinstance(panels, dict) or set(panels) != set(config.SLOTS):
            raise ValueError('both selected TRAIN maps are required')
        if any(len(panels[slot]) <= 0 for slot in config.SLOTS):
            raise ValueError('both selected TRAIN maps are required')
        self._selected = True
        return batch

    def panel(self, split: str) -> StudentPanel:
        if not self._selected:
            raise ValueError('DEV/TEST panel requested before selected TRAIN maps')
        return self._base.panel(split)


def production(meter: Meter, work: dict[str, int]) -> screen_training.Panels:
    """Replay the old production once and validate its complete panel immediately."""
    base = screen_data.production(meter, work)
    audit = _validate_panel(base.audit)
    return cast(screen_training.Panels, Panels(base, dict(audit)))


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        work: dict[str, int]) -> None:
    """Assemble the existing screen lifecycle around the ResNet runtime."""
    package = __package__
    if not package:
        raise ValueError('replay module must be imported as a package member')
    runtime = cast(Any, import_module(f'{package}.runtime'))
    device = runtime.device()
    configure = getattr(runtime, 'configure', None)
    if callable(configure):
        summary['runtime'] = configure(device)
    screen_training.run(
        meter, store, summary, config=config, work=work,
        gate=screen_data.gate, make_panels=production,
        make_engine=lambda slot, arm: runtime.make_engine(device, slot, arm),
        load_predictor=lambda: runtime.load_predictor(device),
        measure=screen_score.measure, score_test=screen_score.test,
        validate_metrics=screen_score.valid_metrics, validate_test=screen_score.valid_test,
        screening_error=screen_data.ScreeningError,
    )
