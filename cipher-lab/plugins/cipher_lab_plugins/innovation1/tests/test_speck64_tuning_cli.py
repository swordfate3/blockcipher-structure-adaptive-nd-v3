from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from typing import Any

import pytest
from cipher_lab_plugins.innovation1 import application, cli, source
from cipher_lab_plugins.innovation1 import resources as resources_module
from cipher_lab_plugins.innovation1.config import load_config
from cipher_lab_plugins.innovation1.four_single.speck_tuning_config import (
    ROOT,
    SLOTS,
    TUNING,
    validate_launch,
)
from cipher_lab_plugins.innovation1.present_neighborhood.config import GPU_UUID
from cipher_lab_plugins.innovation1.resources import Resources
from cipher_lab_plugins.innovation1.tests.test_speck64_tuning import (
    NOW,
    RECIPE,
    Harness,
)

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Clocks

CONFIG = 'configs/innovation1-speck64-r6-r7-tuning.json'


class NativeClock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.wall = self.utc = 0.

        def delayed_load(path: Path) -> Any:
            self.wall = self.utc = 2.
            return load_config(path)

        monkeypatch.setattr(cli, 'load_config', delayed_load)
        monkeypatch.setattr(cli, 'datetime', SimpleNamespace(now=lambda tz: self.now()))
        monkeypatch.setattr(cli, 'monotonic', lambda: self.wall, raising=False)
        monkeypatch.setattr(application, 'Clocks', lambda: Clocks(lambda: self.wall, lambda: 0., self.now))
        monkeypatch.setattr(resources_module, 'production_rss_bytes', lambda: 32)

    def now(self) -> datetime:
        return NOW + timedelta(seconds=self.utc)

    def after_utc_backstep(self, wall: float) -> None:
        self.wall, self.utc = wall, wall - 3.


def run_args(root: Path) -> list[str]:
    return ['run', '--config', CONFIG, '--id', TUNING.run_id, '--root', str(root), '--gpu-uuid', GPU_UUID]


def test_exact_launch_rejects_source_roots_and_other_gpu() -> None:
    roots = tuple(PureWindowsPath(root) for root in (ROOT, TUNING.pool_source.root, TUNING.weight_source.root))
    assert all(not left.is_relative_to(right) for left in roots for right in roots if left != right)
    validate_launch(roots[0], GPU_UUID)
    for root in (*roots[1:], roots[1] / 'child', roots[1].parent):
        with pytest.raises(ValueError, match='TUNING_SOURCE_ROOT_OVERLAP'):
            validate_launch(root, GPU_UUID)
    with pytest.raises(ValueError, match='TUNING_GPU_UUID'):
        validate_launch(roots[0], 'GPU-00000000-0000-0000-0000-000000000000')


def test_check_static_and_registration_closure(monkeypatch: pytest.MonkeyPatch,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    def poison(*args: Any, **kwargs: Any) -> Any:
        pytest.fail('check attempted run admission')

    with monkeypatch.context() as guarded:
        guarded.setattr(application, 'make_resources', poison)
        guarded.setattr(application, 'prepare_device', poison)
        guarded.setattr(RunStore, 'claim', poison)
        guarded.setattr(source, 'source_identity', poison)
        assert cli.main(['check', '--config', CONFIG]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['recipe'] == TUNING.to_dict() and report['estimate']['expected_payloads'] == 424
    assert report['scope'] == 'STATIC_ONLY_NO_DEVICE_ADMISSION'
    identity = source.source_identity()
    modules = [m for m in identity if '/four_single/speck_tuning' in m]
    assert {m.split('/')[-1] for m in modules} == {f'speck_tuning{s}.py' for s in (
        '', '_config', '_data', '_report', '_runtime', '_weights')}


@pytest.mark.parametrize(('screen_wall', 'final_wall', 'fits'), [
    (15600., 18900., 7),
    (15600.001, 18900., 0),
    (15600., 18900.001, 6),
])
def test_guarded_native_cli_full_matrix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                        capsys: pytest.CaptureFixture[str],
                                        screen_wall: float, final_wall: float, fits: int) -> None:
    h = Harness(monkeypatch, tmp_path / 'harness')
    clock = NativeClock(monkeypatch)
    original_claim = RunStore.claim
    original_make_resources = application.make_resources
    root = tmp_path / 'native'
    admissions = []
    calls = []

    def make_resources(recipe: Any, **entry: Any) -> Resources:
        assert recipe is RECIPE and entry['started_at'] == NOW and clock.wall == 2.
        calls.append('resources')
        h.res = original_make_resources(recipe, **entry)
        return h.res

    def prepare(recipe: Any, gpu_uuid: str) -> None:
        assert recipe is RECIPE and gpu_uuid == GPU_UUID
        calls.append('device')
        clock.after_utc_backstep(screen_wall)

    def admit(path: Path, gpu_uuid: str, *, recipe: Any) -> None:
        assert path == root and gpu_uuid == GPU_UUID and recipe is RECIPE
        admissions.append(path)

    def claim(path: Path, run_id: str, **kw: Any) -> RunStore:
        assert calls == ['resources'] and kw['model_slots'] == SLOTS
        assert kw['needs_models'] and path == root
        calls.append('claim')
        h.store = original_claim(path, run_id, **kw)
        h.install(monkeypatch)
        snapshot = h.store.write_snapshot

        def write(value: dict[str, Any]) -> None:
            snapshot(value)
            summary = value['summary']
            if summary['location']['phase'] == 'final-selection' and summary.get('final_recipe'):
                clock.after_utc_backstep(final_wall)

        monkeypatch.setattr(h.store, 'write_snapshot', write)
        return h.store

    monkeypatch.setattr(cli, 'official_four_single', lambda *a: RECIPE)
    monkeypatch.setattr(application, 'official_four_single', lambda *a: RECIPE)
    monkeypatch.setattr(cli, 'validate_tuning_launch', admit)
    monkeypatch.setattr(application, 'validate_tuning_launch', admit)
    monkeypatch.setattr(source, 'source_identity', lambda: h.source)
    monkeypatch.setattr(application, 'make_resources', make_resources)
    monkeypatch.setattr(application, 'prepare_device', prepare)
    monkeypatch.setattr(RunStore, 'claim', claim)
    assert cli.main(run_args(root)) == (0 if fits == 7 else 3)
    status = json.loads(capsys.readouterr().out)
    assert calls == ['resources', 'claim', 'device'] and admissions == [root, root]
    assert (status['scientific_status'], status['artifact_integrity'], status['report_status']) == (
        'SUCCEEDED' if fits == 7 else 'STOPPED', 'VERIFIED', 'SAVED')
    saved = h.saved()
    summary = saved['summary']
    assert saved['policy']['deadline_utc'] == h.res.meter._policy.deadline_utc
    assert saved['policy']['request']['gpu_uuid'] == GPU_UUID
    assert len(summary['fits']) == h.loads == fits
    assert h.tests == (1 if fits == 7 else 0)
    if fits:
        assert summary['fits'][0]['budget']['remaining_at_admission_seconds'] == 13200.
    if fits == 7:
        assert summary['fits'][-1]['budget']['remaining_at_admission_seconds'] == 9900.
    else:
        assert status['scientific_reason'] == 'INSUFFICIENT_REMAINING'
        assert summary['location']['remaining_seconds'] == pytest.approx(13199.999 if not fits else 9899.999)
    assert (root / 'result' / TUNING.run_id / 'index.html').read_bytes().count(b'<polyline') == fits


def test_native_entry_wall_deadline_stops_before_claim_after_utc_backstep(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clock = NativeClock(monkeypatch)
    root = tmp_path / 'unclaimed'

    def preclaim_path(path: Path) -> Path:
        if path == root:
            assert clock.wall == 2.  # The Meter has been constructed by this point.
            clock.after_utc_backstep(28800.)
        return path

    def forbid_claim(*args: object, **kwargs: object) -> None:
        pytest.fail('claim reached after 28800 seconds from CLI entry')

    monkeypatch.setattr(cli, 'validate_tuning_launch', lambda *a, **kw: None)
    monkeypatch.setattr(source, 'no_reparse', preclaim_path)
    monkeypatch.setattr(RunStore, 'claim', forbid_claim)
    assert cli.main(run_args(root)) == 3
    status = json.loads(capsys.readouterr().out)
    assert status['reason'] == 'WALL_LIMIT' and status['scientific_status'] == 'UNKNOWN'
    assert not root.exists()


def test_make_resources_inherits_native_utc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(application, 'Clocks', lambda: Clocks(lambda: 0., lambda: 0., lambda: NOW))
    monkeypatch.setattr(resources_module, 'production_rss_bytes', lambda: 32)
    resources = application.make_resources(TUNING, started_at=NOW)
    assert (resources.meter._deadline - NOW).total_seconds() == 28800
    assert resources.meter._policy.optimizer_updates == 93600
    assert resources.meter._policy.forward_rows == 520262144
