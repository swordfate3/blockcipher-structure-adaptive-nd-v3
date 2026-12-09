from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.cross_structure_state_pair import cli, config, score, training
from cipher_lab_plugins.direct_block.fit import Floats, Indices, Labels

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.execution import Clocks, Meter

_NOW = datetime(2026, 12, 9, tzinfo=UTC)
_DEADLINE = _NOW + timedelta(hours=1)
_GLOBAL_STOPS = {'global_wall': 'WALL_LIMIT', 'deadline': 'DEADLINE'}
_ROWS = {'train': 6, 'dev': 4, 'test': 8}
_REPORT_REF = 'plugins/cipher_lab_plugins/direct_block/cross_structure_state_pair/report.py'
_SOURCE = {_REPORT_REF: 'a' * 64}
_DIGEST = 'b' * 64


class Panel:
    def __init__(self, split: str) -> None:
        self.labels = np.tile(np.array([[0], [1]], dtype=np.uint8), (_ROWS[split] // 2, 1))

    def __len__(self) -> int:
        return len(self.labels)

    def batch(self, indices: Indices) -> tuple[Floats, Labels]:
        return np.zeros((len(indices), 128), dtype=np.float32), self.labels[indices]


@pytest.mark.parametrize('fault', [
    '', 'kat', 'dev', 'restore', 'tamper', 'dev_tamper', 'report_tamper',
    'wall', 'global_wall', 'deadline', 'endpoint', 'test',
])
def test_owned_fake_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', _ROWS)
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 4)
    monkeypatch.setattr(config, 'CAPS', config.count_caps())
    if fault == 'global_wall':
        monkeypatch.setattr(config, 'WALL_SECONDS', 3600)
    latest: dict[str, list[str]] = {}
    wall, now = 0., _NOW
    stopped = fault == 'wall' or fault in _GLOBAL_STOPS

    class Panels:
        def __init__(self, cipher: str, meter: Meter) -> None:
            self.sizes: dict[str, int] = {}
            self.audit: dict[str, object] = {
                'rows': 0, 'split_rows': self.sizes,
                'state_pair_sha256': _DIGEST, 'label_sha256': _DIGEST,
            }
            self.cipher, self.meter = cipher, meter
            self.events = latest[cipher] = []

        def panel(self, split: str, rounds: int) -> Panel:
            if split == 'test':
                assert self.events[:4] == ['restored-c7', 'dev-c7', 'restored-c10', 'dev-c10']
                summary = cast(dict[str, object], read_saved(tmp_path, config.RUN_ID)['summary'])
                arms = cast(dict[str, dict[str, object]], summary['arms'])
                for r in config.ROUNDS:
                    arm = arms[f'{self.cipher}-c{r}']
                    assert arm['best_reloaded'] is True and score.valid_metrics(
                        arm['dev'], _ROWS['dev'],
                    )
                self.events.append(f'test-c{rounds}')
            rows = self.sizes[split] = _ROWS[split]
            self.audit['rows'] = sum(self.sizes.values())
            entry = cast(dict[str, object], self.audit.setdefault(split, {
                'rows': rows, 'state_pair_sha256': _DIGEST, 'label_sha256': _DIGEST,
                'output_sha256': {}, 'coverage': {
                    'positive_rows': rows // 2, 'negative_rows': rows // 2,
                    'candidate_rows': rows, 'prior_endpoint_rejections': 0,
                    'mask_rejections': 0, 'within_split_endpoint_rejections': 0,
                },
            }))
            panel = Panel(split)
            units = 2 * len(panel)
            self.meter.reserve('real_blocks', units)
            if self.cipher == 'skinny' and fault == 'endpoint' and (split, rounds) == ('test', 10):
                raise ValueError('private provider detail')
            self.meter.complete('real_blocks', units)
            cast(dict[str, str], entry['output_sha256'])[f'c{rounds}'] = _DIGEST
            return panel

    class Engine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.cipher, self.arm = slot.split('-')
            self.restored = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            return lambda labels: .7

        def update(self) -> None:
            pass

        def predict(self, inputs: Floats) -> Floats:
            assert self.restored
            if self.cipher == 'skinny' and fault == 'dev' and self.arm == 'c10':
                return np.full((len(inputs), 1), np.nan, dtype=np.float32)
            if len(latest[self.cipher]) < 4:
                if self.cipher == 'skinny' and self.arm == 'c10' and fault == 'dev_tamper':
                    (tmp_path / 'models' / config.RUN_ID / 'skinny-c7.pt').write_bytes(b'corrupt')
                latest[self.cipher].append(f'dev-{self.arm}')
            return np.zeros((len(inputs), 1), dtype=np.float32)

        def dump(self) -> bytes:
            if self.cipher == 'skinny' and self.arm == 'c10' and fault == 'tamper':
                (tmp_path / 'models' / config.RUN_ID / 'skinny-c7.pt').write_bytes(b'corrupt')
            return self.slot.encode('ascii')

        def restore(self, raw: bytes) -> None:
            assert raw == self.slot.encode('ascii')
            if self.cipher == 'skinny' and self.arm == 'c10' and fault == 'restore':
                raise ValueError('private provider detail')
            self.restored = True
            latest[self.cipher].append(f'restored-{self.arm}')

    def gate(cipher: str) -> int:
        nonlocal wall, now
        if cipher != config.CIPHERS[0]:
            saved = read_saved(tmp_path, config.RUN_ID)
            summary = cast(dict[str, dict[str, object]], saved['summary'])
            assert list(summary['ciphers']) == sorted(config.CIPHERS[:config.CIPHERS.index(cipher)])
        if cipher == 'skinny':
            if fault == 'wall':
                wall += config.CIPHER_WALL_SECONDS
            elif fault == 'global_wall':
                wall += config.WALL_SECONDS
            elif fault == 'deadline':
                now = _DEADLINE
        return 21 if cipher == 'skinny' and fault == 'kat' else 22

    def score_test(labels: Labels, c7: Floats, c10: Floats) -> dict[str, object]:
        if fault == 'test' and 'skinny' in latest:
            raise ValueError('private provider detail')
        return score.test(labels, c7, c10)

    def make_engine(slot: str, arm: dict[str, object]) -> Engine:
        arm.update(parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
                   input_bits=config.INPUT_BITS,
                   checkpoint_identity=f'{config.METHOD}/{slot}/e{config.EPOCHS}')
        return Engine(slot)

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(
            meter, store, summary, kat_blocks=dict.fromkeys(config.CIPHERS, 22),
            gate=gate, make_panels=Panels, make_engine=make_engine,
            measure=score.measure, score_test=score_test,
            valid_metrics=score.valid_metrics, valid_test=score.valid_test,
        )

    render = cli._report

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        rendered = render(saved)
        if fault == 'report_tamper':
            (tmp_path / 'models' / config.RUN_ID / 'simon-c7.pt').write_bytes(b'corrupt')
        return rendered

    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, '_report', report)
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', lambda: _SOURCE)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.recipe()), encoding='utf-8')
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(_SOURCE))
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(lambda: wall, lambda: 0., lambda: now))
    args = ['run', '--config', str(path), '--root', str(tmp_path), '--run-id', config.RUN_ID,
            '--deadline-utc', _DEADLINE.isoformat()]
    assert cli.main(args) == (0 if not fault else 3 if stopped else 4)
    if fault in ('tamper', 'dev_tamper', 'report_tamper'):
        raw = json.loads((tmp_path / 'data' / config.RUN_ID / 'run.json').read_text())
        if fault == 'report_tamper':
            assert raw['status'] == 'SUCCEEDED'
            assert not (tmp_path / 'result' / config.RUN_ID / 'report.md').exists()
        else:
            assert raw['status'] == 'FAILED' and set(raw['summary']['ciphers']) == {'simon'}
            assert 'skinny' in latest and 'test-c7' not in latest['skinny']
        return
    saved = read_saved(tmp_path, config.RUN_ID)
    summary = cast(dict[str, object], saved['summary'])
    ciphers = cast(dict[str, object], summary['ciphers'])
    arms = cast(dict[str, object], summary['arms'])
    work = cast(dict[str, int], summary['work'])
    audits = cast(dict[str, dict[str, object]], summary['panel_audit'])
    kat = cast(dict[str, object], summary['kat'])
    assert 'private provider detail' not in json.dumps(saved)
    report_root = tmp_path / 'result' / config.RUN_ID
    report_source = json.loads((report_root / 'source.json').read_text(encoding='utf-8'))
    raw = (tmp_path / 'data' / config.RUN_ID / 'run.json').read_bytes()
    assert report_source['run_sha256'] == saved['run_sha256'] == sha256(raw).hexdigest()
    html = (report_root / 'index.html').read_text(encoding='utf-8')
    assert 'data-series="simon-c7"' in html
    if not fault:
        assert saved['status'] == 'SUCCEEDED' and summary['phase'] == 'COMPLETE'
        assert set(ciphers) == set(config.CIPHERS)
        assert set(arms) == set(config.SLOTS)
        counts = cast(dict[str, int], saved['counts'])
        for prefix in ('attempted', 'completed'):
            for unit, cap in config.work_caps().items():
                assert work[f'{prefix}_{unit}'] == (110 if unit == 'kat_blocks' else cap)
            assert counts[f'{prefix}_real_blocks'] == config.work_caps()['suffix_endpoints'] + 110
            assert counts[f'{prefix}_forward_rows'] == config.CAPS['forward_rows']
            assert counts[f'{prefix}_optimizer_updates'] == config.CAPS['optimizer_updates']
    else:
        assert saved['status'] == ('STOPPED' if stopped else 'FAILED')
        assert set(ciphers) == {'simon'}
        if fault in _GLOBAL_STOPS:
            reason = _GLOBAL_STOPS[fault]
            assert summary['reason'] == reason
            assert f'STOPPED / KAT / {reason}' in html
            assert set(latest) == {'simon'}
        assert 'simeck' not in latest
        assert ('test-c7' in latest.get('skinny', [])) is (fault in ('endpoint', 'test'))
        assert 'data-series="skinny-c7"' not in html
        if fault == 'kat':
            assert kat['skinny'] == {'expected_blocks': 22, 'verified_blocks': None}
        if fault == 'test':
            assert 'test' in audits['skinny']
        if fault == 'endpoint':
            entry = cast(dict[str, object], audits['skinny']['test'])
            assert entry['output_sha256'] == {'c7': _DIGEST}
            assert work['attempted_suffix_endpoints'] - work['completed_suffix_endpoints'] == 16
