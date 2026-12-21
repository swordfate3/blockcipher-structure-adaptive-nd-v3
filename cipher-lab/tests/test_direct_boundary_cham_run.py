"""Drive all 12 CHAM slots through the real CLI/owner with only artificial providers."""
from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.cross_structure_state_pair.data import Panel, Words
from cipher_lab_plugins.direct_block.direct_boundary_cham import (
    cli,
    config,
    data,
    runtime,
    training,
)
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.routed64_completion import data as binding
from cipher_lab_plugins.direct_block.routed64_completion import key_archive as new_archive
from cipher_lab_plugins.direct_block.routed64_frontier import key_archive as old_archive

from cipher_lab.artifacts import ArtifactError, RunStore, _mapping, read_saved
from cipher_lab.ciphers import prefix64
from cipher_lab.cli import main
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter


@pytest.mark.parametrize('fault', [
    '', 'restore', 'dev', 'readback', 'rewrite', 'kat', 'archive', 'archive_pin', 'cpu',
    'win', 'win_open', 'win_read', 'win_sealed',
])
def test_fake_matrix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', {'train': 6, 'dev': 4, 'test': 4})
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 4)
    monkeypatch.setattr(config, 'CAPS', config.counts())
    monkeypatch.setattr(config, 'CHUNK_ROWS', 4)
    now = datetime(2026, 12, 20, tzinfo=UTC)
    wall = cpu = 0.
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(lambda: wall, lambda: cpu, lambda: now))
    monkeypatch.setattr(training, 'seeded_order', lambda rows, seed: (
        lambda epoch: np.roll(np.arange(rows, dtype=np.intp), epoch)))
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, '_device', lambda: {'logical_device': 'cuda:0'})
    monkeypatch.setattr(runtime, 'configure', lambda _: {'artificial': True})
    identity = {'plugins/direct_boundary_cham.py': 'a' * 64}
    monkeypatch.setattr(cli, 'source_identity', lambda: identity)
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(identity))
    old, new = bytes(range(80)), bytes(range(100, 164))
    old_sha, new_sha = sha256(old).hexdigest(), sha256(new).hexdigest()
    if fault != 'archive_pin':
        monkeypatch.setattr(data, '_COMPLETION_SHA256', new_sha)
    settings = binding._Settings(old_sha=old_sha)
    monkeypatch.setattr(binding, '_Settings', lambda: settings)
    for env, digest in (('ROUTED64_KEY_ARCHIVE', old_sha),
                        ('ROUTED64_COMPLETION_KEY_ARCHIVE', new_sha)):
        monkeypatch.setenv(env, str(tmp_path / env / 'keys.bin'))
        monkeypatch.setenv(env + '_SHA256', digest)
    if fault == 'archive':
        monkeypatch.delenv('ROUTED64_COMPLETION_KEY_ARCHIVE_SHA256')

    kats: list[str] = []
    archives: list[str] = []
    observations: list[tuple[str, str, str]] = []
    domains: set[tuple[str, str]] = set()
    readbacks: list[str] = []
    windows = fault.startswith('win')
    opened: list[str] = []
    held: set[int] = set()
    closed: list[int] = []
    slot_count = len(config.SLOTS)

    def open_model(path: str, access: int, share: int, security: None, creation: int,
                   flags: int, template: None) -> int | None:
        assert (access, share, security, creation, flags, template) == (
            0x80000000, 1, None, 3, 0x00200000, None)
        assert len(readbacks) == slot_count
        opened.append(Path(path).name)
        if fault == 'win_open' and len(opened) == slot_count:
            return ctypes.c_void_p(-1).value
        held.add(len(opened))
        return len(opened)

    def close_model(handle: int) -> int:
        held.remove(handle)
        closed.append(handle)
        return 1

    def inspect_model(handle: int, info_class: int, attributes: ctypes.Array[ctypes.c_uint32],
                      size: int) -> int:
        assert handle in held and (info_class, size) == (9, 8)
        attributes[0] = 0x80  # FILE_ATTRIBUTE_NORMAL
        return 1

    kernel = SimpleNamespace(CreateFileW=Mock(side_effect=open_model),
                             GetFileInformationByHandleEx=Mock(side_effect=inspect_model),
                             CloseHandle=Mock(side_effect=close_model))
    monkeypatch.setattr(training, '_PLATFORM', 'win32' if windows else 'linux')
    if windows:
        monkeypatch.setattr(ctypes, 'WinDLL', lambda *_args, **_kw: kernel, raising=False)
        real_event = RunStore.append_event

        def append_event(store: RunStore, event: dict[str, object]) -> None:
            if event['kind'] == 'test_admitted':
                assert held == set(range(1, slot_count + 1))
            real_event(store, event)

        monkeypatch.setattr(RunStore, 'append_event', append_event)
    expected_keys: dict[tuple[str, str], bytes] = {}
    for blob, layout in ((old, old_archive.KEY_LAYOUT), (new, new_archive.KEY_LAYOUT)):
        offset = 0
        for cipher, width in layout:
            for key_id in config.KEY_IDS:
                expected_keys[cipher, key_id] = blob[offset:offset + width]
                offset += width

    def verify(cipher: str) -> int:
        kats.append(cipher)
        return 33 if fault == 'kat' else 34

    def read_archive(kind: str, path: Path, digest: str) -> bytes:
        assert kats == ['cham']
        assert not path.exists()
        assert digest == (old_sha if kind == 'old' else new_sha)
        archives.append(kind)
        return old if kind == 'old' else new

    seen_blocks: dict[tuple[str, str], list[int]] = {}

    def encrypt(cipher: str, points: Words, key: bytes, rounds: int) -> Words:
        assert archives == ['old', 'new']
        active = observations[-1]
        slot, split, _ = active
        expected_cipher, expected_round, key_id = config.CELLS[slot]
        assert (cipher, rounds, key) == (expected_cipher, expected_round,
                                         expected_keys[cipher, key_id])
        assert not points.flags.writeable and 0 < len(points) <= 4
        seen_blocks.setdefault((slot, split), []).extend(points.tolist())
        return points.copy()

    def no_sample(*_args: object, **_kwargs: object) -> Words:
        pytest.fail('unexpected historical sampler')

    monkeypatch.setattr(prefix64, 'verify_public', verify)
    monkeypatch.setattr(binding, '_api', lambda: binding._API(
        lambda p, h: read_archive('old', p, h), lambda p, h: read_archive('new', p, h),
        no_sample, encrypt, verify))
    positions = {cipher: i for i, cipher in enumerate(config.ROUNDS)}

    def draw(split: str, purpose: str, seed: int, words: int, domain: str) -> bytes:
        assert seed == 20261213
        cipher = domain.removeprefix(config.DOMAIN + '/')
        assert cipher in positions
        domains.add((cipher, split))
        if purpose == 'masks':
            raw = [0, config.DIFFERENCES[cipher], *range(2, words)]
        elif purpose == 'anchors':
            split_id = list(config.SPLIT_ROWS).index(split) + 1
            first = ((positions[cipher] + 1) << 60) | (split_id << 48)
            raw = list(range(first, first + words))
        else:
            assert purpose == 'order'
            raw = list(reversed(range(words)))
        return np.array(raw, dtype='<u8').tobytes()

    monkeypatch.setattr(data, '_draw', draw)
    real_panels = data.production

    def make_panels(meter: Meter) -> data.Panels:
        provider = real_panels(meter)

        def panel(slot: str, split: str) -> Panel:
            if split == 'test':
                assert len(readbacks) == 2 * slot_count
                assert sum(s == 'dev' for _, s, _ in observations) == slot_count
                assert not held
            observations.append((slot, split, 'panel'))
            return provider.panel(slot, split)

        def admit_test() -> None:
            if windows:
                assert held == set(range(1, slot_count + 1))
            provider.admit_test()

        return data.Panels(provider.audit, panel, admit_test)

    monkeypatch.setattr(data, 'production', make_panels)
    real_read = RunStore.read_model

    def read_model(store: RunStore, ref: str, digest: str, limit: int) -> bytes:
        readbacks.append(ref)
        if windows and len(readbacks) > slot_count:
            assert held == set(range(1, slot_count + 1))
        if fault in ('readback', 'win_read') and len(readbacks) == 2 * slot_count:
            raise ValueError('fake archive failure')
        if fault == 'win_sealed' and len(readbacks) == 2 * slot_count:
            path = root / 'models' / config.RUN_ID / ref.removeprefix('model/')
            path.write_bytes(b'corrupt')
        raw = real_read(store, ref, digest, limit)
        if fault == 'rewrite' and len(readbacks) == 2 * slot_count:
            first = root / 'models' / config.RUN_ID / f'{config.SLOTS[0]}.pt'
            info = first.stat()
            first.write_bytes(config.SLOTS[0].encode('ascii'))
            os.utime(first, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))
        return raw

    monkeypatch.setattr(RunStore, 'read_model', read_model)

    class Engine:
        def __init__(self, slot: str) -> None:
            self.slot = slot
            self.steps = 0
            self.restored = False

        def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
            assert not self.restored and inputs.shape[1] == 128
            assert np.isin(inputs, (0., 1.)).all()
            return lambda labels: .7

        def update(self) -> None:
            nonlocal wall, cpu
            self.steps += 1
            if fault == 'cpu':
                cpu = 72 * 3600.
            elif wall == 0:
                wall = cpu = 25 * 3600.

        def dump(self) -> bytes:
            assert self.steps == 4
            return self.slot.encode('ascii')

        def restore(self, raw: bytes) -> None:
            assert not self.restored and raw == self.dump()
            if fault == 'restore' and self.slot == config.SLOTS[-1]:
                raise ValueError('fake strict restoration failure')
            self.restored = True

        def predict(self, inputs: Floats) -> Floats:
            assert self.restored
            if fault == 'dev' and self.slot == config.SLOTS[-1]:
                return np.full((len(inputs), 1), np.nan, dtype=np.float32)
            return np.zeros((len(inputs), 1), dtype=np.float32)

    monkeypatch.setattr(runtime, 'make_engine', lambda _device, slot, _arm: Engine(slot))
    cfg = tmp_path / 'recipe.json'
    cfg.write_text(json.dumps(config.recipe()), encoding='utf8')
    root = tmp_path / 'output'
    root.mkdir()
    result = main(['run', '--plugin', cli.__name__, '--config', str(cfg), '--root', str(root),
                   '--run-id', config.RUN_ID, '--deadline-utc',
                   (now + timedelta(hours=72)).isoformat()])
    if fault == 'win_sealed':
        saved = json.loads((root / 'data' / config.RUN_ID / 'run.json').read_text())
    else:
        saved = read_saved(root, config.RUN_ID)
    summary = _mapping(saved['summary'])
    if windows:
        assert opened == [f'{slot}.pt' for slot in config.SLOTS]
        assert not held
        assert closed == list(range(slot_count - (1 if fault == 'win_open' else 0), 0, -1))
    if fault == 'win_sealed':
        assert result == 4
        assert saved['status'] == 'FAILED'
        assert set(summary) == {'reason', 'arms'}
        assert summary['reason'] == 'HASH_MISMATCH'
        evidence_arms = _mapping(summary['arms'])
        assert evidence_arms.keys() == set(config.SLOTS)
        for slot in config.SLOTS:
            arm = _mapping(evidence_arms[slot])
            assert arm['best_reloaded'] is True
            dev = _mapping(arm['dev'])
            assert (dev['rows'], dev['correct']) == (4, 2)
        counts = _mapping(saved['counts'])
        for key, amount in config.counts(test=False).items():
            assert counts[f'attempted_{key}'] == counts[f'completed_{key}'] == amount
        assert counts['attempted_real_blocks'] == 274
        assert all(split != 'test' for _, split, _ in observations)
        assert sum(split == 'train' for _, split, _ in observations) == slot_count
        assert sum(split == 'dev' for _, split, _ in observations) == slot_count
        assert len(readbacks) == 2 * slot_count
        assert not held and closed == list(range(slot_count, 0, -1))
        assert not list((root / 'result' / config.RUN_ID).iterdir())
        return
    if fault not in ('', 'win'):
        assert result == (3 if fault == 'cpu' else 4)
        assert saved['status'] == ('STOPPED' if fault == 'cpu' else 'FAILED')
        assert summary['test_admitted'] is False
        assert all(split != 'test' for _, split, _ in observations)
        if fault in ('kat', 'archive', 'archive_pin'):
            assert not archives and not observations
        if fault == 'kat':
            counts = _mapping(saved['counts'])
            assert counts['attempted_real_blocks'] == 34
            assert counts['completed_real_blocks'] == 0
        if fault == 'rewrite':
            assert len(readbacks) == 2 * slot_count and summary['reason'] == 'HASH_MISMATCH'
        if fault == 'cpu':
            assert summary['reason'] == 'CPU_LIMIT'
        if fault == 'win_open':
            assert len(readbacks) == slot_count and summary['reason'] == 'READ_FAILED'
        if fault == 'win_read':
            assert len(readbacks) == 2 * slot_count
            assert summary['reason'] == 'TEST_READBACK_FAILED'
        return

    assert result == 0 and saved['status'] == 'SUCCEEDED'
    assert summary['test_admitted'] is True
    assert kats == ['cham']
    assert archives == ['old', 'new']
    assert len(domains) == 3
    for cipher, levels in config.ROUNDS.items():
        for split in config.SPLIT_ROWS:
            first_slot = f'{cipher}-r{levels[0]}-k01'
            words = seen_blocks[first_slot, split]
            masks = [a ^ b for a, b in zip(words[::2], words[1::2], strict=True)]
            assert 0 not in masks and masks.count(config.DIFFERENCES[cipher]) * 2 == len(masks)
            for slot, (name, _, _) in config.CELLS.items():
                if name == cipher:
                    assert seen_blocks[slot, split] == words
    assert {p.name for p in (root / 'models' / config.RUN_ID).iterdir()} == {
        f'{slot}.pt' for slot in config.SLOTS}
    counts = _mapping(saved['counts'])
    for key, amount in config.CAPS.items():
        assert counts[f'attempted_{key}'] == counts[f'completed_{key}'] == amount
    data_dir = root / 'data' / config.RUN_ID
    events = [json.loads(line) for line in (data_dir / 'events.jsonl').read_text().splitlines()]
    kinds = [event['kind'] for event in events]
    assert kinds.count('epoch') == 24
    assert kinds.count('dev_complete') == kinds.count('test_complete') == 12
    assert kinds.index('test_admitted') > max(i for i, k in enumerate(kinds) if k == 'dev_complete')
    reports = root / 'result' / config.RUN_ID
    assert {p.name for p in reports.iterdir()} == {'report.md', 'index.html', 'source.json'}
    report_text = (reports / 'report.md').read_text(encoding='utf8')
    assert '2 / 4' in report_text
    assert '按 12 项' in report_text and '按 40 项' not in report_text
    assert 'CHAM' in report_text and 'r27–32' in report_text
    source = json.loads((reports / 'source.json').read_text(encoding='utf8'))
    assert source['run_sha256'] == saved['run_sha256']
    assert saved['source'] == identity


def test_real_runstore_read_model_failure_seals_and_records_receipt(tmp_path: Path) -> None:
    identity = {'plugins/direct_boundary_cham.py': 'b' * 64}
    root = tmp_path / 'store'
    store = RunStore.claim(root, 'fake-cham-read', output_bytes=1_000_000, needs_models=True,
                           model_slots=('slot',), source_supplier=lambda: identity)
    now = datetime(2026, 12, 20, tzinfo=UTC)
    policy = Policy(2, 3600, 3600, (now + timedelta(hours=1)).isoformat(), 100, 0, 1_000_000,
                    1_000_000, 100, 100)
    meter = Meter(policy, Clocks(lambda: 0., lambda: 0., lambda: now), lambda: 1)
    store._failure_counts_supplier = meter.snapshot
    ref = store.write_model('slot', b'checkpoint-bytes')
    digest = sha256(b'checkpoint-bytes').hexdigest()
    assert store.read_model(ref, digest, 1024) == b'checkpoint-bytes'
    with pytest.raises(ArtifactError, match='HASH_MISMATCH'):
        store.read_model(ref, '0' * 64, 1024)
    assert store._sealed
    with pytest.raises(ArtifactError, match='FINALIZED'):
        store.write_snapshot({'summary': {}})
    saved = read_saved(root, 'fake-cham-read')
    assert saved['status'] == 'FAILED'
    assert _mapping(saved['summary'])['reason'] == 'HASH_MISMATCH'
    assert 'attempted_real_blocks' in _mapping(saved['counts'])


def test_gate_only_cham_and_meters_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 12, 20, tzinfo=UTC)
    policy = Policy(2, 3600, 3600, (now + timedelta(hours=1)).isoformat(), 100, 0, 1_000_000,
                    1_000_000, 100, 100)
    calls: list[str] = []

    def good(cipher: str) -> int:
        calls.append(cipher)
        return 34

    monkeypatch.setattr(prefix64, 'verify_public', good)
    meter = Meter(policy, Clocks(lambda: 0., lambda: 0., lambda: now), lambda: 1)
    data.gate(meter)
    counts = meter.snapshot()
    assert calls == ['cham']
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 34

    for outcome in ('raise', 'short'):
        meter = Meter(policy, Clocks(lambda: 0., lambda: 0., lambda: now), lambda: 1)

        def bad(cipher: str, outcome: str = outcome) -> int:
            calls.append(cipher)
            if outcome == 'raise':
                raise RuntimeError('public mismatch')
            return 33

        monkeypatch.setattr(prefix64, 'verify_public', bad)
        with pytest.raises(ValueError, match='public gate failed'):
            data.gate(meter)
        counts = meter.snapshot()
        assert counts['attempted_real_blocks'] == 34
        assert counts['completed_real_blocks'] == 0


def test_panel_bounds_and_early_test_rejected(monkeypatch: pytest.MonkeyPatch,
                                             tmp_path: Path) -> None:
    monkeypatch.setattr(config, 'SPLIT_ROWS', {'train': 6, 'dev': 4, 'test': 4})
    monkeypatch.setattr(config, 'CHUNK_ROWS', 4)
    now = datetime(2026, 12, 20, tzinfo=UTC)
    policy = Policy(2, 3600, 3600, (now + timedelta(hours=1)).isoformat(), 1000, 0, 1_000_000,
                    1_000_000, 100, 100)
    meter = Meter(policy, Clocks(lambda: 0., lambda: 0., lambda: now), lambda: 1)
    old, new = bytes(range(80)), bytes(range(100, 164))
    old_sha, new_sha = sha256(old).hexdigest(), sha256(new).hexdigest()
    monkeypatch.setattr(data, '_COMPLETION_SHA256', new_sha)
    settings = binding._Settings(old_sha=old_sha)
    monkeypatch.setattr(binding, '_Settings', lambda: settings)
    for env, digest in (('ROUTED64_KEY_ARCHIVE', old_sha),
                        ('ROUTED64_COMPLETION_KEY_ARCHIVE', new_sha)):
        monkeypatch.setenv(env, str(tmp_path / env / 'keys.bin'))
        monkeypatch.setenv(env + '_SHA256', digest)

    def read_archive(kind: str, _path: Path, _digest: str) -> bytes:
        return old if kind == 'old' else new

    monkeypatch.setattr(binding, '_api', lambda: binding._API(
        lambda p, h: read_archive('old', p, h), lambda p, h: read_archive('new', p, h),
        lambda *a, **k: pytest.fail('sampler'), lambda c, pts, key, r: pts.copy(),
        lambda cipher: 34))
    panels = data.production(meter)
    with pytest.raises(ValueError, match='invalid panel request'):
        panels.panel('cham-r26-k01', 'train')
    with pytest.raises(ValueError, match='incomplete global panel gate'):
        panels.admit_test()
