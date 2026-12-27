"""Stage P2 PRESENT-80 R8 multi-round peel-pair tests: default artificial, --science real.

Every default unit test uses pure toy XOR seams and poisons all real PRESENT cipher
entry points (H3 isolation). The single ``@pytest.mark.science`` test runs in an isolated
subprocess, spending the 23-block public PRESENT-80 KAT and a synthetic micro cycle.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.present_r8_inv_pred import model as inv_model
from cipher_lab_plugins.direct_block.present_r8_peel_pair import (
    config,
    data,
    report,
    runtime,
    score,
    training,
)
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import data as base

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.ciphers import present, present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / 'configs' / 'direct-block-present-r8-peel-pair.json'
_NOW = datetime(2026, 12, 27, 0, 0, 0, tzinfo=UTC)


def _forbidden(*_args: object, **_kwargs: object) -> Any:
    raise AssertionError('real PRESENT cipher entry point forbidden in default unit tests')


@pytest.fixture(autouse=True)
def _poison_present_ciphers(monkeypatch: pytest.MonkeyPatch,
                            request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker('science') is not None:
        return
    monkeypatch.setattr(present, 'encrypt_many', _forbidden)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', _forbidden)
    monkeypatch.setattr(present_prefix, '_encrypt_into', _forbidden)
    monkeypatch.setattr(present_prefix, '_round_keys', _forbidden)
    monkeypatch.setattr(present_prefix, '_p_layer_table', _forbidden)


def _toy_key_mask(kw: tuple[int, int, int], rnd: int) -> int:
    return ((kw[0] ^ (kw[1] << 32) ^ (kw[2] << 17) ^ (rnd * 0x9E3779B97F4A7C15))
            & 0xFFFFFFFFFFFFFFFF)


def _toy_scalar(points: tuple[int, ...], kw: tuple[int, int, int], rounds: int) -> tuple[int, ...]:
    if rounds == 31:
        for pt, vec_kw, ans in data._KAT_VECTORS:
            if points == (pt,) and kw == vec_kw:
                return (ans,)
    mask = _toy_key_mask(kw, rounds)
    return tuple((pt ^ mask) & 0xFFFFFFFFFFFFFFFF for pt in points)


def _toy_prefixes(points: data.Words, kw: tuple[int, int, int],
                  rounds: tuple[int, ...]) -> data.Matrix:
    out = np.empty((len(points), len(rounds)), dtype=np.uint64)
    for col, rnd in enumerate(rounds):
        vals = _toy_scalar(tuple(int(x) for x in points), kw, rnd)
        out[:, col] = np.array(vals, dtype=np.uint64)
    return np.ascontiguousarray(out)


def _toy_seams() -> data._Seams:
    return data._Seams(prefixes=_toy_prefixes, scalar=_toy_scalar)


def _policy(caps: dict[str, int] | None = None) -> Policy:
    c: dict[str, int] = (
        {k: int(cast(int, v)) for k, v in config.CAPS.items()} if caps is None else caps
    )
    return Policy(
        schema=2,
        deadline_utc=(_NOW + timedelta(hours=2)).isoformat(),
        wall_seconds=3600,
        cpu_seconds=3600,
        rss_stop_bytes=4 * 2**30,
        output_bytes=64 * 2**20,
        real_blocks=c['real_blocks'],
        null_words=c['null_words'],
        optimizer_updates=c['optimizer_updates'],
        forward_rows=c['forward_rows'],
    )


def _clocks() -> Clocks:
    return Clocks(wall=lambda: 0.0, cpu=lambda: 0.0, utc=lambda: _NOW)


@contextmanager
def _fake_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[bytes]:
    raw = bytes((i * 13 + 7) & 0xFF for i in range(80))
    key_dir = tmp_path / 'labels'
    key_dir.mkdir(mode=0o700)
    os.chmod(key_dir, 0o700)
    path = key_dir / 'keys.bin'
    path.write_bytes(raw)
    os.chmod(path, 0o600)
    digest = sha256(raw).hexdigest()
    monkeypatch.setenv(config.KEY_ARCHIVE_ENV, str(path))
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, digest)
    monkeypatch.setattr(config, 'KEY_ARCHIVE_SHA256', digest)
    yield raw


class _FakeEngine:
    def __init__(self, slot: str, arm: dict[str, object], bias: float) -> None:
        self.slot = slot
        self.bias = bias
        self.saved: bytes | None = None
        identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
        arm.update(parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
                   input_bits=config.INPUT_BITS, checkpoint_identity=identity)

    def train_forward(self, inputs: data.Floats) -> Callable[[data.Labels], float | None]:
        assert inputs.ndim == 2 and inputs.shape[1] == config.INPUT_BITS

        def backward(labels: data.Labels) -> float:
            assert labels.shape == (len(inputs), 1)
            return 0.5

        return backward

    def update(self) -> None:
        return None

    def predict(self, inputs: data.Floats) -> data.Floats:
        # Deterministic per-arm logit signal depending on input parity and bias.
        sign = np.where((inputs[:, 0] > 0.5) ^ (inputs[:, 64] > 0.5), 1.0, -1.0)
        return (sign * self.bias).astype(np.float32).reshape(-1, 1)

    def dump(self) -> bytes:
        self.saved = f'ckpt:{self.slot}'.encode()
        return self.saved

    def restore(self, raw: bytes) -> None:
        if raw != self.saved:
            raise ValueError('checkpoint mismatch')


def _mini_patch(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    sizes = {'train': 16, 'dev': 8, 'test': 8}
    monkeypatch.setattr(config, 'SPLIT_ROWS', sizes)
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 4)
    monkeypatch.setattr(config, 'PREDICTOR_BATCH_SIZE', 4)
    monkeypatch.setattr(config, 'CHUNK_ROWS', 8)
    return sizes


def _run_mini_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                    ) -> tuple[dict[str, object], Path]:
    sizes = _mini_patch(monkeypatch)
    work_caps, count_caps = config.accounting(split_rows=sizes)
    policy = _policy({k: int(cast(int, v)) for k, v in count_caps.items()})
    meter = Meter(policy, _clocks(), lambda: 1024)
    fake_source = {report._REPORT_SOURCE: 'a' * 64}
    store = RunStore.claim(tmp_path, config.RUN_ID, needs_models=True,
                           output_bytes=policy.output_bytes, model_slots=config.SLOTS,
                           source_supplier=lambda: dict(fake_source))
    summary: dict[str, object] = {
        'method': config.METHOD, 'run_id': config.RUN_ID, 'phase': 'ADMISSION', 'retry_count': 0,
        'dev_selections': 0, 'active_key': None, 'active_slot': None, 'active_panel': None,
        'test_admitted': False, 'arms': {}, 'keys': {}, 'kat': {}, 'panel_audit': {},
        'work': training.empty_work(),
        'device': dict(logical_device=config.GPU_DEVICE,
                       physical_gpu_index=config.GPU_PHYSICAL_INDEX,
                       uuid=config.GPU_UUID, name=config.GPU_NAME,
                       total_bytes=48 * 2**30, visible_count=1,
                       free_bytes=config.GPU_FREE_BYTES),
    }
    with _fake_archive(tmp_path, monkeypatch):
        store.write_snapshot({'recipe': config.recipe(), 'policy': policy.to_dict(),
                              'counts': meter.snapshot(), 'summary': summary})
        seam = _toy_seams()

        def make_pred_factory(key_id: str) -> data.PredictorFactory:
            raw_key, _ = data.read_key(key_id)
            kw = data.key_words(raw_key)
            c8_mask = _toy_key_mask(kw, 8)

            def load_arm(peel_arm: str) -> data.Predict:
                target_round = config.PEEL_TARGET_ROUND[peel_arm]
                tgt_mask = _toy_key_mask(kw, target_round)
                xor_diff = c8_mask ^ tgt_mask

                def predict(inputs: data.Floats) -> data.Floats:
                    c8_words = base._words(inputs >= 0.5)
                    target_words = c8_words ^ np.uint64(xor_diff)
                    bits = base._binary(target_words).astype(np.float32)
                    return np.where(bits > 0.5, 4.0, -4.0).astype(np.float32)

                return predict

            return load_arm

        def make_panels(key_id: str, m: Meter, factory: data.PredictorFactory) -> data.Panels:
            return data._production(m, key_id, factory, seams=seam, sizes=sizes,
                                    chunk=8, batch=4, pack_rows=8)

        def make_engine(slot: str, arm: dict[str, object]) -> _FakeEngine:
            return _FakeEngine(slot, arm, bias=2.0)

        training.run(
            meter, store, summary, kat_blocks=config.KAT_BLOCK_LIMIT,
            gate=lambda m: data._verify_public(m, seam),
            make_panels=make_panels,
            make_predictor_factory=make_pred_factory,
            make_engine=make_engine,
        )

    saved = read_saved(tmp_path, config.RUN_ID)
    assert saved['status'] == 'SUCCEEDED'
    assert work_caps['fits'] == 12
    return saved, tmp_path


def test_config_json_matches_recipe_exactly() -> None:
    assert json.loads(_CONFIG.read_text(encoding='utf-8')) == config.recipe()
    assert len(config.ARMS) == 6 and len(config.SLOTS) == 12
    assert len(config.PAIRED) == 7 and config.CI_FAMILY == 26
    assert config.DIFFERENCE == 0xD00000 and config.KAT_BLOCK_LIMIT == 23
    work, counts = config.accounting()
    assert work['fits'] == 12
    assert work['prefix_blocks'] == 21_081_344
    assert work['predictor_rows'] == 63_244_032
    assert counts['real_blocks'] == 21_081_367
    assert counts['optimizer_updates'] == 4_687_680
    assert counts['forward_rows'] == 1_266_488_064


def test_public_unmix_algebraic_inv_p_layer() -> None:
    # Forward PRESENT pLayer: bit i -> 16*i mod 63 (bit 63 fixed).
    # Verify public_unmix(pLayer(x)) == x for all 64 single-bit basis vectors.
    basis = np.array([1 << i for i in range(64)], dtype=np.uint64)
    p_of_basis = np.array(
        [1 << (63 if i == 63 else (16 * i) % 63) for i in range(64)], dtype=np.uint64
    )
    recovered = data._checked_unmix(p_of_basis)
    assert np.array_equal(recovered, basis)
    # Order 3 check: P^{-3} = I.
    x = np.array([0x0123456789ABCDEF, 0xFEDCBA9876543210, 0x8000000000000001], dtype=np.uint64)
    assert np.array_equal(data.public_unmix(data.public_unmix(data.public_unmix(x))), x)
    with pytest.raises(ValueError):
        data.public_unmix(np.array([], dtype=np.uint64))


def test_key_archive_slices_and_key_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _fake_archive(tmp_path, monkeypatch) as raw:
        k1, sha1 = data.read_key('k01')
        k2, sha2 = data.read_key('k02')
        assert k1 == raw[0:10] and k2 == raw[16:26]
        assert sha1 == sha256(k1).hexdigest() and sha2 == sha256(k2).hexdigest()
        w1 = data.key_words(k1)
        assert len(w1) == 3 and 0 <= w1[2] < (1 << 16)
        assert (w1[0] | (w1[1] << 32) | (w1[2] << 64)) == int.from_bytes(k1, 'little')
    with pytest.raises(ValueError):
        data.read_key('k03')
    with pytest.raises(ValueError):
        data.key_words(b'short')


def test_score_six_arms_64_cell_joint_and_validation() -> None:
    rows = 32
    labels = np.array([0] * 16 + [1] * 16, dtype=np.uint8).reshape(rows, 1)
    rng = np.random.default_rng(123)
    logits = {arm: rng.normal(size=(rows, 1)).astype(np.float32) for arm in config.ARMS}
    out = score.test(labels, logits)
    assert score.valid_test(out, rows)
    joint = cast(list[list[int]], out['joint_correctness'])
    assert len(joint) == 2 and len(joint[0]) == 64 and len(joint[1]) == 64
    assert sum(joint[0]) == 16 and sum(joint[1]) == 16
    bad = deepcopy(out)
    cast(list[list[int]], bad['joint_correctness'])[0][0] += 1
    assert not score.valid_test(bad, rows)


def test_full_mini_cycle_and_report_rendering(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    saved, _ = _run_mini_cycle(tmp_path, monkeypatch)
    report.validate_complete(saved)
    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    md = files['report.md'].decode('utf-8')
    assert 'PRESENT-80 R8' in md and 'peeled-inv-3r' in md and 'oracle-true-r5' in md
    # Exact peel hits recorded for all 3 peeled arms across train/dev/test.
    audit_k01 = cast(dict[str, Any], cast(dict[str, Any], saved['summary'])['panel_audit']['k01'])
    for split in ('train', 'dev', 'test'):
        for arm in config.PEEL_ARMS:
            entry = audit_k01['peel_exact_blocks'][split][arm]
            assert entry['exact_blocks'] == entry['total_blocks']
            assert entry['both_exact_pairs'] == config.SPLIT_ROWS[split]


def test_report_rejects_unadmitted_test_and_forward_upper_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved, _ = _run_mini_cycle(tmp_path, monkeypatch)

    # 1) Reject test_forward_pairs exceeding claimed_test_panels * 6 * test_rows.
    stopped = deepcopy(saved)
    stopped['status'] = 'STOPPED'
    summary = cast(dict[str, Any], stopped['summary'])
    summary['reason'] = 'DEADLINE'
    summary['phase'] = 'TEST'
    summary['keys'].pop('k02')
    summary['panel_audit']['k02']['split_rows'].pop('test')
    summary['panel_audit']['k02']['plaintext_sha256'].pop('test')
    summary['panel_audit']['k02']['mask_sha256'].pop('test')
    summary['panel_audit']['k02']['label_sha256'].pop('test')
    summary['panel_audit']['k02']['peel_exact_blocks'].pop('test')
    summary['panel_audit']['k02']['rows'] = 24
    # Keep k02 test_forward_pairs inflated (2 keys worth instead of 1).
    with pytest.raises(ValueError, match='upper bound'):
        report.report_files(stopped)

    # 2) Reject test_admitted=False carrying any TEST forward pairs or TEST phase.
    unadmitted = deepcopy(saved)
    unadmitted['status'] = 'STOPPED'
    usum = cast(dict[str, Any], unadmitted['summary'])
    usum['reason'] = 'DEADLINE'
    usum['test_admitted'] = False
    usum['keys'] = {}
    with pytest.raises(ValueError, match='unadmitted TEST'):
        report.report_files(unadmitted)

    # 3) Reject compact FAILED fallback missing predictor_rows lower bound.
    compact = deepcopy(saved)
    compact['status'] = 'FAILED'
    csum = cast(dict[str, Any], compact['summary'])
    compact['summary'] = {'reason': 'WRITE_FAILED', 'keys': csum['keys']}
    # Valid compact fallback passes first:
    assert report.report_files(compact)
    # Tampering forward_rows below minimum fails closed:
    bad_compact = deepcopy(compact)
    cast(dict[str, Any], bad_compact['counts'])['completed_forward_rows'] -= 1
    with pytest.raises(ValueError, match='fallback TEST forward_rows'):
        report.report_files(bad_compact)


def test_runtime_predictor_archive_and_engine(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a synthetic Stage P1 checkpoint on CPU and verify exact archive size + load wiring.
    from cipher_lab_plugins.direct_block.cube_compare import checkpoint
    from cipher_lab_plugins.direct_block.present_r8_inv_pred import identity as inv_id

    with _fake_archive(tmp_path, monkeypatch):
        _, key_sha = data.read_key('k01')
        slot = config.PREDICTOR_SLOTS['k01']['peeled-inv-2r']
        desc = inv_id.descriptor(slot, key_sha256=key_sha,
                                 source_sha256=config.PREDICTOR_SOURCE_SHA256)
        net = inv_model.build()
        raw = checkpoint.dump(net, identity=inv_id.literal(desc))
        assert len(raw) == config.PREDICTOR_BYTES
        digest = sha256(raw).hexdigest()
        model_dir = tmp_path / 'models'
        model_dir.mkdir()
        (model_dir / f'{slot}.pt').write_bytes(raw)
        monkeypatch.setenv(config.MODEL_ARCHIVE_ENV, str(model_dir))
        patched = deepcopy(config.PREDICTOR_SHA256)
        patched['k01']['peeled-inv-2r'] = digest
        monkeypatch.setattr(config, 'PREDICTOR_SHA256', patched)

        # Verify exact raw archive readback and fail-closed restore via spy module (no LSTM op).
        assert runtime._read_archive('k01', 'peeled-inv-2r') == raw
        seen: list[tuple[str, str, str]] = []

        class _SpyNet(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.full_like(x, 1.5)

        def _fake_load(raw_bytes: bytes, dev: torch.device, *, slot: str, key_sha256: str,
                       source_sha256: str, expected_checkpoint_sha256: str) -> torch.nn.Module:
            assert raw_bytes == raw and dev.type == 'cpu'
            seen.append((slot, key_sha256, expected_checkpoint_sha256))
            return _SpyNet()

        monkeypatch.setattr(runtime, 'load_predictor', _fake_load)
        predict = runtime.load_predictor_for('k01', 'peeled-inv-2r', torch.device('cpu'))
        assert seen == [(slot, key_sha, digest)]
        sample = np.zeros((2, 64), dtype=np.float32)
        logits = predict(sample)
        assert logits.shape == (2, 64) and logits.dtype == np.float32
        assert np.allclose(logits, 1.5)

        # Tampered digest fails closed before load_predictor is invoked.
        bad_sha = deepcopy(patched)
        bad_sha['k01']['peeled-inv-2r'] = '0' * 64
        monkeypatch.setattr(config, 'PREDICTOR_SHA256', bad_sha)
        with pytest.raises(ValueError, match='invalid predictor archive'):
            runtime.load_predictor_for('k01', 'peeled-inv-2r', torch.device('cpu'))

    arm: dict[str, object] = {}
    captured: list[dict[str, object]] = []

    class _SpyEngine:
        expected_steps: int

    def _spy_engine(network: torch.nn.Module, dev: torch.device, **kwargs: object) -> _SpyEngine:
        captured.append({'params': sum(p.numel() for p in network.parameters()),
                         'dev': dev.type, **kwargs})
        return _SpyEngine()

    monkeypatch.setattr(runtime, '_FilteredEngine', _spy_engine)
    engine = runtime.make_engine(torch.device('cpu'), 'k01-direct-r8', arm)
    assert arm['parameters'] == config.PARAMETERS and engine is not None
    assert getattr(engine, 'expected_steps') == config.steps_per_fit(config.SPLIT_ROWS['train'])
    assert captured[0]['params'] == config.PARAMETERS and captured[0]['width'] == 128


def test_stdlib_source_closure_and_check_cli() -> None:
    env = {**os.environ, 'PYTHONPATH': f'{_ROOT / "src"}:{_ROOT / "plugins"}'}
    proc = subprocess.run(
        [sys.executable, '-B', '-S', '-c',
         'import sys; '
         'from cipher_lab_plugins.direct_block.present_r8_peel_pair.cli import '
         'source_identity, release_source_sha256; '
         'assert "torch" not in sys.modules and "numpy" not in sys.modules; '
         's = source_identity(); '
         'print(len(s), release_source_sha256(s))'],
        cwd=_ROOT, env=env, capture_output=True, text=True, check=True,
    )
    parts = proc.stdout.strip().split()
    assert int(parts[0]) >= 500 and len(parts[1]) == 64

    chk = subprocess.run(
        [sys.executable, '-B', '-m', 'cipher_lab', '--plugin',
         'cipher_lab_plugins.direct_block.present_r8_peel_pair.cli',
         'check', '--config', str(_CONFIG)],
        cwd=_ROOT, env=env, capture_output=True, text=True, check=True,
    )
    assert json.loads(chk.stdout)['status'] == 'VALID'


@pytest.mark.science
def test_science_public_kat_and_real_micro_peel(tmp_path: Path) -> None:
    script = """
import json, os
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter
from cipher_lab_plugins.direct_block.present_r8_peel_pair import config, data, runtime

meter = Meter(
    Policy(
        schema=2,
        deadline_utc=(datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        wall_seconds=300, cpu_seconds=300, rss_stop_bytes=4 * 2**30, output_bytes=16 * 2**20,
        real_blocks=64, null_words=0, optimizer_updates=16, forward_rows=256,
    ),
    Clocks(),
    lambda: 1024,
)
assert data.verify_public(meter) == config.KAT_BLOCK_LIMIT
snap = meter.snapshot()
assert snap['completed_real_blocks'] == config.KAT_BLOCK_LIMIT
assert snap['completed_forward_rows'] == 0

# Real WordResNet(2) micro step + strict checkpoint restore on synthetic PRESENT-80 R8 pairs.
key = bytes(range(10))
kw = data.key_words(key)
pts = np.array([1, 2, 3, 4], dtype=np.uint64)
mat = data._call_prefixes(meter, pts, kw, (5, 6, 7, 8), data._seams(), 4)
assert mat.shape == (4, 4)
unmixed = data._checked_unmix(np.ascontiguousarray(mat[:, 3]))
assert unmixed.shape == (4,)
config.EPOCHS = 1
config.BATCH_SIZE = 4
config.SPLIT_ROWS = {'train': 4, 'dev': 4, 'test': 4}
arm = {}
engine = runtime.make_engine(torch.device('cpu'), 'k01-peeled-inv-3r', arm)
assert engine.expected_steps == 1
x = np.zeros((4, 128), dtype=np.float32)
y = np.array([[0], [1], [0], [1]], dtype=np.uint8)
loss = engine.train_forward(x)(y)
assert loss is not None and np.isfinite(loss)
engine.update()
raw_ckpt = engine.dump()
engine.restore(raw_ckpt)
print('STAGEP2_PUBLIC_OK')
"""
    env = {**os.environ, 'PYTHONPATH': f'{_ROOT / "src"}:{_ROOT / "plugins"}'}
    proc = subprocess.run(
        [sys.executable, '-B', '-c', script],
        cwd=_ROOT, env=env, capture_output=True, text=True, check=True,
    )
    assert 'STAGEP2_PUBLIC_OK' in proc.stdout
