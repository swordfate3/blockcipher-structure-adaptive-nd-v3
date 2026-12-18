"""Artificial archives and round trajectories only; no cipher or NN forward."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import speck_r1_pair_fakes as fakes
import torch
from cipher_lab_plugins.direct_block.cube_compare import checkpoint
from cipher_lab_plugins.direct_block.routed64_completion import geometry, identity, model
from cipher_lab_plugins.direct_block.speck_r1_pair import config, data, runtime
from plugin_isolation import forbidden

from cipher_lab.ciphers import speck64, suffix64


def test_old80_speck_slices_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fakes.artificial_archive(tmp_path, monkeypatch)
    for key, offset in (('k01', 48), ('k02', 64)):
        raw, digest = data.read_key(key)
        assert raw == bytes(range(offset, offset + 16))
        assert digest == sha256(raw).hexdigest()
    monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, '0' * 64)
    with pytest.raises(ValueError, match='invalid key archive'):
        data.read_key('k01')


def test_half_open_round_trace_uses_next_round_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deliberately NOT a SPECK implementation: every round XORs a public literal
    # tag. The independent trajectory exposes off-by-one and R3-start wiring.
    key = bytes.fromhex('00112233445566778899aabbccddeeff')
    points = np.array([0x1111111122222222, 0x3333333344444444], dtype=np.uint64)
    tags = (0x10, 0x20, 0x40, 0x80, 0x100, 0x200, 0x400, 0x800)
    calls: list[tuple[int, int, list[list[int]]]] = []

    def artificial(x: data.Words, words: tuple[int, ...], start: int, stop: int) -> data.Words:
        assert words == (0xccddeeff, 0x8899aabb, 0x44556677, 0x00112233)
        out = x.copy()
        trace = [out.tolist()]
        for index in range(start, stop):
            out ^= np.uint64(tags[index])
            trace.append(out.tolist())
        calls.append((start, stop, trace))
        return out

    monkeypatch.setattr(speck64, '_crypt_batch', artificial)
    monkeypatch.setattr(suffix64, 'continue_blocks', forbidden)
    anchor = data._anchor(points, key)
    end = data._resume(anchor, key, 8)
    assert calls[0][:2] == (0, 1) and calls[1][:2] == (1, 8)
    assert calls[1][2] == [(points ^ np.uint64(tag)).tolist() for tag in
                            (0x10, 0x30, 0x70, 0xf0, 0x1f0, 0x3f0, 0x7f0, 0xff0)]
    np.testing.assert_array_equal(end, points ^ np.uint64(0xff0))
    for bad in (True, 7, 9, 19):
        with pytest.raises(ValueError, match=r'\[1,8\)'):
            data._resume(anchor, key, bad)


@pytest.mark.parametrize('fault', ['', 'kat', 'suffix'])
def test_public_gate_actual_calls_and_partial_receipt(monkeypatch: pytest.MonkeyPatch,
                                                       fault: str) -> None:
    meter = fakes.meter()
    calls: list[tuple[str, int]] = []

    def prefix(x: data.Words, key: bytes, rounds: int) -> data.Words:
        calls.append(('prefix', rounds))
        assert len(key) == 16
        if rounds == 27:
            return np.array([0x8c6fa548454e028b], dtype=np.uint64)
        assert rounds == 8
        return x ^ np.uint64(0xff0)

    def batch(x: data.Words, words: tuple[int, ...], start: int, stop: int) -> data.Words:
        calls.append((f'batch-{start}', stop))
        assert words == (0x03020100, 0x0b0a0908, 0x13121110, 0x1b1a1918)
        if (start, stop) == (0, 27):
            return np.array([0 if fault == 'kat' else 0x8c6fa548454e028b], dtype=np.uint64)
        if (start, stop) == (0, 1):
            return x ^ np.uint64(0x10)
        assert (start, stop) == (1, 8)
        return x ^ np.uint64(0 if fault == 'suffix' else 0xfe0)

    monkeypatch.setattr(data, '_prefix', prefix)
    monkeypatch.setattr(speck64, '_crypt_batch', batch)
    monkeypatch.setattr(suffix64, 'continue_blocks', forbidden)
    monkeypatch.setattr(data, 'read_key', forbidden)
    if fault:
        with pytest.raises(ValueError, match='public SPECK'):
            data.verify_public(meter)
    else:
        assert data.verify_public(meter) == 14
    count = 2 if fault == 'kat' else 14
    assert meter.snapshot()['attempted_real_blocks'] == count
    assert meter.snapshot()['completed_real_blocks'] == count
    assert meter.snapshot()['completed_forward_rows'] == 0
    assert calls == ([('prefix', 27), ('batch-0', 27)] if fault == 'kat' else
                     [('prefix', 27), ('batch-0', 27), ('batch-0', 1),
                      ('prefix', 8), ('batch-1', 8)])


class ArtificialPredictor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0., 1.]))
        self.inputs: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.device.type == 'cpu' and x.shape[1] == 64
        assert not torch.is_grad_enabled() and not self.training
        assert all(not p.requires_grad for p in self.parameters())
        self.inputs.append(x.clone())
        # Explicit artificial logits; no real layer forward, labels or cipher.
        return torch.zeros_like(x)


@pytest.mark.parametrize('bad', ['', 'key', 'source', 'slot', 'state'])
def test_real_descriptor_loader_is_cpu_strict(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    key_sha = sha256(b'artificial key only').hexdigest()
    source = config.PREDICTOR_SOURCE_SHA256
    descriptor = identity.descriptor('speck-r1-k01', key_sha256=key_sha, source_sha256=source)
    if bad == 'key':
        descriptor['key_sha256'] = 'a' * 64
    if bad == 'source':
        descriptor['training_source_sha256'] = 'b' * 64
    if bad == 'slot':
        descriptor = identity.descriptor('speck-r2-k01', key_sha256=key_sha, source_sha256=source)
    fake = ArtificialPredictor()
    state = dict(fake.state_dict())
    if bad == 'state':
        state['extra'] = torch.zeros(1)
    writer = BytesIO()
    torch.save({'identity': identity.literal(descriptor), 'state': state}, writer)
    raw = writer.getvalue()
    created: list[ArtificialPredictor] = []

    def build(cipher: str, rounds: int, seed: int) -> ArtificialPredictor:
        assert (cipher, rounds, seed) == ('speck', 1, 73)
        network = ArtificialPredictor()
        created.append(network)
        return network

    monkeypatch.setattr(model, 'build', build)
    monkeypatch.setattr(runtime, '_read_archive', lambda key: raw)
    monkeypatch.setattr(data, 'read_key', lambda key: (bytes(16), key_sha))
    original_load = torch.load
    load = Mock(side_effect=original_load)
    monkeypatch.setattr(torch, 'load', load)
    if bad:
        with pytest.raises(ValueError, match='checkpoint'):
            runtime.load_predictor_for('k01', torch.device('cuda:0'))
        assert not created[0].inputs
    else:
        predict = runtime.load_predictor_for('k01', torch.device('cuda:0'))
        x = np.zeros((3, 64), dtype=np.float32)
        assert predict(x).shape == x.shape
        assert len(created[0].inputs) == 1
        assert created[0].weight.device.type == 'cpu'
        for invalid in (np.zeros((2, 128), dtype=np.float32), x.astype(np.float64), x + .5):
            with pytest.raises(ValueError, match=r'\[N,64\]'):
                predict(cast(data.Floats, invalid))
    assert load.call_args.kwargs == {'weights_only': True, 'map_location': 'cpu'}
    assert geometry.parameter_count('speck', 1) == 1_106_464
    assert checkpoint is not None  # The production strict codec, not a stub restore.


def test_artificial_archive_reader_checks_raw_size_and_sha(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    raw = b'explicit test-only archive bytes'
    monkeypatch.setattr(config, 'PREDICTOR_BYTES', len(raw))
    monkeypatch.setattr(config, 'PREDICTOR_SHA256', dict.fromkeys(config.KEY_IDS,
                                                               sha256(raw).hexdigest()))
    monkeypatch.setenv(config.MODEL_ARCHIVE_ENV, str(tmp_path))
    path = tmp_path / 'speck-r1-k01.pt'
    path.write_bytes(raw)
    assert runtime._read_archive('k01') == raw
    path.write_bytes(b'X' + raw[1:])
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_archive('k01')
    path.write_bytes(raw + b'X')
    with pytest.raises(ValueError, match='invalid predictor archive'):
        runtime._read_archive('k01')
    with pytest.raises(ValueError, match='unknown predictor'):
        runtime._read_archive('k03')


def test_classifier_model_and_optimizer_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, Any] = {}

    class ArtificialEngine:
        def __init__(self, network: torch.nn.Module, device: torch.device, **options: Any) -> None:
            observed.update(network=network, device=device, **options)

    monkeypatch.setattr(runtime, '_FilteredEngine', ArtificialEngine)
    arm: dict[str, object] = {}
    engine = runtime.make_engine(torch.device('cpu'), 'k01-d7-predicted-correct', arm, 513)
    assert getattr(engine, 'expected_steps') == 60
    assert arm['parameters'] == arm['trainable_parameters'] == 85025
    assert arm['input_bits'] == 128
    assert observed['network'].block_words == 2
    assert observed['optimizer_factory'].func is torch.optim.RMSprop
    assert observed['optimizer_factory'].keywords == config.optimizer_options()
    assert observed['clip'] is None
    with pytest.raises(ValueError, match='TRAIN row count'):
        runtime.make_engine(torch.device('cpu'), 'k01-d7-true', {}, 513)
