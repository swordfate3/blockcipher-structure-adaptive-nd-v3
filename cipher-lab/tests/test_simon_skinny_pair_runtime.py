"""Artificial predictor, archive, classifier and GPU-admission checks."""
from __future__ import annotations

import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.routed64_completion import model as completion_model
from cipher_lab_plugins.direct_block.simon_skinny_pair import config, data, runtime, training
from plugin_isolation import forbidden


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
        return torch.zeros_like(x)


def _state_bytes(model: torch.nn.Module, identity: str) -> bytes:
    writer = BytesIO()
    torch.save({'identity': identity, 'state': dict(model.state_dict())}, writer)
    return writer.getvalue()


@pytest.mark.parametrize(('kind', 'env', 'prefix', 'size_attr', 'sha_attr'),
                         [('simon', config.SIMON_MODEL_ARCHIVE_ENV, 'simon-r3',
                           'SIMON_PREDICTOR_BYTES', 'SIMON_PREDICTOR_SHA256'),
                          ('skinny', config.SKINNY_MODEL_ARCHIVE_ENV, 'skinny-r1',
                           'SKINNY_R1_PREDICTOR_BYTES', 'SKINNY_R1_PREDICTOR_SHA256')])
def test_predictor_archive_reader_checks_size_sha_and_binary(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, env: str,
        prefix: str, size_attr: str, sha_attr: str) -> None:
    raw = b'PK\x03\x04' + bytes(range(256)) + b'\r\n\x1a' * 9
    digest = sha256(raw).hexdigest()
    monkeypatch.setattr(config, size_attr, len(raw))
    monkeypatch.setattr(config, sha_attr, {'k01': digest, 'k02': digest})
    monkeypatch.setenv(env, str(tmp_path))
    path = tmp_path / f'{prefix}-k01.pt'
    path.write_bytes(raw)
    read = runtime.read_simon_archive if kind == 'simon' else runtime.read_skinny_archive
    assert read('k01') == raw
    flags: list[int] = []
    binary = 1 << 20
    monkeypatch.setattr(os, 'O_BINARY', binary, raising=False)
    real_open = os.open

    def spy(path_: str | bytes | os.PathLike[str] | os.PathLike[bytes], flags_: int,
            mode: int = 0o777) -> int:
        flags.append(flags_)
        return real_open(path_, flags_, mode)

    monkeypatch.setattr(os, 'open', spy)
    assert read('k01') == raw
    assert flags and all(flag & binary for flag in flags)
    path.write_bytes(b'X' + raw[1:])
    with pytest.raises(ValueError, match='invalid predictor archive'):
        read('k01')
    path.write_bytes(raw)
    path.write_bytes(raw + b'X')
    with pytest.raises(ValueError, match='invalid predictor archive'):
        read('k01')
    with pytest.raises(ValueError, match='unknown predictor'):
        read('k03')
    monkeypatch.setenv(env, str(tmp_path / 'absent'))
    with pytest.raises(ValueError, match='invalid predictor archive'):
        read('k01')


def test_legacy_simon_source_file_hash_rejects_changed_behaviour(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = Path(runtime.old_model.__file__).read_bytes()
    changed = tmp_path / 'model.py'
    changed.write_bytes(source + b'\n# residual removed in artificial regression\n')
    monkeypatch.setattr(runtime.old_model, '__file__', str(changed))
    with pytest.raises(ValueError, match='legacy simon source mismatch'):
        runtime._build_legacy_simon()


def test_legacy_simon_structure_constants_and_binding() -> None:
    assert config.SIMON_R3_LEGACY_MODEL_FILE_SHA256 == (
        'cda7c3ce02180d1baf980014ddae9702a1cdca12d6a88d88ee63da354263fd85')
    assert config.SIMON_R3_PREDICTOR_SOURCE_SHA256 == (
        '30c5168f510d51f6b169236033f083ae53fbda07c69b1d15e1f05f8c3b2566a5')
    assert config.SIMON_R3_WIRING_SHA256 == (
        '7a3532049f6e050f2ed89cc78f918339193f5504e85ff8684a56638a93a07ae0')
    assert config.SIMON_R3_CHECKPOINT_IDENTITY == {
        'k01': 'direct-block-routed64-r3-v1/simon-r3-k01',
        'k02': 'direct-block-routed64-r3-v1/simon-r3-k02',
    }
    network = cast(Any, runtime._build_legacy_simon())
    assert sum(p.numel() for p in network.parameters()) == 4_131_364
    assert network.lanes == 2 and len(network.blocks) == 3 and len(network.routes) == 2
    assert (network.head.in_features, network.head.out_features) == (300, 64)
    original = config.SIMON_R3_PREDICTOR_PARAMETERS
    try:
        config.SIMON_R3_PREDICTOR_PARAMETERS = original + 1
        with pytest.raises(ValueError, match='legacy simon predictor parameter'):
            runtime._validate_simon_network(network)
    finally:
        config.SIMON_R3_PREDICTOR_PARAMETERS = original


def test_simon_legacy_loader_is_cpu_strict_and_identity_bound(
        monkeypatch: pytest.MonkeyPatch) -> None:
    key_sha = sha256(b'artificial simon key').hexdigest()
    identity = config.SIMON_R3_CHECKPOINT_IDENTITY['k01']

    def build() -> ArtificialPredictor:
        return ArtificialPredictor()

    raw_holder: dict[str, bytes] = {}

    def read(key: str) -> bytes:
        assert key == 'k01'
        return raw_holder['raw']

    monkeypatch.setattr(data, 'read_key', lambda cell: (bytes(16), key_sha))
    monkeypatch.setattr(runtime, 'read_simon_archive', read)
    monkeypatch.setattr(runtime, '_build_legacy_simon', build)
    original_load = torch.load
    load = Mock(side_effect=original_load)
    monkeypatch.setattr(torch, 'load', load)

    normal = ArtificialPredictor()
    raw_holder['raw'] = _state_bytes(normal, identity)
    predict = runtime.load_predictor_for('simon-r12-k01', torch.device('cuda:0'))
    x = np.zeros((3, 64), dtype=np.float32)
    result = predict(x)
    assert result.shape == x.shape and result.dtype == np.float32
    assert load.call_args.kwargs == {'weights_only': True, 'map_location': 'cpu'}
    for invalid in (np.zeros((2, 128), dtype=np.float32), x.astype(np.float64), x + .5):
        with pytest.raises(ValueError, match=r'\[N,64\]|binary'):
            predict(cast(data.Floats, invalid))

    wrong = ArtificialPredictor()
    raw_holder['raw'] = _state_bytes(wrong, identity + '-old')
    with pytest.raises(ValueError, match='checkpoint identity'):
        runtime.load_predictor_for('simon-r12-k01', torch.device('cpu'))
    state = dict(ArtificialPredictor().state_dict())
    state['extra'] = torch.zeros(1)
    writer = BytesIO()
    torch.save({'identity': identity, 'state': state}, writer)
    raw_holder['raw'] = writer.getvalue()
    with pytest.raises(ValueError, match='checkpoint'):
        runtime.load_predictor_for('simon-r12-k01', torch.device('cpu'))


def test_skinny_loader_retains_old_source_pin_and_architecture(
        monkeypatch: pytest.MonkeyPatch) -> None:
    key_sha = sha256(b'artificial skinny key').hexdigest()
    assert config.SKINNY_R1_PREDICTOR_SOURCE_SHA256 == (
        '416a53149b85e46dbc888dcd7519d9b08d540fea9985944bf79d5a71414a1fbe')
    assert config.SKINNY_R1_PREDICTOR_SOURCE_SHA256 != config.SOURCE_PIN_ENV
    raw = b'artificial skinny checkpoint bytes'
    fake = ArtificialPredictor()
    original_validate = runtime._validate_skinny_network
    calls: list[dict[str, object]] = []

    def load_predictor(raw_: bytes, device_: torch.device, *, slot: str, key_sha256: str,
                       source_sha256: str) -> torch.nn.Module:
        calls.append(dict(raw=raw_, device=device_, slot=slot, key_sha256=key_sha256,
                          source_sha256=source_sha256))
        return fake

    monkeypatch.setattr(data, 'read_key', lambda cell: (bytes(8), key_sha))
    monkeypatch.setattr(runtime, 'read_skinny_archive', lambda key: raw)
    monkeypatch.setattr(runtime.completion_runtime, 'load_predictor', load_predictor)
    monkeypatch.setattr(runtime, '_validate_skinny_network', lambda network: None)
    predict = runtime.load_predictor_for('skinny-r7-k02', torch.device('cuda:0'))
    assert calls == [{
        'raw': raw, 'device': torch.device('cpu'), 'slot': 'skinny-r1-k02',
        'key_sha256': key_sha, 'source_sha256': config.SKINNY_R1_PREDICTOR_SOURCE_SHA256,
    }]
    assert not fake.training and all(not p.requires_grad for p in fake.parameters())
    x = np.zeros((3, 64), dtype=np.float32)
    assert predict(x).shape == x.shape
    assert len(fake.inputs) == 1
    assert fake.weight.device.type == 'cpu'
    monkeypatch.setattr(runtime, '_validate_skinny_network', original_validate)
    network = cast(Any, completion_model.build('skinny', 1, 73))
    assert sum(p.numel() for p in network.parameters()) == 1_108_864
    assert network.cipher == 'skinny' and len(network.blocks) == 1 and len(network.routes) == 0
    assert (network.head.in_features, network.head.out_features) == (300, 64)
    runtime._validate_skinny_network(network)
    original = config.SKINNY_R1_PREDICTOR_PARAMETERS
    try:
        config.SKINNY_R1_PREDICTOR_PARAMETERS = original + 1
        with pytest.raises(ValueError, match='skinny predictor parameter'):
            runtime._validate_skinny_network(network)
    finally:
        config.SKINNY_R1_PREDICTOR_PARAMETERS = original


def test_classifier_model_and_optimizer_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: dict[str, Any] = {}

    class ArtificialEngine:
        def __init__(self, network: torch.nn.Module, device: torch.device,
                     **options: Any) -> None:
            observed.update(network=network, device=device, **options)

    monkeypatch.setattr(runtime, '_FilteredEngine', ArtificialEngine)
    arm: dict[str, object] = {}
    engine = runtime.make_engine(torch.device('cpu'), 'simon-r12-k01-predicted-correct', arm, 513)
    assert getattr(engine, 'expected_steps') == 60
    assert arm['parameters'] == arm['trainable_parameters'] == 85025
    assert arm['input_bits'] == 128
    assert observed['network'].block_words == 2
    assert observed['optimizer_factory'].func is torch.optim.RMSprop
    assert observed['optimizer_factory'].keywords == config.optimizer_options()
    assert observed['clip'] is None and observed['width'] == 128
    assert arm['checkpoint_identity'] == f'{config.METHOD}/simon-r12-k01-predicted-correct/e20'
    with pytest.raises(ValueError, match='TRAIN row count'):
        runtime.make_engine(torch.device('cpu'), 'simon-r12-k01-true', {}, 513)


def test_checkpoint_restore_receipt_checks_dynamic_bn_count() -> None:
    rows = 4_999_521
    expected_steps = config.steps_per_fit(rows)
    full_steps = config.steps_per_fit(config.SPLIT_ROWS['train'])
    assert expected_steps == 390_600 < full_steps
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2))
    state = dict(model.state_dict())
    state['0.num_batches_tracked'].fill_(expected_steps)
    identity = f'{config.METHOD}/simon-r12-k02-predicted-correct/e20'
    writer = BytesIO()
    torch.save({'identity': identity, 'state': state}, writer)
    raw = writer.getvalue()
    limit = config.CHECKPOINT_BYTES
    validated = runtime._validated_state(model, raw, expected_steps=expected_steps,
                                         identity=identity, max_bytes=limit)
    assert validated['0.num_batches_tracked'].item() == expected_steps
    with pytest.raises(ValueError, match='batch norm batch count'):
        runtime._validated_state(model, raw, expected_steps=full_steps,
                                 identity=identity, max_bytes=limit)
    with pytest.raises(ValueError, match='checkpoint identity'):
        runtime._validated_state(model, raw, identity=identity + '-old',
                                 max_bytes=limit, expected_steps=expected_steps)


@pytest.mark.parametrize('wrong_uuid', [False, True], ids=['configured-gpu0', 'wrong-uuid'])
def test_production_device_admission(monkeypatch: pytest.MonkeyPatch, wrong_uuid: bool) -> None:
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config.GPU_UUID)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', config.CUBLAS_WORKSPACE_CONFIG)
    cuda_uuid = ('00000000-0000-0000-0000-000000000000' if wrong_uuid
                 else config.GPU_UUID.removeprefix('GPU-').upper())
    free = config.GPU_FREE_BYTES
    props = Mock(return_value=SimpleNamespace(
        uuid=cuda_uuid, name='Fake CUDA', total_memory=2 * free))
    memory = Mock(return_value=(free, 2 * free))
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', props)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', memory)
    configure = Mock(return_value={'device': config.GPU_DEVICE})
    start_run = Mock()
    monkeypatch.setattr(runtime, 'configure', configure)
    monkeypatch.setattr(training, 'run', start_run)
    summary: dict[str, object] = {}
    meter, store = Mock(), Mock()
    if wrong_uuid:
        with pytest.raises(ValueError, match='GPU_IDENTITY'):
            training.production(meter, store, summary)
        assert summary == {'phase': 'DEVICE'}
        memory.assert_not_called()
        configure.assert_not_called()
        start_run.assert_not_called()
    else:
        training.production(meter, store, summary)
        assert summary == {
            'phase': 'RUNTIME', 'runtime': {'device': config.GPU_DEVICE},
            'device': {'logical_device': config.GPU_DEVICE,
                       'physical_gpu_index': config.GPU_PHYSICAL_INDEX,
                       'uuid': config.GPU_UUID, 'name': 'Fake CUDA',
                       'total_bytes': 2 * free, 'visible_count': 1, 'free_bytes': free},
        }
        memory.assert_called_once_with(config.GPU_DEVICE)
        configure.assert_called_once_with(torch.device(config.GPU_DEVICE))
        start_run.assert_called_once()
    props.assert_called_once_with(config.GPU_DEVICE)


@pytest.mark.parametrize('fault', ['selector', 'workspace', 'visible', 'free'])
def test_device_admission_fails_before_private_reads(monkeypatch: pytest.MonkeyPatch,
                                                     fault: str) -> None:
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '' if fault == 'selector' else config.GPU_UUID)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG',
                       '' if fault == 'workspace' else config.CUBLAS_WORKSPACE_CONFIG)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2 if fault == 'visible' else 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device: SimpleNamespace(
        uuid=config.GPU_UUID, name='Artificial CUDA', total_memory=2 * config.GPU_FREE_BYTES))
    monkeypatch.setattr(torch.cuda, 'mem_get_info',
                        lambda device: (config.GPU_FREE_BYTES - 1, 2 * config.GPU_FREE_BYTES))
    monkeypatch.setattr(runtime, 'configure', forbidden)
    monkeypatch.setattr(training, 'run', forbidden)
    with pytest.raises(ValueError, match='unexpected|insufficient'):
        training.production(Mock(), Mock(), {})
