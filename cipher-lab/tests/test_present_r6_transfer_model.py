"""Artificial model, archive and engine checks for the R6 transfer boundary."""
from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare import checkpoint
from cipher_lab_plugins.direct_block.present_r6_transfer import config, runtime
from cipher_lab_plugins.direct_block.present_r45_transfer import config as r45_config
from cipher_lab_plugins.direct_block.present_r45_transfer import model
from cipher_lab_plugins.direct_block.routed_lstm.geometry import wiring_sha
from torch import Tensor, nn

_SOURCE_SHA = 'd57ccc208fe8b5487b86ce50a95b8276b86320c82b3bc124c8f5b394a74ac9b4'
_SOURCE_IDENTITY = f'direct-block-present80-r45-transfer-v1/r5-warm/{r45_config.WARM_SOURCE_SHA256}'


class _ToyLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, *, num_layers: int, batch_first: bool,
                 dropout: float, device: str, dtype: torch.dtype) -> None:
        super().__init__()
        assert (hidden_size, num_layers, batch_first, dropout) == (300, 2, True, 0.)
        self.input_size = input_size
        self.weight = nn.Parameter(torch.rand(2, 3, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.rand(2, device=device, dtype=dtype))

    def forward(self, inputs: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        assert inputs.ndim == 3 and inputs.shape[1:] == (16, self.input_size)
        self.inputs = inputs
        features = torch.arange(300, dtype=inputs.dtype) / 32
        self.output = inputs.repeat(1, 1, 300 // self.input_size) * 2 + features
        self.hidden = torch.stack((self.output[:, 1, :], self.output[:, 0, :] * 3 + 1))
        return self.output, (self.hidden, -self.hidden)


class _ToyLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, *,
                 device: str, dtype: torch.dtype) -> None:
        super().__init__()
        assert (in_features, out_features) == (300, 64)
        self.weight = nn.Parameter(torch.rand(3, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.rand(1, device=device, dtype=dtype))

    def forward(self, inputs: Tensor) -> Tensor:
        self.inputs = inputs
        return inputs[:, :64]


class _ToyRMSprop:
    def __init__(self, params: Iterable[nn.Parameter], **options: object) -> None:
        self.params = tuple(params)
        self.options = options
        self.state: dict[nn.Parameter, dict[str, Tensor]] = {}


@pytest.fixture
def toy_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nn, 'LSTM', _ToyLSTM)
    monkeypatch.setattr(nn, 'Linear', _ToyLinear)


def test_r6_parameter_count() -> None:
    network = model.build(6, config.INIT_SEED, prefix_blocks=config.PREFIX_BLOCKS)
    assert sum(p.numel() for p in network.parameters()) == config.PARAMETERS[6] == 8_332_864
    assert len(list(network.buffers())) == 5
    assert set(network.state_dict()) == {name for name, _ in network.named_parameters()}


@pytest.mark.usefixtures('toy_layers')
def test_r6_copies_five_blocks_into_independent_storage() -> None:
    source = model.build(5, 12).state_dict()
    rng = torch.random.get_rng_state()
    cold = model.build(6, 73, prefix_blocks=5).state_dict()
    warm = model.build(6, 73, prefix=MappingProxyType(source), prefix_blocks=5)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert set(warm.state_dict()) == set(cold)
    for name, parameter in warm.named_parameters():
        assert parameter.requires_grad and parameter.dtype == torch.float32
        assert parameter.device.type == 'cpu'
        storage = parameter.untyped_storage().data_ptr()
        assert storage != cold[name].untyped_storage().data_ptr()
        if name.startswith(('blocks.0.', 'blocks.1.', 'blocks.2.', 'blocks.3.', 'blocks.4.')):
            assert torch.equal(parameter, source[name]), name
            assert not torch.equal(parameter, cold[name]), name
            assert storage != source[name].untyped_storage().data_ptr()
        else:
            assert torch.equal(parameter, cold[name]), name
    assert not torch.equal(warm.get_parameter('head.weight'), source['head.weight'])


@pytest.mark.usefixtures('toy_layers')
@pytest.mark.parametrize(('damage', 'error'), [
    ('missing', 'Missing key'), ('unexpected', 'Unexpected key'), ('shape', 'size mismatch'),
])
def test_fifth_block_copy_is_strict(damage: str, error: str) -> None:
    source = model.build(5, 73).state_dict()
    if damage == 'missing':
        del source['blocks.4.bias']
    elif damage == 'unexpected':
        source['blocks.4.extra'] = torch.zeros(1)
    else:
        source['blocks.4.weight'] = torch.zeros(1)
    with pytest.raises(RuntimeError, match=error):
        model.build(6, 73, prefix=source, prefix_blocks=5)


def _expected_route(states: Tensor) -> Tensor:
    lanes = states.reshape(states.shape[0], 64, 75)
    expected = torch.empty_like(lanes)
    for source in range(64):
        destination = (16 * source) % 63 if source < 63 else 63
        expected[:, destination, :] = lanes[:, source, :]
    return expected.reshape_as(states)


@pytest.mark.usefixtures('toy_layers')
@torch.inference_mode()
def test_r6_routes_each_bridge_and_reads_the_final_token_residual() -> None:
    network = model.build(6, 73, prefix_blocks=5)
    assert isinstance(network.blocks, nn.ModuleList)
    assert len(network.blocks) == 6
    inputs = torch.arange(128, dtype=torch.float32).reshape(2, 64) / 64
    logits = network(inputs)
    sequence = inputs.reshape(2, 16, 4)
    for index, block in enumerate(network.blocks[:-1]):
        assert isinstance(block, _ToyLSTM)
        assert torch.equal(block.inputs, sequence)
        sequence = _expected_route(block.output if index < 2 else block.output + sequence)
    last, head = network.blocks[-1], network.head
    assert isinstance(last, _ToyLSTM) and isinstance(head, _ToyLinear)
    assert torch.equal(last.inputs, sequence)
    expected_readout = last.hidden[-1] + sequence[:, -1, :]
    assert torch.equal(head.inputs, expected_readout)
    assert torch.equal(logits, expected_readout[:, :64])


@pytest.mark.usefixtures('toy_layers')
def test_r6_pinned_source_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.WARM_SOURCE_SHA256 == _SOURCE_SHA
    assert config.WARM_SOURCE_IDENTITY == _SOURCE_IDENTITY
    source = model.build(5, 12)
    loaded = model.build(5, 73)
    archive = checkpoint.dump(source, identity=_SOURCE_IDENTITY)
    wrong_depth = checkpoint.dump(model.build(4, 12), identity=_SOURCE_IDENTITY)
    path = tmp_path / 'r5-warm.pt'
    path.write_bytes(archive)
    location = f'G:/lxy/archived/{config.WARM_SOURCE_REF}'
    environ = {config.WARM_SOURCE_ENV: location}
    fake_os = SimpleNamespace(name='nt', environ=environ)

    def windows_path(value: PureWindowsPath) -> Path:
        assert value.as_posix() == location
        return path

    builds: list[tuple[int, int]] = []

    def build(rounds: int, seed: int) -> nn.Module:
        builds.append((rounds, seed))
        return loaded

    guarded_load = torch.load
    restores: list[bytes] = []

    def load(buffer: BytesIO, *, weights_only: bool, map_location: str) -> object:
        assert weights_only is True and map_location == 'cpu'
        restores.append(buffer.getvalue())
        return guarded_load(buffer, weights_only=weights_only, map_location=map_location)

    monkeypatch.setattr(runtime, 'os', fake_os)
    monkeypatch.setattr(runtime, 'Path', windows_path)
    monkeypatch.setattr(model, 'build', build)
    monkeypatch.setattr(torch, 'load', load)
    for invalid in (f'{location}.bak', location.replace('/archived/', '/../'),
                    location.replace('G:', 'D:')):
        environ[config.WARM_SOURCE_ENV] = invalid
        with pytest.raises(ValueError, match='R5 checkpoint path'):
            runtime.load_prefix()
    environ[config.WARM_SOURCE_ENV] = location
    fake_os.name = 'posix'
    with pytest.raises(ValueError, match='Windows'):
        runtime.load_prefix()
    fake_os.name = 'nt'
    with monkeypatch.context() as patch:
        patch.setattr(config, 'CHECKPOINT_BYTES', len(archive) - 1)
        with pytest.raises(ValueError, match='invalid R5 checkpoint file'):
            runtime.load_prefix()
    with pytest.raises(ValueError, match='SHA-256'):
        runtime.load_prefix()
    assert not builds and not restores

    monkeypatch.setattr(config, 'WARM_SOURCE_SHA256', sha256(archive).hexdigest())
    prefix = runtime.load_prefix()
    assert builds == [(5, 73)] and restores == [archive]
    assert set(prefix) == {f'blocks.{index}.{key}' for index in range(5)
                           for key in ('weight', 'bias')}
    restored = loaded.state_dict()
    for name, tensor in prefix.items():
        assert torch.equal(tensor, source.state_dict()[name])
        assert torch.equal(tensor, restored[name])
        assert tensor.untyped_storage().data_ptr() != restored[name].untyped_storage().data_ptr()
        assert not tensor.requires_grad

    wrong_identity = checkpoint.dump(source, identity=r45_config.WARM_SOURCE_IDENTITY)
    for invalid_archive, error in ((wrong_identity, 'identity'), (wrong_depth, 'keys')):
        path.write_bytes(invalid_archive)
        monkeypatch.setattr(config, 'WARM_SOURCE_SHA256', sha256(invalid_archive).hexdigest())
        with pytest.raises(ValueError, match=error):
            runtime.load_prefix()


@pytest.mark.usefixtures('toy_layers')
def test_r6_factory_pairs_independent_optimizers_and_gates_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizers: list[_ToyRMSprop] = []

    def rmsprop(params: Iterable[nn.Parameter], **options: object) -> _ToyRMSprop:
        optimizer = _ToyRMSprop(params, **options)
        optimizers.append(optimizer)
        return optimizer

    monkeypatch.setattr(torch.optim, 'RMSprop', rmsprop)
    parameters = 6 * (6 + 2) + (3 + 1)
    monkeypatch.setattr(config, 'PARAMETERS', {6: parameters})
    make = runtime.engine_factory(torch.device('cpu'))
    prefix = model.build(5, 12).state_dict()
    with pytest.raises(ValueError, match='wrong prefix'):
        make('r6-warm', None, {})
    with pytest.raises(ValueError, match='wrong prefix'):
        make('r6-cold', prefix, {})
    warm_arm: dict[str, object] = {}
    cold_arm: dict[str, object] = {}
    warm = make('r6-warm', prefix, warm_arm)
    cold = make('r6-cold', None, cold_arm)
    warm_opt, cold_opt = optimizers
    assert warm_opt.options == cold_opt.options == r45_config.optimizer_options()
    assert warm_opt.state == cold_opt.state == {} and warm_opt.state is not cold_opt.state
    for warm_param, cold_param in zip(warm_opt.params, cold_opt.params, strict=True):
        assert warm_param.data_ptr() != cold_param.data_ptr()
    assert warm_arm == {'parameters': parameters, 'wiring_sha': wiring_sha('present', 'routed'),
                        'checkpoint_identity': f'{config.METHOD}/r6-warm/{_SOURCE_SHA}'}
    assert cold_arm == {'parameters': parameters, 'wiring_sha': warm_arm['wiring_sha'],
                        'checkpoint_identity': f'{config.METHOD}/r6-cold'}
    with pytest.raises(ValueError, match='strictly restored'):
        warm.activate()
    snapshot = warm.dump()
    with pytest.raises(ValueError, match='identity'):
        cold.restore(snapshot)
    warm_opt.state[warm_opt.params[0]] = {'artificial': torch.ones(1)}
    warm.restore(snapshot)
    assert not warm_opt.state
    batch = np.ones((1, 64), dtype=np.float32)
    with pytest.raises(ValueError, match='activated'):
        warm.predict(batch)
    warm.activate()
    assert warm.predict(batch).shape == batch.shape
