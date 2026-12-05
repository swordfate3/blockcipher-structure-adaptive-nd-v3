"""Public coordinates and inert declarations; numerical gate needs new permission."""
from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from plugin_isolation import ArxModelGate

import pytest


def test_shapes_counts_and_sentinel() -> None:
    from cipher_lab.representations.arx import build_wiring

    for cipher, s, w, count in (('SPECK', 2, 32, 64), ('LEA', 4, 32, 128),
                                ('CHAM', 4, 16, 64)):
        for mode in ('generic', 'wired'):
            graph = build_wiring(cipher, 7, mode)  # type: ignore[arg-type]
            assert (graph.s, graph.w, graph.rounds, graph.mode) == (s, w, 7, mode)
            assert isinstance(graph.valid, tuple) and len(graph.valid) == 4
            assert all(isinstance(row, tuple) and len(row) == 32 for row in graph.valid)
            assert sum(map(sum, graph.valid)) == count
            assert not hasattr(graph, 'cipher')
            assert len(graph.indices) == len(graph.edge_valid) == 6
            for layer, edges in zip(graph.indices, graph.edge_valid, strict=True):
                assert len(layer) == len(edges) == 128
                for v, (slots, mask) in enumerate(zip(layer, edges, strict=True)):
                    assert isinstance(slots, tuple) and len(slots) == len(mask) == 7
                    assert all(type(i) is int and 0 <= i <= 128 for i in slots)
                    assert mask == tuple(i != 128 for i in slots)
                    if not graph.valid[v // 32][v % 32]:
                        assert slots == (128,) * 7
                    else:
                        assert slots[0] == v
                        assert all(i == 128 or graph.valid[i // 32][i % 32] for i in slots)
            # Nonwrapping own neighbors at the true MSB/LSB boundaries.
            assert graph.indices[0][0][:3] == (0, 1, 128)
            assert graph.indices[0][w - 1][:3] == (w - 1, 128, w - 2)


def test_rotation_less_and_cham_phase() -> None:
    from cipher_lab.representations.arx import build_wiring

    speck = build_wiring('SPECK', 7, 'wired')
    assert speck.indices[0][0] == (0, 1, 128, 24, 25, 32, 33)
    assert speck.indices[0][31] == (31, 128, 30, 23, 128, 63, 128)
    assert speck.indices[0][61] == (61, 62, 60, 29, 128, 32, 128)
    lea = build_wiring('LEA', 10, 'wired')
    assert lea.indices[0][22] == (22, 23, 21, 31, 128, 63, 128)
    assert lea.indices[0][32] == (32, 33, 128, 59, 60, 91, 92)
    assert lea.indices[0][64] == (64, 65, 128, 93, 94, 125, 126)
    assert lea.indices[0][96] == (96, 97, 128, 0, 128, 128, 128)
    cham = build_wiring('CHAM', 7, 'wired')
    # r7 starts at even round index 6: alpha1/beta8, then alpha8/beta1.
    assert cham.indices[0][96] == (96, 97, 128, 8, 9, 41, 42)
    assert cham.indices[1][96] == (96, 97, 128, 1, 2, 41, 42)
    assert cham.indices[0][103] == (103, 104, 102, 15, 128, 32, 128)
    assert cham.indices[1][110] == (110, 111, 109, 15, 128, 39, 128)
    assert cham.indices[0][0] == (0, 1, 128, 32, 128, 128, 128)
    even = build_wiring('CHAM', 6, 'wired')
    assert even.indices[0] == cham.indices[1]
    assert even.indices[1] == cham.indices[0]
    generic = build_wiring('CHAM', 7, 'generic')
    assert generic.indices[0][96] == (96, 97, 128, 0, 1, 96, 97)
    assert generic.indices[0][111] == (111, 128, 110, 15, 128, 111, 128)
    assert build_wiring('SPECK', 7, 'generic').indices[0][32] == (
        32, 33, 128, 0, 1, 32, 33)
    assert build_wiring('LEA', 10, 'generic').indices[0][95] == (
        95, 128, 94, 127, 128, 95, 128)
    assert all(layer == speck.indices[0] for layer in speck.indices)
    assert all(layer == lea.indices[0] for layer in lea.indices)
    assert all(layer == generic.indices[0] for layer in generic.indices)
    assert cham.indices[::2] == (cham.indices[0],) * 3
    assert cham.indices[1::2] == (cham.indices[1],) * 3


def test_inert_topology(monkeypatch: pytest.MonkeyPatch,
                        request: pytest.FixtureRequest) -> None:
    import torch
    from torch import nn

    from cipher_lab.models.arx import ArxNet
    from cipher_lab.representations.arx import build_wiring

    declarations: list[tuple[object, ...]] = []

    def linear(layer: nn.Linear, inputs: int, outputs: int, bias: bool = True) -> None:
        nn.Module.__init__(layer)
        declarations.append(('linear', inputs, outputs, bias))
        layer.register_parameter('weight', None)
        layer.register_parameter('bias', None)

    def norm(layer: nn.LayerNorm, shape: int, eps: float = 1e-5,
             elementwise_affine: bool = True, bias: bool = True) -> None:
        nn.Module.__init__(layer)
        declarations.append(('norm', shape, eps, elementwise_affine, bias))
        layer.register_parameter('weight', None)
        layer.register_parameter('bias', None)

    monkeypatch.setattr(nn.Linear, '__init__', linear)
    monkeypatch.setattr(nn.LayerNorm, '__init__', norm)
    # The guard releases only this constructor, only for this named inert test.
    constructor: Any = request.getfixturevalue('arx_inert_constructor')
    monkeypatch.setattr(ArxNet, '__init__', constructor)
    graph = build_wiring('SPECK', 7, 'wired')
    originals: list[torch.Tensor] = []
    tensor = torch.tensor

    def record_tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        value = tensor(*args, **kwargs)
        originals.append(value)
        return value

    monkeypatch.setattr(torch, 'tensor', record_tensor)
    model = ArxNet(graph)
    for name, source in zip(('valid', 'indices', 'edge_valid'), originals, strict=True):
        buffer = cast(torch.Tensor, getattr(model, name))
        assert buffer.data_ptr() != source.data_ptr()
        assert torch.equal(buffer, source)
    assert list(model.parameters()) == []
    assert declarations == ([('linear', 3, 32, True), ('norm', 32, 1e-5, True, True)]
                            + [('linear', 224, 32, True), ('norm', 32, 1e-5, True, True)] * 6
                            + [('linear', 4096, 64, True), ('linear', 64, 1, True)])
    assert model.fixed_state_names == frozenset({'valid', 'indices', 'edge_valid'})
    assert set(dict(model.named_buffers())) == model.fixed_state_names
    assert model.valid.dtype == model.edge_valid.dtype == torch.bool
    assert model.indices.dtype == torch.long
    assert model.valid.shape == (4, 32)
    assert model.indices.shape == model.edge_valid.shape == (6, 128, 7)
    assert not any(isinstance(layer, nn.modules.batchnorm._BatchNorm)
                   for layer in model.modules())
    # Declaration arithmetic only, not a count of actually initialized parameters.
    declared = sum((cast(int, d[1]) + 1) * cast(int, d[2]) if d[0] == 'linear'
                   else 2 * cast(int, d[1]) for d in declarations)
    assert declared == 306049
    object.__setattr__(graph, 'indices', (((128,) * 7,) * 128,) * 6)
    before = len(declarations)
    with pytest.raises(ValueError, match='canonical wiring'):
        ArxNet(graph)
    assert len(declarations) == before


def test_validation_and_identity() -> None:
    from cipher_lab.representations.arx import (
        ArxWiring,
        build_wiring,
        validate_wiring,
        wiring_identity,
    )

    graph = build_wiring('CHAM', 7, 'wired')
    identity = wiring_identity(graph)
    digest = identity.pop('sha256')
    encoded = json.dumps(identity, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=True, allow_nan=False).encode('utf-8')
    assert digest == hashlib.sha256(encoded).hexdigest()
    assert wiring_identity(build_wiring('CHAM', 7, 'wired'))['sha256'] == digest
    assert wiring_identity(build_wiring('CHAM', 6, 'wired'))['sha256'] != digest
    assert wiring_identity(build_wiring('CHAM', 7, 'generic'))['sha256'] != digest
    with pytest.raises(FrozenInstanceError):
        setattr(graph, 's', 2)
    for cipher, limit in (('SPECK', 27), ('LEA', 24), ('CHAM', 80)):
        build_wiring(cipher, 1, 'wired')  # type: ignore[arg-type]
        build_wiring(cipher, limit, 'wired')  # type: ignore[arg-type]
        for rounds in (True, 0, -1, limit + 1, 1.0, '7'):
            with pytest.raises(ValueError):
                build_wiring(cipher, rounds, 'wired')  # type: ignore[arg-type]
    for field, value in (
        ('schema', 'unknown'), ('s', True), ('w', 64), ('rounds', 81),
        ('mode', 'other'), ('valid', list(graph.valid)),
        ('valid', ((1,) * 32,) * 4), ('indices', graph.indices[:-1]),
        ('indices', (((True,) * 7,) * 128,) * 6),
        ('indices', (((129,) * 7,) * 128,) * 6),
        ('edge_valid', (((False,) * 7,) * 128,) * 6),
    ):
        with pytest.raises(ValueError):
            replace(graph, **cast(dict[str, Any], {field: value}))
    # Valid shape/range and matching edge flags still cannot smuggle in a graph.
    changed = list(graph.indices[0])
    changed[0] = (1,) + changed[0][1:]
    with pytest.raises(ValueError):
        replace(graph, indices=(tuple(changed),) + graph.indices[1:])
    for cipher, mode in (('OTHER', 'wired'), ('SPECK', 'other')):
        with pytest.raises(ValueError):
            build_wiring(cipher, 7, mode)  # type: ignore[arg-type]
    # Revalidate even objects bypassing frozen dataclass construction.
    forged = object.__new__(ArxWiring)
    for field in graph.__dataclass_fields__:
        object.__setattr__(forged, field, getattr(graph, field))
    object.__setattr__(forged, 'indices', (((128,) * 7,) * 128,) * 6)
    with pytest.raises(ValueError):
        validate_wiring(forged)


def test_dependency_boundary() -> None:
    root = Path(__file__).parents[1] / 'src' / 'cipher_lab'
    for relative, allowed in (
        ('representations/arx.py', {'__future__', 'hashlib', 'json', 'dataclasses', 'typing'}),
        ('models/arx.py', {'__future__', 'typing', 'torch', 'cipher_lab.representations.arx'}),
    ):
        tree = ast.parse((root / relative).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name in allowed for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0 and node.module in allowed


def test_failclosed_guards() -> None:
    import torch

    from cipher_lab.models.arx import ArxNet
    from cipher_lab.representations.arx import build_wiring

    for call in (
        lambda: ArxNet(build_wiring('SPECK', 7, 'wired')),
        lambda: ArxNet.forward(None, None),  # type: ignore[arg-type]
        lambda: torch.nn.Linear(3, 32),
        lambda: torch.nn.LayerNorm(32),
        lambda: torch.nn.LayerNorm.forward(None, torch.zeros(1, 32)),  # type: ignore[arg-type]
        lambda: torch.nn.functional.layer_norm(torch.zeros(1, 32), (32,)),
        lambda: torch.nn.init.xavier_uniform_(torch.empty(3, 32)),
        lambda: torch.rand(1),
    ):
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            call()


def test_cold_dynamo_import_only_bootstrap_preserves_teacher_blocker() -> None:
    """No Adam/NN: reproduce its dependency's cold third-party spec query."""
    import importlib
    import importlib.util
    import sys

    from plugin_isolation import _arx_dynamo_bootstrap, _arx_dynamo_spec_query

    original = importlib.util.find_spec
    teachers = {name for name in sys.modules
                if name.split('.')[0] in {'tensorflow', 'keras', 'h5py'}}
    _arx_dynamo_bootstrap()
    assert importlib.util.find_spec is original
    rules = sys.modules['torch._dynamo.trace_rules']
    try:
        with _arx_dynamo_spec_query():
            assert rules.add('tensorflow') is None
            for name in ('tensorflow', 'keras', 'h5py', 'tensorflow.keras'):
                with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
                    importlib.util.find_spec(name)
            with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
                rules.add('keras')
            for name in ('tensorflow', 'keras', 'h5py'):
                with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
                    importlib.import_module(name)
            assert importlib.util.find_spec('json') is not None
        assert importlib.util.find_spec is original
        with pytest.raises(ValueError, match='artificial bootstrap failure'):
            with _arx_dynamo_spec_query():
                raise ValueError('artificial bootstrap failure')
        assert importlib.util.find_spec is original
        assert teachers == {name for name in sys.modules
                            if name.split('.')[0] in {'tensorflow', 'keras', 'h5py'}}
    finally:
        # Temporary poison wrappers must not survive in Dynamo's cached rule map.
        rules.get_torch_obj_rule_map.cache_clear()


def test_distinct_torch_poison_objects_do_not_break_dynamo_rule_registration() -> None:
    """Cold Adam imports Dynamo: different rules must not resolve to one poison.

    Model the confirmed object-key collision without importing Dynamo: its cold
    import separately hits the existing TeacherImportBlocker third-party probe.
    """
    import torch

    tree = ast.parse((Path(torch.__file__).parent / '_dynamo/trace_rules.py').read_text())
    rules = {
        key.value: value.id
        for node in ast.walk(tree) if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant) and isinstance(value, ast.Name)
        and key.value in ('torch.manual_seed', 'torch.autograd.grad')
    }
    assert rules == {'torch.manual_seed': 'SkipFunctionVariable',
                     'torch.autograd.grad': 'TorchInGraphFunctionVariable'}
    mapping: dict[object, str] = {}
    for name, rule in rules.items():
        entry: Any = torch
        for part in name.split('.')[1:]:
            entry = getattr(entry, part)
        assert entry not in mapping or mapping[entry] == rule, 'Duplicate torch object rules'
        mapping[entry] = rule
    entries = (torch.manual_seed, torch.seed, torch.rand, torch.randn, torch.randint,
               torch.randperm, torch.autograd.grad, torch.autograd.backward,
               torch.Tensor.backward, torch.cuda.is_available, torch.cuda.init,
               torch.cuda._lazy_init, torch.nn.functional.linear, torch.nn.Linear.forward,
               torch.nn.Linear.__init__, torch.optim.Adam.__init__, torch.optim.Adam.step,
               torch.optim.Adam.zero_grad, torch.nn.init.xavier_uniform_)
    assert len({id(entry) for entry in entries}) == len(entries)
    for entry in entries:
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            entry()


def test_arx_gate_admission_and_precharge(capsys: pytest.CaptureFixture[str]) -> None:
    from types import SimpleNamespace

    from plugin_isolation import (
        ARX_GATE_NODES,
        ArxGateAccount,
        _gate_fixture,
        admit_arx_gate,
    )

    for enabled, nodes, parallel in (
        (False, ARX_GATE_NODES, False),
        (True, ARX_GATE_NODES[:1], False),
        (True, ARX_GATE_NODES[::-1], False),
        (True, (*ARX_GATE_NODES, 'extra'), False),
        (True, (*ARX_GATE_NODES, ARX_GATE_NODES[0]), False),
        (True, ARX_GATE_NODES, True),
    ):
        with pytest.raises(pytest.UsageError):
            admit_arx_gate(enabled, nodes, parallel)
    for node, enabled in ((ARX_GATE_NODES[0], False), ('wrong', True)):
        request = SimpleNamespace(node=SimpleNamespace(nodeid=node),
                                  config=SimpleNamespace(getoption=lambda _: enabled, stash={}))
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            _gate_fixture(cast(Any, request), 0)
    account = admit_arx_gate(True, ARX_GATE_NODES, False)
    account.claim(ARX_GATE_NODES[0])
    with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
        account.claim(ARX_GATE_NODES[0])
    account = ArxGateAccount()
    calls: list[str] = []

    def artificial() -> None:
        calls.append('body')
        assert account.reserved == {'spy': 1}
        raise ValueError('artificial failure')

    with pytest.raises(ValueError, match='artificial failure'):
        account.invoke('spy', 1, artificial)
    assert account.reserved == {'spy': 1} and account.completed == {}
    with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
        account.invoke('spy', 1, artificial)
    with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
        account.invoke('unknown', 1, artificial)
    assert calls == ['body']
    assert 'ARX_CPU_GATE' in capsys.readouterr().out


def test_arx_model_gate_artificial_entry_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import torch
    from plugin_isolation import ArxGateAccount, _install_model_gate

    from cipher_lab.models.arx import ArxNet
    from cipher_lab.representations.arx import build_wiring

    account = ArxGateAccount()
    account.limits.clear()
    events: list[str] = []
    parameter = SimpleNamespace(device=SimpleNamespace(type='cpu'))

    def fake_net(model: Any, wiring: Any) -> None:
        assert account.reserved['net'] == 1
        events.append('net')
        model.parameters = lambda: iter([parameter])

    def fake_seed(value: int) -> None:
        assert value == 26120411 and account.reserved['seed'] == 1
        events.append('seed')

    def fake_adam(optimizer: Any, params: Any, **kwargs: Any) -> None:
        assert account.reserved['adam'] == 1
        optimizer.param_groups = [{'params': [parameter], 'foreach': False, 'fused': False,
                                   'capturable': False, 'differentiable': False}]
        events.append('adam')

    def fake_forward(model: Any, bits: Any) -> object:
        assert account.reserved['forward'] == 1 and account.reserved['rows'] == 2
        events.append('forward')
        return object()

    def fake_backward(value: Any) -> None:
        assert account.reserved['backward'] == 1
        torch.autograd.backward(value)

    def fake_autograd(value: Any) -> None:
        assert account.reserved['autograd'] == 1
        events.append('autograd')

    def fake_step(optimizer: Any) -> None:
        assert account.reserved['step'] == 1
        torch.optim.Adam._accelerator_graph_capture_health_check(optimizer)
        optimizer.param_groups[0]['fused'] = True
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            torch.optim.Adam._accelerator_graph_capture_health_check(optimizer)
        events.append('step')
        raise ValueError('inert update failure')

    originals: dict[tuple[Any, str], Callable[..., Any]] = {
        (torch.default_generator, 'manual_seed'): fake_seed,
        (ArxNet, '__init__'): fake_net, (ArxNet, 'forward'): fake_forward,
        (torch.optim.Adam, '__init__'): fake_adam,
        (torch.optim.Adam, 'step'): fake_step,
        (torch.Tensor, 'backward'): fake_backward,
        (torch.autograd, 'backward'): fake_autograd,
    }
    with monkeypatch.context() as mp:
        gate = _install_model_gate(mp, account, originals)
        net_type: Any = ArxNet
        adam_type: Any = torch.optim.Adam
        tensor_type: Any = torch.Tensor
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            net_type.__init__(SimpleNamespace(), build_wiring('SPECK', 7, 'wired'))
        gate.seed()
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            gate.seed()
        model = SimpleNamespace()
        net_type.__init__(model, build_wiring('SPECK', 7, 'generic'))
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            net_type.__init__(SimpleNamespace(), build_wiring('SPECK', 7, 'generic'))
        optimizer = SimpleNamespace()
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            adam_type.__init__(optimizer, [object()], lr=.001, foreach=False, fused=False)
        adam_type.__init__(optimizer, [parameter], lr=.001, foreach=False, fused=False)
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            adam_type._accelerator_graph_capture_health_check(optimizer)
        bits = SimpleNamespace(device=parameter.device, shape=(2, 2, 4, 32))
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            net_type.forward(SimpleNamespace(), bits)
        net_type.forward(model, bits)
        loss = SimpleNamespace(device=parameter.device, ndim=0, requires_grad=True)
        gate.bind_loss(loss)
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            tensor_type.backward(SimpleNamespace())
        tensor_type.backward(loss)
        with pytest.raises(ValueError, match='inert update failure'):
            adam_type.step(optimizer)
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            adam_type.step(optimizer)
        assert account.reserved['step'] == 1 and 'step' not in account.completed
    assert events == ['seed', 'net', 'adam', 'forward', 'autograd', 'step']


@pytest.mark.science
def test_arx_model_numeric_gate(arx_cpu_model_gate: ArxModelGate) -> None:
    """One-shot fixture binding is required; engineering tests never execute this.

    At most 6 real models, 6 updates, 72 forward rows; deterministic artificial
    bits only. No cipher, KAT, entropy, RSS, GPU, or checkpoint files. Inert tests
    above do NOT establish these mask/LN/gradient numerical properties.
    """
    import torch

    from cipher_lab.models.arx import ArxNet
    from cipher_lab.representations.arx import build_wiring

    for cipher in ('SPECK', 'LEA', 'CHAM'):
        for mode in ('generic', 'wired'):
            graph = build_wiring(cipher, 7, mode)
            arx_cpu_model_gate.seed()
            model = ArxNet(graph)
            assert sum(p.numel() for p in model.parameters()) == 306049
            assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
                           for m in model.modules())
            # Two different, fully artificial rows, no RNG data generation.
            bits = (torch.arange(512).reshape(2, 2, 4, 32) % 3 == 0).float()
            bits.requires_grad_()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=False, fused=False)
            output = model(bits)  # 2 rows / model, one update
            assert output.shape == (2, 1)
            loss = output.square().mean()
            arx_cpu_model_gate.bind_loss(loss)
            loss.backward()
            assert bits.grad is not None
            assert torch.count_nonzero(bits.grad[:, :, ~model.valid]) == 0
            assert all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                       for p in model.parameters())
            optimizer.step()
            optimizer.zero_grad()
            model.eval()
            clean = bits.detach()
            poisoned = clean.clone()
            padding = ~model.valid
            poisoned[0, 0, padding] = float('nan')
            poisoned[0, 1, padding] = float('inf')
            poisoned[1, :, padding] = -float('inf')
            with torch.no_grad():
                expected = model(clean)  # 2
                assert torch.equal(model(poisoned), expected)  # 2
                torch.testing.assert_close(model(clean.flip(0)), expected.flip(0),
                                           rtol=1e-6, atol=1e-6)  # 2
                for row in range(2):
                    torch.testing.assert_close(model(clean[row:row + 1]), expected[row:row + 1],
                                               rtol=1e-6, atol=1e-6)  # 1 + 1
                state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                original_id = id(model)
                model.load_state_dict(state, strict=True)
                assert id(model) == original_id
                for name in model.fixed_state_names:
                    assert torch.equal(getattr(model, name), state[name])
                assert torch.equal(model(clean), expected)  # 2; total 12 / model
