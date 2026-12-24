"""Test-only pytest hooks: retain science cases, default deselect, poison safety net.

This is not a product execution plugin or an authorization mechanism. Subprocess
fixtures must install their own guards: monkeypatch does not cross processes.
"""
from __future__ import annotations

import importlib
import itertools
import os
import random
import secrets
import sys
import uuid
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, NamedTuple, NoReturn, cast

import pytest
from checkpoint_child_guard import TeacherImportBlocker

# Exact original functions, including pre-forward validation in mixed model files.
# Do not fake these cases into passing: their original numerical assertions remain.
SCIENCE_CASES: dict[str, frozenset[str]] = {
    'test_mlp.py': frozenset({
        'test_two_equal_relu_layers_and_backward_without_update',
        'test_reject_invalid_input', 'test_nonfinite_model_output_is_not_success',
    }),
    'test_shared_m.py': frozenset({
        'test_public_router_stable_top2_and_gate_gradient',
        'test_shared_forward_backward_no_update',
        'test_rounds_affect_representation_not_route_or_parameters',
        'test_shared_invalid_bits', 'test_spec_identity_and_family_round_validation',
        'test_pair_readout_nonlinearity_precedes_pair_average',
        'test_task_route_sample_independence_batch_alignment_pair_symmetry',
        'test_default_forward_and_public_dtype_rejection',
        'test_reject_corrupt_router_or_output_without_updates',
    }),
    'test_execution.py': frozenset({'test_unsupported_production_rss_is_not_zero'}),
    'test_checkpoints.py': frozenset({
        'test_prediction_roundtrip_exact_interface_cpu_rng_and_logits',
        'test_shared_m_roundtrip_and_wiring_identity',
    }),
    'test_training_steps.py': frozenset({
        'test_step_attempt_completion_clip_and_fixed_errors',
        'test_step_partial_forward_failure_not_refunded',
        'test_forward_limit_keeps_reserved_update_without_optimizer_step',
    }),
    'test_training_metrics.py': frozenset({
        'test_batched_evaluation_charges_rows_preserves_modes_and_no_grad',
        'test_failed_forward_not_refunded_or_completed_and_restores_mode',
        'test_shared_m_public13_rounds_and_row_unit',
        'test_partial_failure_keeps_completed_previous_batch',
    }),
    'test_arx.py': frozenset({'test_arx_model_numeric_gate'}),
    'test_arx_ciphers.py': frozenset({'test_arx_cipher_numeric_gate'}),
    'test_speck64_public.py': frozenset({'test_speck_rejects_invalid_arguments'}),
    'test_prediction_training.py': frozenset({'test_prediction_real_two_updates_closed_loop'}),
    'test_shared_m_training.py': frozenset({'test_shared_real_four_updates_closed_loop'}),
    'test_training_cli.py': frozenset({
        'test_demo_run_then_explicit_evaluate_no_new_training_or_binary_copy',
        'test_explicit_other_panel_allowed_but_task_mismatch_and_sha_rejected',
    }),
}
# Pure cipher/KAT suites belong to core but require separate permission. The
# pure-cipher SPECK suite remains excluded too; public representation tests
# such as test_simon_batch_structure are independently guarded and stay safe.
SCIENCE_FILES = frozenset({
    'test_cipher.py', 'test_ciphers.py', 'test_simon.py', 'test_simeck.py',
    'test_present.py', 'test_skinny.py', 'test_speck.py', 'test_speck_study_cipher.py',
})


def is_science(path: Path, name: str) -> bool:
    return path.name in SCIENCE_FILES or name in SCIENCE_CASES.get(path.name, ())


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item], config: pytest.Config) -> None:
    global _ARX_ONCE
    if config.getoption('--arx-cpu-gate-once'):
        if _ARX_ONCE:
            raise pytest.UsageError('ARX gate already claimed in this process')
        _ARX_ONCE = True
        config.stash[_ARX_ACCOUNT] = admit_arx_gate(
            True, tuple(item.nodeid for item in items),
            bool(os.environ.get('PYTEST_XDIST_WORKER'))
            or bool(getattr(config.option, 'numprocesses', 0))
            or bool(getattr(config.option, 'reruns', 0))
            or bool(getattr(config.option, 'count', 0)))
    for item in items:
        name = getattr(item, 'originalname', None) or item.name.split('[', 1)[0]
        if is_science(item.path, name):
            item.add_marker(pytest.mark.science)


def forbidden(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError('UNAUTHORIZED_SCIENCE: bind explicit artificial test inputs/outputs')


def _deny_torch_api(monkeypatch: pytest.MonkeyPatch, owner: Any, name: str) -> None:
    # Dynamo keys rules by callable identity. Distinct APIs must not collapse
    # onto forbidden, even though every wrapper has exactly the same refusal.
    @wraps(getattr(owner, name))
    def denied(*args: object, **kwargs: object) -> NoReturn:
        forbidden()

    monkeypatch.setattr(owner, name, denied)


def pytest_sessionstart() -> None:
    # Historical bootstrap permits collection imports. Python entropy APIs use
    # fake bytes; native library bootstrap entropy is UNKNOWN, not sandboxed.
    with pytest.MonkeyPatch.context() as bootstrap:
        bootstrap.setattr(os, 'urandom', lambda size: bytes(size))
        bootstrap.setattr(secrets, 'randbits', lambda bits: 0)
        importlib.import_module('torch')
        importlib.import_module('numpy.random')


_ARX_CONSTRUCTOR = pytest.StashKey[Callable[..., None]]()


@pytest.fixture
def arx_inert_constructor(request: pytest.FixtureRequest) -> Callable[..., None]:
    if (request.node.path != Path(__file__).with_name('test_arx.py')
            or request.node.name != 'test_inert_topology'):
        forbidden()
    return cast(Callable[..., None], request.node.stash[_ARX_CONSTRUCTOR])


@pytest.fixture(autouse=True)
def default_science_poison(monkeypatch: pytest.MonkeyPatch,
                           tmp_path_factory: pytest.TempPathFactory,
                           request: pytest.FixtureRequest) -> None:
    # Capture before poisoning; only the two dependent fixtures can use these.
    request.node.stash[_ARX_ORIGINALS] = _arx_originals()
    # CPU format/parameter initialization is allowed, never numerical forward.
    # Complements the existing T1 owner guard; no product runtime changes.
    import torch

    # Technical temp-file UUIDs must not request OS entropy after the poison.
    counter = itertools.count(1)
    monkeypatch.setattr(uuid, 'uuid4', lambda: uuid.UUID(int=next(counter)))
    import cipher_lab.artifacts as artifacts
    monkeypatch.setattr(artifacts, 'uuid4', lambda: uuid.UUID(int=next(counter)))
    # NumPy's unused legacy RNG can initialize lazily; use explicit fake bytes.
    monkeypatch.setattr(os, 'urandom', lambda size: bytes(size))
    monkeypatch.setattr(secrets, 'randbits', lambda bits: 0)
    import numpy.random  # noqa: F401
    monkeypatch.setattr(secrets, 'randbits', forbidden)
    for owner, names in (
        (secrets, ('token_bytes', 'token_hex', 'token_urlsafe', 'randbelow', 'choice')),
        (os, ('urandom',)), (random, ('SystemRandom', '_urandom')),
        (torch.Tensor, ('backward',)), (torch.autograd, ('backward', 'grad')),
        (torch.cuda, ('is_available', 'init', '_lazy_init')),
    ):
        for name in names:
            if owner in (torch.Tensor, torch.autograd, torch.cuda):
                _deny_torch_api(monkeypatch, owner, name)
            else:
                monkeypatch.setattr(owner, name, forbidden)
    for cls in (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD):
        for name in ('__init__', 'step', 'zero_grad'):
            _deny_torch_api(monkeypatch, cls, name)
    for layer_cls in (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d,
                torch.nn.Conv3d, torch.nn.GroupNorm, torch.nn.LayerNorm):
        _deny_torch_api(monkeypatch, layer_cls, 'forward')
    for name in ('linear', 'conv1d', 'conv2d', 'conv3d', 'group_norm', 'layer_norm'):
        _deny_torch_api(monkeypatch, torch.nn.functional, name)
    # Catch other real Torch layers (including toy networks), but allow custom
    # explicit artificial test components and nonnumerical container/identity.
    original_call = cast(Callable[..., Any], torch.nn.Module._call_impl)

    def guarded_call(model: Any, *args: object, **kwargs: object) -> Any:
        if type(model).__module__.startswith('torch.nn.') and type(model) not in (
                torch.nn.Sequential, torch.nn.Identity):
            forbidden()
        return original_call(model, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, '_call_impl', guarded_call)
    from cipher_lab.models.arx import ArxNet
    request.node.stash[_ARX_CONSTRUCTOR] = ArxNet.__init__
    monkeypatch.setattr(ArxNet, '__init__', forbidden)
    monkeypatch.setattr(ArxNet, 'forward', forbidden)
    if request.node.path in (Path(__file__).with_name('test_arx.py'),
                             Path(__file__).with_name('test_arx_ciphers.py')):
        # New ARX scope forbids initialization, unlike historical format fixtures.
        # Only test_inert_topology explicitly substitutes parameter-free declarations.
        for layer_cls in (torch.nn.Linear, torch.nn.LayerNorm):
            _deny_torch_api(monkeypatch, layer_cls, '__init__')
        for name in ('xavier_uniform_', 'zeros_', 'ones_'):
            _deny_torch_api(monkeypatch, torch.nn.init, name)
        for name in ('uniform_', 'normal_', 'random_', 'bernoulli_'):
            _deny_torch_api(monkeypatch, torch.Tensor, name)
        for name in ('manual_seed', 'seed', 'rand', 'randn', 'randint', 'randperm'):
            _deny_torch_api(monkeypatch, torch, name)
    from cipher_lab.models import BitMLP, FeatureBitMLP, FrontierBitMLP, SharedM
    for model_cls in (BitMLP, FeatureBitMLP, FrontierBitMLP, SharedM):
        monkeypatch.setattr(model_cls, 'forward', forbidden)
    for family in ('simon', 'simeck', 'present', 'skinny', 'speck', 'speck_tensor', 'speck64'):
        module = importlib.import_module('cipher_lab.ciphers.' + family)
        for name in ('encrypt_many', 'encrypt_batch', 'encrypt',
                     'encrypt_scalar', 'encrypt_tensor'):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, forbidden)
    # Importing these pure declarations is not cipher execution. Preserve public
    # signature metadata for static inspection, but never release real arithmetic.
    for family in ('speck64', 'lea', 'cham'):
        module = importlib.import_module('cipher_lab.ciphers.' + family)
        if family == 'speck64':
            monkeypatch.setattr(module, 'encrypt_many', forbidden)
            monkeypatch.setattr(module, '_round', forbidden)
        for name in ('encrypt_word_rows', '_rol', '_ror'):
            if hasattr(module, name):
                original = getattr(module, name)

                @wraps(original)
                def denied(*args: object, **kwargs: object) -> NoReturn:
                    forbidden()

                monkeypatch.setattr(module, name, denied)
    import cipher_lab.execution as execution
    monkeypatch.setattr(execution, 'production_rss_bytes', forbidden)
    # Catch already imported aliases as well. Later imports see poisoned entries.
    for name, module in tuple(sys.modules.items()):
        if name.startswith(('cipher_lab.', 'cipher_lab_plugins.')):
            for attr in ('production_rss_bytes', '_nvidia_smi_runner', '_windows_api'):
                if hasattr(module, attr):
                    monkeypatch.setattr(module, attr, forbidden)
    # Decode only in-memory artificial archives or test-owned temporary files;
    # never read actual saved weights/NPZ from project data/models/results.
    import numpy as np

    base = tmp_path_factory.getbasetemp().resolve()
    for loader_owner in (np, torch):
        original_load = loader_owner.load

        def guarded_load(source: object, *args: object,
                         _load: Any = original_load, **kwargs: object) -> Any:
            candidate = source if isinstance(source, (str, bytes, os.PathLike)) else getattr(
                source, 'name', None)
            if isinstance(candidate, (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(candidate)).resolve()
                if not path.is_relative_to(base):
                    forbidden()
            return _load(source, *args, **kwargs)

        monkeypatch.setattr(loader_owner, 'load', guarded_load)
    # Do not fabricate preimported identities: production checks membership.
    # Actual imports are rejected; explicit fake sys.modules injection still works.
    monkeypatch.setattr(sys, 'meta_path', [TeacherImportBlocker(), *sys.meta_path])


def pytest_report_header() -> str:
    return ('Science cases retained; default -m "not science"; '
            'marker selection is NOT authorization.')


ARX_GATE_NODES = ('tests/test_arx.py::test_arx_model_numeric_gate',
                  'tests/test_arx_ciphers.py::test_arx_cipher_numeric_gate')
_ARX_ONCE = False
_ARX_ACCOUNT = pytest.StashKey['ArxGateAccount']()
_ARX_ORIGINALS = pytest.StashKey[dict[tuple[Any, str], Callable[..., Any]]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption('--arx-cpu-gate-once', action='store_true', default=False,
                     help='Fixed two-node CPU gate only; not a science-wide opt-in')


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item) -> Generator[None, Any, None]:
    outcome = yield
    report = outcome.get_result()
    if report.failed and _ARX_ACCOUNT in item.config.stash:
        item.config.stash[_ARX_ACCOUNT].failed = True


def pytest_collection_finish(session: pytest.Session) -> None:
    if session.config.getoption('--arx-cpu-gate-once'):
        admit_arx_gate(True, tuple(item.nodeid for item in session.items), False)


class ArxGateAccount:
    """Test accounting, not a hostile-code sandbox or production approval API."""

    def __init__(self) -> None:
        self.claimed: list[str] = []
        self.limits = {'spy': 1}
        self.reserved: dict[str, int] = {}
        self.completed: dict[str, int] = {}
        self.stack: list[str] = []
        self.failed = False
        self.finished = False

    def claim(self, node: str) -> None:
        if (self.failed or len(self.claimed) >= 2
                or node != ARX_GATE_NODES[len(self.claimed)]
                or self.stack or (self.claimed and not self.finished)):
            forbidden()
        self.claimed.append(node)
        self.finished = False

    def charge(self, name: str, units: int = 1) -> None:
        used = self.reserved.get(name, 0)
        if (self.failed or type(units) is not int or units < 1 or name not in self.limits
                or used + units > self.limits[name]):
            forbidden()
        self.reserved[name] = used + units
        if not self.stack:
            print('ARX_CPU_GATE reserve', name, self.reserved[name], flush=True)

    def invoke(self, name: str, units: int, body: Callable[[], Any]) -> Any:
        self.charge(name, units)
        try:
            with self.inside(name):
                result = body()
        except BaseException:
            self.failed = True
            print('ARX_CPU_GATE failed', name, flush=True)
            raise
        self.completed[name] = self.completed.get(name, 0) + units
        if not self.stack:
            print('ARX_CPU_GATE complete', name, self.completed[name], flush=True)
        return result

    @contextmanager
    def inside(self, name: str) -> Iterator[None]:
        self.stack.append(name)
        try:
            yield
        finally:
            assert self.stack.pop() == name

    def finish(self) -> None:
        print('ARX_CPU_GATE totals reserved', sorted(self.reserved.items()),
              'completed', sorted(self.completed.items()), flush=True)
        assert not self.failed and self.reserved == self.completed == self.limits
        self.finished = True


def admit_arx_gate(enabled: bool, nodes: Sequence[str], parallel: bool) -> ArxGateAccount:
    if not enabled or tuple(nodes) != ARX_GATE_NODES or parallel:
        raise pytest.UsageError('ARX gate requires exactly model then cipher; no retry/parallel')
    account = ArxGateAccount()
    account.limits.clear()
    return account


def _arx_originals() -> dict[tuple[Any, str], Callable[..., Any]]:
    import torch

    from cipher_lab.models.arx import ArxNet

    owners: list[tuple[Any, tuple[str, ...]]] = [
        (ArxNet, ('__init__', 'forward')),
        (torch.nn.Module, ('_call_impl',)),
        (torch.nn.Linear, ('__init__', 'forward')),
        (torch.nn.LayerNorm, ('__init__', 'forward')),
        (torch.nn.functional, ('linear', 'layer_norm')),
        (torch.nn.init, ('kaiming_uniform_', 'xavier_uniform_', 'ones_', 'zeros_', 'uniform_')),
        (torch.Tensor, ('uniform_', 'backward')),
        (torch.autograd, ('backward',)),
        (torch.optim.Adam, ('__init__', 'step', 'zero_grad')),
    ]
    for family in ('speck64', 'lea', 'cham'):
        module = importlib.import_module('cipher_lab.ciphers.' + family)
        owners.append((module, tuple(n for n in (
            'encrypt_many', 'encrypt_word_rows', '_round', '_ror', '_rol')
            if hasattr(module, n))))
    entries = {(owner, name): getattr(owner, name) for owner, names in owners for name in names}
    entries[torch.default_generator, 'manual_seed'] = torch.default_generator.manual_seed
    return entries


def _gate_fixture(request: pytest.FixtureRequest, index: int) -> ArxGateAccount:
    if (request.node.nodeid != ARX_GATE_NODES[index]
            or not request.config.getoption('--arx-cpu-gate-once')
            or _ARX_ACCOUNT not in request.config.stash):
        forbidden()
    account = request.config.stash[_ARX_ACCOUNT]
    account.claim(request.node.nodeid)
    return account


@contextmanager
def _arx_dynamo_spec_query() -> Iterator[None]:
    import torch

    original = importlib.util.find_spec
    source = Path(torch.__file__).parent / '_dynamo/trace_rules.py'

    @wraps(original)
    def find_spec(name: str, package: str | None = None) -> Any:
        frame = sys._getframe(1)
        module = sys.modules.get('torch._dynamo.trace_rules')
        add = getattr(module, 'add', None)
        if (name == 'tensorflow' and package is None and module is not None
                and frame.f_globals is vars(module)
                and frame.f_code is getattr(add, '__code__', None)
                and getattr(module, '__file__', None) == str(source)):
            return None
        return original(name, package)

    importlib.util.find_spec = find_spec
    try:
        yield
    finally:
        importlib.util.find_spec = original


def _arx_dynamo_bootstrap() -> None:
    # Dependency initialization only, after exact admission and full poison.
    # Any import failure propagates before the first seed/Net; never continue.
    with _arx_dynamo_spec_query():
        rules = importlib.import_module('torch._dynamo.trace_rules')
        rules.get_torch_obj_rule_map()


class ArxModelGate(NamedTuple):
    seed: Callable[[], None]
    bind_loss: Callable[[Any], None]


@pytest.fixture
def arx_cpu_model_gate(default_science_poison: None, request: pytest.FixtureRequest,
                       monkeypatch: pytest.MonkeyPatch) -> Iterator[ArxModelGate]:
    account = _gate_fixture(request, 0)
    _arx_dynamo_bootstrap()
    seed = _install_model_gate(monkeypatch, account, request.node.stash[_ARX_ORIGINALS])
    yield seed
    account.finish()


def _install_model_gate(mp: pytest.MonkeyPatch, a: ArxGateAccount,
                        originals: dict[tuple[Any, str], Callable[..., Any]]) -> ArxModelGate:
    import torch

    from cipher_lab.models.arx import ArxNet
    from cipher_lab.representations.arx import build_wiring

    # Saved bound method, not torch.manual_seed (which probes accelerators).
    cpu_seed = originals[torch.default_generator, 'manual_seed']
    a.limits.update(seed=6, net=6, adam=6, backward=6, autograd=6, step=6, zero=6,
                    forward=42, rows=72, linear_init=54, norm_init=42,
                    kaiming_uniform_=54, uniform_=54, xavier_uniform_=54,
                    ones_=84, zeros_=138, tensor_uniform=162,
                    linear=378, layer_norm=294, linear_forward=378, norm_forward=294)
    models: list[Any] = []
    optimizers: list[Any] = []
    layers: list[Any] = []
    parameters: list[Any] = []
    forward_index = 0
    active_layer: list[Any] = []
    building: list[Any] = []
    loss: list[Any] = []

    def original(owner: Any, name: str, *args: Any, **kwargs: Any) -> Any:
        return originals[owner, name](*args, **kwargs)

    def owned(value: Any, values: list[Any]) -> bool:
        return any(value is item for item in values)

    def seed() -> None:
        if (a.stack or len(models) != a.reserved.get('seed', 0)
                or (models and forward_index != len(models) * 7)):
            forbidden()
        a.invoke('seed', 1, lambda: cpu_seed(26120411))

    def net(model: Any, wiring: Any) -> None:
        index = len(models)
        if (a.stack or index >= 6 or torch.get_default_device().type != 'cpu'
                or a.completed.get('seed', 0) != index + 1
                or wiring != build_wiring(('SPECK', 'LEA', 'CHAM')[index // 2],
                                          7, ('generic', 'wired')[index % 2])):
            forbidden()
        a.invoke('net', 1, lambda: original(ArxNet, '__init__', model, wiring))
        assert all(p.device.type == 'cpu' for p in model.parameters())
        models.append(model)
        parameters.extend(model.parameters())

    def layer_init(cls: Any, name: str, expected: list[Any]) -> None:
        def construct(layer: Any, *args: Any, **kwargs: Any) -> None:
            if a.stack != ['net'] or (args, kwargs) != expected[len(layers) % 16]:
                forbidden()
            building.append(layer)
            try:
                a.invoke(name, 1, lambda: original(cls, '__init__', layer, *args, **kwargs))
                layers.append(layer)
            finally:
                building.pop()
        mp.setattr(cls, '__init__', construct)

    declarations = [((3, 32), {'bias': True}),
                    ((32,), {'eps': 1e-5, 'elementwise_affine': True, 'bias': True})]
    declarations += [((224, 32), {'bias': True}), declarations[1]] * 6
    declarations += [((4096, 64), {'bias': True}), ((64, 1), {'bias': True})]
    layer_init(torch.nn.Linear, 'linear_init', declarations)
    layer_init(torch.nn.LayerNorm, 'norm_init', declarations)

    # Initialization only within the admitted constructor; post-construction
    # reinitialization and unrelated parameter tensors stay poisoned.
    for name in ('kaiming_uniform_', 'uniform_', 'xavier_uniform_', 'ones_', 'zeros_'):
        def initialize(tensor: Any, *args: Any, _name: str = name, **kwargs: Any) -> Any:
            if a.stack not in (['net'], ['net', 'linear_init'], ['net', 'norm_init']):
                forbidden()
            if not any(tensor is p for layer in layers + building for p in layer.parameters()):
                forbidden()
            return a.invoke(_name, 1, lambda: original(torch.nn.init, _name,
                                                       tensor, *args, **kwargs))
        mp.setattr(torch.nn.init, name, initialize)

    def uniform(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        if (not a.stack or a.stack[0] != 'net' or a.stack[-1] not in (
                'kaiming_uniform_', 'uniform_', 'xavier_uniform_')
                or not any(tensor is p for layer in layers + building for p in layer.parameters())):
            forbidden()
        return a.invoke('tensor_uniform', 1,
                        lambda: original(torch.Tensor, 'uniform_', tensor, *args, **kwargs))

    def call(model: Any, *args: Any, **kwargs: Any) -> Any:
        if not owned(model, models + layers):
            forbidden()
        return original(torch.nn.Module, '_call_impl', model, *args, **kwargs)

    def forward(model: Any, bits: Any) -> Any:
        nonlocal forward_index
        index = forward_index // 7
        rows = (2, 2, 2, 2, 1, 1, 2)[forward_index % 7]
        if (a.stack or index >= len(models) or model is not models[index]
                or (forward_index % 7 and a.completed.get('zero', 0) != index + 1)
                or bits.device.type != 'cpu' or tuple(bits.shape) != (rows, 2, 4, 32)
                or a.completed.get('adam', 0) != index + 1):
            forbidden()
        a.charge('rows', rows)
        forward_index += 1
        result = a.invoke('forward', 1, lambda: original(ArxNet, 'forward', model, bits))
        a.completed['rows'] = a.completed.get('rows', 0) + rows
        return result

    for cls, label, functional in ((torch.nn.Linear, 'linear_forward', 'linear'),
                                    (torch.nn.LayerNorm, 'norm_forward', 'layer_norm')):
        def layer_forward(layer: Any, value: Any, _cls: Any = cls,
                          _label: str = label) -> Any:
            if (a.stack != ['forward'] or not owned(
                    layer, list(models[(forward_index - 1) // 7].modules()))):
                forbidden()
            active_layer.append(layer)
            try:
                return a.invoke(_label, 1, lambda: original(_cls, 'forward', layer, value))
            finally:
                active_layer.pop()
        mp.setattr(cls, 'forward', layer_forward)

        def function(value: Any, *args: Any, _name: str = functional, **kwargs: Any) -> Any:
            if (len(a.stack) != 2 or a.stack[0] != 'forward' or not active_layer
                    or not args or not any(arg is active_layer[-1].weight for arg in args)):
                forbidden()
            return a.invoke(_name, 1, lambda: original(torch.nn.functional, _name,
                                                       value, *args, **kwargs))
        mp.setattr(torch.nn.functional, functional, function)

    def adam(optimizer: Any, params: Any, **kwargs: Any) -> None:
        values = list(params)
        if (a.stack or len(optimizers) >= len(models)
                or kwargs != {'lr': 0.001, 'foreach': False, 'fused': False}
                or len(values) != len(list(models[-1].parameters()))
                or any(p is not q for p, q in zip(values, models[-1].parameters(), strict=True))):
            forbidden()
        a.invoke('adam', 1, lambda: original(torch.optim.Adam, '__init__', optimizer,
                                             values, **kwargs))
        optimizers.append(optimizer)

    def bind_loss(value: Any) -> None:
        if (a.stack or len(loss) != a.reserved.get('backward', 0)
                or forward_index != len(loss) * 7 + 1
                or value.device.type != 'cpu' or value.ndim != 0 or not value.requires_grad):
            forbidden()
        loss.append(value)

    def backward(value: Any, *args: Any, **kwargs: Any) -> Any:
        index = a.reserved.get('backward', 0)
        if (a.stack or args or kwargs or forward_index != index * 7 + 1
                or len(loss) != index + 1 or value is not loss[index]):
            forbidden()
        return a.invoke('backward', 1, lambda: original(torch.Tensor, 'backward', value))

    def autograd(tensors: Any, *args: Any, **kwargs: Any) -> Any:
        if a.stack != ['backward'] or tensors is not loss[-1]:
            forbidden()
        return a.invoke('autograd', 1, lambda: original(torch.autograd, 'backward',
                                                       tensors, *args, **kwargs))

    def action(optimizer: Any, _name: str) -> Any:
        index = a.reserved.get(_name, 0)
        prerequisite = 'backward' if _name == 'step' else 'step'
        if (a.stack or index >= len(optimizers) or optimizer is not optimizers[index]
                or a.completed.get(prerequisite, 0) != index + 1
                or forward_index != index * 7 + 1):
            forbidden()
        return a.invoke(_name, 1, lambda: original(torch.optim.Adam,
                         'zero_grad' if _name == 'zero' else 'step', optimizer))

    def healthcheck(optimizer: Any) -> None:
        if a.stack != ['step'] or not owned(optimizer, optimizers):
            forbidden()
        for group in optimizer.param_groups:
            if (any(p.device.type != 'cpu' or not owned(p, parameters) for p in group['params'])
                    or any(group.get(flag) for flag in ('capturable', 'differentiable',
                                                       'foreach', 'fused'))):
                forbidden()

    mp.setattr(ArxNet, '__init__', net)
    mp.setattr(ArxNet, 'forward', forward)
    mp.setattr(torch.Tensor, 'uniform_', uniform)
    mp.setattr(torch.nn.Module, '_call_impl', call)
    mp.setattr(torch.optim.Adam, '__init__', adam)
    mp.setattr(torch.optim.Adam, 'step', lambda optimizer: action(optimizer, 'step'))
    mp.setattr(torch.optim.Adam, 'zero_grad', lambda optimizer: action(optimizer, 'zero'))
    mp.setattr(torch.optim.Adam, '_accelerator_graph_capture_health_check', healthcheck)
    mp.setattr(torch.Tensor, 'backward', backward)
    mp.setattr(torch.autograd, 'backward', autograd)
    for (owner, name), body in originals.items():
        if owner is not torch.default_generator and not getattr(
                owner, '__name__', '').startswith('cipher_lab.ciphers.'):
            wraps(body)(getattr(owner, name))
    return ArxModelGate(seed, bind_loss)


class ArxCipherGate:
    def __init__(self, mp: pytest.MonkeyPatch, account: ArxGateAccount,
                 originals: dict[tuple[Any, str], Callable[..., Any]]) -> None:
        self.a = account
        self.originals = originals
        self.batch_index = [0, 0, 0]
        self.scalar_index = [0, 0, 0]
        self.invalid_index = [0, 0, 0]
        self.a.limits['cipher_units'] = 382  # hard max 384 is not two spare calls
        self.modules = [importlib.import_module('cipher_lab.ciphers.' + family)
                        for family in ('speck64', 'lea', 'cham')]
        for i, (module, limit) in enumerate(zip(self.modules, (27, 24, 80), strict=True)):
            self.a.limits.update({f'batch{i}': limit + 7, f'rows{i}': limit + 13,
                                  f'scalar{i}': limit + 5, f'invalid{i}': 22})
            mp.setattr(module, 'encrypt_word_rows', self._entry(i))
            if i == 0:
                mp.setattr(module, 'encrypt_many', self._speck_scalar)
            for helper in ('_round', '_ror', '_rol'):
                if hasattr(module, helper):
                    mp.setattr(module, helper, self._helper(i, helper))
        # From source: SPECK scalar 2r-1; batch 2r-1 ror and 2*(2r-1) rol
        # (_ror nests _rol). LEA 2r ror, 7r rol; CHAM 24+2r rol per call.
        self.a.limits.update({'0_round': 994, '0_ror': 1100, '0_rol': 2200,
                              '1_ror': 936, '1_rol': 3276, '2_rol': 9688})

    def _entry(self, family: int) -> Callable[..., Any]:
        original = self.originals[self.modules[family], 'encrypt_word_rows']

        @wraps(original)
        def entry(state: Any, keys: Any, rounds: Any) -> Any:
            # Only batch() may release the production entry, including validation.
            if self.a.stack != [f'batch{family}'] and self.a.stack != [f'invalid{family}']:
                forbidden()
            return original(state, keys, rounds)
        return entry

    @staticmethod
    def valid(family: int, state: Any, keys: Any, rounds: Any) -> bool:
        import numpy as np

        dtype = np.dtype('uint16' if family == 2 else 'uint32')
        return bool(type(rounds) is int and 1 <= rounds <= (27, 24, 80)[family]
                    and isinstance(state, np.ndarray) and isinstance(keys, np.ndarray)
                    and state.dtype == keys.dtype == dtype and dtype.isnative
                    and state.flags.c_contiguous and keys.flags.c_contiguous
                    and state.ndim == keys.ndim == 2 and 1 <= state.shape[0] <= 65536
                    and state.shape[1] == (2 if family == 0 else 4)
                    and keys.shape == (state.shape[0], 8 if family == 2 else 4))

    @staticmethod
    def invalid_cases(family: int) -> list[tuple[Any, Any, Any]]:
        import numpy as np

        # Structural fingerprints of the original 22 validation fixtures. No
        # arithmetic/key material; charge=1 is not a large-batch authorization.
        dtype = np.dtype('uint16' if family == 2 else 'uint32')
        wrong = np.dtype('uint32' if family == 2 else 'uint16')
        s, k = (2 if family == 0 else 4), (8 if family == 2 else 4)
        sd, kd = (dtype.str, (1, s), True), (dtype.str, (1, k), True)
        one = (int, 1)
        return [
            ('list', kd, one), (sd, 'list', one),
            ((np.dtype('int64').str, (1, s), True), kd, one),
            (sd, (np.dtype('bool').str, (1, k), True), one),
            ((np.dtype('float64').str, (1, s), True), kd, one),
            (sd, (wrong.str, (1, k), True), one),
            ((wrong.str, (1, s), True), kd, one),
            ((dtype.newbyteorder('S').str, (1, s), True), kd, one),
            (sd, (dtype.newbyteorder('S').str, (1, k), True), one),
            ((dtype.str, (1, s), False), kd, one),
            (sd, (dtype.str, (1, k), False), one),
            ((dtype.str, (s,), True), kd, one),
            (sd, (dtype.str, (k,), True), one),
            ((dtype.str, (1, s - 1), True), kd, one),
            (sd, (dtype.str, (1, k - 1), True), one),
            ((dtype.str, (0, s), True), (dtype.str, (0, k), True), one),
            ((dtype.str, (2, s), True), kd, one),
            (sd, kd, (bool, True)), (sd, kd, (int, 0)),
            (sd, kd, (int, (27, 24, 80)[family] + 1)),
            (sd, kd, (float, 1.0)),
            ((dtype.str, (65537, s), True), (dtype.str, (65537, k), True), one),
        ]

    @staticmethod
    def descriptor(value: Any) -> Any:
        import numpy as np

        if type(value) is list:
            return 'list'
        if type(value) is np.ndarray:
            return value.dtype.str, value.shape, bool(value.flags.c_contiguous)
        return None

    def batch(self, entry: Callable[..., Any], state: Any, keys: Any,
              rounds: Any, charge: int | None = None) -> Any:
        family = next((i for i, m in enumerate(self.modules)
                       if entry is m.encrypt_word_rows), -1)
        if family < 0 or self.a.stack:
            forbidden()
        limit = (27, 24, 80)[family]
        index = self.batch_index[family]
        # All successful families precede all invalid families in the old test.
        if charge is None:
            expected = [(r, 1) for r in range(1, limit + 1)] + [
                (limit, 1), (limit, 4), (limit, 4)] + [(limit, 1)] * 4
            if (index >= len(expected) or not self.valid(family, state, keys, rounds)
                    or (rounds, state.shape[0]) != expected[index]
                    or self.scalar_index[family] != (index + 1 if index <= limit else limit + 5)
                    or any(self.batch_index[j] != (27, 24, 80)[j] + 7
                           for j in range(family))):
                forbidden()
            self.a.charge('cipher_units', state.shape[0])
            self.a.charge(f'rows{family}', state.shape[0])
            self.batch_index[family] += 1
            result = self.a.invoke(f'batch{family}', 1, lambda: entry(state, keys, rounds))
            self.a.completed[f'rows{family}'] = (
                self.a.completed.get(f'rows{family}', 0) + state.shape[0])
            self.a.completed['cipher_units'] = (
                self.a.completed.get('cipher_units', 0) + state.shape[0])
            return result
        invalid_index = self.invalid_index[family]
        if (type(charge) is not int or charge != 1 or invalid_index >= 22
                or self.scalar_index != [32, 29, 85]
                or (self.descriptor(state), self.descriptor(keys), (type(rounds), rounds))
                != self.invalid_cases(family)[invalid_index]
                or self.valid(family, state, keys, rounds)
                or self.batch_index != [34, 31, 87]
                or any(self.a.completed.get(f'invalid{j}', 0) != 22 for j in range(family))):
            forbidden()
        # Validation raises by design: counted as a completed rejected-call unit
        # only for ValueError. The reservation survives every other failure too.
        self.invalid_index[family] += 1
        name = f'invalid{family}'
        self.a.charge('cipher_units')
        self.a.charge(name)
        with self.a.inside(name):
            try:
                result = entry(state, keys, rounds)
            except ValueError:
                self.a.completed[name] = self.a.completed.get(name, 0) + 1
                self.a.completed['cipher_units'] = self.a.completed.get('cipher_units', 0) + 1
                print('ARX_CPU_GATE rejected', name, self.a.completed[name], flush=True)
                raise
            except BaseException:
                self.a.failed = True
                raise
        self.a.failed = True
        raise AssertionError('invalid cipher call unexpectedly succeeded')

    def reference(self, family: int, body: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(body)
        def reference(state: Any, key: Any, rounds: int) -> Any:
            limit = (27, 24, 80)[family]
            expected = list(range(1, limit + 1)) + [limit] * 5
            index = self.scalar_index[family]
            if (self.a.stack or index >= len(expected) or type(rounds) is not int
                    or self.batch_index[family] != min(index, limit + 1)
                    or any(self.batch_index[j] != (27, 24, 80)[j] + 7
                           for j in range(family))
                    or rounds != expected[index]
                    or type(state) is not tuple or len(state) != (2 if family == 0 else 4)
                    or type(key) is not tuple or len(key) != (8 if family == 2 else 4)
                    or any(type(v) is not int or not 0 <= v < 2 ** (16 if family == 2 else 32)
                           for v in (*state, *key))):
                forbidden()
            self.scalar_index[family] += 1
            self.a.charge('cipher_units')
            result = self.a.invoke(f'scalar{family}', 1, lambda: body(state, key, rounds))
            self.a.completed['cipher_units'] = self.a.completed.get('cipher_units', 0) + 1
            return result
        return reference

    def _speck_scalar(self, points: Any, key: Any, rounds: Any) -> Any:
        if self.a.stack != ['scalar0'] or type(points) is not tuple or len(points) != 1:
            forbidden()
        # The local reference already reserved the unit; never double charge.
        return self.originals[self.modules[0], 'encrypt_many'](points, key, rounds)

    def _helper(self, family: int, helper: str) -> Callable[..., Any]:
        original = self.originals[self.modules[family], helper]

        @wraps(original)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            parent = self.a.stack
            allowed = ([f'scalar{family}'] if helper == '_round' else [f'batch{family}'])
            if parent != allowed and not (
                    helper == '_rol' and parent == [f'batch{family}', f'{family}_ror']):
                forbidden()
            return self.a.invoke(f'{family}{helper}', 1, lambda: original(*args, **kwargs))
        return wrapped


@pytest.fixture
def arx_cpu_cipher_gate(default_science_poison: None, request: pytest.FixtureRequest,
                        monkeypatch: pytest.MonkeyPatch) -> Iterator[ArxCipherGate]:
    account = _gate_fixture(request, 1)
    gate = ArxCipherGate(monkeypatch, account, request.node.stash[_ARX_ORIGINALS])
    yield gate
    account.finish()
