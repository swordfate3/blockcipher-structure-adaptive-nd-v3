from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from typing import Any, NoReturn

import pytest

_SRC = Path(__file__).resolve().parents[1] / 'src/cipher_lab'


def _tree(path: str) -> ast.Module:
    return ast.parse((_SRC / path).read_text())


def test_legacy_functions_and_validation_order() -> None:
    tree = _tree('representations/input.py')
    unchanged = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name != 'public_backstep']
    assert sha256(''.join(map(ast.dump, unchanged)).encode()).hexdigest() == (
        'a34d2aa86e93596103172e12ea26831a7d2bea9e18df548567085cce707d8da5')
    legacy, = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == 'public_backstep']
    assert [type(n) for n in legacy.body] == [ast.Expr, ast.If, ast.Expr, ast.If, ast.Return]
    calls: list[Any] = []
    bits = object()
    result = object()

    def validate(value: object, *, pair_count: int) -> None:
        calls.append(('validate', value, pair_count))

    def view(rounds: int) -> int:
        calls.append(('view', rounds))
        return rounds

    def apply(value: object, descriptor: int, *, pair_count: int) -> object:
        calls.append(('apply', value, descriptor, pair_count))
        return result

    namespace = dict(torch=SimpleNamespace(Tensor=object), validate_bits=validate,
                     skinny_view=view, _apply_validated_view=apply)
    exec(compile(ast.Module(body=[legacy], type_ignores=[]), '<legacy wrapper>', 'exec'), namespace)
    backstep: Any = namespace['public_backstep']
    with pytest.raises(ValueError, match='pair_count'):
        backstep(bits, 0, pair_count=True)
    assert calls == []
    with pytest.raises(ValueError, match='rounds'):
        backstep(bits, 0)
    assert calls == [('validate', bits, 4)]
    assert backstep(bits, 8, pair_count=1) is result
    assert calls[1:] == [('validate', bits, 1), ('view', 8), ('apply', bits, 8, 1)]


def test_model_static_graph() -> None:
    tree = _tree('models/local_structural.py')
    calls = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert {'gather_hidden', 'apply_compiled_view', 'checkpoint', 'nn.GroupNorm'} <= calls
    assert not (calls & {'open', 'torch.load', 'torch.mean', 'torch.avg_pool1d'})
    source = ast.unparse(tree)
    assert not any(token in source for token in ('cipher_name', '.mean(', 'teacher', 'config'))
    assert 'use_reentrant=False, preserve_rng_state=False' in source
    assert '(3, 5, 7, 9, 11)' in source
    # Independently sum weights and biases of all affine layers.
    def norm(width: int) -> int:
        return 2 * width

    def linear(width: int, out: int) -> int:
        return (width + 1) * out

    total = linear(3, 96) + norm(96) + linear(6144, 64) + linear(64, 1)
    total += sum(linear(96 * k, 96) + norm(96) + linear(1728, 32) + norm(32)
                 + linear(32, 96) + norm(96) + 192 * 96 for k in (3, 5, 7, 9, 11))
    assert total == 1_103_841


def test_view_compiler_uses_explicit_sentinel_and_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab.representations import public_views
    from cipher_lab.representations.structural_layout import skinny_view

    device = object()
    long, boolean = object(), object()
    calls: list[tuple[Any, Any, Any]] = []

    def tensor(data: object, *, device: object, dtype: object) -> object:
        calls.append((data, device, dtype))
        return data

    monkeypatch.setattr(public_views, 'torch', SimpleNamespace(tensor=tensor, long=long,
                                                               bool=boolean))
    view = skinny_view(8)
    public_views.compile_view(view, device=device)  # type: ignore[arg-type]
    assert calls == [
        (tuple(row + (16,) * (3 - len(row)) for row in view.mix_sources), device, long),
        (tuple(tuple(i < len(row) for i in range(3)) for row in view.mix_sources), device, boolean),
        (view.permutation, device, long), (view.constants, device, long),
        (view.substitution_mask, device, boolean), (view.sbox, device, long),
    ]


def test_legacy_four_slots_are_shape_only() -> None:
    from cipher_lab_plugins.innovation1.single_pair.models import computation_slots

    pairs = ((0, 1), (2, 3), (4, 5), (6, 7))

    def reshape(*shape: int) -> tuple[tuple[int, int], ...]:
        assert shape == (-1, 4, 2, 64)
        return pairs

    bits = SimpleNamespace(ndim=4, shape=(4, 1, 2, 64), reshape=reshape)
    assert computation_slots(bits) is pairs


def test_gate_collection_is_inert_and_oracle_matches_opening_bytes() -> None:
    gate = Path(__file__).with_name('test_local_structural_gate.py').read_text()
    tree = ast.parse(gate)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    science, = [n for n in functions if n.name.startswith('test_')]
    assert science.name == 'test_local_structural_numeric_gate'
    assert [ast.unparse(n) for n in science.decorator_list] == ['pytest.mark.science']
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert 'torch' not in ast.unparse(node) and 'cipher_lab' not in ast.unparse(node)
    oracle, = [n for n in science.body if isinstance(n, ast.FunctionDef)
               and n.name == 'frozen_backstep']
    opening = dedent(''.join(gate.splitlines(keepends=True)[oracle.lineno - 1:oracle.end_lineno]))
    opening = opening.replace('def frozen_backstep(', 'def public_backstep(', 1).replace(
        '15],\n                           device=s.device)', '15], device=s.device)')
    assert sha256(opening.encode()).hexdigest() == (
        '5d5eee050cc473fdd57fad68661f455929c139c9f6f8456182bca7761967accc')


def test_gate_uses_formal_assembly_and_returned_forward() -> None:
    tree = ast.parse(Path(__file__).with_name('test_local_structural_gate.py').read_text())
    gate, = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == 'test_local_structural_numeric_gate']
    imports = [node for node in ast.walk(gate) if isinstance(node, ast.ImportFrom)]
    assert any(node.module == 'cipher_lab_plugins.arx_pairs.local_structural'
               and any(alias.name == 'initialize_arm' for alias in node.names) for node in imports)
    assert any(node.module == 'cipher_lab_plugins.arx_pairs.config'
               and {'PRESENT_TASK', 'SKINNY_TASK'} <= {alias.name for alias in node.names}
               for node in imports)
    calls = [node for node in ast.walk(gate) if isinstance(node, ast.Call)]
    assembly, = [node for node in calls if ast.unparse(node.func) == 'initialize_arm']
    assert [ast.unparse(arg) for arg in assembly.args] == ['mode', 'task', '26111741']
    manual = {'StructureCardM', 'LocalStructural', 'construct', 'initialized_local_structural',
              'root'}
    assert not any(ast.unparse(call.func) in manual for call in calls)
    assert any(isinstance(node, ast.For) and '(root, forward, graph)' in ast.unparse(node.target)
               for node in ast.walk(gate))
    step, = [node for node in calls if ast.unparse(node.func) == 'train_step']
    assert any(kw.arg == 'forward' and ast.unparse(kw.value) == 'forward' for kw in step.keywords)
    assert sum(ast.unparse(call.func) == 'score' and ast.unparse(call.args[0]) == 'forward'
               for call in calls) == 2


def test_gate_audit_denials_are_outside_exception_normalization() -> None:
    gate = Path(__file__).with_name('test_local_structural_gate.py').read_text()
    tree = ast.parse(gate)
    names = {'_PermissionDenied', '_deny', '_sealed_event'}
    nodes: list[ast.stmt] = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                             and n.name in names]
    namespace: dict[str, Any] = {'Any': Any, 'NoReturn': NoReturn}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<audit predicate>', 'exec'), namespace)
    denied = namespace['_PermissionDenied']
    assert issubclass(denied, BaseException) and not issubclass(denied, Exception)
    audit = namespace['_sealed_event']
    for event, event_args in [('open', (3,)), ('open', ('data.npz',)), ('mmap.__new__', (3,)),
                              ('os.listdir', ()), ('os.scandir', ()), ('fcntl.fcntl', ()),
                              ('socket.getaddrinfo', ()), ('subprocess.Popen', ()),
                              ('import', ('cipher_lab.ciphers.skinny',))]:
        with pytest.raises(denied, match='LOCAL_STRUCTURAL_GATE_PERMISSION_DENIED'):
            audit(event, event_args)
    audit('import', ('torch',))


@pytest.fixture
def gate_controls() -> tuple[ast.FunctionDef, dict[str, Any]]:
    source = Path(__file__).with_name('test_local_structural_gate.py').read_text()
    tree = ast.parse(source)
    gate, = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == 'test_local_structural_numeric_gate']
    names = {'_PermissionDenied', '_deny'}
    nodes: list[ast.stmt] = [node for node in tree.body
                            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                            and node.name in names]
    namespace: dict[str, Any] = {'Any': Any, 'NoReturn': NoReturn, 'Tensor': object}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<gate denial>', 'exec'), namespace)
    return gate, namespace


def test_gate_startup_allows_only_bound_guard_and_parents(
    gate_controls: tuple[ast.FunctionDef, dict[str, Any]],
) -> None:
    gate, namespace = gate_controls
    check, = [node for node in gate.body if isinstance(node, ast.Assert)
              and 'sys.modules' in ast.unparse(node)]
    code = compile(ast.Module(body=[check], type_ignores=[]), '<startup check>', 'exec')
    bound = {'cipher_lab_plugins', 'cipher_lab_plugins.prediction_common',
             'cipher_lab_plugins.prediction_common.tests',
             'cipher_lab_plugins.prediction_common.tests.guards'}
    namespace['sys'] = SimpleNamespace(modules=bound | {'pytest', 'conftest'})
    exec(code, namespace)
    for bad in ('torch', 'torch.autograd', 'cipher_lab', 'cipher_lab.models',
                'cipher_lab_plugins.prediction_common.training',
                'cipher_lab_plugins.prediction_common.tests.guards.extra',
                'cipher_lab_plugins.innovation1'):
        namespace['sys'].modules.add(bad)
        with pytest.raises(AssertionError):
            exec(code, namespace)
        namespace['sys'].modules.remove(bad)


def _load_gate_functions(gate: ast.FunctionDef, namespace: dict[str, Any], *names: str) -> None:
    nodes: list[ast.stmt] = []
    for name in names:
        node, = [node for node in gate.body if isinstance(node, ast.FunctionDef)
                 and node.name == name]
        # Lift only the selected control definitions, binding their closure names to fake globals.
        node.body = [ast.copy_location(ast.Global(names=stmt.names), stmt)
                     if isinstance(stmt, ast.Nonlocal) else stmt for stmt in node.body]
        nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<gate controls>', 'exec'), namespace)


def test_gate_cpu_stub_allows_fork_rng_during_replay_only(
    gate_controls: tuple[ast.FunctionDef, dict[str, Any]],
) -> None:
    gate, namespace = gate_controls
    _load_gate_functions(gate, namespace, 'cpu_accelerator')
    stub = namespace['cpu_accelerator']
    namespace.update(phase='train', replaying=True)
    assert stub() is None
    for phase in ('bootstrap', 'reference', 'initialize', 'train', 'dev', 'checkpoint', 'postload'):
        for replaying in (False, True):
            namespace.update(phase=phase, replaying=replaying)
            for check in (False, True, 0, 1, None):
                allowed = ((phase == 'initialize' and check is False and not replaying)
                           or (phase == 'train'
                               and (check is True or check is False and replaying)))
                if allowed:
                    assert stub(check) is None
                else:
                    with pytest.raises(namespace['_PermissionDenied']):
                        stub(check)


def test_gate_functional_backward_requires_one_direct_charged_delegation(
    gate_controls: tuple[ast.FunctionDef, dict[str, Any]],
) -> None:
    from sys import _getframe

    gate, namespace = gate_controls
    _load_gate_functions(gate, namespace, 'backward', 'functional_backward')
    denied = namespace['_PermissionDenied']
    functional = namespace['functional_backward']
    loss = SimpleNamespace(ndim=0, device=SimpleNamespace(type='cpu'), requires_grad=True)
    seen: list[str] = []
    attempted = {'backwards': 0}
    completed = {'calls': 1, 'updates': 0, 'backwards': 0}

    def charge(unit: str) -> None:
        assert unit == 'backwards'
        attempted[unit] += 1

    def original_functional(*args: Any, **kwargs: Any) -> None:
        assert args == (loss, None, None, False) and kwargs == {'inputs': None}
        assert namespace['replaying'] is True and attempted['backwards'] == 1
        assert completed['backwards'] == 0
        with pytest.raises(denied):
            functional(loss, None, None, False, inputs=None)
        with pytest.raises(denied):
            namespace['backward'](loss)
        seen.append('functional')

    def indirect(value: object) -> None:
        functional(value, None, None, False, inputs=None)

    def original_tensor(value: object) -> None:
        assert value is loss
        with pytest.raises(denied):
            indirect(value)
        with pytest.raises(denied):
            functional(object(), None, None, False, inputs=None)
        with pytest.raises(denied):
            functional(value, None, None, True, inputs=None)
        functional(value, None, None, False, inputs=None)
        with pytest.raises(denied):
            functional(value, None, None, False, inputs=None)

    namespace.update(phase='train', replaying=False, pending_backward_loss=None,
                     attempted=attempted, completed=completed, charge=charge, budget=lambda: None,
                     original_backward=original_tensor, original_functional=original_functional,
                     sys=SimpleNamespace(_getframe=_getframe))
    with pytest.raises(denied):
        functional(loss, None, None, False, inputs=None)
    with pytest.raises(denied):
        namespace['backward'](loss, None)
    assert attempted['backwards'] == 0 and seen == []
    assert namespace['backward'](loss) is None
    assert seen == ['functional'] and attempted['backwards'] == completed['backwards'] == 1
    assert namespace['replaying'] is False and namespace['pending_backward_loss'] is None
    with pytest.raises(denied):
        functional(loss, None, None, False, inputs=None)
    seal_setattrs = [node for node in ast.walk(gate) if isinstance(node, ast.Call)
                     and ast.unparse(node.func) == 'seal.setattr']
    assert any([ast.unparse(arg) for arg in node.args] == [
        'torch.autograd', "'backward'", 'functional_backward'] for node in seal_setattrs)
