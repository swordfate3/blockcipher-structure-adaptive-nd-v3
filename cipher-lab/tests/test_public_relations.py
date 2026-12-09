"""Owned public integer compiler and inert model checks: no NN/RNG/optimizer values."""
from __future__ import annotations

import ast
import importlib
import inspect
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn


def _compiler() -> Any:
    return importlib.import_module('cipher_lab.representations.public_relations')


def _program(w: int, *instructions: Any, outputs: tuple[str, ...] = ('x', 'y')) -> Any:
    c = _compiler()
    return c.PublicProgram(w, ('x', 'y'), outputs, tuple(instructions))


def test_w4_rotation_copy_chain_has_literal_msb0_ports() -> None:
    c = _compiler()
    result = c.compile_relations(_program(
        4, c.WordInstruction('ROT', 'x', ('x',), 'ROR', 1),
        c.WordInstruction('COPY', 'y', ('x',)),
        c.WordInstruction('ROT', 'y', ('y',), 'ROL', 2)))
    assert result.opcodes == (1,) * 4 + (0,) * 4 + (1,) * 4
    assert result.targets == (0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7)
    assert result.ports == ((3, 8), (0, 8), (1, 8), (2, 8),
                            (3, 8), (0, 8), (1, 8), (2, 8),
                            (1, 8), (2, 8), (3, 8), (0, 8))
    assert result.masks == ((1, 0),) * 12
    assert isinstance(result, tuple) and hash(result)
    with pytest.raises(AttributeError):
        setattr(result, 'targets', ())


def test_w8_add_xor_reset_anchor_and_opaque_key_is_missing() -> None:
    c = _compiler()
    result = c.compile_relations(_program(
        8, c.WordInstruction('ROT', 'x', ('x',), 'ROR', 2),
        c.WordInstruction('ADD', 'x', ('x', 'y')),
        c.WordInstruction('XOR', 'x', ('x', None)),
        c.WordInstruction('ROT', 'y', ('y',), 'ROL', 3),
        c.WordInstruction('XOR', 'y', ('y', 'x')),
        c.WordInstruction('COPY', 'x', ('y',))))
    assert result.ports[8:16] == ((6, 8), (7, 9), (0, 10), (1, 11),
                                  (2, 12), (3, 13), (4, 14), (5, 15))
    assert result.ports[16:24] == ((0, 16), (1, 16), (2, 16), (3, 16),
                                   (4, 16), (5, 16), (6, 16), (7, 16))
    assert result.masks[16:24] == ((1, 0),) * 8
    assert result.ports[32:40] == ((11, 0), (12, 1), (13, 2), (14, 3),
                                   (15, 4), (8, 5), (9, 6), (10, 7))
    assert result.ports[40:] == ((8, 16), (9, 16), (10, 16), (11, 16),
                                (12, 16), (13, 16), (14, 16), (15, 16))
    left_key = c.compile_relations(_program(4, c.WordInstruction('XOR', 'y', (None, 'x'))))
    assert left_key.ports == ((8, 0), (8, 1), (8, 2), (8, 3))
    assert left_key.masks == ((0, 1),) * 4


def test_output_order_and_miswired_reverse_only_valid_sources() -> None:
    c = _compiler()
    program = _program(4, c.WordInstruction('ROT', 'x', ('y',), 'ROR', 1),
                       c.WordInstruction('XOR', 'y', ('x', None)), outputs=('y', 'x'))
    b, wrong = c.compile_relations(program), c.compile_relations(program, miswired=True)
    assert b.targets == (4, 5, 6, 7, 0, 1, 2, 3)
    assert b.ports[:4] == ((3, 8), (0, 8), (1, 8), (2, 8))
    assert wrong.ports[:4] == ((0, 8), (3, 8), (2, 8), (1, 8))
    assert wrong.targets == b.targets and wrong.opcodes == b.opcodes and wrong.masks == b.masks
    for port in range(2):
        assert Counter(p[port] // 4 for p, m in zip(b.ports, b.masks, strict=True) if m[port]) == (
            Counter(p[port] // 4 for p, m in zip(wrong.ports, wrong.masks, strict=True) if m[port]))
    assert all(p[k] == 8 for p, m in zip(wrong.ports, wrong.masks, strict=True)
               for k in range(2) if not m[k])


def test_miswired_dual_ports_reverse_composed_views_with_literal_expectations() -> None:
    c = _compiler()
    program = _program(4, c.WordInstruction('ROT', 'x', ('x',), 'ROR', 1),
                       c.WordInstruction('COPY', 'y', ('x',)),
                       c.WordInstruction('ROT', 'y', ('y',), 'ROL', 2),
                       c.WordInstruction('XOR', 'x', ('y', 'x')))
    b, wrong = c.compile_relations(program), c.compile_relations(program, miswired=True)
    assert b.ports[-4:] == ((1, 3), (2, 0), (3, 1), (0, 2))
    assert wrong.ports[-4:] == ((2, 0), (1, 3), (0, 2), (3, 1))
    assert b.masks[-4:] == wrong.masks[-4:] == ((1, 1),) * 4
    assert wrong.targets == b.targets and wrong.opcodes == b.opcodes and wrong.masks == b.masks


@pytest.mark.parametrize('change', [
    dict(word_bits=True), dict(word_bits=0), dict(word_bits=-1), dict(word_bits=4.),
    dict(state_words=['x', 'y']), dict(state_words=('x', 'x')),
    dict(state_words=('x', 2)), dict(state_words=()), dict(output_words=('x', 'z')),
    dict(output_words=['x', 'y']), dict(instructions=[]), dict(instructions=(object(),)),
])
def test_compiler_rejects_invalid_program_types_ranges_and_registers(
        change: dict[str, Any]) -> None:
    c = _compiler()
    with pytest.raises(ValueError):
        c.compile_relations(_program(4)._replace(**change))


@pytest.mark.parametrize('instruction', [
    ('MUL', 'x', ('x', 'y'), None, 0), ('COPY', 'z', ('x',), None, 0),
    ('COPY', 'x', ('z',), None, 0), ('COPY', 'x', ['x'], None, 0),
    ('COPY', 'x', (None,), None, 0), ('COPY', 'x', ('x', 'y'), None, 0),
    ('COPY', 'x', ('x',), 'ROL', 1), ('ROT', 'x', ('x',), 'LEFT', 1),
    ('ROT', 'x', ('x',), 'ROR', -1), ('ROT', 'x', ('x',), 'ROR', 4),
    ('ROT', 'x', ('x',), 'ROR', True), ('ROT', 'x', ('x',), 'ROR', 1.),
    ('XOR', 'x', (None, None), None, 0), ('ADD', 'x', ('x', None), None, 0),
    ('ADD', 'x', ('x',), None, 0), ('XOR', 'x', ('x', 'y'), None, 1),
])
def test_compiler_rejects_invalid_instruction_contract(instruction: tuple[Any, ...]) -> None:
    c = _compiler()
    with pytest.raises(ValueError):
        c.compile_relations(_program(4, c.WordInstruction(*instruction)))


def test_speck_is_only_five_instruction_data_and_identity_is_stdlib() -> None:
    c = _compiler()
    p = c.speck_program()
    assert p == c.PublicProgram(32, ('x', 'y'), ('x', 'y'), (
        c.WordInstruction('ROT', 'x', ('x',), 'ROR', 8),
        c.WordInstruction('ADD', 'x', ('x', 'y')),
        c.WordInstruction('XOR', 'x', ('x', None)),
        c.WordInstruction('ROT', 'y', ('y',), 'ROL', 3),
        c.WordInstruction('XOR', 'y', ('y', 'x'))))
    b, wrong = c.compile_relations(p), c.compile_relations(p, miswired=True)
    assert b.word_bits == 32 and b.state_words == 2 and len(b.targets) == 160
    assert c.OPCODES == ('COPY', 'ROT', 'XOR', 'ADD')
    identity = c.relation_identity(b)
    assert identity['opcode_order'] == ['COPY', 'ROT', 'XOR', 'ADD']
    assert identity['schema'] == b.schema and identity['missing_port'] == 64
    assert identity['carry_hint'] == 'none' and identity['coordinates'] == 'MSB0'
    assert len(identity['sha256']) == 64
    assert identity == c.relation_identity(c.compile_relations(p))
    assert identity['sha256'] != c.relation_identity(wrong)['sha256']
    tree = ast.parse(inspect.getsource(c))
    imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imports += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert set(imports) <= {'__future__', 'hashlib', 'json', 'typing'}
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    for function in functions:
        if function.name != 'speck_program':
            assert 'speck' not in ast.unparse(function).lower()
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in {'open', 'eval', 'exec', 'compile'} for n in ast.walk(tree))
    with pytest.raises(ValueError):
        c.compile_relations(p, miswired=1)


@pytest.fixture
def inert_model(monkeypatch: pytest.MonkeyPatch) -> Any:
    """No genuine WordResNet, NN leaf constructor, initialization or RNG draw."""
    m = importlib.import_module('cipher_lab.models.public_relations_resnet')

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('REAL_NN_OR_RNG_FORBIDDEN')

    class Raw(nn.Module):
        def __init__(self, *, block_words: int) -> None:
            super().__init__()
            assert block_words == 2
            self.stem = nn.Identity()
            self.residual = nn.Identity()
            self.head = nn.Identity()

    class Linear(nn.Module):
        def __init__(self, inputs: int, outputs: int, bias: bool = True) -> None:
            super().__init__()
            self.in_features, self.out_features = inputs, outputs
            self.weight = nn.Parameter(torch.zeros(outputs, inputs))
            self.bias = nn.Parameter(torch.zeros(outputs)) if bias else None

        def forward(self, value: Tensor) -> Tensor:
            raise AssertionError('Bind literal fake outputs, not a numeric linear')

    monkeypatch.setattr(m, 'WordResNet', Raw)
    monkeypatch.setattr(nn, 'Linear', Linear)
    monkeypatch.setattr(nn, 'ReLU', nn.Identity)
    for name in ('manual_seed', 'seed', 'rand', 'randn', 'randint', 'randperm'):
        monkeypatch.setattr(torch, name, deny)
    for name in ('uniform_', 'normal_', 'random_', 'bernoulli_'):
        monkeypatch.setattr(torch.Tensor, name, deny)
    return m


def test_inert_model_parameter_declarations_metadata_and_fixed_buffers(inert_model: Any) -> None:
    c, m = _compiler(), inert_model
    relations = c.compile_relations(c.speck_program())
    model = m.RelationResNet(relations)
    assert sum(p.numel() for p in model.parameters()) == 992
    assert [(layer.in_features, layer.out_features) for layer in model.messages
            if hasattr(layer, 'in_features')] == [(12, 16), (16, 16)]
    assert model.projection.in_features == 16 and model.projection.out_features == 32
    assert model.projection.bias is None and not bool(model.projection.weight.any())
    assert m.FIXED_RELATION_BUFFERS == frozenset({
        'relation_targets', 'relation_ports', 'relation_masks', 'relation_opcodes',
        'relation_counts'})
    assert set(dict(model.named_buffers())) == m.FIXED_RELATION_BUFFERS
    assert all(not b.requires_grad for b in model.buffers())
    assert model.relation_ports.shape == (160, 2) and model.relation_targets.shape == (160,)
    assert model.relation_masks.shape == (160, 2) and model.relation_opcodes.shape == (160, 4)
    assert model.relation_counts.tolist() == [3.] * 32 + [2.] * 32
    metadata = model.metadata()
    assert metadata['relations'] == c.relation_identity(relations)
    assert metadata['extra_parameters'] == 992
    assert metadata['input_shape'] == ['N', 1, 2, 64]
    assert metadata['feature_order'] == [
        'target_C0', 'target_C1', 'port0_C0', 'port0_C1', 'port1_C0', 'port1_C1',
        'mask0', 'mask1', 'COPY', 'ROT', 'XOR', 'ADD']


@pytest.mark.parametrize('change', [
    dict(schema='bad'), dict(word_bits=8), dict(state_words=4),
    dict(opcodes=(4,)), dict(opcodes=(True,)), dict(targets=(64,)), dict(targets=(-1,)),
    dict(ports=((64, 64),)), dict(ports=((0, 0),)), dict(ports=((0, 65),)),
    dict(ports=([0, 64],)), dict(masks=((0, 0),)), dict(masks=((True, 0),)),
    dict(masks=((1, 1),)), dict(targets=[0]), dict(opcodes=()), dict(miswired=1),
])
def test_inert_model_rejects_schema_geometry_and_malformed_records(
        inert_model: Any, change: dict[str, Any]) -> None:
    c = _compiler()
    relations = c.CompiledRelations(32, 2, (0,), (0,), ((0, 64),), ((1, 0),))
    with pytest.raises(ValueError):
        inert_model.RelationResNet(relations._replace(**change))


def test_inert_gather_twelve_features_and_missing_ports(inert_model: Any) -> None:
    c = _compiler()
    relations = c.compile_relations(_program(32, c.WordInstruction('XOR', 'y', ('x', None))))
    model = inert_model.RelationResNet(relations)
    words = torch.tensor([[[1.] * 32, [0.] * 32, [0.] * 32, [1.] * 32]])
    before = words.clone()
    z = model._relation_features(words)
    assert z.shape == (1, 32, 12)
    assert z.tolist() == [[[0., 1., 1., 0., 0., 0., 1., 0., 0., 0., 1., 0.]] * 32]
    assert torch.equal(words, before)


def test_inert_empty_relations_have_zero_hidden_and_no_fake_pair_samples(inert_model: Any) -> None:
    c = _compiler()
    model = inert_model.RelationResNet(c.compile_relations(_program(32)))
    assert model.relation_ports.shape == (0, 2)
    words = torch.zeros(2, 4, 32)
    assert model._relation_features(words).shape == (2, 0, 12)

    class Empty(nn.Module):
        def forward(self, features: Tensor) -> Tensor:
            assert features.shape == (2, 0, 12)
            return torch.zeros(2, 0, 16)

    model.messages = Empty()
    assert model._relation_hidden(words).shape == (2, 16, 32)
    assert not bool(model._relation_hidden(words).any())


def test_inert_gather_preserves_each_bit_pair_row_and_opcode(inert_model: Any) -> None:
    c = _compiler()
    relations = c.CompiledRelations(32, 2, (0, 1, 2, 3), (0, 1, 32, 63),
                                   ((63, 64), (32, 64), (1, 33), (2, 34)),
                                   ((1, 0), (1, 0), (1, 1), (1, 1)))
    model = inert_model.RelationResNet(relations)
    words = torch.tensor([[[float(offset + bit) for bit in range(32)]
                           for offset in (0, 32, 100, 132)],
                          [[float(offset + bit) for bit in range(32)]
                           for offset in (1000, 1032, 1100, 1132)]])
    assert model._relation_features(words).tolist() == [
        [[0., 100., 63., 163., 0., 0., 1., 0., 1., 0., 0., 0.],
         [1., 101., 32., 132., 0., 0., 1., 0., 0., 1., 0., 0.],
         [32., 132., 1., 101., 33., 133., 1., 1., 0., 0., 1., 0.],
         [63., 163., 2., 102., 34., 134., 1., 1., 0., 0., 0., 1.]],
        [[1000., 1100., 1063., 1163., 0., 0., 1., 0., 1., 0., 0., 0.],
         [1001., 1101., 1032., 1132., 0., 0., 1., 0., 0., 1., 0., 0.],
         [1032., 1132., 1001., 1101., 1033., 1133., 1., 1., 0., 0., 1., 0.],
         [1063., 1163., 1002., 1102., 1034., 1134., 1., 1., 0., 0., 0., 1.]],
    ]


def test_inert_target_mean_precedes_word_mean_and_uncovered_bits_zero(inert_model: Any) -> None:
    c = _compiler()
    relations = c.compile_relations(_program(32, c.WordInstruction('COPY', 'x', ('x',)),
                                            c.WordInstruction('COPY', 'x', ('x',)),
                                            c.WordInstruction('COPY', 'y', ('y',))))
    model = inert_model.RelationResNet(relations)

    class Literal(nn.Module):
        def forward(self, value: Tensor) -> Tensor:
            assert value.shape == (1, 96, 12)
            return torch.tensor([[[2.] * 16] * 32 + [[6.] * 16] * 32 + [[10.] * 16] * 32])

    model.messages = Literal()
    hidden = model._relation_hidden(torch.zeros(1, 4, 32))
    assert hidden.shape == (1, 16, 32) and hidden.tolist() == [[[7.] * 32] * 16]
    missing = inert_model.RelationResNet(c.compile_relations(_program(
        32, c.WordInstruction('COPY', 'x', ('x',)))))

    class OneWord(nn.Module):
        def forward(self, value: Tensor) -> Tensor:
            return torch.tensor([[[6.] * 16] * 32])

    missing.messages = OneWord()
    assert missing._relation_hidden(torch.zeros(1, 4, 32)).tolist() == [[[3.] * 32] * 16]


def test_inert_sparse_target_aggregation_keeps_position_and_feature_axes(inert_model: Any) -> None:
    c = _compiler()
    relations = c.CompiledRelations(32, 2, (0,) * 4, (0, 0, 32, 63),
                                   ((0, 64),) * 4, ((1, 0),) * 4)
    model = inert_model.RelationResNet(relations)

    class Literal(nn.Module):
        def forward(self, value: Tensor) -> Tensor:
            return torch.tensor([[[float(base + channel) for channel in range(16)]
                                  for base in (2, 6, 10, 20)]])

    model.messages = Literal()
    assert model._relation_hidden(torch.zeros(1, 4, 32)).tolist() == [
        [[7. + channel] + [0.] * 30 + [10. + channel / 2] for channel in range(16)]]


def test_inert_forward_injects_after_stem_and_reuses_original_residual_head(
        inert_model: Any) -> None:
    c = _compiler()
    model = inert_model.RelationResNet(c.compile_relations(c.speck_program()))
    events: list[str] = []
    bits = torch.zeros(2, 1, 2, 64)
    stem = torch.tensor([[[2.] * 32] * 32] * 2)
    branch = torch.tensor([[[3.] * 32] * 32] * 2)
    residual = torch.tensor([[[float(channel)] * 32 for channel in range(32)]] * 2)
    logits = torch.tensor([[-7.], [3.]])

    class Fake(nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, value: Tensor) -> Tensor:
            events.append(self.name)
            if self.name == 'stem':
                assert value.shape == (2, 4, 32)
                return stem
            if self.name == 'messages':
                assert value.shape == (2, 160, 12)
                return torch.zeros(2, 160, 16)
            if self.name == 'projection':
                assert value.shape == (2, 32, 16)
                return branch.transpose(1, 2)
            if self.name == 'residual':
                assert torch.equal(value, stem + branch)
                return residual
            assert self.name == 'head'
            assert value.tolist() == [list(range(32)) * 32] * 2
            return logits

    for name in ('stem', 'residual', 'head'):
        setattr(model.backbone, name, Fake(name))
    model.messages, model.projection = Fake('messages'), Fake('projection')
    assert model(bits) is logits
    assert sorted(events) == sorted(['stem', 'messages', 'projection', 'residual', 'head'])
    assert events.index('stem') < events.index('residual') < events.index('head')
    assert events.index('projection') < events.index('residual')


@pytest.mark.parametrize('shape,dtype', [
    ((0, 1, 2, 64), torch.float32), ((2, 2, 1, 64), torch.float32),
    ((2, 1, 2, 63), torch.float32), ((2, 1, 2, 128), torch.float32),
    ((2, 1, 2, 64), torch.float64), ((2, 1, 2, 64), torch.uint8),
])
def test_inert_forward_rejects_input_geometry_before_nn(
        inert_model: Any, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    c = _compiler()
    model = inert_model.RelationResNet(c.compile_relations(c.speck_program()))
    with pytest.raises(ValueError, match='expected dense FP32'):
        model(torch.zeros(shape, dtype=dtype))


def test_model_source_has_one_composed_backbone_and_no_cipher_or_training_dependency() -> None:
    m = importlib.import_module('cipher_lab.models.public_relations_resnet')
    source = inspect.getsource(m)
    tree = ast.parse(source)
    assert sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == 'WordResNet' for n in ast.walk(tree)) == 1
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr in {'Conv1d', 'BatchNorm1d'} for n in ast.walk(tree))
    assert 'cipher_lab.ciphers' not in source and 'training' not in source
    assert 'speck_program' not in source and 'open(' not in source
    signature = inspect.signature(m.RelationResNet)
    assert list(signature.parameters) == ['relations']


def test_gate_permission_denial_bypasses_decoder_normalization_and_tamper_expectation() -> None:
    source = Path(__file__).with_name('test_public_relations_gate.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    gate = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'test_public_relations_numeric_gate')
    deny = next(n for n in gate.body if isinstance(n, ast.FunctionDef) and n.name == 'deny')
    # Execute only the sentinel declaration and deny function, never import/run the gate.
    declarations: list[ast.stmt] = [n for n in tree.body if isinstance(n, ast.ClassDef)
                                    and n.name == '_PermissionDenied']
    namespace: dict[str, Any] = {'Any': Any}
    exec(compile(ast.Module(body=[*declarations, deny], type_ignores=[]),
                 '<extracted-gate-denial>', 'exec'), namespace)
    events: list[str] = []

    def fake_decode(read: Any) -> None:
        # Reproduce the confirmed old decoder's except Exception normalization,
        # using only manual control flow: no decoder, archive, tensor or file I/O.
        try:
            events.append('read')
            read()
            events.append('fixed_compare')
            raise ValueError('fixed buffer differs')
        except Exception:
            events.append('normalized')
            raise ValueError('CHECKPOINT_INVALID') from None

    with pytest.raises(BaseException) as refusal:
        with pytest.raises(ValueError, match='^CHECKPOINT_INVALID$'):
            fake_decode(namespace['deny'])
        events.append('continued_after_tamper')
    assert type(refusal.value) is namespace['_PermissionDenied']
    assert not isinstance(refusal.value, Exception)
    assert str(refusal.value) == 'PUBLIC_RELATIONS_GATE_PERMISSION_DENIED'
    assert events == ['read']  # Neither normalization nor fixed comparison/continuation.

    # A genuine fake fixed-buffer mismatch still independently reaches comparison
    # and is accepted by the existing expected ValueError, without permission denial.
    events.clear()
    with pytest.raises(ValueError, match='^CHECKPOINT_INVALID$'):
        fake_decode(lambda: None)
    assert events == ['read', 'fixed_compare', 'normalized']


def test_gate_definition_is_single_science_node_with_explicit_closed_budget() -> None:
    source = Path(__file__).with_name('test_public_relations_gate.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    tests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_')]
    assert [n.name for n in tests] == ['test_public_relations_numeric_gate']
    assert [ast.unparse(n) for n in tests[0].decorator_list] == ['pytest.mark.science']
    assert not any(isinstance(n, ast.Call) for n in tree.body)
    assert 'dict(models=3, adams=3, calls=11, rows=22, backwards=3, updates=3)' in source
    assert 'load_state_dict(saved, strict=True)' in source
    assert "phase = 'sealed'" in source and "import torch._dynamo" in source
    assert source.index('import torch._dynamo') < source.index("phase = 'sealed'")
    assert 'FIXED_RELATION_BUFFERS' in source and 'running_var' in source
    assert 'sys.setprofile' not in source and 'allowed_types' not in source
    assert 'backbone_constructions == 3' in source
    assert 'root.register_forward_pre_hook(root_pre)' in source
    assert 'root.register_forward_hook(root_post)' in source
    assert "before['projection.weight']" in source
    assert "p.grad.eq(0).all()" in source
    root_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Name) and n.func.id == 'root']
    assert len(root_calls) == 4  # Initial A/B loop, then per-root TRAIN/DEV/TEST.
    constructor_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Name)
                         and n.func.id in {'WordResNet', 'RelationResNet'}]
    assert len(constructor_calls) == 2  # One raw and one wrapped arm in the 3-arm loop.
