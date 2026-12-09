"""Literal compiler cases, inert tensor fixtures and static gate checks."""
from __future__ import annotations

import ast
import importlib.util
import io
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor, nn

PRESENT_TRUTH = ('1001101101110000', '1110000101101100',
                 '0011001011100101', '0101100110100110')
SKINNY_TRUTH = ('1010010101010101', '1100000000111111',
                '0100011110000111', '0010100110110011')
ZERO = (0,) * 16


def _load(module: str) -> Any:
    # Report absent implementation as an assertion failure, not a collection error.
    assert importlib.util.find_spec(module) is not None, f'{module} is missing'
    return importlib.import_module(module)


def _compiler() -> Any:
    return _load('cipher_lab.representations.public_relations_v2')


def _program(*stages: tuple[Any, ...]) -> Any:
    return _compiler().PublicProgramV2(block_bits=64, stages=stages)


def _truth(bits: str) -> tuple[int, ...]:
    return tuple(map(int, bits))


def test_sbox_truth_is_bound_to_output_before_sorting_targets() -> None:
    c = _compiler()
    box = c.TypedInstruction('SBOX4', (9, 2, 7, 4), ((6, 0, 5, 1),) * 4,
                             sbox=(12, 5, 6, 11, 9, 0, 10, 13, 3, 14, 15, 8, 4, 7, 1, 2))
    gathered = c.TypedInstruction('COPY', (0,), ((9,),))
    records = c.compile_relations(_program((box,), (gathered,))).records
    assert records[:4] == tuple((4, t, (6, 0, 5, 1), (1, 1, 1, 1), _truth(truth))
                               for t, truth in ((2, PRESENT_TRUTH[1]), (4, PRESENT_TRUTH[3]),
                                                (7, PRESENT_TRUTH[2]), (9, PRESENT_TRUTH[0])))
    assert records[4] == (0, 0, (9, 64, 64, 64), (1, 0, 0, 0), ZERO)


@pytest.mark.parametrize('payload', (ZERO, (1,) + ZERO[1:]))
def test_direct_compiled_sbox_rejects_unbalanced_payload(payload: tuple[int, ...]) -> None:
    c = _compiler()
    row = (4, 0, (0, 1, 2, 3), (1, 1, 1, 1), payload)
    compiled = c.CompiledRelationsV2(64, c.OPCODES, (row,), c.SCHEMA, False, 'a' * 64)
    with pytest.raises(ValueError, match='payload'):
        c.validate_relations(compiled)


def test_rotation_copy_and_add_xor_anchor_resets() -> None:
    c = _compiler()
    i = c.TypedInstruction
    program = _program((i('ROT', (4, 5, 6, 7), direction='ROR', distance=1),),
                       (i('COPY', (0, 1, 2, 3), ((4,), (5,), (6,), (7,))),),
                       (i('ROT', (0, 1, 2, 3), direction='ROL', distance=2),),
                       (i('ADD', (4, 5, 6, 7), ((0, 4), (1, 5), (2, 6), (3, 7))),),
                       (i('XOR', (0,), ((4, 1),), xor_kind=('state',)),),
                       (i('COPY', (8,), ((0,),)),))
    rows = c.compile_relations(program).records
    assert [(op, t, ports) for op, t, ports, _, _ in rows] == [
        (1, 4, (7, 64, 64, 64)), (1, 5, (4, 64, 64, 64)),
        (1, 6, (5, 64, 64, 64)), (1, 7, (6, 64, 64, 64)),
        (0, 0, (7, 64, 64, 64)), (0, 1, (4, 64, 64, 64)),
        (0, 2, (5, 64, 64, 64)), (0, 3, (6, 64, 64, 64)),
        (1, 0, (5, 64, 64, 64)), (1, 1, (6, 64, 64, 64)),
        (1, 2, (7, 64, 64, 64)), (1, 3, (4, 64, 64, 64)),
        (3, 4, (5, 7, 64, 64)), (3, 5, (6, 4, 64, 64)),
        (3, 6, (7, 5, 64, 64)), (3, 7, (4, 6, 64, 64)),
        (2, 0, (4, 6, 64, 64)), (0, 8, (0, 64, 64, 64)),
    ]


def test_parallel_stage_exchange_reads_one_snapshot_and_preserves_unwritten_view() -> None:
    c = _compiler()
    i = c.TypedInstruction
    program = _program((i('COPY', (2,), ((3,),)),),
                       (i('COPY', (1,), ((0,),)), i('COPY', (0,), ((1,),))),
                       (i('XOR', (9,), ((0, 1, 2),), xor_kind=('state',)),))
    rows = c.compile_relations(program).records
    assert tuple((t, p) for _, t, p, _, _ in rows) == (
        (2, (3, 64, 64, 64)), (0, (1, 64, 64, 64)),
        (1, (0, 64, 64, 64)), (9, (1, 0, 3, 64)))


def test_opaque_and_public_zero_differ_in_program_identity_only() -> None:
    c = _compiler()
    results = [c.compile_relations(_program((c.TypedInstruction(
        'XOR', (34,), ((34,),), xor_kind=(kind,)),)))
        for kind in ('opaque', 'public0', 'public1')]
    a, b, d = map(c.relation_identity, results)
    assert a['program_sha256'] != b['program_sha256']
    assert a['records_sha256'] == b['records_sha256']
    assert results[0].records == results[1].records == (
        (2, 34, (34, 64, 64, 64), (1, 0, 0, 0), ZERO),)
    assert results[2].records[0][-1] == (1,) + (0,) * 15
    assert d['records_sha256'] != a['records_sha256']


@pytest.mark.parametrize(('builder', 'sizes'), [
    ('speck_program', (32, 32, 32, 32, 32)), ('present_program', (64, 64, 64)),
    ('skinny_program', (64, 33, 64, 64)),
])
def test_public_program_sizes_immutable_records_and_miswiring(builder: str,
                                                               sizes: tuple[int, ...]) -> None:
    c = _compiler()
    program = getattr(c, builder)()
    assert tuple(sum(len(item.targets) for item in stage) for stage in program.stages) == sizes
    base = c.compile_relations(program)
    wrong = c.compile_relations(program, miswired=True)
    assert base.opcode_order == ('COPY', 'ROT', 'XOR', 'ADD', 'SBOX4', 'PERM')
    assert len(base.records) == len(wrong.records) == sum(sizes)
    assert all(isinstance(item, tuple) for item in (program, program.stages[0][0], base))
    hash(program)
    hash(base)
    assert Counter(r[1] for r in base.records) == Counter(r[1] for r in wrong.records)
    for (op, t, p, m, z), (other_op, other_t, other_p, other_m, other_z) in zip(
            base.records, wrong.records, strict=True):
        assert (op, t, m, z) == (other_op, other_t, other_m, other_z)
        assert other_p == tuple((63 - v) if mask else 64 for v, mask in zip(p, m, strict=True))
    a, b = map(c.relation_identity, (base, wrong))
    assert a['program_sha256'] == b['program_sha256'] and a['records_sha256'] != b['records_sha256']
    assert a == c.relation_identity(c.compile_relations(getattr(c, builder)()))
    assert a['miswired'] is False and b['miswired'] is True


def test_public_speck_has_the_five_literal_stage_starts() -> None:
    c = _compiler()
    rows = c.compile_relations(c.speck_program()).records
    assert [(rows[i][0], rows[i][1], rows[i][2]) for i in (0, 32, 64, 96, 128)] == [
        (1, 0, (24, 64, 64, 64)), (3, 0, (24, 32, 64, 64)),
        (2, 0, (0, 64, 64, 64)), (1, 32, (35, 64, 64, 64)), (2, 32, (35, 0, 64, 64)),
    ]
    assert c.speck_program().stages[2][0].xor_kind == ('opaque',) * 32


def test_public_present_perm_and_both_public_sbox_truth_tables() -> None:
    c = _compiler()
    present = c.compile_relations(c.present_program()).records
    skinny = c.compile_relations(c.skinny_program()).records
    assert present[129] == (5, 1, (4, 64, 64, 64), (1, 0, 0, 0), ZERO)
    assert present[191] == (5, 63, (63, 64, 64, 64), (1, 0, 0, 0), ZERO)
    for rows, table in ((present[64:68], PRESENT_TRUTH), (skinny[:4], SKINNY_TRUTH)):
        assert rows == tuple((4, n, (0, 1, 2, 3), (1, 1, 1, 1), _truth(truth))
                             for n, truth in enumerate(table))


def test_public_skinny_constant_and_parallel_mixcolumns_views() -> None:
    c = _compiler()
    rows = c.compile_relations(c.skinny_program()).records
    assert rows[96] == (2, 34, (34, 64, 64, 64), (1, 0, 0, 0), (1,) + (0,) * 15)
    assert rows[161::16] == (
        (2, 0, (0, 40, 52, 64), (1, 1, 1, 0), ZERO),
        (0, 16, (0, 64, 64, 64), (1, 0, 0, 0), ZERO),
        (2, 32, (28, 40, 64, 64), (1, 1, 0, 0), ZERO),
        (2, 48, (0, 40, 64, 64), (1, 1, 0, 0), ZERO),
    )


@pytest.mark.parametrize('change', [
    {'block_bits': True}, {'block_bits': 64.}, {'block_bits': 63}, {'stages': []},
    {'stages': ([],)}, {'stages': ((),)}, {'stages': ((object(),),)},
])
def test_invalid_program(change: dict[str, Any]) -> None:
    c = _compiler()
    with pytest.raises(ValueError):
        c.compile_relations(_program()._replace(**change))


@pytest.mark.parametrize(('opcode', 'targets', 'sources', 'fields'), [
    ('BAD', (0,), ((0,),), {}), ('COPY', [0], ((0,),), {}), ('COPY', (), (), {}),
    ('COPY', (True,), ((0,),), {}), ('COPY', (64,), ((0,),), {}),
    ('COPY', (0, 0), ((1,), (2,)), {}), ('COPY', (0,), [(0,)], {}),
    ('COPY', (0,), ([0],), {}), ('COPY', (0,), ((False,),), {}),
    ('COPY', (0,), ((64,),), {}), ('COPY', (0,), ((1, 2),), {}),
    ('COPY', (0,), ((1,),), {'direction': 'ROR'}), ('COPY', (0,), ((1,),), {'distance': 0}),
    ('COPY', (0,), ((1,),), {'sbox': []}), ('COPY', (0,), ((1,),), {'xor_kind': []}),
    ('PERM', (0,), ((0,),), {}), ('PERM', tuple(range(64)), ((1,),) * 64, {}),
    ('ROT', (0, 1), ((1,), (0,)), {'direction': 'ROR', 'distance': 1}),
    ('ROT', (0, 2), (), {'direction': 'ROL', 'distance': 1}),
    ('ROT', (1, 0), (), {'direction': 'ROL', 'distance': 1}),
    ('ROT', (0, 1), (), {'direction': 'LEFT', 'distance': 1}),
    ('ROT', (0, 1), (), {'direction': 'ROR', 'distance': 2}),
    ('ROT', (0, 1), (), {'direction': 'ROR', 'distance': -1}),
    ('ROT', (0, 1), (), {'direction': 'ROR', 'distance': False}),
    ('XOR', (0,), ((0,),), {'xor_kind': ('state',)}),
    ('XOR', (0,), ((0, 0),), {'xor_kind': ('state',)}),
    ('XOR', (0,), ((1, 2),), {'xor_kind': ('opaque',)}),
    ('XOR', (0,), ((1,),), {'xor_kind': ('secret',)}),
    ('XOR', (0,), ((1,),), {'xor_kind': ['public1']}),
    ('ADD', (0, 1), ((0, 2), (1, 4)), {}), ('ADD', (0, 2), ((0, 2), (1, 3)), {}),
    ('ADD', (0,), ((0,),), {}), ('SBOX4', (0, 1, 2), ((0, 1, 2, 3),) * 3, {}),
    ('SBOX4', (0, 1, 2, 3), ((0, 1, 2, 3),) * 4, {'sbox': (0,) * 16}),
    ('SBOX4', (0, 1, 2, 3), ((0, 1, 2, 3),) * 4, {'sbox': (False, *range(1, 16))}),
    ('SBOX4', (0, 1, 2, 3), ((0, 1, 2, 3),) * 3 + ((3, 2, 1, 0),),
     {'sbox': tuple(range(16))}),
])
def test_invalid_instruction(opcode: str, targets: Any, sources: Any,
                             fields: dict[str, Any]) -> None:
    c = _compiler()
    with pytest.raises(ValueError):
        c.compile_relations(_program((c.TypedInstruction(opcode, targets, sources, **fields),)))


def test_invalid_parallel_duplicate_and_miswired_types() -> None:
    c = _compiler()
    same_target = c.TypedInstruction('COPY', (0,), ((1,),))
    with pytest.raises(ValueError):
        c.compile_relations(_program((same_target, same_target)))
    with pytest.raises(ValueError):
        c.compile_relations(_program((same_target,)), miswired=1)


def test_compiler_imports_stdlib_and_uses_no_cipher_names_in_core() -> None:
    c = _compiler()
    tree = ast.parse(Path(c.__file__).read_text(encoding='utf-8'))
    imports = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imports.update(a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names)
    assert imports <= {'__future__', 'hashlib', 'json', 'typing'}
    core = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name not in {'speck_program', 'present_program', 'skinny_program'}]
    for node in core:
        assert not any(name in ast.unparse(node).lower() for name in ('speck', 'skinny', 'present'))
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in {'open', 'eval', 'exec', 'compile'} for n in ast.walk(tree))


def _fake_backbones(monkeypatch: pytest.MonkeyPatch) -> Any:
    old = _load('cipher_lab.models.public_relations_resnet')
    new = _load('cipher_lab.models.public_relations_resnet_v2')
    declarations: list[object] = []

    class StubBackbone(nn.Module):
        def __init__(self, *, block_words: int) -> None:
            super().__init__()
            declarations.append(('backbone', block_words))
            self.stem = nn.Identity()
            self.residual = nn.Identity()
            self.head = nn.Identity()
            self.register_buffer('stub_bn', torch.zeros(1))

    class StubLinear(nn.Module):
        def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
            super().__init__()
            declarations.append(('linear', in_features, out_features, bias))
            self.weight = nn.Parameter(torch.ones(out_features, in_features))
            self.bias = nn.Parameter(torch.ones(out_features)) if bias else None

    class StubReLU(nn.Identity):
        def __init__(self) -> None:
            super().__init__()
            declarations.append('relu')

    def zero(weight: Tensor) -> Tensor:
        declarations.append('zero_projection')
        with torch.no_grad():
            return weight.zero_()

    monkeypatch.setattr(old, 'WordResNet', StubBackbone)
    monkeypatch.setattr(new, 'WordResNet', StubBackbone)
    monkeypatch.setattr(nn, 'Linear', StubLinear)
    monkeypatch.setattr(nn, 'ReLU', StubReLU)
    monkeypatch.setattr(nn.init, 'zeros_', zero)
    return old, new, declarations


def _model_fixture() -> Any:
    c = _compiler()
    i = c.TypedInstruction
    return c.compile_relations(_program((i('SBOX4', (9, 2, 7, 4), ((6, 0, 5, 1),) * 4,
                                           sbox=tuple(range(16))),),
                                        (i('XOR', (34,), ((9,),), xor_kind=('public1',)),)))


def test_v2_constructor_parameter_declarations_buffers_and_metadata(
        monkeypatch: pytest.MonkeyPatch) -> None:
    _, m, declarations = _fake_backbones(monkeypatch)
    relations = _model_fixture()
    model = m.RelationResNetV2(relations)
    assert declarations == [('backbone', 2), ('linear', 36, 16, True), 'relu',
                            ('linear', 16, 16, True), 'relu', ('linear', 16, 32, False),
                            'zero_projection']
    message_params = [sum(p.numel() for p in layer.parameters()) for layer in model.messages]
    assert message_params == [592, 0, 272, 0]
    assert model.projection.weight.numel() == 512 and not bool(model.projection.weight.any())
    fixed = {'relation_targets', 'relation_ports', 'relation_masks', 'relation_opcodes',
             'relation_payloads', 'relation_counts'}
    assert m.FIXED_RELATION_BUFFERS == fixed
    assert set(dict(model.named_buffers())) == fixed | {'backbone.stub_bn'}
    assert not any(buf.requires_grad for buf in model.buffers())
    assert model.relation_payloads.shape == (5, 16)
    assert model.relation_targets.tolist() == [2, 4, 7, 9, 34]
    assert model.relation_counts.tolist() == [float(x in (2, 4, 7, 9, 34)) for x in range(64)]
    metadata = model.metadata()
    assert metadata == dict(schema='public-relations-resnet-v2', input_shape=['N', 1, 2, 64],
                            output_shape=['N', 1], feature_order=list(m.FEATURE_ORDER),
                            relations=_compiler().relation_identity(relations),
                            extra_parameters=1376, parameters=86401, backbone_parameters=85025,
                            fixed_buffers=sorted(fixed),
                            aggregation='target_mean_then_two_half_mean', injection='after_stem')
    assert metadata['feature_order'] == [
        'target_C0', 'target_C1', 'port0_C0', 'port0_C1', 'port1_C0', 'port1_C1',
        'port2_C0', 'port2_C1', 'port3_C0', 'port3_C1', 'mask0', 'mask1', 'mask2', 'mask3',
        'COPY', 'ROT', 'XOR', 'ADD', 'SBOX4', 'PERM', *(f'op_payload{i}' for i in range(16)),
    ]


def test_v2_sparse_literal_gather_all_36_features(monkeypatch: pytest.MonkeyPatch) -> None:
    _, m, _ = _fake_backbones(monkeypatch)
    model = m.RelationResNetV2(_model_fixture())
    pair = torch.tensor([[[float(offset + bit) for bit in range(32)]
                          for offset in (0, 32, 100, 132)]])
    before = pair.clone()
    result = model._relation_features(pair)
    assert result.shape == (1, 5, 36)
    assert result[0, 0].tolist() == ([2, 102, 6, 106, 0, 100, 5, 105, 1, 101,
                                     1, 1, 1, 1, 0, 0, 0, 0, 1, 0] + [0, 0, 0, 0, 1, 1, 1, 1] * 2)
    assert result[0, 4].tolist() == ([34, 134, 9, 109, 0, 0, 0, 0, 0, 0,
                                     1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1] + [0] * 15)
    assert torch.equal(pair, before)


@pytest.mark.parametrize('record', [
    (0, 0, (0, 64, 64, 64), (1, 0, 0, 0)),
    (0, 0, (0, 64, 64, 64), (1, 0, 0, 0), ()),
    (0, 0, (0, 64, 64, 64), (True, 0, 0, 0), ZERO),
    (0, 0, (0, 64, 64, 64), (1, 0, 0, 0), (True,) + (0,) * 15),
    (0, 0, (0, 64, 64, 64), (1, 0, 0, 0), (1,) + (0,) * 15),
    (2, 0, (0, 64, 1, 64), (1, 0, 1, 0), ZERO),
    (2, 0, (0, 1, 64, 0), (1, 1, 0, 0), ZERO),
    (4, 1, (1, 2, 3, 64), (1, 1, 1, 0), ZERO),
])
def test_bad_compiled_record_is_rejected_before_any_layers(monkeypatch: pytest.MonkeyPatch,
                                                          record: tuple[Any, ...]) -> None:
    _, m, declarations = _fake_backbones(monkeypatch)
    with pytest.raises(ValueError):
        m.RelationResNetV2(_model_fixture()._replace(records=(record,)))
    assert declarations == []


@pytest.mark.parametrize('version', [1, 2])
def test_relation_forward_order_sparse_means_and_position_major_flatten(
        monkeypatch: pytest.MonkeyPatch, version: int) -> None:
    v1, v2, _ = _fake_backbones(monkeypatch)
    if version == 1:
        c = _load('cipher_lab.representations.public_relations')
        model = v1.RelationResNet(c.CompiledRelations(32, 2, (0,) * 4, (0, 0, 32, 63),
                                                    ((0, 64),) * 4, ((1, 0),) * 4))
        expected_fixed = {'relation_targets', 'relation_ports', 'relation_masks',
                          'relation_opcodes', 'relation_counts'}
        assert model.metadata()['schema'] == 'public-relations-resnet-v1'
    else:
        c = _compiler()
        i = c.TypedInstruction
        a = i('COPY', (0,), ((0,),))
        b = i('COPY', (32, 63), ((32,), (63,)))
        model = v2.RelationResNetV2(c.compile_relations(_program((a,), (a, b))))
        expected_fixed = set(v2.FIXED_RELATION_BUFFERS)
    assert set(model.state_dict()) == expected_fixed | {
        'backbone.stub_bn', 'messages.0.weight', 'messages.0.bias', 'messages.2.weight',
        'messages.2.bias', 'projection.weight',
    }
    events: list[str] = []
    bits = torch.tensor([[[list(range(64)), list(range(100, 164))]]], dtype=torch.float32)
    logits = torch.tensor([[13.]])
    stem = torch.ones(1, 32, 32) * 2
    branch = torch.ones(1, 32, 32) * 3
    residual = torch.tensor([[[32. * p + k for p in range(32)] for k in range(32)]])

    class Stage(nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, value: Tensor) -> Tensor:
            events.append(self.name)
            if self.name == 'stem':
                assert value[0, :, 0].tolist() == [0., 32., 100., 132.]
                return stem
            if self.name == 'messages':
                assert value.shape == (1, 4, 12 if version == 1 else 36)
                assert value[0, :, :2].tolist() == [[0, 100], [0, 100], [32, 132], [63, 163]]
                return torch.tensor([[[float(base + k) for k in range(16)]
                                      for base in (2, 6, 10, 20)]])
            if self.name == 'projection':
                assert value.shape == (1, 32, 16)
                assert value.tolist() == [[[7. + k for k in range(16)]] + [[0.] * 16] * 30
                                          + [[10. + k / 2. for k in range(16)]]]
                return branch
            if self.name == 'residual':
                assert torch.equal(value, stem + branch)
                return residual
            assert self.name == 'head'
            assert value.tolist() == [list(range(1024))]
            return logits

    model.backbone.stem, model.backbone.residual, model.backbone.head = (
        Stage('stem'), Stage('residual'), Stage('head'))
    model.messages, model.projection = Stage('messages'), Stage('projection')
    assert model(bits) is logits
    assert events == ['stem', 'messages', 'projection', 'residual', 'head']


def _gate_ast() -> ast.Module:
    path = Path(__file__).with_name('test_public_relations_v2_gate.py')
    assert path.is_file(), 'typed v2 gate definition is missing'
    return ast.parse(path.read_text(encoding='utf-8'))


def test_gate_has_one_inert_science_node_and_reuses_live_training_and_codec() -> None:
    tree = _gate_ast()
    gates = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_')]
    assert [n.name for n in gates] == ['test_public_relations_v2_numeric_gate']
    assert list(map(ast.unparse, gates[0].decorator_list)) == ['pytest.mark.science']
    inert_nodes = (ast.Import, ast.ImportFrom, ast.Assign, ast.ClassDef, ast.FunctionDef)
    assert all(isinstance(n, inert_nodes)
               or isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) for n in tree.body)
    calls = Counter(ast.unparse(n.func) for n in ast.walk(gates[0]) if isinstance(n, ast.Call))
    for fn in ('make_optimizer', 'train_step', 'decode_state', 'root.load_state_dict'):
        assert calls[fn] == (2 if fn == 'decode_state' else 1)
    assert calls['root'] == 3  # Initial/DEV/TEST and TRAIN only inside train_step.
    assert 'import torch._dynamo' in ast.unparse(gates[0])
    assert 'timeout --kill-after=0.5s 89s' in (ast.get_docstring(tree) or '')
    budget = next(n for n in tree.body if isinstance(n, ast.Assign)
                  and [ast.unparse(t) for t in n.targets] == ['_CAPS'])
    assert ast.literal_eval(budget.value) == (7, 7, 25, 50, 7, 7)


def _gate_declarations(tree: ast.Module) -> list[ast.stmt]:
    return [n for n in tree.body if (
        isinstance(n, ast.ClassDef) and n.name == '_PermissionDenied'
        or isinstance(n, ast.FunctionDef) and n.name == '_deny')]


def _gate_body(tree: ast.Module) -> list[ast.stmt]:
    return next(n.body for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'test_public_relations_v2_numeric_gate')


def _isolated_seal_fragment(tree: ast.Module, statements: list[ast.stmt],
                            **bindings: object) -> dict[str, Any]:
    namespace = {'Any': Any, **bindings}
    exec(compile(ast.Module(body=[*_gate_declarations(tree), *statements], type_ignores=[]),
                 '<extracted gate seal>', 'exec'), namespace)
    return namespace


@pytest.mark.parametrize(('event', 'args'), [
    ('open', ('fixture/public.json', 'r', 0)),
    ('open', (b'fixture/note.txt', 'r', 0)),
    ('open', ('fixture/private/.credential', 'r', 0)),
    ('open', (3, 'rb', 0)),
    ('open', ('fixture/technical_package/__init__.py', 'r', 0)),
    ('open', ('fixture/data.npz', 'rb', 0)),
    ('mmap.__new__', (3, 16, 1, 0)),
    ('os.listdir', ('fixture/private',)),
    ('os.scandir', (3,)),
    ('import', ('cipher_lab.ciphers.example',)),
    ('socket.connect', ()),
])
def test_sealed_gate_rejects_audited_file_cipher_and_socket_events(
        event: str, args: tuple[object, ...]) -> None:
    tree = _gate_ast()
    audit = next(n for n in _gate_body(tree)
                 if isinstance(n, ast.FunctionDef) and n.name == 'audit')
    namespace = _isolated_seal_fragment(tree, [audit], active=True)
    with pytest.raises(namespace['_PermissionDenied']):
        namespace['audit'](event, args)
    namespace['active'] = False
    namespace['audit'](event, args)


@pytest.mark.parametrize(('owner', 'method'), [
    ('cuda', 'device_count'), ('cuda', 'current_device'), ('cuda', 'get_device_properties'),
    ('cuda', 'is_available'), ('cuda', 'init'), ('cuda', '_lazy_init'),
    ('cuda', 'synchronize'), ('cuda', '_raw_device_count_nvml'),
    ('accelerator', 'device_count'), ('accelerator', 'is_available'),
    ('_C', '_cuda_getDeviceCount'), ('_C', '_cuda_init'),
    ('os', 'read'), ('os', 'pread'), ('os', 'readv'), ('os', 'preadv'),
])
def test_seal_installs_denial_on_inert_gpu_probe_and_fd_api(
        monkeypatch: pytest.MonkeyPatch, owner: str, method: str) -> None:
    tree = _gate_ast()
    with_seal = next(n for n in ast.walk(tree) if isinstance(n, ast.With)
                     and any(isinstance(item.optional_vars, ast.Name)
                             and item.optional_vars.id == 'seal' for item in n.items))
    assignment, patch_loop = with_seal.body[:2]
    assert isinstance(assignment, ast.Assign) and isinstance(patch_loop, ast.For)
    calls: list[str] = []

    def inert_original() -> None:
        calls.append(method)

    names = {name: SimpleNamespace() for name in ('cuda', 'accelerator', '_C', 'os')}
    setattr(names[owner], method, inert_original)
    fake_torch = SimpleNamespace(**{k: v for k, v in names.items() if k != 'os'})
    namespace = _isolated_seal_fragment(tree, [assignment, patch_loop], seal=monkeypatch,
                                        torch=fake_torch, os=names['os'], random=SimpleNamespace(),
                                        secrets=SimpleNamespace())
    with pytest.raises(namespace['_PermissionDenied']):
        getattr(names[owner], method)()
    assert calls == []


@pytest.mark.parametrize('saving', [False, True])
def test_checkpoint_remains_memory_only_and_phase_bound(saving: bool) -> None:
    tree = _gate_ast()
    wrapper = next(n for n in _gate_body(tree)
                   if isinstance(n, ast.FunctionDef) and n.name == 'checkpoint_stream')
    namespace = _isolated_seal_fragment(tree, [wrapper], phase='checkpoint', io=io,
                                        wall_check=lambda: None)
    calls: list[object] = []

    def codec(*args: object, **kwargs: object) -> None:
        calls.append(args[-1])

    guard = namespace['checkpoint_stream'](codec, saving=saving)
    stream = io.BytesIO()
    kwargs = {} if saving else {'weights_only': True, 'map_location': 'cpu'}
    args: tuple[object, ...] = (None,) if saving else ()
    for bad_stream in ('fixture/memory-lookalike', 3):
        with pytest.raises(namespace['_PermissionDenied']):
            guard(*args, bad_stream, **kwargs)
    guard(*args, stream, **kwargs)
    namespace['phase'] = 'train'
    with pytest.raises(namespace['_PermissionDenied']):
        guard(*args, stream, **kwargs)
    assert calls == [stream]


def test_gate_permission_denial_cannot_be_normalized_as_checkpoint_invalid() -> None:
    namespace = _isolated_seal_fragment(_gate_ast(), [])

    def fake_decode() -> None:
        try:
            namespace['_deny']()
        except Exception:
            raise ValueError('CHECKPOINT_INVALID') from None

    with pytest.raises(BaseException) as caught:
        with pytest.raises(ValueError, match='^CHECKPOINT_INVALID$'):
            fake_decode()
    assert type(caught.value) is namespace['_PermissionDenied']
    assert not isinstance(caught.value, Exception)

