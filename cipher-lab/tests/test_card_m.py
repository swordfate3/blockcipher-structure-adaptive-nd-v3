"""Artificial public geometry only: no real model, parameters, cipher or NN forward."""
from __future__ import annotations

import ast
import inspect
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from cipher_lab.models.shared_m import components, system
from cipher_lab.models.shared_m.router import PublicRouter
from cipher_lab.models.shared_m.spec import SharedMSpec
from cipher_lab.representations import input as representation
from cipher_lab.representations import neighborhoods, tasks

SPEC = SharedMSpec(96, 96, 8, (3, 5, 7, 9, 11), 64, 16)


def layout(cipher: str) -> Any:
    # Deferred import gives RED assertions for all independent new interfaces.
    from cipher_lab.representations.card_m import card_layout
    return card_layout(cipher)


def deny(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError('unauthorized real NN construction/execution')


@pytest.fixture(autouse=True)
def no_real_nn(monkeypatch: pytest.MonkeyPatch) -> None:
    for cls in (nn.Conv1d, nn.Linear, nn.GroupNorm, system.SharedM):
        monkeypatch.setattr(cls, '__init__', deny)
    for name in ('uniform_', 'normal_', 'random_', 'bernoulli_'):
        monkeypatch.setattr(torch.Tensor, name, deny)
    monkeypatch.setattr(representation, 'public_backstep', deny)


@pytest.mark.parametrize(('cipher', 'width', 'card', 'maximum'), [
    ('LEA', 128, (1., 0., 0., 1., 1., 1., .25, 0., 9/32, 5/32, 3/32, 0., 0.), 24),
    ('LED', 64, (0., 0., 1., .5, 1., .125, 1., .5, 0., 0., 0., 1., 1.), 48),
])
def test_cards(cipher: str, width: int, card: tuple[float, ...], maximum: int) -> None:
    value = layout(cipher)
    assert (value.cipher, value.block_bits, value.card) == (cipher, width, card)
    assert tuple(name for name, _ in value.tables) == ('local', 'word', 'nibble')
    assert isinstance(value.tables, tuple)
    with pytest.raises(FrozenInstanceError):
        value.block_bits = 0
    public = torch.tensor(card)
    tasks.validate_public(public)
    assert tasks.public_features(cipher) == card
    for rounds in (1, maximum):
        tasks.validate_rounds(public, rounds)
    for invalid in (0, maximum + 1, True, 1.5):
        with pytest.raises(ValueError):
            tasks.validate_rounds(public, invalid)  # type: ignore[arg-type]
    near = public.double()
    near[6] += 1e-9
    with pytest.raises(ValueError):
        tasks.validate_public(near)


def test_layout_rejects_aliases() -> None:
    for name in ('lea', 'LED128', 'SPECK', ''):
        with pytest.raises(ValueError):
            layout(name)


def test_full_lea_word_table_msb0() -> None:
    tables = dict(layout('LEA').tables)
    expected = []
    for bit in range(128):
        word, b = divmod(bit, 32)
        own = [bit, bit + 1 if b < 31 else 128, bit - 1 if b else 128]
        if word == 3:
            # Copy hint only: no invented next state or second source operand.
            rest = [b, b + 1 if b < 31 else 128, 128, 128,
                    b + 2 if b < 30 else 128, 128]
        else:
            t = (b + (9, -5, -3)[word]) % 32
            rest = [word * 32 + t, word * 32 + t + 1 if t < 31 else 128,
                    (word + 1) * 32 + t, (word + 1) * 32 + t + 1 if t < 31 else 128,
                    word * 32 + t + 2 if t < 30 else 128,
                    (word + 1) * 32 + t + 2 if t < 30 else 128]
        expected.append(tuple(own + rest))
    assert tables['word'] == tuple(expected)
    assert tables['word'][0] == (0, 1, 128, 9, 10, 41, 42, 11, 43)
    assert tables['word'][22] == (22, 23, 21, 31, 128, 63, 128, 128, 128)
    assert tables['word'][127] == (127, 128, 126, 31, 128, 128, 128, 128, 128)


@pytest.mark.parametrize('cipher', ['LEA', 'LED'])
def test_all_tables_and_led_old_column_pattern(cipher: str) -> None:
    value = layout(cipher)
    length = value.block_bits
    tables = dict(value.tables)
    for table in tables.values():
        assert len(table) == length
        assert all(len(row) == 9 and all(type(i) is int and 0 <= i <= length for i in row)
                   for row in table)
    assert tables['local'][0] == (length,) * 4 + (0, 1, 2, 3, 4)
    assert tables['local'][-1] == tuple(range(length - 5, length)) + (length,) * 4
    if cipher == 'LED':
        order = (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
        expected = []
        for bit in range(64):
            cell, b = divmod(bit, 4)
            pos = order.index(cell)
            expected.append(tuple(
                4 * order[p] + q if 0 <= p < 16 and 0 <= q < 4 else 64
                for p in (pos - 1, pos, pos + 1) for q in (b - 1, b, b + 1)))
        assert tables['nibble'] == tuple(expected)
        assert tables['nibble'][48] == (64, 32, 33, 64, 48, 49, 64, 4, 5)


def test_generic_geometry_and_legacy_indices() -> None:
    for kind in ('local', 'word', 'nibble'):
        old = neighborhoods.neighborhood_indices(kind)
        assert torch.equal(old, neighborhoods.neighborhood_indices(kind, block_bits=64))
        new = neighborhoods.neighborhood_indices(kind, block_bits=128)
        assert new.shape == (128, 9)
        assert int(new.max()) <= 128
    assert neighborhoods.neighborhood_indices('word', block_bits=128)[64].tolist() == [
        88, 91, 94, 95, 64, 65, 66, 69, 96]
    assert neighborhoods.neighborhood_indices('word', block_bits=128)[96, -1] == 0


@pytest.mark.parametrize('cipher', ['LEA', 'LED'])
@pytest.mark.parametrize('batch', [1, 3, 5])
def test_raw_all_bits_xor_zero_relation_and_gather(cipher: str, batch: int) -> None:
    value = layout(cipher)
    length = value.block_bits
    bits = torch.zeros(batch, 1, 2, length, dtype=torch.uint8)
    bits[:, 0, 0, -1] = 1
    bits[:, 0, 1, 0] = 1
    original = bits.clone()
    view = representation.InputRepresentation(block_bits=length, pair_count=1, input_view='raw')
    represented = view(bits, torch.tensor(value.card), rounds=1)
    assert torch.equal(bits, original)
    assert torch.equal(represented.canonical[:, :, :2], bits)
    assert torch.equal(represented.canonical[:, :, 2], bits[:, :, 0] ^ bits[:, :, 1])
    assert represented.channel.shape == (batch, 1, 1, length)
    assert not represented.channel.any()
    # Public index arithmetic, not model features: each sample retains all L positions.
    raw = torch.arange(batch * 3 * length).reshape(batch, 1, 3, length)
    indices = torch.tensor(dict(value.tables)['local'])
    gathered = neighborhoods.gather_neighborhood(raw, indices, block_bits=length, pair_count=1)
    assert gathered.shape == (batch, 27, length)
    assert torch.equal(gathered[:, 4, :], raw[:, 0, 0, :])
    assert not gathered[:, 0, 0].any()
    representation.validate_bits(bits, block_bits=length, pair_count=1)
    with pytest.raises(ValueError):
        representation.validate_bits(bits)
    for bad in (bits[..., :-1], bits.repeat(1, 2, 1, 1), bits[:0], bits.float() + .1):
        with pytest.raises(ValueError):
            representation.validate_bits(bad, block_bits=length, pair_count=1)


def test_legacy_dispatch_and_relation_are_not_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    bits = torch.zeros(3, 4, 2, 64)

    def backstep(value: torch.Tensor, rounds: int) -> torch.Tensor:
        calls.append(rounds)
        return value + 1

    monkeypatch.setattr(representation, 'public_backstep', backstep)
    monkeypatch.setattr(representation, '_input_channel', lambda raw, public: raw[:, :, :1] + 7)
    view = representation.InputRepresentation()
    result = view(bits, torch.tensor(tasks.public_features('SKINNY')), rounds=9)
    assert calls == [9]
    assert (result.canonical[:, :, :2] == 1).all()
    assert (result.channel == 8).all()
    view(bits, torch.tensor(tasks.public_features('SIMON')), rounds=13)
    assert calls == [9]


def constructor(cls: type[Any], **kwargs: Any) -> Any:
    """Execute constructor wiring on a plain shell, never instantiate SharedM."""
    tree = ast.parse(inspect.getsource(system))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls.__name__)
    node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    if isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
        node.body = node.body[1:]  # constructor docstring
    assert ast.unparse(node.body[0]) == 'super().__init__()'
    node.body = node.body[1:]  # skip only super().__init__()
    assert isinstance(node.body[0], ast.If)
    scope = dict(vars(system))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                 '<artificial-constructor>', 'exec'), scope)
    shell = SimpleNamespace()
    scope['__init__'](shell, SPEC, **kwargs)
    return shell


def test_fake_constructor_default_sequence_and_full_lea_head(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[Any] = []

    class Layer(nn.Module):
        def __init__(self, kind: str, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            events.append((kind, args, kwargs))
            self.weight = ('weight', kind, args)
            self.bias = ('bias', kind, args)

    for name in ('Conv1d', 'Linear', 'GroupNorm', 'ReLU'):
        monkeypatch.setattr(nn, name, lambda *a, _name=name, **kw: Layer(_name, *a, **kw))
    monkeypatch.setattr(nn.init, 'zeros_', lambda value: events.append(('zero', value)))
    # The router is the unchanged owner; its constructor uses the fake Linear too.
    default = constructor(system.SharedM)
    default_events = events.copy()
    assert not any(True for module in (default.stems, default.router, default.suffix,
                                      default.readout) for _ in module.parameters())
    expected_stem: list[Any] = [
        ('Conv1d', (27, 96, 1), {}), ('GroupNorm', (8, 96), {}), ('ReLU', (), {}),
        ('Conv1d', (96, 96, 1), {}), ('GroupNorm', (8, 96), {}), ('ReLU', (), {}),
        ('Conv1d', (9, 96, 1), {'bias': False}), ('zero', ('weight', 'Conv1d', (9, 96, 1))),
    ]
    expected = expected_stem * 3 + [
        ('Linear', (13, 16), {}), ('ReLU', (), {}), ('Linear', (16, 3), {})]
    for k in (3, 5, 7, 9, 11):
        expected += [('Conv1d', (96, 96, k), {'padding': k // 2}),
                     ('GroupNorm', (8, 96), {}), ('ReLU', (), {})] * 2
    expected += [('Linear', (6144, 1), {}), ('Linear', (6144, 64), {}),
                 ('ReLU', (), {}), ('Linear', (64, 1), {}),
                 ('zero', ('weight', 'Linear', (64, 1))),
                 ('zero', ('bias', 'Linear', (64, 1)))]
    assert default_events == expected
    assert list(default.stems.state_dict()) == ['local.indices', 'word.indices', 'nibble.indices']
    for name, stem in default.stems.items():
        assert torch.equal(stem.indices, neighborhoods.neighborhood_indices(name))
    events.clear()
    value = layout('LEA')
    new = constructor(system.SharedM, block_bits=128, pair_count=1,
                      input_view='raw', tables=value.tables)
    expected_new = default_events.copy()
    expected_new[-6] = ('Linear', (12288, 1), {})
    expected_new[-5] = ('Linear', (12288, 64), {})
    assert events == expected_new
    for name, stem in new.stems.items():
        assert stem.indices.tolist() == [list(row) for row in dict(value.tables)[name]]
    assert (new.block_bits, new.pair_count) == (128, 1)
    # Buffers own copied storage, never rebuild public tables in a hot path.
    frozen = new.stems['local'].indices.clone()
    new.stems['local'].indices[0, 0] = 0
    assert dict(value.tables)['local'][0][0] == 128
    assert frozen[0, 0] == 128
    for bad in (value.tables[:-1], value.tables[::-1]):
        with pytest.raises(ValueError):
            constructor(system.SharedM, input_view='raw', tables=bad)
    bad_table = ((True,) * 9,) * 128
    with pytest.raises(ValueError):
        components.GeometryStem('local', SPEC, block_bits=128, pair_count=1, table=bad_table)


def test_fake_stem_keeps_pair_batch_and_full_width() -> None:
    class Network:
        def __getitem__(self, index: int | slice) -> Any:
            # Artificial projection picks the center of ciphertext channel 0.
            return (lambda x: x[:, 4:5]) if index == 0 else (lambda x: x)

    shell: Any = SimpleNamespace(
        network=Network(), relation_projection=lambda x: x[:, 4:5],
        indices=torch.tensor(dict(layout('LEA').tables)['local']),
        channels=1, pair_count=1, block_bits=128)
    raw = torch.arange(3 * 3 * 128).reshape(3, 1, 3, 128)
    channel = torch.ones(3, 1, 1, 128)
    hidden = components.GeometryStem.forward(shell, raw, channel)
    assert hidden.shape == (3, 1, 1, 128)
    assert torch.equal(hidden[:, :, 0], raw[:, :, 0] + 1)


def test_opt_in_geometry_rejection_and_old_rounds() -> None:
    for kwargs in ({'block_bits': 128}, {'pair_count': 1}, {'input_view': 'other'},
                   {'input_view': 'raw', 'block_bits': 0},
                   {'input_view': 'raw', 'pair_count': True}):
        with pytest.raises(ValueError):
            representation.InputRepresentation(**kwargs)
    for cipher, maximum in [('SPECK', 27), ('SIMON', 44), ('SIMECK', 44),
                            ('PRESENT', 31), ('SKINNY', 32)]:
        public = torch.tensor(tasks.public_features(cipher))
        tasks.validate_rounds(public, maximum)
        with pytest.raises(ValueError):
            tasks.validate_rounds(public, maximum + 1)


def test_fake_readout_no_cross_sample_pooling() -> None:
    # Bypass constructor and replace both heads with explicit elementwise fake functions.
    shell = SimpleNamespace(channels=1, block_bits=128, pair_count=1,
                            base=lambda x: x[:, :1], residual=lambda x: x[..., -1:])
    hidden = torch.zeros(3, 1, 1, 128)
    hidden[:, 0, 0, 0] = torch.tensor([1., 2., 3.])
    hidden[:, 0, 0, -1] = torch.tensor([10., 20., 30.])
    head: Any = shell
    result = components.SharedReadout.forward(head, hidden)
    assert result[:, 0].tolist() == [11., 22., 33.]
    with pytest.raises(ValueError):
        components.SharedReadout.forward(head, hidden.repeat(1, 2, 1, 1))


def test_model_forward_is_only_statically_checked() -> None:
    tree = ast.parse(inspect.getsource(system))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SharedM')
    source = ast.unparse(next(n for n in owner.body
                              if isinstance(n, ast.FunctionDef) and n.name == 'forward'))
    assert 'self.block_bits' in source and 'self.pair_count' in source
    assert 'route.weights[0] * features[0] + route.weights[1] * features[1]' in source
    assert 'card_layout(' not in source and 'hash' not in source
    router = inspect.getsource(PublicRouter.forward)
    assert 'stable=True' in router and '[:2]' in router
