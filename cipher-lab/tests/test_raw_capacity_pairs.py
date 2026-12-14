"""Static assertions and artificial CPU lifecycle for the capacity controls."""
from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from typing import Any, NoReturn, cast
from zipfile import ZipFile

import numpy as np
import pytest
import torch

METHODS = {'raw': 'raw-capacity-resnet-src-v1',
           'window': 'window-capacity-resnet-src-v1'}
PLUGIN = 'cipher_lab_plugins.arx_pairs.application'
RECIPES = {
    'raw': Path('configs/raw-capacity-skinny-r8.json'),
    'window': Path('configs/raw-capacity-window-skinny-r8.json'),
}
TARGET = 1_074_261
# Old M executes top-2 of three 13,248-parameter stems, so the matched target is the
# executed count, not the 1,087,509 saved total. head_hidden is solved per input path.
COUNTS = {'raw': 1_076_008, 'window': 1_072_166}
HEAD_HIDDEN = {'raw': 67, 'window': 66}


@pytest.mark.parametrize('mode', RECIPES)
def test_static_fixed_config(mode: str) -> None:
    from cipher_lab_plugins.arx_pairs.config import SKINNY_TASK, parse

    value = json.loads(RECIPES[mode].read_bytes())
    config = parse(value)
    assert config.method == config.namespace == METHODS[mode]
    assert config.capacity_mode == mode
    assert config.modes == (mode,) and config.tasks == (SKINNY_TASK,)
    assert (config.train, config.dev, config.test) == (9_000_000, 1_000_000, 262_144)
    assert (config.epochs, config.batch, config.eval_batch) == (20, 5000, 512)
    assert (config.init_seed, config.sample_seed, config.shuffle_seed) == (
        26111741, 26111742, 26111743)
    assert (config.wall_seconds, config.cpu_seconds) == (86400, 172800)
    assert (config.rss_bytes, config.output_bytes, config.cuda_bytes) == (8<<30, 2<<30, 20<<30)
    assert (config.lr, config.device) == (.001, 'cuda:0')
    assert config.source_root == r'G:\lxy\shared-m-cipher-nd-runs\20261127-four-task-card-10m-01'
    assert config.source_run_id == 'innovation1-four-task-card-10m-20261127-01'
    assert config.source_run_sha256 == (
        'c6dc5c505530a8621cbf7b97dc780d62810d75b0f642309db2bbe4ecdb9f85f7')
    for changes in (dict(ciphers=['PRESENT']), dict(ciphers=['SKINNY', 'PRESENT']),
                    dict(capacity_mode='wired'), dict(capacity_mode='raw'),
                    dict(modes=['raw', 'window']), dict(namespace='other-capacity-src-v1'),
                    dict(epochs=19), dict(EPOCHS=20), dict(lea_rounds=None), dict(batch=4096),
                    dict(shuffle_seed=1), dict(device='cpu'), dict(source_run_sha256='invalid')):
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            parse(value | changes)
    for field in value:
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            parse({k: v for k, v in value.items() if k != field})


def test_static_non_string_method_rejection_type() -> None:
    from cipher_lab_plugins.arx_pairs.config import parse

    # Non-string method values must keep the old ValueError rejection, not a TypeError
    # escaping from a mapping lookup.
    bad_methods: tuple[object, ...] = ([], {}, 1, 1.5, True, ['raw-capacity-resnet-src-v1'])
    for bad in bad_methods:
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            parse(dict(method=bad, ciphers=['SKINNY']))

    # An unhashable str subclass must reach the same ValueError path as a plain bad
    # string: a mapping lookup would raise TypeError here instead.
    class Unhashable(str):
        __hash__ = None  # type: ignore[assignment]

    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(dict(method=Unhashable('nope'), namespace=Unhashable('nope'), ciphers=['SKINNY']))


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_static_legacy_recipe_bytes() -> None:
    from cipher_lab_plugins.arx_pairs.config import parse

    recipes = {}
    for path in Path('configs').glob('*.json'):
        value = json.loads(path.read_bytes())
        if value.get('method') in set(METHODS.values()):
            continue
        try:
            config = parse(value)
        except ValueError:
            continue
        if config.capacity_mode is None:
            # Every legacy recipe keeps its exact saved identity.
            recipes[path.name] = config.to_dict()
            with pytest.raises(ValueError, match='INVALID_CONFIG'):
                parse(value | dict(capacity_mode='raw'))
    assert len(recipes) == 21
    assert _digest(recipes) == '3a70e37d5399002947f8a20b08e1b37aec51ee17458bc13b5bf4cb1cf12ea432'


def test_static_source_closure() -> None:
    from cipher_lab_plugins.arx_pairs.application import _source

    plain = _source()
    assert plain == _source(raw_capacity=False)
    core = 'cipher_lab/models/raw_capacity_resnet.py'
    plugin = 'cipher_lab_plugins/arx_pairs/raw_capacity.py'
    assert plain[core] == sha256((Path('src') / core).read_bytes()).hexdigest()
    assert plugin not in plain
    shared = {f'cipher_lab_plugins/arx_pairs/{name}.py'
              for name in ('application', 'config', 'training')}
    for name in shared:
        assert plain[name] == sha256((Path('plugins') / name).read_bytes()).hexdigest()
    # Verify additions from the core walk separately from the historical byte golden.
    gift = {'cipher_lab/ciphers/gift64.py', 'cipher_lab/representations/gift64.py'}
    feistel = {'cipher_lab/models/feistel_pair.py', 'cipher_lab/representations/feistel_pair.py'}
    for name in gift | feistel:
        assert plain[name] == sha256((Path('src') / name).read_bytes()).hexdigest()
    baseline = {k: v for k, v in plain.items() if k not in shared | {core} | gift | feistel}
    assert len(baseline) == 173
    assert _digest(baseline) == 'af40a2ded1b2e847df32be1fb6fa31cb5fb6efcb3a4fb6dc3fee29117abad950'
    speck = 'cipher_lab/models/dedicated/speck_resnet.py'
    assert baseline[speck] == '3a2194c1a27c3ec2e0973490123c95b21aa4b5910ee884b2817f1b9d2e0deeec'
    assert baseline[speck] == sha256((Path('src') / speck).read_bytes()).hexdigest()
    # Restore only the entry changed by 14f56e6 for the b7090fa golden.
    historical = baseline.copy()
    historical[speck] = '63bc44e616c5b0a014d8ee41502b251d6a16a04dae980b1de5b1d9530cd4abe4'
    assert _digest(historical) == '681ccfa00edc909a241f7804859a81501477e197636522334270bca7c4a86145'
    spn = _source(spn_panels=True)
    assert _source(spn_panels=True, raw_capacity=True) == spn | {
        plugin: sha256((Path('plugins') / plugin).read_bytes()).hexdigest(),
    }
    for flags in ({}, {'spn_panels': True, 'local_structural': True},
                  {'spn_panels': True, 'saved_panels': True},
                  {'spn_panels': True, 'curriculum_panels': True}):
        with pytest.raises(ValueError, match='INVALID_SOURCE_CLOSURE'):
            _source(raw_capacity=True, **flags)


class FakeRecord(list[torch.Tensor]):
    """Recorded stem inputs (list semantics) plus every parameter passed to nn.init."""

    def __init__(self) -> None:
        super().__init__()
        self.init_log: list[torch.Tensor] = []
        self.marker_index: int | None = None


@pytest.fixture
def fake_layers(monkeypatch: pytest.MonkeyPatch) -> FakeRecord:
    """Metadata-only Parameters, with artificial forward outputs and no learned ops."""
    stem_inputs: FakeRecord = FakeRecord()

    class FakeAffine(torch.nn.Module):
        def __init__(self, shape: tuple[int, ...], outputs: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(shape, device='meta'))
            self.bias = torch.nn.Parameter(torch.empty(outputs, device='meta'))
            self.outputs = outputs

    class FakeConv(FakeAffine):
        def __init__(self, incoming: int, outgoing: int, kernel: int, *,
                     padding: int = 0, bias: bool = True) -> None:
            assert padding == kernel // 2 and bias
            super().__init__((outgoing, incoming, kernel), outgoing)
            self.is_input = incoming in (3, 27)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            if self.is_input:
                stem_inputs.append(value)
            return value.new_zeros((len(value), self.outputs, value.shape[-1]))

    class FakeLinear(FakeAffine):
        def __init__(self, incoming: int, outgoing: int) -> None:
            super().__init__((outgoing, incoming), outgoing)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value.new_zeros((*value.shape[:-1], self.outputs))

    class FakeNorm(FakeAffine):
        def __init__(self, groups: int, width: int) -> None:
            assert groups == 8
            super().__init__((width,), width)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value

    monkeypatch.setattr(torch.nn, 'Conv1d', FakeConv)
    monkeypatch.setattr(torch.nn, 'GroupNorm', FakeNorm)
    monkeypatch.setattr(torch.nn, 'Linear', FakeLinear)
    monkeypatch.setattr(torch.nn, 'ReLU', torch.nn.Identity)
    def record_init(*args: Any, **kwargs: Any) -> torch.Tensor:
        # Tensor-initialising entry points take the target tensor first; helpers such as
        # calculate_gain are left untouched. Extra positional/keyword arguments and
        # ``tensor=`` must keep working, otherwise legitimate variants (constant_(bias, 0.))
        # would fail on the stub instead of being accounted for.
        target = args[0] if args else kwargs['tensor']
        assert isinstance(target, torch.Tensor), 'init helper is not tensor-first'
        stem_inputs.init_log.append(target)
        return target

    # Record EVERY tensor-initialising torch.nn.init entry point, not just three, so a
    # targeted reset (constant_, normal_, uniform_, ...) cannot escape the accounting.
    for name in dir(torch.nn.init):
        function = getattr(torch.nn.init, name)
        if not callable(function) or name.startswith('_') or name == 'calculate_gain':
            continue
        monkeypatch.setattr(torch.nn.init, name, record_init)

    from cipher_lab.models.shared_m.components import SharedReadout as _SharedReadout

    real_readout_init = _SharedReadout.__init__

    def marked_readout_init(self: Any, *args: Any, **kwargs: Any) -> None:
        # Wrap the real constructor instead of subclassing, so the exact-type assertion
        # elsewhere keeps its strength while construction time is still observable.
        real_readout_init(self, *args, **kwargs)
        stem_inputs.marker_index = len(stem_inputs.init_log)

    monkeypatch.setattr(_SharedReadout, '__init__', marked_readout_init)
    return stem_inputs


@pytest.mark.parametrize('mode', RECIPES)
def test_fake_topology_count_gather_and_forward(mode: str, fake_layers: FakeRecord,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs.config import SKINNY_TASK
    from cipher_lab_plugins.arx_pairs.raw_capacity import assemble, within_tolerance
    from cipher_lab_plugins.innovation1.checkpoint import canonical

    from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet
    from cipher_lab.models.shared_m.components import Residual, SharedReadout
    from cipher_lab.representations.card_m import generic_table

    model, forward, graph = assemble(mode, SKINNY_TASK)
    assert isinstance(model, RawCapacityResNet)
    assert type(model.readout) is SharedReadout
    assert all(type(layer) is Residual for layer in model.suffix)
    assert not hasattr(model, 'router') and not hasattr(model, 'relation_projection')
    # Shared components must keep SharedM's construction-time initialisation: the
    # re-initialisation pass may only touch the NEW stem's Conv/GroupNorm parameters, never
    # the shared residual suffix or the readout. This is checked per parameter object, so
    # neither a refactor of the loop nor an extra targeted reset can slip through.
    # Stage-aware accounting. Every torch.nn.init entry point is recorded, plus a marker
    # emitted when SharedReadout finishes constructing. That separates the readout's own
    # constructor zero-init from any post-construction re-initialisation, so both a targeted
    # reset of the shared suffix and a second pass over the readout's final layer are caught.
    marker = fake_layers.marker_index
    assert marker is not None, 'SharedReadout construction was not observed'
    before, after = fake_layers.init_log[:marker], fake_layers.init_log[marker:]
    final = model.readout.residual[2]
    assert {id(param) for param in before} == {id(final.weight), id(final.bias)}, (
        'construction-time initialisation is not exactly the readout final layer')
    stem_params = {id(param) for param in model.stem.parameters()}
    assert {id(param) for param in after} == stem_params, (
        'post-construction initialisation must touch exactly the new stem')
    shared = {id(param) for param in model.suffix.parameters()} | {
        id(param) for param in model.readout.parameters()}
    # The readout's own constructor zero is the sole permitted shared entry (asserted above).
    assert not ({id(param) for param in fake_layers.init_log}
                & (shared - {id(final.weight), id(final.bias)})), (
        'a shared parameter was re-initialised')
    window = mode == 'window'
    incoming = 27 if window else 3
    kernels = (3, 5, 7, 9, 11)
    hidden = HEAD_HIDDEN[mode]
    stem = (incoming + 1) * 96 + (96 + 1) * 96 + 4 * 96
    trunk = 2 * sum(96 * (96 * kernel + 3) for kernel in kernels)
    readout = (96 * 64 + 2) * (1 + hidden)
    actual = sum(p.numel() for p in model.parameters())
    assert stem + trunk + readout == actual == COUNTS[mode]
    # The capacity match must hold, not merely be asserted away.
    assert within_tolerance(actual) and abs(actual - TARGET) * 400 <= TARGET
    assert graph['parameter_count'] == graph['executed_parameter_count'] == actual
    assert graph['architecture'] == 'raw-capacity-resnet-v1' and graph['mode'] == mode
    assert graph['suffix_kernels'] == kernels and graph['head_hidden'] == hidden
    assert graph['executed_target'] == TARGET
    assert graph['capacity_tolerance'] == {'numerator': 1, 'denominator': 400}
    assert graph['input_view'] == ('fixed-local-9slot-agnostic-after-public-backstep' if window
                                   else 'pair-bits-3ch-after-public-backstep')
    assert graph['skinny_backstep'] is True and graph['backstep_count'] == 1
    assert graph['backstep_rounds'] == 8 and graph['xor_after_backstep'] is True
    assert set(graph['mutable_state']) == {name for name, _ in model.named_parameters()}
    assert graph['sha256'] == sha256(canonical({
        k: v for k, v in graph.items() if k != 'sha256'}).encode()).hexdigest()
    # Identity is recomputation-checked above; a frozen digest would only pin the constant.
    table = generic_table('local')
    if window:
        assert model.indices.tolist() == [list(row) for row in table]
        assert model.indices.dtype == torch.int64
        assert graph['fixed_buffers'] == {'indices': {'shape': [64, 9], 'dtype': 'torch.int64'}}
        assert graph['table_sha256'] == sha256(pack('<576q', *sum(table, ()))).hexdigest()
    else:
        assert not hasattr(model, 'indices') and not dict(model.named_buffers())
        assert graph['fixed_buffers'] == {} and graph['table_sha256'] is None

    # A bypassed residual trunk must fail here: record every block call and the exact
    # tensor handed to the readout, so dropping ``self.suffix`` cannot pass.
    # Give the last residual block a deterministic non-zero contribution so the value
    # assertions can tell "passed through" from "mutated after the block". The fake
    # GroupNorm/ReLU are identity, so replacing the whole inner network is enough.
    marker_grid = torch.arange(1, 96 * 64 + 1, dtype=torch.float32).reshape(1, 96, 64)

    def marked_residual(value: torch.Tensor) -> torch.Tensor:
        # Same contract as Residual.forward, with a known non-zero contribution.
        return value + marker_grid.expand(len(value), 96, 64).clone()

    monkeypatch.setattr(model.suffix[-1], 'forward', marked_residual)

    order: list[int] = []
    outputs: dict[int, torch.Tensor] = {}
    snapshots: dict[int, torch.Tensor] = {}

    def record(index: int) -> Any:
        def hook(module: Any, args: tuple[Any, ...], output: torch.Tensor) -> None:
            order.append(index)
            outputs[index] = output
            snapshots[index] = output.detach().clone()
        return hook

    block_inputs: list[torch.Tensor] = []
    handles = [block.register_forward_pre_hook(
                   lambda module, args: block_inputs.append(args[0])) for block in model.suffix]
    handles += [block.register_forward_hook(record(index))
                for index, block in enumerate(model.suffix)]
    readout_inputs: list[torch.Tensor] = []
    readout_values: list[torch.Tensor] = []

    def record_readout(module: Any, args: tuple[Any, ...]) -> None:
        # A pre-hook must return None; anything else replaces the forward arguments.
        readout_inputs.append(args[0])
        readout_values.append(args[0].detach().clone())

    handles.append(model.readout.register_forward_pre_hook(record_readout))

    stem_outputs: list[torch.Tensor] = []
    handles.append(model.stem.register_forward_hook(
        lambda module, args, output: stem_outputs.append(output)))
    # The returned forward is a bound wrapper: exactly one keyless public backstep,
    # then the model. Verify the wrapper, not the bare module, is what training calls.
    from cipher_lab.representations.input import public_backstep

    seen: list[torch.Tensor] = []
    real_model_forward = model.forward

    def spy_model_forward(value: torch.Tensor) -> torch.Tensor:
        seen.append(value)
        return real_model_forward(value)

    monkeypatch.setattr(model, 'forward', spy_model_forward)
    bits = torch.zeros((2, 1, 2, 64), dtype=torch.float32)
    bits[0, 0, 0, [0, 2, 63]] = 1
    bits[0, 0, 1, [1, 2, 62]] = 1
    with pytest.raises(ValueError, match='same-device'):
        forward(bits)  # Fake stem stores its shape on meta.
    assert len(seen) == 1 and torch.equal(seen[0], public_backstep(bits, 8, pair_count=1))
    monkeypatch.setattr(model.stem[0], 'weight', torch.nn.Parameter(torch.empty(1)))
    logits = forward(bits)
    assert logits.shape == (2, 1) and torch.isfinite(logits).all()
    for handle in handles:
        handle.remove()
    assert order == [0, 1, 2, 3, 4], 'residual trunk skipped or reordered'
    # Each block must consume the previous block's output, and the first the stem output.
    assert len(block_inputs) == 5 and len(stem_outputs) == 1
    assert block_inputs[0].is_set_to(stem_outputs[0]), 'first block did not consume the stem'
    for index in range(1, 5):
        assert block_inputs[index].is_set_to(outputs[index - 1]), (
            f'block {index} did not consume block {index - 1} output')
    assert len(readout_inputs) == 1
    # Exact view identity, not just a shared base pointer: an expanded or sliced view
    # keeps data_ptr while reading the wrong elements.
    assert readout_inputs[0].is_set_to(outputs[4].unsqueeze(1)), (
        'readout did not receive the last residual block unchanged')
    # Values, not only view identity: an in-place mutation between the last block and
    # the readout keeps the same storage and therefore passes is_set_to.
    assert torch.equal(readout_values[0], snapshots[4].unsqueeze(1)), (
        'readout received mutated block-5 values')
    assert bool(snapshots[4].any()), 'fake trunk produced no signal to distinguish'
    # The model now sees backstepped bits: derive the expected channels from the public
    # transform instead of transcribing pre-backstep literals.
    stepped = public_backstep(bits, 8, pair_count=1)
    inputs = fake_layers[-1]
    assert tuple(inputs.shape) == (2, incoming, 64)
    expected_pair = stepped[0, 0]                     # [2, 64]
    expected_xor = (expected_pair[:1] != expected_pair[1:]).float()
    if window:
        from cipher_lab.representations.neighborhoods import gather_neighborhood
        table_t = torch.tensor(generic_table('local'), dtype=torch.long)
        expected = gather_neighborhood(
            torch.cat((expected_pair, expected_xor)).unsqueeze(0).unsqueeze(0),
            table_t, pair_count=1)
        assert torch.equal(inputs[0], expected[0]), 'window gather differs from the table'
    else:
        assert torch.equal(inputs[0], torch.cat((expected_pair, expected_xor))), (
            'raw channels are not C0/C1/XOR of the backstepped pair')
    for invalid in (bits[:, 0], bits.repeat(1, 2, 1, 1), bits[..., :-1], bits[:0],
                    bits.double(), bits.bool(), bits + 1, bits + float('nan')):
        with pytest.raises(ValueError):
            forward(invalid)
    monkeypatch.setattr(model.readout, 'forward', lambda value: torch.full((2, 1), float('nan')))
    with pytest.raises(ValueError, match='nonfinite'):
        forward(bits)


@pytest.mark.parametrize('mode', RECIPES)
def test_fake_capacity_match_admits_and_off_match_blocks(
        mode: str, fake_layers: FakeRecord,
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import raw_capacity
    from cipher_lab_plugins.arx_pairs.config import SKINNY_TASK

    monkeypatch.setattr(raw_capacity, 'initialized_network', lambda factory, seed: factory())
    model, _, graph = raw_capacity.initialize_arm(mode, SKINNY_TASK, 26111741)
    assert graph['parameter_count'] == COUNTS[mode]
    # A wrong head width must be rejected by the same predicate the assembly uses.
    assert not raw_capacity.within_tolerance(COUNTS[mode] + 10_000)
    monkeypatch.setitem(raw_capacity.HEAD_HIDDEN, mode, HEAD_HIDDEN[mode] + 2)
    with pytest.raises(ValueError, match='RAW_CAPACITY_PARAMETER_COUNT'):
        raw_capacity.initialize_arm(mode, SKINNY_TASK, 26111741)
    assert model is not None


@pytest.mark.parametrize('mode', RECIPES)
def test_render_reports_unknown_pipeline_without_a_saved_graph(mode: str) -> None:
    from cipher_lab_plugins.arx_pairs.raw_capacity import render_raw_capacity

    # A run that fails before the model graph is registered (e.g. the capacity check) has
    # no witness for the pipeline; the report must say UNKNOWN rather than describe one.
    saved: dict[str, Any] = dict(
        status='FAILED', run_id='inert-run', run_ref='data/inert-run/run.json',
        run_sha256='0' * 64, recipe=dict(modes=[mode]), summary=dict(models={}, fits=[]))
    body = render_raw_capacity(saved)['report.md'].decode()
    assert 'Pipeline: UNKNOWN' in body
    assert 'public backstep applications: UNKNOWN' in body
    assert 'Input view: UNKNOWN' in body
    assert 'raw 3-channel stem' not in body and 'fixed 9-slot local gather' not in body
    assert 'TEST ACC / BCE: UNKNOWN' in body
    # Design facts must be flagged as unverified when no saved graph witnesses them.
    assert 'Design intent (unverified for this run)' in body


@pytest.mark.parametrize(('mode', 'mutate'), [
    ('raw', lambda g: g.update(input_view='fixed-local-9slot-agnostic-after-public-backstep')),
    ('window', lambda g: g.update(input_view='pair-bits-3ch-after-public-backstep')),
    ('raw', lambda g: g.update(backstep_count=True)),
    ('raw', lambda g: g.update(backstep_count=2)),
    ('raw', lambda g: g.update(mode='window')),
    ('raw', lambda g: g.update(skinny_backstep=False)),
])
def test_render_contradictory_saved_graph_is_downgraded(mode: str, mutate: Any) -> None:
    from cipher_lab_plugins.arx_pairs.config import SKINNY_TASK
    from cipher_lab_plugins.arx_pairs.raw_capacity import assemble, render_raw_capacity

    # A saved graph that contradicts its own arm must not be rendered as fact.
    _, _, graph = assemble(mode, SKINNY_TASK)
    graph = json.loads(json.dumps(graph))
    mutate(graph)
    slot = f'SKINNY-{mode}-best'
    saved: dict[str, Any] = dict(
        status='SUCCEEDED', run_id='inert', run_ref='data/inert/run.json',
        run_sha256='0' * 64, recipe=dict(modes=[mode]),
        summary=dict(models={slot: graph}, fits=[], test={}))
    body = render_raw_capacity(saved)['report.md'].decode()
    assert 'Input view: UNKNOWN' in body
    assert 'public backstep applications: UNKNOWN' in body
    assert 'Pipeline: UNKNOWN' in body
    assert 'Design intent (unverified for this run)' in body


def test_static_invalid_assembly_and_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import raw_capacity
    from cipher_lab_plugins.arx_pairs.config import PRESENT_TASK, SKINNY_TASK

    from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet
    from cipher_lab.representations.card_m import generic_table

    table = generic_table('local')
    for incoming, bad in ((3, table), (27, None), (4, None), (3., None), (27, table[:-1]),
                          (27, ((),) + table[1:]), (27, ((65,) * 9,) + table[1:]),
                          (27, ((True,) * 9,) + table[1:])):
        with pytest.raises(ValueError):
            RawCapacityResNet(raw_capacity.SPEC, channels_in=cast(int, incoming), table=bad)
    monkeypatch.setattr(raw_capacity, 'RawCapacityResNet', _forbidden)
    for mode, task in (('legacy', SKINNY_TASK), ('raw', PRESENT_TASK),
                       ('window', replace(SKINNY_TASK, rounds=7))):
        with pytest.raises(ValueError, match='INVALID_RAW_CAPACITY_ARM'):
            raw_capacity.assemble(mode, task)


def _forbidden(*args: Any, **kwargs: Any) -> NoReturn:
    pytest.fail('unexpected scientific path')


@pytest.mark.parametrize(('mode', 'damage'), [('raw', False), ('window', False), ('window', True)])
def test_fake_cli_lifecycle(mode: str, damage: bool, tmp_path: Path,
                            monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import raw_capacity as assembly
    from cipher_lab_plugins.arx_pairs import saved_spn as spn
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.arx_pairs.config import parse
    from test_spn_resnet_pairs import source_fixture

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import RunStore, read_saved
    from cipher_lab.cli import main
    from cipher_lab.representations.card_m import generic_table

    old, _ = source_fixture(tmp_path, monkeypatch, 'SKINNY')
    config = replace(parse(json.loads(RECIPES[mode].read_bytes())),
                     source_root=old.source_root, source_run_sha256=old.source_run_sha256,
                     train=4, dev=2, test=2, batch=2, eval_batch=2, epochs=3, device='cpu')
    monkeypatch.setattr(spn, 'M_ROOT', config.source_root)
    run_id, destination = METHODS[mode] + '-fake', tmp_path / 'new'
    slot = f'SKINNY-{mode}-best'
    events: list[tuple[str, ...]] = []
    rates: list[float] = []
    backstep_calls: list[tuple[str, int, int]] = []
    split_ciphertext: dict[str, Any] = {}
    train_batches: list[torch.Tensor] = []
    model_inputs: dict[str, list[torch.Tensor]] = {}
    recorded: list[torch.Tensor] = []
    raw_seen: list[torch.Tensor] = []
    fake_models: list[Fake] = []
    names = {'indices'} if mode == 'window' else set()

    class Fake(torch.nn.Module):
        def __init__(self, spec: Any, *, channels_in: int, table: Any) -> None:
            super().__init__()
            base = assembly.SPEC
            assert type(spec) is type(base) and spec.head_hidden == HEAD_HIDDEN[mode]
            assert replace(spec, head_hidden=base.head_hidden) == base
            assert channels_in == (27 if names else 3)
            assert table == (generic_table('local') if names else None)
            # An admitted synthetic state lets the lifecycle exercise downstream paths.
            self.weight = torch.nn.Parameter(torch.zeros(TARGET))
            if table is not None:
                self.register_buffer('indices', torch.tensor(table, dtype=torch.int64))
            self.original = self.state_dict(keep_vars=True)
            fake_models.append(self)
            events.append(('initialization',))

        def forward(self, bits: torch.Tensor) -> torch.Tensor:
            assert bits.dtype == torch.float32 and tuple(bits.shape) == (2, 1, 2, 64)
            split = 'train' if self.training else 'dev' if self.weight.requires_grad else 'test'
            # Keep the exact tensor each split's model call received; it is compared against
            # an independently rebuilt single-backstep reference after the run.
            model_inputs.setdefault(split, []).append(bits.detach().clone())
            events.append(('forward', split))
            value = 0. if split == 'test' else (1. if self.weight[0].item() <= 2 else 2.)
            return torch.tensor([[-value], [value]])

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign and self is fake_models[0]
            assert set(state) == set(self.original)
            assert state['weight'][0].item() == 4 and self.weight[0].item() == 6
            result = super().load_state_dict(state, strict=strict, assign=assign)
            assert all(self.state_dict(keep_vars=True)[key] is value
                       for key, value in self.original.items())
            events.append(('strict-reload',))
            return result

    def counted_backstep(value: torch.Tensor, rounds: int, *,
                         pair_count: int = 4) -> torch.Tensor:
        split = ('train' if fake_models[0].training
                 else 'dev' if fake_models[0].weight.requires_grad else 'test')
        backstep_calls.append((split, rounds, pair_count))
        result = cast(torch.Tensor,
                      backstep_original(value, rounds, pair_count=pair_count))
        recorded.append(result)          # what the model must receive
        raw_seen.append(value)           # what the wrapper was handed
        return result

    def step(model: Fake, bits: torch.Tensor, y: torch.Tensor, task: Any, opt: Any,
             meter: Any, *, device: str, forward: Any) -> float:
        assert model is opt.model is fake_models[0]
        assert forward is not fake_models[0] and callable(forward)  # bound backstep wrapper
        assert device == 'cpu' and task == config.tasks[0] and tuple(y.shape) == (2, 1)
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(bits))
        model.train()
        train_batches.append(bits.detach().clone())
        forward(bits)
        with torch.no_grad():
            model.weight[0].add_(1)
        rates.append(opt.param_groups[0]['lr'])
        meter.complete('forward_rows', len(bits))
        meter.complete('optimizer_updates', 1)
        return .7

    claim_original, pinned_original = RunStore.claim, getattr(spn, '_pinned')
    panel_original, zip_open_original = spn.SpnSavedPanels.panel, ZipFile.open
    encode_original, decode_original = getattr(tr, 'encode'), getattr(tr, 'decode_state')
    meter_original = execution.Meter

    def pinned(path: Path, *args: Any) -> Any:
        events.append(('open', path.name, path.parents[2 if path.name == 'run.json' else 3].name))
        return pinned_original(path, *args)

    def claim(root: Path, id_: str, **kwargs: Any) -> RunStore:
        assert events == [('open', 'run.json', owner) for owner in ('M', 'A', 'K')]
        assert kwargs['model_slots'] == (slot,)
        assert kwargs['source_supplier']() == app._source(spn_panels=True, raw_capacity=True)
        events.append(('claim',))
        return claim_original(root, id_, **kwargs)

    def panel(reader: Any, split: str) -> Any:
        events.append(('panel', split))
        if split == 'test':
            assert ('strict-reload',) in events and len(fake_models) == 1
            model = fake_models[0]
            assert not model.training and not model.weight.requires_grad
        raw, ciphertext, labels, digest = panel_original(reader, split)
        # Keep the untouched source ciphertext: it is the only independent reference for
        # "exactly one backstep reached the model" on this split.
        split_ciphertext[split] = ciphertext
        return raw, ciphertext, labels, digest

    def zip_open(archive: ZipFile, member: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(member, 'filename', member) == 'logits.npy':
            _forbidden()
        return zip_open_original(archive, member, *args, **kwargs)

    def encode(meta: dict[str, Any], state: Any) -> bytes:
        if damage:
            state = dict(state, indices=state['indices'].roll(1, dims=1))
        return bytes(encode_original(meta, state))

    def decode(raw: bytes, expected: Any, template: Any, fixed: Any) -> Any:
        meta = expected()
        assert meta['epoch'] == 2 and meta['mode'] == mode
        assert set(fixed) == names and set(template) == {'weight'} | names
        assert template['weight'].device.type == 'meta'
        if names:
            reference = cast(torch.Tensor, fake_models[0].indices)
            assert torch.equal(cast(torch.Tensor, template['indices']), reference)
            assert cast(torch.Tensor, template['indices']).data_ptr() != reference.data_ptr()
        events.append(('decode',))
        return decode_original(raw, expected, template, fixed)

    def initialize(factory: Any, seed: int) -> Any:
        assert seed == config.init_seed
        return factory()

    monkeypatch.setattr(assembly, 'RawCapacityResNet', Fake)
    monkeypatch.setattr(assembly, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'make_optimizer', lambda model, lr: SimpleNamespace(
        model=model, param_groups=[dict(lr=lr)]))
    for name in ('WordResNet', 'SharedM', 'sample_pairs', 'card_layout'):
        monkeypatch.setattr(tr, name, _forbidden)
    # The capacity arms must apply the public backstep in the assembly wrapper ONLY.
    # Poisoning the training-layer operator catches a duplicate applied there, which the
    # per-split accounting alone cannot see (it records only the inner call).
    monkeypatch.setattr(tr, 'public_backstep', _forbidden)
    import cipher_lab.representations.input as input_repr

    monkeypatch.setattr(input_repr, 'public_backstep', _forbidden)
    # The backstep operator itself must stay real; only its call accounting is instrumented.
    backstep_original = getattr(assembly, 'public_backstep')
    public_backstep_original = backstep_original
    monkeypatch.setattr(assembly, 'public_backstep', counted_backstep)
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'encode', encode)
    monkeypatch.setattr(tr, 'decode_state', decode)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', _forbidden)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: meter_original(
        policy, clocks, lambda: 1))
    monkeypatch.setattr(spn, '_pinned', pinned)
    monkeypatch.setattr(ZipFile, 'open', zip_open)
    monkeypatch.setattr(RunStore, 'claim', claim)
    monkeypatch.setattr(spn.SpnSavedPanels, 'panel', panel)
    monkeypatch.setattr(app, 'parse', lambda value: config
                        if parse(value).method == METHODS[mode]
                        else pytest.fail('formal config rejected'))

    assert main(['run', '--plugin', PLUGIN, '--config', str(RECIPES[mode]),
                 '--root', str(destination), '--id', run_id]) == (4 if damage else 0)
    saved: Any = read_saved(destination, run_id)
    summary = saved['summary']
    [fit] = summary['fits']
    assert fit['id'] == slot and fit['mode'] == mode and fit['best_epoch'] == 2
    assert fit['graph_sha256'] == summary['models'][slot]['sha256']
    assert fit['curves'][1]['dev']['bce'] == fit['curves'][2]['dev']['bce']
    assert len(rates) == 6 and rates[0] == config.lr and rates[-1] == config.lr * .1
    assert sorted(rates, reverse=True) == rates
    assert saved['counts']['completed_optimizer_updates'] == 6
    assert saved['counts']['completed_real_blocks'] == 0
    assert summary['reuse']['panels']['train']['run_id'] == spn.K_ID
    assert summary['reuse']['panels']['dev']['run_id'] == spn.K_ID
    assert summary['reuse']['panels']['test']['run_id'] == spn.A_ID
    assert [event[2] for event in events if event[0] == 'open' and event[1].endswith('.npz')] == (
        ['K', 'K'] if damage else ['K', 'K', 'A'])
    report = destination / 'result' / run_id / 'report.md'
    assert fit['graph_sha256'] in report.read_text()
    # The report must describe the actual saved pipeline: one public backstep before the
    # model, and must not claim a different input view from the reference arm.
    body = report.read_text()
    assert 'public backstep applications: 1' in body
    assert 'after-public-backstep' in body
    assert 'different training budget and input view' not in body
    assert 'structure-plus-routing against capacity' in body
    if mode == 'window':
        assert 'fixed 9-slot local gather' in body
    else:
        assert 'raw 3-channel stem' in body
    assert 'share the same pre-stem view' in body
    if damage:
        assert saved['status'] == 'FAILED' and fit['persisted_reload'] is None
        assert ('decode',) in events and ('strict-reload',) not in events
        assert ('panel', 'test') not in events and summary['test'] == {}
        assert 'TEST ACC / BCE: UNKNOWN' in report.read_text()
    else:
        assert saved['status'] == 'SUCCEEDED' and summary['test']['SKINNY']['groups'] == 2
        assert fit['persisted_reload'] == dict(epoch=2, ref=fit['ref'], sha256=fit['sha256'])
        assert fit['active_time']['wall_seconds'] >= 0 and fit['active_time']['cpu_seconds'] >= 0
        assert events.index(('strict-reload',)) < events.index(('panel', 'test'))
    # Exactly one backstep per model forward, always with rounds=8 and pair_count=1, on
    # every split: a wrapper bypass would drop or duplicate an entry here.
    assert backstep_calls and all(r == 8 and pc == 1 for _, r, pc in backstep_calls)
    forwards_per_split: dict[str, int] = {}
    for kind, split in (event for event in events if event[0] == 'forward'):
        forwards_per_split[split] = forwards_per_split.get(split, 0) + 1
    calls_per_split: dict[str, int] = {}
    for split, _, _ in backstep_calls:
        calls_per_split[split] = calls_per_split.get(split, 0) + 1
    assert calls_per_split == forwards_per_split, (calls_per_split, forwards_per_split)
    # A damaged checkpoint must never reach TEST, so no backstep may be recorded for it.
    assert set(calls_per_split) == ({'train', 'dev'} if damage else {'train', 'dev', 'test'})
    # Independent reference: rebuild each split's bits from the untouched source ciphertext
    # and require every model input to equal exactly ONE public backstep of them. This sees a
    # duplicate applied through any alias, because the reference never passes through the
    # instrumented operator.
    from cipher_lab.representations.arx_input import encode_pairs

    def one_backstep(bits: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, public_backstep_original(bits, 8, pair_count=1))

    # TRAIN is subsampled by the shuffle, so its independent reference is the raw batch that
    # train_step itself received. DEV and TEST are consumed whole, so their reference is the
    # untouched panel ciphertext. Neither reference passes through the instrumented operator.
    for index, (batch, expected_train) in enumerate(zip(model_inputs['train'], train_batches,
                                                        strict=False)):
        assert torch.equal(batch, one_backstep(expected_train)), (
            f'train[{index}]: model input is not exactly one public backstep of the raw batch')
    for split in ('dev', 'test'):
        if split not in model_inputs:
            continue
        source = encode_pairs(split_ciphertext[split], words=2, word_bits=32)
        source = np.ascontiguousarray(source[:, :, :2, :32]).reshape(len(source), 1, 2, -1)
        expected = one_backstep(torch.tensor(source, dtype=torch.float32))
        for got in model_inputs[split]:
            assert torch.equal(got, expected), (
                f'{split}: model input is not exactly one public backstep of the panel')
