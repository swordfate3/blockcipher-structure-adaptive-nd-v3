"""Parent-owned single CPU attempt, currently PREPARED.

The parent supervises the sole node with `timeout --kill-after=0.5s 89s`
(under a 90s external cap), `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`,
`TYPED_RELATIONS_V2_GATE=parent-attempt-1`, empty `CUDA_VISIBLE_DEVICES`,
`OPENBLAS_MAIN_FREE=1`, all BLAS/OMP/Rayon thread counts at 1, and Python -B.
Pass `-o addopts= -p no:cacheprovider -s` without plugin_isolation. A fresh
process is required. Any failure consumes the attempt.
"""
from __future__ import annotations

import io
import json
import os
import random
import secrets
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple, NoReturn, cast

import pytest

_CLAIMED = False
_CAPS = (7, 7, 25, 50, 7, 7)
_UNITS = ('roots', 'adams', 'calls', 'rows', 'backwards', 'updates')


class _PermissionDenied(BaseException):
    """Bypass decoder Exception normalization and expected tamper ValueError."""


def _deny(*args: Any, **kwargs: Any) -> NoReturn:
    raise _PermissionDenied('TYPED_RELATIONS_V2_GATE_PERMISSION_DENIED')


@pytest.mark.science
def test_public_relations_v2_numeric_gate(monkeypatch: pytest.MonkeyPatch,
                                          request: pytest.FixtureRequest) -> None:
    global _CLAIMED
    assert not _CLAIMED
    _CLAIMED = True
    start = time.monotonic()
    assert request.node.nodeid == (
        'tests/test_public_relations_v2_gate.py::test_public_relations_v2_numeric_gate')
    assert len(request.session.items) == 1
    assert not request.config.pluginmanager.hasplugin('plugin_isolation')
    assert os.environ.get('TYPED_RELATIONS_V2_GATE') == 'parent-attempt-1'
    assert os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD') == '1' and sys.dont_write_bytecode
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert os.environ.get('OPENBLAS_MAIN_FREE') == '1'
    assert all(os.environ.get(f'{name}_NUM_THREADS') == '1'
               for name in ('OMP', 'MKL', 'OPENBLAS', 'RAYON'))
    assert not os.environ.get('PYTEST_XDIST_WORKER')
    assert not any(getattr(request.config.option, name, 0)
                   for name in ('numprocesses', 'reruns', 'count'))
    assert 'torch' not in sys.modules

    # Preload the technical imports used by Adam and the in-memory checkpoint codec.
    # Native bootstrap effects are unknown.
    with monkeypatch.context() as bootstrap:
        bootstrap.setattr(os, 'urandom', lambda n: bytes(n))
        bootstrap.setattr(random, '_urandom', lambda n: bytes(n))
        bootstrap.setattr(secrets, 'randbits', lambda n: 0)
        import torch
        import torch._dynamo  # noqa: F401 -- Adam's lazy technical dependency.
        import torch.utils.serialization.config  # noqa: F401 -- lazy save/load settings.
        from cipher_lab_plugins.innovation1.checkpoint import encode
        from cipher_lab_plugins.innovation1.single_train.weights import decode_state

        import cipher_lab.execution as execution
        from cipher_lab.config import Policy
        from cipher_lab.models.dedicated.speck_resnet import WordResNet
        from cipher_lab.models.public_relations_resnet_v2 import (
            FIXED_RELATION_BUFFERS,
            RelationResNetV2,
        )
        from cipher_lab.representations.public_relations_v2 import (
            compile_relations,
            present_program,
            skinny_program,
            speck_program,
        )
        from cipher_lab.training.steps import make_optimizer, train_step

        prior_threads = torch.get_num_threads()
        prior_determinism = torch.are_deterministic_algorithms_enabled()
        prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        prior_rng = torch.get_rng_state().clone()

    class ArtificialContext(NamedTuple):
        cipher: str = 'artificial'
        rounds: int = 0

    caps = dict(zip(_UNITS, _CAPS, strict=True))
    attempted, completed = dict.fromkeys(_UNITS, 0), dict.fromkeys(_UNITS, 0)
    backbone_count = 0
    fixed_rejections = 0
    status = 'FAILED'
    phase = 'setup'
    active = False
    current: WordResNet | RelationResNetV2 | None = None
    current_optimizer: torch.optim.Adam | None = None
    meter: execution.Meter | None = None

    def wall_check() -> None:
        if not 0 <= time.monotonic() - start < 90:
            _deny()

    def charge(unit: str, amount: int = 1) -> None:
        wall_check()
        if attempted[unit] + amount > caps[unit]:
            _deny()
        attempted[unit] += amount

    def audit(event: str, args: tuple[Any, ...]) -> None:
        if not active:
            return
        # CPython uses the same open event for paths and file descriptors. There
        # are no permitted file opens after bootstrap. BytesIO emits no open event.
        if event in {'open', 'mmap.__new__', 'os.listdir', 'os.scandir'}:
            _deny()
        if event.startswith(('subprocess.', 'socket.')) or event in {'os.system', 'os.exec'}:
            _deny()
        if event == 'import' and str(args[0]).startswith('cipher_lab.ciphers'):
            _deny()

    def checkpoint_stream(original: Callable[..., Any], *, saving: bool) -> Callable[..., Any]:
        def checked(*args: Any, **kwargs: Any) -> Any:
            stream = args[int(saving)] if len(args) > int(saving) else None
            if phase != 'checkpoint' or type(stream) is not io.BytesIO:
                _deny()
            if not saving and (kwargs.get('weights_only') is not True
                               or kwargs.get('map_location') != 'cpu'):
                _deny()
            wall_check()
            return original(*args, **kwargs)
        return checked

    raw_init, relation_init = WordResNet.__init__, RelationResNetV2.__init__
    adam_init = torch.optim.Adam.__init__
    adam_step = cast(Callable[..., Any], torch.optim.Adam.step)
    tensor_backward = cast(Callable[..., Any], torch.Tensor.backward)

    def build_backbone(self: WordResNet, *, block_words: int = 2) -> None:
        nonlocal backbone_count
        if phase != 'initialize' or block_words != 2 or backbone_count >= caps['roots']:
            _deny()
        # A standalone WordResNet is a root. Composed ones are charged by v2's constructor.
        if attempted['roots'] == 0:
            charge('roots')
        elif attempted['roots'] != backbone_count + 1:
            _deny()
        backbone_count += 1
        raw_init(self, block_words=block_words)
        if backbone_count == 1:
            completed['roots'] += 1

    def build_relation(self: RelationResNetV2, relations: Any) -> None:
        if phase != 'initialize' or not 1 <= backbone_count == completed['roots']:
            _deny()
        charge('roots')
        relation_init(self, relations)
        if backbone_count != attempted['roots']:
            _deny()
        completed['roots'] += 1

    def build_adam(self: torch.optim.Adam, *args: Any, **kwargs: Any) -> None:
        if phase != 'initialize' or completed['roots'] != attempted['adams'] + 1:
            _deny()
        charge('adams')
        adam_init(self, *args, **kwargs)
        completed['adams'] += 1

    def update(self: torch.optim.Adam, *args: Any, **kwargs: Any) -> Any:
        if (phase != 'train' or self is not current_optimizer or args or kwargs
                or completed['backwards'] != attempted['updates'] + 1):
            _deny()
        charge('updates')
        result = adam_step(self)
        completed['updates'] += 1
        wall_check()
        return result

    def backward(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if (phase != 'train' or args or kwargs or attempted['backwards'] != completed['updates']
                or self.ndim != 0 or self.device.type != 'cpu'):
            _deny()
        charge('backwards')
        result = tensor_backward(self)
        completed['backwards'] += 1
        return result

    def metered_forward(original: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        def call(self: WordResNet | RelationResNetV2, bits: torch.Tensor) -> torch.Tensor:
            if (self is not current or phase not in ('initial', 'train', 'dev', 'test')
                    or bits is not x or bits.shape != (2, 1, 2, 64)
                    or bits.device.type != 'cpu' or bits.dtype != torch.float32
                    or self.training != (phase == 'train')
                    or torch.is_grad_enabled() != (phase == 'train')):
                _deny()
            charge('calls')
            charge('rows', len(bits))
            value = original(self, bits)
            assert value.shape == (2, 1) and bool(value.isfinite().all())
            completed['calls'] += 1
            completed['rows'] += len(bits)
            wall_check()
            return value
        return call

    def cpu_accelerator(*, check_available: bool = False) -> None:
        if phase != 'train' or check_available is not True:
            _deny()
        # Adam's health check receives the already established CPU-only context.

    try:
        wall_check()
        with monkeypatch.context() as seal:
            forbidden_apis = (
                (os, ('urandom', 'getrandom', 'read', 'pread', 'readv', 'preadv',
                      'sendfile', 'splice', 'copy_file_range')),
                (random, ('SystemRandom', '_urandom')),
                (secrets, ('SystemRandom', 'token_bytes', 'token_hex', 'token_urlsafe',
                           'randbits', 'randbelow', 'choice')),
                (torch.cuda, ('is_available', 'init', '_lazy_init', 'device_count',
                              'current_device', 'set_device', 'get_device_name',
                              'get_device_capability', 'get_device_properties',
                              'can_device_access_peer', 'synchronize', '_device_count_nvml',
                              '_raw_device_count_nvml', '_raw_device_uuid_nvml',
                              '_device_count_amdsmi', '_raw_device_count_amdsmi',
                              '_raw_device_uuid_amdsmi', '_get_pynvml_handler',
                              '_get_amdsmi_handler')),
                (torch.accelerator, ('is_available', 'device_count', 'current_device_index',
                                     'set_device_index', 'get_device_capability')),
                (torch._C, ('_cuda_getDeviceCount', '_cuda_init', '_cuda_getDevice',
                            '_cuda_setDevice', '_cuda_getDeviceProperties',
                            '_accelerator_getDeviceCount', '_accelerator_getAccelerator')),
            )
            for owner, names in forbidden_apis:
                for name in names:
                    if hasattr(owner, name):
                        seal.setattr(owner, name, _deny)
            seal.setattr(execution, 'production_rss_bytes', _deny)
            seal.setattr(torch.accelerator, 'current_accelerator', cpu_accelerator)
            seal.setattr(WordResNet, '__init__', build_backbone)
            seal.setattr(RelationResNetV2, '__init__', build_relation)
            seal.setattr(WordResNet, 'forward', metered_forward(WordResNet.forward))
            seal.setattr(RelationResNetV2, 'forward', metered_forward(RelationResNetV2.forward))
            seal.setattr(torch.optim.Adam, '__init__', build_adam)
            seal.setattr(torch.optim.Adam, 'step', update)
            seal.setattr(torch.Tensor, 'backward', backward)
            seal.setattr(torch, 'save', checkpoint_stream(torch.save, saving=True))
            seal.setattr(torch, 'load', checkpoint_stream(torch.load, saving=False))
            sys.addaudithook(audit)
            active = True
            assert not any(name.startswith('cipher_lab.ciphers') for name in sys.modules)
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            assert torch.get_default_dtype() == torch.float32
            assert torch.get_num_threads() == 1

            # Fixed literal binary patterns reused in every split of this engineering gate.
            x = torch.tensor([[[[0., 1., 1., 0.] * 16, [1., 0., 0., 1.] * 16]],
                              [[[1., 1., 0., 0.] * 16, [0., 1., 1., 1.] * 16]]],
                             dtype=torch.float32, device='cpu')
            y = torch.tensor([[0.], [1.]], dtype=torch.float32, device='cpu')
            pristine_input = x.clone()
            deadline = (datetime.now(UTC) + timedelta(seconds=90)).isoformat()
            policy = Policy(schema=2, wall_seconds=90, cpu_seconds=90, deadline_utc=deadline,
                            real_blocks=0, null_words=0,
                            rss_stop_bytes=0, output_bytes=0, optimizer_updates=7, forward_rows=42)
            # The original Meter gets a constant test provider, with no RSS sample.
            meter = execution.Meter(policy, execution.Clocks(), lambda: 0)
            phase = 'initialize'
            roots: list[WordResNet | RelationResNetV2] = []
            optimizers: list[torch.optim.Adam] = []
            with torch.device('cpu'):
                for program, miswired in ((None, False), *((build(), wrong)
                        for build in (speck_program, present_program, skinny_program)
                        for wrong in (False, True))):
                    torch.default_generator.manual_seed(26111741)
                    root = (WordResNet(block_words=2) if program is None else RelationResNetV2(
                        compile_relations(program, miswired=miswired)))
                    roots.append(root)
                    optimizers.append(make_optimizer(root, .001))
            raw = roots[0]
            parameters = [sum(p.numel() for p in root.parameters()) for root in roots]
            assert parameters == [85_025] + [86_401] * 6 and backbone_count == 7
            assert len({id(opt) for opt in optimizers}) == 7
            state_objects = [v for root in roots for v in (*root.parameters(), *root.buffers())]
            assert len({id(v) for v in state_objects}) == len(state_objects)
            raw_state = raw.state_dict()
            assert len(dict(raw.named_buffers())) == 24
            for name, value in raw.named_buffers():
                assert bool(value.eq(1 if name.endswith('running_var') else 0).all())
            for root in roots[1:]:
                assert isinstance(root, RelationResNetV2)
                state = root.backbone.state_dict()
                assert state.keys() == raw_state.keys()
                assert all(torch.equal(v, raw_state[k]) for k, v in state.items())
                assert not bool(root.projection.weight.any())
                assert set(dict(root.named_buffers())) == (
                    {f'backbone.{k}' for k, _ in raw.named_buffers()} | FIXED_RELATION_BUFFERS)
            for b, c in zip(roots[1::2], roots[2::2], strict=True):
                paired = dict(c.named_parameters())
                assert all(torch.equal(v, paired[k]) for k, v in b.named_parameters())
                paired_buffers = dict(c.named_buffers())
                for name, v in b.named_buffers():
                    assert torch.equal(v, paired_buffers[name]) is (name != 'relation_ports')

            phase = 'initial'
            logits: list[torch.Tensor] = []
            with torch.no_grad():
                for root in [raw, *roots[1::2]]:
                    current = root
                    root.eval()
                    logits.append(root(x).clone())
            assert all(torch.equal(logits[0], value) for value in logits[1:])

            for arm, (root, optimizer) in enumerate(zip(roots, optimizers, strict=True)):
                current, current_optimizer = root, optimizer
                relation = isinstance(root, RelationResNetV2)
                fixed = FIXED_RELATION_BUFFERS if relation else frozenset()
                params, buffers = dict(root.named_parameters()), dict(root.named_buffers())
                bn = buffers.keys() - fixed
                assert len(bn) == 24
                trusted_fixed = {k: buffers[k].detach().clone() for k in sorted(fixed)}
                before_bn = {k: buffers[k].clone() for k in bn}
                before_params = {k: v.detach().clone() for k, v in params.items()}
                assert all(p is q for p, q in zip(optimizer.param_groups[0]['params'],
                                                 params.values(), strict=True))
                phase = 'train'
                assert train_step(root, x, y, ArtificialContext(), optimizer, meter) >= 0.
                assert all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                           and bool(p.isfinite().all()) for p in params.values())
                backbone_prefix = 'backbone.' if relation else ''
                assert any(not torch.equal(p, before_params[k]) for k, p in params.items()
                           if not backbone_prefix or k.startswith(backbone_prefix))
                if isinstance(root, RelationResNetV2):
                    assert not torch.equal(root.projection.weight,
                                           before_params['projection.weight'])
                    assert all(p.grad is not None and bool(p.grad.eq(0).all())
                               for p in root.messages.parameters())
                assert len(optimizer.state) == len(params)
                assert all(slots['step'].item() == 1 for slots in optimizer.state.values())
                tracked = {k for k in bn if k.endswith('num_batches_tracked')}
                assert len(tracked) == 8
                assert all(torch.equal(buffers[k], before_bn[k] + 1) for k in tracked)
                assert any(not torch.equal(buffers[k], before_bn[k]) for k in bn - tracked)
                assert all(torch.equal(buffers[k], v) for k, v in trusted_fixed.items())

                phase = 'dev'
                root.eval()
                meter.reserve('forward_rows', len(x))
                with torch.no_grad():
                    dev = root(x).clone()
                meter.complete('forward_rows', len(x))
                phase = 'checkpoint'
                saved = {k: v.detach().clone() for k, v in root.state_dict().items()}
                template = root.state_dict() | trusted_fixed
                identity = dict(schema=1, synthetic=True, arm=arm,
                                model=root.metadata() if isinstance(root, RelationResNetV2)
                                else dict(kind='raw'))
                decoded = decode_state(encode(identity, saved), lambda: identity, template, fixed)
                assert decoded.keys() == saved.keys()
                assert all(torch.equal(v, saved[k]) for k, v in decoded.items())
                for name in sorted(fixed):
                    tampered = saved | {name: saved[name] + 1}
                    with pytest.raises(ValueError, match='^CHECKPOINT_INVALID$'):
                        decode_state(encode(identity, tampered), lambda: identity, template, fixed)
                    fixed_rejections += 1
                with torch.no_grad():
                    for name, value in root.state_dict().items():
                        if name not in fixed:
                            value.add_(1)
                assert all(not torch.equal(v, saved[k]) for k, v in root.state_dict().items()
                           if k not in fixed)
                incompatible = root.load_state_dict(decoded, strict=True)
                assert not incompatible.missing_keys and not incompatible.unexpected_keys
                assert all(v is params[k] for k, v in root.named_parameters())
                assert all(v is buffers[k] for k, v in root.named_buffers())
                assert all(torch.equal(v, saved[k]) for k, v in root.state_dict().items())

                phase = 'test'
                meter.reserve('forward_rows', len(x))
                with torch.no_grad():
                    test = root(x)
                assert torch.equal(test, dev) and torch.equal(x, pristine_input)
                assert all(torch.equal(v, saved[k]) for k, v in root.state_dict().items())
                meter.complete('forward_rows', len(x))
                wall_check()

            assert attempted == completed == caps and fixed_rejections == 36
            totals = meter.snapshot()
            meter_units = ('optimizer_updates', 'forward_rows', 'real_blocks', 'null_words')
            for prefix in ('attempted', 'completed'):
                assert [totals[f'{prefix}_{k}'] for k in meter_units] == [7, 42, 0, 0]
            wall_check()
            status = 'PASS'
    finally:
        active = False
        torch.set_rng_state(prior_rng)
        torch.use_deterministic_algorithms(prior_determinism, warn_only=prior_warn_only)
        torch.set_num_threads(prior_threads)
        snapshot = {} if meter is None else meter.snapshot()
        print(json.dumps(dict(status=status, phase=phase, attempted=attempted, completed=completed,
                              backbone_constructions=backbone_count,
                              fixed_rejections=fixed_rejections,
                              meter={k: v for k, v in snapshot.items()
                                     if k.startswith(('attempted_', 'completed_'))},
                              wall_seconds=time.monotonic() - start, synthetic=True,
                              bootstrap='fake Python entropy; native effects UNKNOWN',
                              rss='NOT_MEASURED'), sort_keys=True))
