"""PREPARED NOT EXECUTED. Sole future parent-owned CPU engineering gate.

Public artificial MSB0 bits, not cipher outputs or an accuracy experiment.
300s cooperative wall/CPU checks and 32 MiB in-memory archive cap, not an OS quota.
RSS is NOT_MEASURED. Technical import uses fake Python bytes; native effects UNKNOWN.
No authority is imported from old gates. Failure consumes the claim; never retry.
"""
from __future__ import annotations

import json
import math
import os
import random
import secrets
import sys
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest

_CLAIMED = False


@pytest.mark.science
def test_skinny_backstep_numeric_gate(monkeypatch: pytest.MonkeyPatch,
                                     request: pytest.FixtureRequest) -> None:
    global _CLAIMED
    assert not _CLAIMED, 'Gate already claimed, including failed admission/dependencies'
    _CLAIMED = True
    assert request.node.nodeid == (
        'tests/test_skinny_backstep_gate.py::test_skinny_backstep_numeric_gate')
    assert len(request.session.items) == 1
    assert not request.config.pluginmanager.hasplugin('plugin_isolation')
    assert os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD') == '1'
    assert os.environ.get('OPENBLAS_MAIN_FREE') == '1'
    assert not os.environ.get('PYTEST_XDIST_WORKER')
    assert not any(getattr(request.config.option, name, 0)
                   for name in ('numprocesses', 'reruns', 'count'))
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sys.dont_write_bytecode
    assert sys.getprofile() is None and sys.gettrace() is None
    assert not any(name == 'torch' or name.startswith('cipher_lab.') for name in sys.modules)
    start_wall, start_cpu = time.monotonic(), time.process_time()

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('SKINNY_BACKSTEP_GATE_PERMISSION_DENIED')

    def budget() -> None:
        assert 0 <= time.monotonic() - start_wall < 300
        assert 0 <= time.process_time() - start_cpu < 300

    active = True
    sealed = False
    hooks: list[Any] = []
    previous_threads: int | None = None
    previous_determinism = False
    previous_warn_only = False
    random_type = random.SystemRandom

    def audit(event: str, args: Any) -> None:
        if not active:
            return
        if event.startswith(('socket.', 'subprocess.', 'os.system', 'os.exec', 'os.fork',
                             'os.posix_spawn', 'os.remove', 'os.rename', 'os.mkdir',
                             'os.rmdir', 'os.link', 'os.symlink', 'os.truncate',
                             'os.chmod', 'os.chown', 'os.utime', 'os.putenv', 'os.unsetenv')):
            deny()
        if event == 'open':
            path, mode, flags = args
            name = os.fsdecode(path) if isinstance(path, (str, bytes)) else ''
            if (name.startswith(('/proc/self/', '/proc/thread-self/', '/sys/class/drm/'))
                    or name in ('/dev/random', '/dev/urandom', '/dev/nvidiactl')
                    or any(c in str(mode) for c in 'wax+')
                    or isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR)):
                deny()
        if event == 'import' and args[0].startswith('cipher_lab.ciphers'):
            deny()

    counts = dict(models=0, adams=0, closures=0, calls=0, rows=0, backwards=0,
                  updates=0, transforms=0, pairs=0)
    completed = dict(counts)
    building = False
    adam_building = False
    in_forward = False
    closure_active = False
    root_entries = 0
    autograd_entries = 0
    phase = 'bootstrap'
    allowed: set[int] = set()
    model: Any = None
    optimizer: Any = None
    transformed: Any = None

    try:
        # Technical initialization with fake Python entropy precedes the numeric seal.
        # Native import effects UNKNOWN: this is not an import sandbox or OS quota.
        with monkeypatch.context() as bootstrap:
            bootstrap.setattr(os, 'urandom', lambda n: bytes(n))
            bootstrap.setattr(random, '_urandom', lambda n: bytes(n))
            bootstrap.setattr(secrets, 'randbits', lambda n: 0)
            import torch
            import torch._dynamo  # noqa: F401 -- real Adam's lazy dependency, no optimizer.
            from cipher_lab_plugins.innovation1.checkpoint import encode
            from cipher_lab_plugins.innovation1.single_train.weights import decode_state
            from torch import nn
            from torch.optim.optimizer import (
                register_optimizer_step_post_hook,
                register_optimizer_step_pre_hook,
            )

            from cipher_lab.config import Policy
            from cipher_lab.execution import Clocks, Meter
            from cipher_lab.models.dedicated.speck_resnet import WordResNet, _Residual
            from cipher_lab.representations.input import public_backstep
            from cipher_lab.training.steps import initialized_network, make_optimizer, train_step

        budget()
        allowed_types = {WordResNet, _Residual, nn.Sequential, nn.Conv1d,
                         nn.BatchNorm1d, nn.ReLU, nn.Linear}
        original_backward = cast(Callable[..., Any], torch.Tensor.backward)
        previous_threads = torch.get_num_threads()
        previous_determinism = torch.are_deterministic_algorithms_enabled()
        previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

        def profile(frame: Any, event: str, arg: Any) -> None:
            nonlocal building, adam_building, root_entries, autograd_entries
            module = frame.f_globals.get('__name__', '')
            name = frame.f_code.co_name
            if event == 'call' and name != '<module>' and (
                    module.startswith(('cipher_lab.ciphers', 'torch.cuda', 'torch.profiler'))
                    or name == 'production_rss_bytes'
                    or module == 'random' and isinstance(frame.f_locals.get('self'), random_type)):
                deny()
            if event == 'c_call' and (getattr(arg, '__name__', '').startswith('_cuda_')
                                     or getattr(arg, '__name__', '') in ('urandom', 'getrandom')):
                deny()
            if frame.f_code is public_backstep.__code__:
                if event == 'call':
                    budget()
                    assert counts['transforms'] < 4
                    index = counts['transforms']
                    pair_count = frame.f_locals['pair_count']
                    value = frame.f_locals['bits']
                    assert pair_count == (4 if index == 0 else 1)
                    assert phase == ('reference', 'train', 'postupdate', 'postreload')[index]
                    assert frame.f_locals['rounds'] == 8
                    assert value is (reference_input if index == 0 else x)
                    assert value.shape == (2, pair_count, 2, 64)
                    assert value.dtype == torch.float32 and value.device.type == 'cpu'
                    assert closure_active is (index != 0)
                    assert completed['transforms'] == index
                    counts['transforms'] += 1
                    counts['pairs'] += 2 * pair_count
                elif event == 'return':
                    assert isinstance(arg, torch.Tensor)  # Unwinding failures do not complete.
                    assert arg.shape == frame.f_locals['bits'].shape
                    assert arg.dtype == torch.float32 and arg.device.type == 'cpu'
                    assert bool(torch.isfinite(arg).all() & ((arg == 0) | (arg == 1)).all())
                    completed['transforms'] += 1
                    completed['pairs'] += 2 * frame.f_locals['pair_count']
                    budget()
            if frame.f_code is WordResNet.__init__.__code__:
                if event == 'call':
                    budget()
                    assert counts['models'] == 0 and phase == 'initialize'
                    assert frame.f_locals['block_words'] == 2
                    assert type(frame.f_locals['self']) is WordResNet
                    counts['models'] += 1
                    building = True
                elif event == 'return':
                    assert hasattr(frame.f_locals['self'], 'head')
                    building = False
            if frame.f_code is torch.optim.Adam.__init__.__code__:
                if event == 'call':
                    budget()
                    assert counts['adams'] == 0 and phase == 'initialize' and model is not None
                    assert type(frame.f_locals['self']) is torch.optim.Adam
                    assert frame.f_locals['lr'] == .001
                    counts['adams'] += 1
                    adam_building = True
                elif event == 'return':
                    assert len(frame.f_locals['self'].param_groups) == 1
                    adam_building = False
            if event == 'call' and frame.f_code is nn.Module.__init__.__code__:
                assert building and type(frame.f_locals['self']) in allowed_types
            if event == 'call' and frame.f_code is torch.optim.Optimizer.__init__.__code__:
                assert adam_building and type(frame.f_locals['self']) is torch.optim.Adam
            if event == 'call' and frame.f_code is WordResNet.forward.__code__:
                assert frame.f_locals['self'] is model and in_forward and closure_active
                assert frame.f_locals['bits'] is transformed
                assert root_entries < 3 and root_entries + 1 == counts['calls']
                root_entries += 1  # Direct .forward bypass cannot evade the hook caps.
            if event == 'call' and name == 'forward' and (
                    module.startswith('torch.nn.') or module == WordResNet.__module__):
                assert in_forward and id(frame.f_locals.get('self')) in allowed
            if event == 'call' and module == 'torch.autograd' and name in ('backward', 'grad'):
                assert name == 'backward' and counts['backwards'] == 1
                assert completed['backwards'] == 0 and phase == 'train'
                assert autograd_entries == 0
                autograd_entries += 1

        def module_pre(module: Any, args: Any) -> None:
            nonlocal in_forward
            budget()
            assert id(module) in allowed and type(module) in allowed_types
            if module is model:
                assert not in_forward and closure_active and len(args) == 1
                assert args[0] is transformed
                assert args[0].shape == (2, 1, 2, 64)
                assert args[0].dtype == torch.float32 and args[0].device.type == 'cpu'
                assert counts['calls'] < 3
                assert phase == ('train', 'postupdate', 'postreload')[counts['calls']]
                assert module.training is (phase == 'train')
                assert torch.is_grad_enabled() is (phase == 'train')
                assert completed['transforms'] == counts['calls'] + 2
                counts['calls'] += 1
                counts['rows'] += 2
                in_forward = True
            else:
                assert in_forward

        def module_post(module: Any, args: Any, output: Any) -> None:
            nonlocal in_forward
            if module is model:
                assert in_forward and output.shape == (2, 1)
                assert output.dtype == torch.float32 and output.device.type == 'cpu'
                assert bool(torch.isfinite(output).all())
                in_forward = False
                completed['calls'] += 1
                completed['rows'] += 2
                budget()

        def backward(value: Any, *args: Any, **kwargs: Any) -> Any:
            budget()
            assert phase == 'train' and completed['calls'] == 1
            assert counts['backwards'] == 0
            assert not args and not kwargs and value.ndim == 0 and value.requires_grad
            assert value.device.type == 'cpu' and bool(torch.isfinite(value))
            counts['backwards'] += 1
            result = original_backward(value)
            completed['backwards'] += 1
            budget()
            return result

        def step_pre(opt: Any, args: Any, kwargs: Any) -> None:
            budget()
            assert opt is optimizer and phase == 'train' and counts['updates'] == 0
            assert completed['backwards'] == 1
            assert completed['calls'] == 1 and not closure_active
            assert len(args) == 1 and args[0] is opt and not kwargs  # No Adam closure.
            assert all(p.device.type == 'cpu' for g in opt.param_groups for p in g['params'])
            assert all(not group.get(flag) for group in opt.param_groups
                       for flag in ('capturable', 'differentiable', 'foreach', 'fused'))
            counts['updates'] += 1

        def step_post(opt: Any, args: Any, kwargs: Any) -> None:
            assert opt is optimizer and completed['updates'] == 0 and counts['updates'] == 1
            completed['updates'] += 1
            budget()

        for owner, names in ((os, ('urandom',)), (random, ('SystemRandom', '_urandom')),
                             (secrets, ('SystemRandom', 'token_bytes', 'token_hex', 'token_urlsafe',
                                        'randbits', 'randbelow', 'choice'))):
            for name in names:
                monkeypatch.setattr(owner, name, deny)
        # Source-reviewed Torch 2.14.1: fork_rng(devices=[]) and real CPU Adam's
        # health check query this API. No CUDA wrapper/native availability probe.
        monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kw: None)
        monkeypatch.setattr(torch.Tensor, 'backward', backward)
        # Optimizer.__init__ may replace Adam.step at class scope: restore it on failure too.
        monkeypatch.setattr(torch.optim.Adam, 'step', torch.optim.Adam.step)
        sys.addaudithook(audit)
        sys.setprofile(profile)
        sealed = True
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        assert torch.get_num_threads() == 1 and torch.get_default_dtype() == torch.float32
        hooks.append(nn.modules.module.register_module_forward_pre_hook(module_pre))
        hooks.append(nn.modules.module.register_module_forward_hook(module_post))
        hooks.append(register_optimizer_step_pre_hook(step_pre))
        hooks.append(register_optimizer_step_post_hook(step_post))
        meter = Meter(Policy(2, 300., 300., '2099-01-01T00:00:00Z', 0, 0,
                             4 * 1024**3, 32 * 1024**2, 1, 6), Clocks(), lambda: 0)
        with torch.device('cpu'):
            public_words = (0, 0x0123456789abcdef)
            expected_words = (0xb000300063333333, 0xf567223059990000)
            # Each row repeats its public word at both endpoints. Pure MSB0 formatting.
            x = torch.tensor([[(word >> shift) & 1 for shift in range(63, -1, -1)]
                              for word in public_words], dtype=torch.float32)
            x = x[:, None, None, :].repeat(1, 1, 2, 1)
            input_before = x.clone()
            known = torch.tensor([[(word >> shift) & 1 for shift in range(63, -1, -1)]
                                  for word in expected_words], dtype=torch.float32)
            known = known[:, None, None, :].repeat(1, 1, 2, 1)
            reference_input = x.repeat(1, 4, 1, 1)
            reference_before = reference_input.clone()
            phase = 'reference'
            reference = public_backstep(reference_input, 8)  # Default four: 2 rows * 4 pairs.
            assert torch.equal(reference, known.repeat(1, 4, 1, 1))
            assert torch.equal(reference_input, reference_before)
            assert torch.equal(x, input_before)
            assert counts['transforms'] == completed['transforms'] == 1
            phase = 'initialize'
            y = torch.tensor([[0.], [1.]], dtype=torch.float32)
            model = initialized_network(lambda: WordResNet(block_words=2), 26120721)
        completed['models'] += 1  # Credit a successful factory, not an __init__ unwind.
        original_object = model
        assert type(model) is WordResNet and model.block_words == 2
        allowed = {id(module) for module in model.modules()}
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 85_025
        assert all(p.dtype == torch.float32 and p.device.type == 'cpu' and p.requires_grad
                   for p in model.parameters())
        parameter_objects = dict(model.named_parameters())
        buffer_objects = dict(model.named_buffers())
        before = {k: p.detach().clone() for k, p in parameter_objects.items()}
        initial_buffers = {k: b.clone() for k, b in buffer_objects.items()}
        assert len(buffer_objects) == 24
        optimizer = make_optimizer(model, .001)
        completed['adams'] += 1  # Constructor attempts survive failures without false completions.
        original_optimizer = optimizer
        assert type(optimizer) is torch.optim.Adam and len(optimizer.param_groups) == 1
        assert all(p is q for p, q in zip(optimizer.param_groups[0]['params'],
                                         model.parameters(), strict=True))

        def forward(value: Any, bound_model: Any = model) -> Any:
            nonlocal transformed, closure_active
            budget()
            assert bound_model is original_object and value is x and not closure_active
            assert counts['closures'] < 3
            assert phase == ('train', 'postupdate', 'postreload')[counts['closures']]
            assert completed['closures'] == counts['closures']
            counts['closures'] += 1
            closure_active = True
            try:
                transformed = public_backstep(value, 8, pair_count=1)
                assert torch.equal(value, input_before)
                assert torch.equal(transformed, reference[:, :1])
                output = bound_model(transformed)
                completed['closures'] += 1
                return output
            finally:
                closure_active = False

        phase = 'train'
        loss = train_step(model, x, y, SimpleNamespace(cipher='SKINNY', rounds=8), optimizer,
                          meter, forward=forward, device='cpu')
        assert math.isfinite(loss)
        grads = [p.grad for p in model.parameters()]
        assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
        assert any(g is not None and bool(g.ne(0).any()) for g in grads)
        assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
        assert any(not torch.equal(before[k], p) for k, p in model.named_parameters())
        assert len(optimizer.state) == len(parameter_objects)
        assert all(slots['step'].item() == 1 for slots in optimizer.state.values())
        for name, buffer in model.named_buffers():
            assert bool(torch.isfinite(buffer).all())
            if not buffer.dtype.is_floating_point:
                assert torch.equal(buffer, initial_buffers[name] + 1)
        assert any(not torch.equal(initial_buffers[k], b) for k, b in model.named_buffers()
                   if b.dtype.is_floating_point)
        model.eval()
        phase = 'postupdate'
        meter.reserve('forward_rows', 2)
        with torch.no_grad():
            expected = forward(x).clone()
        meter.complete('forward_rows', 2)
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        identity = dict(method='skinny-public-backstep-resnet-synthetic-gate-v1',
                        block_words=2, synthetic=True,
                        preprocessing=dict(operator='public_backstep', rounds=8, pair_count=1))
        raw = encode(identity, state)
        assert len(raw) <= 32 * 1024**2
        decoded = decode_state(raw, lambda: identity, state, ())  # ALL BN buffers mutable.
        assert decoded.keys() == state.keys()
        assert all(torch.equal(decoded[k], value) and decoded[k].dtype == value.dtype
                   and decoded[k].device.type == 'cpu' for k, value in state.items())
        with torch.no_grad():
            for value in model.state_dict().values():
                value.add_(1)  # Poison ALL parameters and 24 BN buffers, including int counters.
        assert all(not torch.equal(value, state[k]) for k, value in model.state_dict().items())
        incompatible = model.load_state_dict(decoded, strict=True)
        assert not incompatible.missing_keys and not incompatible.unexpected_keys
        assert model is original_object and optimizer is original_optimizer
        assert all(p is parameter_objects[k] for k, p in model.named_parameters())
        assert all(b is buffer_objects[k] for k, b in model.named_buffers())
        assert model.state_dict().keys() == state.keys()
        assert all(torch.equal(value, state[k]) for k, value in model.state_dict().items())
        phase = 'postreload'
        meter.reserve('forward_rows', 2)
        with torch.no_grad():
            actual = forward(x)
        meter.complete('forward_rows', 2)
        assert torch.equal(actual, expected)
        assert all(torch.equal(value, state[k]) for k, value in model.state_dict().items())
        assert counts == dict(models=1, adams=1, closures=3, calls=3, rows=6, backwards=1,
                              updates=1, transforms=4, pairs=14)
        assert completed == dict(models=1, adams=1, closures=3, calls=3, rows=6, backwards=1,
                                 updates=1, transforms=4, pairs=14)
        assert root_entries == 3 and autograd_entries == 1 and sealed
        meter.check()
        snapshot = meter.snapshot()
        assert all(snapshot[f'{status}_{kind}'] == amount
                   for status in ('attempted', 'completed')
                   for kind, amount in (('optimizer_updates', 1), ('forward_rows', 6),
                                        ('real_blocks', 0), ('null_words', 0)))
        budget()
        print(json.dumps(dict(counts=counts, completed=completed, parameters=85_025,
                              exact_state=True, exact_transformed_output=True,
                              original_objects=True, synthetic=True,
                              rss='NOT_MEASURED; inert Meter callback',
                              transform_units='public pairs; NOT cipher blocks',
                              output_cap_bytes=32 * 1024**2,
                              bootstrap='fake Python technical bytes; native effects UNKNOWN'),
                         sort_keys=True))
    finally:
        sys.setprofile(None)
        active = False  # Permanent audit hook must become inert even on bootstrap failure.
        try:
            for hook in hooks:
                hook.remove()
        finally:
            try:
                if previous_threads is not None:
                    torch.use_deterministic_algorithms(
                        previous_determinism, warn_only=previous_warn_only)
                    torch.set_num_threads(previous_threads)
            finally:
                monkeypatch.undo()
