"""Prepared, NOT EXECUTED: parent owns the sole standalone engineering invocation.

Public artificial bits only; no cipher or scientific accuracy claim. Test-local
permissions and 300s wall/CPU checks are cooperative, not an OS quota/sandbox.
Output cap is 32 MiB in memory; filesystem writes are refused, RSS not measured.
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
def test_spn_resnet_numeric_gate(monkeypatch: pytest.MonkeyPatch,
                                 request: pytest.FixtureRequest) -> None:
    global _CLAIMED
    assert not _CLAIMED, 'SPN gate already claimed; no retry, including after failure'
    _CLAIMED = True
    assert request.node.nodeid == 'tests/test_spn_resnet_gate.py::test_spn_resnet_numeric_gate'
    assert len(request.session.items) == 1
    assert not request.config.pluginmanager.hasplugin('plugin_isolation')
    assert os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD') == '1'
    assert not os.environ.get('PYTEST_XDIST_WORKER')
    assert not any(getattr(request.config.option, name, 0)
                   for name in ('numprocesses', 'reruns', 'count'))
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sys.dont_write_bytecode
    assert sys.getprofile() is None
    start_wall, start_cpu = time.monotonic(), time.process_time()

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('SPN_RESNET_GATE_PERMISSION_DENIED')

    def budget() -> None:
        assert 0 <= time.monotonic() - start_wall < 300
        assert 0 <= time.process_time() - start_cpu < 300

    random_type = type(secrets.SystemRandom())
    # Technical import entropy is fake, never used as keys/data/model seeds.
    with monkeypatch.context() as bootstrap:
        bootstrap.setattr(os, 'urandom', lambda n: bytes(n))
        bootstrap.setattr(random, '_urandom', lambda n: bytes(n))
        bootstrap.setattr(secrets, 'randbits', lambda n: 0)
        import torch
        import torch._dynamo  # noqa: F401 -- bootstrap Adam's lazy dependency only.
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
        from cipher_lab.training.steps import initialized_network, make_optimizer, train_step

    building = False
    adam_building = False

    def profile(frame: Any, event: str, arg: Any) -> None:
        nonlocal building, adam_building
        # Constructor reservations include failures. No replacement model/optimizer.
        if frame.f_code is WordResNet.__init__.__code__:
            if event == 'call':
                budget()
                assert counts['models'] == 0 and phase == 'initialize'
                assert frame.f_locals['block_words'] == 2
                counts['models'] += 1
                building = True
            elif event == 'return':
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
                adam_building = False
        # Refuse calls, not a timing/RSS profiler. No CUDA wrapper may be called.
        module = frame.f_globals.get('__name__', '')
        if event == 'call' and frame.f_code.co_name != '<module>' and (
                module.startswith(('cipher_lab.ciphers', 'torch.cuda', 'torch.profiler'))
                or frame.f_code.co_name == 'production_rss_bytes'
                or (module == 'random' and isinstance(frame.f_locals.get('self'), random_type))):
            deny()
        if event == 'call' and frame.f_code is nn.Module.__init__.__code__:
            assert building and type(frame.f_locals['self']) in allowed_types
        if event == 'call' and frame.f_code is torch.optim.Optimizer.__init__.__code__:
            assert adam_building and type(frame.f_locals['self']) is torch.optim.Adam
        if event == 'c_call' and (getattr(arg, '__name__', '').startswith('_cuda_')
                                 or getattr(arg, '__name__', '') in ('urandom', 'getrandom')):
            deny()

    active = True

    def audit(event: str, args: Any) -> None:
        if active and (event.startswith(('socket.', 'subprocess.', 'os.system', 'os.exec',
                                        'os.fork', 'os.remove', 'os.rename', 'os.mkdir',
                                        'os.rmdir', 'os.link', 'os.symlink', 'os.truncate',
                                        'os.chmod', 'os.chown', 'os.utime'))
                       or (event == 'open' and str(args[0]) in (
                           '/dev/random', '/dev/urandom', '/proc/self/statm',
                           '/proc/self/status', '/proc/self/smaps', '/proc/self/smaps_rollup'))
                       or (event == 'open' and (any(c in str(args[1]) for c in 'wax+')
                           or isinstance(args[2], int)
                           and args[2] & (os.O_WRONLY | os.O_RDWR)))):
            deny()

    counts = dict(models=0, adams=0, calls=0, rows=0, backwards=0, updates=0)
    completed = dict(calls=0, rows=0, updates=0)
    hooks: list[Any] = []
    model: Any = None
    optimizer: Any = None
    in_forward = False
    phase = 'initialize'
    allowed: set[int] = set()
    allowed_types = {WordResNet, _Residual, nn.Sequential, nn.Conv1d,
                     nn.BatchNorm1d, nn.ReLU, nn.Linear}
    original_backward = cast(Callable[..., Any], torch.Tensor.backward)
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    def module_pre(module: Any, args: Any) -> None:
        nonlocal in_forward
        budget()
        assert id(module) in allowed and type(module) in allowed_types
        if module is model:
            assert not in_forward and len(args) == 1 and args[0] is x
            assert args[0].shape == (2, 1, 2, 64)
            assert args[0].dtype == torch.float32 and args[0].device.type == 'cpu'
            assert counts['calls'] < 3
            assert phase == ('train', 'postupdate', 'postreload')[counts['calls']]
            assert module.training is (phase == 'train')
            assert torch.is_grad_enabled() is (phase == 'train')
            counts['calls'] += 1
            counts['rows'] += 2
            in_forward = True
        else:
            assert in_forward

    def module_post(module: Any, args: Any, output: Any) -> None:
        nonlocal in_forward
        if module is model:
            in_forward = False
            assert output.shape == (2, 1) and output.dtype == torch.float32
            assert output.device.type == 'cpu' and bool(torch.isfinite(output).all())
            completed['calls'] += 1
            completed['rows'] += 2
            budget()

    def backward(value: Any, *args: Any, **kwargs: Any) -> Any:
        budget()
        assert phase == 'train' and completed['calls'] == 1 and counts['backwards'] == 0
        assert not args and not kwargs and value.ndim == 0 and value.requires_grad
        assert value.device.type == 'cpu' and bool(torch.isfinite(value))
        counts['backwards'] += 1
        return original_backward(value)

    def step_pre(opt: Any, args: Any, kwargs: Any) -> None:
        budget()
        assert opt is optimizer and phase == 'train' and counts['updates'] == 0
        assert counts['backwards'] == 1 and completed['calls'] == 1
        assert all(p.device.type == 'cpu' for group in opt.param_groups for p in group['params'])
        assert all(not group.get(flag) for group in opt.param_groups
                   for flag in ('capturable', 'differentiable', 'foreach', 'fused'))
        counts['updates'] += 1

    def step_post(opt: Any, args: Any, kwargs: Any) -> None:
        assert opt is optimizer and completed['updates'] == 0 and counts['updates'] == 1
        completed['updates'] += 1
        budget()

    try:
        for owner, names in ((os, ('urandom',)), (random, ('SystemRandom', '_urandom')),
                             (secrets, ('SystemRandom', 'token_bytes', 'token_hex', 'token_urlsafe',
                                        'randbits', 'randbelow', 'choice'))):
            for name in names:
                monkeypatch.setattr(owner, name, deny)
        # PyTorch 2.14.1 CPU Adam health check and fork_rng query this API.
        # Return None without invoking any CUDA Python wrapper or native probe.
        monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kw: None)
        sys.addaudithook(audit)
        sys.setprofile(profile)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        assert torch.get_num_threads() == 1 and torch.get_default_dtype() == torch.float32
        monkeypatch.setattr(torch.Tensor, 'backward', backward)
        # Adam may install its own class-level step wrapper; restore that too.
        monkeypatch.setattr(torch.optim.Adam, 'step', torch.optim.Adam.step)
        hooks.append(nn.modules.module.register_module_forward_pre_hook(module_pre))
        hooks.append(nn.modules.module.register_module_forward_hook(module_post))
        hooks.append(register_optimizer_step_pre_hook(step_pre))
        hooks.append(register_optimizer_step_post_hook(step_post))
        # Required Meter callback is an inert sentinel, NOT actual RSS evidence.
        meter = Meter(Policy(2, 300., 300., '2099-01-01T00:00:00Z', 0, 0,
                             4 * 1024**3, 32 * 1024**2, 1, 6), Clocks(), lambda: 0)
        with torch.device('cpu'):
            x = (torch.arange(256).reshape(2, 1, 2, 64) // 7 % 2).to(torch.float32)
            y = torch.tensor([[0.], [1.]], dtype=torch.float32)
            model = initialized_network(lambda: WordResNet(block_words=2), 26120721)
        original_object = model
        allowed = {id(module) for module in model.modules()}
        assert model.block_words == 2
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 85_025
        assert all(p.dtype == torch.float32 and p.device.type == 'cpu' and p.requires_grad
                   for p in model.parameters())
        parameter_objects = dict(model.named_parameters())
        buffer_objects = dict(model.named_buffers())
        before = {k: p.detach().clone() for k, p in parameter_objects.items()}
        initial_buffers = {k: b.clone() for k, b in buffer_objects.items()}
        assert len(buffer_objects) == 24
        optimizer = make_optimizer(model, .001)
        assert len(optimizer.param_groups) == 1
        assert all(p is q for p, q in zip(optimizer.param_groups[0]['params'],
                                         model.parameters(), strict=True))
        phase = 'train'
        loss = train_step(model, x, y, SimpleNamespace(cipher='artificial', rounds=1), optimizer,
                          meter, device='cpu')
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
            expected = model(x).clone()
        meter.complete('forward_rows', 2)
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        identity = dict(method='spn-resnet-synthetic-gate-v1', block_words=2, synthetic=True)
        raw = encode(identity, state)
        assert len(raw) <= 32 * 1024**2
        decoded = decode_state(raw, lambda: identity, state, ())  # No fixed BN buffers.
        assert decoded.keys() == state.keys()
        assert all(torch.equal(decoded[k], value) and decoded[k].dtype == value.dtype
                   and decoded[k].device.type == 'cpu' for k, value in state.items())
        # Poison ALL parameters and all 24 mutable BN buffers, including int counters.
        with torch.no_grad():
            for value in model.state_dict().values():
                value.add_(1)
        assert all(not torch.equal(value, state[k]) for k, value in model.state_dict().items())
        incompatible = model.load_state_dict(decoded, strict=True)
        assert not incompatible.missing_keys and not incompatible.unexpected_keys
        assert model is original_object
        assert all(p is parameter_objects[k] for k, p in model.named_parameters())
        assert all(b is buffer_objects[k] for k, b in model.named_buffers())
        assert model.state_dict().keys() == state.keys()
        assert all(torch.equal(value, state[k]) for k, value in model.state_dict().items())
        phase = 'postreload'
        meter.reserve('forward_rows', 2)
        with torch.no_grad():
            actual = model(x)
        meter.complete('forward_rows', 2)
        assert torch.equal(actual, expected)
        assert all(torch.equal(value, state[k]) for k, value in model.state_dict().items())
        assert counts == dict(models=1, adams=1, calls=3, rows=6, backwards=1, updates=1)
        assert completed == dict(calls=3, rows=6, updates=1)
        meter.check()
        snapshot = meter.snapshot()
        assert all(snapshot[f'{status}_{kind}'] == amount
                   for status in ('attempted', 'completed')
                   for kind, amount in (('optimizer_updates', 1), ('forward_rows', 6),
                                        ('real_blocks', 0), ('null_words', 0)))
        budget()
        print(json.dumps(dict(counts=counts, completed=completed, parameters=85_025,
                              exact_state=True, exact_output=True, original_objects=True,
                              synthetic=True, rss='NOT_MEASURED; inert Meter callback',
                              output_cap_bytes=32 * 1024**2, bootstrap='fake technical bytes only'),
                         sort_keys=True))
    finally:
        sys.setprofile(None)
        active = False  # Audit hook is permanent; its closure must become inert.
        try:
            for hook in hooks:
                hook.remove()
        finally:
            try:
                torch.use_deterministic_algorithms(
                    previous_determinism, warn_only=previous_warn_only)
                torch.set_num_threads(previous_threads)
            finally:
                monkeypatch.undo()
