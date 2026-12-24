"""Prepared science node ONLY: parent owns one invocation without plugin_isolation.

Synthetic public bits, not cipher data or a scientific accuracy claim. Guards are
cooperative test-local accounting, not a hostile-code sandbox. Never retry this gate.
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
def test_lea_resnet_numeric_gate(monkeypatch: pytest.MonkeyPatch,
                                 request: pytest.FixtureRequest) -> None:
    global _CLAIMED
    assert not _CLAIMED, 'LEA ResNet gate already claimed; no retry'
    _CLAIMED = True
    assert request.node.nodeid == 'tests/test_lea_resnet_gate.py::test_lea_resnet_numeric_gate'
    assert len(request.session.items) == 1
    assert not request.config.pluginmanager.hasplugin('plugin_isolation')
    assert not os.environ.get('PYTEST_XDIST_WORKER')
    assert not any(getattr(request.config.option, name, 0)
                   for name in ('numprocesses', 'reruns', 'count'))
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sys.dont_write_bytecode
    assert sys.getprofile() is None
    start_wall, start_cpu = time.monotonic(), time.process_time()

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('LEA_RESNET_GATE_PERMISSION_DENIED')

    def budget() -> None:
        assert 0 <= time.monotonic() - start_wall < 300
        assert 0 <= time.process_time() - start_cpu < 300

    # Fake bytes only for dependency import bootstrap, never data/keys/seeds.
    # No old gate/fixture imports or restoration of old scientific authority.
    random_type = type(secrets.SystemRandom())
    with monkeypatch.context() as bootstrap:
        bootstrap.setattr(os, 'urandom', lambda n: bytes(n))
        bootstrap.setattr(secrets, 'randbits', lambda n: 0)
        bootstrap.setattr(random, '_urandom', lambda n: bytes(n))
        import torch
        import torch._dynamo  # noqa: F401 -- Adam's lazy dependency, no compilation.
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

    for owner, names in ((os, ('urandom',)), (random, ('SystemRandom', '_urandom')),
                         (secrets, ('SystemRandom', 'token_bytes', 'token_hex', 'token_urlsafe',
                                    'randbits', 'randbelow', 'choice'))):
        for name in names:
            monkeypatch.setattr(owner, name, deny)
    # Adam's CPU health check may ask for an accelerator; answer CPU-only without
    # probing CUDA. All actual CUDA Python/native entry calls remain denied below.
    monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kw: None)

    def profile(frame: Any, event: str, arg: Any) -> None:
        # Call refusal only: no timing samples, RSS measurement or profiling output.
        module = frame.f_globals.get('__name__', '')
        if event == 'call' and frame.f_code.co_name != '<module>' and (
                module.startswith(('cipher_lab.ciphers', 'torch.cuda', 'torch.profiler'))
                or frame.f_code.co_name == 'production_rss_bytes'
                or (module == 'random' and isinstance(frame.f_locals.get('self'), random_type))):
            deny()
        if event == 'c_call' and (getattr(arg, '__name__', '').startswith('_cuda_')
                                  or getattr(arg, '__name__', '') in ('urandom', 'getrandom')):
            deny()

    active = True

    def audit(event: str, args: Any) -> None:
        if active and (event.startswith(('subprocess.', 'socket.', 'os.system', 'os.exec',
                                        'os.fork', 'os.remove', 'os.rename', 'os.mkdir',
                                        'os.rmdir', 'os.link', 'os.symlink', 'os.truncate'))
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
    building = False
    adam_building = False
    in_forward = False
    phase = 'initialize'
    allowed: set[int] = set()
    allowed_types = {WordResNet, _Residual, nn.Sequential, nn.Conv1d,
                     nn.BatchNorm1d, nn.ReLU, nn.Linear}
    original_model_init = WordResNet.__init__
    original_module_init = nn.Module.__init__
    original_adam_init = torch.optim.Adam.__init__
    original_optimizer_init = torch.optim.Optimizer.__init__
    original_backward = cast(Callable[..., Any], torch.Tensor.backward)
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    def model_init(instance: Any, *, block_words: int = 2) -> None:
        nonlocal building
        budget()
        assert counts['models'] == 0 and phase == 'initialize' and block_words == 4
        counts['models'] += 1  # Reserve before constructor; failures never refund.
        building = True
        try:
            original_model_init(instance, block_words=block_words)
        finally:
            building = False

    def module_init(instance: Any, *args: Any, **kwargs: Any) -> None:
        assert building and type(instance) in allowed_types
        original_module_init(instance, *args, **kwargs)

    def adam_init(instance: Any, params: Any, **kwargs: Any) -> None:
        nonlocal adam_building
        budget()
        values = list(params)
        assert type(instance) is torch.optim.Adam and counts['adams'] == 0
        assert model is not None and phase == 'initialize' and kwargs == {'lr': .001}
        assert len(values) == len(list(model.parameters()))
        assert all(p is q for p, q in zip(values, model.parameters(), strict=True))
        counts['adams'] += 1
        adam_building = True
        try:
            original_adam_init(instance, values, **kwargs)
        finally:
            adam_building = False

    def optimizer_init(instance: Any, *args: Any, **kwargs: Any) -> None:
        assert adam_building and type(instance) is torch.optim.Adam
        original_optimizer_init(instance, *args, **kwargs)

    def module_pre(module: Any, args: Any) -> None:
        nonlocal in_forward
        budget()
        assert id(module) in allowed and type(module) in allowed_types
        if module is model:
            assert not in_forward and len(args) == 1 and args[0] is x
            assert args[0].shape == (2, 1, 2, 128)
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

    sys.addaudithook(audit)
    sys.setprofile(profile)
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        assert torch.get_num_threads() == 1 and torch.get_default_dtype() == torch.float32
        monkeypatch.setattr(WordResNet, '__init__', model_init)
        monkeypatch.setattr(nn.Module, '__init__', module_init)
        monkeypatch.setattr(torch.optim.Adam, '__init__', adam_init)
        monkeypatch.setattr(torch.optim.Optimizer, '__init__', optimizer_init)
        monkeypatch.setattr(torch.Tensor, 'backward', backward)
        hooks.append(nn.modules.module.register_module_forward_pre_hook(module_pre))
        hooks.append(nn.modules.module.register_module_forward_hook(module_post))
        hooks.append(register_optimizer_step_pre_hook(step_pre))
        hooks.append(register_optimizer_step_post_hook(step_post))
        # Meter requires an RSS callback. This is an explicit inert sentinel, NOT
        # measured RSS evidence. Independent guards deny the production sampler.
        meter = Meter(Policy(2, 300., 300., '2099-01-01T00:00:00Z', 0, 0,
                             4 * 1024**3, 32 * 1024**2, 1, 6), Clocks(), lambda: 0)
        x = (torch.arange(512).reshape(2, 1, 2, 128) // 7 % 2).to(torch.float32)
        y = torch.tensor([[0.], [1.]], dtype=torch.float32)
        with torch.device('cpu'):
            model = initialized_network(lambda: WordResNet(block_words=4), 26120711)
        original_object = model
        allowed = {id(module) for module in model.modules()}
        assert model.block_words == 4
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 85_153
        assert all(p.dtype == torch.float32 and p.device.type == 'cpu' and p.requires_grad
                   for p in model.parameters())
        parameter_objects = dict(model.named_parameters())
        buffer_objects = dict(model.named_buffers())
        before = {k: p.detach().clone() for k, p in parameter_objects.items()}
        initial_buffers = {k: b.clone() for k, b in buffer_objects.items()}
        assert len(buffer_objects) == 24
        optimizer = make_optimizer(model, .001)
        phase = 'train'
        loss = train_step(model, x, y, SimpleNamespace(cipher='LEA', rounds=10), optimizer,
                          meter, device='cpu')
        assert math.isfinite(loss)
        grads = [p.grad for p in model.parameters()]
        assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
        assert any(g is not None and bool(g.ne(0).any()) for g in grads)
        assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
        assert any(not torch.equal(before[k], p) for k, p in model.named_parameters())
        assert len(optimizer.state) == len(parameter_objects)
        for parameter, slots in optimizer.state.items():
            assert any(parameter is p for p in parameter_objects.values())
            assert slots['step'].item() == 1
            assert all(value.device.type == 'cpu' and bool(torch.isfinite(value).all())
                       for value in slots.values() if isinstance(value, torch.Tensor))
        # Discover mutable buffers from the real model, never mark BN names fixed.
        for name, buffer in model.named_buffers():
            assert bool(torch.isfinite(buffer).all())
            if not buffer.dtype.is_floating_point:
                assert torch.equal(buffer, initial_buffers[name] + 1)
        assert any(not torch.equal(initial_buffers[k], b) for k, b in model.named_buffers()
                   if b.dtype.is_floating_point)
        for norm in (m for m in model.modules() if isinstance(m, nn.BatchNorm1d)):
            assert norm.running_mean is not None and bool(norm.running_mean.ne(0).any())
            assert norm.running_var is not None and bool(norm.running_var.ne(1).any())
            assert norm.num_batches_tracked is not None and norm.num_batches_tracked.item() == 1
        model.eval()
        phase = 'postupdate'
        meter.reserve('forward_rows', 2)
        with torch.no_grad():
            expected = model(x).clone()
        meter.complete('forward_rows', 2)
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        identity = dict(method='lea-resnet-synthetic-gate-v1', block_words=4, synthetic=True)
        decoded = decode_state(encode(identity, state), lambda: identity, state, ())
        assert decoded.keys() == state.keys()
        assert all(torch.equal(decoded[k], value) for k, value in state.items())
        # Poison every parameter AND every mutable BN buffer, proving reload
        # restores the entire state, not just an unchanged original buffer set.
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
        print(json.dumps(dict(counts=counts, completed=completed, parameters=85_153,
                              exact_state=True, exact_output=True, original_objects=True,
                              synthetic=True, rss='NOT_MEASURED; inert Meter callback',
                              bootstrap='fake technical bytes only'), sort_keys=True))
    finally:
        sys.setprofile(None)
        active = False  # Audit hooks cannot be removed; leave this closure inert.
        for hook in hooks:
            hook.remove()
        torch.use_deterministic_algorithms(previous_determinism, warn_only=previous_warn_only)
        torch.set_num_threads(previous_threads)
