"""Prepared only: parent owns the single science invocation; never use plugin_isolation."""
from __future__ import annotations

import json
import os
import random
import secrets
import sys
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.mark.science
def test_card_m_lea_numeric_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sys.dont_write_bytecode
    assert sys.getprofile() is None
    def deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('LEA_GATE_PERMISSION_DENIED')
    with monkeypatch.context() as bootstrap:
        bootstrap.setattr(os, 'urandom', lambda n: bytes(n))
        bootstrap.setattr(secrets, 'randbits', lambda n: 0)
        bootstrap.setattr(random, '_urandom', lambda n: bytes(n))
        import torch
        import torch._dynamo  # noqa: F401 -- Adam lazy dependency, no compile/benchmark.
        from cipher_lab_plugins.arx_pairs.training import SPEC
        from cipher_lab_plugins.innovation1.checkpoint import encode
        from cipher_lab_plugins.innovation1.single_train.weights import decode_state
        from torch.optim.optimizer import register_optimizer_step_pre_hook

        from cipher_lab.config import Policy
        from cipher_lab.execution import Clocks, Meter
        from cipher_lab.models import SharedM
        from cipher_lab.representations.card_m import card_layout
        from cipher_lab.training.steps import initialized_network, make_optimizer, train_step
    for owner, names in ((os, ('urandom',)), (random, ('SystemRandom', '_urandom')),
                         (secrets, ('token_bytes', 'token_hex', 'token_urlsafe', 'randbits',
                                    'randbelow', 'choice'))):
        for name in names:
            monkeypatch.setattr(owner, name, deny)
    monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kw: None)
    def profile(frame: Any, event: str, arg: Any) -> None:
        module = frame.f_globals.get('__name__', '')
        if event == 'call' and frame.f_code.co_name != '<module>' and (
                module.startswith(('cipher_lab.ciphers', 'torch.cuda'))
                or frame.f_code.co_name == 'production_rss_bytes'
                or (module == 'random' and isinstance(frame.f_locals.get('self'), random_type))):
            deny()
        if event == 'c_call' and (getattr(arg, '__name__', '').startswith('_cuda_')
                                  or getattr(arg, '__name__', '') in ('urandom', 'getrandom')):
            deny()
    random_type = type(secrets.SystemRandom())
    active = True
    def audit(event: str, args: Any) -> None:
        if active and (event.startswith(('subprocess.', 'socket.', 'os.system', 'os.exec',
                                        'os.fork')) or (event == 'open' and str(args[0]) in (
                '/dev/random', '/dev/urandom', '/proc/self/statm', '/proc/self/status'))
                or (event == 'open' and (any(c in str(args[1]) for c in 'wax+')
                    or isinstance(args[2], int) and args[2] & (os.O_WRONLY | os.O_RDWR)))):
            deny()
    sys.addaudithook(audit)
    sys.setprofile(profile)
    hooks: list[Any] = []
    counts = dict(models=0, calls=0, rows=0, updates=0)
    allowed: set[int] = set()
    optimizer: Any = None
    calls = 0
    def module_guard(module: Any, args: Any) -> None:
        nonlocal calls
        sliced = (type(module) is torch.nn.Sequential
                  and not list(module.parameters(recurse=False))
                  and not list(module.buffers(recurse=False))
                  and all(id(m) in allowed for m in list(module.modules())[1:]))
        assert id(module) in allowed or sliced, 'unexpected NN call'
        if module is model:
            assert calls < 3 and args[0].shape == (2, 1, 2, 128)
            calls += 1
            counts['calls'] += 1
            counts['rows'] += 2
    def step_guard(opt: Any, args: Any, kwargs: Any) -> None:
        assert opt is optimizer and counts['updates'] == counts['models'] - 1
        counts['updates'] += 1
    try:
        torch.set_num_threads(1)
        assert torch.get_num_threads() == 1 and torch.get_default_dtype() == torch.float32
        hooks.append(torch.nn.modules.module.register_module_forward_pre_hook(module_guard))
        hooks.append(register_optimizer_step_pre_hook(step_guard))
        meter = Meter(Policy(2, 300., 300., '2099-01-01T00:00:00Z', 0, 0,
                             4*1024**3, 32*1024**2, 2, 12), Clocks(), lambda: 0)
        layout = card_layout('LEA')
        x = (torch.arange(512).reshape(2, 1, 2, 128) // 7 % 2).to(torch.float32)
        y = torch.tensor([[0.], [1.]], dtype=torch.float32)
        public = torch.tensor(layout.card, dtype=torch.float32)
        results = []
        models = []  # Retain both objects: independent initialization, no ID reuse.
        for rounds, seed in ((10, 26120611), (11, 26120612)):
            with torch.device('cpu'):
                model: Any = initialized_network(lambda: SharedM(SPEC, block_bits=128,
                    pair_count=1, input_view='raw', tables=layout.tables), seed)
            models.append(model)
            counts['models'], allowed = len(models), {id(m) for m in model.modules()}
            assert model.block_bits == model.readout.block_bits == 128 and model.pair_count == 1
            assert (model.readout.base.weight.shape, model.readout.residual[0].weight.shape) == (
                (1, 96*128), (64, 96*128))
            fixed = {k: v.clone() for k, v in model.named_buffers()}
            assert set(fixed) == {f'stems.{name}.indices' for name, _ in layout.tables}
            assert all(v.shape == (128, 9) for v in fixed.values()) and public.shape == (13,)
            for name, table in layout.tables:
                live = dict(model.named_buffers())[f'stems.{name}.indices']
                assert torch.equal(live, torch.tensor(table))
                assert live.data_ptr() != fixed[f'stems.{name}.indices'].data_ptr()
            before = [p.detach().clone() for p in model.parameters()]
            calls = 0
            def forward(bits: Any) -> Any:
                return model(bits, public, rounds=rounds)
            optimizer = make_optimizer(model, .001)
            train_step(model, x, y, SimpleNamespace(cipher='LEA', rounds=rounds), optimizer,
                       meter, device='cpu', forward=forward)
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
            assert any(bool(g.ne(0).any()) for g in grads)
            assert any(not torch.equal(a, b) for a, b in zip(
                before, model.parameters(), strict=True))
            model.eval()
            with torch.no_grad():
                expected = forward(x).clone()
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            identity = dict(method='card-m-pairs-src-v1', rounds=rounds, spec=SPEC.to_dict())
            decoded = decode_state(encode(identity, state), lambda: identity, state | fixed,
                                   fixed.keys())
            with torch.no_grad():
                next(model.parameters()).add_(1.)
            model.load_state_dict(decoded, strict=True)
            assert model is models[-1]
            assert all(torch.equal(model.state_dict()[k], v) for k, v in state.items())
            assert all(torch.equal(dict(model.named_buffers())[k], v) for k, v in fixed.items())
            with torch.no_grad():
                actual = forward(x)
            assert calls == 3 and actual.shape == (2, 1) and torch.equal(actual, expected)
            results.append(dict(rounds=rounds, parameters=sum(
                p.numel() for p in model.parameters()), original_object=True,
                exact_state=True, exact_output=True))
        assert counts == dict(models=2, calls=6, rows=12, updates=2)
        assert (meter.snapshot()['completed_optimizer_updates'],
                meter.snapshot()['completed_forward_rows']) == (2, 4)  # Eight via guarded calls.
        meter.check()
        print(json.dumps(dict(counts=counts, cases=results, bootstrap='fake technical bytes',
                              rss='not measured'), sort_keys=True))
    finally:
        sys.setprofile(None)
        active = False
        for hook in hooks:
            hook.remove()
