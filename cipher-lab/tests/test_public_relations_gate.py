"""PREPARED, NOT EXECUTED: sole parent-owned one-shot artificial CPU gate.

Three independent roots A/B/C; B/C each compose one WordResNet (three internal
WordResNet constructions total, NOT five independent models). Three Adams and
updates, eleven root calls/twenty-two rows. No extra reload/template model/call.
60s cooperative wall/CPU checks, not OS isolation or an RSS measurement. Torch
technical bootstrap uses fake Python bytes; native import effects are UNKNOWN.
"""
from __future__ import annotations

import json
import os
import random
import secrets
import sys
import time
from collections.abc import Callable
from typing import Any, cast

import pytest

_CLAIMED = False


class _PermissionDenied(BaseException):
    """Abort the gate, bypassing decoder except Exception and expected ValueError."""


@pytest.mark.science
def test_public_relations_numeric_gate(monkeypatch: pytest.MonkeyPatch,
                                       request: pytest.FixtureRequest) -> None:
    global _CLAIMED
    assert not _CLAIMED, 'Claim consumed on admission/failure too; parent must never retry'
    _CLAIMED = True
    assert request.node.nodeid == (
        'tests/test_public_relations_gate.py::test_public_relations_numeric_gate')
    assert len(request.session.items) == 1
    assert not request.config.pluginmanager.hasplugin('plugin_isolation')
    assert os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD') == '1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sys.dont_write_bytecode
    assert os.environ.get('OPENBLAS_MAIN_FREE') == '1'
    assert not os.environ.get('PYTEST_XDIST_WORKER')
    assert not any(getattr(request.config.option, name, 0)
                   for name in ('numprocesses', 'reruns', 'count'))
    assert 'torch' not in sys.modules
    start_wall, start_cpu = time.monotonic(), time.process_time()
    counts = dict(models=0, adams=0, calls=0, rows=0, backwards=0, updates=0)
    completed = dict(counts)
    backbone_constructions = 0
    hooks: list[Any] = []
    audit_active = False
    current: Any = None
    current_optimizer: Any = None
    phase = 'bootstrap'

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise _PermissionDenied('PUBLIC_RELATIONS_GATE_PERMISSION_DENIED')

    def budget() -> None:
        assert 0 <= time.monotonic() - start_wall < 60
        assert 0 <= time.process_time() - start_cpu < 60

    def audit(event: str, args: Any) -> None:
        if not audit_active:
            return
        if event == 'import' and str(args[0]).startswith('cipher_lab.ciphers'):
            deny()
        if event == 'open':
            path = os.fsdecode(args[0]) if isinstance(args[0], (str, bytes)) else ''
            if (path.startswith(('/proc/', '/sys/'))
                    or path in ('/dev/random', '/dev/urandom', '/dev/nvidiactl')
                    or path.lower().endswith(('.npz', '.npy', '.pt', '.pth'))):
                deny()  # In-memory BytesIO checkpoint codec remains permitted.

    # Technical initialization BEFORE the numeric seal: no model/Adam/forward.
    with monkeypatch.context() as bootstrap:
        bootstrap.setattr(os, 'urandom', lambda n: bytes(n))
        bootstrap.setattr(random, '_urandom', lambda n: bytes(n))
        bootstrap.setattr(secrets, 'randbits', lambda n: 0)
        import torch
        import torch._dynamo  # noqa: F401 -- initialize Adam's lazy technical dependency.
        from cipher_lab_plugins.innovation1.checkpoint import encode
        from cipher_lab_plugins.innovation1.single_train.weights import decode_state
        from torch import nn

        import cipher_lab.execution as execution
        from cipher_lab.models.dedicated.speck_resnet import WordResNet
        from cipher_lab.models.public_relations_resnet import (
            FIXED_RELATION_BUFFERS,
            RelationResNet,
        )
        from cipher_lab.representations.public_relations import compile_relations, speck_program

        previous_threads = torch.get_num_threads()
        previous_determinism = torch.are_deterministic_algorithms_enabled()
        previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        previous_rng = torch.get_rng_state().clone()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    budget()
    assert not any(name.startswith('cipher_lab.ciphers') for name in sys.modules)
    original_backbone_init = WordResNet.__init__
    original_adam_init = torch.optim.Adam.__init__
    original_step = cast(Callable[..., Any], torch.optim.Adam.step)
    original_backward = cast(Callable[..., Any], torch.Tensor.backward)

    def backbone_init(self: Any, *, block_words: int = 2) -> None:
        nonlocal backbone_constructions
        assert phase == 'initialize' and backbone_constructions < 3
        backbone_constructions += 1
        original_backbone_init(self, block_words=block_words)

    def adam_init(self: Any, *args: Any, **kwargs: Any) -> None:
        budget()
        assert phase == 'initialize' and counts['adams'] < 3
        counts['adams'] += 1
        original_adam_init(self, *args, **kwargs)
        completed['adams'] += 1

    def step(self: Any, *args: Any, **kwargs: Any) -> Any:
        budget()
        assert self is current_optimizer and phase == 'train' and not args and not kwargs
        assert counts['updates'] < 3 and completed['backwards'] == counts['updates'] + 1
        counts['updates'] += 1
        result = original_step(self)
        completed['updates'] += 1
        budget()
        return result

    def backward(self: Any, *args: Any, **kwargs: Any) -> Any:
        assert phase == 'train' and counts['backwards'] < 3 and not args and not kwargs
        counts['backwards'] += 1
        result = original_backward(self)
        completed['backwards'] += 1
        return result

    def root_pre(module: Any, args: Any) -> None:
        budget()
        assert module is current and len(args) == 1 and args[0] is x
        assert counts['calls'] < 11 and counts['rows'] + 2 <= 22
        assert args[0].shape == (2, 1, 2, 64) and args[0].dtype == torch.float32
        assert args[0].device.type == 'cpu'
        assert module.training is (phase == 'train')
        assert torch.is_grad_enabled() is (phase == 'train')
        counts['calls'] += 1
        counts['rows'] += 2

    def root_post(module: Any, args: Any, output: Any) -> None:
        assert output.shape == (2, 1) and bool(torch.isfinite(output).all())
        completed['calls'] += 1
        completed['rows'] += 2
        budget()

    try:
        for owner, names in ((os, ('urandom', 'getrandom')),
                             (random, ('SystemRandom', '_urandom')),
                             (secrets, ('SystemRandom', 'token_bytes', 'token_hex', 'token_urlsafe',
                                        'randbits', 'randbelow', 'choice')),
                             (torch.cuda, ('is_available', 'init', '_lazy_init'))):
            for name in names:
                if hasattr(owner, name):
                    monkeypatch.setattr(owner, name, deny)
        monkeypatch.setattr(execution, 'production_rss_bytes', deny)
        # CPU Adam health check, not a CUDA availability probe.
        monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kw: None)
        monkeypatch.setattr(WordResNet, '__init__', backbone_init)
        monkeypatch.setattr(torch.optim.Adam, '__init__', adam_init)
        monkeypatch.setattr(torch.optim.Adam, 'step', step)
        monkeypatch.setattr(torch.Tensor, 'backward', backward)
        sys.addaudithook(audit)
        audit_active = True
        phase = 'sealed'
        assert torch.get_num_threads() == 1 and torch.get_default_dtype() == torch.float32
        x = torch.tensor([[[[0., 1.] * 32, [1., 0.] * 32]],
                          [[[1., 0.] * 32, [0., 1.] * 32]]], dtype=torch.float32, device='cpu')
        y = torch.tensor([[0.], [1.]], dtype=torch.float32, device='cpu')
        input_before = x.clone()
        roots: list[Any] = []
        optimizers: list[Any] = []
        phase = 'initialize'
        with torch.device('cpu'):
            for kind in ('raw', 'relation', 'miswired'):
                counts['models'] += 1  # Independent ROOTS, not nested nn.Modules.
                torch.default_generator.manual_seed(26111741)
                root = (WordResNet(block_words=2) if kind == 'raw' else RelationResNet(
                    compile_relations(speck_program(), miswired=kind == 'miswired')))
                roots.append(root)
                completed['models'] += 1
                hooks.append(root.register_forward_pre_hook(root_pre))
                hooks.append(root.register_forward_hook(root_post))
                optimizers.append(torch.optim.Adam(root.parameters(), lr=.001, betas=(.9, .999),
                                                   eps=1e-8, weight_decay=0, foreach=False,
                                                   fused=False))
        a, b, c = roots
        assert backbone_constructions == 3
        assert [sum(p.numel() for p in root.parameters()) for root in roots] == [
            85_025, 86_017, 86_017]
        initial_raw = {k: v.clone() for k, v in a.state_dict().items()}
        for root in (b, c):
            assert root.backbone.state_dict().keys() == initial_raw.keys()
            assert all(torch.equal(v, initial_raw[k])
                       for k, v in root.backbone.state_dict().items())
            assert set(dict(root.named_buffers())) == (
                {f'backbone.{name}' for name, _ in a.named_buffers()} | FIXED_RELATION_BUFFERS)
            assert not bool(root.projection.weight.any())
        assert all(torch.equal(p, dict(c.named_parameters())[name])
                   for name, p in b.named_parameters())
        assert len(dict(a.named_buffers())) == 24
        for root in roots:
            assert all(p.dtype == torch.float32 and p.device.type == 'cpu' and p.requires_grad
                       for p in root.parameters())
            backbone = root if root is a else root.backbone
            for name, buffer in backbone.named_buffers():
                assert bool(buffer.eq(1 if name.endswith('running_var') else 0).all())
        # Only two extra calls: zero-projection A/B equality before any update.
        phase = 'initial_eval'
        initial_outputs = []
        with torch.no_grad():
            for root in (a, b):
                current = root
                root.eval()
                initial_outputs.append(root(x).clone())
        assert torch.equal(*initial_outputs)
        for index, (root, optimizer) in enumerate(zip(roots, optimizers, strict=True)):
            current, current_optimizer = root, optimizer
            parameter_objects = dict(root.named_parameters())
            buffer_objects = dict(root.named_buffers())
            before = {name: p.detach().clone() for name, p in parameter_objects.items()}
            buffers_before = {name: v.clone() for name, v in buffer_objects.items()}
            fixed = frozenset() if root is a else FIXED_RELATION_BUFFERS
            bn = set(buffer_objects) - fixed
            assert len(bn) == 24
            assert all(p is q for p, q in zip(optimizer.param_groups[0]['params'],
                                             root.parameters(), strict=True))
            phase = 'train'
            root.train()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(root(x), y)
            cast(Callable[..., Any], loss.backward)()
            assert all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                       for p in root.parameters())
            backbone = root if root is a else root.backbone
            assert any(p.grad is not None and bool(p.grad.ne(0).any())
                       for p in backbone.parameters())
            if root is not a:
                assert bool(root.projection.weight.grad.ne(0).any())
                assert all(bool(p.grad.eq(0).all()) for p in root.messages.parameters())
            torch.nn.utils.clip_grad_norm_(root.parameters(), 1.)
            optimizer.step()
            if root is not a:
                assert not torch.equal(root.projection.weight, before['projection.weight'])
            assert all(bool(torch.isfinite(p).all()) for p in root.parameters())
            assert any(not torch.equal(p, before[name]) for name, p in parameter_objects.items())
            assert len(optimizer.state) == len(parameter_objects)
            assert all(slots['step'].item() == 1 for slots in optimizer.state.values())
            assert all(torch.equal(buffer_objects[name], buffers_before[name]) for name in fixed)
            assert all(torch.equal(buffer_objects[name], buffers_before[name] + 1)
                       for name in bn if name.endswith('num_batches_tracked'))
            assert any(not torch.equal(buffer_objects[name], buffers_before[name]) for name in bn
                       if not name.endswith('num_batches_tracked'))
            root.eval()
            phase = 'dev'
            with torch.no_grad():
                dev = root(x).clone()
            saved = {name: v.detach().clone() for name, v in root.state_dict().items()}
            identity = dict(schema=1, synthetic=True, arm=index,
                            model=dict(kind='raw') if root is a else root.metadata())
            raw = encode(identity, saved)
            assert len(raw) < 16 * 1024**2
            decoded = decode_state(raw, lambda: identity, saved, fixed)
            assert all(torch.equal(decoded[name], v) for name, v in saved.items())
            for name in fixed:
                tampered = dict(saved)
                tampered[name] = saved[name] + 1
                with pytest.raises(ValueError, match='CHECKPOINT_INVALID'):
                    decode_state(encode(identity, tampered), lambda: identity, saved, fixed)
            # Poison every parameter and all 24 BN buffers, never the fixed topology.
            with torch.no_grad():
                for name, value in root.state_dict().items():
                    if name not in fixed:
                        value.add_(1)
            assert all(not torch.equal(v, saved[k]) for k, v in root.state_dict().items()
                       if k not in fixed)
            saved = decoded
            incompatible = root.load_state_dict(saved, strict=True)
            assert not incompatible.missing_keys and not incompatible.unexpected_keys
            assert all(p is parameter_objects[name] for name, p in root.named_parameters())
            assert all(v is buffer_objects[name] for name, v in root.named_buffers())
            assert all(torch.equal(v, saved[name]) for name, v in root.state_dict().items())
            phase = 'test'
            with torch.no_grad():
                test = root(x)  # Third regular call doubles as post-reload equality check.
            assert torch.equal(test, dev) and torch.equal(x, input_before)
            assert all(torch.equal(v, saved[name]) for name, v in root.state_dict().items())
            budget()
        assert counts == dict(models=3, adams=3, calls=11, rows=22, backwards=3, updates=3)
        assert completed == counts and backbone_constructions == 3
        print(json.dumps(dict(counts=counts, completed=completed, synthetic=True,
                              independent_roots=3, composed_word_resnet_constructors=3,
                              parameters=[85_025, 86_017, 86_017], fixed_buffers_per_relation=5,
                              mutable_bn_per_model=24, strict_reload_original_objects=True,
                              real_cipher_blocks=0, null_words=0, rss='NOT_MEASURED',
                              bootstrap='fake Python bytes; native effects UNKNOWN'),
                         sort_keys=True))
    finally:
        audit_active = False  # Permanent audit hook becomes inert even after failure.
        for hook in hooks:
            hook.remove()
        torch.set_rng_state(previous_rng)
        torch.use_deterministic_algorithms(previous_determinism, warn_only=previous_warn_only)
        torch.set_num_threads(previous_threads)
        monkeypatch.undo()
