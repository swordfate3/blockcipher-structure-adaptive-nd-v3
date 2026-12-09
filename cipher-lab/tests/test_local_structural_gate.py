"""Prepared single CPU gate. Source freeze, claim and process supervision are parent-owned.

Run only the one science node in a fresh CPU0 process under the external 90s cap.
The cooperative seal observes audited Python effects. Native bootstrap is UNKNOWN.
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
from typing import Any, NoReturn, cast

import pytest

_CLAIMED = False
_ROOT_UNITS = ('roots', 'adams', 'calls', 'rows', 'backwards', 'updates')
_LIMITS = dict(roots=6, legacy=2, structural=4, shared=2, adams=6, calls=18, rows=72,
               backwards=6, updates=6, view_calls=128, view_pairs=1024)


class _PermissionDenied(BaseException):
    """Preserve denials through the production decoder and trainer."""


def _deny(*args: Any, **kwargs: Any) -> NoReturn:
    raise _PermissionDenied('LOCAL_STRUCTURAL_GATE_PERMISSION_DENIED')


def _sealed_event(event: str, args: tuple[Any, ...]) -> None:
    if (event in {'open', 'mmap.__new__', 'os.listdir', 'os.scandir', 'os.listdrives',
                  'os.listmounts', 'os.listvolumes', 'os.walk', 'os.fwalk', 'os.system',
                  'os.exec', 'os.posix_spawn', 'os.fork', 'os.forkpty', 'os.chdir',
                  'os.remove', 'os.rename', 'os.mkdir', 'os.rmdir', 'os.link', 'os.symlink',
                  'os.truncate', 'os.chmod', 'os.chown', 'os.utime', 'os.putenv', 'os.unsetenv'}
            or event.startswith(('subprocess.', 'socket.', 'fcntl.', 'ctypes.', 'shutil.'))
            or event == 'import' and str(args[0]).startswith('cipher_lab.ciphers')):
        _deny()


@pytest.mark.science
def test_local_structural_numeric_gate(monkeypatch: pytest.MonkeyPatch,
                                       request: pytest.FixtureRequest) -> None:
    global _CLAIMED
    assert not _CLAIMED
    _CLAIMED = True
    wall, cpu = time.monotonic(), time.process_time()
    assert request.node.nodeid == (
        'tests/test_local_structural_gate.py::test_local_structural_numeric_gate')
    assert len(request.session.items) == 1
    assert not request.config.pluginmanager.hasplugin('plugin_isolation')
    assert os.environ.get('LOCAL_STRUCTURAL_GATE') == 'parent-attempt-1'
    assert sys.flags.optimize == 0 and sys.dont_write_bytecode
    assert sys.getprofile() is None and sys.gettrace() is None
    assert os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD') == '1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert os.environ.get('OPENBLAS_MAIN_FREE') == '1'
    assert all(os.environ.get(f'{name}_NUM_THREADS') == '1'
               for name in ('OMP', 'MKL', 'OPENBLAS', 'RAYON'))
    assert os.sched_getaffinity(0) == {0}
    assert not os.environ.get('PYTEST_XDIST_WORKER') and not any(
        getattr(request.config.option, name, 0) for name in ('numprocesses', 'reruns', 'count'))
    # tests/conftest.py imports the inert guard module before the science node runs.
    assert not any(
        (name in ('torch', 'cipher_lab', 'cipher_lab_plugins')
         or name.startswith(('torch.', 'cipher_lab.', 'cipher_lab_plugins.')))
        and name not in {
            'cipher_lab_plugins',
            'cipher_lab_plugins.prediction_common',
            'cipher_lab_plugins.prediction_common.tests',
            'cipher_lab_plugins.prediction_common.tests.guards',
        }
        for name in sys.modules
    )

    with monkeypatch.context() as bootstrap:
        bootstrap.setattr(os, 'urandom', lambda n: bytes(n))
        bootstrap.setattr(random, '_urandom', lambda n: bytes(n))
        bootstrap.setattr(secrets, 'randbits', lambda n: 0)
        import numpy  # noqa: F401 -- legacy graph hashes use Tensor.numpy inside the seal.
        import torch
        import torch._dynamo  # noqa: F401 -- lazy optimizer and checkpoint dependency.
        import torch.utils.serialization.config  # noqa: F401 -- in-memory serialization.
        from cipher_lab_plugins.arx_pairs.config import (
            LOCAL_STRUCTURAL_MODES,
            PRESENT_TASK,
            SKINNY_TASK,
        )
        from cipher_lab_plugins.arx_pairs.local_structural import initialize_arm
        from cipher_lab_plugins.innovation1.checkpoint import encode
        from cipher_lab_plugins.innovation1.four_single.interleave_runtime import StructureCardM
        from cipher_lab_plugins.innovation1.four_single.models import FIXED_BUFFERS as LEGACY_FIXED
        from cipher_lab_plugins.innovation1.single_train.weights import decode_state
        from torch import Tensor, nn
        from torch.optim.optimizer import (
            register_optimizer_step_post_hook,
            register_optimizer_step_pre_hook,
        )

        import cipher_lab.execution as execution
        from cipher_lab.config import Policy
        from cipher_lab.models import local_structural as model_module
        from cipher_lab.models.local_structural import (
            FIXED_STRUCTURAL_BUFFERS,
            LocalStructural,
            gather_hidden,
        )
        from cipher_lab.models.shared_m import SharedM
        from cipher_lab.representations import public_views
        from cipher_lab.representations.input import public_backstep, validate_bits
        from cipher_lab.representations.structural_layout import (
            layout_identity,
            present_layout,
            skinny_layout,
            skinny_view,
        )
        from cipher_lab.representations.tasks import public_features
        from cipher_lab.training.steps import make_optimizer, train_step

        prior_threads = torch.get_num_threads()
        prior_rng = torch.get_rng_state().clone()
        prior_determinism = torch.are_deterministic_algorithms_enabled()
        prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    # Frozen test-only oracle from the opening representations/input.py at
    # 7282d511d26b2d2abb92422c02e579bd533869d9 (worktree source).
    # Function bytes before renaming, SHA256:
    # 5d5eee050cc473fdd57fad68661f455929c139c9f6f8456182bca7761967accc.
    def frozen_backstep(bits: torch.Tensor, rounds: int, *, pair_count: int = 4) -> torch.Tensor:
        """Map [B,pair_count,2,64] binary MSB0 input to the same shape/dtype/device.

        Only actual integer pair counts 1 and 4 are supported; the default remains 4.

        Apply inverse MixColumns and inverse ShiftRows, then XOR the public round constant.
        Inverse S-boxes apply ONLY to the lower half, where no key was injected.
        This is not full round decryption, and accepts no secret/sample metadata.
        """
        if type(pair_count) is not int or pair_count not in (1, 4):
            raise ValueError("SKINNY public pair_count must be 1 or 4")
        validate_bits(bits, pair_count=pair_count)
        if type(rounds) is not int or not 1 <= rounds <= 32:
            raise ValueError("SKINNY public rounds must be in 1..32")
        weights = torch.tensor([8, 4, 2, 1], device=bits.device)
        cells = (bits.reshape(bits.shape[0], pair_count, 2, 16, 4).long() * weights).sum(-1)
        c = cells.long()
        # Invert MC: output rows were (a^c^d, a, b^c, a^c).
        a = c[..., 4:8]
        third = c[..., 12:16] ^ a
        b = c[..., 8:12] ^ third
        d = c[..., :4] ^ c[..., 12:16]
        before_sr = torch.cat((a, b, third, d), dim=-1)
        s = before_sr[..., [0, 1, 2, 3, 5, 6, 7, 4, 10, 11, 8, 9, 15, 12, 13, 14]].clone()
        constant = 1
        for _ in range(rounds - 1):
            constant = ((constant << 1) & 63) ^ ((constant >> 5) & 1) ^ ((constant >> 4) & 1) ^ 1
        s[..., 0] ^= constant & 15
        s[..., 4] ^= constant >> 4
        s[..., 8] ^= 2
        inverse = torch.tensor([3, 4, 6, 8, 12, 10, 1, 14, 9, 2, 5, 7, 0, 11, 13, 15],
                               device=s.device)
        # Last-round key injection affects only the top half. Do NOT undo its S-boxes.
        s[..., 8:] = inverse[s[..., 8:]]
        shifts = torch.arange(3, -1, -1, device=bits.device)
        return (((s[..., None] >> shifts) & 1).reshape(bits.shape)).to(bits.dtype)

    attempted, completed = dict.fromkeys(_LIMITS, 0), dict.fromkeys(_LIMITS, 0)
    active = False
    phase, status = 'bootstrap', 'FAILED'
    current: nn.Module | None = None
    optimizer: torch.optim.Adam | None = None
    current_input: Tensor | None = None
    current_public: Tensor | None = None
    expected_public: Tensor | None = None
    current_rounds = 0
    meter: execution.Meter | None = None
    recompute_entries = fixed_rejections = 0
    hooks: list[Any] = []

    def budget() -> None:
        if not (0 <= time.monotonic() - wall < 90 and 0 <= time.process_time() - cpu < 90):
            _deny()

    def charge(unit: str, count: int = 1) -> None:
        budget()
        if attempted[unit] + count > _LIMITS[unit]:
            _deny()
        attempted[unit] += count

    def audit(event: str, args: tuple[Any, ...]) -> None:
        if active:
            _sealed_event(event, args)

    def checkpoint_stream(original: Callable[..., Any], *, saving: bool) -> Callable[..., Any]:
        def checked(*args: Any, **kwargs: Any) -> Any:
            index = int(saving)
            if phase != 'checkpoint' or len(args) <= index or type(args[index]) is not io.BytesIO:
                _deny()
            if not saving and kwargs != {'map_location': 'cpu', 'weights_only': True}:
                _deny()
            budget()
            return original(*args, **kwargs)
        return checked

    def cpu_accelerator(check_available: bool = False) -> None:
        # fork_rng queries even for disabled RNG preservation during checkpoint replay.
        if check_available is False and (phase == 'initialize' and not replaying
                                         or phase == 'train' and replaying):
            return None
        if check_available is True and phase == 'train':
            return None  # Checkpoint's default device selection and Adam's CPU health check.
        _deny()

    def metered_init(original: Callable[..., None], kind: str) -> Callable[..., None]:
        def checked(self: Any, *args: Any, **kwargs: Any) -> None:
            if phase != 'initialize':
                _deny()
            charge(kind)
            root = kind in ('legacy', 'structural')
            if root:
                charge('roots')
            original(self, *args, **kwargs)
            completed[kind] += 1
            if root:
                completed['roots'] += 1
        return checked

    def metered_view(original: Callable[..., Tensor]) -> Callable[..., Tensor]:
        def checked(bits: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            if phase not in ('reference', 'train', 'dev', 'postload') or bits.device.type != 'cpu':
                _deny()
            pairs = int(bits.shape[0] * bits.shape[1])
            charge('view_calls')
            charge('view_pairs', pairs)
            result = original(bits, *args, **kwargs)
            assert result.shape == bits.shape and result.device == bits.device
            assert result.dtype == bits.dtype and bool(((result == 0) | (result == 1)).all())
            completed['view_calls'] += 1
            completed['view_pairs'] += pairs
            return result
        return checked

    def metered_forward(original: Callable[..., Tensor]) -> Callable[..., Tensor]:
        def checked(self: StructureCardM | LocalStructural, bits: Tensor,
                    *args: Any, **kwargs: Any) -> Tensor:
            nonlocal current_public
            expected_phase = ('train', 'dev', 'postload')[attempted['calls'] % 3]
            if (self is not current or phase != expected_phase or bits is not current_input
                    or bits.shape != (4, 1, 2, 64) or bits.dtype != torch.float32
                    or bits.device.type != 'cpu' or self.training != (phase == 'train')
                    or torch.is_grad_enabled() != (phase == 'train')):
                _deny()
            if isinstance(self, StructureCardM):
                assert len(args) == 1 and isinstance(args[0], Tensor)
                assert (expected_public is not None and args[0].device == bits.device
                        and args[0].dtype == bits.dtype and torch.equal(args[0], expected_public))
                if current_public is None:
                    assert phase == 'train'
                    current_public = args[0]
                assert args[0] is current_public and kwargs == {'rounds': current_rounds}
            else:
                assert not args and not kwargs
            charge('calls')
            charge('rows', len(bits))
            before = attempted['view_calls']
            value = original(self, bits, *args, **kwargs)
            assert value.shape == (4, 1) and value.dtype == torch.float32
            assert value.device.type == 'cpu' and bool(value.isfinite().all())
            expected_views = int(isinstance(self, LocalStructural) or current_rounds == 8)
            assert completed['view_calls'] == before + expected_views
            completed['calls'] += 1
            completed['rows'] += len(bits)
            budget()
            return value
        return checked

    original_backward = cast(Callable[..., Any], torch.Tensor.backward)
    original_functional = torch.autograd.backward
    replaying = False
    pending_backward_loss: Tensor | None = None

    def functional_backward(*args: Any, **kwargs: Any) -> None:
        nonlocal pending_backward_loss
        # Tensor.backward delegates with four positional values and inputs=None.
        if (phase != 'train' or not replaying or pending_backward_loss is None
                or len(args) != 4 or args[0] is not pending_backward_loss
                or args[1] is not None or args[2] is not None or args[3] is not False
                or kwargs.keys() != {'inputs'} or kwargs['inputs'] is not None
                or sys._getframe(1).f_code is not original_backward.__code__):
            _deny()
        pending_backward_loss = None
        original_functional(*args, **kwargs)

    def backward(loss: Tensor, *args: Any, **kwargs: Any) -> Any:
        nonlocal replaying, pending_backward_loss
        if (phase != 'train' or replaying or args or kwargs or loss.ndim != 0
                or loss.device.type != 'cpu' or not loss.requires_grad
                or completed['calls'] != 3 * attempted['backwards'] + 1
                or attempted['backwards'] != completed['updates']):
            _deny()
        charge('backwards')
        replaying = True
        pending_backward_loss = loss
        try:
            result = original_backward(loss)
            if pending_backward_loss is not None:
                _deny()
        finally:
            pending_backward_loss = None
            replaying = False
        completed['backwards'] += 1
        budget()
        return result

    def step_pre(opt: torch.optim.Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if (phase != 'train' or opt is not optimizer or args != (opt,) or kwargs
                or completed['backwards'] != attempted['updates'] + 1):
            _deny()
        assert len(opt.param_groups) == 1
        group = opt.param_groups[0]
        assert (group['lr'], group['betas'], group['eps'], group['weight_decay'],
                group['amsgrad']) == (.001, (.9, .999), 1e-8, 0, False)
        assert not any(group[k] for k in ('capturable', 'differentiable', 'foreach', 'fused'))
        charge('updates')

    def step_post(opt: torch.optim.Optimizer, args: tuple[Any, ...],
                  kwargs: dict[str, Any]) -> None:
        assert opt is optimizer and completed['updates'] + 1 == attempted['updates']
        completed['updates'] += 1
        budget()

    def words_as_bits(words: tuple[int, ...], dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
        return torch.tensor([[(word >> s) & 1 for s in range(63, -1, -1)] for word in words],
                            dtype=dtype, device='cpu').reshape(shape)

    def score(forward: Callable[[Tensor], Tensor], value: Tensor, meter: execution.Meter) -> Tensor:
        meter.reserve('forward_rows', len(value))
        with torch.no_grad():
            logits = forward(value)
        meter.complete('forward_rows', len(value))
        return logits

    try:
        # Python's ZIP reader can look up this codec lazily during decode.
        assert b'x'.decode('cp437') == 'x'
        with monkeypatch.context() as seal:
            forbidden = (
                (os, ('urandom', 'getrandom', 'read', 'pread', 'readv', 'preadv', 'write',
                      'pwrite', 'writev', 'pwritev', 'sendfile', 'splice', 'copy_file_range',
                      'dup', 'dup2', 'pipe', 'pipe2', 'openpty', 'memfd_create', 'eventfd')),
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
                (torch.autograd, ('grad',)),
            )
            for owner, names in forbidden:
                for name in names:
                    if hasattr(owner, name):
                        seal.setattr(owner, name, _deny)
            seal.setattr(execution, 'production_rss_bytes', _deny)
            seal.setattr(torch.accelerator, 'current_accelerator', cpu_accelerator)
            for cls, kind in ((StructureCardM, 'legacy'), (LocalStructural, 'structural'),
                              (SharedM, 'shared'), (torch.optim.Adam, 'adams')):
                seal.setattr(cls, '__init__', metered_init(cls.__init__, kind))
            # Optimizer.__init__ may install a class-level wrapping method.
            seal.setattr(torch.optim.Adam, 'step', torch.optim.Adam.step)
            for cls in (StructureCardM, LocalStructural):
                seal.setattr(cls, 'forward', metered_forward(cls.forward))
            compiled = metered_view(public_views.apply_compiled_view)
            oracle = metered_view(frozen_backstep)
            seal.setattr(public_views, 'apply_compiled_view', compiled)
            seal.setattr(model_module, 'apply_compiled_view', compiled)
            seal.setattr(torch.Tensor, 'backward', backward)
            seal.setattr(torch.autograd, 'backward', functional_backward)
            seal.setattr(torch, 'save', checkpoint_stream(torch.save, saving=True))
            seal.setattr(torch, 'load', checkpoint_stream(torch.load, saving=False))
            hooks.append(register_optimizer_step_pre_hook(step_pre))
            hooks.append(register_optimizer_step_post_hook(step_post))
            sys.addaudithook(audit)
            active = True
            assert not any(name.startswith('cipher_lab.ciphers') for name in sys.modules)
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            assert torch.get_num_threads() == 1 and torch.get_default_dtype() == torch.float32

            phase = 'reference'
            patterns = (0, 0x0123456789ABCDEF, 0xFEDCBA9876543210, 0xFFFFFFFFFFFFFFFF,
                        0x334722A009AB701F, 0x7A8012C33294B5DA, 0xD03000A978DF70F1)
            for pair_count in (1, 4):
                shape = (2, pair_count, 2, 64)
                for rounds in (1, 8, 16, 32):
                    for dtype in (torch.bool, torch.uint8, torch.float32):
                        for pattern in range(2):
                            words = tuple(patterns[(i + 3 * pattern) % len(patterns)]
                                          for i in range(4 * pair_count))
                            x = words_as_bits(words, dtype, shape)
                            pristine = x.clone()
                            expected = oracle(x, rounds, pair_count=pair_count)
                            actual = (public_backstep(x, rounds, pair_count=pair_count)
                                      if pattern == 0 else public_views.apply_public_view(
                                          x, skinny_view(rounds), pair_count=pair_count))
                            assert torch.equal(actual, expected) and torch.equal(pristine, x)
            assert completed['view_calls'] == 96 and completed['view_pairs'] == 480
            # Explicit r8 literal and shared precompiled descriptor path.
            x = words_as_bits((0, 0x0123456789ABCDEF), torch.float32, (1, 1, 2, 64))
            expected = words_as_bits((0xB000300063333333, 0xF567223059990000), torch.float32,
                                     (1, 1, 2, 64))
            assert torch.equal(public_views.apply_public_view(x, skinny_view(8)), expected)
            assert torch.equal(compiled(x, public_views.compile_view(skinny_view(8))), expected)

            hidden = torch.arange(1, 129, dtype=torch.float32).reshape(1, 2, 64)
            word, structure = present_layout().word, skinny_layout().structure
            gathered = gather_hidden(hidden, torch.tensor(word), torch.tensor(structure))
            literal = torch.tensor([[[0 if src == 64 else 1 + 64 * c + src for src in eye]
                                     for table in (word, structure) for c in range(2)
                                     for eye in zip(*table, strict=True)]], dtype=torch.float32)
            assert gathered.shape == (1, 36, 64) and torch.equal(gathered, literal)
            # Explicit destination at old column boundary, with channel-then-slot order.
            assert gathered[0, 18:27, 49].tolist() == [33, 34, 35, 49, 50, 51, 5, 6, 7]

            # Four independent pairs for the old four computation slots. Post-load
            # uses the same artificial DEV values to verify exact restored logits.
            train = words_as_bits((*patterns, 0xC3D5E7F010203040), torch.float32, (4, 1, 2, 64))
            dev = train.roll(1, dims=-1)
            labels = torch.tensor([[0.], [1.], [1.], [0.]], dtype=torch.float32)
            meter = execution.Meter(Policy(2, 90., 90., '2099-01-01T00:00:00Z',
                                           0, 0, 0, 0, 6, 72), execution.Clocks(), lambda: 0)
            for task, layout in ((PRESENT_TASK, present_layout()), (SKINNY_TASK, skinny_layout())):
                wrong = (present_layout(miswired=True) if task.cipher == 'PRESENT'
                         else skinny_layout(task.rounds, miswired=True))
                phase = 'initialize'
                assembled = tuple(initialize_arm(mode, task, 26111741)
                                  for mode in LOCAL_STRUCTURAL_MODES)
                roots = tuple(root for root, _, _ in assembled)
                legacy, b, c = roots
                assert isinstance(legacy, StructureCardM)
                assert isinstance(b, LocalStructural) and isinstance(c, LocalStructural)
                with torch.device('cpu'):
                    optimizers = tuple(make_optimizer(root, .001) for root in roots)
                assert [sum(p.numel() for p in root.parameters()) for root in roots] == [
                    1_087_509, 1_103_841, 1_103_841]
                assert len({id(opt) for opt in optimizers}) == 3
                all_params = [p for root in roots for p in root.parameters()]
                assert len({p.data_ptr() for p in all_params}) == len(all_params)
                assert dict(b.named_parameters()).keys() == dict(c.named_parameters()).keys()
                assert all(torch.equal(p, q) for p, q in zip(b.parameters(), c.parameters(),
                                                            strict=True))
                buffers_b, buffers_c = dict(b.named_buffers()), dict(c.named_buffers())
                assert buffers_b.keys() == buffers_c.keys() == FIXED_STRUCTURAL_BUFFERS
                bool_buffers = {'view_mix_masks', 'view_substitution_mask'}
                for name in FIXED_STRUCTURAL_BUFFERS:
                    dtype = torch.bool if name in bool_buffers else torch.long
                    assert buffers_b[name].dtype == buffers_c[name].dtype == dtype
                    same = torch.equal(buffers_b[name], buffers_c[name])
                    assert same is (name != 'structure_indices')
                assert torch.equal(b.view_mix_sources == 16, ~b.view_mix_masks)

                arms = zip(assembled, optimizers, strict=True)
                for arm, ((root, forward, graph), opt) in enumerate(arms):
                    current, optimizer = root, opt
                    current_rounds = task.rounds
                    current_public = None
                    expected_public = torch.tensor(public_features(task.cipher),
                                                   dtype=torch.float32)
                    expected_layout = layout_identity(wrong if arm == 2 else layout)
                    assert graph['layout'] == expected_layout
                    assert graph['mode'] == LOCAL_STRUCTURAL_MODES[arm]
                    assert graph['parameter_count'] == sum(p.numel() for p in root.parameters())
                    assert graph['task']['cipher'] == task.cipher
                    assert graph['task']['rounds'] == task.rounds
                    assert (forward is root) is (arm != 0)

                    params = dict(root.named_parameters())
                    buffers = dict(root.named_buffers())
                    fixed = (LEGACY_FIXED | StructureCardM.extra_fixed_buffers if arm == 0
                             else FIXED_STRUCTURAL_BUFFERS)
                    assert buffers.keys() == fixed
                    trusted = {name: value.detach().cpu().clone()
                               for name, value in buffers.items()}
                    entries: dict[tuple[int, str], int] = {}

                    def entered(index: int) -> Callable[..., None]:
                        def pre(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
                            nonlocal recompute_entries
                            budget()
                            key = index, 'replay' if replaying else phase
                            entries[key] = entries.get(key, 0) + 1
                            assert entries[key] == 1
                            if replaying:
                                recompute_entries += 1
                        return pre

                    if isinstance(root, LocalStructural):
                        for index, block in enumerate(root.blocks):
                            assert isinstance(block, model_module._Block)
                            hooks.append(block.structure.register_forward_pre_hook(entered(index)))

                    phase, current_input = 'train', train
                    before = {k: p.detach().clone() for k, p in params.items()}
                    assert train_step(root, train, labels, task, opt, meter, forward=forward) >= 0.
                    assert any(not torch.equal(p, before[k]) for k, p in params.items())
                    assert opt.state and all(s['step'].item() == 1 for s in opt.state.values())
                    if isinstance(root, LocalStructural):
                        assert entries == {(i, stage): 1 for i in range(5)
                                           for stage in ('train', 'replay')}
                        for i in (0, 4):
                            block = root.blocks[i]
                            assert isinstance(block, model_module._Block)
                            for branch in (block.local, block.structure):
                                grads = [p.grad for p in branch.parameters()]
                                assert all(g is not None and bool(g.isfinite().all())
                                           for g in grads)
                                assert any(g is not None and bool(g.ne(0).any()) for g in grads)
                    assert all(torch.equal(v, trusted[k]) for k, v in buffers.items())
                    phase, current_input = 'dev', dev
                    root.eval()
                    dev_logits = score(forward, dev, meter)
                    phase = 'checkpoint'
                    saved = {k: v.detach().cpu().clone() for k, v in root.state_dict().items()}
                    template = saved | trusted
                    metadata = dict(schema=1, artificial=True, task=task.cipher, arm=arm,
                                    layout=expected_layout, graph_sha256=graph['sha256'])
                    decoded = decode_state(encode(metadata, saved), lambda: metadata,
                                           template, fixed)
                    assert all(torch.equal(t, saved[k]) for k, t in decoded.items())
                    for name in sorted(fixed):
                        value = saved[name].clone()
                        value.reshape(-1)[0] ^= 1 if value.dtype != torch.bool else True
                        assert not torch.equal(value, trusted[name])
                        with pytest.raises(ValueError, match='^CHECKPOINT_INVALID$'):
                            decode_state(encode(metadata, saved | {name: value}), lambda: metadata,
                                         template, fixed)
                        fixed_rejections += 1
                    with torch.no_grad():
                        for p in params.values():
                            p.add_(1)
                    assert all(not torch.equal(p, saved[k]) for k, p in params.items())
                    incompatible = root.load_state_dict(decoded, strict=True)
                    assert not incompatible.missing_keys and not incompatible.unexpected_keys
                    assert all(v is params[k] for k, v in root.named_parameters())
                    assert all(v is buffers[k] for k, v in root.named_buffers())
                    assert all(torch.equal(v, saved[k]) for k, v in root.state_dict().items())
                    root.eval().requires_grad_(False)
                    assert all(not p.requires_grad for p in root.parameters())
                    phase = 'postload'
                    assert torch.equal(score(forward, dev, meter), dev_logits)
                    if isinstance(root, LocalStructural):
                        assert entries == {(i, stage): 1 for i in range(5)
                                           for stage in ('train', 'replay', 'dev', 'postload')}
                    assert all(torch.equal(v, saved[k]) for k, v in root.state_dict().items())
                    budget()
            # 96/480 oracle grid + 2/2 r8 literals + 15/60 model-internal views.
            assert attempted == completed == (_LIMITS | {'view_calls': 113, 'view_pairs': 542})
            assert fixed_rejections == 42
            assert recompute_entries == 20
            snapshot = meter.snapshot()
            units = ('optimizer_updates', 'forward_rows', 'real_blocks', 'null_words')
            for prefix in ('attempted', 'completed'):
                assert [snapshot[f'{prefix}_{k}'] for k in units] == [6, 72, 0, 0]
            budget()
            status = 'PASS'
    finally:
        active = False
        for hook in hooks:
            hook.remove()
        torch.set_rng_state(prior_rng)
        torch.use_deterministic_algorithms(prior_determinism, warn_only=prior_warn_only)
        torch.set_num_threads(prior_threads)
        snapshot = {} if meter is None else meter.snapshot()
        print(json.dumps(dict(
            status=status, phase=phase, attempted={k: attempted[k] for k in _ROOT_UNITS},
            completed={k: completed[k] for k in _ROOT_UNITS},
            meter={k: v for k, v in snapshot.items() if k.startswith(('attempted_', 'completed_'))},
            view_calls=attempted['view_calls'], view_pairs=attempted['view_pairs'],
            fixed_rejections=fixed_rejections, recompute_entries=recompute_entries,
            wall_seconds=time.monotonic() - wall, cpu_seconds=time.process_time() - cpu,
            synthetic=True, native_effects='UNKNOWN', rss='NOT_MEASURED'), sort_keys=True))
