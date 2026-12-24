"""Source-only preparation contracts. Never import/execute the numerical gate."""
from __future__ import annotations

import ast
from pathlib import Path

GATE = Path(__file__).with_name('test_skinny_backstep_gate.py')


def source_tree() -> tuple[str, ast.Module]:
    assert GATE.is_file(), 'PREPARED gate source is missing (not a numerical RED)'
    source = GATE.read_text(encoding='utf-8')
    return source, ast.parse(source, filename=str(GATE))


def function(tree: ast.AST, name: str) -> ast.FunctionDef:
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, name
    return found[0]


def calls(tree: ast.AST, name: str) -> list[ast.Call]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and ast.unparse(n.func) == name]


def fragments(tree: ast.AST, *expected: str) -> None:
    # Normalize AST, not comments/whitespace: each fragment must be executable syntax.
    actual = {ast.dump(n, include_attributes=False) for n in ast.walk(tree)}
    for text in expected:
        statement = ast.parse(text).body[0]
        node: ast.AST = statement.value if isinstance(statement, ast.Expr) else statement
        assert ast.dump(node, include_attributes=False) in actual, text


def test_missing_source_is_assertion_and_collection_is_inert() -> None:
    _, tree = source_tree()
    assert all(isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef,
                              ast.Expr)) for n in tree.body)
    assert all(isinstance(n.value, ast.Constant) for n in tree.body if isinstance(n, ast.Expr))
    assert not any(isinstance(n, ast.Call) for statement in tree.body
                   if not isinstance(statement, ast.FunctionDef) for n in ast.walk(statement))
    tests = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name.startswith('test_')]
    assert [n.name for n in tests] == ['test_skinny_backstep_numeric_gate']
    assert [ast.unparse(d) for d in tests[0].decorator_list] == ['pytest.mark.science']
    imports = [n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imports += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not any(n.startswith(('test_', 'cipher_lab.ciphers')) for n in imports)
    assert not any(n in ('importlib', 'runpy', 'subprocess') for n in imports)


def test_admission_is_once_exact_parent_before_dependencies() -> None:
    _, tree = source_tree()
    gate = function(tree, 'test_skinny_backstep_numeric_gate')
    claim = next(n for n in gate.body if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == '_CLAIMED')
    dependencies = [n for n in ast.walk(gate) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert dependencies and claim.lineno < min(n.lineno for n in dependencies)
    env_check = next((n for n in gate.body if isinstance(n, ast.Assert)
                      and ast.unparse(n.test) == "os.environ.get('OPENBLAS_MAIN_FREE') == '1'"),
                     None)
    assert env_check is not None, 'launcher must explicitly set OPENBLAS_MAIN_FREE=1'
    assert claim.lineno < env_check.lineno < calls(gate, 'sys.addaudithook')[0].lineno
    assert env_check.lineno < min(n.lineno for n in dependencies)
    fragments(gate, "assert not _CLAIMED, 'Gate already claimed, including failed "
              "admission/dependencies'", '_CLAIMED = True',
              "assert request.node.nodeid == 'tests/test_skinny_backstep_gate.py::"
              'test_skinny_backstep_numeric_gate\'',
              'assert len(request.session.items) == 1',
              "assert not request.config.pluginmanager.hasplugin('plugin_isolation')",
              "assert os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD') == '1'",
              "assert not os.environ.get('PYTEST_XDIST_WORKER')",
              'assert sys.getprofile() is None and sys.gettrace() is None',
              "assert not any(name == 'torch' or name.startswith('cipher_lab.') "
              'for name in sys.modules)')
    source = ast.unparse(gate)
    assert all(repr(n) in source for n in ('numprocesses', 'reruns', 'count'))


def test_one_original_network_optimizer_core_step_and_three_bound_forwards() -> None:
    _, tree = source_tree()
    assert len(calls(tree, 'WordResNet')) == len(calls(tree, 'initialized_network')) == 1
    assert len(calls(tree, 'make_optimizer')) == len(calls(tree, 'train_step')) == 1
    fragments(tree, 'WordResNet(block_words=2)',
              'assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 85025')
    step = calls(tree, 'train_step')[0]
    assert {kw.arg: ast.unparse(kw.value) for kw in step.keywords} == {
        'forward': 'forward', 'device': "'cpu'"}
    forward = function(tree, 'forward')
    assert len(calls(forward, 'public_backstep')) == len(calls(forward, 'bound_model')) == 1
    assert len(calls(tree, 'forward')) == 2  # train_step owns the third closure invocation.
    fragments(function(tree, 'module_pre'), "assert counts['calls'] < 3",
              "counts['calls'] += 1", "counts['rows'] += 2",
              "assert phase == ('train', 'postupdate', 'postreload')[counts['calls']]",
              "assert args[0] is transformed", "assert module.training is (phase == 'train')")
    fragments(function(tree, 'backward'), "assert counts['backwards'] == 0",
              "counts['backwards'] += 1", "completed['backwards'] += 1")
    fragments(function(tree, 'step_pre'),
              "assert opt is optimizer and phase == 'train' and counts['updates'] == 0",
              "assert completed['backwards'] == 1", "counts['updates'] += 1")
    fragments(function(tree, 'profile'),
              "assert counts['models'] == 0 and phase == 'initialize'",
              "assert counts['adams'] == 0 and phase == 'initialize' and model is not None",
              "assert root_entries < 3 and root_entries + 1 == counts['calls']",
              'assert autograd_entries == 0')
    fragments(tree,
              'assert counts == dict(models=1, adams=1, closures=3, calls=3, rows=6, '
              'backwards=1, updates=1, transforms=4, pairs=14)',
              'assert completed == dict(models=1, adams=1, closures=3, calls=3, rows=6, '
              'backwards=1, updates=1, transforms=4, pairs=14)')


def test_reference_then_exact_three_public_transforms_and_known_msb0_vectors() -> None:
    _, tree = source_tree()
    # Two source callsites: default-four reference once, pair-one inside capped closure.
    transform = calls(tree, 'public_backstep')
    assert len(transform) == 2
    assert not transform[0].keywords or not transform[1].keywords
    assert sorted([[(k.arg, ast.unparse(k.value)) for k in n.keywords]
                   for n in transform]) == [[], [('pair_count', '1')]]
    fragments(tree, 'public_words = (0, 0x0123456789abcdef)',
              'expected_words = (0xb000300063333333, 0xf567223059990000)',
              '[(word >> shift) & 1 for shift in range(63, -1, -1)]',
              'reference_input = x.repeat(1, 4, 1, 1)',
              'reference = public_backstep(reference_input, 8)',
              'assert torch.equal(reference, known.repeat(1, 4, 1, 1))',
              'assert torch.equal(reference_input, reference_before)',
              'assert torch.equal(transformed, reference[:, :1])',
              'assert torch.equal(value, input_before)',
              'transformed = public_backstep(value, 8, pair_count=1)')
    fragments(function(tree, 'forward'), "assert counts['closures'] < 3",
              'assert bound_model is original_object and value is x and not closure_active',
              "counts['closures'] += 1", "completed['closures'] += 1")
    gate = function(tree, 'test_skinny_backstep_numeric_gate')
    assert calls(tree, 'initialized_network')[0].lineno > max(n.lineno for n in transform
                                                          if not n.keywords)
    assert len(calls(gate, 'original_backward')) == 1
    profile = function(tree, 'profile')
    # Inspect the actual profile branch; arithmetic/cipher algorithms may not be copied here.
    branches = [n for n in ast.walk(profile) if isinstance(n, ast.If)
                and ast.unparse(n.test) == 'frame.f_code is public_backstep.__code__']
    assert len(branches) == 1
    fragments(branches[0], "assert counts['transforms'] < 4",
              "assert pair_count == (4 if index == 0 else 1)",
              "assert phase == ('reference', 'train', 'postupdate', 'postreload')[index]",
              "counts['pairs'] += 2 * pair_count", "counts['transforms'] += 1")
    assert transform[0].lineno != transform[1].lineno
    source = ast.unparse(tree)
    assert not any(word in source for word in ('inverse_sbox', 'before_sr', 'MixColumns'))


def test_postupdate_codec_all_bn_state_original_objects_and_output() -> None:
    _, tree = source_tree()
    assert len(calls(tree, 'encode')) == len(calls(tree, 'decode_state')) == 1
    fragments(tree, 'assert len(buffer_objects) == 24',
              'decoded = decode_state(raw, lambda: identity, state, ())',
              'incompatible = model.load_state_dict(decoded, strict=True)',
              'assert model is original_object and optimizer is original_optimizer',
              'assert all(p is parameter_objects[k] for k, p in model.named_parameters())',
              'assert all(b is buffer_objects[k] for k, b in model.named_buffers())',
              'assert torch.equal(actual, expected)',
              'for value in model.state_dict().values():\n value.add_(1)',
              'assert all(not torch.equal(value, state[k]) '
              'for k, value in model.state_dict().items())',
              "assert all(slots['step'].item() == 1 for slots in optimizer.state.values())",
              'assert any(not torch.equal(before[k], p) for k, p in model.named_parameters())',
              'assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads)',
              'assert torch.equal(buffer, initial_buffers[name] + 1)',
              'assert decoded.keys() == state.keys()',
              'assert all(torch.equal(decoded[k], value) and decoded[k].dtype == value.dtype '
              "and decoded[k].device.type == 'cpu' for k, value in state.items())")
    exact_test = ast.parse('all(torch.equal(value, state[k]) '
                           'for k, value in model.state_dict().items())', mode='eval').body
    exact = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)
             and ast.dump(n.test) == ast.dump(exact_test)]
    assert len(exact) == 2  # immediately after reload AND after the last evaluation.
    fragments(tree, "dict(method='skinny-public-backstep-resnet-synthetic-gate-v1', "
              "block_words=2, synthetic=True, preprocessing=dict(operator='public_backstep', "
              "rounds=8, pair_count=1))")


def test_bootstrap_seal_permissions_and_finally_cleanup() -> None:
    source, tree = source_tree()
    gate = function(tree, 'test_skinny_backstep_numeric_gate')
    protected = [n for n in gate.body if isinstance(n, ast.Try) and n.finalbody]
    assert len(protected) == 1
    block = protected[0]
    imports = [n for n in ast.walk(block) if isinstance(n, ast.Import) and
               any(a.name == 'torch' for a in n.names)]
    assert imports
    assert not any(isinstance(n, ast.FunctionDef) and n.name == 'bootstrap_profile'
                   for n in ast.walk(tree))
    dependency_imports = [n for n in ast.walk(block)
                          if isinstance(n, (ast.Import, ast.ImportFrom))]
    audit = calls(block, 'sys.addaudithook')
    profiles = calls(block, 'sys.setprofile')
    assert len(audit) == 1
    assert [ast.unparse(n.args[0]) for n in profiles] == ['profile', 'None']
    assert max(n.lineno for n in dependency_imports) < audit[0].lineno < profiles[0].lineno
    bootstrap = next(n for n in block.body if isinstance(n, ast.With))
    assert ast.unparse(bootstrap.items[0].context_expr) == 'monkeypatch.context()'
    assert all(isinstance(n, (ast.Expr, ast.Import, ast.ImportFrom)) for n in bootstrap.body)
    assert all(isinstance(n.value, ast.Call)
               and ast.unparse(n.value.func) == 'bootstrap.setattr'
               for n in bootstrap.body if isinstance(n, ast.Expr))
    assert not any(calls(bootstrap, name) for name in
                   ('WordResNet', 'initialized_network', 'make_optimizer', 'train_step',
                    'public_backstep'))
    assert calls(gate, 'time.monotonic')[0].lineno < bootstrap.lineno
    assert bootstrap.end_lineno is not None
    assert bootstrap.end_lineno < calls(block, 'budget')[0].lineno < audit[0].lineno
    assert len(calls(block, 'nn.modules.module.register_module_forward_pre_hook')) == 1
    assert len(calls(block, 'nn.modules.module.register_module_forward_hook')) == 1
    assert len(calls(block, 'register_optimizer_step_pre_hook')) == 1
    assert len(calls(block, 'register_optimizer_step_post_hook')) == 1
    fragments(block, "bootstrap.setattr(os, 'urandom', lambda n: bytes(n))",
              "bootstrap.setattr(random, '_urandom', lambda n: bytes(n))",
              "monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kw: None)",
              "monkeypatch.setattr(torch.Tensor, 'backward', backward)",
              "monkeypatch.setattr(torch.optim.Adam, 'step', torch.optim.Adam.step)")
    cleanup = ast.Module(body=block.finalbody, type_ignores=[])
    fragments(cleanup, 'sys.setprofile(None)', 'active = False', 'hook.remove()',
              'monkeypatch.undo()', 'torch.set_num_threads(previous_threads)',
              'torch.use_deterministic_algorithms(previous_determinism, '
              'warn_only=previous_warn_only)')
    assert all(s in source for s in ('socket.', 'subprocess.', '/dev/urandom',
                                     '/proc/self/', 'os.O_WRONLY', 'torch.cuda',
                                     'cipher_lab.ciphers', 'production_rss_bytes',
                                     'getrandom', 'SystemRandom', 'UNKNOWN'))
    # Sealed profile remains unconditional for CUDA calls; inspect AST only.
    sealed = function(tree, 'profile')
    fragments(sealed, "if event == 'call' and name != '<module>' and ("
              "module.startswith(('cipher_lab.ciphers', 'torch.cuda', 'torch.profiler')) "
              "or name == 'production_rss_bytes' or module == 'random' and "
              "isinstance(frame.f_locals.get('self'), random_type)):\n deny()")
    assert not any(isinstance(n, ast.Constant) and n.value == 'torch.cuda.gds'
                   for n in ast.walk(sealed))


def test_cooperative_limits_and_meter_units_are_not_cipher_or_rss_claims() -> None:
    source, tree = source_tree()
    fragments(tree, 'assert 0 <= time.monotonic() - start_wall < 300',
              'assert 0 <= time.process_time() - start_cpu < 300',
              'assert len(raw) <= 32 * 1024**2')
    meter = calls(tree, 'Meter')
    assert len(meter) == 1 and ast.unparse(meter[0].args[-1]) == 'lambda: 0'
    fragments(tree, "(('optimizer_updates', 1), ('forward_rows', 6), "
              "('real_blocks', 0), ('null_words', 0))")
    assert 'NOT_MEASURED' in source and 'not an OS quota' in source
    assert not calls(tree, 'production_rss_bytes')
