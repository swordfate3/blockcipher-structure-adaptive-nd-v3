"""AST-only preparation checks: never import or execute the numerical gate."""
from __future__ import annotations

import ast
from pathlib import Path


def _gate() -> tuple[str, ast.Module]:
    path = Path(__file__).with_name('test_spn_resnet_gate.py')
    assert path.is_file(), 'standalone SPN engineering gate is not prepared'
    source = path.read_text(encoding='utf-8')
    return source, ast.parse(source)


def _calls(tree: ast.AST, name: str) -> list[ast.Call]:
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == name]


def _contains(source: str, *requirements: str) -> None:
    normalized = ast.unparse(ast.parse(source))
    for requirement in requirements:
        assert requirement in normalized, requirement


def test_gate_has_one_inert_top_level_science_node() -> None:
    _, tree = _gate()
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert [node.name for node in functions] == ['test_spn_resnet_numeric_gate']
    assert [ast.unparse(node) for node in functions[0].decorator_list] == ['pytest.mark.science']
    assert [arg.arg for arg in functions[0].args.args] == ['monkeypatch', 'request']
    assert not functions[0].args.defaults and not functions[0].args.kw_defaults
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            continue
        assert isinstance(node, (ast.Expr, ast.Assign))
        assert not any(isinstance(child, ast.Call) for child in ast.walk(node))
    assignments = [ast.unparse(node) for node in tree.body if isinstance(node, ast.Assign)]
    assert assignments == ['_CLAIMED = False']


def test_imports_bind_accepted_core_and_existing_codec_only() -> None:
    _, tree = _gate()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not node.level
            modules.add(node.module or '')
    assert modules == {
        '__future__', 'json', 'math', 'os', 'random', 'secrets', 'sys', 'time',
        'collections.abc', 'types', 'typing', 'pytest', 'torch', 'torch._dynamo',
        'torch.optim.optimizer', 'cipher_lab.config', 'cipher_lab.execution',
        'cipher_lab.models.dedicated.speck_resnet', 'cipher_lab.training.steps',
        'cipher_lab_plugins.innovation1.checkpoint',
        'cipher_lab_plugins.innovation1.single_train.weights',
    }
    for name in ('__import__', 'exec', 'eval', 'compile', 'importlib.import_module'):
        assert not _calls(tree, name)
    # Every technical dependency import stays inside the fake-entropy bootstrap.
    bootstrap = next(node for node in ast.walk(tree) if isinstance(node, ast.With)
                     and ast.unparse(node.items[0].context_expr) == 'monkeypatch.context()')
    assert _calls(bootstrap, 'bootstrap.setattr')
    assert any(isinstance(node, ast.Import) and node.names[0].name == 'torch'
               for node in bootstrap.body)


def test_exact_node_admission_is_one_shot_and_nonparallel() -> None:
    source, _ = _gate()
    _contains(source, 'assert not _CLAIMED', '_CLAIMED = True',
              "request.node.nodeid == "
              "'tests/test_spn_resnet_gate.py::test_spn_resnet_numeric_gate'",
              'len(request.session.items) == 1',
              "request.config.pluginmanager.hasplugin('plugin_isolation')",
              "os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD') == '1'",
              "os.environ.get('PYTEST_XDIST_WORKER')", "('numprocesses', 'reruns', 'count')",
              "os.environ.get('CUDA_VISIBLE_DEVICES') == ''", 'sys.dont_write_bytecode')
    assert source.index('_CLAIMED = True') < source.index('import torch\n')


def test_single_core_training_and_two_eval_calls_have_no_hidden_extra_run() -> None:
    source, tree = _gate()
    for name in ('WordResNet', 'initialized_network', 'make_optimizer', 'train_step',
                 'original_backward'):
        assert len(_calls(tree, name)) == 1, name
    _contains(source, "frame.f_code is WordResNet.__init__.__code__",
              'frame.f_code is torch.optim.Adam.__init__.__code__',
              "counts['models'] += 1", "counts['adams'] += 1")
    assert len(_calls(tree, 'model')) == 2
    assert all(ast.unparse(call) == 'model(x)' for call in _calls(tree, 'model'))
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While, ast.ListComp, ast.GeneratorExp)):
            assert not _calls(node, 'model') and not _calls(node, 'train_step')
    assert not _calls(tree, 'model.forward') and not _calls(tree, 'optimizer.step')
    assert not _calls(tree, 'torch.autograd.grad')
    _contains(source, 'WordResNet(block_words=2)', 'model.block_words == 2',
              'reshape(2, 1, 2, 64)', 'args[0].shape == (2, 1, 2, 64)',
              'torch.tensor([[0.0], [1.0]], dtype=torch.float32)',
              "counts['calls'] < 3", "counts['models'] == 0", "counts['adams'] == 0",
              "counts['backwards'] == 0", "counts['updates'] == 0",
              'counts == dict(models=1, adams=1, calls=3, rows=6, backwards=1, updates=1)',
              'completed == dict(calls=3, rows=6, updates=1)', '== 85025')


def test_engineering_gradients_mutable_bn_full_state_and_original_identity() -> None:
    source, tree = _gate()
    assert len(_calls(tree, 'decode_state')) == len(_calls(tree, 'encode')) == 1
    assert len(_calls(tree, 'model.load_state_dict')) == 1
    _contains(source, 'math.isfinite(loss)', 'torch.isfinite(g).all()', 'g.ne(0).any()',
              'not torch.equal(before[k], p)', 'len(buffer_objects) == 24',
              'buffer.dtype.is_floating_point', 'initial_buffers[name] + 1',
              'decode_state(raw, lambda: identity, state, ())',
              'decoded[k].dtype == value.dtype', "decoded[k].device.type == 'cpu'",
              'value.add_(1)', 'not torch.equal(value, state[k])',
              'model.load_state_dict(decoded, strict=True)', 'model is original_object',
              'p is parameter_objects[k]', 'b is buffer_objects[k]',
              'torch.equal(actual, expected)', 'torch.equal(value, state[k])')
    assert source.index('value.add_(1)') < source.index('model.load_state_dict')
    assert source.index('model.load_state_dict') < source.index("phase = 'postreload'")
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert 'accuracy' not in attributes


def test_permissions_budget_meter_and_cpu_health_check_are_explicit() -> None:
    source, tree = _gate()
    _contains(source, 'time.monotonic() - start_wall < 300',
              'time.process_time() - start_cpu < 300',
              "monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda **kw: None)",
              "module.startswith(('cipher_lab.ciphers', 'torch.cuda', 'torch.profiler'))",
              "frame.f_code.co_name == 'production_rss_bytes'", "'_cuda_'", "'getrandom'",
              "'socket.'", "'subprocess.'", "'os.rename'", "'os.mkdir'", "'wax+'",
              "'/dev/urandom'", "'/proc/self/statm'", "'SystemRandom'", "'token_bytes'",
              '32 * 1024 ** 2', 'len(raw) <= 32 * 1024 ** 2',
              "('optimizer_updates', 1)", "('forward_rows', 6)",
              "('real_blocks', 0)", "('null_words', 0)")
    assert len(_calls(tree, 'meter.reserve')) == len(_calls(tree, 'meter.complete')) == 2
    assert all(ast.unparse(call.args[0]) == "'forward_rows'"
               and ast.literal_eval(call.args[1]) == 2 for call in _calls(tree, 'meter.reserve'))
    assert not any(isinstance(node, ast.Call) and ast.unparse(node.func).startswith('torch.cuda.')
                   for node in ast.walk(tree))
    assert 'NOT_MEASURED' in source and 'cooperative' in source and 'OS quota' in source


def test_failure_cleanup_removes_hooks_and_inerts_audit_closure() -> None:
    source, tree = _gate()
    guarded = [node for node in ast.walk(tree) if isinstance(node, ast.Try)
               and any(isinstance(child, ast.Assign) and ast.unparse(child) == 'active = False'
                       for child in node.finalbody)]
    assert len(guarded) == 1
    final = ast.unparse(ast.Module(body=guarded[0].finalbody, type_ignores=[]))
    _contains(final, 'sys.setprofile(None)', 'active = False', 'hook.remove()',
              'torch.use_deterministic_algorithms('
              'previous_determinism, warn_only=previous_warn_only)',
              'torch.set_num_threads(previous_threads)', 'monkeypatch.undo()')
    _contains(source, 'assert sys.getprofile() is None', 'sys.addaudithook(audit)',
              'sys.setprofile(profile)', 'if active and')
    assert len(_calls(tree, 'register_optimizer_step_pre_hook')) == 1
    assert len(_calls(tree, 'register_optimizer_step_post_hook')) == 1
