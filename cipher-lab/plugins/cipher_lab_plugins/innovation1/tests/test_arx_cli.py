"""Artificial logits, saved JSON and fail-closed CLI checks, never science."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_RUN, _POPEN = subprocess.run, subprocess.Popen


def test_arx_scores_and_saved_report() -> None:
    from cipher_lab_plugins.innovation1.report import render_arx
    from cipher_lab_plugins.innovation1.scoring import paired_scores, score_logits
    labels = np.array([[0.], [1.], [1.], [0.]])
    generic = np.array([[0.], [1.], [-1.], [-1.]])
    wired = np.array([[-1.], [2.], [0.], [-2.]])
    scores = score_logits(generic, labels)
    assert scores['accuracy'] == .5 and scores['tpr'] == .5 and scores['tnr'] == .5
    assert scores['wilson95'][0] < .5 < scores['wilson95'][1]
    pair = paired_scores(generic, wired, labels)
    assert pair['correctness'] == {'both': 2, 'generic_only': 0, 'wired_only': 2, 'neither': 0}
    assert pair['bce_difference']['n'] == 4 and pair['bce_difference']['mean'] > 0
    delta = np.logaddexp(0., generic)-generic*labels-(
        np.logaddexp(0., wired)-wired*labels)
    assert pair['bce_difference']['sum'] == pytest.approx(float(delta.sum()))
    assert pair['bce_difference']['sumsq'] == pytest.approx(float((delta*delta).sum()))
    assert pair['bce_difference']['m2'] == pytest.approx(float(((delta-delta.mean())**2).sum()))
    assert pair['bce_difference']['paired_mean_se'] == pytest.approx(
        float(np.std(delta, ddof=1)/np.sqrt(4)))
    assert scores['bce'] == pytest.approx(.25*(np.log(2.)+2*np.log1p(np.exp(-1.))+
                                                        np.log1p(np.exp(1.))))
    constant = paired_scores(generic, generic, labels)['bce_difference']
    assert constant['m2'] == constant['paired_mean_se'] == 0.
    assert paired_scores(generic[:1], wired[:1], labels[:1])['bce_difference'][
        'paired_mean_se'] is None
    saved: dict[str, Any] = dict(status='FAILED', run_id='<escape>', run_ref='data/a/run.json',
        run_sha256='a'*64, source={}, counts={}, artifacts={}, recipe={},
        summary=dict(fits=[], test={}, wiring={}))
    files = render_arx(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    page = files['index.html'].decode()
    assert '&lt;escape&gt;' in page and '<script' not in page and '<circle ' not in page
    assert 'unmatched reference' in page and 'UNKNOWN' in page


@pytest.mark.parametrize('identity', [
    'formal', 'manual-r1', 'manual-r3', 'missing', 'run-id', 'recipe-run-id',
    'namespace', 'method', 'difference',
])
def test_saved_formal_adaptation_disclosure_non_science(
        monkeypatch: pytest.MonkeyPatch, identity: str) -> None:
    import builtins
    from copy import deepcopy

    from cipher_lab_plugins.innovation1 import arx_config, scoring
    from cipher_lab_plugins.innovation1.report import render_arx
    from plugin_isolation import forbidden

    formal = arx_config.FORMAL_RECIPE
    assert formal is not None
    recipe = formal.to_dict()
    saved: dict[str, Any] = dict(status='FAILED', run_id=formal.run_id,
        run_ref=f'data/{formal.run_id}/run.json', run_sha256='a' * 64,
        recipe=recipe, source={}, counts={}, artifacts={}, summary={})
    if identity.startswith('manual-r'):
        recipe['tasks'][2]['rounds'] = int(identity[-1])
    elif identity == 'missing':
        saved.pop('recipe')
    elif identity == 'run-id':
        saved['run_id'] = 'manual'
    elif identity == 'recipe-run-id':
        recipe['run_id'] = 'manual'
    elif identity in ('namespace', 'method'):
        recipe[identity] = 'manual'
    elif identity == 'difference':
        recipe['tasks'][2]['difference'] = [1, 0, 0, 0]
    before = deepcopy(saved)
    # Saved identity must stand on its own, not the current production global.
    monkeypatch.setattr(arx_config, 'FORMAL_RECIPE', None)
    monkeypatch.setattr(Path, 'open', forbidden)
    monkeypatch.setattr(builtins, 'open', forbidden)
    for name in ('score_logits', 'paired_scores'):
        monkeypatch.setattr(scoring, name, forbidden)
    original_import = builtins.__import__
    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if (name.split('.')[0] in ('torch', 'numpy') or 'cipher' in name
                or 'scoring' in name or 'metric' in name or 'model' in name):
            return forbidden()
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded_import)
    files = render_arx(saved)
    assert saved == before
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    phrases = ('original CHAM64/128-80 r25', 'i=0..24',
               'Delta=(0x8000,0x4000,0,0)', 'local X0..X3',
               'each word big-endian/MSB0', 'literature-inspired local adaptation',
               'NOT exact thesis reproduction or matching published accuracy',
               'full-text key sampling/start-round/word-mapping conventions remain unresolved')
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        for phrase in phrases:
            assert (phrase in text) is (identity == 'formal'), (identity, name, phrase)
    if identity == 'formal':
        assert '"recipe":' in files['report.md'].decode()
    assert json.loads(files['source.json']) == dict(schema=1, run_id=saved['run_id'],
        run_ref=saved['run_ref'], run_sha256=saved['run_sha256'])


@pytest.mark.parametrize('bad', [[[float('nan')]], [[float('inf')]], [0., 1.], []])
def test_score_rejects_invalid(bad: Any) -> None:
    from cipher_lab_plugins.innovation1.scoring import score_logits
    with pytest.raises(ValueError):
        score_logits(bad, [[0.]])


def test_saved_report_curves_pair_criteria_and_no_io(monkeypatch: pytest.MonkeyPatch,
                                                    tmp_path: Path) -> None:
    from copy import deepcopy

    from cipher_lab_plugins.innovation1.report import render_arx
    from cipher_lab_plugins.innovation1.tests.test_arx_training import Harness
    h = Harness(monkeypatch, tmp_path)
    result = h.run()
    saved: dict[str, Any] = dict(h.store._record, run_ref='data/manual/run.json',
                               run_sha256=h.store._frozen_sha)
    before = deepcopy(saved)

    def forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError('renderer performed IO')

    monkeypatch.setattr(Path, 'open', forbid)
    files = render_arx(saved)
    assert saved == before and result['status'] == 'SUCCEEDED'
    text = files['index.html'].decode()
    assert text.count('<circle ') == 24
    assert text.count('graph SHA256:') == 6
    assert 'TRAIN 在线 BCE' in text and 'DEV BCE' in text
    assert 'not promoted under this finite recipe' in text
    assert 'n' in text and 'paired_mean_se' in text
    for pair in saved['summary']['test'].values():
        pair['wired'].update(accuracy=.6, bce=.5)
        pair['accuracy_gain'] = .01
    assert 'worth independent followup' in render_arx(saved)['report.md'].decode()
    saved['status'] = 'STOPPED'
    assert '晋级：UNKNOWN' in render_arx(saved)['report.md'].decode()


def test_failure_saved_prefix_report_never_reads_corrupt_binary(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1 import cli
    from cipher_lab_plugins.innovation1.tests.test_arx_training import Harness
    h = Harness(monkeypatch, tmp_path)
    snapshot = h.store.write_snapshot

    def corrupt(value: Any) -> None:
        snapshot(value)
        if value['summary']['location'] == dict(phase='best-live-reload', fit='SPECK-generic'):
            path = tmp_path / 'models' / h.recipe.run_id / 'SPECK-generic-best.pt'
            path.write_bytes(b'corrupt')

    monkeypatch.setattr(h.store, 'write_snapshot', corrupt)
    result = h.run()
    assert result['status'] == 'FAILED' and h.gates == 0
    opened = Path.open

    def no_binary(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.suffix not in ('.pt', '.npz')
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', no_binary)
    assert cli._finish(h.store, tmp_path, h.recipe.run_id, resources=h.res) != 0
    output = json.loads(capsys.readouterr().out)
    assert output['scientific_status'] == 'FAILED'
    assert output['artifact_integrity'] == 'FAILED' and output['report_status'] == 'SAVED'
    text = (tmp_path / 'result' / h.recipe.run_id / 'index.html').read_text()
    assert 'SEALED_FAILURE_JSON_PREFIX_ONLY' in text
    assert 'UNKNOWN' in text and '<circle ' in text


def test_dispatch_block_and_closure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1 import arx_config, cli
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.source import source_identity
    from cipher_lab_plugins.innovation1.tests.test_arx_training import recipe
    config = tmp_path / 'manual.json'
    config.write_text(json.dumps(recipe().to_dict()))
    monkeypatch.setattr(arx_config, 'FORMAL_RECIPE', None)
    with pytest.raises(ValueError, match='ARX_PROTOCOL_NOT_FROZEN'):
        load_config(config)
    # Even injected typed geometry is rejected before any resource/claim/device work.
    monkeypatch.setattr(cli, 'load_config', lambda *a: recipe())
    assert cli.main(['run', '--config', str(config), '--root', str(tmp_path / 'unclaimed'),
        '--id', recipe().run_id, '--gpu-uuid', 'not-a-device']) == 2
    assert not (tmp_path / 'unclaimed').exists()
    identity = source_identity()
    for suffix in ('arx_runtime.py', 'arx_training.py', 'arx_config.py', 'arx_data.py',
                   'scoring.py', 'report.py', 'single_train/weights.py'):
        assert 'cipher_lab_plugins/innovation1/'+suffix in identity
    for suffix in ('ciphers/speck64.py', 'ciphers/lea.py', 'ciphers/cham.py',
                   'models/arx.py', 'representations/arx.py'):
        assert 'cipher_lab/'+suffix in identity


@pytest.mark.parametrize('bad', ['root', 'relative', 'traversal', 'gpu', 'run'])
def test_formal_launch_early_reject_non_science(monkeypatch: pytest.MonkeyPatch,
                                               tmp_path: Path, bad: str) -> None:
    from pathlib import PureWindowsPath

    from cipher_lab_plugins.innovation1 import application, arx_config, cli
    from plugin_isolation import forbidden

    formal = arx_config.FORMAL_RECIPE
    assert formal is not None
    root = PureWindowsPath(formal.output_root)
    gpu, run_id = formal.gpu_identity, formal.run_id
    arx_config.validate_launch(root, gpu, run_id, recipe=formal)
    if bad == 'root':
        root = root / 'other'
    elif bad == 'relative':
        root = PureWindowsPath('relative')
    elif bad == 'traversal':
        root = root / '..' / root.name
    elif bad == 'gpu':
        gpu = 'GPU-12345678-1234-1234-1234-123456789abc'
    else:
        run_id = 'other'
    with pytest.raises(ValueError):
        arx_config.validate_launch(root, gpu, run_id, recipe=formal)
    monkeypatch.setattr(application, 'make_resources', forbidden)
    # An injected typed production recipe still must pass the launch validator.
    monkeypatch.setattr(cli, 'load_config', lambda *a: formal)
    assert cli.main(['run', '--config', 'unused', '--root', str(root),
                     '--id', run_id, '--gpu-uuid', gpu]) == 2
    class Store:
        _root = root
        _run_id = run_id
        write_snapshot = staticmethod(forbidden)
    with pytest.raises(ValueError):
        application.execute(formal, Store(), None, gpu_uuid=gpu, run_id=run_id)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_formal_host_rechecked_before_device_non_science(monkeypatch: pytest.MonkeyPatch,
                                                        tmp_path: Path) -> None:
    import socket
    from pathlib import PureWindowsPath

    from cipher_lab_plugins.innovation1 import application, arx_config
    from plugin_isolation import forbidden

    formal = arx_config.FORMAL_RECIPE
    assert formal is not None
    root, run_id = PureWindowsPath(formal.output_root), formal.run_id
    class Store:
        _root = root
        _run_id = run_id
        write_snapshot = staticmethod(forbidden)
    store: Any = Store()
    unused_resources: Any = None
    monkeypatch.setattr(socket, 'gethostname', lambda: formal.host.lower())
    with pytest.raises(ValueError, match='ARX_HOST'):
        application.execute(formal, store, unused_resources, gpu_uuid=formal.gpu_identity,
                            run_id=formal.run_id)
    monkeypatch.setattr(socket, 'gethostname', lambda: formal.host)
    reached: list[bool] = []
    def snapshot(value: Any) -> None:
        reached.append(True)
        raise KeyboardInterrupt
    monkeypatch.setattr(Store, 'write_snapshot', staticmethod(snapshot))
    monkeypatch.setattr(Store, 'finalize', staticmethod(lambda *a: None), raising=False)
    class Resources:
        def snapshot(self) -> dict[str, Any]:
            return {}
    artificial_resources: Any = Resources()
    application.execute(formal, store, artificial_resources, gpu_uuid=formal.gpu_identity,
                        run_id=formal.run_id)
    assert reached == [True] and list(tmp_path.iterdir()) == []


def test_arx_cli_zero_science_and_fake_run(monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:
    # Clean-source copy has no project data, models, results, configs or history.
    base = Path.cwd()
    copy = tmp_path / 'clean-source'
    copy.mkdir()
    try:
        for name in ('src', 'plugins', 'tests'):
            shutil.copytree(base / name, copy / name,
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copyfile(base / '.gitignore', copy / '.gitignore')
        script = r'''
import importlib, importlib.abc, json, os, random, secrets, socket, subprocess, sys
from pathlib import Path
calls = []
def forbid(*a, **kw):
    calls.append('denied')
    raise AssertionError('UNAUTHORIZED_SCIENCE')
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','numpy','psutil','pynvml'} or \
                fullname.startswith('cipher_lab.ciphers'):
            forbid()
guard = Guard()
sys.meta_path.insert(0, guard)
from cipher_lab_plugins.innovation1.cli import main
from cipher_lab_plugins.innovation1.tests import __name__ as unused
config = Path('manual.json')
bootstrap_urandom, bootstrap_randbits = os.urandom, secrets.randbits
original = []
for owner, names in ((os, ('urandom',)), (random, ('SystemRandom','_urandom')),
    (secrets, ('token_bytes','token_hex','token_urlsafe','randbits','randbelow','choice')),
    (socket, ('socket','create_connection')), (subprocess, ('Popen','run','check_output'))):
    for name in names:
        original.append((owner, name, getattr(owner, name)))
        setattr(owner, name, forbid)
static = True
def audit(event, args):
    if not static:
        return
    if event == 'open':
        mode, flags = args[1:3]
        if ((isinstance(mode, str) and any(c in mode for c in 'wax+')) or
            isinstance(flags, int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT)):
            forbid()
    if event in ('os.mkdir','os.remove','os.rename','os.system','subprocess.Popen',
                 'ctypes.dlopen','socket.__new__'):
        forbid()
sys.addaudithook(audit)
from cipher_lab_plugins.innovation1 import arx_config
formal = arx_config.FORMAL_RECIPE
arx_config.FORMAL_RECIPE = None
assert main(['check','--config',str(config)]) == 2
assert calls == [] and not Path('output').exists()
assert main(['run','--config',str(config),'--root','blocked','--id','blocked',
             '--gpu-uuid','invalid']) == 2
assert calls == [] and not Path('blocked').exists()
arx_config.FORMAL_RECIPE = formal
assert formal is not None
assert main(['check','--config','formal.json']) == 0
for root, gpu, run_id in (
    ('blocked', formal.gpu_identity, formal.run_id),
    (formal.output_root, 'GPU-12345678-1234-1234-1234-123456789abc', formal.run_id),
    (formal.output_root, formal.gpu_identity, 'other')):
    assert main(['run','--config','formal.json','--root',root,'--id',run_id,
                 '--gpu-uuid',gpu]) == 2
assert calls == [] and not Path('output').exists() and not Path('blocked').exists()
assert not any(n.split('.')[0] in {'torch','numpy'} for n in sys.modules)
static = False
sys.meta_path.remove(guard)
# Lazy library bootstrap receives explicit artificial bytes, never private entropy.
for owner, name, value in original:
    setattr(owner, name, value)
os.urandom = lambda n: bytes(n)
secrets.randbits = lambda n: 0
import torch, numpy as np, pytest
import plugin_isolation
mp = pytest.MonkeyPatch()
mp.setattr(plugin_isolation, 'forbidden', forbid)
class Request:
    node = type('Node', (), {'path': Path('test_arx_training.py'), 'stash': {}})()
class Factory:
    def getbasetemp(self):
        return Path.cwd()
# Install all old poisons, not a weaker replacement. Then the stricter ARX additions.
plugin_isolation.default_science_poison.__wrapped__(mp, Factory(), Request())
from cipher_lab.models.arx import ArxNet
mp.setattr(torch.nn.functional, 'binary_cross_entropy_with_logits', forbid)
mp.setattr(torch.nn.utils, 'clip_grad_norm_', forbid)
for cls in (torch.nn.Linear, torch.nn.LayerNorm):
    mp.setattr(cls, '__init__', forbid)
for name in dir(torch.nn.init):
    if name.endswith('_') and not name.startswith('__'):
        mp.setattr(torch.nn.init, name, forbid)
for name in ('uniform_', 'normal_', 'random_', 'bernoulli_', 'exponential_',
             'cauchy_', 'log_normal_', 'geometric_'):
    mp.setattr(torch.Tensor, name, forbid)
for owner in (np.random, random):
    for name in dir(owner):
        if not name.startswith('_') and callable(getattr(owner, name)):
            mp.setattr(owner, name, forbid)
for owner in (torch, torch.random, torch.cuda):
    for name in ('manual_seed','manual_seed_all','seed','seed_all','rand','randn','randint',
                 'randperm','Generator','get_rng_state','set_rng_state','initial_seed',
                 'normal','bernoulli','multinomial','poisson','rand_like','randn_like',
                 'randint_like','get_rng_state_all','set_rng_state_all'):
        if hasattr(owner, name):
            mp.setattr(owner, name, forbid)
for owner, names in ((socket, ('socket','create_connection')),
                      (subprocess, ('Popen','run','check_output'))):
    for name in names:
        mp.setattr(owner, name, forbid)
from cipher_lab_plugins.innovation1 import application, cli, resources
from cipher_lab_plugins.innovation1 import arx_data
mp.setattr(arx_data, '_public_rng', forbid)
from cipher_lab_plugins.innovation1.tests.test_arx_training import Harness, recipe
from cipher_lab.artifacts import RunStore
# Verify representative new poison entrypoints are actually live, with zero real calls.
probes = [lambda: torch.nn.LayerNorm(1), lambda: torch.nn.init.zeros_(None),
          lambda: torch.manual_seed(1), lambda: ArxNet(None)]
from cipher_lab.ciphers import speck64, lea, cham
probes += [lambda m=m: m.encrypt_word_rows(None,None,1) for m in (speck64,lea,cham)]
for probe in probes:
    try:
        probe()
    except AssertionError:
        pass
    else:
        raise AssertionError('guard not live')
assert len(calls) == len(probes)
probe_denials = len(calls)
h = Harness(mp, Path('fixture-owner'))
# Test-only injection, never product override flags or a stub owner/execute.
mp.setattr(cli, 'load_config', lambda path: h.recipe)
mp.setattr(cli, 'official_arx', lambda *a: h.recipe)
mp.setattr(application, 'official_arx', lambda *a: h.recipe)
mp.setattr(cli, 'validate_arx_launch', lambda *a, **kw: None)
mp.setattr(application, 'validate_arx_launch', lambda *a, **kw: None)
mp.setattr(socket, 'gethostname', lambda: h.recipe.host)
mp.setattr(application, 'prepare_device', lambda *a: None)
mp.setattr(resources, 'production_rss_bytes', lambda: 0)
from cipher_lab.execution import Clocks
mp.setattr(application, 'Clocks', lambda: h.res.meter._clocks)
original_resources = application.make_resources
def make_resources(r, **kw):
    h.res = original_resources(r)
    return h.res
mp.setattr(application, 'make_resources', make_resources)
claim = RunStore.claim
def claim_owner(root, run_id, **kw):
    h.store = claim(root, run_id, **kw)
    return h.store
mp.setattr(RunStore, 'claim', claim_owner)
assert cli.main(['run','--config',str(config),'--root','output','--id',h.recipe.run_id,
                 '--gpu-uuid','GPU-12345678-1234-1234-1234-123456789abc']) == 0
assert h.gates == 1 and len(h.models) == 6
saved = json.loads((Path('output/data')/h.recipe.run_id/'run.json').read_bytes())
assert saved['status'] == 'SUCCEEDED'
assert set(p.name for p in (Path('output/result')/h.recipe.run_id).iterdir()) == {
    'index.html','report.md','source.json'}
# A second real owner executes a nonzero partial failure, no retry/survivor TEST.
h = Harness(mp, Path('failure-fixture'))
h.fault = 'post-sync'
assert cli.main(['run','--config',str(config),'--root','failed-output','--id',h.recipe.run_id,
                 '--gpu-uuid','GPU-12345678-1234-1234-1234-123456789abc']) != 0
assert h.gates == 0 and len(h.models) == 3
assert len(calls) == probe_denials, 'pipeline attempted a forbidden scientific operation'
print(json.dumps({'guard_probes':probe_denials,
                  'real_science_calls':len(calls)-probe_denials, 'fake_fits':6}))
'''
        from cipher_lab_plugins.innovation1.tests.test_arx_training import recipe
        (copy / 'manual.json').write_text(json.dumps(recipe().to_dict()))
        shutil.copyfile(base / 'configs/innovation1-arx-public-adapter.json', copy / 'formal.json')
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        env['PYTHONPATH'] = os.pathsep.join((str(copy / 'src'), str(copy / 'plugins'),
            str(copy / 'tests'), *[p for p in sys.path if p.endswith('site-packages')]))
        with monkeypatch.context() as process:
            process.setattr(subprocess, 'Popen', _POPEN)
            process.setattr(subprocess, 'run', _RUN)
            result = subprocess.run([sys.executable, '-B', '-c', script], cwd=copy, env=env,
                text=True, capture_output=True, check=False)
        assert result.returncode == 0, result.stdout+'\n'+result.stderr
        evidence = json.loads(result.stdout.splitlines()[-1])
        assert evidence == dict(guard_probes=7, real_science_calls=0, fake_fits=6)
    finally:
        shutil.rmtree(copy)
