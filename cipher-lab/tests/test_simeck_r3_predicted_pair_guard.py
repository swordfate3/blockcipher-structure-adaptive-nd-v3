"""Guard the predicted-pair plugin: no entropy/network seam, strict key binding, no real
optimizer.

The source scan reads NAME tokens, so the SVG ``xmlns`` URL literal in ``report.py`` is
not mistaken for an HTTP client. Every other occurrence of ``http`` in the package is
rejected, and the URL literal must be the only one.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tokenize
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
import simeck_r3_predicted_pair_fakes as fakes
import torch
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import (
    cli,
    config,
    data,
    runtime,
    score,
    training,
)

from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.execution import Meter

_BANNED = frozenset({'secrets', 'socket', 'urllib', 'requests', 'http', 'token_bytes'})
_SVG_NAMESPACE = 'http://www.w3.org/2000/svg'
_ARCHIVE = 'keys.bin'


def _package() -> Path:
    return Path(config.__file__).resolve().parent


def _names(path: Path) -> list[tuple[int, str]]:
    with path.open('rb') as stream:
        return [(token.start[0], token.string) for token in tokenize.tokenize(stream.readline)
                if token.type == tokenize.NAME]


def test_sources_have_no_entropy_or_network_seam() -> None:
    files = sorted(_package().glob('*.py'))
    assert len(files) >= 8, 'scan the whole plugin package, not a subset'
    raw = '\n'.join(path.read_text(encoding='utf-8') for path in files)
    # One allowed URL: the SVG namespace. Any other ``http`` is a network/entropy seam.
    assert raw.count('http') == raw.count(_SVG_NAMESPACE)
    for word in ('secrets', 'socket', 'urllib', 'requests', 'token_bytes'):
        assert word not in raw, word
    hits = [f'{path.name}:{line}:{name}' for path in files
            for line, name in _names(path) if name in _BANNED]
    assert hits == []


def test_source_identity_matches_fresh_import_closure() -> None:
    # Exercise run/report's lazy module imports without invoking production. The
    # pytest process has unrelated cipher_lab imports from the isolation fixture.
    root = _package().parents[3]
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(map(str, (root / 'src', root / 'plugins'))),
           'CUDA_VISIBLE_DEVICES': ''}
    for name in (config.KEY_ARCHIVE_ENV, config.KEY_ARCHIVE_SHA_ENV, config.MODEL_ARCHIVE_ENV):
        env.pop(name, None)
    child = subprocess.run([sys.executable, '-B', '-c', '''
import json
import sys
from pathlib import Path

from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import cli

startup = cli.source_identity()
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import (
    data, report, runtime, score, training,
)

root = Path.cwd().resolve()
actual = {
    Path(module.__file__).resolve().relative_to(root).as_posix()
    for name, module in tuple(sys.modules.items())
    if name.partition('.')[0] in {'cipher_lab', 'cipher_lab_plugins'}
}
print(json.dumps({'identity': sorted(startup), 'actual': sorted(actual),
                  'stable': cli.source_identity() == startup}))
'''], cwd=root, env=env, capture_output=True, text=True, check=False, timeout=600)
    assert child.returncode == 0, child.stderr
    observed = json.loads(child.stdout)
    assert observed['stable']
    declared = {f'{folder}/{stem}.py' for folder, stems in cli._MODULES.items()
                for stem in stems.split()}
    assert set(observed['identity']) == declared
    assert set(observed['actual']) == declared


def test_checked_in_recipe_matches_frozen_recipe() -> None:
    path = _package().parents[3] / 'configs' / 'direct-block-simeck-r3-predicted-pair.json'
    assert json.loads(path.read_text(encoding='utf-8')) == config.recipe()


def _private_dir(tmp_path: Path) -> Path:
    folder = tmp_path / 'keys'
    folder.mkdir()
    folder.chmod(0o700)
    return folder


def _archive(folder: Path) -> Path:
    path = folder / _ARCHIVE
    path.write_bytes(b''.join(bytes([index]) * 16 for index in (1, 2, 3, 4)))
    path.chmod(0o600)
    return path


@pytest.mark.parametrize('fault', ['missing-env', 'missing-file', 'digest'])
def test_read_key_fails_closed_without_leaking_the_location(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    # A draw-instead-of-read fallback would hit the autouse entropy poison, so only the
    # typed failure is admissible here.
    monkeypatch.delenv(config.KEY_ARCHIVE_ENV, raising=False)
    monkeypatch.delenv(config.KEY_ARCHIVE_SHA_ENV, raising=False)
    folder = _private_dir(tmp_path)
    archive = folder / _ARCHIVE
    if fault == 'missing-file':
        # The bound path is well formed but the file genuinely does not exist.
        assert not archive.exists()
        monkeypatch.setenv(config.KEY_ARCHIVE_ENV, str(archive))
        monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, 'a' * 64)
    elif fault == 'digest':
        _archive(folder)
        monkeypatch.setenv(config.KEY_ARCHIVE_ENV, str(archive))
        monkeypatch.setenv(config.KEY_ARCHIVE_SHA_ENV, 'b' * 64)
    with pytest.raises(ValueError) as info:
        data.read_key(config.KEY_IDS[0])
    message = str(info.value)
    assert message == 'invalid key archive'
    assert str(folder) not in message and _ARCHIVE not in message


def test_predictor_archive_is_opened_in_binary_mode(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """A Windows CRT text-mode open would fold CRLF and stop at 0x1a inside ``.pt``."""
    folder = tmp_path / 'models'
    folder.mkdir()
    payload = b'PK\x03\x04' + bytes(range(256)) + b'\r\n\x1a\r\n\x1a' * 7
    path = folder / f'simeck-r3-{config.KEY_IDS[0]}.pt'
    path.write_bytes(payload)
    monkeypatch.setenv(config.MODEL_ARCHIVE_ENV, str(folder))
    assert runtime._read_archive(config.KEY_IDS[0]) == payload

    flags: list[int] = []
    binary = 1 << 20  # the platform O_BINARY value is absent on POSIX; inject one.
    monkeypatch.setattr(os, 'O_BINARY', binary, raising=False)
    real_open = os.open

    def spy(path_: str | bytes | os.PathLike[str] | os.PathLike[bytes], flags_: int,
            mode: int = 0o777) -> int:
        flags.append(flags_)
        return real_open(path_, flags_, mode)

    monkeypatch.setattr(os, 'open', spy)
    assert runtime._read_archive(config.KEY_IDS[0]) == payload
    assert flags and all(flag & binary for flag in flags)


def _bomb(calls: list[str], name: str) -> Callable[..., None]:
    def fail(*args: object, **kwargs: object) -> None:
        calls.append(name)
        raise AssertionError(f'real RMSprop.{name} was used')

    return fail


@pytest.mark.parametrize('report_failure', [False, True], ids=['report-ok', 'report-fails'])
def test_fake_lifecycle_never_builds_or_steps_a_real_optimizer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        report_failure: bool) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.optim.RMSprop, '__init__', _bomb(calls, '__init__'))
    monkeypatch.setattr(torch.optim.RMSprop, 'step', _bomb(calls, 'step'))
    fakes.install_config(monkeypatch)
    events: dict[str, list[str]] = {}
    updates: list[str] = []

    def make_panels(key_id: str, meter: Meter,
                    predict: Callable[[fakes.Floats], fakes.Floats]) -> fakes.FakePanels:
        return fakes.FakePanels(key_id, meter, predict, events)

    def make_predictor(key_id: str) -> fakes.FakePredictor:
        return fakes.FakePredictor()

    def make_engine(slot: str, arm: dict[str, object]) -> fakes.FakeEngine:
        engine = fakes.FakeEngine(slot, updates)
        arm.update(parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
                   input_bits=config.INPUT_BITS,
                   checkpoint_identity=f'{config.METHOD}/{slot}/e{config.EPOCHS}')
        return engine

    def gate(meter: Meter) -> int:
        meter.reserve('real_blocks', config.KAT_BLOCK_LIMIT)
        meter.complete('real_blocks', config.KAT_BLOCK_LIMIT)
        return config.KAT_BLOCK_LIMIT

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        training.run(
            meter, store, summary, kat_blocks=config.KAT_BLOCK_LIMIT, gate=gate,
            make_panels=make_panels, make_predictor=make_predictor, make_engine=make_engine,
            measure=score.measure, score_test=score.test,
            valid_metrics=score.valid_metrics, valid_test=score.valid_test,
        )

    monkeypatch.setattr(cli, '_execute', execute)
    monkeypatch.setattr(cli, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(cli, 'source_identity', fakes.source_identity)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.recipe()), encoding='utf-8')
    monkeypatch.setenv(config.SOURCE_PIN_ENV, cli.release_source_sha256(fakes.SOURCE))
    monkeypatch.setattr(cli, 'Clocks', fakes.clocks)
    run_record = tmp_path / 'data' / config.RUN_ID / 'run.json'
    at_render: list[bytes] = []
    if report_failure:
        from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import report

        def fail_render(saved: dict[str, object]) -> dict[str, bytes]:
            assert saved['status'] == 'SUCCEEDED'
            at_render.append(run_record.read_bytes())
            raise RuntimeError('private renderer detail')

        monkeypatch.setattr(report, 'report_files', fail_render)

    args = ['run', '--config', str(path), '--root', str(tmp_path), '--run-id', config.RUN_ID,
            '--deadline-utc', fakes.DEADLINE.isoformat()]
    assert cli.main(args) == (4 if report_failure else 0)
    output = capsys.readouterr()
    if report_failure:
        assert output.out == '' and 'private renderer detail' not in output.err
        terminal = json.loads(output.err)
        assert (terminal['status'], terminal['reason']) == ('FAILED', 'REPORT_FAILED')
        assert at_render == [run_record.read_bytes()]
        assert list((tmp_path / 'result' / config.RUN_ID).iterdir()) == []

    # read_saved also verifies the digest of every committed checkpoint.
    saved = read_saved(tmp_path, config.RUN_ID)
    summary = cast(dict[str, object], saved['summary'])
    assert saved['status'] == 'SUCCEEDED' and summary['phase'] == 'COMPLETE'
    assert len(updates) == config.CAPS['optimizer_updates']
    assert calls == []
