"""Construct/dump/restore only, public initialized tensors; never forward or step."""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any, cast

if __name__ == '__main__':
    import secrets

    from test_aes128_routed_lstm_geometry import install_artificial_child_guard

    install_artificial_child_guard()
    os.urandom = lambda size: bytes(size)
    secrets.randbits = lambda k: 0

import pytest
import torch
from cipher_lab_plugins.direct_block.aes128_routed_lstm.model import build
from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config, runtime
from cipher_lab_plugins.direct_block.cube_compare import checkpoint
from cipher_lab_plugins.direct_block.cube_compare.engine import TorchEngine


def test_same_model_strict_target_archives_without_forward() -> None:
    path = Path(__file__).resolve()
    child = subprocess.run([sys.executable, '-B', str(path)], cwd=path.parents[1],
                           env={**os.environ, 'PYTHONPATH': 'src:plugins:tests',
                                'CUDA_VISIBLE_DEVICES': ''},
                           capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stdout + child.stderr
    assert 'completed_updates=0; forward_rows=0' in child.stdout


def _check(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('actual forward/optimizer update forbidden')

    monkeypatch.setattr(torch.optim.RMSprop, 'step', forbidden)
    arms: list[dict[str, object]] = [{}, {}]
    a = cast(TorchEngine, runtime.make_engine(torch.device('cpu'), 'initial_ark', arms[0]))
    b = cast(TorchEngine, runtime.make_engine(torch.device('cpu'), 'subbytes', arms[1]))
    assert a is not b and a._model is not b._model
    assert type(a._model) is type(build(73))
    assert sum(p.numel() for p in a._model.parameters()) == 4_017_728
    assert all(torch.equal(value, b._model.state_dict()[name])
               for name, value in a._model.state_dict().items())
    monkeypatch.setattr(type(a._model), 'forward', forbidden)
    raw = a.dump()
    assert 2**20 < len(raw) <= 32 * 2**20
    a.restore(raw)
    with pytest.raises(ValueError):
        b.restore(raw)
    old = checkpoint.dump(a._model, identity='direct-block-aes128-routed-lstm-v1/r1-k01/e20',
                          max_bytes=config.CHECKPOINT_BYTES)
    with pytest.raises(ValueError):
        a.restore(old)
    record = cast(dict[str, Any], torch.load(BytesIO(raw), weights_only=True))
    buffer_name = next(name for name, _ in a._model.named_buffers())
    record['state'][buffer_name].reshape(-1)[0] += 1
    changed = BytesIO()
    torch.save(record, changed)
    with pytest.raises(ValueError, match='fixed buffer'):
        a.restore(changed.getvalue())
    optimizer = a._optimizer
    assert isinstance(optimizer, torch.optim.RMSprop)
    assert optimizer.defaults['lr'] == .001 and optimizer.defaults['alpha'] == .9
    assert optimizer.defaults['eps'] == 1e-7
    assert arms[0]['checkpoint_identity'] == f'{config.METHOD}/initial_ark/e20'
    assert arms[0]['model_identity'] == config.MODEL_IDENTITY
    assert arms[0]['parameters'] == arms[0]['trainable_parameters'] == 4_017_728
    assert not optimizer.state


def test_real_public_nist_kat_three_blocks_no_private_archive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import key_archive
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic.training import public_kat

    from cipher_lab.config import Policy
    from cipher_lab.execution import Clocks, Meter

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('private archive forbidden even in public KAT')

    monkeypatch.setattr(key_archive, 'read', forbidden)
    monkeypatch.setattr(key_archive, 'prepare', forbidden)
    policy = Policy(2, 60., 60., (datetime.now(UTC) + timedelta(minutes=1)).isoformat(),
                    3, 0, 0, 2**20, 0, 0)
    meter = Meter(policy, Clocks(), lambda: 0)
    public_kat(meter)
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 3
    for kind in ('optimizer_updates', 'forward_rows', 'null_words'):
        assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == 0
    print('public_NIST_KAT=PASS; real_blocks=3; private_reads=0; updates=0; forwards=0')


@pytest.mark.parametrize('target', ['r1-k01', 'r0', '', 'SUBBYTES'])
def test_target_names_not_round_aliases(target: str) -> None:
    with pytest.raises(ValueError):
        runtime.make_engine(torch.device('cpu'), target, {})


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        _check(patch)
    print('completed_updates=0; forward_rows=0')
