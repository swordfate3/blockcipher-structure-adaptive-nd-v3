"""Strict loader exercised only in a guarded artificial CPU child."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from cipher_lab_plugins.direct_block.routed64_completion import config

from cipher_lab.artifacts import ArtifactError, RunStore


def test_cpu_loader_without_optimizer_and_delayed_audit() -> None:
    script = r"""
import os, secrets
os.urandom = lambda n: bytes(n)
secrets.randbits = lambda n: 0
import torch
from torch import nn
from cipher_lab_plugins.direct_block.routed64_completion import runtime, identity, config
from cipher_lab_plugins.direct_block.cube_compare import checkpoint
from routed64_completion_test_guard import install, forbidden
install()
made = []
class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[.25, -.5]], dtype=torch.float32))
        self.register_buffer('fixed', torch.tensor([1, 0], dtype=torch.int64))
    def forward(self, x):
        return x @ self.weight.T

def build(cipher, rounds, seed):
    m = Tiny()
    made.append(m)
    return m
runtime.model.build = build
slot = config.SLOTS[0]
key, source = 'a'*64, 'b'*64
desc = identity.descriptor(slot, key_sha256=key, source_sha256=source)
raw = checkpoint.dump(Tiny(), identity=identity.literal(desc), max_bytes=config.CHECKPOINT_BYTES)
# Factory creation must not inspect an audit populated only after make_panels.
audit = {}
factory = runtime.make_engine_factory(torch.device('cpu'), audit, source_sha256=source)
assert callable(factory)
predictor = runtime.load_predictor(raw, torch.device('cpu'), slot=slot,
                                   key_sha256=key, source_sha256=source)
assert not predictor.training and all(not p.requires_grad for p in predictor.parameters())
assert torch.equal(predictor(torch.tensor([[1., 2.]])), torch.tensor([[-.75]]))
for wrong_slot, wrong_key, wrong_source in ((slot, 'c'*64, source),
        (slot, key, 'd'*64), (config.SLOTS[2], key, source),
        ('skinny-r1-k01', key, source)):
    try:
        runtime.load_predictor(raw, torch.device('cpu'), slot=wrong_slot,
                               key_sha256=wrong_key, source_sha256=wrong_source)
    except ValueError:
        m = made[-1]
        assert m.weight._version == 0 and torch.equal(m.weight, torch.tensor([[.25, -.5]]))
    else:
        raise AssertionError('accepted wrong identity')
from io import BytesIO
for fault in ('fixed', 'wiring', 'nan'):
    obj = torch.load(BytesIO(raw), weights_only=True, map_location='cpu')
    if fault == 'fixed': obj['state']['fixed'][0] = 9
    elif fault == 'nan': obj['state']['weight'][0,0] = float('nan')
    else:
        bad = dict(desc, wiring_sha256='e'*64)
        obj['identity'] = identity.literal(bad)
    out = BytesIO(); torch.save(obj, out)
    try:
        runtime.load_predictor(out.getvalue(), torch.device('cpu'), slot=slot,
                               key_sha256=key, source_sha256=source)
    except ValueError:
        assert made[-1].weight._version == 0
    else: raise AssertionError('accepted damaged checkpoint')
# Artificial engine assembly tests the delayed SAME dict; no real optimizer.
audit.update(key_sha256={'simon': {'k01': key, 'k02': 'c'*64}},
             key_archive_ids={'simon': 'routed64-v1'},
             key_archives={'routed64-v1': {'bytes': 80, 'sha256': config.KEY_ARCHIVE_SHA256},
                           'simeck-cham-v1': {'bytes': 64, 'sha256': 'd'*64}})
config.PARAMETERS['simon', 1] = 2
seen = []
def fake_optimizer(parameters, **options):
    seen.append(options)
    return tuple(parameters)
torch.optim.RMSprop = fake_optimizer
# Equal old80/new64 identities must fail before model/optimizer assembly.
audit['key_archives']['simeck-cham-v1']['sha256'] = config.KEY_ARCHIVE_SHA256
before = len(made)
try:
    factory(slot, {})
except ValueError:
    assert len(made) == before and not seen
else:
    raise AssertionError('accepted old80 SHA as new64 archive')
audit['key_archives']['simeck-cham-v1']['sha256'] = 'd'*64
arm = {}
engine = factory(slot, arm)
assert arm['checkpoint_identity'] == identity.literal(desc)
assert seen == [dict(config.optimizer_options())]
engine.restore(raw)
engine.activate()
print('ARTIFICIAL_LOADER_OK')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "ARTIFICIAL_LOADER_OK" in result.stdout


def test_real_store_opaque_32_64_mib_caps(tmp_path: Path) -> None:
    slot = config.SLOTS[0]
    store = RunStore.claim(
        tmp_path,
        "opaque-cap-fixture",
        output_bytes=256 * 2**20,
        needs_models=True,
        model_slots=(slot,),
        source_supplier=lambda: {"cipher_lab_plugins/public.py": "a" * 64},
    )
    raw = b"opaque-public-fixture".ljust(32 * 2**20 + 1, b".")
    from hashlib import sha256

    digest = sha256(raw).hexdigest()
    ref = store.write_model(slot, raw)
    assert store.read_model(ref, digest, config.CHECKPOINT_BYTES) == raw
    with pytest.raises(ArtifactError):
        store.read_model(ref, digest, 32 * 2**20)
    # The first writer is sealed; release only this test's disposable opaque file
    # before the independent corruption case (also supports a 64 MiB tmpfs).
    (tmp_path / "models" / "opaque-cap-fixture" / f"{slot}.pt").unlink()
    other = RunStore.claim(
        tmp_path,
        "opaque-corrupt-fixture",
        output_bytes=256 * 2**20,
        needs_models=True,
        model_slots=(slot,),
        source_supplier=lambda: {"cipher_lab_plugins/public.py": "a" * 64},
    )
    ref = other.write_model(slot, raw)
    path = tmp_path / "models" / "opaque-corrupt-fixture" / f"{slot}.pt"
    with path.open("r+b") as stream:
        stream.write(b"!")
    with pytest.raises(ArtifactError, match="HASH_MISMATCH"):
        other.read_model(ref, digest, config.CHECKPOINT_BYTES)
