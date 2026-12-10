from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import key_archive
from numpy.typing import NDArray
from plugin_isolation import forbidden
from test_aes128_prediction_frontier_data import _meter

from cipher_lab.execution import Stopped

_ROOT = Path(__file__).resolve().parents[1]
_CIPHER = 'cipher_lab.ciphers.aes128'
Bytes = NDArray[np.uint8]
Provider = Callable[[Bytes, bytes], dict[str, Bytes]]


def test_recipe_stdlib_and_complete_accounting() -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import config as old
    from cipher_lab_plugins.direct_block.aes128_routed_lstm import config as model
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config

    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c',
         'import json,sys; from cipher_lab_plugins.direct_block.aes128_stage_diagnostic '
         'import config; assert not any(n.startswith(("numpy", "torch", "cipher_lab.")) '
         'for n in sys.modules); print(json.dumps(config.recipe()))'],
        cwd=_ROOT, capture_output=True, text=True, check=True,
    )
    recipe = json.loads(result.stdout)
    assert recipe == json.loads((_ROOT / 'configs/direct-block-aes128-stage-diagnostic.json')
                               .read_text(encoding='utf-8'))
    assert config.RUN_ID == 'innovation2-aes128-stage-diagnostic-20261209'
    assert config.METHOD == 'direct-block-aes128-stage-diagnostic-v1'
    assert config.SOURCE_PIN_ENV == 'AES128_STAGE_DIAGNOSTIC_SOURCE_SHA256'
    assert config.MODEL_IDENTITY == model.MODEL_IDENTITY == recipe['model_identity']
    assert config.TARGETS == ('initial_ark', 'subbytes') and config.KEYS == (1,)
    assert config.CHECKPOINT_BYTES == 32 * 2**20 and config.WALL_SECONDS == 3600
    assert config.SPLIT_ROWS == old.SPLIT_ROWS
    assert (config.SPLIT_SEED, config.DOMAIN) == (old.SPLIT_SEED, old.DOMAIN)
    assert config.optimizer_options() == old.optimizer_options()
    assert config.steps_per_fit() == 10_240
    assert config.work_caps() == {
        'fits': 2, 'train_presentations': 5_242_880, 'train_forward_rows': 262_144,
        'dev_forward_rows': 16_384, 'test_forward_rows': 131_072, 'label_blocks': 409_600,
    }
    assert config.CAPS == config.count_caps() == {
        'real_blocks': 409_600, 'null_words': 0, 'optimizer_updates': 20_480,
        'forward_rows': 5_652_480,
    }
    assert config.count_caps(kat_blocks=config.KAT_BLOCKS)['real_blocks'] == 409_603
    assert recipe['accuracy_interval']['family'] == 2
    assert recipe['position_interval']['family'] == 256
    assert recipe['targets'] == ['initial_ark', 'subbytes']
    assert 'rounds' not in recipe and recipe['keys'] == [1]
    assert recipe['selection'] == 'fixed e20' and recipe['retry_count'] == 0
    assert config.HISTORICAL_RUN_ID == 'innovation2-aes128-routed-lstm-20261209'
    assert config.HISTORICAL_RUN_SHA256 == (
        '1bed073588ff603aac72e874935a29118780746256d0ce0c020ad58f096d8aea')
    assert config.KEY_BATCH_SHA256 == (
        '7bd9f2b4723d206e55b8160aac4602c1c432eeedaccc970fdef4f6950b0f5de2')
    assert config.PLAINTEXT_SHA256 == {
        'train': 'd557f2753fea14b90b4fd9767e2c1359f1c84fd38e543d223ac7c3a403193765',
        'dev': '97f197aa2af705978bd441f12cfba3af28723fb0628a73cd4ada8c63ea696de6',
        'test': '367c62a90a4c4ffef5073ca9e54362f1fa1cf5c9d0714b67f9d76b37b9d34a19',
    }
    for bad in (-1, True):
        with pytest.raises(ValueError, match='KAT'):
            config.count_caps(kat_blocks=bad)


def test_local_recipe_counts_follow_same_ceiling_update_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config

    monkeypatch.setattr(config, 'SPLIT_ROWS', {'train': 5, 'dev': 2, 'test': 3})
    monkeypatch.setattr(config, 'EPOCHS', 3)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    assert config.steps_per_fit() == 9
    assert config.count_caps(kat_blocks=3) == {
        'real_blocks': 23, 'null_words': 0, 'optimizer_updates': 18, 'forward_rows': 50,
    }


def _install(monkeypatch: pytest.MonkeyPatch, provider: Provider) -> None:
    module = ModuleType(_CIPHER)
    setattr(module, 'initial_layers', provider)
    monkeypatch.setitem(sys.modules, _CIPHER, module)


@pytest.fixture
def fixture_data(monkeypatch: pytest.MonkeyPatch) -> tuple[bytes, dict[str, Bytes]]:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config, data

    raw = bytes(range(32))  # Public fixture only; no private file is ever opened.
    points = {}
    for index, (split, rows) in enumerate((('train', 5), ('dev', 2), ('test', 3))):
        value = np.zeros((rows, 16), dtype=np.uint8)
        value[:, 0] = np.arange(index * 10, index * 10 + rows, dtype=np.uint8)
        points[split] = value
    monkeypatch.setattr(config, 'SPLIT_ROWS', {k: len(v) for k, v in points.items()})
    monkeypatch.setattr(config, 'CHUNK_ROWS', 2)
    monkeypatch.setattr(config, 'KEY_BATCH_SHA256', sha256(raw).hexdigest())
    monkeypatch.setattr(config, 'PLAINTEXT_SHA256', {
        k: sha256(v.tobytes()).hexdigest() for k, v in points.items()})
    monkeypatch.setenv('AES128_KEY_ARCHIVE', '/fixture-only/not-opened/keys.bin')
    monkeypatch.setenv('AES128_KEY_ARCHIVE_SHA256', sha256(raw).hexdigest())
    monkeypatch.setattr(key_archive, 'read', lambda path, pin: raw)

    def sample(slot: int, split: str, rows: int, seed: int, domain: str) -> Bytes:
        assert (slot, seed, domain) == (1, 20261209, 'cipher-lab/aes128-prediction-frontier/v1')
        assert rows == len(points[split])
        return points[split]

    monkeypatch.setattr(data, '_sample_plaintexts', sample)
    return raw, points


def test_same_old_sampler_without_executing_scientific_sampling() -> None:
    from cipher_lab_plugins.direct_block.aes128_prediction_frontier import data as old
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import data

    assert data.Panel is old.Panel
    assert data._sample_plaintexts is old._sample_plaintexts


def test_two_targets_three_splits_once_label_only_and_exact_requested_meter(
    monkeypatch: pytest.MonkeyPatch, fixture_data: tuple[bytes, dict[str, Bytes]],
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config, data

    raw, points = fixture_data
    calls: list[bytes] = []
    samples: list[str] = []
    sample = data._sample_plaintexts

    def observed(slot: int, split: str, rows: int, seed: int, domain: str) -> Bytes:
        samples.append(split)
        return sample(slot, split, rows, seed, domain)

    monkeypatch.setattr(data, '_sample_plaintexts', forbidden)
    meter = _meter()

    def provider(chunk: Bytes, key: bytes) -> dict[str, Bytes]:
        assert key == raw[:16] and not chunk.flags.writeable
        assert 0 < len(chunk) <= 2
        calls.append(chunk.tobytes())
        return {'initial_ark': chunk ^ np.uint8(1), 'subbytes': chunk ^ np.uint8(2)}

    _install(monkeypatch, forbidden)
    panels = data.production(meter)
    monkeypatch.setattr(data, '_sample_plaintexts', observed)
    _install(monkeypatch, provider)
    assert meter.snapshot()['attempted_real_blocks'] == 0
    expected = {'key_ids': ['K01'], 'key_batch_sha256': sha256(raw).hexdigest()}
    assert panels.key_audit == expected
    audit = panels.key_audit
    cast(list[str], audit['key_ids']).append('K02')
    audit['key_batch_sha256'] = 'mutated'
    assert panels.key_audit == expected
    assert not hasattr(panels, '__dict__') and raw[:16].hex() not in repr(panels)
    assert not any(name in vars(data) for name in ('keys', 'key', 'raw'))
    monkeypatch.delenv('AES128_KEY_ARCHIVE')
    monkeypatch.delenv('AES128_KEY_ARCHIVE_SHA256')
    for target, mask in (('initial_ark', 1), ('subbytes', 2)):
        for split in ('test', 'train', 'dev'):
            panel = panels.panel(target, split)
            assert type(panel) is data.Panel
            assert panel.plaintext_sha256 == config.PLAINTEXT_SHA256[split]
            assert panel.labels.tobytes() == np.unpackbits(
                points[split] ^ np.uint8(mask), axis=1, bitorder='big').tobytes()
            with pytest.raises(ValueError, match='already requested'):
                panels.panel(target, split)
    assert samples == ['test', 'train', 'dev']
    assert len(calls) == 12  # 2+3+1 chunks per target, never a cached second label target.
    assert meter.snapshot()['attempted_real_blocks'] == 20
    assert meter.snapshot()['completed_real_blocks'] == 20
    public = json.dumps(panels.key_audit)
    assert all(word not in public for word in ('labels', 'positive_counts', 'label_sha', 'path'))


def test_reentrant_request_does_not_consume_second_target(
    monkeypatch: pytest.MonkeyPatch, fixture_data: tuple[bytes, dict[str, Bytes]],
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import data

    panels = data.production(_meter())

    def provider(chunk: Bytes, key: bytes) -> dict[str, Bytes]:
        with pytest.raises(ValueError, match='already active'):
            panels.panel('subbytes', 'train')
        return {'initial_ark': chunk.copy(), 'subbytes': chunk.copy()}

    _install(monkeypatch, provider)
    panels.panel('initial_ark', 'train')
    assert len(panels.panel('subbytes', 'train')) == 5


@pytest.mark.parametrize('failure', ['raise', 'shape', 'target', 'dtype', 'alias', 'shared'])
def test_provider_failure_redacted_nonrefundable_and_globally_fail_closed(
    monkeypatch: pytest.MonkeyPatch, fixture_data: tuple[bytes, dict[str, Bytes]], failure: str,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import data

    def provider(chunk: Bytes, key: bytes) -> dict[str, Bytes]:
        if failure == 'raise':
            raise RuntimeError(f'PRIVATE {key.hex()} /private/key/path')
        a, b = chunk.copy(), chunk.copy()
        if failure == 'shape':
            b = b[:, :15]
        elif failure == 'target':
            return {'initial_ark': a, 'wrong': b}
        elif failure == 'dtype':
            b = cast(Bytes, b.astype(np.int8))
        elif failure == 'alias':
            b = chunk
        elif failure == 'shared':
            b = a
        return {'initial_ark': a, 'subbytes': b}

    _install(monkeypatch, provider)
    meter = _meter()
    panels = data.production(meter)
    with pytest.raises(Stopped, match='ORACLE_FAILED|ORACLE_RESPONSE') as error:
        panels.panel('initial_ark', 'train')
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert 'PRIVATE' not in str(error.value)
    assert meter.snapshot()['attempted_real_blocks'] == 2
    assert meter.snapshot()['completed_real_blocks'] == 0
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('initial_ark', 'train')
    with pytest.raises(ValueError, match='earlier request'):
        panels.panel('subbytes', 'test')


@pytest.mark.parametrize('failure', ['pin', 'digest', 'read'])
def test_fixed_historical_key_archive_pin_before_sampling(
    monkeypatch: pytest.MonkeyPatch, fixture_data: tuple[bytes, dict[str, Bytes]], failure: str,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config, data

    monkeypatch.setattr(data, '_sample_plaintexts', forbidden)
    if failure == 'pin':
        monkeypatch.setenv('AES128_KEY_ARCHIVE_SHA256', '0' * 64)
        monkeypatch.setattr(key_archive, 'read', forbidden)
    elif failure == 'digest':
        monkeypatch.setattr(config, 'KEY_BATCH_SHA256', '0' * 64)
        monkeypatch.setenv('AES128_KEY_ARCHIVE_SHA256', '0' * 64)
    else:
        def bad_read(path: Path, pin: str) -> bytes:
            raise RuntimeError('private archive path')
        monkeypatch.setattr(key_archive, 'read', bad_read)
    meter = _meter()
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        data.production(meter)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert meter.snapshot()['attempted_real_blocks'] == 0


@pytest.mark.parametrize('failure', ['sha', 'duplicate', 'cross_split'])
def test_plaintext_audit_and_disjointness_fail_before_oracle(
    monkeypatch: pytest.MonkeyPatch, fixture_data: tuple[bytes, dict[str, Bytes]], failure: str,
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config, data

    _, points = fixture_data
    if failure == 'sha':
        monkeypatch.setattr(config, 'PLAINTEXT_SHA256',
                            {**config.PLAINTEXT_SHA256, 'dev': '0' * 64})
    elif failure == 'duplicate':
        points['dev'][1] = points['dev'][0]
    else:
        points['dev'][0] = points['train'][0]
    if failure != 'sha':
        monkeypatch.setattr(config, 'PLAINTEXT_SHA256', {
            k: sha256(v.tobytes()).hexdigest() for k, v in points.items()})
    _install(monkeypatch, lambda p, k: {'initial_ark': p.copy(), 'subbytes': p.copy()})
    meter = _meter()
    panels = data.production(meter)
    if failure == 'cross_split':
        panels.panel('initial_ark', 'train')
    before = meter.snapshot()['attempted_real_blocks']
    with pytest.raises(ValueError, match='plaintext'):
        panels.panel('initial_ark', 'dev')
    assert meter.snapshot()['attempted_real_blocks'] == before
    with pytest.raises(ValueError, match='earlier request'):
        panels.panel('subbytes', 'test')


def test_invalid_coordinates_and_insufficient_budget_never_call_provider(
    monkeypatch: pytest.MonkeyPatch, fixture_data: tuple[bytes, dict[str, Bytes]],
) -> None:
    from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import data

    _install(monkeypatch, forbidden)
    meter = _meter(real_blocks=1)
    panels = data.production(meter)
    for target, split in (('r1', 'train'), ('initial_ark', 'TEST'), (True, 'train'),
                          ('subbytes', [])):
        with pytest.raises(ValueError, match='invalid panel'):
            panels.panel(cast(str, target), cast(str, split))
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        panels.panel('initial_ark', 'train')
    assert meter.snapshot()['attempted_real_blocks'] == 0
