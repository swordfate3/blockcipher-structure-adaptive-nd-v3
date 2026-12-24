"""Task3 artificial-only contracts: no cipher, entropy, real RNG or NN execution."""
from __future__ import annotations

import io
import json
import struct
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray


def full_recipe() -> Any:
    from cipher_lab_plugins.innovation1.arx_config import ArxRecipe, ArxTask

    # CHAM is an arbitrary coordinate fixture, NOT a proposed formal task.
    return ArxRecipe(tasks=(
        ArxTask('SPECK', 'SPECK64/128', 7, (0x80, 0x80000000)),
        ArxTask('LEA', 'LEA128/128', 10, (0x80000000,) * 3 + (0x80000004,)),
        ArxTask('CHAM', 'CHAM64/128-80', 3, (1, 0, 0, 0)),
    ))


def test_protocol_counts_and_blocked_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1 import arx_config as config

    recipe = full_recipe()
    counts = config.estimate(recipe)
    assert counts['fits'] == 6
    assert counts['optimizer_updates'] == 30720
    assert counts['train_forward_rows'] == 62914560
    assert counts['dev_forward_rows'] == 7864320
    assert counts['test_forward_rows'] == 1572864
    assert counts['forward_rows'] == 72351744
    assert counts['real_blocks'] == 8650752
    assert counts['null_blocks'] == 0
    assert counts['pairs'] == 4325376
    assert config.learning_rate(recipe, 0) == pytest.approx(.001)
    assert config.learning_rate(recipe, 5119) == pytest.approx(.0001)
    for update in (True, -1, 5120):
        with pytest.raises(ValueError):
            config.learning_rate(recipe, update)
    monkeypatch.setattr(config, 'FORMAL_RECIPE', None)
    assert config.FORMAL_RECIPE is None
    with pytest.raises(ValueError, match='ARX_PROTOCOL_NOT_FROZEN'):
        config.parse_config(json.dumps(recipe.to_dict()))
    with pytest.raises(ValueError, match='ARX_PROTOCOL_NOT_FROZEN'):
        config.official(recipe, recipe.run_id)


def test_production_formal_freeze_non_science() -> None:
    from dataclasses import FrozenInstanceError
    from pathlib import Path

    from cipher_lab_plugins.innovation1 import arx_config as config
    from cipher_lab_plugins.innovation1.config import Optimizer, Training, load_config

    formal = config.FORMAL_RECIPE
    assert formal is not None
    assert formal.tasks == (
        config.ArxTask('SPECK', 'SPECK64/128', 7, (0x80, 0x80000000)),
        config.ArxTask('LEA', 'LEA128/128', 10, (0x80000000,) * 3 + (0x80000004,)),
        config.ArxTask('CHAM', 'CHAM64/128-80', 25, (0x8000, 0x4000, 0, 0)),
    )
    assert formal.run_id == 'innovation1-arx-public-adapter-20261204-01'
    assert formal.namespace == 'innovation1-arx-public-adapter-v1-20261204'
    assert formal.output_root == r'G:\lxy\shared-m-cipher-nd-runs\20261204-arx-public-adapter-01'
    assert formal.host == 'DESKTOP-BBLPACJ'
    assert formal.gpu_identity == 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
    assert formal.resources == config.ArxResources(device_kind='cuda')
    assert formal.training == Training(epochs=10, batches_per_epoch=512, batch_groups=2048,
        dev_groups=131072, test_groups=262144, eval_batch_groups=4096, pairs_per_group=1)
    assert formal.optimizer == Optimizer(schedule='fit-cosine')
    assert formal.seeds == config.ArxSeeds()
    assert formal.modes == ('generic', 'wired')
    with pytest.raises(FrozenInstanceError):
        setattr(formal, 'run_id', 'changed')
    path = Path('configs/innovation1-arx-public-adapter.json')
    assert load_config(path) == formal
    assert config.parse_config(path.read_bytes()) == formal
    assert config.official(formal, formal.run_id) is formal
    # Every top-level value is part of exact production identity, not just tasks.
    alternatives = dict(tasks=full_recipe().tasks, method='other', run_id='other',
        namespace='other', output_root='other', host='other', gpu_identity='other',
        modes=('wired', 'generic'), training=replace(formal.training, epochs=9),
        optimizer=replace(formal.optimizer, weight_decay=.1),
        resources=replace(formal.resources, device_kind='cpu'),
        seeds=replace(formal.seeds, init=1))
    for field, value in alternatives.items():
        changed = replace(formal, **{field: value})
        with pytest.raises(ValueError):
            config.official(changed, formal.run_id)
        with pytest.raises(ValueError):
            config.parse_config(json.dumps(changed.to_dict()))
    with pytest.raises(ValueError, match='ARX_CONFIG_EXACT'):
        config.official(formal, 'other')
    # Freezing production does not revoke the manual artificial lifecycle API.
    config.validate(full_recipe())
    config.validate(small_recipe())
    config.validate(replace(small_recipe(), resources=config.ArxResources(device_kind='cpu')))
    provenance = json.loads(Path('docs/provenance.json').read_text())
    gate = provenance['arx_cpu_gate']
    assert gate['status'] == 'PASSED_CLOSED' and gate['execution_count'] == 1
    assert gate['rerun_permitted'] is False
    assert (gate['tests_passed'], gate['optimizer_updates'], gate['forward_rows']) == (2, 6, 72)
    assert gate['runtime_full_owner_science'] == 'NOT_VALIDATED'
    for cipher in ('speck64', 'lea', 'cham'):
        record = next(r for r in provenance['extractions']
                      if r['destination'] == f'src/cipher_lab/ciphers/{cipher}.py')
        assert record['numeric_validation'] == 'NOT_EXECUTED'  # Preserved Task2 snapshot.
        assert record['current_numeric_validation'] == 'PASSED_CLOSED'
        assert 'historical Task2 snapshot' in record['validation_scope']


def small_recipe() -> Any:
    recipe = full_recipe()
    return replace(recipe, namespace='manual-arx', training=replace(
        recipe.training, epochs=2, batches_per_epoch=2, batch_groups=3,
        dev_groups=6, test_groups=6, eval_batch_groups=3))


class SequenceRng:
    """Explicit artificial numbers/order, NEVER calls a real RNG, even seeded."""

    domains: list[int] = []

    def __init__(self, seed: int) -> None:
        self.domains.append(seed)
        self._values: Iterator[int] = iter((0x81, 0x102, 0x203, 0x304))

    def getrandbits(self, bits: int) -> int:
        return next(self._values) & ((1 << bits) - 1)

    def shuffle(self, values: list[Any]) -> None:
        values.reverse()


class Ledger:
    def __init__(self, fail_check: int = 0) -> None:
        self.events: list[tuple[str, int]] = []
        self.fail_check = fail_check
        self.checks = 0

    def reserve(self, kind: str, amount: int) -> None:
        assert kind == 'real_blocks'
        self.events.append(('reserve', amount))

    def complete(self, kind: str, amount: int) -> None:
        assert kind == 'real_blocks'
        self.events.append(('complete', amount))

    def check(self) -> None:
        self.checks += 1
        self.events.append(('check', 0))
        if self.checks == self.fail_check:
            raise RuntimeError('private text must not escape')


class CaptureOracle:
    def __init__(self, ledger: Ledger, fail_call: int = 0, alias: bool = False) -> None:
        self.ledger = ledger
        self.calls: list[tuple[NDArray[Any], NDArray[Any], int]] = []
        self.fail_call = fail_call
        self.alias = alias

    def __call__(self, state: NDArray[Any], keys: NDArray[Any], rounds: int) -> NDArray[Any]:
        assert self.ledger.events[0][0] == 'reserve'
        assert not state.flags.writeable and not keys.flags.writeable
        self.calls.append((state.copy(), keys.copy(), rounds))
        if len(self.calls) == self.fail_call:
            raise RuntimeError('SECRET_ORACLE_DETAIL')
        if self.alias:
            return state
        # Prewritten artificial output; no cryptographic transformation.
        return np.full(state.shape, 0x80 if len(self.calls) % 2 else 0x101, dtype=state.dtype)


class FixedPrivate:
    def __init__(self, ledger: Ledger) -> None:
        self.calls = 0
        self.ledger = ledger

    def __call__(self, size: int) -> bytes:
        assert size == 16 and self.ledger.events[0][0] == 'reserve'
        self.calls += 1
        return bytes(range(self.calls, self.calls + 16))


def selection_for(recipe: Any) -> dict[str, Any]:
    from cipher_lab_plugins.innovation1.arx_data import graph_sha

    return dict(schema=1, recipe=recipe.to_dict(), fits=[
        dict(id=f'{task.cipher}-{mode}', task=task.to_dict(), mode=mode,
             graph_sha256=graph_sha(task, mode), checkpoint_sha256='a' * 64,
             state_sha256='b' * 64, reloaded=True, frozen=True, eval=True)
        for task in recipe.tasks for mode in recipe.modes])


def test_strict_config_and_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1 import arx_config as config

    recipe = full_recipe()
    for cipher, variant, limit, diff in (
        ('SPECK', 'SPECK64/128', 27, (1, 0)),
        ('LEA', 'LEA128/128', 24, (0, 0, 0, 1)),
        ('CHAM', 'CHAM64/128-80', 80, (1, 0, 0, 0)),
    ):
        task = config.ArxTask(cipher, variant, limit, diff)
        assert task.key_bytes == 16 and task.block_bytes in (8, 16)
        for changes in ({'rounds': True}, {'rounds': 0}, {'rounds': limit + 1},
                        {'variant': 'other'}, {'difference': (0,) * task.s},
                        {'difference': (True,) + diff[1:]},
                        {'difference': (1 << task.w,) + diff[1:]},
                        {'difference': list(diff)}):
            with pytest.raises(ValueError):
                replace(task, **changes)
    invalid = [b'{"x":1,"x":2}', b' ' * (config.MAX_CONFIG_BYTES + 1), b'NaN', b'[]']
    for change in ({'extra': 1}, {'method': 1}, {'modes': ['wired', 'generic']}):
        invalid.append(json.dumps(recipe.to_dict() | change).encode())
    for invalid_raw in invalid:
        with pytest.raises(ValueError):
            config.parse_config(invalid_raw)
    # Test-owned frozen fixture, never a production fixture switch.
    monkeypatch.setattr(config, 'FORMAL_RECIPE', recipe)
    assert config.parse_config(json.dumps(recipe.to_dict()).encode()) is not None
    assert config.official(recipe, recipe.run_id) is recipe
    for path, bad in (('epochs', True), ('pairs_per_group', True), ('retries', False)):
        raw = recipe.to_dict()
        raw['training'][path] = bad
        with pytest.raises(ValueError):
            config.parse_config(json.dumps(raw))
        with pytest.raises(ValueError):
            config.official(replace(recipe, training=replace(recipe.training, **{path: bad})),
                            recipe.run_id)
    with pytest.raises(ValueError):
        config.official(replace(recipe, namespace='other'), recipe.run_id)
    with pytest.raises(ValueError):
        config.official(recipe, 'other')
    raw = recipe.to_dict()
    raw['optimizer']['weight_decay'] = 0  # Canonical JSON 0 != 0.0.
    with pytest.raises(ValueError):
        config.parse_config(json.dumps(raw))


@pytest.mark.parametrize('task_index', [0, 1, 2])
def test_sampling_pair_keys_and_accounting(monkeypatch: pytest.MonkeyPatch,
                                          task_index: int) -> None:
    from cipher_lab_plugins.innovation1 import arx_data as data

    monkeypatch.setattr(data, '_public_rng', SequenceRng)
    SequenceRng.domains = []
    recipe = small_recipe()
    task = recipe.tasks[task_index]
    ledger = Ledger()
    oracle = CaptureOracle(ledger)
    private = FixedPrivate(ledger)
    provider = data.ArxProvider(recipe, dict.fromkeys(('SPECK', 'LEA', 'CHAM'), oracle),
                                private, ledger)
    batch = provider.panel(task, 'train', 6)
    assert batch.groups == 6 and batch.labels[:, 0].tolist() == [1, 1, 1, 0, 0, 0]
    assert private.calls == 6 and len(oracle.calls) == 2
    p0, keys0, r0 = oracle.calls[0]
    p1, keys1, r1 = oracle.calls[1]
    assert r0 == r1 == task.rounds
    np.testing.assert_array_equal(keys0, keys1)
    width = task.w // 8
    for row in range(6):
        raw = bytes(range(row + 1, row + 17))
        assert keys0[row].tolist() == [int.from_bytes(raw[i:i + width], 'big')
                                      for i in range(0, 16, width)]
    assert len({tuple(row) for row in keys0.tolist()}) == 6
    np.testing.assert_array_equal(p1[:3], p0[:3] ^ np.asarray(task.difference, dtype=p0.dtype))
    assert p0[3:].tolist() == [[0x81, 0x102, 0x203, 0x304][:task.s]] * 3
    assert p1[3:].tolist() == p0[3:].tolist()  # Independent domains, explicit same fake values.
    assert len(SequenceRng.domains) == len(set(SequenceRng.domains)) == 10
    domain = data.public_seed(recipe, task, 'train', 0, 'p0')
    assert domain != data.public_seed(recipe, task, 'dev', 0, 'p0')
    assert domain != data.public_seed(recipe, task, 'train', 1, 'p0')
    assert domain != data.public_seed(recipe, task, 'train', 0, 'negative-p1')
    assert domain != data.public_seed(replace(recipe, namespace='other'), task, 'train', 0, 'p0')
    other_seed = replace(recipe, seeds=replace(recipe.seeds, sample=123))
    assert domain != data.public_seed(other_seed, task, 'train', 0, 'p0')
    assert ledger.events == [('reserve', 12), ('complete', 6), ('check', 0),
                             ('complete', 6), ('check', 0)]
    assert batch.ciphertext[0, 0, :width].tolist() == list((0x80).to_bytes(width, 'big'))
    with pytest.raises(data.ArxDataError):
        provider.panel(task, 'train', 6)
    with pytest.raises(data.ArxDataError, match='STOPPED'):
        provider.panel(task, 'dev', 6)


@pytest.mark.parametrize('failure', ['second', 'first', 'alias', 'private', 'check', 'chunk'])
def test_sampling_failure_consumes_and_keeps_completed(monkeypatch: pytest.MonkeyPatch,
                                                       failure: str) -> None:
    from cipher_lab_plugins.innovation1 import arx_data as data

    monkeypatch.setattr(data, '_public_rng', SequenceRng)
    recipe = small_recipe()
    ledger = Ledger(fail_check=2 if failure == 'check' else 0)
    oracle = CaptureOracle(ledger, fail_call={'first': 1, 'second': 2, 'chunk': 3}.get(
        failure, 0), alias=failure == 'alias')
    private: Any = FixedPrivate(ledger)
    if failure == 'private':
        def bad_private(size: int) -> bytes:
            return b'bad'
        private = bad_private
    if failure == 'chunk':
        monkeypatch.setattr(data, 'CHUNK_PAIRS', 2)
    provider = data.ArxProvider(recipe, dict.fromkeys(('SPECK', 'LEA', 'CHAM'), oracle),
                                private, ledger)
    with pytest.raises(data.ArxDataError, match='^ARX_PANEL_FAILED$') as caught:
        provider.panel(recipe.tasks[0], 'dev', 6)
    assert caught.value.__suppress_context__
    assert 'SECRET' not in str(caught.value)
    completed = sum(n for event, n in ledger.events if event == 'complete')
    assert completed == {'second': 6, 'first': 0, 'alias': 0, 'private': 0,
                         'check': 12, 'chunk': 4}[failure]
    events = ledger.events.copy()
    with pytest.raises(data.ArxDataError, match='STOPPED'):
        provider.panel(recipe.tasks[0], 'dev', 6)
    assert ledger.events == events


def test_fresh_test_selection_and_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1 import arx_data as data

    monkeypatch.setattr(data, '_public_rng', SequenceRng)
    recipe = small_recipe()
    good = selection_for(recipe)
    for mutate in ('empty', 'missing', 'duplicate', 'graph', 'bool', 'recipe', 'sha', 'extra'):
        selection = json.loads(json.dumps(good))
        if mutate == 'empty':
            selection = {'ready': True}
        elif mutate == 'missing':
            selection['fits'].pop()
        elif mutate == 'duplicate':
            selection['fits'][1] = selection['fits'][0]
        elif mutate == 'graph':
            selection['fits'][0]['graph_sha256'] = 'c' * 64
        elif mutate == 'bool':
            selection['fits'][0]['frozen'] = 1
        elif mutate == 'recipe':
            selection['recipe']['training']['retries'] = False
        elif mutate == 'sha':
            selection['fits'][0]['checkpoint_sha256'] = 'not-a-sha'
        else:
            selection['fits'][0]['extra'] = True
        with pytest.raises(ValueError, match='ARX_SELECTION_INVALID'):
            data.FreshTests(recipe, {}, lambda size: b'', Ledger(), selection=selection)
    ledger = Ledger()
    oracle = CaptureOracle(ledger)
    oracles = dict.fromkeys(('SPECK', 'LEA', 'CHAM'), oracle)
    fresh = data.FreshTests(recipe, oracles, FixedPrivate(ledger), ledger, selection=good)
    assert not ledger.events  # No TEST encryption at construction.
    good['fits'].clear()  # Validation is a snapshot; no later mutable truthy capability.
    assert fresh.panel(recipe.tasks[0]).split == 'test'
    with pytest.raises(data.ArxDataError):
        fresh.panel(recipe.tasks[0])
    provider = data.ArxProvider(recipe, oracles, FixedPrivate(ledger), ledger)
    with pytest.raises(data.ArxDataError):
        provider.panel(recipe.tasks[0], 'test', 6)


def artificial_panel(task: Any, rows: int = 6) -> Any:
    from cipher_lab_plugins.innovation1.arx_data import ArxBatch

    packed = np.zeros((rows, 2, task.block_bytes), dtype=np.uint8)
    packed[:, 0, 0] = 0x80
    packed[:, 1, -1] = 1
    packed[:, 0, 1] = np.arange(rows, dtype=np.uint8)
    return ArxBatch(packed, np.asarray([0, 1] * (rows // 2), dtype=np.uint8).reshape(rows, 1),
                    task, 'dev', 'manual-arx')


@pytest.mark.parametrize('task_index,rows', [(0, 2), (0, 6), (1, 6), (2, 2), (2, 6)])
def test_panel_roundtrip_and_paired_replay(monkeypatch: pytest.MonkeyPatch,
                                          task_index: int, rows: int) -> None:
    from cipher_lab_plugins.innovation1 import arx_data as data

    monkeypatch.setattr(data, '_public_rng', SequenceRng)
    recipe = small_recipe()
    panel = artificial_panel(recipe.tasks[task_index], rows)
    bits = panel.bits()
    assert bits.shape == (rows, 2, 4, 32) and bits.dtype == np.float32
    assert bits[0, 0, 0, 0] == bits[0, 1, panel.task.s - 1, panel.task.w - 1] == 1
    assert not bits[:, :, panel.task.s:, :].any()
    assert not bits[:, :, :, panel.task.w:].any()
    assert panel.slice(0, 1).groups == 1
    assert panel.slice(0, 1).labels.tolist() == [[0]]
    mutable_c = panel.ciphertext.copy()
    mutable_y = panel.labels.copy()
    cloned = data.ArxBatch(mutable_c, mutable_y, panel.task, panel.split, panel.namespace)
    mutable_c.fill(255)
    mutable_y.fill(1)
    assert cloned.digest() == panel.digest()  # No alias to caller-owned mutable arrays.
    for array in (panel.ciphertext, panel.labels, panel.ciphertext.base):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    original = panel.digest()
    assert replace(panel, split='train').digest() != original
    assert replace(panel, namespace='other').digest() != original
    changed_task = replace(panel.task, rounds=panel.task.rounds + 1)
    assert replace(panel, task=changed_task).digest() != original
    assert panel.slice(0, 1).digest() != original
    changed_diff = (panel.task.difference[0] ^ 2,) + panel.task.difference[1:]
    assert replace(panel, task=replace(panel.task, difference=changed_diff)).digest() != original
    for bad in (np.full((rows, 1), 2, dtype=np.uint8), np.zeros((rows, 1), dtype=np.float32)):
        with pytest.raises(ValueError):
            replace(panel, labels=bad)
    metadata = data.panel_metadata(panel, recipe, {'src/artificial.py': 'a' * 64})
    raw = data.encode_panel(panel, metadata)
    restored = data.decode_panel(raw, metadata)
    assert restored.digest() == original
    generic = data.ArxReplay(restored, recipe.seeds.shuffle).epoch(0, 3)
    wired = data.ArxReplay(panel, recipe.seeds.shuffle).epoch(0, 3)
    assert generic.panel_digest == wired.panel_digest == original
    assert generic.input_digest == wired.input_digest
    assert generic.order_digest == wired.order_digest
    assert generic.ordered_indices == tuple(reversed(range(rows)))
    expected_order = b''.join(struct.pack('>Q', i) for i in generic.ordered_indices)
    import hashlib
    assert generic.order_digest == hashlib.sha256(
        b'arx-replay-order-be-u64-v1\0' + bytes.fromhex(generic.input_digest)
        + struct.pack('>QQ', 0, rows) + expected_order).hexdigest()
    assert [batch.digest() for batch in generic] == [batch.digest() for batch in wired]
    assert [batch.groups for batch in generic] == ([2] if rows == 2 else [3, 3])
    next_epoch = data.ArxReplay(panel, recipe.seeds.shuffle).epoch(1, 3)
    assert next_epoch.order_digest != generic.order_digest
    assert panel.digest() == original
    for epoch, size in ((True, 1), (-1, 1), (0, True), (0, 0)):
        with pytest.raises(ValueError):
            data.ArxReplay(panel, recipe.seeds.shuffle).epoch(epoch, size)


def npy(array: NDArray[Any]) -> bytes:
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def archive(entries: list[tuple[str, bytes]], compression: int = zipfile.ZIP_STORED) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=compression) as target:
        for name, content in entries:
            target.writestr(name, content)
    return stream.getvalue()


def test_malicious_npz_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1 import arx_data as data

    recipe = small_recipe()
    panel = artificial_panel(recipe.tasks[1])
    meta = data.panel_metadata(panel, recipe, {'source': 'a' * 64})
    raw = data.encode_panel(panel, meta)
    with zipfile.ZipFile(io.BytesIO(raw)) as source:
        entries = [(item.filename, source.read(item)) for item in source.infolist()]
    by_name = dict(entries)
    # Test-only object NPY: no pickle payload or execution.
    object_header = io.BytesIO()
    np.lib.format.write_array_header_1_0(object_header, dict(
        descr='|O', fortran_order=False, shape=(6, 2, 16)))
    huge = io.BytesIO()
    np.lib.format.write_array_header_1_0(huge, dict(
        descr='|u1', fortran_order=False, shape=(2**60, 2, 16)))
    big_header = b'\x93NUMPY\x01\x00' + struct.pack('<H', 2000) + b' ' * 2000
    evil_arrays = [object_header.getvalue(), huge.getvalue(), big_header,
                   npy(np.asfortranarray(panel.ciphertext)),
                   npy(np.zeros((6, 2, 8), dtype=np.uint8)), by_name['ciphertext.npy'] + b'X']
    # Keep duplicate member rejection explicit without hiding zipfile's warning.
    with pytest.warns(UserWarning, match='Duplicate name'):
        duplicate = archive(entries + [entries[0]])
    invalid = [archive(entries[:-1]), archive(entries + [('extra.npy', npy(np.zeros(1)))]),
               archive(entries, zipfile.ZIP_DEFLATED), raw + b'trailing', duplicate]
    invalid.extend(archive([(name, value if name == 'ciphertext.npy' else content)
                            for name, content in entries]) for value in evil_arrays)
    invalid.append(archive([(name, npy(np.zeros(65537, dtype=np.uint8))
                             if name == 'metadata.npy' else content) for name, content in entries]))
    # Invalid shape/header/metadata dtypes, local-vs-central method, and giant raw bytes.
    invalid.extend(archive([(name, value if name == 'metadata.npy' else content)
                            for name, content in entries]) for value in (
        npy(np.zeros((1, 1), dtype=np.uint8)), npy(np.zeros(1, dtype=np.uint16))))
    forged_local = bytearray(raw)
    struct.pack_into('<H', forged_local, 8, zipfile.ZIP_DEFLATED)
    invalid.append(bytes(forged_local))
    # Invalid containers must be rejected BEFORE np.load (and before hostile allocation).
    calls: list[int] = []
    original_load = np.load

    def captured_load(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(np, 'load', captured_load)
    for bad in invalid:
        with pytest.raises(ValueError, match='ARX_PANEL_INVALID'):
            data.decode_panel(bad, meta)
    assert not calls
    monkeypatch.setattr(data, 'MAX_PANEL_BYTES', len(raw) - 1)
    with pytest.raises(ValueError):
        data.decode_panel(raw, meta)
    assert not calls
    monkeypatch.setattr(data, 'MAX_PANEL_BYTES', 64 * 1024**2)
    # Metadata duplicate JSON, identity tampering and unbalanced full panel.
    for text in ('{"schema":1,"schema":1}', json.dumps(meta | {'rows': 8})):
        bad = archive([(name, npy(np.frombuffer(text.encode(), dtype=np.uint8))
                        if name == 'metadata.npy' else content) for name, content in entries])
        with pytest.raises(ValueError, match='ARX_PANEL_INVALID'):
            data.decode_panel(bad, meta)
    with pytest.raises(ValueError):
        data.decode_panel(raw, meta | {'source': {'source': 'b' * 64}})
    with pytest.raises(ValueError):
        data.encode_panel(replace(panel, labels=np.zeros((6, 1), dtype=np.uint8)), meta)
    unbalanced = archive([(name, npy(np.zeros((6, 1), dtype=np.uint8))
                           if name == 'labels.npy' else content) for name, content in entries])
    with pytest.raises(ValueError):
        data.decode_panel(unbalanced, meta)


@pytest.mark.parametrize('phase,reason', [
    ('reserve', 'REAL_BLOCKS_LIMIT'), ('check', 'WALL_LIMIT'), ('check', 'RSS_LIMIT'),
])
def test_resource_stopped_preserves_control_flow(monkeypatch: pytest.MonkeyPatch,
                                                 phase: str, reason: str) -> None:
    from cipher_lab_plugins.innovation1 import arx_data as data

    from cipher_lab.execution import Stopped

    monkeypatch.setattr(data, '_public_rng', SequenceRng)
    recipe = small_recipe()
    ledger = Ledger()
    stop = Stopped(reason)

    def stop_reserve(kind: str, amount: int) -> None:
        ledger.events.append(('reserve', amount))
        raise stop

    def stop_check() -> None:
        ledger.events.append(('check', 0))
        raise stop

    monkeypatch.setattr(ledger, phase, stop_reserve if phase == 'reserve' else stop_check)
    oracle = CaptureOracle(ledger)
    private = FixedPrivate(ledger)
    provider = data.ArxProvider(recipe, dict.fromkeys(('SPECK', 'LEA', 'CHAM'), oracle),
                                private, ledger)
    with pytest.raises(Stopped) as caught:
        provider.panel(recipe.tasks[0], 'dev', 6)
    assert caught.value is stop and caught.value.reason == reason
    assert ledger.events == ([('reserve', 12)] if phase == 'reserve' else
                             [('reserve', 12), ('complete', 6), ('check', 0)])
    assert len(oracle.calls) == (0 if phase == 'reserve' else 1)
    assert private.calls == (0 if phase == 'reserve' else 6)
    snapshot = (ledger.events.copy(), private.calls, len(oracle.calls))
    with pytest.raises(data.ArxDataError, match='^ARX_PROVIDER_STOPPED$'):
        provider.panel(recipe.tasks[1], 'dev', 6)
    assert (ledger.events, private.calls, len(oracle.calls)) == snapshot


@pytest.mark.parametrize('boundary', ['private', 'oracle'])
def test_untrusted_stopped_is_sanitized(monkeypatch: pytest.MonkeyPatch, boundary: str) -> None:
    from cipher_lab_plugins.innovation1 import arx_data as data

    from cipher_lab.execution import Stopped

    monkeypatch.setattr(data, '_public_rng', SequenceRng)
    recipe = small_recipe()
    ledger = Ledger()
    stop = Stopped('WALL_LIMIT')
    stop.args = ('SECRET_PRIVATE_MESSAGE',)
    stop.reason = 'SECRET_PRIVATE_REASON'

    def fail(*args: Any) -> Any:
        raise stop

    oracle = CaptureOracle(ledger)
    private = FixedPrivate(ledger)
    provider = data.ArxProvider(recipe, dict.fromkeys(
        ('SPECK', 'LEA', 'CHAM'), fail if boundary == 'oracle' else oracle),
        fail if boundary == 'private' else private, ledger)
    with pytest.raises(data.ArxDataError, match='^ARX_PANEL_FAILED$') as caught:
        provider.panel(recipe.tasks[0], 'dev', 6)
    assert caught.value.__suppress_context__ and 'SECRET' not in str(caught.value)
    assert ledger.events == [('reserve', 12)]
    with pytest.raises(data.ArxDataError, match='^ARX_PROVIDER_STOPPED$'):
        provider.panel(recipe.tasks[1], 'dev', 6)


@pytest.mark.parametrize('boundary', ['private', 'oracle', 'resources'])
def test_keyboard_interrupt_permanently_stops_provider(monkeypatch: pytest.MonkeyPatch,
                                                      boundary: str) -> None:
    from cipher_lab_plugins.innovation1 import arx_data as data

    monkeypatch.setattr(data, '_public_rng', SequenceRng)
    recipe = small_recipe()
    ledger = Ledger()
    oracle = CaptureOracle(ledger)
    private = FixedPrivate(ledger)
    cancel = KeyboardInterrupt('artificial cancellation')
    interrupts: list[int] = []

    def interrupt(*args: Any) -> Any:
        interrupts.append(1)
        raise cancel

    if boundary == 'resources':
        monkeypatch.setattr(ledger, 'check', interrupt)
    provider = data.ArxProvider(recipe, dict.fromkeys(
        ('SPECK', 'LEA', 'CHAM'), interrupt if boundary == 'oracle' else oracle),
        interrupt if boundary == 'private' else private, ledger)
    with pytest.raises(KeyboardInterrupt) as caught:
        provider.panel(recipe.tasks[0], 'dev', 6)
    assert caught.value is cancel
    snapshot = (ledger.events.copy(), private.calls, len(oracle.calls), len(interrupts))
    # Catch the buggy second cancellation too, so RED stays a test failure rather
    # than aborting pytest's session before the remaining regression cases run.
    with pytest.raises(BaseException) as second:
        provider.panel(recipe.tasks[1], 'dev', 6)
    assert type(second.value) is data.ArxDataError
    assert str(second.value) == 'ARX_PROVIDER_STOPPED'
    assert (ledger.events, private.calls, len(oracle.calls), len(interrupts)) == snapshot
    assert len(interrupts) == 1
    assert ledger.events == ([('reserve', 12), ('complete', 6)]
                             if boundary == 'resources' else [('reserve', 12)])


@pytest.mark.parametrize('metadata_case', ['duplicate', 'invalid-json', 'identity'])
def test_actual_metadata_rejected_before_numpy_load(monkeypatch: pytest.MonkeyPatch,
                                                     metadata_case: str) -> None:
    from cipher_lab_plugins.innovation1 import arx_data as data

    recipe = small_recipe()
    panel = artificial_panel(recipe.tasks[1])
    expected = data.panel_metadata(panel, recipe, {'source': 'a' * 64})
    text = {'duplicate': '{"schema":1,"schema":1}', 'invalid-json': '{',
            'identity': json.dumps(expected | {'namespace': 'tampered'})}[metadata_case]
    raw = archive([('ciphertext.npy', npy(panel.ciphertext)),
                   ('labels.npy', npy(panel.labels)),
                   ('metadata.npy', npy(np.frombuffer(text.encode(), dtype=np.uint8)))])
    loads: list[int] = []

    def forbidden_load(*args: Any, **kwargs: Any) -> Any:
        loads.append(1)
        raise AssertionError('np.load must not see invalid actual metadata')

    monkeypatch.setattr(np, 'load', forbidden_load)
    with pytest.raises(ValueError, match='^ARX_PANEL_INVALID$'):
        data.decode_panel(raw, expected)
    assert not loads


def test_arx_strict_guard_is_not_historical_init_permission() -> None:
    import random

    import torch
    from cipher_lab_plugins.innovation1 import arx_data as data

    denied: list[Callable[[], Any]] = [
              lambda: torch.nn.Linear(1, 1), lambda: torch.nn.LayerNorm(1),
              lambda: torch.nn.init.zeros_(torch.empty(0)), lambda: torch.rand(1),
              lambda: torch.manual_seed(1), lambda: np.random.default_rng(1),
              lambda: np.random.RandomState(1), lambda: random.Random(1),
              lambda: random.random(), lambda: data._public_rng(1)]
    for operation in denied:
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            operation()
