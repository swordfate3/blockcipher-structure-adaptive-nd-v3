"""Artificial, self-contained archives only: no saved experiment is a test dependency."""
from __future__ import annotations

import io
import json
import warnings
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from cipher_lab.artifacts import _encode


def archive(tmp_path: Path, fault: str = '', *,
            history_counts: tuple[dict[str, Any], dict[str, Any]] | None = None
            ) -> tuple[Any, dict[Path, bytes], dict[str, Any]]:
    """Write two source JSONs and exactly six manually constructed TRAIN/DEV files."""
    from cipher_lab_plugins.innovation1.four_single.config import FOUR_SINGLE
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_DIFFALIGN
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin
    from cipher_lab_plugins.innovation1.single_train.data import PairBatch
    from cipher_lab_plugins.innovation1.structure_experts.config import (
        EXPERIMENT,
        RowGeometry,
        SourcePin,
        fixture_recipe,
    )

    source = {'fixture/source.py': 'a' * 64}
    originals: dict[Path, bytes] = {}
    originals_batches: dict[str, Any] = {}
    pins: list[SourcePin] = []
    for group, templates in enumerate(((EXPERIMENT.sources[0],), EXPERIMENT.sources[1:])):
        first = templates[0]
        old = SPECK_R7_DIFFALIGN if group == 0 else replace(FOUR_SINGLE, run_id=first.run_id)
        old = replace(old, training=replace(old.training, batch_groups=8,
                                           batches_per_epoch=1800, dev_groups=1600))
        root = tmp_path / f'source-{group}'
        base = root / 'data' / first.run_id
        (base / 'dataset').mkdir(parents=True)
        pools: dict[str, Any] = {}
        artifacts: dict[str, Any] = {
            'model/M-best.pt': dict(kind='model', bytes=1, sha256='e' * 64),
            'dataset/test-SKINNY.npz': dict(kind='dataset', bytes=1, sha256='f' * 64),
        }
        current = []
        for template in templates:
            panels: dict[str, Any] = {}
            panel_pins: dict[str, Any] = {}
            for split, groups in (('train', 14400), ('dev', 1600)):
                x = np.zeros((groups, 1, 2, 8), np.uint8)
                rows = np.arange(groups, dtype=np.uint32)
                x[:, 0, 0, :4] = rows.astype('>u4').view(np.uint8).reshape(-1, 4)
                y = np.tile(np.array([1, 0, 0, 1] if split == 'train' else [0, 1], np.uint8),
                            groups // (4 if split == 'train' else 2)).reshape(-1, 1)
                batch = PairBatch(x, y, split, 0, template.namespace)
                originals_batches[f'{template.cipher}-{split}'] = batch
                meta = dict(schema=1, method=old.method, run_id=old.run_id,
                    recipe=old.to_dict(), backend='ciphers', source=source, cipher=template.cipher,
                    split=split, namespace=template.namespace, digest=batch.digest, rows=groups,
                    encoding='packed-msb0-single-pair-v1')
                arrays: dict[str, Any] = dict(ciphertext=x, labels=y)
                targeted = template.cipher == 'SIMON' and split == 'dev'
                if targeted:
                    if fault == 'metadata-source':
                        meta['source'] = {'fixture/other.py': 'b' * 64}
                    if fault == 'metadata-task':
                        meta['cipher'] = 'PRESENT'
                    if fault == 'metadata-namespace':
                        meta['namespace'] = EXPERIMENT.namespace
                    if fault == 'metadata-encoding':
                        meta['encoding'] = 'packed-lsb0-single-pair-v1'
                    if fault == 'metadata-rows':
                        meta['rows'] = groups + 4
                    if fault == 'metadata-extra':
                        meta['key'] = 0
                    if fault == 'digest':
                        arrays['ciphertext'] = x[::-1].copy()
                    if fault == 'shape':
                        arrays['ciphertext'] = x.reshape(groups, 2, 8)
                    if fault == 'dtype':
                        arrays['ciphertext'] = x.astype(np.int8)
                    if fault == 'labels':
                        arrays['labels'] = y.copy()
                        arrays['labels'][0] = 2
                    if fault == 'dev-order':
                        arrays['labels'] = y[::-1].copy()
                        meta['digest'] = PairBatch(x, arrays['labels'], split, 0,
                                                  template.namespace).digest
                    if fault == 'members':
                        arrays['logits'] = np.zeros((groups, 1))
                stream = io.BytesIO()
                writer = np.savez_compressed if targeted and fault == 'compressed' else np.savez
                writer(stream, metadata=np.frombuffer(_encode(meta).rstrip(b'\n'), np.uint8),
                       **arrays)
                raw = stream.getvalue()
                if targeted and fault in ('duplicate-member', 'compressed-member', 'header'):
                    buffer = io.BytesIO()
                    with ZipFile(io.BytesIO(raw)) as src, ZipFile(buffer, 'w') as dst:
                        for info in src.infolist():
                            member = src.read(info)
                            if fault == 'header' and info.filename == 'labels.npy':
                                member = member.replace(b'\x93NUMPY', b'\x92NUMPY', 1)
                            dst.writestr(info.filename, member,
                                compress_type=ZIP_DEFLATED if fault == 'compressed-member'
                                and info.filename == 'labels.npy' else 0)
                        if fault == 'duplicate-member':
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore', UserWarning)
                                dst.writestr('labels.npy', src.read('labels.npy'))
                    raw = buffer.getvalue()
                path = base / f'dataset/{split}-{template.cipher}.npz'
                path.write_bytes(raw)
                originals[path] = raw
                file = FilePin(len(raw), sha256(raw).hexdigest())
                digest = str(meta['digest'])
                panels[split] = dict(origin='fresh', ref=f'dataset/{path.name}', **asdict(file),
                                    digest=digest, groups=groups, namespace=template.namespace)
                artifacts[f'dataset/{path.name}'] = dict(kind='dataset', **asdict(file))
                panel_pins[split] = file
                panel_pins[split + '_digest'] = digest
            pools[template.cipher] = panels
            current.append(replace(template, root=str(root), **panel_pins))
        # Deliberately missing paths. They must not even be stat'ed by the reader.
        for cipher in ('SPECK', 'SIMECK', 'PRESENT', 'SIMON', 'SKINNY'):
            artifacts[f'dataset/test-{cipher}.npz'] = dict(kind='dataset', bytes=1,
                                                         sha256='d' * 64)
        summary = dict(method=old.method, backend_identity='ciphers', synthetic=False,
                       pool_status='READY', reason='COMPLETE', pools=pools)
        record: dict[str, Any] = dict(schema=2, run_id=first.run_id,
            environment=dict(python_implementation='CPython', python_version='3.12.15',
                             os='Artificial', architecture='x86_64'),
            source=source, status='SUCCEEDED', recipe=old.to_dict(), summary=summary,
            artifacts=artifacts, policy={},
            counts={} if history_counts is None else history_counts[group])
        if group == 1:
            if fault == 'status':
                record['status'] = 'RUNNING'
            if fault == 'not-ready':
                summary['pool_status'] = 'PREPARING'
            if fault == 'synthetic':
                summary['synthetic'] = True
            if fault == 'source-round':
                record['recipe']['tasks'][2]['rounds'] = 12
            if fault == 'source-task-order':
                record['recipe']['tasks'].reverse()
            if fault == 'source-key':
                record['recipe']['data']['SIMON']['key_protocol'] = 'shared-key'
            if fault == 'source-namespace':
                record['recipe']['namespace'] = EXPERIMENT.namespace
            if fault == 'panel-ref':
                pools['SIMON']['dev']['ref'] = 'dataset/test-SIMON.npz'
            if fault == 'panel-namespace':
                pools['SIMON']['dev']['namespace'] = EXPERIMENT.namespace
            if fault == 'panel-origin':
                pools['SIMON']['dev']['origin'] = 'reused'
            if fault == 'panel-pin':
                pools['SIMON']['dev']['sha256'] = '0' * 64
        raw = _encode(record)
        if group == 1 and fault == 'duplicate-json':
            raw = raw.replace(b'"schema":2', b'"schema":2,"schema":2')
        if group == 1 and fault == 'noncanonical':
            raw = json.dumps(record, indent=2).encode()
        path = base / 'run.json'
        path.write_bytes(raw)
        originals[path] = raw
        pins.extend(replace(pin, record=FilePin(len(raw), sha256(raw).hexdigest()))
                    for pin in current)
    if fault == 'wrong-pin-namespace':
        pins[1] = replace(pins[1], namespace=EXPERIMENT.namespace)
    if fault == 'wrong-pin-digest':
        pins[1] = replace(pins[1], dev_digest='0' * 64)
    if fault == 'wrong-pin-sha':
        pins[1] = replace(pins[1], dev=replace(pins[1].dev, sha256='0' * 64))
    recipe = fixture_recipe(RowGeometry(batch_groups=8, dev_groups=1600,
        calibration_groups=1600, test_groups=512, eval_batch_groups=512), tuple(pins))
    return recipe, originals, originals_batches


@pytest.mark.parametrize('missing', [False, True])
def test_fix3_history_uses_verified_manifests_once_no_extra_reads_or_pool_schema_change(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.data import ExpertPools
    from cipher_lab_plugins.innovation1.structure_experts.runtime import _pools

    speck = dict(attempted_real_blocks=32000, completed_real_blocks=32000,
        attempted_null_words=0, completed_null_words=0,
        attempted_optimizer_updates=18000, completed_optimizer_updates=18000,
        attempted_forward_rows=176008, completed_forward_rows=176008,
        wall_elapsed_seconds=123.5, cpu_elapsed_seconds=99.)
    four = dict(attempted_real_blocks=96048, completed_real_blocks=96048,
        attempted_null_words=0, completed_null_words=0,
        attempted_optimizer_updates=72000, completed_optimizer_updates=72000,
        attempted_forward_rows=640032, completed_forward_rows=640032,
        wall_elapsed_seconds=456.5, cpu_elapsed_seconds=399.)
    if missing:
        four.pop('completed_real_blocks')
        four.pop('completed_optimizer_updates')
        four.pop('wall_elapsed_seconds')
    recipe, originals, _ = archive(tmp_path, history_counts=(speck, four))
    opened = protect_paths(monkeypatch, originals)
    pools = ExpertPools(recipe, lambda: None)
    _, evidence = pools.bind()
    history = pools.historical_costs
    assert len(opened) == 8 and set(opened) == set(originals)
    rows = history['sources']
    assert len(rows) == 2
    assert [r['reused_tasks'] for r in rows] == [['SPECK'], ['SIMON', 'PRESENT']]
    assert rows[0]['data']['completed_real_blocks'] == 32000
    assert rows[1]['training']['completed_forward_rows'] == 640032
    assert rows[1]['source_tasks'] == ['SIMECK', 'PRESENT', 'SIMON', 'SKINNY']
    for row, pin in zip(rows, (recipe.sources[0], recipe.sources[1]), strict=True):
        assert row['source_record']['record'] == asdict(pin.record)
        assert row['source_namespace'] == pin.namespace
    if missing:
        assert rows[1]['data']['completed_real_blocks'] is None
        assert rows[1]['data']['status'] == 'UNKNOWN'
        assert rows[1]['training']['completed_optimizer_updates'] is None
        assert rows[1]['training']['status'] == 'UNKNOWN'
        assert rows[1]['elapsed']['wall_elapsed_seconds'] is None
        assert rows[1]['elapsed']['status'] == 'UNKNOWN'
    else:
        # Entire old run, not divided by its four tasks or the two reused tasks.
        assert rows[1]['data']['completed_real_blocks'] == 96048
        assert rows[1]['training']['completed_optimizer_updates'] == 72000
        assert rows[1]['training']['status'] == 'RECORDED'
    for row in evidence.values():
        assert set(row) == {'train', 'dev', 'fit', 'calibration'}
        for split in ('train', 'dev'):
            assert set(row[split]['source_record']) == {'root', 'run_id', 'record', 'record_ref'}
    assert len(_encode(history)) < 8192
    assert _pools(recipe, evidence) == evidence  # Real strict checkpoint-pool validator, no NN.
    history['sources'].clear()
    assert len(pools.historical_costs['sources']) == 2
    assert _pools(recipe, evidence) == evidence


def ids(batch: Any) -> list[int]:
    return [int.from_bytes(row.tobytes(), 'big') for row in batch.ciphertext[:, 0, 0, :4]]


def protect_paths(monkeypatch: pytest.MonkeyPatch, originals: dict[Path, bytes]) -> list[Path]:
    opened: list[Path] = []
    original_open, original_stat = Path.open, Path.lstat

    def read_only(path: Path, mode: str = 'r', *args: Any, **kwargs: Any) -> Any:
        assert path in originals and mode == 'rb'
        opened.append(path)
        return original_open(path, mode, *args, **kwargs)

    def permitted_stat(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.suffix in ('.npz', '.pt', '.json'):
            assert path in originals
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', read_only)
    monkeypatch.setattr(Path, 'lstat', permitted_stat)
    return opened


def test_views_partition_original_class_order_and_have_stable_index_sha_and_digest(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.config import canonical
    from cipher_lab_plugins.innovation1.single_train.data import PairBatch
    from cipher_lab_plugins.innovation1.structure_experts.data import ExpertPools

    recipe, originals, batches = archive(tmp_path)
    opened = protect_paths(monkeypatch, originals)
    pools = ExpertPools(recipe, lambda: None)
    dev, evidence = pools.bind()
    assert len(opened) == 8 and set(opened) == set(originals)
    assert not hasattr(pools, 'test') and not hasattr(pools, 'load_tests')
    for task in recipe.tasks:
        source = batches[task.cipher + '-train']
        zeros = [i for i, value in enumerate(source.labels[:, 0]) if value == 0]
        ones = [i for i, value in enumerate(source.labels[:, 0]) if value == 1]
        fit_rows = [i for pair in zip(zeros[:6400], ones[:6400], strict=True) for i in pair]
        calibration_rows = [i for pair in zip(zeros[6400:], ones[6400:], strict=True) for i in pair]
        assert set(fit_rows).isdisjoint(calibration_rows)
        assert set(fit_rows) | set(calibration_rows) == set(range(14400))
        calibration = pools.calibration(task)
        assert ids(calibration) == calibration_rows
        info = evidence[task.cipher]
        assert info['train']['digest'] == source.digest
        for name, rows in (('fit', fit_rows), ('calibration', calibration_rows)):
            view = info[name]
            row_bytes = b''.join(i.to_bytes(8, 'big') for i in rows)
            assert view['row_index_encoding'] == 'uint64-big-endian'
            assert view['row_index_sha256'] == sha256(row_bytes).hexdigest()
            expected = PairBatch(source.ciphertext[rows], source.labels[rows], 'train', 0,
                                 source.namespace)
            assert view['digest'] == expected.digest
            assert view['groups'] == len(rows) and view['class_groups'] == len(rows) // 2
            assert view['source_digest'] == source.digest
            # Every even-aligned chunk, including the tail, is balanced.
            for start in range(0, len(rows), 512):
                part = expected.slice(start, min(start + 512, len(rows)))
                assert int(part.labels.sum()) * 2 == part.groups
        assert calibration.namespace == source.namespace != recipe.namespace
        assert calibration.digest == info['calibration']['digest']
        assert dev[task.cipher].slice(1536, 1600).groups == 64
        assert info['dev']['digest'] == dev[task.cipher].digest
        assert json.loads(canonical(info)) == info
    with pytest.raises(ValueError):
        pools.bind()


def test_independent_replays_match_rows_all_epochs_under_arbitrary_task_order(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.data import derive_seed
    from cipher_lab_plugins.innovation1.single_train import data
    from cipher_lab_plugins.innovation1.structure_experts.data import ExpertPools

    recipe, originals, _ = archive(tmp_path)
    protect_paths(monkeypatch, originals)
    seen_seeds: list[tuple[str, int, str, int]] = []

    def rng(seed: int) -> Any:
        # A deterministic fake for public index permutations, never a private RNG.
        class RowRotation:
            def permutation(self, rows: Any) -> Any:
                return np.roll(rows, seed % len(rows))

            def shuffle(self, rows: Any) -> None:
                rows[:] = rows[::-1]
        return RowRotation()

    def seed_at(streams: Any, task: Any, split: str, epoch: int, purpose: str) -> int:
        seen_seeds.append((streams.namespace, streams.seeds.shuffle, task.cipher, epoch))
        return derive_seed(streams, task, split, epoch, purpose)

    monkeypatch.setattr(np.random, 'default_rng', rng)
    monkeypatch.setattr(data, 'derive_seed', seed_at)
    pools = ExpertPools(recipe, lambda: None)
    with pytest.raises(ValueError):
        pools.fit_reader()
    pools.bind()
    readers = [pools.fit_reader() for _ in range(3)]
    with pytest.raises(ValueError):
        readers[0].train(recipe.tasks[0], 0)
    for reader in readers:
        reader.activate()
        with pytest.raises(ValueError):
            reader.activate()
    first_epochs: list[list[int]] = [[], []]
    tr = recipe.training
    for cycle in range(tr.epochs * tr.batches_per_epoch):
        results: dict[tuple[int, str], Any] = {}
        for index, reader in enumerate(readers):
            tasks = recipe.tasks if index == 0 else tuple(reversed(recipe.tasks))
            for task in tasks:
                batch = reader.train(task, cycle)
                results[index, task.cipher] = batch
                assert batch.groups == 8 and int(batch.labels.sum()) == 4
                assert not batch.ciphertext.flags.writeable and not batch.labels.flags.writeable
        for task in recipe.tasks:
            assert len({results[index, task.cipher].digest for index in range(3)}) == 1
        if cycle < 2 * tr.batches_per_epoch:
            first_epochs[cycle // tr.batches_per_epoch].extend(ids(results[0, 'SPECK']))
    assert sorted(first_epochs[0]) == sorted(first_epochs[1]) and first_epochs[0] != first_epochs[1]
    assert len(set(first_epochs[0])) == 12800
    assert len(seen_seeds) == 90
    assert {s[0] for s in seen_seeds} == {s.namespace for s in recipe.sources}
    assert {s[1] for s in seen_seeds} == {26120331}
    for reader in readers:
        with pytest.raises(ValueError):
            reader.train(recipe.tasks[0], 16000)
        reader.release_train()
        with pytest.raises(ValueError):
            reader.train(recipe.tasks[0], 0)
    # Releasing fit readers cannot discard the separate router TRAIN view.
    assert pools.calibration(recipe.tasks[0]).groups == 1600


@pytest.mark.parametrize('fault', [
    'status', 'not-ready', 'synthetic', 'source-round', 'source-task-order', 'source-key',
    'source-namespace', 'panel-ref', 'panel-namespace', 'panel-origin', 'panel-pin',
    'duplicate-json', 'noncanonical', 'metadata-source', 'metadata-task', 'metadata-namespace',
    'metadata-encoding', 'metadata-rows', 'metadata-extra', 'digest', 'shape', 'dtype', 'labels',
    'dev-order', 'members', 'compressed', 'compressed-member', 'duplicate-member', 'header',
    'wrong-pin-namespace', 'wrong-pin-digest', 'wrong-pin-sha',
])
def test_source_and_panel_identity_fail_closed_without_alternate_reads(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from cipher_lab_plugins.innovation1.layout_probe.reuse import PoolSourceError
    from cipher_lab_plugins.innovation1.structure_experts.data import ExpertPools

    recipe, originals, _ = archive(tmp_path, fault)
    protect_paths(monkeypatch, originals)
    with pytest.raises(PoolSourceError):
        pools = ExpertPools(recipe, lambda: None)
        pools.bind()


@pytest.mark.parametrize('fault', ['missing', 'byte-change', 'symlink', 'path-replaced'])
def test_missing_changed_or_reparsed_source_cannot_generate_or_retry(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    from cipher_lab_plugins.innovation1.layout_probe.reuse import PoolSourceError
    from cipher_lab_plugins.innovation1.structure_experts.data import ExpertPools

    recipe, originals, _ = archive(tmp_path)
    target = next(p for p in originals if p.name == 'dev-PRESENT.npz')
    raw = originals[target]
    if fault == 'missing':
        target.unlink()
    elif fault == 'byte-change':
        target.write_bytes(raw[:-1] + b'!')
    elif fault == 'symlink':
        replacement = target.with_suffix('.manual')
        replacement.write_bytes(raw)
        target.unlink()
        target.symlink_to(replacement)
    swapped = False

    def check() -> None:
        nonlocal swapped
        if fault == 'path-replaced' and not swapped:
            # Replace an already-open input after fstat, before the final path check.
            # _pinned invokes checks while each stream is open; swap the first record.
            record = next(p for p in originals if p.name == 'run.json')
            temporary = record.with_suffix('.manual')
            temporary.write_bytes(originals[record])
            temporary.replace(record)
            swapped = True

    pools = ExpertPools(recipe, check)
    with pytest.raises(PoolSourceError):
        pools.bind()
    with pytest.raises(ValueError):
        pools.bind()
    with pytest.raises(ValueError):
        pools.fit_reader()


def test_reader_checks_full_task_identity_and_cooperative_interrupt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.data import ExpertPools

    recipe, originals, _ = archive(tmp_path)
    protect_paths(monkeypatch, originals)
    pools = ExpertPools(recipe, lambda: None)
    pools.bind()
    reader = pools.fit_reader()
    reader.activate()
    for task in (replace(recipe.tasks[0], rounds=8), replace(recipe.tasks[2], difference=0x40)):
        with pytest.raises(ValueError):
            reader.train(task, 0)
        with pytest.raises(ValueError):
            pools.calibration(task)

    def stop() -> None:
        raise RuntimeError('cooperative stop')

    interrupted = ExpertPools(recipe, stop)
    with pytest.raises(RuntimeError, match='cooperative stop'):
        interrupted.bind()
