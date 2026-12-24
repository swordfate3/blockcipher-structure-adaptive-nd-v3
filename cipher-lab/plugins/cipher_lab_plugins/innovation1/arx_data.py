"""ARX public panels, private injected sampling, paired replay and bounded NPZ.

No concrete cipher, model, runtime, training, store or device dependencies.
This capability split is an owner timing contract, not an adversarial sandbox.
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import struct
import zipfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from cipher_lab.execution import Stopped
from cipher_lab.representations.arx import Cipher, Mode, build_wiring, wiring_identity

from .arx_config import ArxRecipe, ArxTask, task_from_dict, validate
from .config import _decode, _unique, canonical

Array = NDArray[Any]
Oracle = Callable[[Array, Array, int], Array]
PrivateBytes = Callable[[int], bytes]
MAX_ROWS = 1048576
MAX_PANEL_BYTES = 64 * 1024**2
MAX_METADATA_BYTES = 65536
CHUNK_PAIRS = 32768
# Test-owned replacements must be installed locally; never a production switch.
_public_rng = random.Random


class BlockResources(Protocol):
    def reserve(self, kind: str, amount: int) -> None: ...
    def complete(self, kind: str, amount: int) -> None: ...
    def check(self) -> None: ...


class ArxDataError(RuntimeError):
    """Fixed public code only; private exceptions are never chained or formatted."""


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _immutable(array: Array) -> Array:
    # A bytes base, unlike ndarray.copy()+setflags(False), cannot be made writable.
    return np.frombuffer(array.tobytes(order='C'), dtype=array.dtype).reshape(array.shape)


def _rows(rows: int) -> None:
    if type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError('ARX_ROWS')


@dataclass(frozen=True, eq=False)
class ArxBatch:
    ciphertext: Array
    labels: Array
    task: ArxTask
    split: str
    namespace: str

    def __post_init__(self) -> None:
        if type(self.task) is not ArxTask:
            raise ValueError('ARX_BATCH')
        self.task.__post_init__()
        c, y = self.ciphertext, self.labels
        if (type(c) is not np.ndarray or type(y) is not np.ndarray
                or c.dtype != np.uint8 or y.dtype != np.uint8 or c.ndim != 3
                or c.shape[1:] != (2, self.task.block_bytes)
                or y.shape != (c.shape[0], 1) or not np.isin(y, (0, 1)).all()
                or type(self.split) is not str or self.split not in ('train', 'dev', 'test')
                or type(self.namespace) is not str or not 0 < len(self.namespace) <= 256):
            raise ValueError('ARX_BATCH')
        _rows(c.shape[0])
        object.__setattr__(self, 'ciphertext', _immutable(c))
        object.__setattr__(self, 'labels', _immutable(y))

    @property
    def groups(self) -> int:
        return int(self.ciphertext.shape[0])

    def slice(self, start: int, stop: int) -> ArxBatch:
        if (type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= self.groups):
            raise ValueError('ARX_SLICE')
        return ArxBatch(self.ciphertext[start:stop], self.labels[start:stop],
                        self.task, self.split, self.namespace)

    def bits(self) -> NDArray[np.float32]:
        result = np.zeros((self.groups, 2, 4, 32), dtype=np.float32)
        words = self.ciphertext.reshape(self.groups, 2, self.task.s, self.task.w // 8)
        result[:, :, :self.task.s, :self.task.w] = np.unpackbits(words, axis=-1, bitorder='big')
        return result

    def digest(self) -> str:
        identity = dict(schema='arx-panel-digest-v1', task=self.task.to_dict(),
                        namespace=self.namespace, split=self.split, rows=self.groups)
        return _sha(canonical(identity).encode() + b'\0' + self.ciphertext.tobytes()
                    + self.labels.tobytes())


def public_seed(recipe: ArxRecipe, task: ArxTask, split: str, index: int, purpose: str) -> int:
    """Public row domains only. This function MUST NOT be used for key generation."""
    if (task not in recipe.tasks or split not in ('train', 'dev', 'test')
            or type(index) is not int or index < 0
            or purpose not in ('p0', 'negative-p1', 'labels', 'replay')):
        raise ValueError('ARX_PUBLIC_DOMAIN')
    seed = recipe.seeds.shuffle if purpose == 'replay' else recipe.seeds.sample
    payload = ['arx-public-stream-v1', recipe.namespace, task.to_dict(), split, index,
               purpose, seed]
    return int.from_bytes(hashlib.sha256(canonical(payload).encode()).digest(), 'big')


def _balanced(batch: ArxBatch) -> None:
    if batch.groups % 2 or int(batch.labels.sum()) != batch.groups // 2:
        raise ValueError('ARX_PANEL_BALANCE')


def _response(value: Array, state: Array, keys: Array, previous: Array | None) -> Array:
    if (type(value) is not np.ndarray or value.shape != state.shape
            or value.dtype != state.dtype or not value.flags.c_contiguous
            or not value.flags.owndata or not np.isfinite(value).all()
            or np.shares_memory(value, state) or np.shares_memory(value, keys)
            or (previous is not None and np.shares_memory(value, previous))):
        raise ValueError('ARX_ORACLE_RESPONSE')
    return value


def _sample(recipe: ArxRecipe, task: ArxTask, split: str, rows: int,
            oracle: Oracle, private: PrivateBytes, resources: BlockResources) -> ArxBatch:
    labels = [0] * (rows // 2) + [1] * (rows // 2)
    _public_rng(public_seed(recipe, task, split, 0, 'labels')).shuffle(labels)
    packed = np.empty((rows, 2, task.block_bytes), dtype=np.uint8)
    dtype = np.dtype('uint32' if task.w == 32 else 'uint16')
    width = task.w // 8
    for start in range(0, rows, CHUNK_PAIRS):
        count = min(CHUNK_PAIRS, rows - start)
        resources.reserve('real_blocks', 2 * count)
        keys = np.empty((count, 16 // width), dtype=dtype)
        p0 = np.empty((count, task.s), dtype=dtype)
        p1 = np.empty_like(p0)
        for local in range(count):
            index = start + local
            # Exactly one independent private 16-byte request per pair; never seed-derived.
            try:
                raw = private(16)
                if type(raw) is not bytes or len(raw) != 16:
                    raise ValueError
                keys[local] = [int.from_bytes(raw[i:i + width], 'big')
                               for i in range(0, 16, width)]
            except Exception:
                # Even a forged core Stopped from an untrusted private source
                # is data failure, not trusted resource control flow.
                raise ArxDataError('ARX_PANEL_FAILED') from None
            first = _public_rng(public_seed(recipe, task, split, index, 'p0'))
            p0[local] = [first.getrandbits(task.w) for _ in range(task.s)]
            if labels[index]:
                p1[local] = p0[local] ^ np.asarray(task.difference, dtype=dtype)
            else:
                second = _public_rng(public_seed(recipe, task, split, index, 'negative-p1'))
                p1[local] = [second.getrandbits(task.w) for _ in range(task.s)]
        # Treat inputs as read-only; a cipher is not permitted to mutate pairing.
        p0, p1, keys = _immutable(p0), _immutable(p1), _immutable(keys)
        try:
            c0 = _response(oracle(p0, keys, task.rounds), p0, keys, None)
        except Exception:
            raise ArxDataError('ARX_PANEL_FAILED') from None
        resources.complete('real_blocks', count)
        resources.check()
        try:
            c1 = _response(oracle(p1, keys, task.rounds), p1, keys, c0)
            if np.shares_memory(c1, p0):
                raise ValueError('ARX_ORACLE_RESPONSE')
        except Exception:
            raise ArxDataError('ARX_PANEL_FAILED') from None
        resources.complete('real_blocks', count)
        resources.check()
        for side, values in enumerate((c0, c1)):
            # Canonical arithmetic word order, each word BIG endian (including CHAM16).
            packed[start:start + count, side] = values.astype(
                f'>u{width}').view(np.uint8).reshape(count, task.block_bytes)
    batch = ArxBatch(packed, np.asarray(labels, dtype=np.uint8).reshape(rows, 1),
                     task, split, recipe.namespace)
    _balanced(batch)
    return batch


class _Panels:
    def __init__(self, recipe: ArxRecipe, oracles: Mapping[str, Oracle],
                 private_bytes: PrivateBytes, resources: BlockResources) -> None:
        validate(recipe)
        if (set(oracles) != {t.cipher for t in recipe.tasks}
                or any(not callable(o) for o in oracles.values()) or not callable(private_bytes)):
            raise ValueError('ARX_CAPABILITIES')
        self._recipe = recipe
        self._oracles = dict(oracles)
        self._private = private_bytes
        self._resources = resources
        self._used: set[tuple[str, str]] = set()
        self._stopped = False

    def _collect(self, task: ArxTask, split: str, rows: int, required: int) -> ArxBatch:
        if self._stopped:
            raise ArxDataError('ARX_PROVIDER_STOPPED')
        try:
            if type(task) is not ArxTask or task not in self._recipe.tasks:
                raise ValueError
            identity = (task.cipher, split)
            if identity in self._used:
                raise ValueError
            self._used.add(identity)  # Admission consumes the capability, before any work.
            _rows(rows)
            if type(rows) is not int or rows != required or rows % 2:
                raise ValueError
            return _sample(self._recipe, task, split, rows, self._oracles[task.cipher],
                           self._private, self._resources)
        except BaseException as error:
            self._stopped = True
            # Private/oracle ordinary exceptions (including forged Stopped) were
            # isolated above. Resource Stopped and cancellation retain control flow.
            if isinstance(error, Stopped) or not isinstance(error, Exception):
                raise
            raise ArxDataError('ARX_PANEL_FAILED') from None


class ArxProvider(_Panels):
    """Only TRAIN/DEV, one complete balanced panel per task/split. No TEST switch."""

    def panel(self, task: ArxTask, split: str, rows: int) -> ArxBatch:
        if type(split) is not str or split not in ('train', 'dev'):
            self._stopped = True
            raise ArxDataError('ARX_PANEL_FAILED')
        tr = self._recipe.training
        required = tr.batch_groups * tr.batches_per_epoch if split == 'train' else tr.dev_groups
        return self._collect(task, split, rows, required)


def fit_ids(recipe: ArxRecipe) -> tuple[str, ...]:
    return tuple(f'{task.cipher}-{mode}' for task in recipe.tasks for mode in recipe.modes)


def _is_sha(value: Any) -> bool:
    return (type(value) is str and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def graph_sha(task: ArxTask, mode: str) -> str:
    """Exact Task1 graph identity for the Task4 checkpoint/selection contract."""
    wiring = build_wiring(cast(Cipher, task.cipher), task.rounds, cast(Mode, mode))
    return str(wiring_identity(wiring)['sha256'])


def validate_selection(recipe: ArxRecipe, selection: Mapping[str, Any]) -> None:
    """Validate evidence structure; the owner must independently re-read persistence.

    Exact schema: {schema,recipe,fits}; fits are six records in fit_ids order,
    each {id,task,mode,graph_sha256,checkpoint_sha256,state_sha256,
    reloaded,frozen,eval}. All three proof flags must be literal True.
    This does not claim that self-asserted hashes/flags prove source or disk state.
    """
    try:
        if (type(selection) is not dict or set(selection) != {'schema', 'recipe', 'fits'}
                or type(selection['schema']) is not int or selection['schema'] != 1
                or canonical(selection['recipe']) != canonical(recipe.to_dict())
                or type(selection['fits']) is not list or len(selection['fits']) != 6):
            raise ValueError
        fields = {'id', 'task', 'mode', 'graph_sha256', 'checkpoint_sha256',
                  'state_sha256', 'reloaded', 'frozen', 'eval'}
        for record, fit, (task, mode) in zip(selection['fits'], fit_ids(recipe),
                ((t, m) for t in recipe.tasks for m in recipe.modes), strict=True):
            if (type(record) is not dict or set(record) != fields or record['id'] != fit
                    or type(record['id']) is not str or record['mode'] != mode
                    or type(record['mode']) is not str
                    or canonical(record['task']) != canonical(task.to_dict())
                    or record['graph_sha256'] != graph_sha(task, mode)
                    or any(not _is_sha(record[k]) for k in (
                        'graph_sha256', 'checkpoint_sha256', 'state_sha256'))
                    or any(record[k] is not True for k in ('reloaded', 'frozen', 'eval'))):
                raise ValueError
    except Exception:
        raise ValueError('ARX_SELECTION_INVALID') from None


class FreshTests(_Panels):
    """Late TEST-only capability. Never constructs/reads models, stores or sources."""

    def __init__(self, recipe: ArxRecipe, oracles: Mapping[str, Oracle],
                 private_bytes: PrivateBytes, resources: BlockResources, *,
                 selection: Mapping[str, Any]) -> None:
        validate_selection(recipe, selection)
        super().__init__(recipe, oracles, private_bytes, resources)

    def panel(self, task: ArxTask) -> ArxBatch:
        rows = self._recipe.training.test_groups
        return self._collect(task, 'test', rows, rows)


@dataclass(frozen=True)
class ArxEpoch:
    """Task4 iterable + immutable exact order and identities, materialized before fit.

    order_digest hashes domain + input digest + epoch + row count + ordered BE u64
    indices; it deliberately excludes mode and batch_size. Batch boundaries are
    given by batch_size and groups (last batch may be shorter/unbalanced).
    """
    panel: ArxBatch
    epoch_index: int
    batch_size: int
    ordered_indices: tuple[int, ...]
    panel_digest: str
    input_digest: str
    order_digest: str

    def __iter__(self) -> Iterator[ArxBatch]:
        for start in range(0, self.panel.groups, self.batch_size):
            indices = list(self.ordered_indices[start:start + self.batch_size])
            yield ArxBatch(self.panel.ciphertext[indices], self.panel.labels[indices],
                           self.panel.task, self.panel.split, self.panel.namespace)


class ArxReplay:
    def __init__(self, panel: ArxBatch, seed: int) -> None:
        if type(panel) is not ArxBatch or type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError('ARX_REPLAY')
        self._panel = panel
        self._seed = seed

    def epoch(self, epoch: int, batch_size: int) -> ArxEpoch:
        if (type(epoch) is not int or not 0 <= epoch < 2**63
                or type(batch_size) is not int or not 1 <= batch_size <= MAX_ROWS):
            raise ValueError('ARX_REPLAY_EPOCH')
        panel = self._panel
        digest = panel.digest()
        identity = ['arx-replay-seed-v1', self._seed, panel.namespace,
                    panel.task.to_dict(), panel.split, epoch]
        seed = int.from_bytes(hashlib.sha256(canonical(identity).encode()).digest(), 'big')
        indices = list(range(panel.groups))
        _public_rng(seed).shuffle(indices)
        packed = b''.join(struct.pack('>Q', i) for i in indices)
        input_digest = _sha(b'arx-replay-input-v1\0' + bytes.fromhex(digest))
        order_digest = _sha(b'arx-replay-order-be-u64-v1\0' + bytes.fromhex(input_digest)
                            + struct.pack('>QQ', epoch, panel.groups) + packed)
        return ArxEpoch(panel, epoch, batch_size, tuple(indices), digest, input_digest,
                        order_digest)


def _source(source: Any) -> None:
    if (type(source) is not dict or not source
            or any(type(k) is not str or not k or not _is_sha(v) for k, v in source.items())):
        raise ValueError('ARX_SOURCE')


def panel_metadata(batch: ArxBatch, recipe: ArxRecipe,
                   source: Mapping[str, str]) -> dict[str, Any]:
    """Task4 supplies trusted source {relative-path: sha256}; no source I/O here."""
    validate(recipe)
    _source(dict(source))
    if batch.task not in recipe.tasks or batch.namespace != recipe.namespace:
        raise ValueError('ARX_PANEL_IDENTITY')
    return dict(schema='arx-panel-npz-v1', encoding='arithmetic-word-msb0-big-endian-v1',
                recipe=recipe.to_dict(), task=batch.task.to_dict(), namespace=batch.namespace,
                split=batch.split, rows=batch.groups, digest=batch.digest(), source=dict(source))


def _metadata(meta: Any) -> tuple[ArxTask, ArxRecipe]:
    if (type(meta) is not dict or set(meta) != {'schema', 'encoding', 'recipe', 'task',
            'namespace', 'split', 'rows', 'digest', 'source'}
            or meta['schema'] != 'arx-panel-npz-v1'
            or meta['encoding'] != 'arithmetic-word-msb0-big-endian-v1'
            or type(meta['recipe']) is not dict):
        raise ValueError
    raw_tasks = meta['recipe']['tasks']
    if type(raw_tasks) is not list or len(raw_tasks) != 3:
        raise ValueError
    tasks = [task_from_dict(t) for t in raw_tasks]
    template = ArxRecipe(tasks=(tasks[0], tasks[1], tasks[2]))
    recipe: ArxRecipe = _decode(meta['recipe'], template, 'recipe')
    validate(recipe)
    if canonical(meta['recipe']) != canonical(recipe.to_dict()):
        raise ValueError
    task = task_from_dict(meta['task'])
    _source(meta['source'])
    _rows(meta['rows'])
    if (task not in recipe.tasks or meta['namespace'] != recipe.namespace
            or type(meta['split']) is not str or meta['split'] not in ('train', 'dev', 'test')
            or meta['rows'] % 2 or not _is_sha(meta['digest'])):
        raise ValueError
    return task, recipe


def encode_panel(batch: ArxBatch, metadata: Mapping[str, Any]) -> bytes:
    try:
        task, recipe = _metadata(metadata)
        _balanced(batch)
        if (task != batch.task or canonical(metadata) != canonical(
                panel_metadata(batch, recipe, metadata['source']))):
            raise ValueError
        encoded = canonical(metadata).encode()
        if len(encoded) > MAX_METADATA_BYTES:
            raise ValueError
        output = io.BytesIO()
        np.savez(output, ciphertext=batch.ciphertext, labels=batch.labels,
                 metadata=np.frombuffer(encoded, dtype=np.uint8))
        result = output.getvalue()
        if len(result) > MAX_PANEL_BYTES:
            raise ValueError
        return result
    except Exception:
        raise ValueError('ARX_PANEL_INVALID') from None


def _preflight(raw: bytes, task: ArxTask, rows: int, metadata: Mapping[str, Any]) -> None:
    """Bound ZIP/NPY and validate actual JSON identity before any np.load call."""
    if type(raw) is not bytes or not 22 <= len(raw) <= MAX_PANEL_BYTES:
        raise ValueError
    # Bound member count/directory bytes before ZipFile constructs member objects.
    if raw[-22:-18] != b'PK\x05\x06':
        raise ValueError
    end = struct.unpack_from('<4s4H2IH', raw, len(raw) - 22)
    if (end[1:5] != (0, 0, 3, 3) or not 0 < end[5] <= 512
            or end[6] + end[5] != len(raw) - 22 or end[7] != 0):
        raise ValueError
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        if (len(infos) != 3 or {i.filename for i in infos} != {
                'ciphertext.npy', 'labels.npy', 'metadata.npy'} or archive.comment
                or sum(i.file_size for i in infos) > MAX_PANEL_BYTES):
            raise ValueError
        ranges: list[tuple[int, int]] = []
        for info in infos:
            if (info.compress_type != zipfile.ZIP_STORED or info.flag_bits
                    or info.compress_size != info.file_size or info.extra or info.comment
                    or not 0 < info.file_size <= MAX_PANEL_BYTES):
                raise ValueError
            # Check local/central names and method as well, bound ZIP64 local extra.
            offset = info.header_offset
            if offset < 0 or raw[offset:offset + 4] != b'PK\x03\x04':
                raise ValueError
            header = struct.unpack_from('<4s5H3I2H', raw, offset)
            flags, method, name_len, extra_len = header[2], header[3], header[-2], header[-1]
            name_start = offset + 30
            if (flags or method != 0 or extra_len > 32
                    or raw[name_start:name_start + name_len] != info.filename.encode('ascii')):
                raise ValueError
            begin = name_start + name_len + extra_len
            ranges.append((offset, begin + info.file_size))
            with archive.open(info) as stream:
                version = np.lib.format.read_magic(stream)
                if version != (1, 0):
                    raise ValueError
                header_length = stream.read(2)
                if len(header_length) != 2 or not 0 < struct.unpack('<H', header_length)[0] <= 1024:
                    raise ValueError
                stream.seek(8)
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                    stream, max_header_size=1024)
                if (dtype != np.uint8 or fortran or type(shape) is not tuple
                        or any(type(x) is not int or x <= 0 for x in shape)):
                    raise ValueError
                expected = ((rows, 2, task.block_bytes) if info.filename == 'ciphertext.npy'
                            else (rows, 1) if info.filename == 'labels.npy' else None)
                if expected is None:
                    if len(shape) != 1 or shape[0] > MAX_METADATA_BYTES:
                        raise ValueError
                elif shape != expected:
                    raise ValueError
                size = 1
                for dimension in shape:
                    size *= dimension
                if stream.tell() + size != info.file_size:
                    raise ValueError
                if info.filename == 'metadata.npy':
                    # Header bounds size to <=64KiB; never allocate from a hostile
                    # unchecked shape or trust only the caller's expected identity.
                    encoded = stream.read(size)
                    if len(encoded) != size:
                        raise ValueError
                    actual = json.loads(encoded, object_pairs_hook=_unique)
                    if canonical(actual) != canonical(metadata):
                        raise ValueError
        ranges.sort()
        if (ranges[0][0] != 0 or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:]))
                or ranges[-1][1] != archive.start_dir):
            raise ValueError
        # EOCD must terminate the bytes; disallow multi-disk, trailing payload,
        # ZIP comments, hidden central members and unaccounted directory bytes.
        central_size = sum(46 + len(i.filename.encode('ascii')) for i in infos)
        if (end[1:5] != (0, 0, 3, 3) or end[5] != central_size
                or end[6] != archive.start_dir or end[7] != 0
                or end[6] + end[5] != len(raw) - 22):
            raise ValueError


def decode_panel(raw: bytes, expected: Mapping[str, Any]) -> ArxBatch:
    try:
        task, recipe = _metadata(expected)
        _preflight(raw, task, expected['rows'], expected)
        with np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=1024) as archive:
            batch = ArxBatch(archive['ciphertext'], archive['labels'], task,
                             expected['split'], expected['namespace'])
        _balanced(batch)
        if canonical(panel_metadata(batch, recipe, expected['source'])) != canonical(expected):
            raise ValueError
        return batch
    except Exception:
        raise ValueError('ARX_PANEL_INVALID') from None
