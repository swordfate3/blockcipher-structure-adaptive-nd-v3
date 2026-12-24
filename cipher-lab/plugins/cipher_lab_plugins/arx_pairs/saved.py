"""LEA10 / finite pinned CHAM25 panels; decode only explicitly requested splits."""
from __future__ import annotations

import io
import json
import math
import zipfile
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from cipher_lab_plugins.innovation1.source import no_reparse
from numpy.typing import NDArray

from cipher_lab.artifacts import _decode, _location, _validate, read_binary, read_saved

from .config import CARD_METHOD, CHAM_RESNET_METHOD, METHOD, RESNET_METHOD, Config, parse

if TYPE_CHECKING:
    from .saved_spn import SpnSavedPanels

SPLITS = ('train', 'dev', 'test')


def bind_feistel(config: Config, destination: Path, run_id: str) -> SpnSavedPanels:
    """Reuse the matched reader and its pinned M → A records, not the historical model."""
    from .config import FEISTEL_CONFIGS, FEISTEL_RESNET_METHOD
    from .saved_spn import SpnSavedPanels

    if config not in FEISTEL_CONFIGS:
        raise ValueError('INVALID_CONFIG')
    matched = replace(config, method=FEISTEL_RESNET_METHOD, namespace=FEISTEL_RESNET_METHOD)
    panels = SpnSavedPanels.bind(matched, destination, run_id)
    for root, _ in panels.records:
        target = no_reparse(destination)
        if root.is_relative_to(target) or target.is_relative_to(root):
            raise ValueError('SOURCE_DESTINATION_ALIAS')
    for split, (_, _, rows, metadata) in zip(SPLITS, panels.refs, strict=True):
        expected = json.loads(metadata)
        recipe = expected['recipe']
        cipher = config.ciphers[0]
        if (rows != getattr(config, split) or expected['split'] != split
                or expected['cipher'] != cipher or expected['namespace'] != recipe['namespace']
                or recipe['seeds']['sample'] != config.sample_seed
                or recipe['data'][cipher] != dict(protocol='fresh-fixed-stratified-90-10-v1',
                                                   namespace=recipe['namespace'])):
            raise ValueError('INVALID_SOURCE')
    return panels


KEYS = ('ciphertext', 'labels', 'method', 'task', 'split', 'word_bits', 'rounds')
# Specific public source identity, not an extensible source registry.
CHAM_RUN_ID = 'arx-pairs-src-v1-20261205-02'
CHAM_RUN_PIN = (349378, '7e381571a5a02ff9cd92911634d2e5e51d8242fbd77efe3a2abc2481cb57369a')
CHAM_PANEL_PINS = (
    (17827646, '4b5949f51d600a229332ed5c9399897cedbf30f4f69eb451166598a340323018'),
    (2230070, '711541333b0616dc950c88e14acce23367b2d2528a607f418cb6fd022f7cc8c4'),
    (4458298, '9e98eea61b2c4c73c9633510b3ecdc7c0d2e2eba311020805bc6b0ce8df9ad8d'))


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _score(value: Any) -> None:
    if (not isinstance(value, dict) or any(type(value.get(k)) not in (int, float)
            or not math.isfinite(value[k]) for k in ('accuracy', 'bce'))
            or not 0 <= value['accuracy'] <= 1 or value['bce'] < 0):
        raise ValueError('INVALID_SOURCE')


@dataclass(frozen=True)
class SavedPanels:
    """Frozen JSON provenance and bounded references, never source model state."""

    root: Path
    run_id: str
    rows: tuple[int, int, int]
    refs: tuple[tuple[str, str, int], ...]
    _reuse_json: str

    @property
    def reuse(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self._reuse_json))  # Detached primitive copy.

    @classmethod
    def bind(cls, config: Config, destination_root: Path, destination_id: str) -> SavedPanels:
        if config.method == CHAM_RESNET_METHOD:
            return cls._bind_cham(config, destination_root, destination_id)
        if (config.method != RESNET_METHOD or config.source_root is None
                or config.source_run_id is None or config.source_run_sha256 is None):
            raise ValueError('INVALID_SOURCE')
        root, run_id = no_reparse(Path(config.source_root)), config.source_run_id
        destination = no_reparse(destination_root)
        if root == destination or run_id == destination_id:
            raise ValueError('SOURCE_DESTINATION_ALIAS')
        # Inspect only public references before read_saved streams ALL registered files.
        # Canonical schema/hash validation remains solely with the existing reader.
        record = json.loads(no_reparse(root / 'data' / run_id / 'run.json').read_bytes())
        if not isinstance(record, dict) or not isinstance(record.get('artifacts'), dict):
            raise ValueError('INVALID_SOURCE')
        for ref in record['artifacts']:
            no_reparse(_location(root, run_id, ref))
        saved: Any = read_saved(root, run_id)  # Streams all binary hashes, decodes none.
        if (saved['run_sha256'] != config.source_run_sha256
                or saved['status'] != 'SUCCEEDED'):
            raise ValueError('INVALID_SOURCE')
        recipe = saved['recipe']
        source_config = parse({k: v for k, v in recipe.items() if k not in ('tasks', 'modes')})
        if (source_config.method != CARD_METHOD or source_config.ciphers != ('LEA',)
                or source_config.tasks != config.tasks
                or _json(recipe) != _json(source_config.to_dict())
                or any(getattr(source_config, k) != getattr(config, k) for k in (
                    'train', 'dev', 'test', 'epochs', 'batch', 'eval_batch', 'init_seed',
                    'sample_seed', 'shuffle_seed', 'lr'))):
            raise ValueError('INVALID_SOURCE')
        summary, artifacts = saved['summary'], saved['artifacts']
        if summary.get('method') != CARD_METHOD or len(summary.get('fits', [])) != 1:
            raise ValueError('INVALID_SOURCE')
        fit = summary['fits'][0]
        curves, epoch = fit.get('curves', []), fit.get('best_epoch')
        if (fit.get('id') != 'LEA-card-best' or type(epoch) is not int
                or not 1 <= epoch <= config.epochs or len(curves) != config.epochs
                or [c.get('epoch') for c in curves] != list(range(1, config.epochs + 1))):
            raise ValueError('INVALID_SOURCE')
        for curve in curves:
            _score(curve.get('dev'))
        selected = [c['dev'] for c in curves if c['epoch'] == epoch]
        if len(selected) != 1 or selected[0]['bce'] != fit.get('best_bce'):
            raise ValueError('INVALID_SOURCE')
        best = min(curves, key=lambda c: c['dev']['bce'])
        if best['epoch'] != epoch:
            raise ValueError('INVALID_SOURCE')
        model_ref = fit.get('ref')
        if (model_ref != 'model/LEA-card-best.pt' or model_ref not in artifacts
                or artifacts[model_ref]['sha256'] != fit.get('sha256')):
            raise ValueError('INVALID_SOURCE')
        test = summary.get('test', {}).get('LEA')
        _score(test)
        refs = []
        panels = {}
        for split in SPLITS:
            ref = f'dataset/LEA-{split}.npz'
            meta = artifacts.get(ref)
            if (not isinstance(meta, dict) or meta.get('kind') != 'dataset'
                    or not 0 < meta['bytes'] <= getattr(config, split)*33 + 16384):
                raise ValueError('INVALID_SOURCE')
            refs.append((ref, meta['sha256'], meta['bytes']))
            panels[split] = dict(ref=ref, sha256=meta['sha256'], bytes=meta['bytes'])
        reuse = dict(source_run_id=run_id, source_run_sha256=saved['run_sha256'],
            task=recipe['tasks'][0], panels=panels,
            baseline=dict(id='LEA-card-best', fit=fit, selected_dev=selected[0], test=test),
            test_previously_observed=True, comparison='matched-panels exploratory, not blind')
        return cls(root, run_id, (config.train, config.dev, config.test), tuple(refs), _json(reuse))

    @classmethod
    def _bind_cham(cls, config: Config, destination_root: Path,
                   destination_id: str) -> SavedPanels:
        """Only pinned public JSON and CHAM path checks; never stream unrelated artifacts."""
        if (config.source_root is None or config.source_run_id != CHAM_RUN_ID
                or config.source_run_sha256 != CHAM_RUN_PIN[1]):
            raise ValueError('INVALID_SOURCE')
        root = no_reparse(Path(config.source_root))
        destination = no_reparse(destination_root)
        if (root.is_relative_to(destination) or destination.is_relative_to(root)
                or destination_id == CHAM_RUN_ID):
            raise ValueError('SOURCE_DESTINATION_ALIAS')
        path = no_reparse(root / 'data' / CHAM_RUN_ID / 'run.json')
        if path.stat().st_size != CHAM_RUN_PIN[0]:
            raise ValueError('INVALID_SOURCE')
        raw = path.read_bytes()
        if len(raw) != CHAM_RUN_PIN[0] or sha256(raw).hexdigest() != CHAM_RUN_PIN[1]:
            raise ValueError('INVALID_SOURCE')
        saved = cast(dict[str, Any], _validate(_decode(raw), CHAM_RUN_ID))
        recipe, summary, artifacts = saved['recipe'], saved['summary'], saved['artifacts']
        source = parse({k: v for k, v in recipe.items() if k not in ('tasks', 'modes')})
        if (saved['status'] != 'SUCCEEDED' or source.method != METHOD
                or source.ciphers != ('SPECK', 'LEA', 'CHAM')
                or _json(recipe) != _json(source.to_dict())
                or source.tasks[2:] != config.tasks or summary.get('method') != METHOD
                or any(getattr(source, k) != getattr(config, k) for k in (
                    'train', 'dev', 'test', 'batch', 'eval_batch', 'lr',
                    'init_seed', 'sample_seed', 'shuffle_seed'))):
            raise ValueError('INVALID_SOURCE')
        baselines = {}
        for mode in ('generic', 'wired'):
            slot = f'CHAM-{mode}-best'
            fits = [f for f in summary.get('fits', []) if f.get('id') == slot]
            if len(fits) != 1:
                raise ValueError('INVALID_SOURCE')
            fit = fits[0]
            curves, epoch = fit.get('curves', []), fit.get('best_epoch')
            if (type(epoch) is not int or not 1 <= epoch <= source.epochs
                    or len(curves) != source.epochs
                    or [c.get('epoch') for c in curves] != list(range(1, source.epochs+1))):
                raise ValueError('INVALID_SOURCE')
            for curve in curves:
                _score(curve.get('dev'))
            best = min(curves, key=lambda c: c['dev']['bce'])
            ref = f'model/{slot}.pt'
            if (best['epoch'] != epoch or best['dev']['bce'] != fit.get('best_bce')
                    or fit.get('ref') != ref or ref not in artifacts
                    or artifacts[ref]['sha256'] != fit.get('sha256')):
                raise ValueError('INVALID_SOURCE')
            test = summary.get('test', {}).get('CHAM', {}).get(mode)
            _score(test)
            baselines[mode] = dict(id=slot, fit=fit, selected_dev=best['dev'], test=test)
        refs, panels = [], {}
        for split, (size, digest) in zip(SPLITS, CHAM_PANEL_PINS, strict=True):
            ref = f'dataset/CHAM-{split}.npz'
            if artifacts.get(ref) != dict(kind='dataset', bytes=size, sha256=digest):
                raise ValueError('INVALID_SOURCE')
            no_reparse(_location(root, CHAM_RUN_ID, ref))
            refs.append((ref, digest, size))
            panels[split] = dict(ref=ref, bytes=size, sha256=digest)
        reuse = dict(source_run_id=CHAM_RUN_ID, source_run_sha256=CHAM_RUN_PIN[1],
            source=saved['source'], source_recipe=recipe, task=recipe['tasks'][2],
            panels=panels, baselines=baselines, test_previously_observed=True,
            comparison='matched-panels exploratory, not blind')
        return cls(root, CHAM_RUN_ID, (config.train, config.dev, config.test),
                   tuple(refs), _json(reuse))

    def panel(self, split: str) -> tuple[bytes, NDArray[np.uint8], NDArray[np.uint8], str]:
        if split not in SPLITS:
            raise ValueError('INVALID_SPLIT')
        index = SPLITS.index(split)
        ref, digest, size = self.refs[index]
        # Both the canonical record and selected artifact are read by read_binary.
        no_reparse(self.root / 'data' / self.run_id / 'run.json')
        no_reparse(_location(self.root, self.run_id, ref))
        raw = read_binary(self.root, self.run_id, ref, digest, size)
        if ref == f'dataset/CHAM-{split}.npz':
            ciphertext, labels = decode_panel(raw, self.rows[index], split, method=METHOD,
                task='CHAM', word_bits=16, rounds=25, block_bytes=8)
        else:
            ciphertext, labels = decode_panel(raw, self.rows[index], split)
        return raw, ciphertext, labels, digest


def decode_panel(raw: bytes, rows: int, split: str, *, method: str = CARD_METHOD,
                 task: str = 'LEA', word_bits: int = 32, rounds: int = 10, block_bytes: int = 16
                 ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Only actual np.savez ZIP_STORED seven-member archives; preflight before np.load."""
    if (type(rows) is not int or rows < 2 or rows % 2 or split not in SPLITS
            or (method, task, word_bits, rounds, block_bytes) not in (
                (CARD_METHOD, 'LEA', 32, 10, 16), (METHOD, 'CHAM', 16, 25, 8))
            or len(raw) > rows*(2*block_bytes+1) + 16384):
        raise ValueError('INVALID_PANEL')
    strings = dict(method=method, task=task, split=split)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if (len(members) != 7 or {m.filename for m in members} != {k+'.npy' for k in KEYS}
                    or archive.comment):
                raise ValueError
            for member in members:
                key = member.filename[:-4]
                if (member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1
                        or member.compress_size != member.file_size
                        or member.file_size > rows*(2*block_bytes+1) + 4096):
                    raise ValueError
                with archive.open(member) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                            stream, max_header_size=2048)
                    elif version == (2, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_2_0(
                            stream, max_header_size=2048)
                    else:
                        raise ValueError
                    expected_shape = ((rows, 2, block_bytes) if key == 'ciphertext' else
                                      (rows, 1) if key == 'labels' else ())
                    if fortran or shape != expected_shape or dtype.hasobject:
                        raise ValueError
                    if key in ('ciphertext', 'labels'):
                        if dtype != np.dtype('uint8'):
                            raise ValueError
                    elif key in strings:
                        if dtype != np.dtype(f'<U{len(strings[key])}'):
                            raise ValueError
                    elif dtype.kind != 'i' or dtype.itemsize not in (4, 8) or not dtype.isnative:
                        raise ValueError
                    payload = math.prod(shape)*dtype.itemsize
                    if stream.tell() + payload != member.file_size:
                        raise ValueError
        with np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=2048) as data:
            for key, expected in {**strings, 'word_bits': word_bits, 'rounds': rounds}.items():
                if data[key].item() != expected:
                    raise ValueError
            ciphertext, labels = data['ciphertext'], data['labels']
            if (not ciphertext.flags.c_contiguous or not labels.flags.c_contiguous
                    or not bool(((labels == 0) | (labels == 1)).all())
                    or int(labels.sum()) != rows//2):
                raise ValueError
            return ciphertext, labels
    except Exception:
        raise ValueError('INVALID_PANEL') from None
