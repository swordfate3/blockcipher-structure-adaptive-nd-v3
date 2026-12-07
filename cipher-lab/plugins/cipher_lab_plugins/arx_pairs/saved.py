"""LEA10 matched public panels: bind once, decode only explicitly requested splits."""
from __future__ import annotations

import io
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from cipher_lab_plugins.innovation1.source import no_reparse
from numpy.typing import NDArray

from cipher_lab.artifacts import _location, read_binary, read_saved

from .config import CARD_METHOD, RESNET_METHOD, Config, parse

SPLITS = ('train', 'dev', 'test')
KEYS = ('ciphertext', 'labels', 'method', 'task', 'split', 'word_bits', 'rounds')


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

    def panel(self, split: str) -> tuple[bytes, NDArray[np.uint8], NDArray[np.uint8], str]:
        if split not in SPLITS:
            raise ValueError('INVALID_SPLIT')
        index = SPLITS.index(split)
        ref, digest, size = self.refs[index]
        # Both the canonical record and selected artifact are read by read_binary.
        no_reparse(self.root / 'data' / self.run_id / 'run.json')
        no_reparse(_location(self.root, self.run_id, ref))
        raw = read_binary(self.root, self.run_id, ref, digest, size)
        ciphertext, labels = decode_panel(raw, self.rows[index], split)
        return raw, ciphertext, labels, digest


def decode_panel(raw: bytes, rows: int, split: str
                 ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Only actual np.savez ZIP_STORED seven-member archives; preflight before np.load."""
    if (type(rows) is not int or rows < 2 or rows % 2 or split not in SPLITS
            or len(raw) > rows*33 + 16384):
        raise ValueError('INVALID_PANEL')
    strings = dict(method=CARD_METHOD, task='LEA', split=split)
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
                        or member.file_size > rows*33 + 4096):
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
                    expected_shape = ((rows, 2, 16) if key == 'ciphertext' else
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
            for key, expected in {**strings, 'word_bits': 32, 'rounds': 10}.items():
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
