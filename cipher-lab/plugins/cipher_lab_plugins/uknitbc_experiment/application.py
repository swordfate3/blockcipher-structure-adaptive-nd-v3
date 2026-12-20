"""Million-sample uKNIT-BC residual-network experiment."""
from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet
from cipher_lab.models.shared_m.spec import SharedMSpec
from cipher_lab.training.steps import initialized_network
from cipher_lab_plugins.uknitbc.differential import (
    DIFF_INPUT_W0_4_INTERNAL,
    W0_4_TRAIL,
    CiphertextPairDataset,
    make_c0c1_dataset_bulk,
    verify_characteristic,
)
from cipher_lab_plugins.uknitbc.structure import default_structure
from cipher_lab_plugins.uknitbc_experiment.config import ExperimentConfig
from cipher_lab_plugins.uknitbc_experiment.layout import column_scan_table

BASE_SPEC = SharedMSpec(96, 96, 8, (3, 5, 7, 9, 11), 64, 16)
ARM_SPECS = {
    'raw': (3, None, 67, 1_076_008),
    'structure': (27, column_scan_table(), 66, 1_072_166),
}
SOLID_CORE_FILES = (
    'src/cipher_lab/models/raw_capacity_resnet.py',
    'src/cipher_lab/models/shared_m/components.py',
    'src/cipher_lab/models/shared_m/spec.py',
    'src/cipher_lab/training_config.py',
    'src/cipher_lab/training/steps.py',
    'src/cipher_lab/representations/input.py',
    'src/cipher_lab/representations/neighborhoods.py',
    'src/cipher_lab/representations/card_m.py',
    'src/cipher_lab/artifacts.py',
)


def _rss_bytes() -> int:
    try:
        if sys.platform == 'linux':
            with open('/proc/self/statm', encoding='ascii') as stream:
                pages = int(stream.read(4096).split()[1])
            value = pages * os.sysconf('SC_PAGE_SIZE')
        elif sys.platform == 'win32':
            import ctypes as C

            class Counters(C.Structure):
                _fields_ = [
                    ('cb', C.c_ulong), ('PageFaultCount', C.c_ulong),
                    ('PeakWorkingSetSize', C.c_size_t), ('WorkingSetSize', C.c_size_t),
                    ('QuotaPeakPagedPoolUsage', C.c_size_t), ('QuotaPagedPoolUsage', C.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', C.c_size_t),
                    ('QuotaNonPagedPoolUsage', C.c_size_t), ('PagefileUsage', C.c_size_t),
                    ('PeakPagefileUsage', C.c_size_t),
                ]

            kernel = getattr(C, 'WinDLL')('kernel32', use_last_error=True)
            psapi = getattr(C, 'WinDLL')('psapi', use_last_error=True)
            kernel.GetCurrentProcess.restype = C.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [C.c_void_p, C.c_void_p, C.c_ulong]
            psapi.GetProcessMemoryInfo.restype = C.c_int
            counters = Counters()
            counters.cb = C.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(
                kernel.GetCurrentProcess(), C.byref(counters), C.sizeof(counters)
            ):
                raise OSError
            value = int(counters.WorkingSetSize)
        else:
            raise OSError
    except Exception:
        raise RuntimeError('RSS_UNAVAILABLE') from None
    if value <= 0:
        raise RuntimeError('RSS_UNAVAILABLE')
    return value


class _ResourceGuard:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.start_wall = time.monotonic()
        self.start_cpu = time.process_time()

    def check(self) -> None:
        if time.monotonic() - self.start_wall > self.config.wall_seconds:
            raise RuntimeError('WALL_LIMIT')
        if time.process_time() - self.start_cpu > self.config.cpu_seconds:
            raise RuntimeError('CPU_LIMIT')
        if _rss_bytes() > self.config.rss_bytes:
            raise RuntimeError('RSS_LIMIT')


def _derive_seed(base: int, split: str, purpose: str) -> int:
    digest = sha256(f'{base}:{split}:{purpose}'.encode('ascii')).digest()
    return int.from_bytes(digest[:8], 'big')


def _verify_cuda_uuid(expected: str) -> None:
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None or visible.strip().lower() != expected.lower():
        raise RuntimeError('GPU_VISIBLE_MISMATCH')
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'],
            shell=False, timeout=10, capture_output=True, text=True, check=True,
        )
    except Exception:
        raise RuntimeError('GPU_UUID_UNVERIFIED') from None
    uuids = [line.strip().lower() for line in result.stdout.splitlines() if line.strip()]
    if not uuids:
        raise RuntimeError('GPU_UUID_UNVERIFIED')
    if expected.lower() not in uuids:
        raise RuntimeError('GPU_UUID_MISMATCH')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('GPU_VISIBLE_MISMATCH')
    props = torch.cuda.get_device_properties(0)
    actual = getattr(props, 'uuid', None)
    if actual is not None:
        if isinstance(actual, bytes):
            actual_text = actual.decode('ascii', errors='replace')
        else:
            actual_text = str(actual)
        if actual_text.lower().startswith('gpu-'):
            actual_text = actual_text[4:]
        expected_text = expected.lower()
        if expected_text.startswith('gpu-'):
            expected_text = expected_text[4:]
        if actual_text.lower() != expected_text:
            raise RuntimeError('GPU_UUID_MISMATCH')
        # Verify the UUID identity is a valid CUDA UUID string.
        if not re.fullmatch(
            r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',
            actual_text.lower(),
        ):
            raise RuntimeError('GPU_UUID_UNVERIFIED')


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def source_identity() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    files: list[Path] = []
    for directory in (
        root / 'plugins/cipher_lab_plugins/uknitbc',
        root / 'plugins/cipher_lab_plugins/uknitbc_experiment',
    ):
        files.extend(sorted(directory.glob('*.py')))
    files.extend(root / relative for relative in SOLID_CORE_FILES)
    result: dict[str, str] = {}
    for path in files:
        if not path.is_file():
            raise ArtifactError('SOURCE_UNAVAILABLE')
        key = path.relative_to(root).as_posix()
        result[key] = _sha256(path)
    return dict(sorted(result.items()))


def build_model(arm: str) -> nn.Module:
    if arm not in ARM_SPECS:
        raise ValueError('INVALID_ARM')
    channels_in, table, head_hidden, expected = ARM_SPECS[arm]
    spec = replace(BASE_SPEC, head_hidden=head_hidden)
    model = RawCapacityResNet(spec, channels_in=channels_in, table=table)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != expected:
        raise ValueError('PARAMETER_COUNT_MISMATCH')
    return model


def _dataset_bytes(dataset: CiphertextPairDataset) -> bytes:
    packed = np.packbits(dataset.inputs.reshape(-1, 2 * 64), axis=1)
    stream = io.BytesIO()
    np.savez_compressed(
        stream,
        inputs_packed=packed,
        labels=dataset.labels,
        rounds=np.asarray(dataset.rounds, dtype=np.int64),
        difference=np.asarray(dataset.difference, dtype=np.uint64),
    )
    return stream.getvalue()


def _checkpoint_bytes(
    model: nn.Module, arm: str, epoch: int, dev_bce: float
) -> bytes:
    state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    stream = io.BytesIO()
    torch.save(
        {'schema': 1, 'arm': arm, 'epoch': epoch, 'dev_bce': dev_bce,
         'state_dict': state},
        stream,
    )
    return stream.getvalue()


def _load_checkpoint(model: nn.Module, content: bytes, device: torch.device) -> None:
    raw = torch.load(io.BytesIO(content), map_location='cpu', weights_only=False)
    if not isinstance(raw, dict) or raw.get('schema') != 1:
        raise ValueError('CHECKPOINT_INVALID')
    state = raw.get('state_dict')
    if not isinstance(state, dict) or set(state) != set(model.state_dict()):
        raise ValueError('CHECKPOINT_INVALID')
    model.load_state_dict(cast(dict[str, Tensor], state), strict=True)
    model.to(device)
    model.eval()


def _evaluate(
    model: nn.Module,
    inputs: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    batch: int,
    guard: _ResourceGuard,
    counts: dict[str, int],
) -> dict[str, object]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, len(inputs), batch):
            guard.check()
            xb = torch.from_numpy(
                inputs[start:start + batch].astype(np.float32)
            ).to(device)
            yb = torch.from_numpy(labels[start:start + batch]).to(device)
            logits = model(xb)
            counts['forward_rows'] += len(xb)
            guard.check()
            loss = F.binary_cross_entropy_with_logits(logits, yb, reduction='sum')
            loss_value = float(loss.detach().cpu())
            if not math.isfinite(loss_value):
                raise ValueError('NONFINITE_METRIC')
            total_loss += loss_value
            correct += int(((logits > 0) == (yb > 0.5)).sum().detach().cpu())
            total += len(xb)
    if total == 0:
        raise ValueError('EMPTY_PANEL')
    bce = total_loss / total
    accuracy = correct / total
    if not math.isfinite(bce) or not math.isfinite(accuracy):
        raise ValueError('NONFINITE_METRIC')
    return {'rows': float(total), 'accuracy': accuracy, 'bce': bce}


def train_arm(
    arm: str,
    config: ExperimentConfig,
    train: CiphertextPairDataset,
    dev: CiphertextPairDataset,
    store: RunStore,
    device: torch.device,
    guard: _ResourceGuard,
    summary: dict[str, object],
    counts: dict[str, int],
) -> dict[str, object]:
    model = initialized_network(lambda: build_model(arm), config.init_seed)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    curves: list[dict[str, object]] = []
    best: dict[str, object] | None = None
    best_bce = math.inf
    written = False
    arm_summary: dict[str, object] = {'curves': curves, 'best': None}
    cast(dict[str, object], summary['arms'])[arm] = arm_summary
    train_inputs, train_labels = train.inputs, train.labels
    dev_inputs, dev_labels = dev.inputs, dev.labels
    for epoch in range(1, config.epochs + 1):
        rng = np.random.Generator(
            np.random.PCG64(config.shuffle_seed * 100_000 + epoch)
        )
        order = rng.permutation(len(train_inputs))
        model.train()
        running_loss = 0.0
        seen = 0
        for start in range(0, len(train_inputs), config.batch):
            guard.check()
            index = order[start:start + config.batch]
            xb = torch.from_numpy(train_inputs[index].astype(np.float32)).to(device)
            yb = torch.from_numpy(train_labels[index]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            counts['forward_rows'] += len(index)
            guard.check()
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss_value = float(loss.detach().cpu())
            if not math.isfinite(loss_value):
                raise ValueError('NONFINITE_METRIC')
            guard.check()
            loss.backward()  # type: ignore[no-untyped-call]  # PyTorch stub
            guard.check()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            guard.check()
            optimizer.step()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            counts['optimizer_updates'] += 1
            running_loss += loss_value * len(index)
            seen += len(index)
        train_bce = running_loss / max(seen, 1)
        if not math.isfinite(train_bce):
            raise ValueError('NONFINITE_METRIC')
        dev_metrics = _evaluate(
            model, dev_inputs, dev_labels, device, config.eval_batch, guard, counts
        )
        curves.append({'epoch': epoch, 'train_bce': train_bce, 'dev': dev_metrics})
        dev_bce = float(cast(float, dev_metrics['bce']))
        if dev_bce < best_bce:
            best_bce = dev_bce
            store.write_snapshot({'recipe': config.to_dict(), 'summary': summary,
                                  'counts': counts})
            content = _checkpoint_bytes(model, arm, epoch, best_bce)
            digest = sha256(content).hexdigest()
            ref = store.write_model(f'{arm}-best', content, replace=written)
            written = True
            best = {
                'epoch': epoch, 'dev_bce': best_bce,
                'dev_accuracy': dev_metrics['accuracy'],
                'ref': ref, 'sha256': digest,
            }
            arm_summary['best'] = best
        guard.check()
        store.write_snapshot({'recipe': config.to_dict(), 'summary': summary,
                              'counts': counts})
    if best is None:
        raise ValueError('NO_CHECKPOINT')
    return {'curves': curves, 'best': best}


def render_report(saved: dict[str, object]) -> dict[str, bytes]:
    summary = cast(dict[str, object], saved['summary'])
    arms = cast(dict[str, object], summary.get('arms', {}))
    lines = [
        '# uKNIT-BC r4 million-sample residual-network experiment',
        '',
        f"- Status: {saved['status']}",
        f"- Run: {saved['run_id']}",
        f"- Recipe: {summary.get('method', 'UNKNOWN')}",
        '',
    ]
    test = cast(dict[str, object], summary.get('test', {}))
    for arm in ('raw', 'structure'):
        info = cast(dict[str, object], arms.get(arm, {}))
        best = cast(dict[str, object], info.get('best') or {})
        score = cast(dict[str, object], test.get(arm, {}))
        lines.append(
            f"- {arm}: best_epoch={best.get('epoch', 'UNKNOWN')} "
            f"dev_bce={best.get('dev_bce', 'UNKNOWN')} "
            f"test_acc={score.get('accuracy', 'UNKNOWN')} "
            f"test_bce={score.get('bce', 'UNKNOWN')}"
        )
    lines.append('')
    lines.append('Single fixed synthetic protocol; no full-round security inference.')
    report = '\n'.join(lines).encode('utf-8')
    html = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<pre>' + report.decode('utf-8').replace('&', '&amp;').replace('<', '&lt;')
        + '</pre></html>'
    ).encode('utf-8')
    source = json.dumps(
        {'schema': 1, 'run_id': saved['run_id'], 'run_ref': saved['run_ref'],
         'run_sha256': saved['run_sha256']},
        sort_keys=True, separators=(',', ':'), ensure_ascii=True,
    ).encode('ascii') + b'\n'
    return {'report.md': report, 'index.html': html, 'source.json': source}


def run_experiment(
    config: ExperimentConfig, root: Path, run_id: str
) -> tuple[dict[str, object] | None, str]:
    spec = default_structure()
    check = verify_characteristic(spec, W0_4_TRAIL)
    if (check.total_log2 != config.log2_probability
            or DIFF_INPUT_W0_4_INTERNAL != int(config.difference_internal, 16)):
        raise ValueError('DIFFERENTIAL_PROTOCOL_MISMATCH')
    if run_id != config.run_id or str(root) != config.output_root:
        raise ValueError('OUTPUT_IDENTITY_MISMATCH')
    device = torch.device(config.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('GPU_UNAVAILABLE')
        _verify_cuda_uuid(config.gpu_uuid)
        props = torch.cuda.get_device_properties(device)
        total_memory = int(props.total_memory)
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, config.cuda_bytes / total_memory), device
        )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    guard = _ResourceGuard(config)
    store = RunStore.claim(
        root, run_id, output_bytes=config.output_bytes, needs_models=True,
        model_slots=('raw-best', 'structure-best'), source_supplier=source_identity,
    )
    summary: dict[str, object] = {
        'method': config.method, 'backend_identity': 'uknitbc-r4-nd-1m-v1',
        'scientific_validation': False, 'source': store.source_snapshot(),
        'data': {}, 'arms': {}, 'test': {}, 'reason': '',
    }
    counts: dict[str, int] = {'optimizer_updates': 0, 'forward_rows': 0,
                              'real_blocks': 0}
    try:
        store.write_snapshot({'recipe': config.to_dict(), 'policy': config.to_dict(),
                              'summary': summary, 'counts': counts})
        guard.check()
        def add_blocks(number: int) -> None:
            counts['real_blocks'] += number

        split_seeds = {
            split: (
                _derive_seed(config.sample_seed, split, 'sample'),
                _derive_seed(config.key_seed, split, 'key'),
            )
            for split in ('train', 'dev', 'test')
        }
        guard.check()
        train = make_c0c1_dataset_bulk(
            spec, rounds=config.rounds, difference=int(config.difference_internal, 16),
            size=config.train // 2, seed=split_seeds['train'][0],
            key_seed=split_seeds['train'][1], check=guard.check,
            on_blocks=add_blocks,
        )
        guard.check()
        dev = make_c0c1_dataset_bulk(
            spec, rounds=config.rounds, difference=int(config.difference_internal, 16),
            size=config.dev // 2, seed=split_seeds['dev'][0],
            key_seed=split_seeds['dev'][1], check=guard.check,
            on_blocks=add_blocks,
        )
        guard.check()
        for split, dataset, seeds in (
            ('train', train, split_seeds['train']),
            ('dev', dev, split_seeds['dev']),
        ):
            payload = _dataset_bytes(dataset)
            digest = sha256(payload).hexdigest()
            store.write_snapshot({'recipe': config.to_dict(), 'policy': config.to_dict(),
                                  'summary': summary, 'counts': counts})
            ref = store.write_dataset(f'{split}', payload)
            cast(dict[str, object], summary['data'])[split] = {
                'rows': len(dataset.inputs), 'ref': ref, 'sha256': digest,
                'rounds': config.rounds, 'difference': config.difference_internal,
                'sample_seed': seeds[0], 'key_seed': seeds[1],
            }
            del payload, digest
        store.write_snapshot({'recipe': config.to_dict(), 'policy': config.to_dict(),
                              'summary': summary, 'counts': counts})
        for arm in ('raw', 'structure'):
            guard.check()
            train_arm(arm, config, train, dev, store, device, guard, summary, counts)
            store.write_snapshot({'recipe': config.to_dict(), 'policy': config.to_dict(),
                                  'summary': summary, 'counts': counts})
        del train, dev
        # Reload BOTH selected checkpoints before generating or scoring TEST.
        reloaded: dict[str, nn.Module] = {}
        arms_map = cast(dict[str, object], summary['arms'])
        for arm in ('raw', 'structure'):
            guard.check()
            arm_info = cast(dict[str, object], arms_map[arm])
            best = cast(dict[str, object], arm_info['best'])
            content = store.read_model(
                str(best['ref']), str(best['sha256']), config.output_bytes
            )
            model = build_model(arm)
            _load_checkpoint(model, content, device)
            reloaded[arm] = model
            del content
            guard.check()
        guard.check()
        test = make_c0c1_dataset_bulk(
            spec, rounds=config.rounds, difference=int(config.difference_internal, 16),
            size=config.test // 2, seed=split_seeds['test'][0],
            key_seed=split_seeds['test'][1], check=guard.check,
            on_blocks=add_blocks,
        )
        guard.check()
        payload = _dataset_bytes(test)
        test_digest = sha256(payload).hexdigest()
        store.write_snapshot({'recipe': config.to_dict(), 'policy': config.to_dict(),
                              'summary': summary, 'counts': counts})
        test_ref = store.write_dataset('test', payload)
        cast(dict[str, object], summary['data'])['test'] = {
            'rows': len(test.inputs), 'ref': test_ref, 'sha256': test_digest,
            'rounds': config.rounds, 'difference': config.difference_internal,
            'sample_seed': split_seeds['test'][0], 'key_seed': split_seeds['test'][1],
        }
        del payload, test_digest
        for arm in ('raw', 'structure'):
            score = _evaluate(
                reloaded[arm], test.inputs, test.labels, device,
                config.eval_batch, guard, counts,
            )
            cast(dict[str, object], summary['test'])[arm] = score
            del reloaded[arm]
        del reloaded, test
        guard.check()
        summary['reason'] = 'COMPLETE'
        store.finalize({'status': 'SUCCEEDED', 'summary': summary,
                        'counts': counts, 'recipe': config.to_dict(),
                        'policy': config.to_dict()})
    except Exception as error:
        if not store._sealed:
            reason = (str(error) if isinstance(error, (ValueError, RuntimeError))
                      else 'EXECUTION_FAILED')
            try:
                store.finalize({'status': 'FAILED',
                                'summary': {**summary, 'reason': reason},
                                'counts': counts, 'recipe': config.to_dict(),
                                'policy': config.to_dict()})
            except Exception:
                pass
        raise
    try:
        saved = read_saved(root, run_id)
    except Exception:
        return None, 'FAILED'
    try:
        store.write_report_files(render_report(saved))
    except Exception:
        return saved, 'FAILED'
    return saved, 'SAVED'
