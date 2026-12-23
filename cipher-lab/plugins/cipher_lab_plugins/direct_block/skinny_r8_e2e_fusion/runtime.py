"""Frozen warm-start archives and the FP32 fused EndToEndSkinnyFusion training engine."""
from __future__ import annotations

import os
import stat
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet

from ...innovation1.source import no_reparse
from ..fit import Engine, Floats, Labels
from ..simeck_r3_filtered_arm.runtime import _validated_state
from ..skinny_r8_inv_pred.runtime import load_predictor
from ..skinny_r8_peel_pair.runtime import _gpu_utilization as _gpu_utilization
from ..skinny_r8_peel_pair.runtime import configure as configure
from ..skinny_r8_peel_pair.runtime import device as device
from . import config, data, model

_READ_BYTES = 1 << 20
_GROUPS = ('peeler', 'classifier')


def _read_bounded(folder: Path, name: str, *, expected_bytes: int,
                  expected_sha256: str) -> bytes:
    """Read one frozen archive as raw bounded bytes; never a key nor a fresh draw."""
    path = no_reparse(folder / name)
    before = path.lstat()
    handle = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
                     | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
    try:
        info = os.fstat(handle)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_size != expected_bytes or not os.path.samestat(info, before)
                or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError('invalid archive metadata')
        chunks: list[bytes] = []
        remaining = info.st_size
        while remaining:
            chunk = os.read(handle, min(remaining, _READ_BYTES))
            if not chunk:
                raise ValueError('truncated archive')
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(handle)
        if (os.read(handle, 1) or not os.path.samestat(info, path.lstat())
                or (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError('archive changed while reading')
        raw = b''.join(chunks)
    finally:
        os.close(handle)
    if len(raw) != expected_bytes or sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('archive digest mismatch')
    return raw


def _archive_folder(env: str) -> Path:
    folder = Path(os.environ.get(env, ''))
    if not folder.is_absolute() or not no_reparse(folder).is_dir():
        raise ValueError('invalid archive directory')
    return folder


def _read_predictor_archive(key_id: str) -> bytes:
    """Read the frozen Stage B1 inverse predictor archive; never a key."""
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown predictor key id')
    try:
        folder = _archive_folder(config.PREDICTOR_ARCHIVE_ENV)
        return _read_bounded(folder, f'{config.PREDICTOR_SLOTS[key_id]}.pt',
                             expected_bytes=config.PREDICTOR_BYTES,
                             expected_sha256=config.PREDICTOR_SHA256[key_id])
    except Exception:
        raise ValueError('invalid predictor archive') from None


def _read_classifier_archive(key_id: str) -> bytes:
    """Read the frozen Stage B2 classifier archive; never a key."""
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown classifier key id')
    try:
        folder = _archive_folder(config.CLASSIFIER_ARCHIVE_ENV)
        return _read_bounded(folder, f'{config.CLASSIFIER_SLOTS[key_id]}.pt',
                             expected_bytes=config.CLASSIFIER_BYTES,
                             expected_sha256=config.CLASSIFIER_SHA256[key_id])
    except Exception:
        raise ValueError('invalid classifier archive') from None


def load_peeler(key_id: str) -> nn.Module:
    """Stage B1 frozen CPU peeler, strictly bound to key, source and checkpoint digests."""
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('invalid predictor binding')
    _, key_sha = data.read_key(key_id)
    network = load_predictor(
        _read_predictor_archive(key_id), torch.device('cpu'), slot=config.PREDICTOR_SLOTS[key_id],
        key_sha256=key_sha, source_sha256=config.PREDICTOR_SOURCE_SHA256,
        expected_checkpoint_sha256=config.PREDICTOR_SHA256[key_id])
    return network.requires_grad_(False).eval()


def load_classifier_state(key_id: str) -> dict[str, Tensor]:
    """Stage B2 frozen classifier tensors validated against the exact peel-pair identity."""
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('invalid classifier binding')
    raw = _read_classifier_archive(key_id)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(config.INIT_SEED)
        network = WordResNet(block_words=2)
    identity = f'{config.CLASSIFIER_METHOD}/{config.CLASSIFIER_SLOTS[key_id]}/e{config.EPOCHS}'
    return _validated_state(network, raw, identity=identity, max_bytes=config.CHECKPOINT_BYTES,
                            expected_steps=config.CLASSIFIER_PRIOR_STEPS)


def arm_of(slot: str) -> str:
    """Split one frozen ``<key>-<arm>`` slot into its arm; the arm is validated exactly once."""
    if type(slot) is not str or slot not in config.SLOTS:
        raise ValueError('invalid fusion slot')
    return slot.split('-', 1)[1]


class FusionEngine(Engine, Protocol):
    """Training engine of this plugin: strict restore, per-epoch LR schedule, peel readout."""

    def predict_with_peel(self, inputs: Floats) -> tuple[Floats, Floats]: ...
    def set_epoch(self, epoch: int) -> dict[str, float]: ...


class _FusionEngine:
    """FP32 fused engine with two LR groups, strict restore and single-pass peel readout."""

    def __init__(self, network: model.EndToEndSkinnyFusion, device: torch.device, *, identity: str,
                 arm: str, fit_steps: int, prior_classifier_steps: int = 0,
                 checkpoint_bytes: int = config.CHECKPOINT_BYTES) -> None:
        if config.INPUT_BITS != 128 or torch.get_default_dtype() != torch.float32:
            raise ValueError('invalid FP32 fused recipe')
        if type(fit_steps) is not int or fit_steps <= 0:
            raise ValueError('invalid fit step count')
        if type(prior_classifier_steps) is not int or prior_classifier_steps < 0:
            raise ValueError('invalid prior step count')
        if arm not in config.ARMS:
            raise ValueError('invalid fusion arm')
        self._device = device
        self._model = network.to(device=device, dtype=torch.float32)
        self._identity = identity
        self._arm = arm
        self._checkpoint_bytes = checkpoint_bytes
        self.fit_steps = fit_steps
        self.prior_classifier_steps = prior_classifier_steps
        # BatchNorm is updated once per training forward; a warm start inherits the
        # Stage B2 count so the final archive carries prior + fit_steps exactly.
        self.expected_steps = prior_classifier_steps + fit_steps
        self._restored = False
        self._optimizer = torch.optim.RMSprop(
            [{'params': list(self._model.peeler.parameters()), 'name': 'peeler'},
             {'params': list(self._model.classifier.parameters()), 'name': 'classifier'}],
            lr=config.COLD_START_LR, **config.optimizer_base_options())
        self.set_epoch(0)

    @property
    def arm(self) -> str:
        return self._arm

    def _input(self, inputs: Floats) -> Tensor:
        if (type(inputs) is not np.ndarray or inputs.dtype != np.float32 or inputs.ndim != 2
                or inputs.shape[1:] != (config.INPUT_BITS,) or not len(inputs)
                or not np.isfinite(inputs).all() or np.any((inputs != 0.) & (inputs != 1.))):
            raise ValueError('expected binary FP32 [N,128] ciphertext bits')
        return torch.from_numpy(np.ascontiguousarray(inputs)).to(self._device)

    def _sync(self) -> None:
        if self._device.type == 'cuda':
            torch.cuda.synchronize(self._device)

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        if self._restored:
            raise ValueError('restored engine is read-only')
        self._model.train()
        self._optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=self._device.type, enabled=False):
            logits, _ = self._model.forward_with_peel(self._input(inputs))
        self._sync()

        def backward(labels: Labels) -> float:
            if (labels.dtype != np.uint8 or labels.shape != tuple(logits.shape)
                    or bool((labels > 1).any())):
                raise ValueError('invalid training labels')
            targets = torch.from_numpy(labels).to(self._device, dtype=torch.float32)
            with torch.autocast(device_type=self._device.type, enabled=False):
                loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            value = float(loss.detach().item())
            if not bool(loss.isfinite()):
                raise ValueError('invalid training loss')
            loss.backward()  # type: ignore[no-untyped-call]  # PyTorch stub
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), config.GRAD_CLIP,
                                           error_if_nonfinite=True)
            return value

        return backward

    def update(self) -> None:
        if self._restored:
            raise ValueError('restored engine is read-only')
        self._optimizer.step()
        self._sync()

    def predict_with_peel(self, inputs: Floats) -> tuple[Floats, Floats]:
        """One forward pass returning ``(cls_logits [N,1], peel_logits [N,2,64])``."""
        if not self._restored:
            raise ValueError('fused engine requires strict checkpoint restore before evaluation')
        self._model.eval()
        with torch.no_grad(), torch.autocast(device_type=self._device.type, enabled=False):
            logits, peel = self._model.forward_with_peel(self._input(inputs))
            cls = logits.detach().to(device='cpu', dtype=torch.float32).numpy()
            peeled = peel.detach().to(device='cpu', dtype=torch.float32).numpy()
        self._sync()
        if (type(cls) is not np.ndarray or cls.dtype != np.float32
                or cls.shape != (len(inputs), 1) or not np.isfinite(cls).all()
                or type(peeled) is not np.ndarray or peeled.dtype != np.float32
                or peeled.shape != (len(inputs), 2, 64) or not np.isfinite(peeled).all()):
            raise ValueError('invalid fused engine response')
        return cast(Floats, cls), cast(Floats, peeled)

    def predict(self, inputs: Floats) -> Floats:
        return self.predict_with_peel(inputs)[0]

    def set_epoch(self, epoch: int) -> dict[str, float]:
        """Apply the per-arm LR schedule; returns the two group rates actually set."""
        groups = self._optimizer.param_groups
        if len(groups) != 2 or [group.get('name') for group in groups] != list(_GROUPS):
            raise ValueError('invalid optimizer groups')
        if self._arm == 'e2e-cold-start':
            rates = {'peeler_lr': config.COLD_START_LR, 'classifier_lr': config.COLD_START_LR}
        else:
            factor = config.cosine_factor(epoch)
            rates = {'peeler_lr': config.FT_PEELER_LR * factor,
                     'classifier_lr': config.FT_CLASSIFIER_LR * factor}
        for group, name in zip(groups, _GROUPS, strict=True):
            group['lr'] = rates[f'{name}_lr']
        return rates

    def dump(self) -> bytes:
        from ..cube_compare import checkpoint

        return checkpoint.dump(self._model, identity=self._identity,
                               max_bytes=self._checkpoint_bytes)

    def restore(self, raw: bytes) -> None:
        state = _validated_state(self._model, raw, identity=self._identity,
                                 max_bytes=self._checkpoint_bytes,
                                 expected_steps=self.expected_steps)
        self._model.load_state_dict(state, strict=True)
        self._optimizer.state.clear()
        self._model.zero_grad(set_to_none=True)
        self._model.requires_grad_(False).eval()
        self._restored = True


def _warm_start(network: model.EndToEndSkinnyFusion, key_id: str) -> None:
    """Copy the Stage B1 peeler and Stage B2 classifier into a fresh fused network."""
    peeler = load_peeler(key_id)
    network.peeler.load_state_dict(peeler.state_dict(), strict=True)
    network.classifier.load_state_dict(load_classifier_state(key_id), strict=True)


def make_engine(device_: torch.device, slot: str, arm: dict[str, object], *,
                train_rows: int | None = None) -> FusionEngine:
    """Build one fused fit: fresh for cold start, warm-started from Stage B1/B2 for fine-tune."""
    if type(slot) is not str or slot not in config.SLOTS:
        raise ValueError('invalid fusion slot')
    name = arm_of(slot)
    key_id = slot.split('-', 1)[0]
    if torch.get_default_dtype() != torch.float32:
        raise ValueError('configure FP32 runtime before building the fused network')
    fit_steps = config.steps_per_fit(train_rows)
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    network = model.build(config.INIT_SEED)
    prior = 0
    if name == 'e2e-ft-from-b1b2':
        prior = config.CLASSIFIER_PRIOR_STEPS
        _warm_start(network, key_id)
    engine = _FusionEngine(network, device_, identity=identity, arm=name, fit_steps=fit_steps,
                           prior_classifier_steps=prior, checkpoint_bytes=config.CHECKPOINT_BYTES)
    arm.update(parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
               peeler_parameters=config.PEELER_PARAMETERS,
               classifier_parameters=config.CLASSIFIER_PARAMETERS,
               checkpoint_identity=identity, input_bits=config.INPUT_BITS, arm=name,
               warm_start=prior > 0)
    return cast(FusionEngine, engine)
