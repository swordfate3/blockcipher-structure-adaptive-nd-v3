"""Batched read-only model scoring and stable BCE, no sampling or training imports."""
from __future__ import annotations

from hashlib import sha256
from typing import Any

import numpy as np

from .batch import Batch
from .config import Task


def tensor_digest(x: Any, y: Any) -> str:
    digest = sha256()
    for tensor in (x, y):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def bce(labels: Any, logits: Any) -> float:
    y, z = np.asarray(labels, dtype=np.float64), np.asarray(logits, dtype=np.float64)
    if y.shape != z.shape or not np.isfinite(z).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('SCORE_INVALID')
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def mse(labels: Any, logits: Any) -> float:
    y, z = np.asarray(labels, dtype=np.float64), np.asarray(logits, dtype=np.float64)
    if y.shape != z.shape or not np.isfinite(z).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('SCORE_INVALID')
    # Probability error is sigmoid(-margin); square without overflow at large logits.
    margin = np.where(y == 1, z, -z)
    return float(np.mean(np.square(np.exp(-np.logaddexp(0., margin)))))


def _logit_rows(logits: Any, labels: Any) -> tuple[Any, Any, Any]:
    try:
        z, y = np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.float64)
        if (z.ndim != 2 or z.shape[1] != 1 or len(z) == 0 or y.shape != z.shape
                or not np.isfinite(z).all() or not np.isin(y, [0., 1.]).all()):
            raise ValueError
        losses = np.maximum(z, 0.) - z*y + np.log1p(np.exp(-np.abs(z)))
        if not np.isfinite(losses).all():
            raise ValueError
        return z, y, losses
    except (ValueError, TypeError, OverflowError):
        raise ValueError('ARX_SCORE_INVALID') from None


def score_logits(logits: Any, labels: Any) -> dict[str, Any]:
    """FP64 raw-logit metrics; absent class rates are unknown, never zero."""
    z, y, losses = _logit_rows(logits, labels)
    correct = (z >= 0.) == (y == 1.)
    n, hits = len(z), int(np.count_nonzero(correct))
    p, zz = hits/n, 1.959963984540054**2
    center = (p + zz/(2*n))/(1 + zz/n)
    half = 1.959963984540054 * np.sqrt(p*(1-p)/n + zz/(4*n*n))/(1 + zz/n)
    positive, negative = y == 1., y == 0.
    return dict(groups=n, bce=float(np.mean(losses, dtype=np.float64)), accuracy=p,
        tpr=float(np.mean(correct[positive])) if positive.any() else None,
        tnr=float(np.mean(correct[negative])) if negative.any() else None,
        wilson95=[float(center-half), float(center+half)])


def paired_scores(generic: Any, wired: Any, labels: Any) -> dict[str, Any]:
    """Conditional paired evidence, not a seed variance estimate or BCE bound."""
    g, y, gl = _logit_rows(generic, labels)
    w, _, wl = _logit_rows(wired, labels)
    gc, wc = (g >= 0.) == (y == 1.), (w >= 0.) == (y == 1.)
    delta = (gl-wl).reshape(-1)
    # Welford avoids catastrophic cancellation in sumsq - sum**2/n.
    mean = m2 = 0.
    for n, value in enumerate(delta, 1):
        diff = float(value)-mean
        mean += diff/n
        m2 += diff*(float(value)-mean)
    n = len(delta)
    result = dict(n=n, sum=float(np.sum(delta, dtype=np.float64)),
        sumsq=float(np.sum(delta*delta, dtype=np.float64)), m2=max(0., m2), mean=mean,
        paired_mean_se=float(np.sqrt(max(0., m2)/(n*(n-1)))) if n >= 2 else None)
    if not all(np.isfinite(v) for v in result.values() if v is not None):
        raise ValueError('ARX_SCORE_INVALID')
    gs, ws = score_logits(g, y), score_logits(w, y)
    return dict(generic=gs, wired=ws, accuracy_gain=ws['accuracy']-gs['accuracy'],
        correctness=dict(both=int(np.count_nonzero(gc & wc)),
            generic_only=int(np.count_nonzero(gc & ~wc)),
            wired_only=int(np.count_nonzero(~gc & wc)), neither=int(np.count_nonzero(~gc & ~wc))),
        bce_difference=result)


def score_panel(batch: Batch, runtime: Any, slots: tuple[str, ...],
                chunk: int, resources: Any) -> dict[str, Any]:
    values: dict[str, list[Any]] = {s: [] for s in slots}
    for start in range(0, batch.groups, chunk):
        resources.check()
        section = batch.slice(start, min(start + chunk, batch.groups))
        x, y = runtime.prepare(section)
        digest = tensor_digest(x, y)
        for slot in slots:
            values[slot].append(predict(runtime, slot, batch.task, x, y, resources))
            if tensor_digest(x, y) != digest:
                raise ValueError('BATCH_MUTATED')
    return {s: np.concatenate(v) for s, v in values.items()}


def predict(runtime: Any, slot: str, task: Task, x: Any, y: Any, resources: Any) -> Any:
    groups = int(y.shape[0])
    resources.reserve('forward_rows', groups)
    value = np.asarray(runtime.predict(slot, task, x), dtype=np.float64)
    if value.shape != (groups, 1) or not np.isfinite(value).all():
        raise ValueError('SCORE_INVALID')
    resources.complete('forward_rows', groups)
    resources.check()
    return value
