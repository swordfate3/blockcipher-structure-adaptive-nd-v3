"""Training, paired initialization, shuffle alignment and pairwise statistics."""
from __future__ import annotations

import io
import math
import re
import time
from collections.abc import Callable, Mapping
from hashlib import sha256
from itertools import combinations
from typing import Any, cast

import numpy as np
import torch

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.data.single_pair import sample_pairs
from cipher_lab.execution import Meter, Stopped
from cipher_lab.representations.arx_input import encode_pairs
from cipher_lab.training.steps import BestSelection
from cipher_lab_plugins.innovation1.checkpoint import canonical, encode
from cipher_lab_plugins.innovation1.contracts import MAX_CHECKPOINT
from cipher_lab_plugins.innovation1.four_single.structure_cards import WORD_ROTATIONS
from cipher_lab_plugins.innovation1.scoring import paired_scores, score_logits
from cipher_lab_plugins.innovation1.single_train.weights import decode_state

from . import device_gate
from .config import (
    METHOD,
    MLP_METHOD,
    PROSPECTIVE_4X16_METHOD,
    PROSPECTIVE_4X16_MLP_METHOD,
    PROSPECTIVE_CHAM_ROT_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SKINNY_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SPECK_BCE_METHOD,
    PROSPECTIVE_DBITNET_FULL40_SPECK_METHOD,
    PROSPECTIVE_DBITNET_SKINNY_METHOD,
    PROSPECTIVE_DBITNET_SPECK_METHOD,
    PROSPECTIVE_GPD_SKINNY_METHOD,
    PROSPECTIVE_GPD_SKINNY_METHODS,
    PROSPECTIVE_GPD_SKINNY_MLP_METHOD,
    PROSPECTIVE_GPD_SPECK_METHOD,
    PROSPECTIVE_GPD_SPECK_MLP_METHOD,
    PROSPECTIVE_LEA128_METHOD,
    PROSPECTIVE_LEA128_MLP_METHOD,
    Config,
    RepMode,
    Task,
    is_dbitnet_full40_method,
    is_dbitnet_method,
    is_mlp_method,
    mode_token,
    model_slot,
    projection_flat_for_method,
)
from .model import (
    DBITNET_ADD_FILTERS,
    DBITNET_BASE_FILTERS,
    DBITNET_HEAD_DIMS,
    MLP_HIDDEN_DIM,
    MLP_STEM_DIM,
    MLP_TRUNK_BLOCKS,
    UnifiedRepDBitNet,
    UnifiedRepMLP,
    UnifiedRepModel,
    UnifiedRepResNet,
)
from .representations import (
    REPRESENTATION_SHAPES,
    column_scan_permutation,
    encode_representation,
    present_bit_permutation,
    representation_identity,
)

Record = dict[str, Any]
_Z95 = 1.959963984540054
_LN2 = math.log(2.0)
_INTER_ARM_COOLDOWN_SECONDS = 3.0
_PUBLIC_REASON = re.compile(r'^[A-Z][A-Z0-9_]{2,63}$', re.ASCII)
_EXPECTED_PARAMETER_COUNTS_BY_METHOD: dict[str, dict[RepMode, int]] = {
    METHOD: {
        'R0': 108_633,
        'R0+': 108_697,
        'R1': 108_697,
        'R2': 109_425,
        'R3': 109_489,
    },
    MLP_METHOD: {
        'R0': 100_641,
        'R0+': 106_785,
        'R1': 106_785,
        'R2': 106_785,
        'R3': 109_857,
    },
    PROSPECTIVE_4X16_METHOD: {
        'R0+': 108_697,
        'R2': 109_425,
        'R2_4x16': 110_881,
    },
    PROSPECTIVE_4X16_MLP_METHOD: {
        'R0+': 106_785,
        'R2': 106_785,
        'R2_4x16': 106_785,
    },
    PROSPECTIVE_LEA128_METHOD: {
        'R0+_128': 141_465,
        'R2_4x32': 143_649,
        'R2_rot4x32': 143_649,
    },
    PROSPECTIVE_LEA128_MLP_METHOD: {
        'R0+_128': 125_217,
        'R2_4x32': 125_217,
        'R2_rot4x32': 125_217,
    },
    PROSPECTIVE_GPD_SPECK_METHOD: {
        'R0+': 108_697,
        'R2': 109_425,
        'R3_speck_gpd': 109_425,
    },
    PROSPECTIVE_GPD_SPECK_MLP_METHOD: {
        'R0+': 106_785,
        'R2': 106_785,
        'R3_speck_gpd': 106_785,
    },
    PROSPECTIVE_GPD_SKINNY_METHOD: {
        'R0+': 108_697,
        'R2_4x16': 110_881,
        'R3_skinny_gpd': 110_881,
    },
    PROSPECTIVE_GPD_SKINNY_MLP_METHOD: {
        'R0+': 106_785,
        'R2_4x16': 106_785,
        'R3_skinny_gpd': 106_785,
    },
    PROSPECTIVE_CHAM_ROT_METHOD: {
        'R0+': 108_697,
        'R2_4x16': 110_881,
        'R2_rot4x16': 110_881,
    },
    PROSPECTIVE_DBITNET_SKINNY_METHOD: {
        'R0': 387_777,
        'R0+': 296_193,
        'R2_4x16': 168_417,
        'R3_skinny_gpd': 168_417,
    },
    PROSPECTIVE_DBITNET_SPECK_METHOD: {
        'R0': 387_777,
        'R0+': 296_193,
        'R2': 223_713,
        'R3_speck_gpd': 223_713,
    },
    PROSPECTIVE_DBITNET_FULL40_SKINNY_METHOD: {
        'R0': 387_777,
        'R3_skinny_gpd_flat128': 387_777,
    },
    PROSPECTIVE_DBITNET_FULL40_SPECK_METHOD: {
        'R0': 387_777,
    },
    PROSPECTIVE_DBITNET_FULL40_SPECK_BCE_METHOD: {
        'R0': 387_777,
        'R3_speck_gpd_flat128': 387_777,
    },
}


def expected_parameter_count(mode: RepMode, method: str = METHOD) -> int:
    return _EXPECTED_PARAMETER_COUNTS_BY_METHOD[method][mode]


def public_reason(error: Exception) -> str:
    if isinstance(error, Stopped):
        return error.reason if _PUBLIC_REASON.fullmatch(error.reason) else 'STOPPED_UNKNOWN'
    text = str(error)
    return text if _PUBLIC_REASON.fullmatch(text) else 'CROSS_REP_INTERNAL_ERROR'


def _settle_cuda_before_device_check(device: str) -> None:
    """Drain own CUDA stream and let NVML rolling utilization settle between arms."""
    if device.startswith('cuda'):
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        time.sleep(_INTER_ARM_COOLDOWN_SECONDS)


def protocol(cfg: Config) -> Record:
    full40 = is_dbitnet_full40_method(cfg.method)
    base: Record = dict(
        precision='FP32',
        tf32=False,
        optimizer='Adam' if full40 else 'AdamW',
        weight_decay=cfg.weight_decay,
        schedule='cyclic_10ep_bellini' if full40 else 'update cosine',
        start=cfg.lr,
        stop=1e-4 if full40 else cfg.lr * 0.1,
        gradient_clip_norm=None if full40 else 1.0,
        retry=0,
        selection='minimum full DEV BCE; earliest tie',
        shuffle='SeedSequence([shuffle_seed,domain,epoch])',
        shuffle_domain=cfg.domain,
        init=(
            'shared readout tail seed across modes; independent dilated blocks+proj_head per mode'
            if is_dbitnet_method(cfg.method)
            else (
                'shared trunk+readout seed across modes; independent stem per mode'
                if is_mlp_method(cfg.method)
                else 'shared trunk+readout seed across modes; independent stem+projection per mode'
            )
        ),
        test='once per arm on shared fresh TEST panel after all persisted reloads and freezes',
        skinny_backstep=(
            cfg.method in PROSPECTIVE_GPD_SKINNY_METHODS
            or cfg.method == PROSPECTIVE_DBITNET_FULL40_SKINNY_METHOD
        ),
    )
    if full40:
        base['loss'] = 'mse_sigmoid'
    return base


def _representation_args(mode: RepMode, task: Task) -> tuple[
    tuple[int, ...] | None, tuple[int, int, int] | None, int | None
]:
    if mode == 'R1':
        perm = present_bit_permutation() if task.cipher == 'PRESENT' else column_scan_permutation()
        return perm, None, None
    if mode == 'R3' and task.cipher in ('SIMON', 'SIMECK'):
        a, b, c = WORD_ROTATIONS[task.cipher]
        return None, (int(a), int(b), int(c)), None
    if mode in ('R3_skinny_gpd', 'R3_skinny_gpd_flat128'):
        if task.cipher != 'SKINNY':
            raise ValueError('R3_SKINNY_GPD_REQUIRES_SKINNY')
        return None, None, task.rounds
    return None, None, None


def _construct_model(channels_in: int, length: int, method: str = METHOD) -> UnifiedRepModel:
    """Construct UnifiedRepResNet, UnifiedRepMLP, or UnifiedRepDBitNet without mutating RNG."""
    with torch.random.fork_rng(devices=[]):
        with torch.device('cpu'):
            if is_dbitnet_method(method):
                return UnifiedRepDBitNet(channels_in=channels_in, length=length)
            if is_mlp_method(method):
                return UnifiedRepMLP(channels_in=channels_in, length=length)
            return UnifiedRepResNet(
                channels_in=channels_in,
                length=length,
                projection_flat=projection_flat_for_method(method),
            )


def _initialize_arm(
    mode: RepMode, task: Task, cfg: Config, arm_index: int
) -> tuple[UnifiedRepModel, Callable[[torch.Tensor], torch.Tensor], Record]:
    channels_in, length = REPRESENTATION_SHAPES[mode]
    perm, rotations, backstep_rounds = _representation_args(mode, task)
    rep_id = representation_identity(
        mode, permutation=perm, rotations=rotations, backstep_rounds=backstep_rounds
    )
    model = _construct_model(channels_in, length, cfg.method)
    model.initialize_paired(
        shared_seed=cfg.init_seed,
        adapter_seed=cfg.init_seed + 1000 + arm_index,
    )
    if model.parameter_count() != expected_parameter_count(mode, cfg.method):
        raise ValueError('CROSS_REP_PARAMETER_COUNT_MISMATCH')
    trunk_sha = model.trunk_readout_sha256()
    all_sha = model.all_parameters_sha256()

    def encode_fn(bits: torch.Tensor) -> torch.Tensor:
        return encode_representation(
            bits, mode, permutation=perm, rotations=rotations, backstep_rounds=backstep_rounds
        )

    if isinstance(model, UnifiedRepDBitNet):
        graph_body: Record = dict(
            architecture='unified-rep-dbitnet-v1',
            cipher=task.cipher,
            variant=task.variant,
            family=task.family,
            rounds=task.rounds,
            mode=mode,
            pair_count=1,
            input_shape=[channels_in, length],
            effective_input_shape=[model.effective_channels, model.effective_length],
            dilation_rates=list(model.dilation_rates),
            base_filters=DBITNET_BASE_FILTERS,
            add_filters=DBITNET_ADD_FILTERS,
            head_dims=list(DBITNET_HEAD_DIMS),
            norm='BatchNorm1d',
            parameter_count=model.parameter_count(),
            representation=rep_id,
            trunk_readout_init_sha256=trunk_sha,
            all_parameters_init_sha256=all_sha,
        )
    elif isinstance(model, UnifiedRepMLP):
        graph_body = dict(
            architecture='unified-rep-mlp-v1',
            cipher=task.cipher,
            variant=task.variant,
            family=task.family,
            rounds=task.rounds,
            mode=mode,
            pair_count=1,
            input_shape=[channels_in, length],
            input_dim=model.input_dim,
            stem_dim=MLP_STEM_DIM,
            trunk_width=MLP_HIDDEN_DIM,
            trunk_blocks=MLP_TRUNK_BLOCKS,
            norm='LayerNorm',
            parameter_count=model.parameter_count(),
            representation=rep_id,
            trunk_readout_init_sha256=trunk_sha,
            all_parameters_init_sha256=all_sha,
        )
    else:
        graph_body = dict(
            architecture='unified-rep-resnet-v1',
            cipher=task.cipher,
            variant=task.variant,
            family=task.family,
            rounds=task.rounds,
            mode=mode,
            pair_count=1,
            input_shape=[channels_in, length],
            projection_channels=model.channels_proj,
            projection_flat=model.projection_flat,
            trunk_channels=64,
            trunk_blocks=3,
            norm='GroupNorm(8)',
            parameter_count=model.parameter_count(),
            representation=rep_id,
            trunk_readout_init_sha256=trunk_sha,
            all_parameters_init_sha256=all_sha,
        )
    graph = dict(graph_body, sha256=sha256(canonical(graph_body).encode('ascii')).hexdigest())
    return model, encode_fn, graph


def _epoch_order(cfg: Config, domain: int, epoch: int, arm_index: int) -> Any:
    del arm_index
    seed = np.random.SeedSequence([cfg.shuffle_seed, domain, epoch])
    return np.random.default_rng(seed).permutation(np.arange(cfg.train))


def _order_plan(cfg: Config, domain: int, check: Callable[[], None]) -> list[str]:
    plan: list[str] = []
    for epoch in range(1, cfg.epochs + 1):
        check()
        order = _epoch_order(cfg, domain, epoch, 0)
        plan.append(sha256(order).hexdigest())
        del order
    return plan


def _make_optimizer(model: UnifiedRepModel, cfg: Config) -> Any:
    if is_dbitnet_full40_method(cfg.method):
        return torch.optim.Adam(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )


def _train_batch(
    model: UnifiedRepModel,
    optimizer: Any,
    x: torch.Tensor,
    y: torch.Tensor,
    meter: Meter,
    *,
    lr: float,
    use_mse: bool = False,
    clip_grad: bool = True,
) -> float:
    for group in optimizer.param_groups:
        group['lr'] = lr
    model.train()
    meter.reserve('optimizer_updates', 1)
    meter.reserve('forward_rows', int(y.shape[0]))
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    if use_mse:
        loss = torch.nn.functional.mse_loss(torch.sigmoid(logits), y)
        with torch.no_grad():
            bce_val = torch.nn.functional.binary_cross_entropy_with_logits(logits.detach(), y)
    else:
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        bce_val = loss.detach()
    if not bool(torch.isfinite(loss).all()) or not bool(torch.isfinite(bce_val).all()):
        raise ValueError('NONFINITE_LOSS')
    cast(Any, loss).backward()
    if clip_grad:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if x.device.type == 'cuda':
        torch.cuda.synchronize(x.device)
    meter.complete('forward_rows', int(y.shape[0]))
    meter.complete('optimizer_updates', 1)
    meter.check()
    return float(bce_val.cpu().item())


def _predict_panel(
    model: UnifiedRepModel,
    bits: Any,
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    meter: Meter,
    eval_batch: int,
) -> Any:
    device = next(model.parameters()).device
    model.eval()
    outputs: list[Any] = []
    with torch.no_grad():
        for start in range(0, len(bits), eval_batch):
            section = bits[start : start + eval_batch]
            meter.reserve('forward_rows', len(section))
            batch_bits = torch.tensor(section, dtype=torch.float32, device=device)
            logits = model(encode_fn(batch_bits))
            if logits.shape != (len(section), 1) or not bool(torch.isfinite(logits).all()):
                raise ValueError('INVALID_LOGITS')
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            meter.complete('forward_rows', len(section))
            outputs.append(logits.detach().cpu().numpy().astype(np.float64))
            meter.check()
    return np.concatenate(outputs)


def paired_summary(baseline_logits: Any, treatment_logits: Any, labels: Any) -> Record:
    """Compute paired accuracy difference (pp), BCE difference, 95% CIs and McNemar chi2."""
    pair = paired_scores(baseline_logits, treatment_logits, labels)
    corr = pair['correctness']
    n10 = int(corr['wired_only'])
    n01 = int(corr['generic_only'])
    n = int(pair['bce_difference']['n'])
    acc_diff = (n10 - n01) / n
    # Match arx_pairs/feistel_pair.py sample-variance correction denominator n*(n-1).
    var_acc = max(0.0, (n10 + n01 - ((n10 - n01) ** 2) / n) / (n * (n - 1))) if n >= 2 else 0.0
    acc_se = math.sqrt(var_acc)
    acc_pp = 100.0 * acc_diff
    acc_half = 100.0 * _Z95 * acc_se

    # paired_scores reports bce_difference = baseline - treatment; negate for treatment - baseline.
    bce_info = pair['bce_difference']
    bce_diff = -float(bce_info['mean'])
    bce_se = bce_info['paired_mean_se']
    bce_half = _Z95 * float(bce_se) if bce_se is not None else 0.0

    discordant = n10 + n01
    mcnemar_cc = (
        ((max(0.0, abs(n10 - n01) - 1.0)) ** 2) / discordant if discordant > 0 else 0.0
    )
    return dict(
        n=n,
        accuracy_pp=acc_pp,
        accuracy_pp_ci95=[acc_pp - acc_half, acc_pp + acc_half],
        bce=bce_diff,
        bce_ci95=[bce_diff - bce_half, bce_diff + bce_half],
        bce_sum=-float(bce_info['sum']),
        bce_m2=float(bce_info['m2']),
        bce_paired_mean_se=None if bce_se is None else float(bce_se),
        mcnemar_chi2_cc=float(mcnemar_cc),
        correctness=dict(
            both=int(corr['both']),
            baseline_only=n01,
            treatment_only=n10,
            neither=int(corr['neither']),
        ),
    )


def expected_counts(cfg: Config) -> dict[str, int]:
    arms = len(cfg.modes)
    return dict(
        real_blocks=2 * (cfg.train + cfg.dev + cfg.test),
        null_words=0,
        optimizer_updates=arms * cfg.epochs * (cfg.train // cfg.batch),
        forward_rows=arms * (cfg.epochs * (cfg.train + cfg.dev) + cfg.test),
    )


def verify_final_counts(cfg: Config, counts: Mapping[str, Any]) -> None:
    expected = expected_counts(cfg)
    for prefix in ('attempted_', 'completed_'):
        for key, target in expected.items():
            value = counts.get(prefix + key)
            if type(value) is not int or value != target:
                raise ValueError('CROSS_REP_COUNT_MISMATCH')


def _pack_correctness(logits_by_mode: Mapping[RepMode, Any], labels: Any) -> bytes:
    y = np.asarray(labels, dtype=np.uint8).reshape(-1) == 1
    packed: dict[str, Any] = {'n': np.array([len(y)], dtype=np.int64)}
    for mode, logits in logits_by_mode.items():
        correct = (np.asarray(logits, dtype=np.float64).reshape(-1) >= 0.0) == y
        packed[f'correct_{mode_token(mode)}'] = np.packbits(correct.astype(np.uint8))
    stream = io.BytesIO()
    np.savez_compressed(stream, **packed)
    return stream.getvalue()


def _detect_ln2_lock(curves: list[Record]) -> bool:
    streak = 0
    for row in curves:
        if abs(float(row['train_bce']) - _LN2) <= 1e-4:
            streak += 1
            if streak >= 2:
                return True
        else:
            streak = 0
    return False


def _checkpoint_meta(
    *,
    run_id: str,
    cfg: Config,
    recipe_sha256: str,
    train_sha256: str,
    dev_sha256: str,
    backend: str,
    slot: str,
    mode: RepMode,
    epoch: int,
    dev_bce: float,
    graph_sha256: str,
    source_sha256: str,
) -> dict[str, Any]:
    return dict(
        schema=2,
        run_id=run_id,
        method=cfg.method,
        backend=backend,
        recipe_sha256=recipe_sha256,
        train_panel_sha256=train_sha256,
        dev_panel_sha256=dev_sha256,
        slot=slot,
        mode=mode,
        cipher=cfg.cipher,
        rounds=cfg.rounds,
        epoch=epoch,
        dev_bce=float(dev_bce),
        graph_sha256=graph_sha256,
        source_sha256=source_sha256,
    )


def _save_state_bytes(model: UnifiedRepModel, metadata: dict[str, Any]) -> bytes:
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    return encode(metadata, state)


def _load_state_bytes(
    model: UnifiedRepModel, raw: bytes, metadata: dict[str, Any], device: str
) -> None:
    template = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    state = decode_state(raw, lambda: metadata, template, ())
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)


def _try_finalize_terminal(
    store: RunStore,
    *,
    status: str,
    reason: str,
    recipe: Record,
    summary: Record,
    counts: Record,
) -> None:
    summary['status'] = status
    summary['reason'] = reason
    try:
        store.finalize(
            dict(status=status, recipe=recipe, summary=summary, counts=counts)
        )
    except (ArtifactError, OSError):
        # Store already sealed by a prior storage error; preserve the original seal.
        pass


def finalize_failure(
    store: RunStore,
    config: Config,
    meter: Meter,
    *,
    status: str,
    reason: str,
    run_id: str,
    backend: str,
) -> None:
    recipe = config.to_dict()
    source_sha = sha256(canonical(store.source_snapshot()).encode('ascii')).hexdigest()
    recipe_sha = sha256(canonical(recipe).encode('ascii')).hexdigest()
    summary: Record = dict(
        status=status,
        reason=reason,
        run_id=run_id,
        backend=backend,
        method=config.method,
        recipe_sha256=recipe_sha,
        source_sha256=source_sha,
    )
    _try_finalize_terminal(
        store,
        status=status,
        reason=reason,
        recipe=recipe,
        summary=summary,
        counts=meter.snapshot(),
    )


def run(
    config: Config,
    store: RunStore,
    meter: Meter,
    *,
    device: str,
    oracles: Mapping[str, Callable[..., Any]],
    private_bytes: Callable[[int], bytes],
    admission: dict[str, object],
    run_id: str = 'cross-rep-run',
    backend: str = 'ciphers',
) -> Record:
    task = config.task
    recipe = config.to_dict()
    source = store.source_snapshot()
    frozen_recipe = canonical(recipe)
    recipe_sha = sha256(frozen_recipe.encode('ascii')).hexdigest()
    source_sha = sha256(canonical(source).encode('ascii')).hexdigest()
    summary: Record = dict(
        status='RUNNING',
        reason='',
        run_id=run_id,
        backend=backend,
        method=config.method,
        recipe_sha256=recipe_sha,
        task=dict(
            cipher=task.cipher,
            variant=task.variant,
            family=task.family,
            rounds=task.rounds,
            difference=list(task.difference),
            word_bits=task.word_bits,
        ),
        admission={},
        matched_policy=protocol(config),
        source_sha256=source_sha,
        panels={},
        device_checks=[],
        order_plan_sha256=[],
        models={},
        fits=[],
        frozen_before_test=[],
        test={},
        crash_progress='Hard crash: unflushed in-memory batch progress is UNKNOWN, never zero.',
    )

    def guard() -> None:
        meter.check()
        try:
            current = store.current_source_identity()
        except ArtifactError:
            raise ValueError('IDENTITY_CHANGED') from None
        if current != source or canonical(config.to_dict()) != frozen_recipe:
            raise ValueError('IDENTITY_CHANGED')
        meter.check()

    def make_panel(split_index: int) -> tuple[Any, Any, str]:
        split = ('train', 'dev', 'test')[split_index]
        rows = int(getattr(config, split))
        rng = np.random.default_rng(
            np.random.SeedSequence([config.sample_seed, config.domain, split_index])
        )
        ciphertext, labels = sample_pairs(
            rows,
            task.difference,
            task.word_bits,
            task.rounds,
            oracle=oracles[task.cipher],
            private_bytes=private_bytes,
            rng=rng,
            meter=meter,
        )
        stream = io.BytesIO()
        np.savez(
            stream,
            ciphertext=ciphertext,
            labels=labels,
            method=config.method,
            cipher=task.cipher,
            rounds=task.rounds,
            split=split,
        )
        raw = stream.getvalue()
        digest = sha256(raw).hexdigest()
        store.write_dataset(f'{task.cipher}-{split}', raw)
        del raw
        block_bits = len(task.difference) * task.word_bits
        bits = encode_pairs(ciphertext, words=len(task.difference), word_bits=task.word_bits)
        bits = np.ascontiguousarray(
            bits[:, :, : len(task.difference), : task.word_bits]
        ).reshape(len(bits), 1, 2, block_bits)
        bits.flags.writeable = False
        labels.flags.writeable = False
        summary['panels'][split] = digest
        return bits, labels, digest

    try:
        if task.cipher not in oracles:
            raise ValueError('MISSING_CROSS_REP_ORACLE')
        if torch.get_default_dtype() != torch.float32:
            raise ValueError('DEFAULT_DTYPE_NOT_FP32')
        device_gate.validate_record(admission)
        summary['admission'] = admission
        guard()
        order_plan = _order_plan(config, config.domain, guard)
        summary['order_plan_sha256'] = order_plan
        train_bits, train_labels, train_sha = make_panel(0)
        dev_bits, dev_labels, dev_sha = make_panel(1)

        updates_per_epoch = config.train // config.batch
        total_updates = config.epochs * updates_per_epoch
        full40 = is_dbitnet_full40_method(config.method)
        if full40:
            # Exact Bellini ToSC 2023 / Gohr CRYPTO 2019 cyclic_lr(10, high=2e-3, low=1e-4)
            low_lr = min(1e-4, config.lr * 0.1)
            cycle = 10
            rates = [
                low_lr + ((cycle - 1 - ((u // updates_per_epoch) % cycle)) / (cycle - 1))
                * (config.lr - low_lr)
                for u in range(total_updates)
            ]
        else:
            rates = [
                config.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / max(1, total_updates - 1))))
                for u in range(total_updates)
            ]

        expected_trunk_sha: str | None = None
        reloaded: list[
            tuple[RepMode, UnifiedRepModel, Callable[[torch.Tensor], torch.Tensor]]
        ] = []

        for arm_index, mode in enumerate(config.modes):
            guard()
            if arm_index > 0:
                _settle_cuda_before_device_check(device)
            dev_check = device_gate.check_device()
            device_gate.validate_record(dev_check)
            summary['device_checks'].append(dev_check)

            model, encode_fn, graph = _initialize_arm(mode, task, config, arm_index)
            trunk_sha = model.trunk_readout_sha256()
            if trunk_sha != str(graph['trunk_readout_init_sha256']):
                raise ValueError('TRUNK_READOUT_INIT_MISMATCH')
            if expected_trunk_sha is None:
                expected_trunk_sha = trunk_sha
            elif trunk_sha != expected_trunk_sha:
                raise ValueError('TRUNK_READOUT_INIT_MISMATCH')

            slot = model_slot(task.cipher, mode)
            summary['models'][slot] = graph
            model.to(device)
            optimizer = _make_optimizer(model, config)

            selector = BestSelection()
            curves: list[Record] = []
            best_sha = ''
            best_meta: dict[str, Any] = {}
            best_ref = f'model/{slot}.pt'
            step_index = 0

            for epoch in range(1, config.epochs + 1):
                guard()
                order = _epoch_order(config, config.domain, epoch, arm_index)
                order_sha = sha256(order).hexdigest()
                if order_sha != order_plan[epoch - 1]:
                    raise ValueError('SHUFFLE_ORDER_DRIFT')

                losses: list[float] = []
                for start in range(0, config.train, config.batch):
                    idx = order[start : start + config.batch]
                    batch_bits = torch.tensor(train_bits[idx], dtype=torch.float32, device=device)
                    batch_y = torch.tensor(train_labels[idx], dtype=torch.float32, device=device)
                    batch_x = encode_fn(batch_bits)
                    if full40:
                        loss_val = _train_batch(
                            model,
                            optimizer,
                            batch_x,
                            batch_y,
                            meter,
                            lr=rates[step_index],
                            use_mse=True,
                            clip_grad=False,
                        )
                    else:
                        loss_val = _train_batch(
                            model,
                            optimizer,
                            batch_x,
                            batch_y,
                            meter,
                            lr=rates[step_index],
                        )
                    losses.append(loss_val)
                    step_index += 1

                dev_logits = _predict_panel(model, dev_bits, encode_fn, meter, config.eval_batch)
                dev_metrics = score_logits(dev_logits, dev_labels)
                curves.append(
                    dict(
                        epoch=epoch,
                        order_sha256=order_sha,
                        train_bce=float(np.mean(losses, dtype=np.float64)),
                        dev_bce=dev_metrics['bce'],
                        dev_accuracy=dev_metrics['accuracy'],
                    )
                )
                if selector.consider(epoch, float(dev_metrics['bce'])):
                    best_meta = _checkpoint_meta(
                        run_id=run_id,
                        cfg=config,
                        recipe_sha256=recipe_sha,
                        train_sha256=train_sha,
                        dev_sha256=dev_sha,
                        backend=backend,
                        slot=slot,
                        mode=mode,
                        epoch=epoch,
                        dev_bce=float(dev_metrics['bce']),
                        graph_sha256=str(graph['sha256']),
                        source_sha256=source_sha,
                    )
                    raw_state = _save_state_bytes(model, best_meta)
                    best_ref = store.write_model(slot, raw_state, replace=True)
                    best_sha = sha256(raw_state).hexdigest()

            if selector.epoch is None or not best_sha or not best_meta:
                raise ValueError('NO_CHECKPOINT_SELECTED')
            persisted = store.read_model(best_ref, best_sha, MAX_CHECKPOINT)
            channels_in, length = REPRESENTATION_SHAPES[mode]
            frozen_model = _construct_model(channels_in, length, config.method)
            _load_state_bytes(frozen_model, persisted, best_meta, device)
            reloaded.append((mode, frozen_model, encode_fn))
            summary['frozen_before_test'].append(slot)
            summary['fits'].append(
                dict(
                    id=slot,
                    mode=mode,
                    ref=best_ref,
                    sha256=best_sha,
                    graph_sha256=graph['sha256'],
                    trunk_readout_sha256=trunk_sha,
                    device_check=dev_check,
                    best_epoch=selector.epoch,
                    best_dev_bce=selector.dev_bce,
                    persisted_reload=dict(ref=best_ref, sha256=best_sha, epoch=selector.epoch),
                    loss_locked_ln2=_detect_ln2_lock(curves),
                    panels=dict(train=train_sha, dev=dev_sha),
                    curves=curves,
                )
            )
            store.write_snapshot(dict(recipe=recipe, summary=summary, counts=meter.snapshot()))

        if summary['frozen_before_test'] != [
            model_slot(task.cipher, m) for m in config.modes
        ]:
            raise ValueError('INCOMPLETE_FROZEN_MODELS')

        test_bits, test_labels, test_sha = make_panel(2)
        for fit in summary['fits']:
            fit['panels']['test'] = test_sha

        test_logits: dict[RepMode, Any] = {}
        mode_scores: dict[str, Record] = {}
        for mode, frozen_model, encode_fn in reloaded:
            guard()
            logits = _predict_panel(frozen_model, test_bits, encode_fn, meter, config.eval_batch)
            test_logits[mode] = logits
            mode_scores[mode] = score_logits(logits, test_labels)

        pairwise: dict[str, Record] = {}
        for base_mode, treat_mode in combinations(config.modes, 2):
            pairwise[f'{treat_mode}_minus_{base_mode}'] = paired_summary(
                test_logits[base_mode], test_logits[treat_mode], test_labels
            )

        correctness_bytes = _pack_correctness(test_logits, test_labels)
        correctness_ref = store.write_dataset(f'{task.cipher}-test-correctness', correctness_bytes)
        correctness_sha = sha256(correctness_bytes).hexdigest()
        no_signal = all(
            abs(float(mode_scores[m]['accuracy']) - 0.5) <= 0.003
            and float(mode_scores[m]['bce']) >= 0.6930
            for m in config.modes
        )
        summary['test'][task.cipher] = dict(
            modes=mode_scores,
            pairwise=pairwise,
            correctness_ref=correctness_ref,
            correctness_sha256=correctness_sha,
            no_signal_flag=no_signal,
        )

        # Final identity, resource budget and exact accounting gate before SUCCEEDED commit.
        guard()
        final_counts = meter.snapshot()
        verify_final_counts(config, final_counts)
        summary['status'] = 'SUCCEEDED'
        store.finalize(
            dict(status='SUCCEEDED', recipe=recipe, summary=summary, counts=final_counts)
        )
        return summary
    except Stopped as error:
        _try_finalize_terminal(
            store,
            status='STOPPED',
            reason=public_reason(error),
            recipe=recipe,
            summary=summary,
            counts=meter.snapshot(),
        )
        raise
    except Exception as error:
        _try_finalize_terminal(
            store,
            status='FAILED',
            reason=public_reason(error),
            recipe=recipe,
            summary=summary,
            counts=meter.snapshot(),
        )
        raise
