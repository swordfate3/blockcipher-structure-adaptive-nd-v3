"""Thin selected-fit assembly. Batch paths touch only compact panels, models and Meter."""
from __future__ import annotations

import io
import math
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from cipher_lab_plugins.innovation1.checkpoint import canonical, encode
from cipher_lab_plugins.innovation1.contracts import MAX_CHECKPOINT
from cipher_lab_plugins.innovation1.scoring import paired_scores, score_logits
from cipher_lab_plugins.innovation1.single_train.weights import decode_state

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.data.single_pair import sample_pairs
from cipher_lab.execution import Meter, Stopped
from cipher_lab.models import SharedM
from cipher_lab.models.arx import ArxNet
from cipher_lab.models.dedicated.speck_resnet import WordResNet
from cipher_lab.models.public_relations_resnet import FIXED_RELATION_BUFFERS, RelationResNet
from cipher_lab.models.public_relations_resnet_v2 import (
    FIXED_RELATION_BUFFERS as TYPED_FIXED_RELATION_BUFFERS,
)
from cipher_lab.models.public_relations_resnet_v2 import RelationResNetV2
from cipher_lab.representations import public_relations_v2
from cipher_lab.representations.arx import build_wiring, wiring_identity
from cipher_lab.representations.arx_input import encode_pairs
from cipher_lab.representations.card_m import card_layout
from cipher_lab.representations.input import public_backstep
from cipher_lab.representations.public_relations import compile_relations, speck_program
from cipher_lab.training.steps import (
    BestSelection,
    initialized_network,
    make_optimizer,
    train_step,
)
from cipher_lab.training_config import SharedMSpec

from .config import (
    BACKSTEP_RESNET_METHOD,
    CARD_METHOD,
    CHAM_RESNET_METHOD,
    FEISTEL_RESNET_METHOD,
    FEISTEL_TRIPLE_METHOD,
    GIFT_METHOD,
    LED_METHOD,
    LOCAL_FIT_CPU_SECONDS,
    LOCAL_FIT_WALL_SECONDS,
    LOCAL_STRUCTURAL_METHOD,
    MODES,
    PUBLIC_RELATIONS_METHOD,
    RESNET_METHOD,
    SIMON_CAPACITY_MODES,
    SPECK_CAPACITY_MODES,
    SPECK_CURRICULUM_METHOD,
    SPECK_RESNET_METHOD,
    SPN_RESNET_METHOD,
    TASKS,
    TYPED_RELATIONS_METHOD,
    Config,
    Task,
)

if TYPE_CHECKING:
    from .curriculum_panels import CurriculumPanels
    from .saved import SavedPanels
    from .saved_spn import SpnSavedPanels

SPEC = SharedMSpec(96, 96, 8, (3, 5, 7, 9, 11), 64, 16)

SLOTS = tuple(f'{task.cipher}-{mode}-best' for task in TASKS for mode in MODES)
ENCODING = 'uint8-pair-big-endian-MSB0-2x4x32-v1'


def run(config: Config, store: RunStore, meter: Meter, *, device: str,
        oracles: Mapping[str, Callable[..., Any]] | None = None,
        private_bytes: Callable[[int], bytes] | None = None,
        admission: dict[str, object] | None = None,
        saved_panels: SavedPanels | SpnSavedPanels | CurriculumPanels | None = None
        ) -> dict[str, Any]:
    tasks = config.tasks
    gift = config.method == GIFT_METHOD
    paired = gift or config.method == LED_METHOD
    if gift:
        from .gift_pair import initial_parameters
    if paired:
        from . import led_device, led_pair
    card = config.method == CARD_METHOD
    backstep = config.method == BACKSTEP_RESNET_METHOD
    curriculum = config.method == SPECK_CURRICULUM_METHOD
    v1_relations = config.method == PUBLIC_RELATIONS_METHOD
    typed = config.method == TYPED_RELATIONS_METHOD
    local = config.method == LOCAL_STRUCTURAL_METHOD
    capacity_mode = config.capacity_mode
    word_capacity = capacity_mode == 'capacity'
    speck_capacity = capacity_mode in SPECK_CAPACITY_MODES
    capacity = capacity_mode is not None
    if local:
        from .local_structural import fixed_names as structural_fixed_names
        from .local_structural import initialize_arm, public_layout
    relations = v1_relations or typed
    speck = (v1_relations or config.method in (SPECK_RESNET_METHOD, SPECK_CURRICULUM_METHOD)
             or (typed and config.ciphers == ('SPECK',)))
    spn = (config.method in (SPN_RESNET_METHOD, BACKSTEP_RESNET_METHOD)
           or (typed and config.ciphers in (('PRESENT',), ('SKINNY',))))
    triple = config.method == FEISTEL_TRIPLE_METHOD
    if triple:
        from . import feistel_pair, led_device
    feistel = triple or config.method == FEISTEL_RESNET_METHOD
    cham = config.method == CHAM_RESNET_METHOD
    resnet = (paired or spn or feistel or cham or speck or local or capacity
              or config.method == RESNET_METHOD)
    recipe, source = config.to_dict(), store.source_snapshot()
    frozen = canonical(recipe)
    summary: dict[str, Any] = dict(method=config.method, fits=[], test={}, wiring={}, reason='',
        crash_progress='Hard crash: unflushed in-memory batch progress is UNKNOWN, never zero.')
    if card or resnet:
        summary['models'] = {}
    if paired:
        summary.update(panels={}, device_checks=[], matched_policy=led_pair.protocol(config),
                       source_sha256=sha256(canonical(source).encode()).hexdigest())
    if resnet and saved_panels is not None:
        summary['reuse'] = saved_panels.reuse
    if triple:
        summary.update(admission=admission, device_checks=[], panels={},
                       matched_policy=feistel_pair.protocol(config))
    if relations:
        summary['matched_policy'] = dict(modes=list(config.modes), fits_per_mode=1,
            start='scratch, same constructor seed, backbone first',
            init_seed=config.init_seed, sample_seed_identity=config.sample_seed,
            shuffle_seed=config.shuffle_seed, order='shared full-pool shuffle per epoch',
            epochs=config.epochs, batch=config.batch, eval_batch=config.eval_batch,
            precision='FP32', tf32=False, optimizer=dict(name='Adam', betas=[.9, .999],
                eps=1e-8, weight_decay=0., gradient_clip_norm=1.),
            schedule=dict(name='update cosine', start=config.lr, stop=config.lr * .1),
            selection='minimum full DEV BCE; earliest tie',
            test='one pass per arm after all strict reloads and freezes',
            new_cipher_blocks=0, new_null_words=0)
    if local:
        summary['matched_policy'] = dict(modes=list(config.modes), fits_per_mode=1,
            start='scratch, shared constructor seed, B/C same learned initialization',
            init_seed=config.init_seed, sample_seed_identity=config.sample_seed,
            shuffle_seed=config.shuffle_seed, order='shared full-pool shuffle per epoch',
            epochs=config.epochs, batch=config.batch, eval_batch=config.eval_batch,
            precision='FP32', tf32=False, optimizer=dict(name='Adam', betas=[.9, .999],
                eps=1e-8, weight_decay=0., amsgrad=False, gradient_clip_norm=1.),
            schedule=dict(name='update cosine', start=config.lr, stop=config.lr * .1),
            selection='minimum full DEV BCE; earliest tie',
            fit_active_limits=dict(wall_seconds=LOCAL_FIT_WALL_SECONDS,
                                   cpu_seconds=LOCAL_FIT_CPU_SECONDS),
            test='one pass per arm after all strict reloads and freezes',
            new_cipher_blocks=0, new_null_words=0, retry=0)
    models: list[Any] = []
    forwards: list[Callable[..., Any]] = []
    optimizers: list[Any] = []  # Retain all selected original objects through TEST.
    fixed_states: list[dict[str, Any]] = []
    updates = config.epochs * (config.train // config.batch)
    rates = [config.lr * (.1 + .45 * (1 + math.cos(math.pi * u / (updates - 1))))
             for u in range(updates)]

    def guard() -> None:
        meter.check()
        try:
            current = store.current_source_identity()
        except ArtifactError:
            raise ValueError('IDENTITY_CHANGED') from None
        if current != source or canonical(config.to_dict()) != frozen:
            raise ValueError('IDENTITY_CHANGED')
        meter.check()

    def snapshot() -> None:
        store.write_snapshot(dict(recipe=recipe, summary=summary, counts=meter.snapshot()))

    def panel(task: Task, task_index: int, split_index: int) -> tuple[Any, Any, str]:
        split = ('train', 'dev', 'test')[split_index]
        if resnet and not paired and not (curriculum and task.rounds == 4):
            if saved_panels is None:
                raise ValueError('SAVED_PANELS_REQUIRED')
            if curriculum:
                raw, ciphertext, labels, digest = cast('CurriculumPanels', saved_panels).panel(
                    task.rounds, split)
            else:
                raw, ciphertext, labels, digest = cast('SavedPanels | SpnSavedPanels',
                                                       saved_panels).panel(split)
        else:
            if oracles is None or private_bytes is None or task.cipher not in oracles:
                raise ValueError('SAMPLING_INPUTS_REQUIRED')
            ciphertext, labels = sample_pairs(getattr(config, split), task.difference,
                task.word_bits, task.rounds, oracle=oracles[task.cipher],
                private_bytes=private_bytes,
                rng=np.random.default_rng(np.random.SeedSequence(
                    [config.sample_seed, task.rounds if curriculum else task_index,
                     split_index])), meter=meter)
            stream = io.BytesIO()
            np.savez(stream, ciphertext=ciphertext, labels=labels, method=config.method,
                     task=task.cipher, split=split, word_bits=task.word_bits, rounds=task.rounds)
            raw = stream.getvalue()
            digest = sha256(raw).hexdigest()  # Once at saved split boundary, never per batch.
        if triple:
            feistel_pair.bind_panel(summary, split, digest, len(labels))
            labels.flags.writeable = False
        dataset = f'{task.cipher}-r{task.rounds}' if curriculum else task.cipher
        store.write_dataset(f'{dataset}-{split}', raw)
        del raw
        bits = encode_pairs(ciphertext, words=len(task.difference), word_bits=task.word_bits)
        if card or resnet:
            bits = np.ascontiguousarray(bits[:, :, :len(task.difference), :task.word_bits]
                                        ).reshape(len(bits), 1, 2, -1)
        if paired:
            led_pair.bind_panel(config, summary, split, bits, labels, digest, meter.snapshot())
        if triple:
            bits.flags.writeable = False
        return bits, labels, digest

    def domain(task: Task) -> int:
        if paired:
            return 1  # Same domain as LED, separate sample seed.
        if speck or speck_capacity:
            return 0
        if cham:
            return TASKS.index(task)
        if feistel or capacity_mode in SIMON_CAPACITY_MODES:
            return ('SIMON', 'SIMECK').index(task.cipher)
        if local or capacity:
            return 1 if task.cipher == 'PRESENT' else 3
        if spn:
            return ('PRESENT', 'SKINNY').index(task.cipher)
        return ('LEA', 'LED').index(task.cipher) if card or resnet else TASKS.index(task)

    def tensor(array: Any) -> Any:
        return torch.tensor(array, dtype=torch.float32, device=device)

    def predict(model: Any, bits: Any, forward: Callable[..., Any]) -> Any:
        model.eval()
        values = []
        with torch.no_grad():
            for start in range(0, len(bits), config.eval_batch):
                section = bits[start:start + config.eval_batch]
                meter.reserve('forward_rows', len(section))
                logits = forward(tensor(section))
                if logits.shape != (len(section), 1) or not bool(torch.isfinite(logits).all()):
                    raise ValueError('INVALID_LOGITS')
                if device.startswith('cuda'):
                    torch.cuda.synchronize(device)
                meter.complete('forward_rows', len(section))
                values.append(logits.detach().cpu().numpy().astype(np.float64))
                meter.check()
        return np.concatenate(values)

    def check_fixed(model: Any, trusted: dict[str, Any]) -> None:
        state = dict(model.named_buffers())
        if any(name not in state or ((paired or local or capacity) and (
                   state[name].shape != value.shape or state[name].dtype != value.dtype))
               or not torch.equal(state[name].detach().cpu(), value)
               for name, value in trusted.items()):
            raise ValueError('FIXED_BUFFER_CHANGED')

    upstream_sha: str | None = None
    status = 'SUCCEEDED'
    try:
        if torch.get_default_dtype() != torch.float32:
            raise ValueError('DEFAULT_DTYPE_NOT_FP32')
        if paired:
            led_pair.validate_run(config, saved_panels)
        if triple:
            feistel_pair.validate_run(config, summary)
        if device != config.device:
            raise ValueError('DEVICE_MISMATCH')
        guard()
        snapshot()
        for task in tasks:
            if local:
                for mode in config.modes:
                    public_layout(mode, task)
            task_index = domain(task)
            # Stable public sampling/shuffle domains, independent of subset selection.
            if not capacity:
                train, labels, train_digest = panel(task, task_index, 0)
                dev, dev_labels, dev_digest = panel(task, task_index, 1)
            if triple:
                # Charge each CPU preparation and the later fit to the same active budget.
                budgets = {m: meter.cumulative_budget(wall_seconds=feistel_pair.FIT_SECONDS,
                    cpu_seconds=2 * feistel_pair.FIT_SECONDS) for m in config.modes}
                prepared = {}
                initial = {}
                for mode in config.modes:
                    with budgets[mode]:
                        arm = feistel_pair.initialize_arm(mode, task, config.init_seed)
                        prepared[mode] = arm
                        initial[mode] = feistel_pair.initial_parameters(arm[0])
                summary['initial_parameters_sha256'] = initial
                if (len(set(initial.values())) != 1
                        or len({id(a[0]) for a in prepared.values()}) != 3):
                    raise ValueError('FEISTEL_INITIAL_MISMATCH')
                summary['order_plan_sha256'] = feistel_pair.order_plan(
                    config, task_index, summary['matched_policy'], meter.check)
                guard()
                snapshot()
            for mode in config.modes:
                timing = None
                if triple:
                    timing = budgets[mode]
                elif paired:
                    timing = meter.cumulative_budget(wall_seconds=led_pair.FIT_SECONDS,
                                                     cpu_seconds=2 * led_pair.FIT_SECONDS)
                elif local:
                    timing = meter.cumulative_budget(wall_seconds=LOCAL_FIT_WALL_SECONDS,
                                                     cpu_seconds=LOCAL_FIT_CPU_SECONDS)
                elif capacity:
                    timing = meter.cumulative_budget(wall_seconds=config.wall_seconds,
                                                     cpu_seconds=config.cpu_seconds)
                with timing if timing is not None else nullcontext():
                    slot = (f'{task.cipher}-r{task.rounds}-{mode}-best' if curriculum else
                            f'{task.cipher}-{mode}-best')
                    model: Any
                    fixed_names: frozenset[str]
                    if triple:
                        guard()
                        summary['device_checks'].append(led_device.check_led_device())
                        snapshot()
                        meter.check()
                        model, bound_forward, graph = prepared[mode]
                        initial_sha = feistel_pair.initial_parameters(model)
                        if initial_sha != initial[mode]:
                            raise ValueError('FEISTEL_INITIAL_MISMATCH')
                        fixed_names = frozenset()
                        summary['models'][slot] = graph
                        meter.check()
                    elif local:
                        model, bound_forward, graph = initialize_arm(mode, task, config.init_seed)
                        fixed_names = structural_fixed_names(mode)
                        summary['models'][slot] = graph
                        meter.check()
                    elif paired or capacity:
                        if paired:
                            guard()
                            summary['device_checks'].append(led_device.check_led_device())
                            snapshot()
                            meter.check()
                        if word_capacity:
                            from .word_capacity import initialize_arm as initialize_word_capacity

                            model, bound_forward, graph = initialize_word_capacity(
                                mode, task, config.init_seed)
                        else:
                            from .raw_capacity import initialize_arm as initialize_capacity

                            model, bound_forward, graph = initialize_capacity(
                                mode, task, config.init_seed)
                        if gift:
                            initial_sha = initial_parameters(model, summary['fits'])
                        fixed_names = frozenset(graph['fixed_buffers'])
                        summary['models'][slot] = graph
                        meter.check()
                        # Check capacity before opening any saved binary panel for this fit.
                        if not paired:
                            train, labels, train_digest = panel(task, task_index, 0)
                            dev, dev_labels, dev_digest = panel(task, task_index, 1)
                    elif resnet:
                        relation_metadata = None
                        fixed_names = frozenset()
                        if relations and mode in ('relation', 'miswired'):
                            if typed:
                                program = {
                                    'SPECK': public_relations_v2.speck_program,
                                    'PRESENT': public_relations_v2.present_program,
                                    'SKINNY': public_relations_v2.skinny_program,
                                }[task.cipher]()
                                compiled_v2 = public_relations_v2.compile_relations(
                                    program, miswired=mode == 'miswired')
                                with torch.device('cpu'):
                                    model = initialized_network(
                                        lambda: RelationResNetV2(compiled_v2), config.init_seed)
                                fixed_names = TYPED_FIXED_RELATION_BUFFERS
                            else:
                                compiled = compile_relations(
                                    speck_program(), miswired=mode == 'miswired')
                                with torch.device('cpu'):
                                    model = initialized_network(lambda: RelationResNet(compiled),
                                                                config.init_seed)
                                fixed_names = FIXED_RELATION_BUFFERS
                            relation_metadata = model.metadata()
                        elif curriculum and models:
                            model = models[0]  # Same Parameter and all 24 BN buffer objects.
                        else:
                            with torch.device('cpu'):
                                model = initialized_network(lambda: WordResNet(
                                    block_words=2 if spn or feistel or cham or speck else 4),
                                                            config.init_seed)
                        graph = dict(architecture=('author-resnet-connected-speck-v1' if speck else
                                                   'author-resnet-connected-cham-v1' if cham else
                                                   'author-resnet-connected-feistel-v1' if feistel
                                                   else 'author-resnet-connected-spn-v1' if spn else
                                                   'author-resnet-connected-lea-v1'),
                            block_words=2 if spn or feistel or cham or speck else 4,
                            input_channels=4 if spn or feistel or cham or speck else 8,
                            word_bits=32, filters=32,
                            depth=3, kernel_size=3, stem_kernel_size=1,
                            batch_norm=dict(eps=.001, momentum=.01, affine=True,
                                            track_running_stats=True),
                            flatten='position-major/channel-minor', hidden=64,
                            parameter_count=sum(p.numel() for p in model.parameters()))
                        if cham:
                            graph.update(source_word_bits=task.word_bits,
                                         source_words=len(task.difference))
                        if spn or feistel or cham or speck:
                            graph.update(cipher=task.cipher, variant=task.variant, input_view='raw',
                                         xor=False, permutation=False, skinny_backstep=False)
                        if speck or typed:
                            graph.update(pair_count=1, column_gather=False, backstep=False,
                                         teacher=False, secret_features=False, old_weights=False)
                        if backstep:
                            graph.update(input_view='public-backstep', skinny_backstep=True,
                                         backstep_rounds=task.rounds, pair_count=1,
                                         xor=False, column_gather=False)
                        if relation_metadata is not None:
                            graph.update(architecture=relation_metadata['schema'],
                                         relation=relation_metadata)
                        graph['sha256'] = sha256(canonical(graph).encode()).hexdigest()
                        summary['models'][slot] = graph
                    elif card:
                        layout = card_layout(task.cipher)
                        with torch.device('cpu'):
                            model = initialized_network(lambda: SharedM(SPEC,
                                block_bits=layout.block_bits, pair_count=1, input_view='raw',
                                tables=layout.tables), config.init_seed)
                        graph = dict(architecture='structure-card-M-v1', spec=SPEC.to_dict(),
                            public13=layout.card, block_bits=layout.block_bits, pair_count=1,
                            input_view='raw', tables=layout.tables,
                            index_sha256=sha256(canonical(layout.tables).encode()).hexdigest(),
                            parameter_count=sum(p.numel() for p in model.parameters()))
                        graph['sha256'] = sha256(canonical(graph).encode()).hexdigest()
                        summary['models'][slot] = graph
                        fixed_names = frozenset(f'stems.{name}.indices'
                                                for name, _ in layout.tables)
                    else:
                        if task.cipher not in ('SPECK', 'LEA', 'CHAM') or mode not in (
                                'generic', 'wired'):
                            raise ValueError('INVALID_CONFIG')
                        wiring = build_wiring(task.cipher, task.rounds, mode)
                        graph = wiring_identity(wiring)
                        summary['wiring'][slot] = graph
                        with torch.device('cpu'):
                            model = initialized_network(lambda: ArxNet(wiring), config.init_seed)
                        fixed_names = model.fixed_state_names
                    # All 24 backbone BN buffers follow the learned-state path.
                    # Learned template carries only shape/dtype; fixed clones are independent trust.
                    trusted = {k: v.detach().cpu().clone() for k, v in model.named_buffers()
                               if k in fixed_names}
                    if set(trusted) != set(fixed_names):
                        raise ValueError('FIXED_BUFFER_MISSING')
                    template = {k: torch.empty(v.shape, dtype=v.dtype, device='meta')
                                for k, v in model.state_dict().items() if k not in trusted}
                    template.update(trusted)
                    if not curriculum or not models:
                        model.to(device=device, dtype=torch.float32)
                    if curriculum:
                        model.train()  # Previous best reload leaves eval, never frozen mid-chain.
                    forward: Callable[..., Any] = (
                        bound_forward if triple or paired or local or capacity else model)
                    if backstep:
                        def backstepped(bits: Any, _model: Any = model,
                                        _rounds: int = task.rounds) -> Any:
                            return _model(public_backstep(bits, _rounds, pair_count=1))

                        forward = backstepped
                    if card:
                        public = tensor(layout.card)

                        def bound(bits: Any, _model: Any = model, _public: Any = public,
                                  _rounds: int = task.rounds) -> Any:
                            return _model(bits, _public, rounds=_rounds)

                        forward = bound
                    forwards.append(forward)
                    optimizer = make_optimizer(model, rates[0])
                    models.append(model)
                    optimizers.append(optimizer)
                    fixed_states.append(trusted)
                    fit: dict[str, Any] = dict(id=slot, curves=[], best_epoch=None)
                    if gift or triple:
                        fit['initial_parameters_sha256'] = initial_sha
                    if paired or triple:
                        fit.update(device_check=summary['device_checks'][-1],
                                   panels=dict(summary['panels']))
                    if paired or local or capacity or triple:
                        fit.update(mode=mode, graph_sha256=graph['sha256'], persisted_reload=None)
                    if curriculum:
                        fit.update(stage=f'r{task.rounds}', task=asdict(task),
                                   upstream_selected_sha256=upstream_sha, persisted_reload=None)
                    summary['fits'].append(fit)
                    best = BestSelection()
                    metadata: dict[str, Any] = {}
                    ref, model_sha = '', ''
                    fit_completed = 0
                    for epoch in range(1, config.epochs + 1):
                        shuffle = np.random.default_rng(np.random.SeedSequence(
                            [config.shuffle_seed, task.rounds if curriculum else task_index,
                             epoch]))
                        order = shuffle.permutation(np.arange(len(train)))
                        online: dict[str, Any] = dict(completed=0, loss_sum=0., unknown_losses=0)
                        curve: dict[str, Any] = dict(epoch=epoch, train=online, dev=None)
                        if paired:
                            led_pair.bind_order(summary, curve, order)
                        if triple:
                            feistel_pair.bind_order(summary['fits'], curve, order,
                                                    summary['order_plan_sha256'][epoch-1])
                        fit['curves'].append(curve)
                        for start in range(0, len(order), config.batch):
                            indices = order[start:start + config.batch]
                            for group in optimizer.param_groups:
                                group['lr'] = rates[fit_completed]
                            before = cast(int, meter.snapshot()['completed_optimizer_updates'])
                            try:
                                loss = train_step(model, tensor(train[indices]),
                                    tensor(labels[indices]), task, optimizer, meter, device=device,
                                    **({'forward': forward}
                                       if triple or paired or card or backstep or local or capacity
                                       else {}))
                            except BaseException:
                                after = cast(int, meter.snapshot()['completed_optimizer_updates'])
                                delta = after - before
                                online['completed'] += delta
                                online['unknown_losses'] += delta
                                raise
                            fit_completed += 1
                            online['completed'] += 1
                            online['loss_sum'] += loss
                            meter.check()
                        curve['dev'] = score_logits(predict(model, dev, forward), dev_labels)
                        if paired:
                            led_pair.check_epoch(config, summary, meter.snapshot(), epoch)
                        if triple:
                            feistel_pair.ledger(config, meter.snapshot(),
                                (len(models)-1)*config.epochs + epoch)
                        guard()  # End of epoch, never inside its batch loop.
                        if best.consider(epoch, curve['dev']['bce']):
                            check_fixed(model, trusted)
                            metadata = dict(method=config.method, task=asdict(task), mode=mode,
                                **({'model': graph['sha256']} if card or resnet
                                   else {'wiring': graph['sha256']}),
                                encoding=('uint8-single-pair-raw-MSB0-v1' if card or resnet
                                          else ENCODING),
                                config=recipe,
                                panels=dict(train=train_digest, dev=dev_digest), source=source,
                                epoch=epoch, bce=best.dev_bce)
                            if curriculum:
                                metadata.update(stage=f'r{task.rounds}',
                                                upstream_selected_sha256=upstream_sha)
                            if triple:
                                metadata.update(initial_parameters_sha256=initial_sha,
                                                order_sha256=curve['order_sha256'])
                            content = encode(metadata, model.state_dict())
                            guard()
                            ref = store.write_model(slot, content, replace=bool(ref))
                            model_sha = sha256(content).hexdigest()
                            fit.update(best_epoch=epoch, best_bce=best.dev_bce,
                                       ref=ref, sha256=model_sha)
                            guard()
                        snapshot()
                    guard()
                    check_fixed(model, trusted)
                    state = decode_state(store.read_model(ref, model_sha, MAX_CHECKPOINT),
                                         lambda: metadata, template, trusted.keys())
                    model.load_state_dict(state, strict=True)
                    check_fixed(model, trusted)
                    model.eval()
                    if triple or paired or curriculum or relations or local or capacity:
                        fit['persisted_reload'] = dict(ref=ref, sha256=model_sha, epoch=best.epoch)
                    if curriculum:
                        upstream_sha = model_sha
                    if not curriculum or task == tasks[-1]:
                        model.requires_grad_(False)
                    guard()
                if timing is not None:
                    fit['active_time'] = timing.snapshot()
                    snapshot()
            del train, labels, dev, dev_labels
        guard()
        for model, trusted in zip(models, fixed_states, strict=True):
            check_fixed(model, trusted)
            if model.training or any(p.requires_grad for p in model.parameters()):
                raise ValueError('NOT_FROZEN')
        if triple:
            feistel_pair.verify_fits(config, summary)
            summary['frozen_before_test'] = [fit['id'] for fit in summary['fits']]
            snapshot()
            guard()
        # All selected fits, registered reloads and freeze checks precede TEST generation.
        for selected_index, task in enumerate(tasks[-1:] if curriculum else tasks):
            task_index = domain(task)
            test, test_labels, _ = panel(task, task_index, 2)
            index = len(models) - 1 if curriculum else len(config.modes) * selected_index
            logits = predict(models[index], test, forwards[index])
            if paired:
                treatment = predict(models[index + 1], test, forwards[index + 1])
                led_pair.finish(config, summary, meter.snapshot(), logits, treatment, test_labels)
            elif triple or relations or local:
                b_logits = predict(models[index + 1], test, forwards[index + 1])
                c_logits = predict(models[index + 2], test, forwards[index + 2])
                ba = paired_scores(logits, b_logits, test_labels)
                bc = paired_scores(c_logits, b_logits, test_labels)
                if triple:
                    feistel_pair.finish(config, summary, meter.snapshot(), ba, bc)
                elif local:
                    summary['test'][task.cipher] = dict(
                        modes=dict(legacy=ba['generic'], structural=ba['wired'],
                                   miswired=bc['generic']), paired={'B-L': ba, 'B-C': bc})
                else:
                    summary['test'][task.cipher] = dict(
                        modes=dict(raw=ba['generic'], relation=ba['wired'], miswired=bc['generic']),
                        paired={'B-A': ba, 'B-C': bc})
            elif card or resnet:
                summary['test'][task.cipher] = score_logits(logits, test_labels)
            else:
                wired = predict(models[index + 1], test, forwards[index + 1])
                summary['test'][task.cipher] = paired_scores(logits, wired, test_labels)
    except ArtifactError:
        raise  # Storage seals itself: never finalize a failed writer again.
    except (Stopped, KeyboardInterrupt) as error:
        status = 'STOPPED'
        summary['reason'] = error.reason if isinstance(error, Stopped) else 'CANCELLED'
    except Exception:
        status = 'FAILED'
        summary['reason'] = 'ASSEMBLY_FAILED'
    if summary['reason'] != 'CANCELLED':
        try:
            guard()  # Terminal boundary; cancellation never starts further work.
        except ArtifactError:
            raise
        except Stopped as error:
            status, summary['reason'] = 'STOPPED', error.reason
        except Exception:
            status, summary['reason'] = 'FAILED', 'IDENTITY_CHECK_FAILED'
    result = dict(status=status, recipe=recipe, summary=summary, counts=meter.snapshot())
    store.finalize(result)
    return result
