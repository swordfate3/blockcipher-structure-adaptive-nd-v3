"""Explicit check/run entry; check imports only the standard library and config."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from .config import (
    BACKSTEP_RESNET_METHOD,
    CARD_METHOD,
    CHAM_RESNET_METHOD,
    FEISTEL_RESNET_METHOD,
    FEISTEL_TRIPLE_METHOD,
    GIFT_METHOD,
    LED_METHOD,
    LOCAL_STRUCTURAL_METHOD,
    PUBLIC_RELATIONS_METHOD,
    RAW_CAPACITY_METHODS,
    RESNET_METHOD,
    SPECK_CURRICULUM_METHOD,
    SPECK_RESNET_METHOD,
    SPN_RESNET_METHOD,
    TYPED_RELATIONS_METHOD,
    Config,
    parse,
)

if TYPE_CHECKING:
    from .curriculum_panels import CurriculumPanels
    from .saved import SavedPanels
    from .saved_spn import SpnSavedPanels


def _source(*, led_pair: bool = False, gift_pair: bool = False, triple: bool = False,
            saved_panels: bool = False, spn_panels: bool = False,
            curriculum_panels: bool = False, local_structural: bool = False,
            raw_capacity: bool = False, word_capacity: bool = False) -> dict[str, str]:
    from hashlib import sha256

    from cipher_lab_plugins.innovation1.source import no_reparse, source_identity
    result = source_identity()
    names = ('config', 'application', 'training') + (
        ('saved_spn', 'curriculum_panels') if curriculum_panels else
        ('saved_spn',) if spn_panels else ('saved',) if saved_panels else ())
    if triple:
        if any((led_pair, gift_pair, saved_panels, spn_panels, curriculum_panels,
                local_structural, raw_capacity, word_capacity)) or not {
                'cipher_lab/models/feistel_pair.py',
                'cipher_lab/representations/feistel_pair.py'} <= result.keys():
            raise ValueError('INVALID_SOURCE_CLOSURE')
        names += ('saved', 'saved_spn', 'feistel_pair', 'led_device')
    if gift_pair:
        if led_pair or not {'cipher_lab/ciphers/gift64.py',
                            'cipher_lab/representations/gift64.py'} <= result.keys():
            raise ValueError('INVALID_SOURCE_CLOSURE')
        names += ('gift_pair',)
    if led_pair or gift_pair:
        if any((saved_panels, spn_panels, curriculum_panels, local_structural,
                raw_capacity, word_capacity)):
            raise ValueError('INVALID_SOURCE_CLOSURE')
        names += ('raw_capacity', 'led_pair', 'led_device')
    if local_structural:
        if not spn_panels or saved_panels or curriculum_panels:
            raise ValueError('INVALID_SOURCE_CLOSURE')
        names += ('local_structural', 'structural_report')
    if raw_capacity or word_capacity:
        if (not spn_panels or saved_panels or curriculum_panels or local_structural
                or (raw_capacity and word_capacity)):
            raise ValueError('INVALID_SOURCE_CLOSURE')
        names += ('raw_capacity',)
        if word_capacity:
            names += ('word_capacity',)
    for name in names:
        path = no_reparse(Path(__file__).absolute().parent / f'{name}.py')
        result[f'cipher_lab_plugins/arx_pairs/{name}.py'] = sha256(path.read_bytes()).hexdigest()
    return result


def _run(config: Config, root: Path, run_id: str) -> int:
    from datetime import UTC, datetime, timedelta

    gift = config.method == GIFT_METHOD
    paired = gift or config.method == LED_METHOD
    triple = config.method == FEISTEL_TRIPLE_METHOD
    gated = paired or triple
    if gated:
        started = datetime.now(UTC)
        if triple or config.device.startswith('cuda'):
            # Admission must precede even torch backend setup and device queries.
            from .led_device import check_led_device
            admission = check_led_device()

    import torch
    from cipher_lab_plugins.innovation1.report import (
        render_arx,
        render_card_m_pairs,
        render_lea_resnet_pairs,
        render_public_relations,
        render_skinny_backstep_resnet,
        render_speck_curriculum,
        render_spn_resnet_pairs,
    )
    from cipher_lab_plugins.innovation1.resources import production_rss_bytes

    from cipher_lab.artifacts import RunStore, read_saved
    from cipher_lab.config import Policy
    from cipher_lab.execution import Clocks, Meter, Stopped

    from .training import run

    curriculum = config.method == SPECK_CURRICULUM_METHOD
    relations = config.method in (PUBLIC_RELATIONS_METHOD, TYPED_RELATIONS_METHOD)
    local = config.method == LOCAL_STRUCTURAL_METHOD
    capacity_mode = config.capacity_mode
    word_capacity = capacity_mode == 'capacity'
    # The unified SPECK and SIMON arms share the raw-capacity renderer and closure.
    # The core source identity already covers their table providers.
    raw_capacity = capacity_mode in RAW_CAPACITY_METHODS.values()
    capacity = raw_capacity or word_capacity
    backstep = config.method == BACKSTEP_RESNET_METHOD
    spn = config.method in (SPN_RESNET_METHOD, BACKSTEP_RESNET_METHOD, SPECK_RESNET_METHOD)
    feistel = config.method == FEISTEL_RESNET_METHOD
    spn_panels = spn or feistel or relations or local or capacity or triple
    resnet = curriculum or spn_panels or config.method in (RESNET_METHOD, CHAM_RESNET_METHOD)
    panels: SavedPanels | SpnSavedPanels | CurriculumPanels | None = None
    if curriculum:
        from .curriculum_panels import CurriculumPanels
        panels = CurriculumPanels.bind(config, root, run_id)
    elif triple:
        from .saved import bind_feistel
        panels = bind_feistel(config, root, run_id)
    elif spn_panels:
        from .saved_spn import SpnSavedPanels
        panels = SpnSavedPanels.bind(config, root, run_id)
    elif resnet:
        from .saved import SavedPanels
        panels = SavedPanels.bind(config, root, run_id)  # Validate before claiming destination.
    tasks = config.tasks
    fits = len(config.modes) * len(tasks)
    slots = tuple((f'{task.cipher}-r{task.rounds}-{mode}-best' if curriculum else
                   f'{task.cipher}-{mode}-best') for task in tasks for mode in config.modes)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if config.device.startswith('cuda'):
        total = torch.cuda.get_device_properties(config.device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1., config.cuda_bytes / total), config.device)
    origin = started if gated else datetime.now(UTC)
    policy = Policy(schema=2, wall_seconds=config.wall_seconds, cpu_seconds=config.cpu_seconds,
        deadline_utc=(origin + timedelta(seconds=config.wall_seconds)).isoformat(),
        real_blocks=2 * (config.train + config.dev) if curriculum else
            0 if resnet else 2 * len(tasks) * (
                config.train + config.dev + config.test), null_words=0,
        rss_stop_bytes=config.rss_bytes, output_bytes=config.output_bytes,
        optimizer_updates=fits * config.epochs * (config.train // config.batch),
        forward_rows=fits * config.epochs * (config.train + config.dev) + (
            config.test if curriculum else fits * config.test))
    meter = Meter(policy, Clocks(), production_rss_bytes)
    store = RunStore.claim(root, run_id, output_bytes=config.output_bytes, needs_models=True,
                           model_slots=slots,
                           source_supplier=(lambda: _source(triple=True)) if triple
                           else (lambda: _source(gift_pair=True)) if gift
                           else (lambda: _source(led_pair=True)) if paired
                           else (lambda: _source(spn_panels=True, local_structural=True))
                           if local else (lambda: _source(spn_panels=True,
                               raw_capacity=raw_capacity, word_capacity=word_capacity))
                           if capacity else (lambda: _source(curriculum_panels=True)) if curriculum
                           else (lambda: _source(spn_panels=True)) if spn_panels
                           else (lambda: _source(saved_panels=True)) if resnet
                           else _source)
    store.write_snapshot({'policy': policy.to_dict()})
    if resnet:
        if curriculum:
            import secrets

            from cipher_lab.ciphers import speck64
            result = run(config, store, meter, device=config.device, saved_panels=panels,
                         oracles={'SPECK': speck64.encrypt_word_rows},
                         private_bytes=secrets.token_bytes)
        elif triple:
            result = run(config, store, meter, device=config.device, saved_panels=panels,
                         admission=admission)
        else:
            result = run(config, store, meter, device=config.device, saved_panels=panels)
        if triple:
            from .feistel_pair import render_feistel
            render = render_feistel
        elif local:
            from .structural_report import render_local_structural
            render = render_local_structural
        elif word_capacity:
            from .word_capacity import render_word_capacity
            render = render_word_capacity
        elif raw_capacity:
            from .raw_capacity import render_raw_capacity
            render = render_raw_capacity
        else:
            render = (render_public_relations if relations else
                      render_speck_curriculum if curriculum else
                      render_skinny_backstep_resnet if backstep else
                      render_spn_resnet_pairs if spn_panels else render_lea_resnet_pairs)
    else:
        import secrets

        from cipher_lab.ciphers import cham, lea, speck64
        oracles = {'SPECK': speck64.encrypt_word_rows, 'LEA': lea.encrypt_word_rows,
                   'CHAM': cham.encrypt_word_rows}
        if gift:
            from cipher_lab.ciphers import gift64
            oracles['GIFT64'] = gift64.encrypt_word_rows
        if 'LED' in config.ciphers:
            from cipher_lab.ciphers import led
            oracles['LED'] = led.encrypt_word_rows
        result = run(config, store, meter, device=config.device,
                     oracles=oracles, private_bytes=secrets.token_bytes)
        if gift:
            from .gift_pair import render_gift_pair
            render = render_gift_pair
        elif paired:
            from .led_pair import render_led_pair
            render = render_led_pair
        else:
            render = render_card_m_pairs if config.method == CARD_METHOD else render_arx
    if gated and result['status'] == 'SUCCEEDED':
        # The immutable training terminal precedes report I/O. Only the native
        # log can attest to this later boundary without changing RunStore.
        try:
            meter.check()
            saved = read_saved(root, run_id)
            store.write_report_files(render(saved))
            meter.check()
        except Stopped as error:
            print(f'arx-pairs: {error.reason}', file=sys.stderr)
            return 3
        receipt = ('FEISTEL_FINAL_BUDGET_OK' if triple else
                   'GIFT_FINAL_BUDGET_OK' if gift else 'LED_FINAL_BUDGET_OK')
        print(f'{receipt} id={run_id} run_sha256={saved["run_sha256"]}', flush=True)
    else:
        store.write_report_files(render(read_saved(root, run_id)))
    return {'SUCCEEDED': 0, 'STOPPED': 3, 'FAILED': 4}[result['status']]


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError('INVALID_ARGUMENTS')


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(
        description='ARX src reuse; static recipe is not authorization')
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check')
    check.add_argument('--config', required=True, type=Path)
    execute = commands.add_parser('run')
    execute.add_argument('--config', required=True, type=Path)
    execute.add_argument('--root', required=True, type=Path)
    execute.add_argument('--id', required=True)
    try:
        args = parser.parse_args(argv)
        config = parse(json.loads(args.config.read_text(encoding='utf-8')))
        if args.command == 'check':
            print('STATIC_CONFIG_OK; future capability only, no execution authorization')
            return 0
        if not args.id.startswith(config.method + '-'):
            raise ValueError('NEW_ID_REQUIRED')
        return _run(config, args.root, args.id)
    except KeyboardInterrupt:
        print('arx-pairs: CANCELLED', file=sys.stderr)
        return 3
    except Exception:
        print('arx-pairs: REQUEST_FAILED', file=sys.stderr)
        return 4
