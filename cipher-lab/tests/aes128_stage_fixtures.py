"""Hand-constructed public aggregates only; no cipher, labels, or model evaluation."""
from __future__ import annotations

from hashlib import sha256
from math import log, sqrt

from cipher_lab_plugins.direct_block.aes128_stage_diagnostic import config
from cipher_lab_plugins.direct_block.cube_compare import config as hardware

PIN = {'fixtures/synthetic.py': '1' * 64}
OPAQUE = b'artificial-stage-checkpoint:' + bytes(2**20)


def metrics(rows: int) -> dict[str, object]:
    def interval(accuracy: float, family: int) -> dict[str, object]:
        radius = sqrt(log(2 * family / .05) / (2 * rows))
        return {'ci_lo': max(0., accuracy - radius), 'ci_hi': min(1., accuracy + radius)}

    counts = [rows - (index * 37 % (rows // 2 + 1)) for index in range(128)]

    def bits(correct: int, total: int) -> dict[str, object]:
        return dict(correct_bits=correct, total_bits=total, accuracy=correct / total)

    model = dict(bits(sum(counts), rows * 128), rows=rows, correct_blocks=0,
                 block_accuracy=0., bce=.8,
                 bytes=[bits(sum(counts[i:i + 8]), rows * 8) for i in range(0, 128, 8)],
                 positions=[{**bits(n, rows), **interval(n / rows, 256)} for n in counts],
                 **interval(sum(counts) / (rows * 128), 2))
    constant = dict(bits(rows * 64, rows * 128), rows=rows, correct_blocks=0,
                    block_accuracy=0., bce=log(2),
                    bytes=[bits(rows * 4, rows * 8) for _ in range(16)])
    return dict(model=model, constant=constant, bce_gain=log(2) - .8)


def saved_fixture() -> dict[str, object]:
    import json

    arms: dict[str, object] = {}
    cells: dict[str, object] = {}
    artifacts: dict[str, object] = {}
    for target in config.TARGETS:
        digest = sha256(target.encode() + b'\0' + OPAQUE).hexdigest()
        curve = [dict(epoch=e, step=e * (config.steps_per_fit() // config.EPOCHS),
                      train_bce=.9 - e * .001) for e in range(1, config.EPOCHS + 1)]
        ref = f'model/{target}.pt'
        arms[target] = dict(target=target, key_slot=1, input_bits=128, output_bits=128,
                            model_identity=config.MODEL_IDENTITY,
                            checkpoint_identity=f'{config.METHOD}/{target}/e20',
                            parameters=4_017_728, trainable_parameters=4_017_728,
                            train=curve, epochs_completed=config.EPOCHS, best_reloaded=True,
                            selected={**curve[-1], 'ref': ref, 'sha256': digest})
        cells[target] = {**{s: metrics(n) for s, n in config.SPLIT_ROWS.items()},
                         'panel_audit': {
                             s: dict(rows=n, plaintext_sha256=config.PLAINTEXT_SHA256[s])
                             for s, n in config.SPLIT_ROWS.items()}}
        artifacts[ref] = dict(kind='model', bytes=len(target) + 1 + len(OPAQUE), sha256=digest)
    caps = config.count_caps(kat_blocks=config.KAT_BLOCKS)
    return dict(run_id=config.RUN_ID, run_ref=f'data/{config.RUN_ID}/run.json',
                run_sha256='a' * 64, status='RUNNING', source=dict(PIN),
                recipe=config.recipe(), artifacts=artifacts,
                policy=dict(caps, schema=2, wall_seconds=config.WALL_SECONDS,
                            cpu_seconds=config.WALL_SECONDS,
                            deadline_utc='2026-12-10T12:00:00+00:00',
                            rss_stop_bytes=hardware.RSS_BYTES, output_bytes=hardware.OUTPUT_BYTES),
                counts={f'{stage}_{kind}': n for stage in ('attempted', 'completed')
                        for kind, n in caps.items()},
                summary=dict(method=config.METHOD, model_identity=config.MODEL_IDENTITY,
                             source_sha256=sha256(json.dumps(PIN, sort_keys=True,
                                 separators=(',', ':'), ensure_ascii=True).encode()).hexdigest(),
                             phase='COMPLETE', active_slot=None, retry_count=0, dev_selections=0,
                             public_kat='PASSED', kat_blocks=3, arms=arms, cells=cells,
                             key_audit=dict(key_ids=['K01'],
                                            key_batch_sha256=config.KEY_BATCH_SHA256)))
