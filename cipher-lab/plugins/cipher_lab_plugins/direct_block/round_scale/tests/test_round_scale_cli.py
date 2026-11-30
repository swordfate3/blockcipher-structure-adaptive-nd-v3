import json
from pathlib import Path


def test_frozen_recipe() -> None:
    from cipher_lab_plugins.direct_block.round_scale import cli, config

    path = Path(__file__).resolve().parents[5] / 'configs/direct-block-simon32-r56-mlp-10m.json'
    assert cli.main(['check', '--config', str(path)]) == 0
    assert config.MODEL_ROUNDS == 4 and config.ROUNDS == (5, 6)
    assert config.WALL_SECONDS == 1800
    assert config.CAPS == dict(real_blocks=20_081_922, null_words=0,
                               optimizer_updates=78_126, forward_rows=20_180_224)
    assert 'cipher_lab_plugins/direct_block/round_scale/training.py' in cli.source_identity()


def test_saved_report() -> None:
    from cipher_lab_plugins.direct_block.round_scale.report import report_files

    low = dict(rows=4, correct=2, accuracy=.5, bce=.7)
    high = dict(rows=4, correct=3, accuracy=.75, bce=.6)
    constant = dict(low, probability=.375)
    summary = dict(arms={'r5': {'selected': {'step': 256}}, 'r6': {'selected': {'step': 512}}},
                   test={'r5': dict(model=high, constant=constant),
                         'r6': dict(model=low, constant=constant)})
    source = dict(run_id='fixture', run_ref='data/fixture/run.json', run_sha256='1' * 64)
    files = report_files(dict(summary=summary, **source))
    for name in ('report.md', 'index.html'):
        for value in ('75.0000%', '3/4', '0.37500000', '256', '512', 'r5', 'r6'):
            assert value.encode() in files[name]
    assert b'<table>' in files['index.html'] and b'<ol>' in files['index.html']
    assert json.loads(files['source.json']) == dict(schema=1, **source)
