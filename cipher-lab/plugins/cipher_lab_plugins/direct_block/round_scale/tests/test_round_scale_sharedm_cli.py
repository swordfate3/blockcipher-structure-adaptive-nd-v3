import json
from pathlib import Path


def test_sharedm_recipe_binding() -> None:
    from cipher_lab_plugins.direct_block.round_scale import cli, config, sharedm_cli, sharedm_config

    configs = Path(__file__).resolve().parents[5] / 'configs'
    file = configs / 'direct-block-simon32-r56-sharedm-10m.json'
    baseline = configs / 'direct-block-simon32-r56-mlp-10m.json'
    recipe = sharedm_config.recipe()
    assert json.loads(file.read_bytes()) == recipe
    assert recipe['parameters'] == 872_578
    assert recipe['wall_seconds'] == 18_000 and recipe['cpu_seconds'] == 21_600
    assert recipe['data_seed'] != config.DATA_SEED
    assert recipe['count_caps'] == config.CAPS and recipe['rounds'] == [5, 6]
    assert recipe['route'] == {'nibble': .5, 'word': .5}
    assert 'dense_layers' not in recipe
    assert sharedm_cli.main(['check', '--config', str(file)]) == 0
    assert sharedm_cli.main(['check', '--config', str(baseline)]) != 0
    assert cli.main(['check', '--config', str(file)]) != 0
    manifest = sharedm_cli.source_identity()
    assert 'cipher_lab_plugins/direct_block/round_scale/sharedm_model.py' in manifest
    assert 'cipher_lab/models/shared_m/components.py' in manifest


def test_sharedm_report() -> None:
    from cipher_lab_plugins.direct_block.round_scale.sharedm_cli import report_files

    score = dict(rows=4, correct=2, accuracy=.5, bce=.69)
    summary = dict(arms={'r5': {'selected': {'step': 256}}},
                   test={'r5': dict(model=score, constant=dict(score, probability=.5))})
    files = report_files(dict(summary=summary, run_id='fixture', run_ref='data/fixture/run.json',
                              run_sha256='1' * 64))
    assert all(b'Shared-M' in files[name] and b'50.0000%' in files[name]
               for name in ('report.md', 'index.html'))
