from pathlib import Path

from cipher_lab_plugins.direct_block.bit_scale import cli, config, report


def test_frozen_recipe() -> None:
    config_file = (Path(__file__).resolve().parents[5] / 'configs'
                   / 'direct-block-simon32-r4-mlp-10m.json')
    assert cli.main(['check', '--config', str(config_file)]) == 0
    assert config.CAPS == dict(real_blocks=20_081_922, null_words=0,
                               optimizer_updates=156_252, forward_rows=40_360_448)
    assert config.DEV_STEPS[-1] == config.STEPS == 39_063
    assert len(config.SLOTS) == 4
    assert 'cipher_lab_plugins/direct_block/bit_scale/training.py' in cli.source_identity()


def test_report_renders_each_arm_and_pair() -> None:
    low = {'accuracy': .50, 'bce': .7, 'correct': 2, 'rows': 4}
    high = {'accuracy': .75, 'bce': .6, 'correct': 3, 'rows': 4}
    side = {'arms': {'small': low, 'large': high}, 'constants': {'small': low, 'large': low},
            'paired_large_minus_small': {'left_only': 1, 'right_only': 0}}
    runs = {f'r1-{name}': {'selected': {'step': 256}} for name in config.ARMS}
    tests = {'r1': side}
    saved: dict[str, object] = dict(
        run_id='fixture', run_ref='data/fixture/run.json', run_sha256='0' * 64,
        summary=dict(arms=runs, test=tests, elapsed_seconds=1.5),
    )
    files = report.report_files(saved)
    assert b'75.0000%' in files['index.html']
    assert b'+25.0000' in files['report.md']
    assert b'fixture' in files['source.json']
