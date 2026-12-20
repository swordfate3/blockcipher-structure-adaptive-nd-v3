from __future__ import annotations

import json
from pathlib import Path

import pytest
from cipher_lab_plugins.uknitbc_experiment import config as exp_config
from cipher_lab_plugins.uknitbc_experiment.cli import main as cli_main
from cipher_lab_plugins.uknitbc_experiment.layout import (
    COLUMN_ORDER,
    SENTINEL,
    column_scan_table,
    paper_to_internal,
    table_sha256,
)


def test_column_scan_layout_identity() -> None:
    table = column_scan_table()
    assert len(table) == 64 and all(len(row) == 9 for row in table)
    assert table[0][4] == 0
    assert table[4 * 15 + 3][4] == 63
    assert sum(row.count(SENTINEL) for row in table) == 116
    assert table_sha256(table) == '227afc280e23f090ee6cb1e4a95a83af527bc49f09d852ed783bb8536def2418'
    assert sorted(COLUMN_ORDER) == list(range(16))
    assert paper_to_internal(0x0000000000002042) == 0x2402000000000000


def test_formal_config_check_is_stdlib_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = Path(__file__).parents[1] / 'configs' / 'uknitbc-r4-nd-1m.json'
    config = exp_config.load(source)
    assert config.rounds == 4
    assert config.train == 1_000_000
    assert config.difference_internal == '2402000000000000'
    assert cli_main(['check', '--config', str(source)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['status'] == 'CHECK_OK'
    assert payload['optimizer_updates_per_arm'] == 10_000
    assert payload['optimizer_updates_total'] == 20_000
    assert payload['forward_rows_total'] == 48_400_000
    assert payload['real_blocks'] == 2_800_000


def test_config_rejects_bad_fields_and_values(tmp_path: Path) -> None:
    base = {
        'schema': 1, 'method': exp_config.METHOD, 'namespace': exp_config.NAMESPACE,
        'rounds': 4, 'difference_paper': '0000000000002042',
        'difference_internal': '2402000000000000', 'log2_probability': 25,
        'train': 1024, 'dev': 256, 'test': 256, 'epochs': 2, 'batch': 256,
        'eval_batch': 128, 'lr': 0.001, 'init_seed': 1, 'sample_seed': 2,
        'key_seed': 3, 'shuffle_seed': 4, 'device': 'cpu', 'gpu_uuid': '',
        'wall_seconds': 60, 'cpu_seconds': 60, 'rss_bytes': 1 << 30,
        'output_bytes': 1 << 30, 'cuda_bytes': 1 << 30,
        'layout_sha256': '227afc280e23f090ee6cb1e4a95a83af527bc49f09d852ed783bb8536def2418',
        'output_root': str(tmp_path / 'out'), 'run_id': 'smoke-id',
    }
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(base), encoding='utf-8')
    assert exp_config.load(path).run_id == 'smoke-id'
    for key, bad in (
        ('rounds', 3), ('train', 1023), ('difference_internal', '2402000000000001'),
        ('difference_paper', '0000000000000001'),
        ('layout_sha256', '0' * 64), ('device', 'cuda:1'),
        ('device', 'cuda:0'), ('gpu_uuid', 'GPU--------'),
        ('batch', 0), ('lr', True), ('lr', 10**400), ('output_root', 'x/../y'),
    ):
        value = {**base, key: bad}
        path.write_text(json.dumps(value), encoding='utf-8')
        with pytest.raises(ValueError):
            exp_config.load(path)
    both_diff = {**base, 'difference_paper': '0000000000000001',
                 'difference_internal': '1000000000000000'}
    path.write_text(json.dumps(both_diff), encoding='utf-8')
    with pytest.raises(ValueError):
        exp_config.load(path)
    path.write_text(json.dumps({**base, 'device': 'cuda:0', 'gpu_uuid': 'GPU-x'}), encoding='utf-8')
    with pytest.raises(ValueError):
        exp_config.load(path)
    path.write_text(json.dumps({**base, 'output_root': r'G:..\out'}), encoding='utf-8')
    with pytest.raises(ValueError):
        exp_config.load(path)
    path.write_text(json.dumps({**base, 'extra': 1}), encoding='utf-8')
    with pytest.raises(ValueError):
        exp_config.load(path)


def test_model_arm_parameters_without_numeric_forward() -> None:
    from cipher_lab_plugins.uknitbc_experiment.application import build_model

    raw = build_model('raw')
    structure = build_model('structure')
    assert sum(p.numel() for p in raw.parameters()) == 1_076_008
    assert sum(p.numel() for p in structure.parameters()) == 1_072_166
    assert raw.channels_in == 3 and structure.channels_in == 27
    assert 'indices' not in dict(raw.named_buffers())
    assert dict(structure.named_buffers())['indices'].shape == (64, 9)
