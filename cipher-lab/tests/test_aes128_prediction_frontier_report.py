"""Saved-only renderer checks using artificial aggregates."""
from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
from typing import cast

import pytest
from cipher_lab_plugins.direct_block.aes128_prediction_frontier import config, report

from cipher_lab.artifacts import RunStore, read_saved

_RUN = 'fixture-aes128'
_RUN_SHA = 'a' * 64
_SLOTS = tuple(f'r{r}-k{k:02}' for r in range(1, 5) for k in (1, 2))


def _metrics(rows: int, *, hits_per_byte: int = 4, extra_hits: int = 0,
             gain: float = 0.) -> dict[str, object]:
    def bit_counts(hits: int, total: int) -> dict[str, object]:
        return dict(correct_bits=hits, total_bits=total, accuracy=hits / total)

    constant = dict(**bit_counts(rows * 64, rows * 128), rows=rows, correct_blocks=0,
                    block_accuracy=0., bytes=[bit_counts(rows * 4, rows * 8) for _ in range(16)],
                    bce=.7)
    correct_per_byte = rows * hits_per_byte + extra_hits
    center = correct_per_byte / (8 * rows)
    model = dict(**bit_counts(correct_per_byte * 16, rows * 128), rows=rows,
                 correct_blocks=12, block_accuracy=12 / rows,
                 bytes=[bit_counts(correct_per_byte, rows * 8) for _ in range(16)],
                 bce=.7 - gain)
    radius = sqrt(log(320) / (2 * rows))
    model.update(ci_lo=max(0., center - radius), ci_hi=min(1., center + radius))
    return dict(model=model, constant=constant, bce_gain=.7 - (.7 - gain))


def _record(value: object) -> dict[str, object]:
    return cast(dict[str, object], value)


def _saved(status: str) -> dict[str, object]:
    return dict(run_id=_RUN, run_ref=f'data/{_RUN}/run.json', run_sha256=_RUN_SHA,
                status=status, summary={'cells': {}})


def test_empty_stopped_run_reports_missing_scores_and_binds_the_run() -> None:
    saved = _saved('STOPPED')
    files = report.report_files(saved)

    assert set(files) == {'source.json', 'report.md', 'index.html'}
    assert json.loads(files['source.json']) == dict(schema=1, run_id=_RUN,
                                                   run_ref=f'data/{_RUN}/run.json',
                                                   run_sha256=_RUN_SHA)
    md = files['report.md'].decode()
    html = files['index.html'].decode()
    for text in (md, html):
        assert 'STOPPED' in text
        assert '0 / 8' in text
        assert '未保存' in text
        assert '证据不足' in text
        positions = [text.index(slot) for slot in _SLOTS]
        assert positions == sorted(positions)
    assert '50.0000%' not in md + html
    assert 'lang="zh-CN"' in html and 'id="method-flow"' in html
    assert 'MixColumns' in md and 'MixColumns' in html


@pytest.mark.parametrize(('field', 'value'), [
    ('run_id', 'bad|<tag>'), ('run_ref', '../../wrong.json'), ('run_sha256', 'a' * 63),
])
def test_rejects_invalid_run_provenance(field: str, value: object) -> None:
    saved = _saved('STOPPED')
    saved[field] = value
    with pytest.raises(ValueError, match='provenance'):
        report.report_files(saved)


def test_success_cannot_stand_in_for_eight_saved_slots() -> None:
    with pytest.raises(ValueError, match='eight'):
        report.report_files(_saved('SUCCEEDED'))


def test_unrecognized_slot_is_not_rendered() -> None:
    saved = _saved('STOPPED')
    cells = _record(_record(saved['summary'])['cells'])
    cells['r5-k01'] = {}
    with pytest.raises(ValueError, match='slot'):
        report.report_files(saved)


def _add_slot(saved: dict[str, object], slot: str, *, hits_per_byte: int = 4,
              extra_hits: int = 0, gain: float = 0.) -> dict[str, object]:
    key = slot.split('-')[1]
    audit = {
        split: {'rows': rows, 'plaintext_sha256': sha256(f'{key}/{split}'.encode()).hexdigest()}
        for split, rows in (('train', 131_072), ('dev', 8192), ('test', 65_536))
    }
    cell = dict(
        dev=_metrics(8192, hits_per_byte=7),
        test=_metrics(65_536, hits_per_byte=hits_per_byte, extra_hits=extra_hits, gain=gain),
        panel_audit=audit,
    )
    _record(_record(saved['summary'])['cells'])[slot] = cell
    saved.setdefault('artifacts', {})
    _record(saved['artifacts'])[f'model/{slot}.pt'] = dict(kind='model', bytes=11, sha256='b' * 64)
    return cell


def _complete() -> dict[str, object]:
    saved = _saved('SUCCEEDED')
    for slot in _SLOTS:
        _add_slot(saved, slot)
    summary = _record(saved['summary'])
    summary.update(phase='COMPLETE', active_slot=None, retry_count=0, dev_selections=0,
                   public_kat='PASSED', kat_blocks=1, source_sha256='c' * 64,
                   key_audit={'key_ids': ['K01', 'K02'], 'key_batch_sha256': 'd' * 64})
    saved['source'] = {'fixture/source.py': '1' * 64}
    summary['source_sha256'] = sha256(json.dumps(saved['source'], sort_keys=True,
                                               separators=(',', ':')).encode()).hexdigest()
    summary['arms'] = {
        slot: dict(epochs_completed=20, best_reloaded=True,
                   selected=dict(ref=f'model/{slot}.pt', sha256='b' * 64, epoch=20, step=10_240))
        for slot in _SLOTS
    }
    saved['recipe'] = config.recipe()
    saved['policy'] = dict(real_blocks=1_638_401, null_words=0,
                           optimizer_updates=81_920, forward_rows=21_561_344)
    saved['counts'] = {f'{stage}_{unit}': amount for stage in ('attempted', 'completed')
                       for unit, amount in _record(saved['policy']).items()}
    return saved


def test_full_matrix_shows_results_and_uses_both_keys_for_bce_and_ci() -> None:
    saved = _complete()
    for slot in reversed(_SLOTS):
        # r1 point estimate is in band, but one key's upper bound is outside it.
        _add_slot(saved, slot, extra_hits=3000 if slot == 'r1-k02' else 0,
                  gain=.005000001 if slot == 'r2-k01' else 0.)
    before = deepcopy(saved)
    files = report.report_files(saved)
    assert saved == before
    reordered = deepcopy(saved)
    cells = _record(_record(reordered['summary'])['cells'])
    _record(reordered['summary'])['cells'] = dict(reversed(list(cells.items())))
    assert report.report_files(reordered) == files
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        positions = [text.index(slot) for slot in _SLOTS]
        assert positions == sorted(positions)
        assert '第 3 轮' in text
        assert '8 / 8' in text
        assert '4,194,304 / 8,388,608' in text
        assert '12 / 65,536' in text
        assert '262,144 / 524,288' in text
        assert 'BCE' in text and 'TRAIN' in text
        assert 'model/r1-k01.pt' in text and 'b' * 64 in text
        assert sha256(b'k01/test').hexdigest() in text
        assert '标签 SHA-256' not in text
        assert 'K01' in text and 'K02' in text and 'd' * 64 in text
        assert '1,638,400' in text and '1,638,401' in text
        assert 'count_caps' in text and 'policy' in text
    assert 'id="test-results"' in files['index.html'].decode()


def test_partial_matrix_keeps_committed_test_and_does_not_treat_other_key_as_half() -> None:
    saved = _saved('FAILED')
    _add_slot(saved, 'r1-k01', hits_per_byte=5)
    text = report.report_files(saved)['report.md'].decode()
    assert '1 / 8' in text
    assert '5,242,880 / 8,388,608' in text
    assert '证据不足' in text
    assert 'r1-k02 | 未保存' in text


@pytest.mark.parametrize(('field', 'bad'), [
    ('correct_bits', True), ('total_bits', 8_388_608.), ('accuracy', '0.5'),
    ('block_accuracy', float('inf')), ('bce', float('nan')), ('ci_lo', False),
    ('ci_hi', '0.51'), ('bytes', []),
])
def test_success_rejects_malformed_science_fields(field: str, bad: object) -> None:
    saved = _saved('SUCCEEDED')
    for slot in _SLOTS:
        cell = _add_slot(saved, slot)
        if slot == 'r1-k01':
            _record(_record(cell['test'])['model'])[field] = bad
    with pytest.raises(ValueError, match='eight'):
        report.report_files(saved)


@pytest.mark.parametrize(('field', 'bad'), [
    ('rows', True), ('rows', 65_536.), ('rows', 8192),
    ('plaintext_sha256', None), ('plaintext_sha256', 'z' * 64),
])
def test_invalid_panel_audit_hides_the_score_in_a_partial_run(field: str, bad: object) -> None:
    saved = _saved('STOPPED')
    cell = _add_slot(saved, 'r1-k01', hits_per_byte=5)
    _record(_record(cell['panel_audit'])['test'])[field] = bad
    text = report.report_files(saved)['report.md'].decode()
    assert 'r1-k01 | 证据无效' in text
    assert '5,242,880' not in text


def test_invalid_saved_model_sha_hides_the_score_in_a_partial_run() -> None:
    saved = _saved('STOPPED')
    _add_slot(saved, 'r1-k01', hits_per_byte=5)
    _record(_record(saved['artifacts'])['model/r1-k01.pt'])['sha256'] = 'x' * 64
    text = report.report_files(saved)['report.md'].decode()
    assert 'r1-k01 | 证据无效' in text
    assert '5,242,880' not in text


def test_r1_can_qualify_on_committed_pair_even_if_later_slots_are_unsaved() -> None:
    saved = _saved('STOPPED')
    _add_slot(saved, 'r1-k01', gain=.004999999)
    _add_slot(saved, 'r1-k02', gain=-.2)
    text = report.report_files(saved)['report.md'].decode()
    assert '第 1 轮。' in text
    assert '2 / 8' in text
    assert 'r2-k01 | 未保存' in text


@pytest.mark.parametrize(('field', 'value'), [
    ('arms', {}), ('phase', 'TRAIN'), ('active_slot', 'r4-k02'),
    ('public_kat', 'FAILED'), ('kat_blocks', 0), ('source_sha256', None),
    ('retry_count', True), ('dev_selections', 1), ('key_audit', None),
])
def test_success_requires_complete_persisted_execution(field: str, value: object) -> None:
    saved = _complete()
    _record(saved['summary'])[field] = value
    with pytest.raises(ValueError, match='complete'):
        report.report_files(saved)


@pytest.mark.parametrize(('field', 'value'), [
    ('epochs_completed', 19), ('epochs_completed', True), ('best_reloaded', False),
    ('selected', {'ref': 'model/r1-k01.pt', 'sha256': 'b' * 64, 'epoch': 19, 'step': 10_240}),
])
def test_success_requires_complete_e20(field: str, value: object) -> None:
    saved = _complete()
    _record(_record(_record(saved['summary'])['arms'])['r1-k01'])[field] = value
    with pytest.raises(ValueError, match='eight|complete'):
        report.report_files(saved)


def test_success_requires_release_digest_to_bind_saved_source() -> None:
    saved = _complete()
    _record(saved['source'])['fixture/source.py'] = '2' * 64
    with pytest.raises(ValueError, match='complete'):
        report.report_files(saved)


@pytest.mark.parametrize(('unit', 'value'), [
    ('completed_real_blocks', 1_638_400), ('attempted_real_blocks', 1_638_402),
    ('completed_optimizer_updates', 81_919), ('completed_forward_rows', True),
])
def test_success_rejects_incomplete_or_over_budget_counts(unit: str, value: object) -> None:
    saved = _complete()
    _record(saved['counts'])[unit] = value
    with pytest.raises(ValueError, match='complete'):
        report.report_files(saved)


@pytest.mark.parametrize('audit', [
    {'key_ids': ['K02', 'K01'], 'key_batch_sha256': 'a' * 64},
    {'key_ids': ['K01', 'K02'], 'key_batch_sha256': 'z' * 64},
    {'key_ids': ['K01', 'K02'], 'key_batch_sha256': 'a' * 64, 'raw': 'private-content'},
])
def test_report_rejects_key_audit_instead_of_rendering_arbitrary_fields(audit: object) -> None:
    saved = _saved('STOPPED')
    _record(saved['summary'])['key_audit'] = audit
    with pytest.raises(ValueError, match='key audit'):
        report.report_files(saved)


def test_saved_reader_rejects_corrupt_checkpoint_without_any_test_access(tmp_path: Path) -> None:
    store = RunStore.claim(tmp_path, _RUN, needs_models=True, output_bytes=2**20,
                           source_supplier=lambda: {'fixture/source.py': 'c' * 64})
    store.write_model('r1-k01', b'opaque model')
    store.finalize({'status': 'STOPPED', 'summary': {'phase': 'BEST_RELOAD'}})
    assert read_saved(tmp_path, _RUN)['status'] == 'STOPPED'
    (tmp_path / 'models' / _RUN / 'r1-k01.pt').write_bytes(b'corruptmodel')
    from cipher_lab.artifacts import ArtifactError

    with pytest.raises(ArtifactError, match='HASH_MISMATCH'):
        read_saved(tmp_path, _RUN)


def test_verified_runstore_artifact_binding_round_trip(tmp_path: Path) -> None:
    # Only an opaque stand-in and aggregates are written, with no checkpoint decoder.
    raw_model = b'artificial stub'
    store = RunStore.claim(tmp_path, _RUN, needs_models=True, output_bytes=2**20,
                           source_supplier=lambda: {'cipher_lab/cli.py': 'c' * 64})
    ref = store.write_model('r1-k01', raw_model)
    saved = _saved('STOPPED')
    _add_slot(saved, 'r1-k01')
    summary = _record(saved['summary'])
    digest = sha256(raw_model).hexdigest()
    selected: dict[str, object] = dict(ref=ref, sha256=digest, step=10_240, epoch=20)
    summary['arms'] = {'r1-k01': {'best_reloaded': True, 'selected': selected}}
    store.finalize({'status': 'STOPPED', 'summary': summary})

    persisted = read_saved(tmp_path, _RUN)
    files = report.report_files(persisted)
    store.write_report_files(files)
    assert all((tmp_path / 'result' / _RUN / name).read_bytes() == raw
               for name, raw in files.items())
    assert ref in files['report.md'].decode()
    assert digest in files['report.md'].decode()
    run_bytes = (tmp_path / 'data' / _RUN / 'run.json').read_bytes()
    assert json.loads(files['source.json'])['run_sha256'] == sha256(run_bytes).hexdigest()

    # Do not trust a detached checkpoint selection that disagrees with the manifest.
    _record(_record(_record(persisted['summary'])['arms'])['r1-k01'])['selected'] = {
        **selected, 'sha256': 'f' * 64,
    }
    assert 'r1-k01 | 证据无效' in report.report_files(persisted)['report.md'].decode()
