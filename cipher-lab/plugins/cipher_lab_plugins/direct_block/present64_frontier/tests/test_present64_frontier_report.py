import json

from cipher_lab_plugins.direct_block.present64_frontier import report


def test_report_uses_saved_rounds_and_provenance() -> None:
    model = dict(accuracy=.5, bce=.693, ci_lo=.495, ci_hi=.505,
                 rows=4, per_bit_correct=[3, 1] + [2] * 62)
    sample = {'model': model, 'constant': {'accuracy': .499}}
    saved: dict[str, object] = dict(
        run_id='demo', status='SUCCEEDED', run_ref='data/demo/run.json',
        run_sha256='a' * 64, summary=dict(rounds={'2': dict(
            test={'r1': sample, 'r2': sample}, near_random=True)},
            elapsed_seconds=5., first_near_random_round=2, stop_reason='FIXED_MATRIX_COMPLETE'))
    files = report.report_files(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    markdown = files['report.md'].decode()
    page = files['index.html'].decode()
    assert '50.0000%' in markdown
    assert '3/4（75.0000%）' in markdown and '1/4（25.0000%）' in page
    assert '49.5000%' in page and 'class="flow"' in page and '严格回读' in page
    assert json.loads(files['source.json'])['run_sha256'] == 'a' * 64
