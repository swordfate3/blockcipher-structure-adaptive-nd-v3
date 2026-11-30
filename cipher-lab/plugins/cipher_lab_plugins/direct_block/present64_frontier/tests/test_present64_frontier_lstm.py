from cipher_lab_plugins.direct_block.present64_frontier import cli, lstm_cli


def test_frozen_entries() -> None:
    old = ['check', '--config', 'configs/direct-block-present64-frontier.json']
    new = ['check', '--config', 'configs/direct-block-present64-lstm.json']
    assert cli.main(new) == lstm_cli.main(old) == 2
    assert lstm_cli.main(new) == 0


def test_saved_lstm_report() -> None:
    from cipher_lab_plugins.direct_block.present64_frontier import config, report

    files = report.report_files(dict(run_id='fixture', run_ref='fixture', run_sha256='0' * 64,
                                     summary=dict(rounds={}, first_near_random_round=None,
                                                  elapsed_seconds=0, method=config.LSTM_METHOD,
                                                  stop_reason='POSITIVE_CONTROL_FAILED')))
    for name in ('index.html', 'report.md'):
        assert files[name].count(b'LSTM') >= 2
        assert b'Shared-M' not in files[name]


def test_seeded_model() -> None:
    import torch
    from cipher_lab_plugins.direct_block.cube_compare.lstm64 import DirectLSTM64

    state = torch.get_rng_state()
    model = lstm_cli.build(71)
    assert isinstance(model, DirectLSTM64)
    assert torch.equal(model.head.weight, lstm_cli.build(71).head.weight)
    assert torch.equal(state, torch.get_rng_state())
