"""Read-only public CLI check in a clean interpreter."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks


def test_fixed_check() -> None:
    lab = Path(__file__).resolve().parents[5]
    code = '''
import sys
from cipher_lab_plugins.direct_block.present64_frontier.cli import main
args = ['--config','configs/direct-block-present64-frontier.json']
assert main(['check', *args]) == 0
assert main(['check', '--config', 'configs/innovation1-present-card-fresh-1m.json']) == 2
assert not {'torch','numpy'} & sys.modules.keys()
'''
    out = subprocess.run([sys.executable, '-B', '-c', code], cwd=lab, check=True,
                         env={**os.environ, 'PYTHONPATH': os.pathsep.join(('src', 'plugins'))},
                         capture_output=True, text=True)
    recipe = json.loads(out.stdout)['recipe']
    assert recipe['rounds'] == list(range(1, 8))
    assert len(set(recipe['slots'])) == 14
    assert recipe['wall_seconds'] == 3600
    assert recipe['count_caps'] == dict(real_blocks=1204240, null_words=0,
                                        optimizer_updates=14336, forward_rows=3211264)


def test_run_delegates_to_common_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.direct_block.present64_frontier import cli, config

    root = Path('test-artificial-root')
    policy = Policy(2, 3600, 14400, '2099-01-01T00:00:00Z',
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES,
                    **config.CAPS)
    clocks = Clocks()

    def owner(path: Path, run_id: str, recipe: dict[str, object], chosen: Policy,
              time: Clocks, **bindings: object) -> int:
        assert (path, run_id, recipe, chosen, time) == (
            root, 'test', config.recipe(), policy, clocks)
        assert bindings['slots'] == config.SLOTS
        callbacks = ('source_identity', 'device', 'execute', 'report')
        assert all(callable(bindings[key]) for key in callbacks)
        return 37

    monkeypatch.setattr(cli, '_run_owned', owner, raising=False)
    assert cli._run(root, 'test', config.recipe(), policy, clocks) == 37
