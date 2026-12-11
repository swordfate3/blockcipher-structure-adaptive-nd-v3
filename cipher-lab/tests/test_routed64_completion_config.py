"""Fixed completion recipe: stdlib-only, 28 new fits, no runtime secrets."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cipher_lab_plugins.direct_block.routed64_completion import config, geometry


def test_exact_matrix_counts_and_parameter_geometry() -> None:
    ciphers = ('simon', 'skinny', 'speck', 'simeck', 'cham')
    rounds = {c: (1, 2) if i < 3 else (1, 2, 3, 4) for i, c in enumerate(ciphers)}
    cells = {f'{c}-r{r}-k{k:02d}': (c, r, k)
             for c in ciphers for r in rounds[c] for k in (1, 2)}
    assert config.CIPHERS == ciphers and config.NEW_ROUNDS == rounds
    assert config.KEYS == (1, 2) and config.CELLS == cells
    assert config.SLOTS == tuple(cells) and len(config.SLOTS) == 28
    assert config.PARAMETERS == {(c, r): geometry.parameter_count(c, r)
                                 for c in ciphers for r in rounds[c]}
    assert config.steps_per_epoch() == 2098
    assert config.TRAIN_ROWS % config.BATCH_SIZE == 38
    assert config.CAPS == dict(real_blocks=16515242, null_words=0,
                               optimizer_updates=5874400, forward_rows=1469841408)
    assert config.counts() == dict.fromkeys(config.CAPS, 0)
    assert config.counts(1, kat=True, train_panels=1, test_panels=1, predictions=1) == {
        'real_blocks': 589994, 'null_words': 0, 'optimizer_updates': 209800,
        'forward_rows': 52494336,
    }
    assert (config.EPOCHS, config.BATCH_SIZE, config.INIT_SEED, config.ORDER_SEED,
            config.WIDTH) == (100, 250, 73, 20261201, 64)
    assert config.WALL_SECONDS == config.CPU_SECONDS == 172800
    assert (config.RSS_BYTES, config.OUTPUT_BYTES, config.CHECKPOINT_BYTES) == (
        8589934592, 2147483648, 67108864)


def test_frozen_json_matches_recipe_and_public_identities() -> None:
    path = Path(__file__).parents[1] / 'configs/direct-block-routed64-completion.json'
    recipe = config.recipe()
    assert json.loads(path.read_text()) == recipe
    assert recipe['method'] == 'direct-block-routed64-completion-v1'
    assert recipe['run_id'] == 'innovation2-routed64-prediction-completion-20261211'
    assert config.SOURCE_PIN_ENV == 'ROUTED64_COMPLETION_SOURCE_SHA256'
    assert recipe['key_archives'] == {
        'routed64-v1': {'bytes': 80, 'sha256':
                       '9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6'},
        'simeck-cham-v1': {'bytes': 64, 'format': 'simeck-cham-2x2x16-v1'},
    }
    assert recipe['encoding'] == geometry.ENCODING
    assert recipe['model_identity'] == geometry.MODEL_IDENTITY
    assert recipe['wiring_sha256'] == {c: geometry.wiring_sha(c) for c in config.CIPHERS}
    assert recipe['r1_readout'] == 'head(hidden[-1]); no residual or projection'
    assert recipe['panel'] == {
        'encoding': 'SHAKE_LE64', 'seed': 20261204, 'disjoint': True,
        'train_domain': 'cipher-lab/routed64-frontier/train/v1',
        'test_domain': 'cipher-lab/routed64-frontier/test/v1',
        'train_plaintext_sha256':
        'e2fc03fa9bd4dfb5cbf0572977c039f52e9ae5ce376236491e9d23afd03255d8',
        'test_plaintext_sha256':
        'f7f7390e1d8ae7716575f855ec8459f42f428d26f81d373da6266a022979dc1e',
    }
    assert recipe['future_nd_suffix_rounds'] == dict(simon=13, skinny=8, speck=8,
                                                   simeck=16, cham=25)
    assert recipe['future_nd_authorized'] is False
    assert recipe['optimizer'] == dict(name='RMSprop', lr=.001, alpha=.9, eps=1e-7,
                                       weight_decay=0., momentum=0., centered=False,
                                       foreach=False)
    assert recipe['tail_batch_rows'] == 38 and recipe['retry_count'] == 0
    assert recipe['kat_real_blocks'] == 170
    assert 'path' not in json.dumps(recipe).lower()
    assert 'label_sha' not in json.dumps(recipe).lower()
    recipe['slots'] = []
    assert len(config.recipe()['slots']) == 28  # type: ignore[arg-type]


def test_completion_gpu_free_threshold_is_24000_mib_not_legacy_16_gib() -> None:
    path = Path(__file__).parents[1] / 'configs/direct-block-routed64-completion.json'
    assert config.GPU_FREE_BYTES == 24000 * 2**20 == 25165824000
    assert config.recipe()['gpu_free_bytes_min'] == 25165824000
    assert json.loads(path.read_text())['gpu_free_bytes_min'] == 25165824000


def test_work_summary_compatibility() -> None:
    actual = {'attempted_forward_rows': 31, 'completed_forward_rows': 20}
    arms = {'a': {'fit_attempted': True, 'fit_completed': True},
            'b': {'fit_attempted': True, 'fit_completed': False}}
    assert config.work_summary(actual, arms, test_forwards={'attempted': 3, 'completed': 2}) == {
        'dev_selections': 0, 'attempted_fits': 2, 'completed_fits': 1,
        'attempted_train_presentations': 28, 'completed_train_presentations': 18,
        'attempted_test_forward_rows': 3, 'completed_test_forward_rows': 2,
    }


def test_import_recipe_without_site_numpy_torch_or_secrets() -> None:
    script = '''
import importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'numpy') or fullname.endswith('.model'):
            raise AssertionError('heavy import: ' + fullname)
sys.meta_path.insert(0, Guard())
from cipher_lab_plugins.direct_block.routed64_completion import config
assert len(config.recipe()['slots']) == 28
assert not any(n in sys.modules for n in ('torch', 'numpy'))
'''
    child = subprocess.run([sys.executable, '-B', '-S', '-c', script], check=False,
                           capture_output=True, text=True, timeout=15)
    assert (child.returncode, child.stdout, child.stderr) == (0, '', '')
