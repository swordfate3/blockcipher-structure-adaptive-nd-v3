"""Literal public scalar aggregates extracted from the received historical run.json.

Source: runs/received/innovation2-aes128-routed-lstm-20261209/work/data/
innovation2-aes128-routed-lstm-20261209/run.json. File bytes independently hashed
1bed073588ff603aac72e874935a29118780746256d0ce0c020ad58f096d8aea.
No checkpoint decoding, forward, label generation or metric recomputation.
Historical intervals retain their original family=8, not the new family=2.
"""
from __future__ import annotations

from copy import deepcopy

_REFERENCE: dict[str, object] = {
    'run_id': 'innovation2-aes128-routed-lstm-20261209',
    'run_sha256': '1bed073588ff603aac72e874935a29118780746256d0ce0c020ad58f096d8aea',
    'slot': 'r1-k01',
    'checkpoint_sha256': '96be2c6432e34420254b1f3ea564f32363de4b480fc4903cde771cfe13488ce9',
    'key_batch_sha256': '7bd9f2b4723d206e55b8160aac4602c1c432eeedaccc970fdef4f6950b0f5de2',
    'plaintext_sha256': {
        'train': 'd557f2753fea14b90b4fd9767e2c1359f1c84fd38e543d223ac7c3a403193765',
        'dev': '97f197aa2af705978bd441f12cfba3af28723fb0628a73cd4ada8c63ea696de6',
        'test': '367c62a90a4c4ffef5073ca9e54362f1fa1cf5c9d0714b67f9d76b37b9d34a19',
    },
    'online_first': {'epoch': 1, 'step': 512, 'train_bce': 0.693192453822121},
    'online_last': {'epoch': 20, 'step': 10240, 'train_bce': 0.6931424289941788},
    'dev': {
        'model': {'rows': 8192, 'correct_bits': 524813, 'total_bits': 1048576,
                  'accuracy': 0.5005006790161133, 'correct_blocks': 0, 'block_accuracy': 0.0,
                  'bce': 0.6931651518913877,
                  'ci_lo': 0.4817371406163756, 'ci_hi': 0.5192642174158509},
        'constant': {'rows': 8192, 'correct_bits': 524643, 'total_bits': 1048576,
                     'accuracy': 0.5003385543823242, 'correct_blocks': 0, 'block_accuracy': 0.0,
                     'bce': 0.693151206191412},
        'bce_gain': -1.3945699975703718e-05,
    },
    'test': {
        'model': {'rows': 65536, 'correct_bits': 4193454, 'total_bits': 8388608,
                  'accuracy': 0.49989867210388184, 'correct_blocks': 0, 'block_accuracy': 0.0,
                  'bce': 0.6931721334283643,
                  'ci_lo': 0.49326475948312754, 'ci_hi': 0.5065325847246361},
        'constant': {'rows': 65536, 'correct_bits': 4197356, 'total_bits': 8388608,
                     'accuracy': 0.500363826751709, 'correct_blocks': 0, 'block_accuracy': 0.0,
                     'bce': 0.6931502375374106},
        'bce_gain': -2.189589095369371e-05,
    },
}


def public_reference() -> dict[str, object]:
    """Return only a detached copy of the explicitly extracted saved evidence."""
    return deepcopy(_REFERENCE)
