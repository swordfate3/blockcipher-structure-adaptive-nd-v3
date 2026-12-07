"""Bind SKINNY label panels to the archived comparison's public identities."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..routed64_frontier import data as _routed
from . import config as _config

if TYPE_CHECKING:
    from cipher_lab.execution import Meter

# From summary.panel and summary.arms of the run pinned in config.
_KEY_SHA256 = {
    'skinny-r3-k01': 'e177c1d5eed592551ac7c3c1e9ff04ee115ae01b71a33420c90817122b4666e5',
    'skinny-r3-k02': '796c235a71c361be90f256decc195e835d29d740b9e77f3730bfb78ba7ade4ef',
}
_LABEL_SHA256 = {
    ('skinny-r3-k01', 'train'): 'c989c017ae44874217f5b431c31f70452313ce8aeff009103b52afcaa0fca9cd',
    ('skinny-r3-k01', 'test'): 'b1a56de7244751a2912811d6debe648b339e78c37314d51f419faa0dba491684',
    ('skinny-r3-k02', 'train'): '0f7922b6e6ee50a88be9427b5be77dca30f2d4440ede6512799b37359085d6bd',
    ('skinny-r3-k02', 'test'): '9711b5fe1730684080f28ac986e3a0156db04dd3897bad6fe0d4c05c0e9e927b',
}


def production(meter: Meter) -> _routed.Panels:
    """Open the shared label owner with the comparison's two pinned slots."""
    return _routed.production(meter, cells=_config.CELLS, key_sha256=_KEY_SHA256,
                              label_sha256=_LABEL_SHA256)


def gate(meter: Meter) -> None:
    """Check the single public SKINNY vector under the shared label meter."""
    _routed.gate(meter, cells=_config.CELLS)
