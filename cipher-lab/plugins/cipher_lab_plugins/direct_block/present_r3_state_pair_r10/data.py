"""Replay the saved synthetic R3 state pairs with a bounded R10 continuation."""
from __future__ import annotations

from types import MappingProxyType

import numpy as np

from cipher_lab.ciphers import present_prefix
from cipher_lab.ciphers.present_resume10 import resume_r3_to_r10
from cipher_lab.execution import Meter

from ..present_r3_r7_screen import data as screen
from ..present_r3_state_pair_r7 import data as r7
from ..present_w3_10 import data as w3_data

StatePairingError = r7.StatePairingError

# panel_audit from the saved innovation2-present-r3-state-pair-r7-20261209 run.json.
# Aggregate SHA-256: 388a9b2150036b45e37b2a3e650e51b8992070b7db9afa5b8563bfc06c778b09
_ANCHOR_SHA256 = MappingProxyType({
    'train': 'd71c366f6f78e2416d43eb7ec4ac775183cca1e3438bfb6f8d5ac40108286c21',
    'dev': 'd84f3bd8ce7f4a60081f41b19628b1bb1c55d677b7bc0ea690c2051103c60805',
    'test': '72689eff7d921df79097c7c1a1bed0ceae2c3f1bac87bfdf57a56b79b4d3ea3b',
})
_MASK_SHA256 = MappingProxyType({
    'train': '77f8cf2eefd77f532505a12b5043d2308b68f8b6def06ef1433e7e619b8908fe',
    'dev': '1f97d42f6265df30f55c2f37b801c71bc3d51c7d5fe779f11690e0dac2bd63cf',
    'test': 'c3fdc96357ae725fb4e30a249d699f3353cdf088b615deee0ddff04be252c12a',
})
_STATE_PAIR_SHA256 = MappingProxyType({
    'train': MappingProxyType({
        'true': 'cb9f6f1688baeebff1c1784ba065af65bf812c8209e53637e5616a87f58c0cb1',
        'predicted': '62bb508a9a432518b0c83ae7a1c78847d82f3a009a56da4c54a1847ccfe2b6e4',
    }),
    'dev': MappingProxyType({
        'true': 'd181766a8ded603c3c2e6eea6fa47da1c2c6fd33fc10d249050f20d2154d8649',
    }),
    'test': MappingProxyType({
        'true': '71caac2f6b8f24cda7b39d9c190e63a3007e0e3f92d75f65e0ce5b66775649a5',
    }),
})
_PUBLIC_KEY = (0x03020100, 0x07060504, 0x0B0A)
_PUBLIC_POINTS = (0x0123456789ABCDEF, 0xFEDCBA9876543210)
# Frozen, independently derived with present.encrypt_many at rounds 3 and 10.
_PUBLIC_PREFIXES = ((0x2ED3BE554B0603AB, 0x7EE4F9552C5B36D7),
                    (0xD041B82500EA3737, 0x35FB6686946957A2))


def _resume(meter: Meter, work: dict[str, int], states: r7.Words, key: r7.Key) -> r7.Words:
    # Keep the shared trainer's ledger name even though the output is now C10.
    unit = 'resumed_r7_blocks'
    flat = states.reshape(-1)
    outputs = np.empty(len(flat), dtype=np.uint64)
    chunk_rows = screen._CHUNK_ROWS
    for start in range(0, len(flat), chunk_rows):
        end = min(start + chunk_rows, len(flat))
        snapshot = flat[start:end].tobytes()
        chunk = np.frombuffer(snapshot, dtype=np.uint64)
        rows, layout = len(chunk), (chunk.shape, chunk.dtype, chunk.strides)
        screen._attempt(meter, work, unit, 'real_blocks', rows)
        result = resume_r3_to_r10(chunk, key)
        if (type(result) is not np.ndarray or result.dtype != np.uint64
                or result.shape != (rows,) or not result.flags.c_contiguous
                or np.shares_memory(result, states) or np.shares_memory(result, flat)
                or np.shares_memory(result, chunk) or np.shares_memory(result, outputs)
                or (chunk.shape, chunk.dtype, chunk.strides) != layout
                or chunk.tobytes() != snapshot):
            raise ValueError('invalid resumed ten-round response')
        screen._complete(meter, work, unit, 'real_blocks', rows)
        outputs[start:end] = result
    return outputs


def production(meter: Meter, work: dict[str, int]) -> screen.Panels:
    """Use the original sampler and verify each split at its one-shot claim."""
    return r7.production(meter, work, r10=r7.R10Edge(
        _resume, _ANCHOR_SHA256, _MASK_SHA256, _STATE_PAIR_SHA256))


def gate(meter: Meter) -> None:
    """Run the inherited 18-block gate, four public prefixes, and two resumes."""
    w3_data.gate(meter)
    points = np.array(_PUBLIC_POINTS, dtype=np.uint64)
    expected = np.array(_PUBLIC_PREFIXES, dtype=np.uint64)
    meter.reserve('real_blocks', 4)
    direct = present_prefix.encrypt_prefixes(points, _PUBLIC_KEY, (3, 10))
    if (type(direct) is not np.ndarray or direct.dtype != np.uint64
            or direct.shape != (2, 2) or not direct.flags.c_contiguous
            or np.shares_memory(direct, points) or points.shape != (2,)
            or points.dtype != np.uint64 or tuple(points.tolist()) != _PUBLIC_POINTS
            or not np.array_equal(direct, expected)):
        raise ValueError('public three-and-ten-round batch gate')
    meter.complete('real_blocks', 4)

    states = np.frombuffer(direct[:, 0].tobytes(), dtype=np.uint64)
    meter.reserve('real_blocks', 2)
    resumed = resume_r3_to_r10(states, _PUBLIC_KEY)
    if (type(resumed) is not np.ndarray or resumed.dtype != np.uint64
            or resumed.shape != (2,) or not resumed.flags.c_contiguous
            or np.shares_memory(resumed, states) or np.shares_memory(resumed, direct)
            or states.dtype != np.uint64 or not np.array_equal(states, expected[:, 0])
            or not np.array_equal(resumed, direct[:, 1])):
        raise ValueError('public resumed ten-round gate')
    meter.complete('real_blocks', 2)
    meter.check()
