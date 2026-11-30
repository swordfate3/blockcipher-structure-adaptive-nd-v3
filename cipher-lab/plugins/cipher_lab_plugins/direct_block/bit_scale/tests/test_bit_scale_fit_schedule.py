from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import FitSettings, Floats, Indices, Labels, fit


@pytest.mark.parametrize('steps', [(), (0,), (True,), (2, 1), (1, 1), [1]])
def test_invalid_steps(steps: object) -> None:
    with pytest.raises(ValueError):
        FitSettings(1, 2, 32, dev_steps=cast(tuple[int, ...], steps))


def test_schedule_and_tail() -> None:
    class Panel:
        def __len__(self) -> int:
            return 7

        def batch(self, at: Indices) -> tuple[Floats, Labels]:
            return np.zeros(len(at), np.float32), np.zeros(len(at), np.uint8)

    arm: dict[str, Any] = {}
    engine, meter, store = Mock(), Mock(), Mock()
    store.current_source_identity.return_value = store.source_snapshot.return_value
    engine.train_forward.return_value = lambda _: 0.
    engine.predict.side_effect = lambda x: x
    engine.dump.return_value = b'best'
    def order(_: int) -> Indices:
        return np.arange(7, dtype=np.intp)

    summary: dict[str, object] = {}
    args = Panel(), Panel(), engine, order, 'stub', arm, summary
    for steps in [(2, 3), (2, 4)]:
        settings = FitSettings(1, 2, 32, allow_partial_batch=True, dev_steps=steps)
        if steps[-1] == 3:
            with pytest.raises(ValueError):
                fit(*args, settings, meter, store)
            engine.train_forward.assert_not_called()
        else:
            fit(*args, settings, meter, store)
    assert [len(call.args[0]) for call in engine.train_forward.call_args_list] == [2, 2, 2, 1]
    assert [point['step'] for point in arm['dev']] == [2, 4]
    assert arm['selected']['step'] == 2
    store.write_model.assert_called_once()
