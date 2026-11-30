"""Lifecycle with tiny artificial panels, no real engine or cipher."""
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.typing import NDArray


@pytest.mark.parametrize('scenario', ['matrix', 'control', 'reload_fault'])
def test_cycle(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    from cipher_lab_plugins.direct_block.present64_frontier import config, training

    for name in ('TRAIN', 'DEV', 'TEST', 'BATCH'):
        monkeypatch.setattr(config, name, 2)
    monkeypatch.setattr(training, '_check_counts', lambda *args: None)
    events: list[tuple[int, str]] = []

    class Panel:
        labels = np.zeros((2, 64), dtype=np.uint8)

        def digest(self) -> str:
            return '0' * 64

        def __len__(self) -> int:
            return 2

        def batch(self, at: NDArray[np.intp]) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
            return self.labels[at].astype(np.float32), self.labels[at]

    def panel(depth: int, repeat: int, split: str) -> Panel:
        events.append((depth, split))
        if split == 'test':
            assert events.count((depth, 'reload')) == 2
        return Panel()

    def make(depth: int, slot: str, arm: dict[str, object], seed: int) -> Any:
        assert seed == (71, 73)[int(slot[-1]) - 1]
        return SimpleNamespace(depth=depth, predict=lambda x: x)

    def fit(train: object, dev: object, engine: Any, order: object, slot: str,
            arm: dict[str, object], summary: object, settings: Any,
            *args: object, **kwargs: object) -> tuple[str, str]:
        assert settings.epochs == 8
        events.append((engine.depth, 'fit'))
        arm.update(epochs_completed=8, stop_reason='EPOCH_CEILING', selected={'epoch': 1})
        return f'model/{slot}.pt', 'a' * 64

    def reload(engine: Any, *args: object, **kwargs: object) -> None:
        assert events.count((engine.depth, 'fit')) == 2
        if scenario == 'reload_fault' and (engine.depth, 'reload') in events:
            raise ValueError('reload fault')
        events.append((engine.depth, 'reload'))

    monkeypatch.setattr(training, 'fit', fit)
    monkeypatch.setattr(training, 'reload_best', reload)
    metrics = SimpleNamespace(
        score=lambda *args: {'marker': 1}, constant_score=lambda *args: {},
        positive=lambda scores: len(scores) == 2 and scenario != 'control',
        near_random=lambda scores: scenario == 'control' or events[-1][0] in (2, 4))
    meter, store = Mock(), Mock()
    summary: dict[str, object] = {}
    store.current_source_identity.return_value = store.source_snapshot.return_value = {}
    saved: dict[str, object] = {}
    store.write_snapshot.side_effect = lambda doc: saved.update(deepcopy(doc), status='RUNNING')

    def run() -> None:
        training.run(meter, store, summary, gate=Mock(), make=make, metrics=metrics,
                     make_panels=lambda _: SimpleNamespace(panel=panel),
                     read_snapshot=lambda: saved)

    if scenario == 'reload_fault':
        with pytest.raises(ValueError, match='reload fault'):
            run()
        assert not any(kind == 'test' for _, kind in events)
        store.finalize.assert_not_called()
        return
    run()
    rows = cast('dict[str, Any]', summary['rounds'])
    last = 7 if scenario == 'matrix' else 1
    assert list(rows) == [str(i) for i in range(1, last + 1)]
    assert summary['last_completed_round'] == last
    assert summary['matrix_completed'] is (scenario == 'matrix')
    assert summary['phase'] == ('COMPLETE' if scenario == 'matrix' else 'CONTROL_STOP')
    assert summary['first_near_random_round'] == (2 if scenario == 'matrix' else None)
    assert summary['stop_reason'] == ('FIXED_MATRIX_COMPLETE' if scenario == 'matrix'
                                      else 'POSITIVE_CONTROL_FAILED')
    for result in rows.values():
        assert set(result['test']) == {'r1', 'r2'}
        assert all('selected' in arm for arm in result['arms'].values())
    store.finalize.assert_called_once()
