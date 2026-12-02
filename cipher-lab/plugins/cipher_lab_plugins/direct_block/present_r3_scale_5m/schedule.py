"""Map fixed accounting windows onto a continuous shuffled panel."""
from __future__ import annotations

import numpy as np

from cipher_lab_plugins.direct_block.fit import BatchPanel, Floats, Indices, Labels, seeded_order


class WindowPanel:
    """Pass ``self.order`` as the order callback to ``fit_final``.

    One window is active at a time. Window boundaries leave the underlying
    shuffle stream in place, so the next window can resume a partial pass.
    """

    def __init__(self, panel: BatchPanel, window_rows: int, seed: int) -> None:
        panel_rows = len(panel)
        if not panel_rows or type(window_rows) is not int or window_rows <= 0:
            raise ValueError('panel and window must have positive row counts')
        self._panel = panel
        self._panel_rows = panel_rows
        self._window_rows = window_rows
        self._order_pass = seeded_order(panel_rows, seed)
        self._pass_index = -1
        self._permutation: Indices | None = None
        self._next_window = 0
        self._window_indices: Indices | None = None

    def __len__(self) -> int:
        return self._window_rows

    def order(self, window: int) -> Indices:
        """Activate the next zero-based window and return its local indices."""
        if type(window) is not int or window != self._next_window:
            raise ValueError('window order must be sequential and zero-based')

        self._window_indices = None
        indices = np.empty(self._window_rows, dtype=np.intp)
        offset = window * self._window_rows
        filled = 0
        while filled < self._window_rows:
            pass_index, start = divmod(offset + filled, self._panel_rows)
            if self._permutation is None or pass_index != self._pass_index:
                # Release the old permutation before allocating the next one.
                self._permutation = None
                self._permutation = self._order_pass(pass_index)
                self._pass_index = pass_index
            count = min(self._panel_rows - start, self._window_rows - filled)
            indices[filled:filled + count] = self._permutation[start:start + count]
            filled += count

        local = np.arange(self._window_rows, dtype=np.intp)
        self._window_indices = indices
        self._next_window += 1
        return local

    def batch(self, local_indices: Indices) -> tuple[Floats, Labels]:
        """Delegate a batch using the active window's underlying row indices."""
        if self._window_indices is None:
            raise ValueError('call order before requesting a batch')
        return self._panel.batch(self._window_indices[local_indices])
