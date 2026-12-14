# SPDX-License-Identifier: Apache-2.0
"""A test-only injection of planning failures (TXG-QUAL-005, TXG-EQ-004).

On input-driven streams every row of a plugin-packed workload is a CHUNK row,
so the qualification workloads ``Q`` and ``M`` hold no row that fails at
planning unless one is injected. :class:`PlanningFaultInjector` wraps one
model state's row screening (``NemotronASRModelState._screen_rows``) and fails
at planning the rows the driver names for the next step, exactly as a fault
of the row's own request does (REG-STATE-015): the row stays at its step
position with its planned-rejection bit set, joins no CHUNK bucket, commits
nothing, and its request alone fails.

The injection is off unless a test builds it: only code under ``tests``
imports this module, and the plugin package reads no serve option,
environment variable or ``extra_args`` field that reaches it
(``tests/transaction_graph/test_qualification_driver.py`` checks this). An
installed injector fails nothing until :meth:`fail_next` names rows.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import Any


class PlanningFaultInjector:
    """Fails at planning the rows :meth:`fail_next` names, on every step
    whose batch holds them, until :meth:`clear`. ``injected`` records each
    step's injected rows, once per input batch."""

    def __init__(self, state: Any) -> None:
        self.state = state
        self.injected: list[frozenset[str]] = []
        self._pending: frozenset[str] = frozenset()
        self._installed = False
        self._last_batch: Any = None
        self._own: Any = None

    def install(self) -> PlanningFaultInjector:
        """Wrap the model state's row screening (an instance attribute, so
        the class and every other model state are untouched)."""
        if self._installed:
            return self
        #: The instance's own attribute, if any, which uninstall restores.
        self._own = vars(self.state).get("_screen_rows")
        real = self.state._screen_rows

        def screen(input_batch: Any, scheduled_encoder_inputs: Any) -> Any:
            return self._screen(real, input_batch, scheduled_encoder_inputs)

        self.state._screen_rows = screen
        self._installed = True
        return self

    def uninstall(self) -> None:
        if self._installed:
            if self._own is None:
                del self.state._screen_rows
            else:
                self.state._screen_rows = self._own
            self._installed = False

    def fail_next(self, req_ids: Iterable[str]) -> None:
        """Fail ``req_ids`` at planning on the next step that schedules
        them."""
        self._pending = frozenset(req_ids)

    def clear(self) -> None:
        self._pending = frozenset()

    def _screen(self, real: Any, input_batch: Any, scheduled: Any) -> Any:
        screen = real(input_batch, scheduled)
        if screen is None or not self._pending:
            return screen
        chosen = self._pending & frozenset(input_batch.req_ids)
        if not chosen:
            return screen
        if input_batch is not self._last_batch:
            # The screening runs at prepare_inputs_embeds and, for another
            # batch object, again at prepare_inputs: record a step once.
            self._last_batch = input_batch
            self.injected.append(chosen)
        return dataclasses.replace(
            screen,
            failed=screen.failed | chosen,
            headers={r: h for r, h in screen.headers.items() if r not in chosen},
        )
