# SPDX-License-Identifier: Apache-2.0
"""The step arena's row list (TXG-EXEC-009), on CPU row plans.
The arena's device contents and upload are in ``test_exec_gpu.py``."""

from __future__ import annotations

import pytest
from support import txg_api as api


# @spec TXG-EXEC-009
@pytest.mark.parametrize(
    "spec",
    ["c", "o", "cocoo", "oocc", "ccxoc", "xxc", "cccooo", "ococococ"],
)
def test_the_arena_lists_the_live_chunk_rows_in_ascending_step_position(
    plan_builder, spec
):
    plan = plan_builder(spec)
    rows = api.arena_rows(plan)
    assert rows == [i for i, ch in enumerate(spec) if ch == "c"]


# @spec TXG-EXEC-009, TXG-COV-010
def test_planning_failed_rows_are_not_listed(plan_builder):
    """A row that failed at planning takes the rejected-row select at its
    step position (the arena's rejection mask), not a place in the arena."""
    assert api.arena_rows(plan_builder("xcx")) == [1]
    assert api.arena_rows(plan_builder("xx")) == []


# @spec TXG-EXEC-009, TXG-COV-010
def test_a_row_bound_chunk_that_failed_at_planning_is_not_listed(plan_builder):
    from support.txg_fakes import with_planned_rejection

    plan = with_planned_rejection(plan_builder("ccc"), [True, False, True])
    assert api.arena_rows(plan) == [1]
