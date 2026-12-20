# SPDX-License-Identifier: Apache-2.0
"""Contents of the tier 5 qualification record (TXG-QUAL-019, -020).

The preregistered A40 run writes its record as JSON; these checks read it
from ``TXG_QUALIFICATION_RECORD`` and are skipped when it is unset. The
record holds, under ``"capture_record"``, the tier 5 run's capture record
(the reader's ``capture_record``) and, under ``"first_run"``, the first A40
run's records keyed ``"<lookahead>,<N>"``, each naming its KV-cache sizing,
a fixed ``--num-gpu-blocks-override``, and that core's graph-memory estimate
was enabled.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from support import txgcap_qual as q
from support.txg_api import Sizing


@pytest.fixture
def qualification_record():
    path = os.environ.get("TXG_QUALIFICATION_RECORD")
    if not path:
        pytest.skip("TXG_QUALIFICATION_RECORD not set")
    return json.loads(Path(path).read_text())


# @spec TXG-QUAL-019
def test_the_tier5_run_reports_every_capture_figure(qualification_record):
    missing = q.missing_capture_figures(qualification_record["capture_record"])
    assert missing == [], missing


# @spec TXG-QUAL-020
def test_the_first_a40_run_records_both_captures_at_each_n_and_geometry(
    qualification_record,
):
    runs = {
        tuple(int(v) for v in key.split(",")): value
        for key, value in qualification_record["first_run"].items()
    }
    missing = q.missing_first_run_figures(runs)
    assert missing == [], missing


# @spec TXG-QUAL-019, TXG-QUAL-020
def test_the_record_checks_name_what_is_missing():
    """The checks themselves, on a hand-made record (CPU)."""
    figures = {
        "call_total": 1,
        "transaction_total": 1,
        "kind_totals": {"chunk": 1},
        "cells": [{"growth": 1}],
        "transient_peak": 1,
        "capture_seconds": 1.0,
    }
    assert q.missing_capture_figures({"profiling": figures, "serving": figures}) == []
    assert q.missing_capture_figures({"profiling": figures}) != []
    run = {
        "max_num_seqs": 64,
        "kv_cache_sizing": Sizing.BLOCK_COUNT,
        "estimate_enabled": True,
        "profiling": figures,
        "serving": figures,
        "margin_bytes": 1,
        "margin_charge": 1,
        "absorbed_rounding": 0,
    }
    runs = {(3, n): _with_cells(run, n) for n in (32, 64)}
    assert q.missing_first_run_figures(runs) == []
    del runs[(3, 64)]
    assert q.missing_first_run_figures(runs) == ["run lookahead=3 N=64"]


# @spec TXG-QUAL-020
def test_the_first_a40_run_is_under_a_fixed_override_with_the_estimate():
    """A run at core's default sizing, or with the estimate disabled, has no
    profiling capture to record and is reported."""
    figures = {
        "call_total": 1,
        "transaction_total": 1,
        "kind_totals": {"chunk": 1},
        "cells": [{"growth": 1}],
        "transient_peak": 1,
        "capture_seconds": 1.0,
    }
    run = {
        "max_num_seqs": 64,
        "kv_cache_sizing": Sizing.BLOCK_COUNT,
        "estimate_enabled": True,
        "profiling": figures,
        "serving": figures,
        "margin_bytes": 1,
        "margin_charge": 1,
        "absorbed_rounding": 0,
    }
    runs = {(3, n): _with_cells(run, n) for n in (32, 64)}
    runs[(3, 32)]["kv_cache_sizing"] = Sizing.EXTENSIBLE
    runs[(3, 64)]["estimate_enabled"] = False
    missing = q.missing_first_run_figures(runs)
    assert missing == [
        "run lookahead=3 N=32: a fixed --num-gpu-blocks-override",
        "run lookahead=3 N=64: core's graph-memory estimate",
    ], missing


def _cells(n: int) -> list[dict[str, int]]:
    """One cell per count, N down to 1, as the capture records them."""
    return [{"count": c, "growth": 1} for c in range(n, 0, -1)]


def _with_cells(run: dict, n: int) -> dict:
    """``run`` with each capture's cells set to the population of ``n``."""
    return {
        **run,
        "profiling": {**run["profiling"], "cells": _cells(n)},
        "serving": {**run["serving"], "cells": _cells(n)},
    }


# @spec TXG-QUAL-019, TXG-QUAL-020
def test_the_record_checks_require_each_cells_growth():
    """Both checks report a capture whose cells are absent, empty, not
    mappings, or lack a measured growth; the first-run check also reports
    a capture whose counts are not 1 to N, each once (CPU)."""
    figures = {
        "call_total": 1,
        "transaction_total": 1,
        "kind_totals": {"chunk": 1},
        "transient_peak": 1,
        "capture_seconds": 1.0,
    }
    run = {
        "max_num_seqs": 64,
        "kv_cache_sizing": Sizing.BLOCK_COUNT,
        "estimate_enabled": True,
        "profiling": figures,
        "serving": figures,
        "margin_bytes": 1,
        "margin_charge": 1,
        "absorbed_rounding": 0,
    }
    good = {(3, n): _with_cells(run, n) for n in (32, 64)}
    assert q.missing_first_run_figures(good) == []

    def cells_of(n: int, capture: str, cells: list) -> dict:
        r = _with_cells(run, n)
        r[capture] = {**r[capture], "cells": cells}
        return r

    unmeasured = _cells(32)
    unmeasured[5] = {"count": 27, "growth": None}
    one_short = _cells(64)[:-1]
    duplicate = _cells(64)[:-1] + [{"count": 2, "growth": 1}]
    runs = {
        (3, 32): {
            **cells_of(32, "serving", unmeasured),
            "profiling": figures,
        },
        (3, 64): cells_of(64, "profiling", one_short),
    }
    assert q.missing_first_run_figures(runs) == [
        "lookahead=3 N=32 profiling.cells",
        "lookahead=3 N=32 serving.cells[].growth",
        "lookahead=3 N=64 profiling.cells (counts 1 to 64, each once)",
    ]
    runs = {
        (3, 32): cells_of(32, "serving", []),
        (3, 64): cells_of(64, "serving", duplicate),
    }
    assert q.missing_first_run_figures(runs) == [
        "lookahead=3 N=32 serving.cells (none recorded)",
        "lookahead=3 N=64 serving.cells (counts 1 to 64, each once)",
    ]

    empty = dict(figures, cells=[])
    partial = dict(figures, cells=[{"growth": 1}, {"call": 2}])
    null = dict(figures, cells=[{"growth": None}])
    not_mapping = dict(figures, cells=["growth"])
    assert q.missing_capture_figures({"profiling": empty, "serving": partial}) == [
        "profiling.cells (none recorded)",
        "serving.cells[].growth",
    ]
    assert q.missing_capture_figures({"profiling": null, "serving": not_mapping}) == [
        "profiling.cells[].growth",
        "serving.cells[].growth",
    ]
    negative = dict(figures, cells=[{"growth": -4096}, {"growth": 0}])
    assert q.missing_capture_figures({"profiling": negative, "serving": negative}) == []
