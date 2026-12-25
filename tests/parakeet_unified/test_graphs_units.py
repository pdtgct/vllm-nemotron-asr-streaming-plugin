# SPDX-License-Identifier: Apache-2.0
"""OR-9a: the group and commit functions the graphs record, against step 3a's
batched call.

A step runs through ``graphs.ParakeetGraphs.run_step`` with the stand-in graph
driver (whose replay calls the function a cell records over the same fixed
buffers), and the same rows run through ``batched.stage`` and
``batched.commit`` over a second pool. Labels, counts, statuses, values and
every page must agree; pad rows and block 0 are checked bit for bit."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from parakeet_unified.test_buffered_units import _model  # noqa: E402
from support import parakeet_graph_rig as R  # noqa: E402

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (  # noqa: E402
    ROW_STATUS_BURST_OVERFLOW,
    ROW_STATUS_ENVELOPE,
    ROW_STATUS_PLANNED_REJECTION,
    ROW_STATUS_ROLE_MISMATCH,
    ROW_STATUS_STREAM_FAILED,
)
from vllm_nemotron_asr_streaming.parakeet_unified import batched  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (  # noqa: E402
    GEOMETRY_TABLE,
)

pytestmark = pytest.mark.engine

NARROW = GEOMETRY_TABLE.index((70, 1, 1))
WIDE = GEOMETRY_TABLE.index((70, 2, 2))
G = {i: B.Geometry(*GEOMETRY_TABLE[i]) for i in (NARROW, WIDE)}


@pytest.fixture(scope="module")
def model():
    return _model()


def _audio(n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, generator=gen) * 0.1


def first(req, slot, geometry, seed, **kw) -> R.Row:
    n = G[geometry].first_call_samples
    return R.Row(req, slot, geometry, _audio(n, seed), **kw)


def later(req, slot, geometry, seed, **kw) -> R.Row:
    n = G[geometry].chunk_samples
    return R.Row(req, slot, geometry, _audio(n, seed), **kw)


def rig(model, **kw) -> R.Rig:
    r = R.Rig(model, captured=kw.pop("captured", (NARROW, WIDE)), **kw)
    r.install_cells()
    return r


def check(r: R.Rig, rows: list[R.Row]):
    """One step through both paths; the outputs, pages, dump rows and block 0
    agree."""
    zero = r.block_zero()
    out = r.step(rows)
    R.assert_outputs_equal(out)
    r.assert_pages_equal()
    for name, view in zero.items():
        assert torch.equal(r.pools[name][:1], view), f"block 0 of {name} changed"
    assert_dump_rows_zero(r)
    return out


def assert_dump_rows_zero(r: R.Rig) -> None:
    buf, p = r.graphs.buf, r.graphs.dims.rows
    for name in (
        "live slot window counters stamp h c last_label labels num_labels "
        "confidence frames status"
    ).split():
        dump = getattr(buf, name)[p:]
        assert not dump.any(), f"dump rows of {name} are not zero"


def test_a_group_replays_above_its_row_count(model):
    """Three rows replay the cell of size 4 and the commit of size 4: the pad
    row stores nothing, and every call equals the batched call over three."""
    r = rig(model)
    out = check(r, [first(f"s{i}", i + 1, WIDE, i) for i in range(3)])
    assert not out.got.failed.any()
    record = r.graphs.dispatch[-1]
    assert record["groups"][0]["rows"] == 3 and record["groups"][0]["size"] == 4
    assert record["commit"] == 4 and record["commit_replayed"]
    assert r.graphs.replays[(WIDE, 4)] == 1 and r.graphs.replays[("commit", 4)] == 1
    check(r, [later(f"s{i}", i + 1, WIDE, 10 + i) for i in range(3)])
    check(r, [later(f"s{i}", i + 1, WIDE, 20 + i, final=True) for i in range(3)])
    assert r.graphs.counters["eager-steps"] == 0


def test_a_pad_row_reads_the_first_step_row_and_stores_in_its_dump_row(model):
    r = rig(model)
    rows = [first("x", 1, WIDE, 1, planning_failed=True)] + [
        first(f"s{i}", i + 1, WIDE, i) for i in range(1, 4)
    ]
    out = check(r, rows)
    buf = r.graphs.buf
    # one live row failed at planning, three staged: size 4, no pad here
    assert int(out.got.status[0]) == ROW_STATUS_PLANNED_REJECTION
    # three rows of a geometry out of a four-row step with sizes (1, 2, 4)
    rows = [first("y", 1, WIDE, 5, planning_failed=True)] + [
        first(f"t{i}", i + 1, WIDE, i + 7) for i in range(1, 3)
    ]
    r2 = rig(model, sizes=(1, 4))
    check(r2, rows)
    buf = r2.graphs.buf
    n = 4
    # cell rows 0, 1 are step positions 1, 2; rows 2, 3 are pads that read step
    # position 0 (the planning-failed row, effective slot 0) and write dump rows
    assert buf.in_dst[:n].tolist() == [1, 2, 4 + 2, 4 + 3]
    assert buf.in_live[:n].tolist() == [True, True, False, False]
    assert buf.in_slot[:n].tolist() == [2, 3, 0, 0]
    del out


def test_two_geometries_in_one_step(model):
    r = rig(model)
    rows = [
        first("a", 1, NARROW, 1),
        first("b", 2, WIDE, 2),
        first("c", 3, NARROW, 3),
    ]
    check(r, rows)
    record = r.graphs.dispatch[-1]
    assert [(g["geometry"], g["rows"], g["size"]) for g in record["groups"]] == [
        (NARROW, 2, 2),
        (WIDE, 1, 1),
    ]
    assert record["commit"] == 4 and record["rows"] == 3
    rows = [
        later("a", 1, NARROW, 4),
        later("b", 2, WIDE, 5),
        later("c", 3, NARROW, 6, final=True),
    ]
    check(r, rows)


def test_fewer_rows_after_a_larger_step(model):
    """A step of two rows after a step of four: the commit at size 2 reads rows
    that hold live false from the fill, and rows 2, 3 stay as they were."""
    r = rig(model)
    check(r, [first(f"s{i}", i + 1, WIDE, i) for i in range(4)])
    out = check(r, [later("s0", 1, WIDE, 11), later("s1", 2, WIDE, 12)])
    assert r.graphs.dispatch[-1]["commit"] == 2
    assert not out.got.failed.any()
    # rows 2, 3 of the workspace hold no live row and slot 0 from the fill
    buf = r.graphs.buf
    assert not buf.live[2:4].any() and not buf.slot[2:4].any()
    # then three rows: the commit at 4 holds a fourth row that is not live
    check(r, [later(f"s{i}", i + 1, WIDE, 20 + i) for i in range(3)])
    assert r.graphs.dispatch[-1]["commit"] == 4
    assert not r.graphs.buf.live[3]


def test_a_narrower_geometry_after_a_wider_one_at_the_same_position(model):
    r = rig(model)
    check(r, [first("wide", 1, WIDE, 1)])
    check(r, [first("narrow", 2, NARROW, 2)])
    buf = r.graphs.buf
    # no column keeps the earlier step's values: every field is zero past the
    # narrower geometry's width
    assert not buf.window[0, G[NARROW].window_samples :].any()
    width = (G[NARROW].chunk + G[NARROW].right + 1) * model.cfg.max_symbols
    assert not buf.labels[0, width:].any() and not buf.confidence[0, width:].any()
    check(r, [later("wide", 1, WIDE, 3), later("narrow", 2, NARROW, 4)])


def test_a_planning_failed_row_whose_previous_slot_equals_a_live_rows(model):
    """The failed row's effective slot is 0, so it does not alias the live
    row that now holds its previous page."""
    r = rig(model)
    check(r, [first("old", 1, WIDE, 1), first("other", 2, WIDE, 2)])
    rows = [
        later("old", 1, WIDE, 3, planning_failed=True),
        later("new", 1, WIDE, 4),
        later("other", 2, WIDE, 5),
    ]
    out = check(r, rows)
    assert int(out.got.status[0]) == ROW_STATUS_PLANNED_REJECTION
    assert bool(out.got.failed[0]) and int(out.got.num_sampled[0]) == 0
    assert not out.got.failed[1:].any()


def test_a_device_failed_row_marks_only_its_page(model):
    r = rig(model)
    check(r, [first("a", 1, WIDE, 1), first("b", 2, WIDE, 2), first("c", 3, WIDE, 3)])
    before = {n: p[2].clone() for n, p in r.pools.items()}
    rows = [
        later("a", 1, WIDE, 4),
        later("b", 2, WIDE, 5, token=1024),  # not the stream carrier
        later("c", 3, WIDE, 6),
    ]
    out = check(r, rows)
    assert int(out.got.status[1]) & ROW_STATUS_ROLE_MISMATCH
    assert bool(out.got.failed[1]) and int(out.got.num_sampled[1]) == 0
    for name, pool in r.pools.items():
        want = before[name].clone()
        if name == "counters":
            want[B.FLAGS] |= batched.FLAG_FAILED
        assert torch.equal(pool[2], want), name
    # a later call of the failed stream fails with the stream-failed status
    out = check(r, [later("b", 2, WIDE, 7), later("a", 1, WIDE, 8)])
    assert int(out.got.status[0]) & ROW_STATUS_STREAM_FAILED
    assert not out.got.failed[1]


@pytest.mark.parametrize(
    "fault",
    [
        {"header_shift": 1.0},  # a header unlike the screened one
        {"tail": 0.5},  # a payload past the valid samples
    ],
)
def test_envelope_faults_fail_on_the_device(model, fault):
    r = rig(model)
    check(r, [first("a", 1, WIDE, 1), first("b", 2, WIDE, 2)])
    n = G[WIDE].chunk_samples
    bad = R.Row("a", 1, WIDE, _audio(n - 640, 4), valid=n - 640, **fault)
    if "header_shift" in fault:
        bad = later("a", 1, WIDE, 4, **fault)
    out = check(r, [bad, later("b", 2, WIDE, 5)])
    assert int(out.got.status[0]) & ROW_STATUS_ENVELOPE
    assert not out.got.failed[1]


def test_an_overflow_keeps_its_count_above_the_bound(model, monkeypatch):
    stage = batched.stage

    def forced(core, geometry, pools, slots, *args):
        staged = stage(core, geometry, pools, slots, *args)
        staged.num_labels = torch.where(
            slots == 1, torch.full_like(staged.num_labels, 300), staged.num_labels
        )
        return staged

    r = rig(model)
    check(r, [first("a", 1, WIDE, 1), first("b", 2, WIDE, 2)])
    monkeypatch.setattr(batched, "stage", forced)
    out = check(r, [later("a", 1, WIDE, 3), later("b", 2, WIDE, 4)])
    assert int(out.got.status[0]) & ROW_STATUS_BURST_OVERFLOW
    assert int(out.got.num_sampled[0]) == 300 and bool(out.got.failed[0])
    assert not out.got.labels[0].any() and not out.got.values[0].any()
    assert not out.got.failed[1]


def test_final_calls_run_padded_at_the_geometry_width(model):
    """A final call with fewer samples than a chunk, and an empty final call."""
    r = rig(model)
    check(r, [first(f"s{i}", i + 1, WIDE, i) for i in range(3)])
    n = G[WIDE].chunk_samples
    rows = [
        R.Row("s0", 1, WIDE, _audio(n // 2, 11), final=True),
        R.Row("s1", 2, WIDE, _audio(0, 12), final=True),
        later("s2", 3, WIDE, 13),
    ]
    out = check(r, rows)
    assert not out.got.failed.any()
    # input after the final unit fails
    out = check(r, [later("s0", 1, WIDE, 14), later("s2", 3, WIDE, 15)])
    assert int(out.got.status[0]) != 0 and int(out.got.status[1]) == 0


def test_confidence_is_reported_only_for_opted_in_rows(model):
    r = rig(model)
    out = check(
        r, [first("a", 1, WIDE, 1, opt=True), first("b", 2, WIDE, 2, opt=False)]
    )
    assert not out.got.values[1, :, 0].any()


def test_an_uncaptured_geometry_runs_eagerly_beside_a_replayed_group(model):
    r = rig(model, captured=(WIDE,))
    out = check(r, [first("a", 1, NARROW, 1), first("b", 2, WIDE, 2)])
    assert not out.got.failed.any()
    assert r.graphs.counters["uncaptured-geometry"] == 1
    groups = r.graphs.dispatch[-1]["groups"]
    assert [(g["geometry"], g["replayed"]) for g in groups] == [
        (NARROW, False),
        (WIDE, True),
    ]
    assert r.graphs.dispatch[-1]["commit_replayed"]
    check(r, [later("a", 1, NARROW, 3), later("b", 2, WIDE, 4)])
    assert r.graphs.counters["uncaptured-geometry"] == 2


def test_the_eager_path_runs_the_same_functions_at_the_real_size(model):
    """``--enforce-eager``: no padding, no cells, one commit over the rows."""
    r = R.Rig(model, arm=None, sizes=())
    check(r, [first(f"s{i}", i + 1, WIDE, i) for i in range(3)])
    record = r.graphs.dispatch[-1]
    assert record["groups"][0]["size"] == 3 and record["commit"] == 3
    assert not record["commit_replayed"]
    assert r.graphs.counters["eager-steps"] == 1


def test_the_dispatch_record_names_each_request_and_its_generation(model):
    r = rig(model)
    rows = [first("a", 1, WIDE, 1, generation=7), first("b", 2, WIDE, 2, generation=9)]
    check(r, rows)
    record = r.graphs.dispatch[-1]
    assert record["groups"][0]["requests"] == [("a", 7), ("b", 9)]
    assert record["ring_slot"] == 0 and record["step"] == 0


def test_the_stamp_constants_are_built_once_and_stage_is_unchanged(model):
    """``stage`` with a prebuilt stamp equals ``stage`` without one."""
    pools, _ = _pools(model, 3)
    g = G[WIDE]
    samples = _audio(g.first_call_samples, 1).repeat(2, 1)
    args = (
        model,
        g,
        pools,
        torch.tensor([1, 2]),
        samples,
        torch.tensor([g.first_call_samples] * 2),
        torch.tensor([False, False]),
    )
    a = batched.stage(*args)
    b = batched.stage(*args, torch.tensor(g.as_context()))
    for name in ("window", "counters", "stamp", "labels", "num_labels", "status"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


def _pools(model, blocks):
    return R.make_pools(model.cfg, blocks), None
