# SPDX-License-Identifier: Apache-2.0
"""OR-9b, engine half: streams served through the graphed runner on the CPU
(core's startup order, the stand-in graph driver) give the labels and frames
of step 2's buffered call, as the eager runner of step 3a does."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from parakeet_unified.test_serving_engine import (  # noqa: E402
    _audio,
    _reference,
    _run,
)
from support.parakeet_graph_env import build_graphed  # noqa: E402

from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (  # noqa: E402
    GEOMETRY_TABLE,
)

pytestmark = pytest.mark.engine

NARROW = GEOMETRY_TABLE.index((70, 1, 1))
WIDE = GEOMETRY_TABLE.index((70, 2, 2))
OTHER = GEOMETRY_TABLE.index((70, 7, 7))


def _streams():
    return {
        "a": (1, NARROW, _audio(1.6, 1)),
        "b": (2, WIDE, _audio(2.0, 2)),
        "c": (3, NARROW, _audio(1.2, 3)),
    }


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_graphed_streams_equal_the_buffered_call(
    tmp_path, monkeypatch, async_scheduling
):
    env = build_graphed(
        monkeypatch,
        tmp_path,
        keys={"captured_geometries": [NARROW, WIDE]},
        async_scheduling=async_scheduling,
    )
    env.core.startup(warmup=True)
    streams = _streams()
    served = _run(env, streams)
    for request, (_, geometry, audio) in streams.items():
        reference = _reference(env, audio, B.Geometry(*GEOMETRY_TABLE[geometry]))
        assert [s[0] for s in served[request]] == [r[0] for r in reference], request
        assert [s[1] for s in served[request]] == [r[1] for r in reference], request
    assert any(call[0] for calls in served.values() for call in calls)
    assert env.graphs.counters["eager-steps"] == 0
    assert env.graphs.counters["uncaptured-geometry"] == 0
    assert sum(env.graphs.replays.values()) > 0


def test_an_uncaptured_geometry_runs_eagerly_and_is_counted(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys={"captured_geometries": [NARROW]})
    env.core.startup(warmup=True)
    audio = _audio(1.5, 4)
    served = _run(env, {"a": (1, OTHER, audio)})["a"]
    reference = _reference(env, audio, B.Geometry(*GEOMETRY_TABLE[OTHER]))
    assert [s[0] for s in served] == [r[0] for r in reference]
    assert env.graphs.counters["uncaptured-geometry"] > 0


def test_the_replay_check_passes_on_the_stand_in_driver(tmp_path, monkeypatch):
    """OR-9d's worker code on the CPU: scratch cells recorded by the stand-in
    driver, the sequence run eagerly over one pool set and by replay over the
    other, every comparison made."""
    from support import parakeet_graph_checks as checks

    env = build_graphed(monkeypatch, tmp_path, keys={"captured_geometries": [WIDE]})
    env.core.startup(warmup=True)
    before = dict(env.graphs.counters), set(env.graphs._cells)
    # both sides run the same functions at the same padded sizes: bit for bit
    result = checks.replay_check(env.model)
    assert result["ok"], result["problems"]
    assert result["max_float_diff"] == 0.0
    # opted-in rows were compared: their confidence column is not all zero
    assert result["observed"]["confidence_abs_max"] > 0.0
    steps = {s["name"]: s for s in result["observed"]["steps"]}
    assert list(steps) == ["pad", "larger", "smaller", "fallback", "changed"]
    pad = steps["pad"]["groups"][0]
    assert pad[3] and pad[2] > pad[1]  # replayed above its row count
    assert sorted(g[3] for g in steps["fallback"]["groups"]) == [False, True]
    assert all(s["commit"][1] for s in steps.values())
    # the serving graphs are untouched: no counter moved, no cell changed
    assert (dict(env.graphs.counters), set(env.graphs._cells)) == before


def test_the_replay_check_notices_a_store_to_a_page_the_step_does_not_name(
    tmp_path, monkeypatch
):
    from support import parakeet_graph_checks as checks

    from vllm_nemotron_asr_streaming.parakeet_unified import graphs

    env = build_graphed(monkeypatch, tmp_path, keys={"captured_geometries": [WIDE]})
    env.core.startup(warmup=True)
    # a commit that stores one extra value into block 0 of a pool
    original = graphs.commit_call

    def storing(pools, buf, n):
        original(pools, buf, n)
        pools["counters"][0, 0] += 1

    monkeypatch.setattr(graphs, "commit_call", storing)
    result = checks.replay_check(env.model)
    assert not result["ok"]
    assert any("block 0" in p or "does not name" in p for p in result["problems"])


def test_the_step_history_records_rows_and_statuses(tmp_path, monkeypatch):
    from support import parakeet_graph_checks as checks

    env = build_graphed(
        monkeypatch,
        tmp_path,
        keys={"captured_geometries": [NARROW, WIDE]},
        async_scheduling=True,
    )
    env.core.startup(warmup=True)
    assert checks.install_history(env.model) is True
    assert checks.install_history(env.model) is True  # once
    _run(env, _streams())
    meta, status, state = env.model._history
    history = checks.read_history(env.model)
    assert history["overflow"] is False and history["steps"]
    for step, record in zip(history["steps"], env.graphs.dispatch, strict=True):
        assert step["step"] == record["step"]
        assert step["ring_slot"] == record["ring_slot"]
        assert all(row["status"] == 0 for row in step["rows"])
        assert all(row["generation"] >= 0 for row in step["rows"])
    names = {row["request"] for step in history["steps"] for row in step["rows"]}
    assert names == {"a", "b", "c"}
    assert {step["ring_slot"] for step in history["steps"]} == {0, 1}


def test_a_history_beyond_its_buffer_is_a_wrap(tmp_path, monkeypatch):
    from support import parakeet_graph_checks as checks

    monkeypatch.setattr(checks, "HISTORY_STEPS", 2)
    env = build_graphed(monkeypatch, tmp_path, keys={"captured_geometries": [NARROW]})
    env.core.startup(warmup=True)
    checks.install_history(env.model)
    _run(env, {"a": (1, NARROW, _audio(2.0, 1))})
    history = checks.read_history(env.model)
    assert history["overflow"] is True and len(history["steps"]) > 2
    verdict = checks.evaluate_failure_stream(history, "a")
    assert any("wrapped" in p for p in verdict["problems"])


@pytest.mark.parametrize("rejected", [False, True], ids=["live-row", "all-rejected"])
def test_views_that_do_not_fit_are_refused_before_any_slot_is_claimed(
    tmp_path, monkeypatch, rejected
):
    from parakeet_unified.test_serving_engine import _first, _step

    from vllm_nemotron_asr_streaming.parakeet_unified import graphs

    env = build_graphed(monkeypatch, tmp_path, keys={"captured_geometries": [OTHER]})
    env.core.startup(warmup=True)
    env.core.rebind_views()  # another address: the cells no longer fit
    item = _first(1, version=2) if rejected else _first(1)
    with pytest.raises(graphs.GraphError, match="do not fit"):
        _step(env, {"a": (1, 0, item)})
    assert env.model._slot_owners == {}  # no slot claimed, no page initialized
    assert env.graphs.counters["steps"] == 0


def test_the_eager_reference_runs_in_full_fp32(tmp_path):
    from parakeet_unified.test_serving_engine import _env

    flags = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision(),
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    try:
        _env(tmp_path)  # --enforce-eager: no graphs
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = flags[0]
        torch.backends.cudnn.allow_tf32 = flags[1]
        torch.set_float32_matmul_precision(flags[2])


def test_the_memory_report_names_the_measured_figures(tmp_path, monkeypatch):
    from support.txg_api import Sizing

    env = build_graphed(
        monkeypatch,
        tmp_path,
        keys={"captured_geometries": [OTHER]},
        sizing=Sizing.PROFILED,
        driver="fake-cuda",
    )
    assert env.graphs.memory_report()["profiling_ran"] is False
    env.core.startup()
    memory = env.graphs.memory_report()
    assert memory["profiling_ran"] is True
    assert memory["profiling_call_total"] > 0 and memory["serving_total"] > 0
    assert memory["margin_bytes"] > 0 and memory["margin_charge"] is not None
    assert memory["serving_excess"] == 0


def test_the_replay_check_feeds_speech_to_the_opted_in_streams(tmp_path, monkeypatch):
    """With an excerpt, the opted-in scratch streams (odd slots) read it, call
    after call, and the check requires their labels and confidence."""
    from support import parakeet_graph_checks as checks

    env = build_graphed(monkeypatch, tmp_path, keys={"captured_geometries": [WIDE]})
    env.core.startup(warmup=True)
    speech = torch.sin(torch.arange(16000 * 3) * 0.05) * 0.2
    seen: list[tuple[str, int, float]] = []
    real = checks._step_rows

    def spying(g, plan, streams=None, done=None):
        rows = real(g, plan, streams, done)
        for r in rows:
            seen.append((r.req, int(r.samples.numel()), float(r.samples.abs().max())))
        return rows

    monkeypatch.setattr(checks, "_step_rows", spying)
    result = checks.replay_check(env.model, atol=1e-6, speech=speech)
    assert result["ok"], result["problems"]
    assert result["observed"]["opted_labels"] > 0
    assert result["observed"]["confidence_abs_max"] > 0.0
    # an opted-in stream's rows are the excerpt (a sine of amplitude 0.2), an
    # even slot's are noise (0.1 scale, seeded): the two differ
    sine = [m for r, n, m in seen if r == "s1"]
    noise = [m for r, n, m in seen if r == "s2"]
    assert sine and all(abs(m - 0.2) < 0.01 for m in sine)
    assert noise and all(m > 0.21 or m < 0.19 for m in noise)
