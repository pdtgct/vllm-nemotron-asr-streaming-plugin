# SPDX-License-Identifier: Apache-2.0
"""Failure containment (TXG-FAIL-001 to TXG-FAIL-010).

Specs that hold with transaction graphs on or off run on CPU with the option
off (``build_off``, the ``--enforce-eager`` harness) and, where replay
matters, on CUDA with it on. Latch and delivery behaviour with the option on
runs on CPU through the fake-capture seam: a fake cell's replay computes
nothing, so those tests read only whether the step raised, latched,
launched or fell back, never its outputs.

A transaction-validation rejection is made by a stream's later unit whose
scheduled token is not the stream carrier (the device carrier check rejects
it with ``ROW_STATUS_ROLE_MISMATCH``). A planning-failed row is a whole-file
request (it fails with the refusal), a stream's first unit at another
geometry (SESS-MODEL-002), or a row that schedules more than one token
(REG-STATE-014; ``support.txg_steps``).

A failed request reaches core through the model state's
``take_failed_requests`` (REG-MS-003, REG-MS-004), which ``t.FailSpy``
records, and through its failure flag in the step's output ring slot; core
then ends it with finish reason ``error`` once (REG-MS-005, the ``gpu`` tier;
``tests/registration/test_input_driven.py``). A rejected row's pages are
compared with the pages as the step's fresh-page initialization
(REG-STATE-010) left them (``t.slots_at_step_start``): preservation starts
after initialization.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from support import model_harness as h
from support import txg_api as api
from support import txg_steps as steps
from support import txgcap_harness as t

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
    BOOK_FAILURE_MARK,
    ROW_STATUS_PLANNED_REJECTION,
    ROW_STATUS_ROLE_MISMATCH,
    ROW_STATUS_STREAM_FAILED,
)

pytestmark = pytest.mark.engine

TESTS = Path(__file__).resolve().parents[1]


def ready_off(env, capacity=8):
    env.runner.profile_run(core_embeds=False)
    bindings = env.runner.bind_pool(
        h.real_bindings(h.model_spec(env.model), capacity=capacity)
    )
    return bindings


def step(env, *new, cached=(), handles=None, **kw):
    if handles is None:
        handles = {r.req_id: i + 1 for i, r in enumerate(new)}
    return env.runner.real_step(
        h.scheduler_output(new=tuple(new), cached=cached, handles=handles, **kw)
    )


def planning_failed(env, kind, req_id):
    if kind == "file-geometry":
        return t.file_item(env, req_id, geometry=t.foreign_geometry(env))
    if kind == "file-malformed":
        return t.file_item(env, req_id, n_samples=4000, header_samples=3999)
    if kind == "stream-geometry":
        return t.stream_unit(env, req_id, geometry=t.foreign_geometry(env))
    raise AssertionError(kind)


PLANNING_FAILURES = ["file-geometry", "file-malformed", "stream-geometry"]


def non_carrier_unit(env, req_id, *, sequence):
    """A later unit whose scheduled token is not the stream carrier (the EOS
    token), with a well-formed envelope: it fails on the device with
    ``ROW_STATUS_ROLE_MISMATCH`` (REG-STATE-015)."""
    return h.new_request(
        req_id,
        int(env.config.eos_token_id),
        audio=h.stream_envelope(geometry=env.geometry, sequence=sequence),
        identifier=f"uuid-{req_id}-{sequence}",
    )


def slot_rows(env, rows):
    """The first ``rows`` rows of the latest real step's output ring slot."""
    slot = env.state._ring.sampled_slot()
    return {
        "labels": slot.labels[:rows].clone(),
        "values": slot.values[:rows].clone(),
        "num_sampled": slot.num_sampled[:rows].clone(),
        "failed": slot.failed[:rows].clone(),
        "status": slot.status[:rows].clone(),
    }


def assert_rejected_rows(env, rows):
    """Each of the first ``rows`` rows of the latest step's output slot is the
    rejected-row output: labels 0, values 0, count 0, failed, and exactly the
    planned-rejection status (TXG-MASK-006)."""
    out = slot_rows(env, rows)
    assert not out["labels"].any() and not out["values"].any(), out
    assert not out["num_sampled"].any(), out
    assert bool(out["failed"].all()), out
    assert out["status"].tolist() == [ROW_STATUS_PLANNED_REJECTION] * rows, out


def pages(env, block):
    """Every component pool's page of ``block``, copied."""
    from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
        project_nemotron_state_pools,
    )

    pools = project_nemotron_state_pools(
        env.model._persistent_state_layer.component_pools,
        env.model._state_spec,
        n_layers=int(env.config.n_layers),
    )
    out = {}
    for name in pools.__dataclass_fields__:
        value = getattr(pools, name)
        if isinstance(value, torch.Tensor):
            out[name] = value[block].clone()
        elif isinstance(value, (list, tuple)):
            for index, pool in enumerate(value):
                out[f"{name}.{index}"] = pool[block].clone()
    return out


# ---------------------------------------------------------------------------
# Per-row rejections (on or off)


# @spec TXG-FAIL-001
def test_a_rejected_row_keeps_its_pages_while_the_others_commit(off_cpu):
    """The rejected row's pages stay as they were at the step's start, except
    the failure mark it writes, while the other row commits; its request
    alone fails (through the failure flag its ring row carries), the step
    neither raises nor latches, and the stream's later rows fail on the
    mark."""
    env = off_cpu()
    ready_off(env)
    step(env, t.stream_unit(env, "good"), t.stream_unit(env, "bad"))
    before = {slot: pages(env, slot) for slot in (1, 2)}
    step(
        env,
        t.stream_unit(env, "good", sequence=1),
        non_carrier_unit(env, "bad", sequence=1),
    )
    statuses, failed = env.runner.commit_log[-1]
    # the intended outcome first: good accepted, bad rejected by the carrier
    # check
    assert statuses["good"] == 0, statuses
    assert statuses["bad"] & ROW_STATUS_ROLE_MISMATCH, statuses
    assert failed == {"bad"}, failed
    after = pages(env, 2)
    for name, page in before[2].items():
        if name == "replay_book":
            continue
        assert torch.equal(page, after[name]), f"the rejected row stored {name}"
    mark = after["replay_book"].clone()
    assert int(mark[BOOK_FAILURE_MARK]) & ROW_STATUS_ROLE_MISMATCH
    mark[BOOK_FAILURE_MARK] = before[2]["replay_book"][BOOK_FAILURE_MARK]
    assert torch.equal(mark, before[2]["replay_book"]), "more than the mark changed"
    committed = pages(env, 1)
    assert any(not torch.equal(before[1][k], v) for k, v in committed.items()), (
        "the good row did not commit"
    )
    # no latch, and the failed stream fails on its mark from then on
    step(
        env,
        t.stream_unit(env, "good", sequence=2),
        t.stream_unit(env, "bad", sequence=2),
    )
    statuses, _ = env.runner.commit_log[-1]
    assert statuses["good"] == 0 and statuses["bad"] & ROW_STATUS_STREAM_FAILED


# @spec TXG-FAIL-007
def test_step_outputs_do_not_depend_on_scratch_left_by_an_earlier_step(off_cpu):
    first = off_cpu()
    ready_off(first)
    step(first, t.stream_unit(first, "a"), t.stream_unit(first, "b"))
    step(first, t.stream_unit(first, "y"), handles={"y": 3})
    after = slot_rows(first, 1)
    fresh = off_cpu()
    ready_off(fresh)
    step(fresh, t.stream_unit(fresh, "y"), handles={"y": 3})
    alone = slot_rows(fresh, 1)
    for field, value in after.items():
        assert torch.equal(value, alone[field]), (
            f"an earlier step's scratch leaked: {field}"
        )
    assert torch.equal(
        h.slot_bytes(first.runner.bindings, 3), h.slot_bytes(fresh.runner.bindings, 3)
    )


# ---------------------------------------------------------------------------
# Planning-failed rows and the all-failed bypass (on or off)


@pytest.mark.parametrize("kind", PLANNING_FAILURES)
# @spec TXG-FAIL-008, TXG-MASK-006
def test_planning_failed_rows_fail_from_the_planning_failed_set(off_cpu, kind):
    """A planning-failed row fails through ``take_failed_requests`` and its
    ring failure flag, and its fresh page stays as the fresh-page
    initialization left it."""
    env = off_cpu()
    bindings = ready_off(env)
    fails = t.FailSpy(env.state)
    before = t.slots_at_step_start(env, (2,))
    step(env, t.stream_unit(env, "good"), planning_failed(env, kind, "bad"))
    assert fails.failed == {"bad"}, fails.calls
    assert env.runner.commit_log[-1][1] == {"bad"}
    out = slot_rows(env, 2)
    assert out["status"].tolist()[1] == ROW_STATUS_PLANNED_REJECTION, out
    assert out["failed"].tolist() == [False, True], out
    assert torch.equal(h.slot_bytes(bindings, 2), before[2]), (
        "the failed row's pages changed"
    )


@pytest.mark.parametrize("kind", PLANNING_FAILURES)
# @spec TXG-FAIL-008
def test_planning_failed_rows_fail_once_through_take_failed_requests(off_cpu, kind):
    env = off_cpu()
    ready_off(env)
    fails = t.FailSpy(env.state)
    step(env, t.stream_unit(env, "good"), planning_failed(env, kind, "bad"))
    assert fails.failed == {"bad"}, fails.calls
    assert fails.take() is None, "take_failed_requests did not clear its record"


@pytest.mark.parametrize("kind", PLANNING_FAILURES)
# @spec TXG-FAIL-009
def test_an_all_failed_step_runs_no_transaction_and_returns_rejected_rows(
    off_cpu, kind
):
    env = off_cpu()
    ready_off(env)
    fails = t.FailSpy(env.state)
    advances = len(env.advance.calls)
    hidden, _ = step(
        env,
        planning_failed(env, kind, "b1"),
        planning_failed(env, kind, "b2"),
        handles={"b1": 3, "b2": 4},
    )
    assert len(env.advance.calls) == advances, "an all-failed step ran the transaction"
    assert hidden.shape[0] == 2
    assert_rejected_rows(env, 2)
    assert fails.failed == {"b1", "b2"}, fails.calls


# @spec TXG-FAIL-009, TXG-TXN-010
def test_an_all_failed_step_returns_the_rejected_row_output_at_every_row(off_cpu):
    """An all-failed step whose rows schedule one, two and one tokens writes
    the rejected-row output at each of its three step positions, in the
    runner's order, and runs no transaction; every request fails alone."""
    env = off_cpu(max_num_seqs=3)
    ready_off(env)
    fails = t.FailSpy(env.state)
    fails.take()
    advances = len(env.advance.calls)
    wide = steps.with_tokens(
        t.stream_unit(env, "b2"), int(env.config.audio_chunk_token_id)
    )
    hidden, _ = steps.token_step(
        env.runner,
        planning_failed(env, "file-malformed", "b1"),
        wide,
        planning_failed(env, "stream-geometry", "b3"),
        counts={"b2": 2},
        handles={"b1": 3, "b2": 4, "b3": 5},
    )
    assert len(env.advance.calls) == advances, "an all-failed step ran the transaction"
    assert hidden.shape[0] == 4, "one forward-return element per scheduled token"
    assert_rejected_rows(env, 3)
    assert fails.failed == {"b1", "b2", "b3"}, fails.calls


# @spec TXG-FAIL-009
def test_an_all_failed_step_launches_nothing_with_the_option_on(on_cpu, monkeypatch):
    run = on_cpu(n=2)
    env, core = run.env, run.core
    core.startup()
    calls = []
    t.wrap_execute(monkeypatch, env.model, lambda call: calls.append(1) or call())
    fails = t.FailSpy(env.state)
    histogram = dict(api.binding_of(env.model)._histogram)
    replays, advances = env.fake.replay_count, len(env.advance.calls)
    core.step(planning_failed(env, "file-malformed", "b1"))
    assert calls == [], "an all-failed step called execute"
    assert env.fake.replay_count == replays and len(env.advance.calls) == advances
    assert fails.failed == {"b1"}
    assert_rejected_rows(env, 1)
    after = api.binding_of(env.model)._histogram
    assert after.get(0, 0) == histogram.get(0, 0) + 1, "the bypass is one K = 0 entry"


# ---------------------------------------------------------------------------
# Worker-fatal failures and the latch (option on)


def latch_by_fault(env, core):
    """Run a covered step (a CHUNK row beside a planning-failed row) whose
    one launch fails; return the error."""
    fake = env.fake
    fake.fail["replay"] = fake.replay_count
    return h.call_with(
        core.step,
        t.stream_unit(env, "s1"),
        planning_failed(env, "stream-geometry", "f1"),
    )


# @spec TXG-FAIL-002
def test_a_failure_from_the_first_launch_on_latches(on_cpu):
    run = on_cpu(n=2)
    env, core = run.env, run.core
    core.startup()
    replays, advances = env.fake.replay_count, len(env.advance.calls)
    error = latch_by_fault(env, core)
    assert error is not None, "the failure did not propagate"
    launched = env.fake.replay_count - replays
    assert launched == 1, f"{launched} launches: a launch was retried or skipped"
    assert len(env.advance.calls) == advances, "the step fell back"
    later = h.call_with(core.step, t.stream_unit(env, "s2"), handles={"s2": 3})
    assert later is not None and t.FRESH_ENGINE.search(t.text(later)), later


# @spec TXG-FAIL-003
def test_a_latched_binding_refuses_every_later_step(on_cpu):
    run = on_cpu(n=2, max_num_seqs=3)
    env, core = run.env, run.core
    core.startup()
    assert latch_by_fault(env, core) is not None
    replays, advances = env.fake.replay_count, len(env.advance.calls)
    shapes = [
        [t.stream_unit(env, "a")],  # would be covered
        [t.stream_unit(env, f"k{i}") for i in range(3)],  # would fall back (K > N)
    ]
    # Each request takes a slot no earlier request holds (the latching step
    # holds 1 and 2): core refuses a held slot at the same generation before
    # the model runs.
    slots = iter(range(3, 3 + sum(len(rows) for rows in shapes)))
    for rows in shapes:
        handles = {r.req_id: next(slots) for r in rows}
        error = h.call_with(core.step, *rows, handles=handles)
        assert error is not None and t.FRESH_ENGINE.search(t.text(error)), error
        assert "transaction graphs failed" in t.text(error).lower(), t.text(error)
    assert env.fake.replay_count == replays, "a latched binding launched a cell"
    assert len(env.advance.calls) == advances, (
        "a latched binding ran the option-off path"
    )


# @spec TXG-FAIL-005
def test_a_launched_step_completes_and_its_stream_can_finish(on_cpu):
    run = on_cpu(n=2)
    env, core = run.env, run.core
    core.startup()
    fails = t.FailSpy(env.state)
    replays = env.fake.replay_count
    core.step(t.stream_unit(env, "s1"))
    assert env.fake.replay_count == replays + 1, "the covered step launched no cell"
    assert fails.failed == set()
    # the request is aborted: core finishes it and fences its slot next step
    env.runner.real_step(
        h.scheduler_output(finished=("s1",), cleanup={"s1": 1}, handles={})
    )
    assert fails.failed == set()


# @spec TXG-FAIL-010
def test_the_latch_is_checked_before_the_all_failed_bypass(on_cpu):
    run = on_cpu(n=2)
    env, core = run.env, run.core
    core.startup()
    assert latch_by_fault(env, core) is not None
    error = h.call_with(
        core.step, planning_failed(env, "file-malformed", "b1"), handles={"b1": 4}
    )
    assert error is not None and t.FRESH_ENGINE.search(t.text(error)), (
        "an all-failed step completed on a latched worker"
    )
    # a cleanup-only step still completes
    env.runner.real_step(
        h.scheduler_output(finished=("s1",), cleanup={"s1": 1}, handles={})
    )


# ---------------------------------------------------------------------------
# CUDA


def off_engine(on_cuda):
    """``B_hook``: the same CUDA configuration with the option absent."""
    return on_cuda(n=2).option_off()


def schedule(env):
    """Covered steps interleaved: each later input of a stream is a new
    request with its request ID (core delivers one input per stream per
    step); the second stream joins at the second step."""
    return [
        dict(new=(t.stream_unit(env, "s1"),), handles={"s1": 1}),
        dict(
            new=(t.stream_unit(env, "s1", sequence=1), t.stream_unit(env, "s2")),
            handles={"s1": 1, "s2": 2},
        ),
        dict(
            new=(
                t.stream_unit(env, "s1", sequence=2),
                t.stream_unit(env, "s2", sequence=1),
            ),
            handles={"s1": 1, "s2": 2},
        ),
        dict(new=(t.stream_unit(env, "s2", sequence=2),), handles={"s2": 2}),
    ]


def run_schedule(env):
    env.core.startup()
    outputs = []
    for item in schedule(env):
        env.core.step(*item["new"], handles=item["handles"])
        outputs.append(slot_rows(env, len(item["new"])))
    return (
        outputs,
        [dict(s) for s, _ in env.runner.commit_log],
        h.pool_tensor(env.runner.bindings).clone(),
    )


@pytest.mark.gpu
# @spec TXG-FAIL-006, TXG-FAIL-007
def test_interleaved_replays_equal_the_option_off_engine_cuda(on_cuda):
    on_outputs, on_status, on_pool = run_schedule(on_cuda(n=2))
    off_outputs, off_status, off_pool = run_schedule(off_engine(on_cuda))
    for a, b in zip(on_outputs, off_outputs, strict=True):
        for field, value in a.items():
            assert torch.equal(value, b[field]), (
                f"a replayed step read an intermediate across replays: {field}"
            )
    assert on_status == off_status
    assert torch.equal(on_pool, off_pool)


@pytest.mark.gpu
# @spec TXG-FAIL-001
def test_a_rejected_row_under_replay_keeps_its_pages_cuda(on_cuda):
    env = on_cuda(n=2)
    core = env.core
    core.startup()
    bindings = core.serving_bindings
    fails = t.FailSpy(env.state)
    core.step(t.stream_unit(env, "good"), t.stream_unit(env, "bad"))
    before = {slot: h.slot_bytes(bindings, slot).clone() for slot in (1, 2)}
    core.step(
        t.stream_unit(env, "good", sequence=1),
        non_carrier_unit(env, "bad", sequence=1),
    )
    statuses, _ = env.runner.commit_log[-1]
    assert statuses.get("good", 0) == 0 and statuses.get("bad", 0) != 0
    # only the failure mark (a book slot) differs on the rejected row's page
    changed = (h.slot_bytes(bindings, 2) != before[2]).nonzero().numel()
    assert 0 < changed <= 8, "the rejected row stored more than its failure mark"
    assert not torch.equal(h.slot_bytes(bindings, 1), before[1])
    assert fails.failed == set(), "a device-rejected row fails through its ring flag"
    core.step(t.stream_unit(env, "next"), handles={"next": 3})


FAULT_SCRIPT = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    import pytest
    import torch
    from support import txg_gpu as g
    from support import txgcap_harness as t
    from support.distributed import single_process_distributed

    tmp = Path(sys.argv[1])
    with pytest.MonkeyPatch.context() as mp, single_process_distributed(
        tmp / "dist", "nccl"
    ):
        env = g.build_option_on(tmp, n=2, startup=False, monkeypatch=mp)
        core = env.core
        core.startup()
        launches = []
        original = torch.cuda.CUDAGraph.replay

        def replay(self):
            launches.append(1)
            original(self)
            index = torch.tensor([1 << 40], device="cuda")
            torch.zeros(1, device="cuda")[index]  # asynchronous device fault

        mp.setattr(torch.cuda.CUDAGraph, "replay", replay)
        advances = len(env.advance.calls)
        try:
            core.step(t.stream_unit(env, "s1"))
        except Exception as error:  # noqa: BLE001
            print("PROPAGATED", type(error).__name__)
        else:
            print("SWALLOWED")
        print("LAUNCHES", len(launches))
        print("FALLBACKS", len(env.advance.calls) - advances)
    """
)


@pytest.mark.gpu
# @spec TXG-FAIL-004
def test_an_asynchronous_device_fault_propagates_without_retry_or_fallback(tmp_path):
    script = tmp_path / "fault_scenario.py"
    script.write_text(FAULT_SCRIPT)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(TESTS), *filter(None, [env.get("PYTHONPATH")])]
    )
    env["CUDA_LAUNCH_BLOCKING"] = "0"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    out = result.stdout
    assert "PROPAGATED" in out, out + result.stderr[-4000:]
    assert "LAUNCHES 1" in out, out
    assert "FALLBACKS 0" in out, out
