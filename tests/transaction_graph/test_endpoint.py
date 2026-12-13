# SPDX-License-Identifier: Apache-2.0
"""Endpoint arguments and endpoint-policy rows (TXG-COV-012, TXG-CELL-001,
TXG-CELL-004, TXG-EXEC-005).

The forward gives every transaction of a real step the endpoint book pool and
the EOU token, with transaction graphs on or off, so ``B_hook`` is unchanged:
its transaction always runs with ``endpoint_enabled`` true. A row's endpoint
policy is a per-row input in the step arena, so a step whose rows carry a
policy replays its cell, which runs the endpoint decision exactly as the
graphs-off transaction does. The model has no forced-EOU path: a row whose
scheduled token is the bare EOU token fails alone (PORT-SEG-004).

* Cell body: a step of policy rows, with endpoint books primed to fire,
  equals the option-off transaction of the same plan bit for bit.
* Full-forward comparison: one schedule runs through the model's forward on
  an option-on engine whose cells compute (``support.txg_eager``) and on
  ``B_hook``; every step's outputs, statuses and every byte of the state pool,
  the endpoint pages included, are equal, and the option-on arm records no
  fallback. The schedule holds a bare EOU row and a policy row.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest
import torch
from support import model_harness as h
from support import txg_api as api
from support import txg_eager as eager
from support import txg_transaction as tx
from support import txgcap_harness as t

pytestmark = pytest.mark.engine

CC = ("chunk", False, False)
CF = ("chunk", True, False)
OC = ("other", False, False)


# ---------------------------------------------------------------------------
# The arena and the signature


# @spec TXG-EXEC-005
def test_the_arena_holds_the_endpoint_vectors_of_its_rows(on_cpu, monkeypatch):
    """Each section holds, with the other per-row vectors, the endpoint mode,
    threshold and residue frames of its rows in ascending step position."""
    graph = api.graph_module()
    advance = api.advance_module()
    run = on_cpu(n=3, max_num_seqs=3)
    steps = eager.build_covered(monkeypatch, run)
    env, binding = steps.env, steps.cells.binding
    fixtures = [env.accepted(c) for c in (OC, CC, CF, OC)][:3]
    step = env.compose(fixtures, endpoint=True)
    plan = dataclasses.replace(
        step.plan,
        endpoint_threshold_frames=torch.tensor([5, 6, 7]),
        endpoint_residue_frames=torch.tensor([1, 2, 3]),
        execution_tier=env.model._decode_graph_binding.execution_tier(2),
    )
    kwargs = env.kwargs
    prepared = advance.prepare_model_rows(
        env.core,
        step.input_ids,
        step.inputs_embeds,
        plan,
        resident=advance.resident_layout(**step.pools.kwargs()),
        decode_resolver=kwargs["decode_resolver"],
        eou_token_id=kwargs["eou_token_id"],
        encoder_transition=kwargs["encoder_transition"],
        bucket_transition=kwargs.get("bucket_transition"),
        graph_covers_decode=kwargs["graph_covers_decode"],
        file_carrier_id=kwargs["file_carrier_id"],
        continuation_id=kwargs["continuation_id"],
    )
    chunk, echo = (torch.tensor(p, dtype=torch.int64) for p in api.arena_rows(plan))
    assert (chunk.tolist(), echo.tolist()) == ([1, 2], [0])
    host = torch.full_like(binding._hosts[0], -9)
    with torch.inference_mode():
        binding._pack_arena(prepared, chunk, echo, host)
    n = binding.n
    for section, positions in ((0, chunk), (1, echo)):
        for field, source in (
            (graph.F_ENDPOINT_MODE, plan.endpoint_mode),
            (graph.F_ENDPOINT_THRESHOLD, plan.endpoint_threshold_frames),
            (graph.F_ENDPOINT_RESIDUE, plan.endpoint_residue_frames),
            (graph.F_POSITION, torch.arange(3)),
        ):
            stored = host[section, field * n : field * n + len(positions)]
            assert stored.tolist() == source.index_select(0, positions).tolist(), (
                section,
                field,
            )


def signature_fields(cell) -> dict:
    return dict(cell.signature)


# @spec TXG-CELL-001, TXG-CELL-004
def test_every_cell_is_captured_with_the_endpoint_arguments(on_cpu):
    run = on_cpu(n=2)
    env, core = run.env, run.core
    core.startup()
    binding = api.binding_of(env.model)
    assert len(binding.cells) == 2 * env.n
    for key, cell in binding.cells.items():
        fields = signature_fields(cell)
        assert fields["endpoint_enabled"] is True, key
        # A row's policy is an arena input, not a signature field.
        assert "endpoint_policy" not in fields and "forced_eou" not in fields
        # The emission adapter, the evidence-capture flag and, for a chunk
        # cell, the bucket transition are part of the signature.
        assert "adapter" in fields and fields["capture"] is False, key
        assert ("bucket_transition" in fields) == (key[1] == api.CHUNK), key
    # The capture's transactions received the endpoint book pool: the cells'
    # signatures list it with the other projected resident-pool views.
    pools = signature_fields(next(iter(binding.cells.values())))["pools"]
    views = t.state_layer_of(env).component_pools
    assert "endpoint.history" not in views
    book = views["endpoint.book.run"]
    assert book.data_ptr() in {entry[0] for entry in pools}, "no endpoint pool"


# @spec TXG-COV-012, TXG-CELL-001, TXG-CELL-002
@pytest.mark.parametrize("threshold", [0, 1, 2])
def test_policy_rows_replay_their_cells_bit_for_bit(on_cpu, monkeypatch, threshold):
    """A covered step whose rows carry an endpoint policy, with each
    continuing row's endpoint book primed at the firing count and a label
    seen, replays its cells, records no fallback, and equals the option-off
    transaction of the same plan in rows, statuses, progress and every page,
    the endpoint book included."""
    from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
        BOOK_HAS_LABEL,
        BOOK_RUN,
        TRAILING_BLANK_MARGIN,
    )

    run = on_cpu(n=3, max_num_seqs=3)
    steps = eager.build_covered(monkeypatch, run)
    env = steps.env
    cap = threshold + TRAILING_BLANK_MARGIN
    cont = env.accepted(CC)

    def primed(embed):
        step = env.compose(
            [cont.but(embed=embed), env.accepted(OC), env.accepted(CF)], endpoint=True
        )
        n = len(step.plan.request_ids)
        plan = dataclasses.replace(
            step.plan, endpoint_threshold_frames=torch.full((n,), threshold)
        )
        step = dataclasses.replace(step, plan=plan)
        book = step.pools.tensors["endpoint_book_pool"]
        assert book.shape[1] == 2, book.shape
        book[1, BOOK_RUN] = cap
        book[1, BOOK_HAS_LABEL] = 1
        return step

    def fired(pools):
        return pools.tensors["endpoint_book_pool"][1].tolist() == [cap, 0]

    # The test model's weights are not trained and emit a label on every
    # frame, so bias its joint toward blank, in both arms: every frame of the
    # unit is then blank, and the primed row must fire.
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import Joint

    joints = [m for m in env.model.modules() if isinstance(m, Joint)]
    assert joints, "the model has no joint"
    for joint in joints:
        final = joint.joint_net[-1]
        bias = final.bias.detach().clone()
        bias[-1] += 1.0e4
        monkeypatch.setattr(
            final, "bias", torch.nn.Parameter(bias, requires_grad=False)
        )
    step = primed(cont.embed)
    assert fired(env.run(step).pools), "the primed row did not fire graphs-off"
    plan = step.plan
    assert bool((plan.endpoint_mode[plan.is_chunk] == 1).all())
    before = dict(t.counter(run.env, "fallbacks"))
    assert steps.compare(step) == []
    assert dict(t.counter(run.env, "fallbacks")) == before
    # The comparison is not vacuous: the primed row fired inside the cell,
    # which clears its has_label and appends the EOU token.
    outcome = steps.run(step)
    assert outcome is not None and fired(outcome.pools)


# ---------------------------------------------------------------------------
# Full forward: option on against B_hook


class Schedule:
    """One schedule of streams over a started environment, step by step, as
    core's scheduler would: a new unit or a bare EOU request as a new
    request, a request with queued work as a cached one. ``log`` holds each
    step's hidden rows, statuses, failed requests, sampled tokens and state
    pool."""

    def __init__(self, env, core) -> None:
        self.env, self.core = env, core
        self.park = int(env.config.eos_token_id)
        self.eou = int(env.config.eou_token_id)
        self.slots: dict[str, int] = {}
        self.positions: dict[str, int] = {}
        self.sequence: dict[str, int] = {}
        self.log: list[dict] = []

    def unit(self, req_id: str, *, policy: bool = False):
        sequence = self.sequence.get(req_id, -1) + 1
        self.sequence[req_id] = sequence
        request = t.stream_unit(self.env, req_id, sequence=sequence)
        return t.with_endpoint_policy(request) if policy else request

    def eou_request(self, req_id: str):
        return h.new_request(req_id, self.eou)

    def step(self, *new, cached=()) -> dict:
        for request in new:
            self.slots.setdefault(request.req_id, len(self.slots) + 1)
        ids = [r.req_id for r in new] + list(cached)
        hidden, _ = self.core.step(
            *new,
            cached=tuple(cached),
            handles={r: self.slots[r] for r in ids},
            computed={r: self.positions[r] for r in cached},
        )
        for r in cached:
            self.positions[r] += 1
        for request in new:
            self.positions[request.req_id] = 1
        statuses, failed = self.env.runner.commit_log[-1]
        record = {
            "rows": ids,
            "hidden": hidden.clone(),
            "statuses": dict(statuses),
            "failed": set(failed),
            "sampled": {r: self.env.runner._sampled.get(r) for r in ids},
            "pool": h.pool_tensor(self.core.serving_bindings).clone(),
        }
        self.log.append(record)
        return record

    def drain(self, *ids: str) -> None:
        for _ in range(80):
            waiting = [r for r in ids if self.env.runner._sampled.get(r) != self.park]
            if not waiting:
                return
            self.step(cached=waiting)
        raise AssertionError(f"{ids} never parked")


def run_endpoint_schedule(schedule: Schedule) -> dict[str, int]:
    """The schedule of the full-forward comparison; returns the index of each
    named step in ``schedule.log``."""
    s = schedule
    marks = {}

    def mark(name):
        marks[name] = len(s.log) - 1

    s.step(s.unit("a"), s.unit("b"))
    mark("two first chunks")
    s.drain("a", "b")
    # A bare EOU row next to a stream unit: the EOU row fails alone.
    s.step(s.unit("a"), s.eou_request("b"))
    mark("bare eou")
    s.drain("a")
    # A policy row next to a policy-free row.
    s.step(s.unit("c", policy=True), s.unit("a"))
    mark("policy row")
    s.drain("a", "c")
    for _ in range(3):
        s.step(s.unit("c", policy=True))
        s.drain("c")
    mark("policy stream afterwards")
    return marks


def start(on_cpu, monkeypatch, *, on: bool):
    run = on_cpu(n=3, max_num_seqs=3, populations=None if on else [])
    env, core = run.env, run.core
    core.startup()
    cells = None
    if on:
        cells = eager.EagerCells(env.model).install(monkeypatch)
    else:
        assert api.binding_of(env.model) is None, "B_hook holds a binding"
    return env, core, cells


def counters_of(env, name):
    return dict(t.counter(env, name))


# @spec TXG-COV-012, TXG-CELL-001, TXG-EQ-001
def test_the_forward_with_the_option_on_equals_b_hook_endpoint_pages_included(
    on_cpu, monkeypatch, caplog
):
    caplog.set_level(logging.WARNING)
    env, core, cells = start(on_cpu, monkeypatch, on=True)
    on = Schedule(env, core)
    before = counters_of(env, "fallbacks")
    replays = sum(counters_of(env, "replays").values())
    marks = run_endpoint_schedule(on)
    # Every real step replayed its cells (a step of CHUNK and non-CHUNK
    # rows replays two): no policy row and no bare EOU row declines a step.
    assert counters_of(env, "fallbacks") == before
    assert sum(counters_of(env, "replays").values()) - replays >= len(on.log)
    bare = on.log[marks["bare eou"]]
    assert "b" in bare["failed"] and bare["statuses"]["a"] == 0, bare["statuses"]
    assert on.log[marks["policy row"]]["statuses"] == {"c": 0, "a": 0}
    # Policy-free and policy rows store endpoint pages in covered steps.
    book = cells.pools["endpoint_book_pool"]
    assert book.shape[1] == 2
    assert bool(book[on.slots["a"]].any()) and bool(book[on.slots["c"]].any())

    off_env, off_core, _ = start(on_cpu, monkeypatch, on=False)
    off = Schedule(off_env, off_core)
    off_marks = run_endpoint_schedule(off)
    assert off_marks == marks, "the two arms scheduled different steps"
    assert len(on.log) == len(off.log)
    for index, (mine, theirs) in enumerate(zip(on.log, off.log, strict=True)):
        assert mine["rows"] == theirs["rows"], index
        assert torch.equal(mine["hidden"], theirs["hidden"]), (
            f"step {index} {mine['rows']}: the hidden rows differ from B_hook"
        )
        assert mine["statuses"] == theirs["statuses"], (index, mine, theirs)
        assert mine["failed"] == theirs["failed"], index
        assert mine["sampled"] == theirs["sampled"], index
        assert torch.equal(mine["pool"], theirs["pool"]), (
            f"step {index} {mine['rows']}: the state pool differs from B_hook"
        )
    assert "b" in off.log[marks["bare eou"]]["failed"]


@pytest.mark.parametrize("on", [True, False], ids=["option-on", "b-hook"])
# @spec TXG-COV-012
def test_every_transaction_of_a_real_step_receives_the_endpoint_arguments(
    on_cpu, monkeypatch, on
):
    env, core, _cells = start(on_cpu, monkeypatch, on=on)
    received = []
    binding = api.binding_of(env.model)
    if on:
        execute = binding.execute

        def recording(core_, input_ids, inputs_embeds, plan, **transaction):
            received.append(("execute", transaction))
            return execute(core_, input_ids, inputs_embeds, plan, **transaction)

        monkeypatch.setattr(binding, "execute", recording)
    schedule = Schedule(env, core)
    schedule.step(schedule.unit("a"), schedule.unit("b", policy=True))
    schedule.drain("a", "b")
    received += [("advance", kwargs) for kwargs in env.advance.kwargs]
    assert received, "no transaction ran"
    assert {name for name, _ in received} == (
        {"execute", "advance"} if on else {"advance"}
    )
    views = t.state_layer_of(env).component_pools
    for name, transaction in received:
        assert transaction["eou_token_id"] == int(env.config.eou_token_id), name
        assert "endpoint_history_pool" not in transaction, name
        book = transaction["endpoint_book_pool"]
        assert book is not None, name
        assert book.data_ptr() == views["endpoint.book.run"].data_ptr(), name
        assert book.shape[1] == 2, name
