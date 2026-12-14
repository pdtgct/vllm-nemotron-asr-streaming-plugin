# SPDX-License-Identifier: Apache-2.0
"""Endpoint arguments and endpoint-policy rows (TXG-COV-012, TXG-CELL-001,
TXG-CELL-004, TXG-EXEC-005).

The forward gives every transaction of a real step the endpoint book pool and
the EOU token, with transaction graphs on or off, so ``B_hook`` is unchanged:
its transaction always runs with ``endpoint_enabled`` true. A row's endpoint
policy is a per-row input in the step arena, so a step whose rows carry a
policy replays its cell, which runs the endpoint decision exactly as the
graphs-off transaction does: there is no fallback for a policy row. The model
has no forced-EOU path: a row whose scheduled token is not the stream carrier
fails alone (PORT-SEG-004, ``ROW_STATUS_ROLE_MISMATCH``).

* Cell body: a step of policy rows, with endpoint books primed to fire,
  equals the graphs-off transaction of the same plan bit for bit.
* Full-forward comparison: one schedule of input-driven streams (one input per
  stream per step, a new request with the same request ID) runs through the
  model's forward on an option-on engine whose cells compute
  (``support.txg_eager``) and on ``B_hook``; every step's output ring rows,
  reports and every byte of the state pool, the endpoint pages included, are
  equal, and the option-on arm records no fallback. The schedule holds a
  non-carrier row, a policy row and a policy row that FIRES its end of
  utterance.
"""

from __future__ import annotations

import contextlib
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

CC = ("chunk", False)
CF = ("chunk", True)
OC = ("other", False)


# ---------------------------------------------------------------------------
# The arena and the signature


# @spec TXG-EXEC-005
def test_the_arena_holds_the_endpoint_vectors_of_its_rows(on_cpu, monkeypatch):
    """The arena holds, with the other per-row vectors, the endpoint window
    ``T``, the host-computed ``K`` and the window mask of its live CHUNK rows
    in ascending step position, a different ``T`` per row included, the output
    slot index and the rejection mask over the step's positions (set at the
    row that failed at planning)."""
    graph = api.graph_module()
    advance = api.advance_module()
    run = on_cpu(n=3, max_num_seqs=3)
    steps = eager.build_covered(monkeypatch, run)
    env, binding = steps.env, steps.cells.binding
    fixtures = [env.accepted(c) for c in (OC, CC, CF, OC)][:3]
    step = env.compose(fixtures, endpoint=True)
    plan = dataclasses.replace(
        step.plan,
        endpoint_window=torch.tensor([5, 50, 64]),
        endpoint_min_blank=torch.tensor([5, 49, 63]),
        endpoint_mask=torch.tensor([31, (1 << 50) - 1, -1]),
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
        row_bound=kwargs["row_bound"],
    )
    chunk = torch.tensor(api.arena_rows(plan), dtype=torch.int64)
    assert chunk.tolist() == [1, 2]
    host = torch.full_like(binding._hosts[0], -9)
    slot = 1
    with torch.inference_mode():
        binding._pack_arena(prepared, chunk, slot, host)
    n = binding.n
    for field, source in (
        (graph.F_ENDPOINT_WINDOW, plan.endpoint_window),
        (graph.F_ENDPOINT_MIN_BLANK, plan.endpoint_min_blank),
        (graph.F_ENDPOINT_MASK, plan.endpoint_mask),
        (graph.F_POSITION, torch.arange(3)),
    ):
        stored = host[field * n : field * n + len(chunk)]
        assert stored.tolist() == source.index_select(0, chunk).tolist(), field
    assert int(host[binding._slot_offset]) == slot
    rejected = host[binding._rejection_offset :]
    assert rejected[:3].tolist() == [1, 0, 0]
    assert not bool(rejected[3:].any())


def signature_fields(cell) -> dict:
    return dict(cell.signature)


# @spec TXG-CELL-001, TXG-CELL-004
def test_every_cell_is_captured_with_the_endpoint_arguments(on_cpu):
    run = on_cpu(n=2)
    env, core = run.env, run.core
    core.startup()
    binding = api.binding_of(env.model)
    assert len(binding.cells) == env.n
    for key, cell in binding.cells.items():
        fields = signature_fields(cell)
        assert fields["endpoint_enabled"] is True, key
        # A row's policy is an arena input, not a signature field.
        assert "endpoint_policy" not in fields and "forced_eou" not in fields
        # The bucket transition and the layouts of the arena, the static
        # inputs and the output ring are part of the signature.
        assert "bucket_transition" in fields and "buffers" in fields, key
    # The capture's transactions received the endpoint book pool: the cells'
    # signatures list it with the other projected resident-pool views.
    pools = signature_fields(next(iter(binding.cells.values())))["pools"]
    views = t.state_layer_of(env).component_pools
    assert "endpoint.history" not in views
    book = views["endpoint.book.hist"]
    assert book.data_ptr() in {entry[0] for entry in pools}, "no endpoint pool"


# @spec TXG-COV-012, TXG-CELL-001, TXG-CELL-002, PORT-SEG-002
@pytest.mark.parametrize("windows", [(1, 64, 2), (2, 1, 10), (64, 50, 10)])
def test_policy_rows_replay_their_cells_bit_for_bit(on_cpu, monkeypatch, windows):
    """A covered step whose rows carry window endpoint policies, a different
    ``T`` per row, with the continuing row's endpoint book primed with a full
    blank window and a label seen, replays its cell, records no fallback, and
    equals the graphs-off transaction of the same plan in every output ring
    row and every page, the endpoint book included. The primed row FIRES
    inside the cell, beside a row that failed at planning and a fresh live
    row."""
    from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
        BOOK_HAS_LABEL,
        BOOK_HIST,
        BOOK_SEEN,
        EndpointPolicy,
    )

    run = on_cpu(n=3, max_num_seqs=3)
    steps = eager.build_covered(monkeypatch, run)
    env = steps.env
    cont = env.accepted(CC)
    columns = torch.tensor(
        [EndpointPolicy.window(t).columns() for t in windows], dtype=torch.int64
    )

    def primed(embed):
        step = env.compose(
            [cont.but(embed=embed), env.accepted(OC), env.accepted(CF)], endpoint=True
        )
        n = len(step.plan.request_ids)
        assert n == len(windows)
        plan = dataclasses.replace(
            step.plan,
            endpoint_window=columns[:, 0].clone(),
            endpoint_min_blank=columns[:, 1].clone(),
            endpoint_mask=columns[:, 2].clone(),
        )
        step = dataclasses.replace(step, plan=plan)
        book = step.pools.tensors["endpoint_book_pool"]
        assert book.shape[1] == 3 and book.dtype == torch.int64, book.shape
        # Every bit set, the oldest frame's bit 63 included.
        book[1, BOOK_HIST] = -1
        book[1, BOOK_SEEN] = 64
        book[1, BOOK_HAS_LABEL] = 1
        return step

    def fired(pools):
        # The EOU resets hist, seen and has_label.
        return pools.tensors["endpoint_book_pool"][1].tolist() == [0, 0, 0]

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
    assert bool((plan.endpoint_window[plan.is_chunk] > 0).all())
    assert len(set(plan.endpoint_window[plan.is_chunk].tolist())) > 1
    before = dict(t.counter(run.env, "fallbacks"))
    assert steps.compare(step) == []
    assert dict(t.counter(run.env, "fallbacks")) == before
    # The comparison is not vacuous: the primed row fired inside the cell,
    # which resets its book and appends the EOU token.
    outcome = steps.run(step)
    assert outcome is not None and fired(outcome.pools)


# @spec REG-STATE-020, PORT-SEG-002, TXG-COV-012
def test_a_row_without_a_policy_neither_reads_nor_writes_its_endpoint_book(
    on_cpu, monkeypatch
):
    """A continuing row without a policy whose resident endpoint book is
    poisoned with non-zero values runs beside a policy row primed to fire and
    a fresh policy row, graphs off and in its cell: its endpoint book's bytes
    are unchanged, its gather reads the null page (block 0), its outputs equal
    those of the same step with a clean book, and the policy row still fires.
    """
    from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
        EndpointPolicy,
    )

    advance = api.advance_module()
    run = on_cpu(n=3, max_num_seqs=3)
    steps = eager.build_covered(monkeypatch, run)
    env = steps.env
    columns = torch.tensor(
        [
            EndpointPolicy.disabled().columns(),
            EndpointPolicy.window(2).columns(),
            EndpointPolicy.window(1).columns(),
        ],
        dtype=torch.int64,
    )
    poison = [0x5A5A5A5A5A5A5A5A, 37, 1]

    def composed(book_row):
        step = env.compose(
            [env.accepted(CC), env.accepted(CC), env.accepted(CF)], endpoint=True
        )
        plan = dataclasses.replace(
            step.plan,
            endpoint_window=columns[:, 0].clone(),
            endpoint_min_blank=columns[:, 1].clone(),
            endpoint_mask=columns[:, 2].clone(),
        )
        step = dataclasses.replace(step, plan=plan)
        book = step.pools.tensors["endpoint_book_pool"]
        # Block 1: the row without a policy. Block 2: the policy row, primed
        # with a full blank window and a label seen, so it fires.
        book[1] = torch.tensor(book_row, dtype=torch.int64)
        book[2] = torch.tensor([-1, 64, 1], dtype=torch.int64)
        return step

    indices = []
    original = advance._endpoint_gather_index

    def spy(window, state_index, null_block_id):
        index = original(window, state_index, null_block_id)
        indices.append((window.clone(), index.clone(), null_block_id))
        return index

    monkeypatch.setattr(advance, "_endpoint_gather_index", spy)
    # The endpoint book's scatter descriptor: its skip mask must name the
    # row without a policy (a write of unchanged values would leave the
    # bytes equal too, so the bytes alone cannot show the skip).
    skips = []
    descriptor = advance._ScatterDescriptor

    def recording(pool, scratch, blocks, row_status):
        if pool.dtype == torch.int64 and pool.dim() == 2 and pool.shape[1] == 3:
            skips.append(row_status.clone())
        return descriptor(pool, scratch, blocks, row_status)

    monkeypatch.setattr(advance, "_ScatterDescriptor", recording)
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import Joint

    for joint in (m for m in env.model.modules() if isinstance(m, Joint)):
        final = joint.joint_net[-1]
        bias = final.bias.detach().clone()
        bias[-1] += 1.0e4
        monkeypatch.setattr(
            final, "bias", torch.nn.Parameter(bias, requires_grad=False)
        )

    clean_off = env.run(composed([0, 0, 0]))
    for label, outcome in (
        ("graphs off", env.run(composed(poison))),
        ("cell", steps.run(composed(poison))),
    ):
        assert outcome is not None and outcome.error is None, label
        book = outcome.pools.tensors["endpoint_book_pool"]
        assert book[1].tolist() == poison, label
        # The policy row fired: the EOU resets its book.
        assert book[2].tolist() == [0, 0, 0], label
        for name, value in outcome.outputs().items():
            assert torch.equal(value[0], getattr(clean_off, name)[0]), (label, name)
    assert skips, "the transaction planned no endpoint book scatter"
    for skip in skips:
        assert skip.tolist()[0] != 0 and skip.tolist()[1:] == [0, 0], skip
    assert indices, "the transaction gathered no endpoint book"
    for window, index, null_block in indices:
        assert null_block == 0
        assert index[window == 0].tolist() == [null_block] * int((window == 0).sum())
        assert bool((index[window != 0] != null_block).any())


def test_the_endpoint_gather_index_reads_the_null_page_without_a_policy():
    advance = api.advance_module()
    index = advance._endpoint_gather_index(
        torch.tensor([0, 10, 0, 64]), torch.tensor([3, 4, 5, 0]), 0
    )
    assert index.tolist() == [0, 4, 0, 0]


# ---------------------------------------------------------------------------
# Full forward: option on against B_hook


class Schedule:
    """One schedule of streams over a started environment, step by step, as
    core's scheduler delivers inputs: every unit of every stream is a new
    request with the stream's request ID, one per stream per step. ``log``
    holds each step's output ring rows, reports and state pool."""

    def __init__(self, env, core) -> None:
        self.env, self.core = env, core
        self.eou = int(env.config.eou_token_id)
        self.slots: dict[str, int] = {}
        self.sequence: dict[str, int] = {}
        self.log: list[dict] = []

    def unit(self, req_id: str, *, policy: bool = False):
        sequence = self.sequence.get(req_id, -1) + 1
        self.sequence[req_id] = sequence
        request = t.stream_unit(self.env, req_id, sequence=sequence)
        if not policy:
            return request
        request = t.with_endpoint_policy(request, window_frames=1)
        extra = dict(request.sampling_params.extra_args or {})
        extra["label_confidence"] = True
        return h.with_extra_args(request, extra)

    def non_carrier(self, req_id: str):
        """A later unit whose scheduled token is not the stream carrier: it
        fails alone on the device with ``ROW_STATUS_ROLE_MISMATCH``."""
        sequence = self.sequence.get(req_id, -1) + 1
        self.sequence[req_id] = sequence
        return h.new_request(
            req_id,
            int(self.env.config.eos_token_id),
            audio=h.stream_envelope(geometry=self.env.geometry, sequence=sequence),
            identifier=f"uuid-{req_id}-{sequence}",
        )

    def step(self, *new) -> dict:
        for request in new:
            self.slots.setdefault(request.req_id, len(self.slots) + 1)
        ids = [r.req_id for r in new]
        self.core.step(*new, handles={r: self.slots[r] for r in ids})
        runner = self.env.runner
        statuses, failed = runner.commit_log[-1]
        slot = self.env.state._ring.sampled_slot()
        record = {
            "rows": ids,
            "ring": {
                name: getattr(slot, name)[: len(ids)].clone() for name in tx.OUTPUTS
            },
            "statuses": dict(statuses),
            "failed": set(failed),
            "labels": dict(runner.label_log[-1]),
            "values": dict(runner.value_log[-1]),
            "taken": set(runner.failed_log[-1] or ()),
            "pool": h.pool_tensor(self.core.serving_bindings).clone(),
        }
        self.log.append(record)
        return record


@contextlib.contextmanager
def blank_bias(env):
    """Bias the joint's final linear toward blank, as the cell body test
    above does: the test model's untrained weights emit a label on every
    frame, so with the bias every frame of a unit is blank and a stream that
    emitted labels in its earlier unit fires its end of utterance. The bias
    is a value change in place: every captured address stays."""
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import Joint

    joints = [m for m in env.model.modules() if isinstance(m, Joint)]
    assert joints, "the model has no joint"
    saved = []
    with torch.no_grad():
        for joint in joints:
            bias = joint.joint_net[-1].bias
            saved.append((bias, bias.detach().clone()))
            bias[-1] += 1.0e4
    try:
        yield
    finally:
        with torch.no_grad():
            for bias, value in saved:
                bias.copy_(value)


def run_endpoint_schedule(schedule: Schedule) -> dict[str, int]:
    """The schedule of the full-forward comparison; returns the index of each
    named step in ``schedule.log``."""
    s = schedule
    marks = {}

    def mark(name):
        marks[name] = len(s.log) - 1

    s.step(s.unit("a"), s.unit("b"))
    mark("two first chunks")
    # A non-carrier row next to a stream unit: the row fails alone.
    s.step(s.unit("a"), s.non_carrier("b"))
    mark("non-carrier")
    # A policy row next to a policy-free row; the policy row emitted labels.
    s.step(s.unit("c", policy=True), s.unit("a"))
    mark("policy row")
    # Blank units until the policy row's window (T = 1) is blank and it
    # fires inside a cell, emitting the EOU token alone.
    with blank_bias(s.env):
        for _ in range(3):
            record = s.step(s.unit("c", policy=True), s.unit("a"))
            if record["labels"]["c"]:
                mark("fired")
                break
    s.step(s.unit("c", policy=True), s.unit("a"))
    mark("policy stream afterwards")
    s.step(s.unit("c", policy=True))
    mark("policy row alone")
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
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        ROW_STATUS_ROLE_MISMATCH,
    )

    caplog.set_level(logging.WARNING)
    env, core, cells = start(on_cpu, monkeypatch, on=True)
    on = Schedule(env, core)
    before = counters_of(env, "fallbacks")
    covered = t.counter(env, "covered_steps")
    marks = run_endpoint_schedule(on)
    # Every real step replayed its cell: no policy row and no non-carrier row
    # declines a step, and there is no fallback for a policy row.
    assert counters_of(env, "fallbacks") == before
    assert t.counter(env, "covered_steps") - covered == len(on.log)
    bare = on.log[marks["non-carrier"]]
    assert bare["failed"] == {"b"} and bare["statuses"]["a"] == 0, bare["statuses"]
    assert bare["statuses"]["b"] & ROW_STATUS_ROLE_MISMATCH
    assert on.log[marks["policy row"]]["statuses"] == {"c": 0, "a": 0}
    # The policy row FIRED: its unit emitted the EOU token alone.
    assert "fired" in marks, "the policy row never fired"
    fired = on.log[marks["fired"]]
    assert fired["labels"]["c"] == [on.eou], fired["labels"]
    assert fired["values"]["c"] == [[0.0, -1.0]], fired["values"]
    # Policy-free and policy rows store endpoint pages in covered steps.
    book = cells.pools["endpoint_book_pool"]
    assert book.shape[1] == 3
    # The policy row stores its window book in covered steps; a row without a
    # policy never reads or writes its book, which stays zero.
    assert bool(book[on.slots["c"]].any())
    assert not bool(book[on.slots["a"]].any())

    off_env, off_core, _ = start(on_cpu, monkeypatch, on=False)
    off = Schedule(off_env, off_core)
    off_marks = run_endpoint_schedule(off)
    assert off_marks == marks, "the two arms scheduled different steps"
    assert len(on.log) == len(off.log)
    for index, (mine, theirs) in enumerate(zip(on.log, off.log, strict=True)):
        assert mine["rows"] == theirs["rows"], index
        for field in tx.OUTPUTS:
            assert tx.same_bits(mine["ring"][field], theirs["ring"][field]), (
                f"step {index} {mine['rows']}: the ring {field} differs from B_hook"
            )
        assert mine["statuses"] == theirs["statuses"], (index, mine, theirs)
        assert mine["failed"] == theirs["failed"], index
        assert mine["taken"] == theirs["taken"], index
        assert mine["labels"] == theirs["labels"], index
        assert mine["values"] == theirs["values"], index
        assert torch.equal(mine["pool"], theirs["pool"]), (
            f"step {index} {mine['rows']}: the state pool differs from B_hook"
        )
    assert off.log[marks["non-carrier"]]["failed"] == {"b"}
    assert off.log[marks["fired"]]["labels"]["c"] == [on.eou]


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
    schedule.step(schedule.unit("a"), schedule.unit("b", policy=True))
    received += [("advance", kwargs) for kwargs in env.advance.kwargs]
    assert received, "no transaction ran"
    # With the option on every step of this schedule is covered, so the
    # graphs-off transaction runs none.
    assert {name for name, _ in received} == ({"execute"} if on else {"advance"})
    views = t.state_layer_of(env).component_pools
    for name, transaction in received:
        assert transaction["eou_token_id"] == int(env.config.eou_token_id), name
        assert "endpoint_history_pool" not in transaction, name
        book = transaction["endpoint_book_pool"]
        assert book is not None, name
        assert book.data_ptr() == views["endpoint.book.hist"].data_ptr(), name
        assert book.shape[1] == 3, name


@pytest.mark.parametrize("marked", [True, False], ids=["marked", "unmarked"])
@pytest.mark.parametrize("on", [True, False], ids=["option-on", "b-hook"])
# @spec PORT-SEG-002, TXG-COV-012
def test_labels_the_punctuation_table_marks_open_no_utterance(
    on_cpu, monkeypatch, on, marked
):
    """The transaction reads the model's punctuation table (A14) inside the
    cell and in the graphs-off transaction alike. Unmarked, a policy stream's
    labels open an utterance and blank units fire its end of utterance; with
    every label marked in the table (an in-place value change, so the
    captured address stays) the labels set no ``has_label`` and the same
    blank units fire none."""
    env, core, _cells = start(on_cpu, monkeypatch, on=on)
    table = env.model.core.endpoint_punctuation_table
    saved = table.clone()
    schedule = Schedule(env, core)
    with torch.no_grad():
        table.fill_(marked)
    try:
        first = schedule.step(schedule.unit("c", policy=True))
        assert first["labels"]["c"], "the premise: the unit emitted labels"
        fired = False
        with blank_bias(env):
            for _ in range(3):
                record = schedule.step(schedule.unit("c", policy=True))
                assert record["statuses"]["c"] == 0, record["statuses"]
                fired = fired or schedule.eou in record["labels"]["c"]
        assert fired is not marked
    finally:
        with torch.no_grad():
            table.copy_(saved)
