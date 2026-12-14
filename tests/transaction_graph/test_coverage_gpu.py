# SPDX-License-Identifier: Apache-2.0
"""Counted fallbacks, signatures, endpoint-policy rows and the all-failed
bypass on CUDA (TXG-COV-001, TXG-COV-003, TXG-COV-005, TXG-COV-008,
TXG-COV-010, TXG-COV-012, TXG-COV-013, TXG-CELL-004, TXG-CELL-005).

Every stream unit is a CHUNK row, delivered as a new request one per stream
per step (``support.txg_gpu.Driver``); a row that fails at planning rides in
its step at its position and reports the rejected-row output."""

from __future__ import annotations

import logging

import pytest
from support import txg_api as api
from support import txg_gpu as g

pytestmark = [pytest.mark.gpu, pytest.mark.engine]


def fallbacks(env):
    return dict(env.counters().get("fallbacks", {}))


def replays(env):
    return sum(env.counters().get("replays", {}).values())


def histogram(env):
    return dict(env.counters().get("histogram", {}))


# @spec TXG-COV-001
def test_classification_reads_no_device_memory(on_cuda, monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    env = on_cuda(startup=True, lookahead=0, n=4)
    env.compare()
    reads = []

    class DeviceReads(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            for x in g.tx.tensors_in([list(args), kwargs or {}]):
                if x.device.type == "cuda":
                    reads.append(str(func))
            return func(*args, **(kwargs or {}))

    module = api.graph_module()
    real = module.classify

    def classify(plan, **kwargs):
        with DeviceReads():
            return real(plan, **kwargs)

    monkeypatch.setattr(module, "classify", classify)
    d = g.Driver(env)
    d.add_stream("s1", [{}, {}])
    d.add_stream("s2", [{}, {}])
    d.step(extra_new=[foreign(env, "x1")])  # a planning-failed row beside two
    d.run(6)
    assert not reads, sorted(set(reads))


# @spec TXG-COV-003
def test_an_uncovered_step_runs_option_off_and_is_counted_once(on_cuda):
    """Three CHUNK rows at ``N = 2`` (``K > N``): the step runs as the
    graphs-off transaction, counts one ``chunk-uncovered`` fallback of count
    3, replays no cell and fails no row."""
    env = on_cuda(startup=True, lookahead=0, n=2, max_num_seqs=4)
    records = env.compare()
    d = g.Driver(env)
    ids = [f"s{i}" for i in range(3)]
    for r in ids:
        d.add_stream(r, [{}, {}])
    before_fallbacks, before_replays = fallbacks(env), replays(env)
    d.step(only=ids)  # three CHUNK rows, K > N
    record = records[-1]
    assert not record.covered and not record.problems
    after = fallbacks(env)
    key = ("chunk-uncovered", api.CHUNK, 3)
    assert after.get(key, 0) - before_fallbacks.get(key, 0) == 1, after
    assert sum(after.values()) - sum(before_fallbacks.values()) == 1
    assert replays(env) == before_replays
    statuses, _ = env.runner.commit_log[-1]
    assert all(s == 0 for s in statuses.values()), statuses


def wrapped_transition(kwargs, plan):
    real = kwargs["encoder_transition"]

    def transition(*args, **kw):
        return real(*args, **kw)

    kwargs["encoder_transition"] = transition
    return kwargs, plan


@pytest.mark.parametrize(
    "mutate, field", [(wrapped_transition, "encoder")], ids=["callable"]
)
# @spec TXG-COV-005, TXG-CELL-004
def test_a_signature_mismatch_falls_back_with_one_warning(
    on_cuda, caplog, mutate, field
):
    env = on_cuda(startup=True, lookahead=0, n=4)
    records = env.compare(mutate=mutate)
    d = g.Driver(env)
    d.add_stream("s1", [{}, {}, {}])
    caplog.set_level(logging.WARNING)
    before = fallbacks(env)
    d.step()
    d.step()
    chunk_steps = [r for r in records if bool(r.plan.is_chunk.any())]
    assert chunk_steps and not any(r.covered for r in chunk_steps)
    after = fallbacks(env)
    keys = [k for k in after if k[0] == "signature" and after[k] != before.get(k, 0)]
    assert keys and all(k[1] == api.CHUNK for k in keys), after
    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING
        and field in r.getMessage()
        and "signature" in r.getMessage().lower()
    ]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]


# @spec TXG-COV-012, TXG-CELL-001, PORT-SEG-002
def test_endpoint_policy_rows_replay_their_cells_bit_for_bit(on_cuda):
    """Two streams with window endpoint policies of different ``T`` in the same
    steps, ``p`` with ``T = 1`` and the label-confidence opt-in and ``q`` with
    ``T = 3``, run beside a plain stream. Their first unit emits labels; the
    joint's blank logit is then biased in place (every captured address
    stays), so every frame is blank and each policy row fires its end of
    utterance inside a replayed cell, emitting the EOU token alone: ``p`` on
    the first blank unit and ``q`` on the third (one frame per unit at
    lookahead 0, ``K = T``). Every step is covered by a cell, and its output
    ring slot rows and every page equal the graphs-off transaction's bit for
    bit."""
    env = on_cuda(startup=True, lookahead=0, n=4)
    records = env.compare()
    eou = int(env.config.eou_token_id)
    d = g.Driver(env)
    d.add_stream("p", [{} for _ in range(7)], endpoint_window=1, label_confidence=True)
    d.add_stream("q", [{} for _ in range(7)], endpoint_window=3)
    d.add_stream("r", [{} for _ in range(7)])
    before = fallbacks(env)
    before_replays = replays(env)
    d.step()
    first = records[-1]
    row = first.plan.request_ids.index("p")
    sampled = int(first.outcome.num_sampled[row])
    assert sampled > 0, "the first unit emitted no label"
    assert int(first.outcome.num_sampled[first.plan.request_ids.index("q")]) > 0
    # The label-confidence row reports a confidence per label; a plain row's
    # column stays zero.
    plain = first.plan.request_ids.index("r")
    assert bool((first.outcome.values[row, :sampled, 0] != 0).all())
    assert bool((first.outcome.values[plain, :, 0] == 0).all())
    with env.silent():
        d.run(5)
    d.run(3)
    assert all(r.covered for r in records), [r.covered for r in records]
    assert not [r.problems for r in records if r.problems]
    assert fallbacks(env) == before
    assert replays(env) - before_replays == len(records)

    def fires(req_id):
        return [
            (index, r, i)
            for index, r in enumerate(records)
            for i, rid in enumerate(r.plan.request_ids)
            if rid == req_id
            and eou in r.outcome.labels[i, : int(r.outcome.num_sampled[i])].tolist()
        ]

    fired_p, fired_q = fires("p"), fires("q")
    assert fired_p, "the T = 1 policy row never fired its end of utterance"
    assert fired_q, "the T = 3 policy row never fired its end of utterance"
    assert not fires("r")
    # T = 1 fires on the first blank unit, T = 3 two units later.
    assert fired_q[0][0] - fired_p[0][0] == 2, (fired_p[0][0], fired_q[0][0])
    for (_, record, i), window, k in ((fired_p[0], 1, 1), (fired_q[0], 3, 3)):
        assert int(record.plan.endpoint_window[i]) == window
        assert int(record.plan.endpoint_min_blank[i]) == k
        assert int(record.plan.endpoint_mask[i]) == (1 << window) - 1
        assert record.outcome.labels[
            i, : int(record.outcome.num_sampled[i])
        ].tolist() == [eou]
        assert int(record.outcome.status[i]) == 0
        assert not bool(record.outcome.failed[i])
    # The plain neighbour emitted nothing in p's firing step: every frame
    # was blank.
    _, record, _ = fired_p[0]
    j = record.plan.request_ids.index("r")
    assert int(record.outcome.num_sampled[j]) == 0
    assert "endpoint-policy row firing EOU" in g.step_cases(record, env)


# @spec TXG-COV-010, TXG-COV-012, PORT-SEG-004
def test_a_bare_eou_row_fails_at_planning_beside_chunk_rows(on_cuda):
    """A row that schedules the bare EOU token (a direct engine stream
    client's) takes no forced-EOU path: it carries no unit, fails at planning
    and rides its step as a planning-failed row while its neighbour's CHUNK
    row replays the cell; the step equals the graphs-off transaction."""
    from support import txgcap_harness as t

    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        ROW_STATUS_PLANNED_REJECTION,
    )

    env = on_cuda(startup=True, lookahead=0, n=4)
    records = env.compare()
    d = g.Driver(env)
    d.add_stream("s1", [{}, {}, {}])
    d.add_stream("q1", [{}, {}])
    d.step()
    before = fallbacks(env)
    d.step(only=["s1"], extra_new=[t.eou_request(env, "q1")])
    record = records[-1]
    assert record.covered and not record.problems, record.problems
    bare = record.plan.request_ids.index("q1")
    assert bool(record.plan.planned_rejection[bare])
    assert int(record.outcome.status[bare]) == ROW_STATUS_PLANNED_REJECTION
    assert bool(record.outcome.failed[bare])
    assert int(record.outcome.num_sampled[bare]) == 0
    other = record.plan.request_ids.index("s1")
    assert int(record.outcome.status[other]) == 0
    assert fallbacks(env) == before
    d.step(only=["s1"])
    assert records[-1].covered and not records[-1].problems


# @spec TXG-CELL-005
def test_a_new_bound_method_of_the_same_callable_matches(on_cuda):
    """The model hands ``execute`` a fresh bound method each step; the
    signature identifies it by ``(id(__self__), id(__func__))``."""
    env = on_cuda(startup=True, lookahead=0, n=4)

    def rebound(kwargs, plan):
        transition = kwargs["encoder_transition"]
        if hasattr(transition, "__func__"):
            kwargs["encoder_transition"] = transition.__func__.__get__(
                transition.__self__
            )
        return kwargs, plan

    records = env.compare(mutate=rebound)
    d = g.Driver(env)
    d.add_stream("s1", [{}, {}])
    d.add_stream("s2", [{}, {}])
    d.run(10)
    assert records and all(r.covered for r in records)


# @spec TXG-COV-008
def test_no_fallback_at_n_below_p_max_set_by_the_admission_limit(on_cuda):
    """``N = min(P_max, admission limit)``: with ``max_num_seqs`` 6 and
    ``--max-num-active-seqs`` 4, ``N = 4``, and every one-token step of at
    most four rows (core admits no more) is covered."""
    env = on_cuda(startup=True, lookahead=0, n=4, max_num_seqs=6, max_num_active_seqs=4)
    records = env.compare()
    d = g.Driver(env)
    for i in range(4):
        d.add_stream(f"s{i}", [{}, {}, {}])
    d.run(80)
    assert records and all(r.covered for r in records)
    assert all(len(r.plan.request_ids) <= 4 for r in records)
    assert not fallbacks(env)


# @spec TXG-COV-008
def test_no_fallback_at_n_equal_p_max(on_cuda):
    env = on_cuda(startup=True, lookahead=0, n=6)
    records = env.compare()
    d = g.Driver(env)
    for i in range(6):
        d.add_stream(f"s{i}", [{}, {}, {}])
    d.run(80)
    assert records and all(r.covered for r in records)
    assert not fallbacks(env)


def foreign(env, req_id: str):
    return g.foreign_unit(env, req_id)


# @spec TXG-COV-013
def test_an_all_failed_step_is_a_bypass(on_cuda):
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        ROW_STATUS_PLANNED_REJECTION,
    )

    env = on_cuda(startup=True, lookahead=0, n=4)
    records = env.compare()
    d = g.Driver(env)
    before_hist, before_fallbacks, before_replays = (
        histogram(env),
        fallbacks(env),
        replays(env),
    )
    rows = [foreign(env, "x1"), foreign(env, "x2")]
    d.step(extra_new=rows)
    assert records == [], "an all-failed step reached execute"
    assert fallbacks(env) == before_fallbacks
    assert replays(env) == before_replays
    after = histogram(env)
    assert after.get(0, 0) - before_hist.get(0, 0) == 1
    assert sum(after.values()) - sum(before_hist.values()) == 1
    assert len(env.binding.cells) == 4
    statuses, failed = env.runner.commit_log[-1]
    assert failed == {"x1", "x2"}
    assert set(statuses.values()) == {ROW_STATUS_PLANNED_REJECTION}


# @spec TXG-COV-013, TXG-COV-010
def test_a_mixed_step_counts_only_its_live_chunk_rows_in_k(on_cuda):
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        ROW_STATUS_PLANNED_REJECTION,
    )

    env = on_cuda(startup=True, lookahead=0, n=4)
    records = env.compare()
    d = g.Driver(env)
    d.add_stream("s1", [{}])
    row = foreign(env, "x1")
    before = replays(env)
    d.step(extra_new=[row])
    record = records[-1]
    assert record.covered and not record.problems
    assert len(record.plan.request_ids) == 2
    assert int(record.plan.is_chunk.sum()) == 1
    assert histogram(env).get(1, 0) >= 1
    assert replays(env) - before == 1
    bad = record.plan.request_ids.index("x1")
    good = record.plan.request_ids.index("s1")
    assert bool(record.plan.planned_rejection[bad])
    assert int(record.outcome.status[bad]) == ROW_STATUS_PLANNED_REJECTION
    assert (
        bool(record.outcome.failed[bad]) and int(record.outcome.num_sampled[bad]) == 0
    )
    assert int(record.outcome.status[good]) == 0
