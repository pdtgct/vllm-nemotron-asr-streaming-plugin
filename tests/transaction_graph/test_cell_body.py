# SPDX-License-Identifier: Apache-2.0
"""The cell body on CPU: accepted-row equivalence with the option-off
transaction, the step static inputs, and no host read where a capture would
run (TXG-EQ-001, TXG-EQ-004, TXG-EQ-005, TXG-CELL-001, TXG-EXEC-005,
TXG-EXEC-007, TXG-EXEC-008, TXG-EXEC-009, TXG-TXN-002, TXG-CAP-001,
TXG-CAP-004, TXG-FAIL-001).

The fake-capture seam captures cells whose replay runs nothing, and every
capture row is rejected, so neither says what a cell computes for an accepted
row. These tests run the function a cell captures
(``TransactionGraphBinding._run_cell``) eagerly on CPU
(``support.txg_eager``):

* Equivalence. A composed step (``support.txg_transaction``: row fixtures
  from real steps, each row on its own page) goes through the binding's own
  ``execute`` over the serving pools, each replay running its cell's body.
  Its output ring slot rows (labels, values, num_sampled, failed, status) and
  every resident page, the endpoint pages included, equal the graphs-off
  transaction of the same row plan on a copy of the pools, bit for bit. The
  plans are TXG-EQ-002's plans of 1 to 4 rows (every assignment of kind and
  fresh bit that holds a live CHUNK row; a row of kind ``other`` is a row that
  failed at planning and takes the cell's rejected-row select), its
  one-rejected-row plans, TXG-EQ-004's and TXG-EQ-005's cases, and a fresh
  row that failed at planning. This covers the arena packing, the ``int64``
  vectors, the gathers by step position, the body with the endpoint
  arguments, the predicated scatters and the writes of the ring slot at the
  rows' step positions with the rejection-mask select. What stays for CUDA is
  the graph itself.
* Host reads. Every cell's warm-ups and capture, at every count and with the
  nested segment bindings on their uncaptured paths, and covered steps with
  accepted rows, run under a dispatch mode that raises on an operation a
  graph capture cannot hold (``txg_eager.SyncDetector``).

The 3- and 4-row enumeration (4,608 plans a geometry) is marked ``slow``; a
seeded sample of it stays in the developer loop.
"""

from __future__ import annotations

import collections
import itertools
import random

import pytest
import torch
from support import txg_api as api
from support import txg_eager as eager
from support import txg_transaction as tx

pytestmark = pytest.mark.engine

CONFIGS = tx.CONFIGS
N = 4
SEED = 20261115
SAMPLE = 200

CC = ("chunk", False)
CF = ("chunk", True)
OC = ("other", False)
OF = ("other", True)


def has_live_row(configs) -> bool:
    """Whether a plan of ``configs`` holds a live CHUNK row: a step of rows
    that all failed at planning is a bypass (TXG-COV-013), never a cell."""
    return any(c[0] == "chunk" for c in configs)


@pytest.fixture
def covered(on_cpu, monkeypatch):
    """``covered(lookahead)``: an option-on CPU environment at ``N = 4 =
    max_num_seqs`` whose cells compute (``txg_eager.build_covered``)."""

    def build(lookahead: int = 0):
        run = on_cpu(n=N, max_num_seqs=N, right_context=lookahead)
        return eager.build_covered(monkeypatch, run, lookahead=lookahead)

    return build


def check(covered_steps, fixtures, failures, label) -> bool:
    """Compare the covered step with the graphs-off transaction; ``False``
    (nothing compared) for a plan without a live CHUNK row."""
    if not has_live_row(f.config for f in fixtures):
        return False
    env = covered_steps.env
    problems = covered_steps.compare(env.compose(fixtures))
    if problems:
        failures.append((label, [f.name for f in fixtures], problems))
    return True


def report(failures, limit=10):
    lines = [f"{len(failures)} plans differ from the option-off transaction"]
    for label, names, problems in failures[:limit]:
        lines.append(f"  {label}: {names}: {problems}")
    return "\n".join(lines)


def assert_only_covered(covered_steps, plans: int) -> None:
    """Every plan replayed its cell: nothing fell back."""
    counters = api.counters(covered_steps.env.model)["counters"]
    assert not counters["fallbacks"], counters["fallbacks"]
    assert counters["covered_steps"] >= plans, counters


# ---------------------------------------------------------------------------
# Equivalence on accepted and rejected plans


@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
# @spec TXG-EQ-001, TXG-CELL-001, TXG-EXEC-005, TXG-EXEC-008, TXG-EXEC-009
def test_every_plan_of_one_or_two_rows_equals_the_option_off_transaction(
    covered, lookahead
):
    steps = covered(lookahead)
    env = steps.env
    failures, plans = [], 0
    for rows in (1, 2):
        for configs in itertools.product(CONFIGS, repeat=rows):
            plans += check(
                steps,
                [env.accepted(c) for c in configs],
                failures,
                [tx.config_name(c) for c in configs],
            )
    # Of the 4 + 16 plans, the 5 without a live CHUNK row are bypassed steps.
    assert plans == (4 - 2) + (16 - 4)
    assert not failures, report(failures)
    assert_only_covered(steps, plans)
    # The chunk cell ran at both counts.
    ran = collections.Counter(count for _g, _kind, count in steps.cells.runs)
    assert ran[1] and ran[2], ran


# @spec TXG-EQ-001
def test_a_seeded_sample_of_three_and_four_row_plans_equals_the_option_off_transaction(
    covered,
):
    steps = covered(0)
    env = steps.env
    rng = random.Random(SEED)
    failures = []
    for index in range(SAMPLE):
        configs = [
            CONFIGS[rng.randrange(len(CONFIGS))] for _ in range(rng.choice((3, 4)))
        ]
        if not has_live_row(configs):
            configs[0] = CC
        check(
            steps,
            [env.accepted(c) for c in configs],
            failures,
            f"seed {SEED} plan {index}",
        )
    assert not failures, report(failures)
    assert_only_covered(steps, SAMPLE)
    ran = {count for _g, _kind, count in steps.cells.runs}
    assert set(range(1, N + 1)) <= ran, "the sample did not replay every cell"


@pytest.mark.slow
@pytest.mark.parametrize("rows", [3, 4])
@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
# @spec TXG-EQ-001
def test_every_plan_of_three_or_four_rows_equals_the_option_off_transaction(
    covered, lookahead, rows
):
    steps = covered(lookahead)
    env = steps.env
    failures, plans = [], 0
    for configs in itertools.product(CONFIGS, repeat=rows):
        plans += check(
            steps,
            [env.accepted(c) for c in configs],
            failures,
            [tx.config_name(c) for c in configs],
        )
    assert plans == len(CONFIGS) ** rows - 2**rows
    assert not failures, report(failures)
    assert_only_covered(steps, plans)


@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
# @spec TXG-EQ-001, TXG-MASK-005, TXG-MASK-006
def test_plans_with_one_rejected_row_equal_the_option_off_transaction(
    covered, lookahead
):
    """Each rejection class a fixture reproduces, alone and beside an
    accepted row of every configuration, in both orders: a rejected row's
    pages stay, its output is the rejected-row output, and the accepted row
    beside it is unchanged."""
    steps = covered(lookahead)
    env = steps.env
    rejections = tx.rejection_fixtures(env)
    failures, plans = [], 0
    for items in rejections.values():
        for name, rejected in items:
            assert env.status_of(rejected) == rejected.intended, rejected.name
            plans += check(steps, [rejected], failures, name)
            for other in CONFIGS:
                accepted = env.accepted(other)
                plans += check(steps, [rejected, accepted], failures, name)
                plans += check(steps, [accepted, rejected], failures, name)
    assert plans, "no rejection fixture was built"
    assert not failures, report(failures)
    assert_only_covered(steps, plans)


# ---------------------------------------------------------------------------
# The cases of TXG-EQ-004 and TXG-EQ-005


def masked_row_cases(env, lookahead):
    """``{case: fixtures}``: one composed step per case of TXG-EQ-004, and
    the 160 ms rows of TXG-EQ-005, from the accepted fixtures. Every case
    holds a live CHUNK row; a rejected row is one that failed at planning."""
    full = tx.chunk_samples(lookahead)
    cont, first = env.accepted(CC), env.accepted(CF)
    rejected, rejected_fresh = env.accepted(OC), env.accepted(OF)
    silent = cont.but(
        embed=torch.cat(
            [cont.embed[: tx.HEADER_SLOTS], cont.embed[tx.HEADER_SLOTS :] * 0]
        ),
        name="silent-chunk",
    )
    return {
        "first chunk among continuing rows": [first, cont, cont.but(name="cont-2")],
        "regular chunk": [cont],
        "silent chunk": [silent, cont],
        "final tail with samples": [tx.final_tail(cont, 600, lookahead)],
        "empty final tail": [tx.final_tail(cont, 0, lookahead)],
        "final tail among regular continuing rows": [
            tx.final_tail(cont, 900, lookahead),
            cont,
        ],
        "one-chunk session": [tx.final_tail(first, 500, lookahead)],
        "rejected row before a chunk": [rejected, cont],
        "rejected rows among chunk rows in both freshness": [
            rejected,
            cont,
            rejected_fresh,
            first,
        ],
        "interleaved rejected rows": [cont, rejected, first, rejected_fresh],
        "oversized final tail": [
            cont.with_header(final=1.0, samples=float(full)).but(name="oversized-tail"),
            cont,
        ],
    }


def fresh_non_chunk_cases(env):
    """``{case: fixtures}``: a fresh row that failed at planning (bound
    non-CHUNK, whatever its token), beside a continuing CHUNK row. The cell
    gives it the rejected-row output and leaves its page, as the graphs-off
    transaction does."""
    cont = env.accepted(CC)
    return {
        "fresh planning-failed row": [env.accepted(OF), cont],
        "fresh planning-failed row with a label token": [
            env.accepted(OF).but(token=7, name="fresh-other-label"),
            cont,
        ],
        "fresh planning-failed rows with the placeholder token": [
            cont,
            env.accepted(OF).but(token=env.placeholder, name="fresh-placeholder"),
            env.accepted(OF).but(token=env.park, name="fresh-park"),
        ],
    }


@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
# @spec TXG-EQ-004, TXG-EQ-005, TXG-MASK-005
def test_each_masked_row_case_equals_the_option_off_transaction(covered, lookahead):
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        ROW_STATUS_PLANNED_REJECTION as REJECTED,
    )

    steps = covered(lookahead)
    env = steps.env
    cases = masked_row_cases(env, lookahead)
    failures = []
    statuses = {}
    for case, fixtures in cases.items():
        step = env.compose(fixtures)
        problems = steps.compare(step)
        if problems:
            failures.append((case, [f.name for f in fixtures], problems))
        statuses[case] = [int(s) for s in env.run(step).status.tolist()]
    assert not failures, report(failures)
    assert_only_covered(steps, len(cases))
    # The cases are what they claim to be.
    for case in (
        "first chunk among continuing rows",
        "regular chunk",
        "final tail with samples",
        "empty final tail",
    ):
        assert all(s == 0 for s in statuses[case]), (case, statuses[case])
    assert statuses["rejected row before a chunk"] == [REJECTED, 0]
    assert statuses["rejected rows among chunk rows in both freshness"] == [
        REJECTED,
        0,
        REJECTED,
        0,
    ]
    assert statuses["interleaved rejected rows"] == [0, REJECTED, 0, REJECTED]
    assert statuses["oversized final tail"][0] != 0
    assert statuses["oversized final tail"][1] == 0


@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
# @spec TXG-EQ-001, TXG-FAIL-001
def test_a_fresh_planning_failed_row_equals_the_option_off_transaction(
    covered, lookahead
):
    """``fresh_non_chunk_cases``: each covered step equals the option-off
    transaction, and a row that failed at planning reports the rejected-row
    output whatever its token, beside a live CHUNK row that is accepted."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        ROW_STATUS_PLANNED_REJECTION as REJECTED,
    )

    steps = covered(lookahead)
    env = steps.env
    cases = fresh_non_chunk_cases(env)
    failures = []
    for case, fixtures in cases.items():
        step = env.compose(fixtures)
        problems = steps.compare(step)
        if problems:
            failures.append((case, [f.name for f in fixtures], problems))
        outcome = env.run(step)
        for fixture, status, failed, sampled in zip(
            fixtures,
            outcome.status.tolist(),
            outcome.failed.tolist(),
            outcome.num_sampled.tolist(),
            strict=True,
        ):
            if fixture.kind == "other":
                assert (status, failed, sampled) == (REJECTED, True, 0), case
            else:
                assert (status, failed) == (0, False), case
    assert not failures, report(failures)
    assert_only_covered(steps, len(cases))


# @spec TXG-CELL-001, TXG-COV-012
def test_a_covered_step_stores_its_endpoint_pages(covered):
    """The cells run with the endpoint arguments: a fresh CHUNK row that
    carries an endpoint policy stores its initialized endpoint book, and a
    CHUNK row's endpoint book follows its output, exactly as in the
    option-off transaction (the comparison above). Here: those pages do
    change, so that comparison is not one of untouched pages. A row without
    a policy stores no endpoint book (REG-STATE-020; ``test_endpoint``)."""
    steps = covered(0)
    env = steps.env
    fresh, cont = env.accepted(CF), env.accepted(CC)
    step = env.compose([fresh, cont], endpoint=True)
    for block in (1, 2):
        step.pools.fill_page(block, "random", seed=block)
    # The continuing row keeps a valid page; only its endpoint pages are
    # scrambled, so a stored endpoint page is visible as a change.
    step.pools.write_page(2, cont.page)
    for name in ("endpoint_book_pool",):
        step.pools.tensors[name][2].fill_(0)
    before = step.pools.clone()
    assert not steps.compare(step)
    after = steps.run(step)
    assert [int(s) for s in after.status.tolist()] == [0, 0]
    changed = set(after.pools.differences(before, blocks=[1]))
    assert "endpoint_book_pool" in changed, changed
    off = env.run(step)
    for name in ("endpoint_book_pool",):
        assert tx.same_bits(after.pools.tensors[name], off.pools.tensors[name]), name


# ---------------------------------------------------------------------------
# The step static inputs (TXG-EXEC-007)

#: Values no step input holds, written into the static inputs before a step
#: so that what its copies wrote, and what they did not, shows.
ID_SENTINEL = -7
EMBED_SENTINEL = -1234.5


def _p_max(steps) -> int:
    scheduler = steps.run_env.vllm_config.scheduler_config
    return min(int(scheduler.max_num_seqs), int(scheduler.max_num_batched_tokens))


def _mixed_step(env):
    """A four-row step: a planning-failed row, a CHUNK row, another failed
    row, then a fresh CHUNK row. The arena lists the CHUNK rows' step
    positions 1 and 3, and the rows' inputs differ (a carrier token and
    envelope per row)."""
    step = env.compose(
        [env.accepted(OC), env.accepted(CC), env.accepted(OF), env.accepted(CF)]
    )
    assert not torch.equal(step.inputs_embeds[1], step.inputs_embeds[3])
    return step


# @spec TXG-EXEC-007
def test_the_static_inputs_are_binding_owned_p_max_buffers(covered):
    """After the serving capture the binding owns ``ids_static[P_max]`` and
    ``embeds_static[P_max, H]`` (``P_max = min(max_num_seqs,
    max_num_batched_tokens)``, ``H`` the carrier width), with the step
    inputs' types, outside the serving pools, and at the same addresses on
    every covered step (the cells bake them in)."""
    steps = covered(0)
    env, binding = steps.env, steps.cells.binding
    statics = api.static_inputs(binding)
    assert statics is not None, "the serving capture allocated no static inputs"
    ids, embeds = statics
    step = _mixed_step(env)
    p_max = _p_max(steps)
    assert tuple(ids.shape) == (p_max,), (tuple(ids.shape), p_max)
    assert tuple(embeds.shape) == (p_max, int(step.inputs_embeds.shape[1]))
    assert ids.dtype == step.input_ids.dtype
    assert embeds.dtype == step.inputs_embeds.dtype
    pools = {t.untyped_storage().data_ptr() for _, t in env.serving.flat()}
    for tensor in (ids, embeds):
        assert tensor.untyped_storage().data_ptr() not in pools
    addresses = (ids.data_ptr(), embeds.data_ptr())
    for _ in range(2):
        assert steps.run(_mixed_step(env)) is not None, "execute declined the step"
        after = api.static_inputs(binding)
        assert after[0] is ids and after[1] is embeds
        assert (after[0].data_ptr(), after[1].data_ptr()) == addresses


# @spec TXG-EXEC-007, TXG-EXEC-009
def test_the_copies_fill_the_first_p_rows_and_the_cell_gathers_by_position(
    covered, monkeypatch
):
    """A covered mixed step (``P = 4``, CHUNK rows at positions 1 and 3):
    before the launch the two copies have written the step's ``input_ids`` and
    ``inputs_embeds`` into the first ``P`` rows of the static inputs and
    nothing past them; the cell's body then receives the rows of the static
    inputs at the arena's step positions. The static rows are permuted after
    the copies, so a cell that read the step's inputs, or gathered by another
    order, would receive other rows."""
    import contextlib

    steps = covered(0)
    env, binding = steps.env, steps.cells.binding
    ids, embeds = api.static_inputs(binding)
    step = _mixed_step(env)
    population = step.population
    positions = api.arena_rows(step.plan)
    assert positions == [1, 3]
    with torch.inference_mode():  # the capture allocated them in inference mode
        ids.fill_(ID_SENTINEL)
        embeds.fill_(EMBED_SENTINEL)
    seen = {}

    @contextlib.contextmanager
    def at_launch(key):
        if not seen:
            seen["ids"] = ids[:population].clone()
            seen["embeds"] = embeds[:population].clone()
            seen["ids past P"] = ids[population:].clone()
            seen["embeds past P"] = embeds[population:].clone()
            flipped = torch.arange(population - 1, -1, -1)
            ids[:population] = ids[:population].index_select(0, flipped)
            embeds[:population] = embeds[:population].index_select(0, flipped)
            seen["permuted ids"] = ids[:population].clone()
            seen["permuted embeds"] = embeds[:population].clone()
        seen["key"] = key
        yield

    received = []
    advance = api.advance_module()
    body = advance.model_rows_body
    index = torch.tensor(positions, dtype=torch.long)

    def recording_body(core, input_ids, inputs_embeds, *args, **kwargs):
        received.append((input_ids.clone(), inputs_embeds.clone()))
        # The body runs on the rows the step really holds at those positions.
        return body(
            core,
            step.input_ids.index_select(0, index),
            step.inputs_embeds.index_select(0, index),
            *args,
            **kwargs,
        )

    steps.cells.inside = at_launch
    monkeypatch.setattr(advance, "model_rows_body", recording_body)
    assert steps.run(step) is not None, "execute declined the step"
    assert seen, "no cell launched"
    assert seen["key"] == (env.geometry, api.CHUNK, len(positions))
    assert torch.equal(seen["ids"], step.input_ids), "ids_static[:P] != input_ids"
    assert tx.same_bits(seen["embeds"], step.inputs_embeds), (
        "embeds_static[:P] != inputs_embeds"
    )
    assert bool((seen["ids past P"] == ID_SENTINEL).all()), "a copy wrote past P"
    assert bool((seen["embeds past P"] == EMBED_SENTINEL).all()), "a copy wrote past P"
    assert len(received) == 1
    ((input_ids, inputs_embeds),) = received
    assert torch.equal(input_ids, seen["permuted ids"].index_select(0, index))
    assert tx.same_bits(inputs_embeds, seen["permuted embeds"].index_select(0, index))


# ---------------------------------------------------------------------------
# No host read where a capture runs


# @spec TXG-TXN-002, TXG-CAP-001
def test_the_detector_refuses_each_host_read_and_host_built_tensor():
    """Positive control: each operation a capture cannot hold raises."""
    x = torch.arange(6.0)
    refused = {
        "int": lambda: int(x[0]),
        "bool": lambda: bool(x[0] > 1),
        "item": lambda: x[1].item(),
        "tolist": lambda: x.tolist(),
        "numpy": lambda: x.numpy(),
        "nonzero": lambda: (x > 1).nonzero(),
        "where": lambda: torch.where(x > 1),
        "masked_select": lambda: torch.masked_select(x, x > 1),
        "mask index": lambda: x[x > 1],
        "tensor": lambda: torch.tensor([1, 2]),
        "as_tensor": lambda: torch.as_tensor([1.0, 2.0]),
        "equal": lambda: torch.equal(x, x),
    }
    for name, operation in refused.items():
        with pytest.raises(eager.SyncError), eager.detecting():
            operation()
        operation()  # and it is restored outside the detector
        assert not eager._ACTIVE, name
    allowed = {
        "select": lambda: torch.where(x > 1, 2.0, 1.0),
        "gather": lambda: x.index_select(0, torch.zeros(2, dtype=torch.int64)),
        "index_copy": lambda: x.clone().index_copy_(0, x[:2].long(), x[:2]),
        "full": lambda: torch.full_like(x, 3.0),
        "arange": lambda: torch.arange(4),
    }
    for name, operation in allowed.items():
        with eager.detecting() as detector:
            operation()
        assert detector.seen, name


def nested_calls(monkeypatch, env, log):
    """Log each call of a cell's nested uncaptured path (the dense decoder's
    and the encoder's) with whether a detector was active."""
    graph = api.graph_module()
    real = graph._nested_launch

    def nested_launch(captured, uncaptured):
        def watched(*args, **kwargs):
            log.append(bool(eager._ACTIVE))
            return uncaptured(*args, **kwargs)

        return real(captured, watched)

    monkeypatch.setattr(graph, "_nested_launch", nested_launch)


@pytest.mark.parametrize("capture", ["profiling", "serving"])
# @spec TXG-TXN-002, TXG-CAP-001, TXG-CAP-004
def test_every_cells_warm_ups_and_capture_read_nothing_on_the_host(
    on_cpu, monkeypatch, capture
):
    """Each of the ``N`` cells runs its body four times inside the flat
    capture scope (three warm-ups and the capture). All of them, at every
    count, with the nested encoder and decoder on their uncaptured paths,
    pass the detector."""
    from vllm_nemotron_asr_streaming.nemotron_asr import state_scatter

    advance = api.advance_module()
    # Both captures: a fixed block count with core's estimate enabled.
    run = on_cpu(n=3, max_num_seqs=3, sizing=api.Sizing.BLOCK_COUNT)
    env, core = run.env, run.core
    core.prepare()
    core.bind_profiling()
    if capture == "serving":
        core.profiling_capture()
        core.clear()
        core.bind_serving()
    # The CPU scatter executor reads each row's status on the host; the CUDA
    # executor is one kernel launch.
    # The cell's commit runs the body's descriptors through ``advance``'s
    # executor name (``execute_body_scatters``), so both modules are bound.
    for module in (state_scatter, api.advance_module()):
        monkeypatch.setattr(
            module, "execute_masked_page_scatter_", eager.sync_free_scatter
        )
    eager.pause_in_host_only_functions(monkeypatch)
    nested: list[bool] = []
    nested_calls(monkeypatch, env, nested)
    binding = api.binding_of(env.model)
    real = binding._run_cell
    guarded: list[tuple[int, int]] = []
    outside: list[int] = []

    def run_cell(count, *args):
        if not advance.flat_capture_active():
            outside.append(count)  # the eager reference
            return real(count, *args)
        with eager.detecting() as detector:
            real(count, *args)
        guarded.append((count, detector.seen))

    monkeypatch.setattr(binding, "_run_cell", run_cell)
    core.capture(profile_only=capture == "profiling")
    cells = [count for _g, _kind, count in api.cell_keys(env.n, env.geometry)]
    assert collections.Counter(c for c, _ in guarded) == dict.fromkeys(cells, 4)
    assert collections.Counter(outside) == dict.fromkeys(cells, 1)
    assert all(seen > 0 for _c, seen in guarded), "a body ran no operation"
    # Each chunk cell's four guarded runs took both nested uncaptured paths.
    assert all(nested), "a nested path ran outside the detector"
    assert len(nested) >= 2 * 4 * env.n, len(nested)
    assert len(binding.cells) == env.n


@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
# @spec TXG-TXN-002, TXG-TXN-003
def test_covered_steps_with_accepted_rows_read_nothing_on_the_host(
    covered, monkeypatch, lookahead
):
    """The same bodies on accepted rows: every case of TXG-EQ-004 and
    TXG-EQ-005 and a step of every CHUNK count with every number of rejected
    rows beside it, each replay under
    the detector, and still equal to the option-off transaction."""
    from vllm_nemotron_asr_streaming.nemotron_asr import state_scatter

    steps = covered(lookahead)
    env = steps.env
    eager.pause_in_host_only_functions(monkeypatch)
    nested: list[bool] = []
    nested_calls(monkeypatch, env, nested)
    steps.cells._programs.clear()  # rebuild the programs over the watched paths
    # The cell's commit runs the body's descriptors through ``advance``'s
    # executor name (``execute_body_scatters``), so both modules are bound.
    for module in (state_scatter, api.advance_module()):
        monkeypatch.setattr(
            module, "execute_masked_page_scatter_", eager.sync_free_scatter
        )
    seen = []

    def inside(key):
        detector = eager.SyncDetector()
        seen.append(detector)
        return detector

    steps.cells.inside = inside
    plans = [
        *masked_row_cases(env, lookahead).values(),
        *fresh_non_chunk_cases(env).values(),
    ]
    chunk, other = env.accepted(CC), env.accepted(OC)
    for k in range(1, N + 1):
        for e in range(0, N + 1 - k):
            plans.append([chunk] * k + [other] * e)
    failures = []
    for index, fixtures in enumerate(plans):
        check(steps, fixtures, failures, f"plan {index}")
    assert not failures, report(failures)
    assert_only_covered(steps, len(plans))
    assert seen and all(d.seen > 0 for d in seen)
    assert nested and all(nested), "a nested path ran outside the detector"
