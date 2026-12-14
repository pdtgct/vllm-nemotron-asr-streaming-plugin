# SPDX-License-Identifier: Apache-2.0
"""Freshness and planned-rejection masks of the transaction body with
transaction graphs off, on CPU (TXG-MASK-001, TXG-MASK-002, TXG-MASK-006,
TXG-MASK-007), and the null page the cells bake in (TXG-CELL-004). The file
masks (TXG-MASK-003, TXG-MASK-004) are gone with the file rows.

TXG-MASK-001's sentinel check is ``test_equivalence.py``'s
``test_recycled_pages_of_fresh_rows_do_not_matter``. The cell checks
(TXG-MASK-002's one launch, TXG-MASK-005) are in ``test_exec_gpu.py``; the
capture's null-page checks (TXG-CAP-004, TXG-CAP-008) are in
``test_capture.py``. A fallback step's one CHUNK bucket (TXG-MASK-002) runs
through the model state with transaction graphs on, through the fake-capture
seam (``on_cpu``).
"""

from __future__ import annotations

import dataclasses
import logging

import pytest
import torch
from support import txg_api as api
from support import txg_transaction as tx
from support.txg_fakes import with_planned_rejection
from torch.utils._python_dispatch import TorchDispatchMode

pytestmark = pytest.mark.engine

CC = ("chunk", False)
CF = ("chunk", True)
OC = ("other", False)
OF = ("other", True)


def same_outputs(a, b) -> bool:
    """Whether two outcomes hold the same output ring rows, bit for bit."""
    return all(tx.same_bits(getattr(a, f), getattr(b, f)) for f in tx.OUTPUTS)


def book_slots():
    from vllm_nemotron_asr_streaming.nemotron_asr import rnnt

    return rnnt


# @spec TXG-MASK-001
@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
def test_a_fresh_row_starts_from_the_initial_book(txn_env, lookahead):
    """A fresh CHUNK row's stored book holds its admitted prompt and geometry
    whatever its recycled page held."""
    rnnt = book_slots()
    env = txn_env(lookahead)
    cont_page = env.accepted(OC).page
    for config in (CF,):
        fresh = env.accepted(config).but(page=cont_page)
        out = env.run(env.compose([fresh]))
        assert int(out.status[0]) == 0
        book = out.pools.tensors["book_pool"][1]
        assert int(book[rnnt.QUEUE_PROMPT]) == fresh.prompt
        assert int(book[rnnt.BOOK_GEOMETRY]) == fresh.geometry
        clean = env.run(env.compose([env.accepted(config)]))
        assert same_outputs(out, clean)
        assert not out.pools.differences(clean.pools, blocks=[1])


class GatherWatch(TorchDispatchMode):
    """Records each ``index_select`` on a named resident pool (the pool's
    name and the index's values) and each ``masked_fill`` whose input is such
    a gather's output or a view of it."""

    def __init__(self, pools: tx.Pools) -> None:
        super().__init__()
        self.names = {
            (t.data_ptr(), tuple(t.shape), tuple(t.stride())): name
            for name, t in pools.flat()
        }
        self.gathers: list[tuple[str, list[int]]] = []
        self.fills: list[str] = []
        # Gather outputs, kept alive so that no address is reused.
        self._outputs: list[tuple[torch.Tensor, str]] = []

    def _gathered(self, t: object) -> str | None:
        if not isinstance(t, torch.Tensor):
            return None
        ptr = t.untyped_storage().data_ptr()
        for out, name in self._outputs:
            if out.untyped_storage().data_ptr() == ptr:
                return name
        return None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func.overloadpacket.__name__.startswith("masked_fill"):
            name = self._gathered(args[0])
            if name is not None:
                self.fills.append(name)
        out = func(*args, **kwargs)
        if func is torch.ops.aten.index_select.default:
            source = args[0]
            name = self.names.get(
                (source.data_ptr(), tuple(source.shape), tuple(source.stride()))
            )
            if name is not None:
                self.gathers.append((name, args[2].tolist()))
                self._outputs.append((out, name))
        return out


def watch_body(env, step, pools):
    """Run the option-off transaction of ``step`` on ``pools`` with its body
    under a :class:`GatherWatch`."""
    advance = api.advance_module()
    real = api.phase_function(api.PHASES[1])
    watches = []

    def watched(*args, **kwargs):
        watch = GatherWatch(pools)
        watches.append(watch)
        with watch:
            return real(*args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(advance, api.PHASES[1], watched)
        out = env.run(step, pools=pools)
    assert len(watches) == 1
    return watches[0], out


# @spec TXG-MASK-001, TXG-MASK-007
@pytest.mark.parametrize("endpoint", [False, True], ids=["endpoint-off", "on"])
def test_fresh_rows_gather_zero_initial_state_from_the_null_page(txn_env, endpoint):
    """Every gather of a zero-initial state tensor reads the null page (block
    0) for each fresh row and the row's own page for each continuing row; the
    endpoint book of a row without an endpoint policy is gathered from the
    null page too, so the row never reads its own (REG-STATE-020); the book is
    gathered by the rows' own pages; no gathered state is overwritten by a
    fill (one select on the gather index, not one per state tensor); and the
    null-page gather is read-only: the null page is unchanged."""
    env = txn_env(0)
    configs = [CF, CC, OF, OC]
    rows = [env.accepted(c) for c in configs]
    step = env.compose(rows, endpoint=endpoint)
    null = int(step.plan.null_block_id)
    blocks = step.plan.state_indices_p.tolist()
    fresh = [f.fresh for f in rows]
    chunk = [f.kind == "chunk" for f in rows]
    assert null not in blocks
    initial = [null if fresh[i] else blocks[i] for i in range(len(rows))]
    # ``compose`` gives every live CHUNK row a policy when ``endpoint`` is set.
    endpoint_index = [
        initial[i] if endpoint and chunk[i] else null for i in range(len(rows))
    ]
    expected = {
        # step-level gathers (queue, counters, endpoint pages): every row
        len(rows): initial,
        # the CHUNK bucket's gathers (encoder, frontend, predictor state)
        sum(chunk): [v for v, c in zip(initial, chunk) if c],
    }
    assert len(expected) == 2, "the step must tell the two gather kinds apart"
    assert null == 0, "the null page is block 0"
    pools = step.pools.clone()
    before = pools.clone()
    watch, out = watch_body(env, step, pools)
    assert not out.pools.differences(before, blocks=[null]), "the null page changed"
    zero_initial = {name for name, _ in step.pools.flat()} - {"book_pool"}
    seen = {name for name, _ in watch.gathers}
    assert zero_initial <= seen, sorted(zero_initial - seen)
    for name, index in watch.gathers:
        if name == "book_pool":
            assert list(index) == blocks, name
        elif name == "endpoint_book_pool":
            assert list(index) == endpoint_index, (name, index)
        else:
            assert list(index) == expected[len(index)], (name, index)
    assert watch.fills == [], f"fills of gathered state: {sorted(set(watch.fills))}"


def nonzero(pages: dict[str, torch.Tensor]) -> list[str]:
    """The names of the pages in ``pages`` that hold a nonzero byte."""
    return [
        name
        for name, t in pages.items()
        if bool(t.contiguous().view(torch.uint8).ne(0).any())
    ]


# @spec TXG-MASK-007, TXG-MASK-006
@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
@pytest.mark.parametrize("endpoint", [False, True], ids=["endpoint-off", "on"])
def test_no_transaction_stores_to_the_null_page(txn_env, lookahead, endpoint):
    """A step of every row configuration, rejected fresh and continuing rows,
    a planning-failed row and CUDA-graph padding entries leaves the null page
    zero, while its accepted fresh row stores its own page."""
    env = txn_env(lookahead)
    rejections = tx.rejection_fixtures(env)
    rejected = [rejections[config][0][1] for config in (CF, CC) if rejections[config]]
    assert any(f.fresh for f in rejected) and any(not f.fresh for f in rejected)
    accepted = [env.accepted(c) for c in tx.CONFIGS]
    rows = accepted + rejected + [env.accepted(CF)]
    step = env.compose(rows, endpoint=endpoint)
    planned = [False] * len(rows)
    planned[tx.CONFIGS.index(CF)] = True
    step.plan = with_planned_rejection(step.plan, planned)
    null = int(step.plan.null_block_id)
    # Two padding entries in the decode indices, as a padded CUDA-graph batch
    # carries them: they name the null block and never enter the body.
    step.plan = dataclasses.replace(
        step.plan, state_indices_d=torch.full((2, 1), null, dtype=torch.int64)
    )
    assert not nonzero(step.pools.page(null))
    before = step.pools.clone()
    out = env.run(step)
    status = [int(s) for s in out.status.tolist()]
    assert all(s != 0 for s in status[len(accepted) : -1]), status
    assert status[tx.CONFIGS.index(CF)] != 0, status
    assert not nonzero(out.pools.page(null))
    assert not out.pools.differences(before, blocks=[null])
    stored = [
        i
        for i, f in enumerate(rows)
        if f.fresh and status[i] == 0 and out.pools.differences(before, blocks=[i + 1])
    ]
    assert stored, "no accepted fresh row stored its own page"


# @spec TXG-MASK-007
def test_no_driven_step_stores_to_the_null_page(txn_env):
    """The real steps of streams (fresh and continuing rows) leave the serving
    pools' null page zero, before every step and after the last."""
    for lookahead in (0, 1):
        env = txn_env(lookahead)
        assert len(env.drive_null_pages) > 2
        for i, page in enumerate(env.drive_null_pages):
            assert not nonzero(page), (lookahead, i, nonzero(page))


# @spec TXG-CELL-004, TXG-COV-005, TXG-MASK-001
def test_cells_bake_in_the_null_page(on_cpu, monkeypatch, caplog):
    """Each cell's signature holds the null block ID of its capture rows' plan;
    a covered step whose plan names another null block falls back by
    ``signature`` with field ``null_page``, so no cell gathers a fresh row's
    initial state from a page other than the one it was captured with."""
    from support import txg_eager as eager
    from support import txgcap_harness as t

    run = on_cpu(n=3, max_num_seqs=3)
    steps = eager.build_covered(monkeypatch, run)
    env = steps.env
    binding = api.binding_of(env.model)
    for key, cell in binding.cells.items():
        assert dict(cell.signature)["null_page"] == 0, key
    caplog.set_level(logging.WARNING)
    step = env.compose([env.accepted(c) for c in (CF, OC)])
    assert steps.run(step) is not None, "the unchanged plan is covered"
    free = env.capacity - 1
    assert free not in step.plan.state_indices_p.tolist(), env.capacity
    before = dict(t.counter(run.env, "fallbacks"))
    moved = dataclasses.replace(step.plan, null_block_id=free)
    assert steps.run(step, plan=moved) is None
    after = dict(t.counter(run.env, "fallbacks"))
    key = ("signature", api.CHUNK, 1)
    assert after.get(key, 0) - before.get(key, 0) == 1, after
    assert any(
        "null_page" in r.getMessage() and "signature" in r.getMessage().lower()
        for r in caplog.records
        if r.levelno == logging.WARNING
    ), "no WARNING names null_page"


# @spec TXG-MASK-002
def test_fresh_and_continuing_chunk_rows_share_one_bucket(txn_env):
    env = txn_env(0)
    requests = []
    resolver = tx.wrap_decode_resolver(
        env, lambda request, args: requests.append(request)
    )
    transitions = []
    real = env.kwargs["encoder_transition"]

    def transition(*args, **kwargs):
        transitions.append(int(args[0].shape[0]))
        return real(*args, **kwargs)

    rows = [env.accepted(c) for c in (CF, CC, OC, CF, CC, OF)]
    env.run(env.compose(rows), decode_resolver=resolver, encoder_transition=transition)
    assert len(requests) == 1, requests
    assert requests[0].execution_batch_size == 4
    assert transitions == [4], transitions


def _spy_buckets(monkeypatch):
    """Record the CHUNK-row count of every CHUNK bucket the transaction
    runs (``advance.advance_chunk_bucket``)."""
    advance = api.advance_module()
    real = advance.advance_chunk_bucket
    sizes = []

    def bucket(core, env, state, **kwargs):
        sizes.append(int(env.shape[0]))
        return real(core, env, state, **kwargs)

    monkeypatch.setattr(advance, "advance_chunk_bucket", bucket)
    return sizes


# @spec TXG-MASK-002, TXG-COV-003, TXG-COV-004, TXG-COV-014
@pytest.mark.parametrize("why", ["k-above-n", "multi-token"])
def test_a_fallback_step_launches_no_cell_and_keeps_one_chunk_bucket(
    on_cpu, monkeypatch, why
):
    """With transaction graphs on at ``N = 2``, a step that falls back, with
    ``K = 3 > N`` or with a multi-token row, launches no cell and runs its
    CHUNK rows in the option-off transaction's one CHUNK bucket, never split
    by freshness (the ``k-above-n`` step holds two continuing rows and a fresh
    one). The first step (three fresh CHUNK rows, ``K > N``) also falls back,
    so the continuing rows carry real state. The ``multi-token`` step holds
    fresh rows only: a live stream's later input reaches core as a cached
    input delivery, which the multi-token step builder
    (``support.txg_steps``) does not lay out."""
    from support import txg_steps as steps
    from support import txgcap_harness as t

    run = on_cpu(n=2, max_num_seqs=4)
    env, core = run.env, run.core
    core.startup()
    first = [t.stream_unit(env, r) for r in ("c1", "c2", "c3")]
    steps.token_step(env.runner, *first, handles={"c1": 1, "c2": 2, "c3": 3})
    sizes = _spy_buckets(monkeypatch)
    replays = env.fake.replay_count
    continuing = [t.stream_unit(env, r, sequence=1) for r in ("c1", "c2")]
    fresh = t.stream_unit(env, "c4")
    if why == "k-above-n":
        handles = {"c1": 1, "c2": 2, "c4": 4}
        steps.token_step(env.runner, *continuing, fresh, handles=handles)
        expected = 3
    else:
        wide = steps.with_tokens(
            t.stream_unit(env, "w"), int(env.config.audio_chunk_token_id)
        )
        handles = {"c4": 4, "c5": 5, "w": 6}
        steps.token_step(
            env.runner,
            fresh,
            t.stream_unit(env, "c5"),
            wide,
            counts={"w": 2},
            handles=handles,
        )
        expected = 2
    assert env.fake.replay_count == replays, "a fallback step launched a cell"
    assert sizes == [expected], f"CHUNK buckets {sizes}, expected one of {expected}"


TOKENS = ("placeholder", "park", "file_carrier", "continuation", "label")


def token_value(env, name, fixture):
    return (
        {
            "placeholder": env.placeholder,
            "park": env.park,
            "file_carrier": int(env.config.file_carrier_token_id),
            "continuation": int(env.config.continuation_token_id),
            "label": 7,
        }[name]
        if name != "own"
        else fixture.token
    )


# @spec TXG-MASK-006, TXG-COV-010
@pytest.mark.parametrize("config", tx.CONFIGS, ids=tx.config_name)
@pytest.mark.parametrize("bound_as", ["other", "own"])
def test_the_planned_rejection_bit_rejects_any_row(txn_env, config, bound_as):
    """Whatever the row's kind, fresh bit or scheduled token, its
    planned-rejection bit gives it the planned-rejection status, its pages stay
    as they were, and the other rows of the step are unaffected."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        ROW_STATUS_PLANNED_REJECTION,
    )

    env = txn_env(0)
    neighbours = [env.accepted(CC), env.accepted(CF)]
    for token in TOKENS + ("own",):
        fixture = env.accepted(config)
        fixture = fixture.but(token=token_value(env, token, fixture))
        if bound_as == "other":
            fixture = fixture.but(kind="other", deadline=0)
        rows = [neighbours[0], fixture, neighbours[1]]
        step = env.compose(rows)
        before = step.pools.clone()
        clean = env.run(step)
        step.plan = with_planned_rejection(step.plan, [False, True, False])
        out = env.run(step)
        assert int(out.status[1]) == ROW_STATUS_PLANNED_REJECTION, (
            config,
            bound_as,
            token,
        )
        assert bool(out.failed[1]) and int(out.num_sampled[1]) == 0
        assert not out.pools.differences(before, blocks=[2]), (config, bound_as, token)
        for i in (0, 2):
            assert int(out.status[i]) == int(clean.status[i]), (config, token, i)
            for field in tx.OUTPUTS:
                assert tx.same_bits(getattr(out, field)[i], getattr(clean, field)[i]), (
                    config,
                    token,
                    i,
                    field,
                )
        assert not out.pools.differences(clean.pools, blocks=[1, 3])


# @spec TXG-MASK-006
def test_the_planned_rejection_bit_is_a_plan_vector(plan_builder):
    plan = plan_builder("cxo")
    assert plan.planned_rejection.dtype == torch.bool
    assert plan.planned_rejection.tolist() == [False, True, False]
    assert plan.is_chunk.tolist() == [True, False, False]
