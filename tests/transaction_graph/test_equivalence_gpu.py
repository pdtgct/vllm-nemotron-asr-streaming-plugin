# SPDX-License-Identifier: Apache-2.0
"""Covered steps equal the option-off transaction, on CUDA (TXG-EQ-001,
TXG-EQ-003 to TXG-EQ-005, TXG-MASK-002, TXG-MASK-005, TXG-COV-008,
TXG-CELL-005 to TXG-CELL-007).

Each test builds the runnable synthetic card's model with transaction graphs
on (``on_cuda``, ``support.txg_gpu``), drives scheduled steps, and
compares every covered step with the option-off transaction of the same row
plan on a copy of the pools (``GpuEnv.compare``). ``N = P_max`` unless a test
says otherwise, so every step is covered. The environments run the default
encoder capture sizes (no ``encoder_capture_sizes`` key) unless a test names
``"exact"``: at ``max_num_seqs`` 8 the sizes are 1, 2, 4 and 8, so the chunk
cells at 3 and at 5 to 7 nest a padded encoder entry. The environments run core's
default KV-cache sizing, the extensible KV cache, whose startup extends the
cache after post-warmup verification and before the first step.

TXG-EQ-003's replay set runs at the transaction level: composed steps
(``txg_transaction.replay_set``) through the binding's own ``execute`` over
the serving pools, each replaying its captured cell
(``txg_eager.CoveredSteps`` with the real cells), compared with the option-off
transaction of the same sub-plan on a copy of the same pools.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from support import txg_api as api
from support import txg_eager as eager
from support import txg_gpu as g
from support import txg_transaction as tx

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

N = 8

#: The scheduled token of the stream FLUSH row: a label of the runnable
#: synthetic card (a base-vocabulary token, below ``blank``), so neither a
#: carrier, the park (EOS) nor the continuation token.
FLUSH_TOKEN = 7


def assert_all_equal(records, *, covered=True):
    assert records, "no step reached execute"
    bad = [(i, r.problems) for i, r in enumerate(records) if r.problems]
    assert not bad, bad[:5]
    if covered:
        declined = [i for i, r in enumerate(records) if not r.covered]
        assert not declined, f"steps {declined} fell back"


def mixed_scenario(env, driver, *, silent_phase: bool = True):
    """Streams and files that exercise every case of TXG-EQ-004 (see
    ``txg_gpu.step_cases``), and two streams that each end with a non-CHUNK
    row as a direct engine stream client sends one (a park token and a
    label). A fresh request whose row is not a CHUNK fails at planning
    (REG-STATE-015), so no served step holds a fresh non-CHUNK row for the
    transaction's protocol checks to judge."""
    chunk = tx.chunk_samples(env.lookahead)
    park, label = int(env.config.eos_token_id), 7
    d = driver
    d.add_stream("s1", [{}, {}, {}, {"samples": 600, "final": True}])
    d.add_file("f1", int(2.5 * chunk))
    # Two streams that end below with a non-CHUNK row each.
    d.add_stream("p1", [{}, {}, {}, {}])
    d.add_stream("p2", [{}, {}, {}, {}])
    d.step()
    d.until_parked(["s1"])
    d.add_stream("s2", [{}, {"samples": 0, "final": True}], prompt=1)
    d.add_file("f2", 0)
    d.step()  # s1's next unit (continuing CHUNK) beside s2's first (fresh CHUNK)
    d.add_stream("s3", [{}, {}, {}])
    d.add_file("f3", 700)
    d.until_parked(["p1", "p2"])
    d.step(
        extra_new=[
            d.special("p1", park),
            d.special("p2", label),
        ]
    )
    d.run(120)
    if silent_phase:
        with env.silent():
            d.add_stream("s4", [{}, {}, {"samples": 300, "final": True}])
            d.add_file("f4", int(1.5 * chunk))
            d.add_stream("s5", [{}, {}])
            d.run(80)


# @spec TXG-EQ-001, TXG-EXEC-008, TXG-COV-008, TXG-CELL-005
@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
def test_every_covered_step_equals_the_option_off_transaction(on_cuda, lookahead):
    env = on_cuda(startup=True, lookahead=lookahead, n=N)
    records = env.compare()
    driver = g.Driver(env)
    mixed_scenario(env, driver)
    assert_all_equal(records)
    splits = [
        r for r in records if 0 < int(r.plan.is_chunk.sum()) < len(r.plan.request_ids)
    ]
    assert splits, "no split step ran"
    interleaved = [
        r
        for r in splits
        if r.plan.is_chunk.tolist() != sorted(r.plan.is_chunk.tolist(), reverse=True)
    ]
    assert interleaved, "no split step interleaved CHUNK and echo rows"


# @spec TXG-EQ-004, TXG-MASK-005
def test_each_masked_row_case_is_exact(on_cuda):
    env = on_cuda(startup=True, lookahead=0, n=N)
    records = env.compare()
    driver = g.Driver(env)
    mixed_scenario(env, driver)
    assert_all_equal(records)
    seen = set()
    for record in records:
        seen |= g.step_cases(record, env, driver)
    required = {
        "first chunk among continuing rows",
        "file first step",
        "regular chunk",
        "silent chunk",
        "final tail with samples",
        "empty final tail",
        "zero-sample file",
        "drain step",
        "end step as REPLAY",
        "end step as FLUSH",
        "armed echo on a file CHUNK row",
        "split step mixing file and stream rows in both kinds",
    }
    missing = required - seen
    assert not missing, f"the scenario never covered {sorted(missing)}"


# @spec TXG-EQ-005
def test_160_ms_rows_are_exact(on_cuda):
    env = on_cuda(startup=True, lookahead=1, n=N)
    records = env.compare()
    d = g.Driver(env)
    oversize = tx.chunk_samples(1)
    assert oversize == 2560
    d.add_stream("one", [{"samples": 1500, "final": True}])
    d.add_stream("a", [{}, {}, {"samples": 800, "final": True}])
    d.add_stream("b", [{}, {}, {}, {}])
    d.step()
    d.lockstep(["a", "b"])
    d.lockstep(["a", "b"])  # a's final tail beside b's regular chunk
    d.until_parked(["a"])  # a's drains: the last REPLAY drain emits park
    # a's FLUSH: a non-CHUNK row of the drained, finalized stream with no
    # pending echo, as a direct engine stream client sends it. After REPLAY
    # drains, plugin scheduling sends no FLUSH row: the last drain already
    # parked the stream. (Plugin scheduling ends with a FLUSH row only when
    # the final tail queued nothing; transcription design, role derivation.)
    d.step(only=["a"], extra_new=[d.special("a", FLUSH_TOKEN)])
    d.add_stream("big", [{}, {"samples": oversize, "final": True, "oversize": True}])
    d.add_stream("c", [{}, {}])
    d.step(only=["big", "c"])
    d.lockstep(["big", "c"])
    d.run(60)
    assert_all_equal(records)
    seen = set()
    for record in records:
        seen |= g.step_cases(record, env, d)
    required = {
        "one-chunk session",
        "final tail among regular continuing rows",
        "drain step",
        "stream FLUSH",
        "oversized final tail",
    }
    assert not required - seen, sorted(required - seen)
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
        ROW_STATUS_FINAL_OVERSIZE,
    )

    oversized = [
        (r, i)
        for r in records
        if r.covered
        for i, rid in enumerate(r.plan.request_ids)
        if rid == "big"
        and bool(r.plan.is_chunk[i])
        and int(r.inputs_embeds[i, tx.H_FINAL])
    ]
    assert oversized
    record, i = oversized[0]
    assert int(record.status[i]) & ROW_STATUS_FINAL_OVERSIZE
    others = [j for j in range(len(record.plan.request_ids)) if j != i]
    assert all(int(record.status[j]) == 0 for j in others)
    assert any("big" in failed for _, failed in env.runner.commit_log), (
        "the oversized request did not fail"
    )


def one_kind_steps(env, driver, kind: str, n: int):
    """For each count 1..n, one step of exactly that many rows of ``kind``:
    CHUNK rows are units delivered to parked streams; echo rows are drains of
    streams with queued labels. Streams take slots in descending order and
    alternate prompts, so block indices, row orders and prompts differ from
    the capture rows (every one on block 0). The counts rise from 1 to ``n``
    and fall
    back to 1, so a cell at ``k`` runs after larger steps left rows beyond
    ``k`` in its arena section."""
    d = driver
    ids = [f"{kind[0]}{i}" for i in range(n)]
    for i, r in enumerate(ids):
        d.add_stream(r, [{} for _ in range(2 * n + 2)], prompt=i % 2)
    d.step(only=ids)  # every first chunk
    for k in [*range(1, n + 1), *range(n - 1, 0, -1)]:
        if kind == "chunk":
            d.until_parked(ids)
            d.step(only=ids[:k])
        else:
            d.until_parked(ids)
            d.step(only=ids)  # next units: every stream queues labels
            waiting = [r for r in ids if not d.parked(r)]
            if len(waiting) < k:
                continue
            d.step(only=waiting[:k])


# @spec TXG-EQ-003, TXG-CELL-003, TXG-EXEC-005, TXG-MASK-002
@pytest.mark.parametrize("kind", [api.CHUNK, api.ECHO])
def test_each_cell_equals_its_sub_plan_at_every_count(on_cuda, kind):
    env = on_cuda(startup=True, lookahead=0, n=N)
    records = env.compare()
    driver = g.Driver(env)
    one_kind_steps(env, driver, kind, N)
    assert_all_equal(records)
    counts = set()
    for record in records:
        k = int(record.plan.is_chunk.sum())
        e = len(record.plan.request_ids) - k
        if kind == api.CHUNK and e == 0:
            counts.add(k)
        if kind == api.ECHO and k == 0:
            counts.add(e)
    assert set(range(1, N + 1)) <= counts, sorted(counts)


def covered_cuda(env, monkeypatch) -> eager.CoveredSteps:
    """Composed steps through ``env``'s started binding over its serving
    pools, each replay running its real captured cell: the transaction
    environment is built over the runner while the binding declines every
    step (``txg_transaction.env_from_runner``)."""
    binding = env.binding
    with monkeypatch.context() as patch:
        patch.setattr(binding, "execute", lambda *args, **kwargs: None)
        tenv = tx.env_from_runner(
            env.runner,
            env.model,
            env.state,
            lookahead=env.lookahead,
            capacity=env.capacity,
            monkeypatch=patch,
            device="cuda",
        )
    return eager.CoveredSteps(tenv, SimpleNamespace(binding=binding))


#: TXG-EQ-003's CUDA configurations: ``(lookahead, N, max_num_seqs,
#: hf-overrides)``. ``80ms-n25`` runs ``N`` 25 at ``max_num_seqs`` 26, whose
#: sizes 1, 2, 4, 8, 16, 24 and 26 run the counts 17 to 24 at 24 (a size no
#: power of two gives) and 25 at 26 (``S(K) > N``); ``80ms-exact`` is the
#: regression control of ``encoder_capture_sizes`` ``"exact"``.
EQ003_CUDA = {
    "80ms": (0, N, None, {}),
    "160ms": (1, N, None, {}),
    "80ms-n25": (0, 25, 26, {}),
    "80ms-exact": (0, N, None, {"encoder_capture_sizes": "exact"}),
}


@pytest.mark.parametrize("kind", [api.CHUNK, api.ECHO])
@pytest.mark.parametrize("config", list(EQ003_CUDA))
# @spec TXG-EQ-003, TXG-MASK-001, TXG-CAP-005
def test_each_captured_cell_equals_its_fresh_continuing_and_mixed_sub_plans(
    on_cuda, monkeypatch, config, kind
):
    """For the same captured cell at every count from 1 to ``N``: one
    sub-plan of fresh rows whose recycled pages hold sentinel patterns (NaN,
    ±Inf or random bits), one of continuing rows whose pages hold nonzero
    state distinct from the null page, and, at every count of 2 or more, one
    mixing fresh and continuing rows; each replay equals the option-off
    transaction bit for bit, every page compared as well as the outputs. The
    capture rows all name block 0, so the self-check cannot separate the
    initial-state index's arms or see a baked page address; these replays
    do."""
    lookahead, n, max_num_seqs, overrides = EQ003_CUDA[config]
    env = on_cuda(
        startup=True,
        lookahead=lookahead,
        n=n,
        max_num_seqs=max_num_seqs,
        overrides=overrides,
    )
    cells = {key: cell for key, cell in env.binding.cells.items()}
    steps = covered_cuda(env, monkeypatch)
    failures = []
    for count in range(1, n + 1):
        key = (env.geometry, kind, count)
        before = dict(env.counters().get("replays", {}))
        sub_plans = tx.replay_set(steps.env, kind, count, seed=count)
        assert len(sub_plans) == (3 if count >= 2 else 2)
        for label, step in sub_plans:
            problems = steps.compare(step)
            if problems:
                failures.append((label, problems))
        after = dict(env.counters().get("replays", {}))
        grown = {
            k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)
        }
        assert grown == {key: len(sub_plans)}, (count, grown)
        assert env.binding.cells[key] is cells[key], "the cell was recaptured"
    assert not failures, failures[:5]


# @spec TXG-MASK-002
def test_fresh_and_continuing_chunk_rows_replay_one_chunk_cell(on_cuda):
    env = on_cuda(startup=True, lookahead=0, n=N)
    records = env.compare()
    d = g.Driver(env)
    d.add_stream("s1", [{}, {}])
    d.step()
    d.until_parked(["s1"])
    d.add_stream("s2", [{}])
    before = env.counters().get("replays", {})
    d.step(only=["s1", "s2"])
    after = env.counters().get("replays", {})
    key = (env.geometry, api.CHUNK, 2)
    assert after.get(key, 0) - before.get(key, 0) == 1
    assert sum(after.values()) - sum(before.values()) == 1
    assert_all_equal(records)


def cell_and_option_off_runs(on_cuda, monkeypatch, **kwargs):
    """Start an option-on environment with a :class:`txg_eager.StagingSpy`
    installed before startup; then, for every count from 1 to ``N``, run one
    step of that many continuing CHUNK rows as the option-off transaction.
    Returns the environment, the spy and, per count, the encoder and decoder
    records of the chunk cell's warm-ups and capture and of the option-off
    step."""
    env = on_cuda(startup=False, lookahead=0, **kwargs)
    spy = eager.StagingSpy(env.model).install(monkeypatch)
    env.core.startup()
    graphs = api.graph_module()
    phases = (graphs.PHASE_WARMUPS, graphs.PHASE_CAPTURE)
    steps = covered_cuda(env, monkeypatch)
    runs = {}
    for count in range(1, env.n + 1):
        key = (env.geometry, api.CHUNK, count)
        cell = SimpleNamespace(
            encoder=[
                r for r in spy.encoder if r["cell"] == key and r["phase"] in phases
            ],
            decoder=[
                d for d in spy.decoder if d["cell"] == key and d["phase"] in phases
            ],
            requests=[t for c, t in spy.decoder_requests if c == key],
        )
        encoder_mark, decoder_mark = len(spy.encoder), len(spy.decoder)
        label, step = tx.replay_set(steps.env, api.CHUNK, count, seed=count)[1]
        assert label.endswith("continuing"), label
        steps.env.run(step)
        off = SimpleNamespace(
            encoder=spy.encoder[encoder_mark:], decoder=spy.decoder[decoder_mark:]
        )
        runs[count] = (cell, off)
    return env, spy, runs


# @spec TXG-CELL-006
def test_a_chunk_cell_replays_the_option_off_decoder_tier(on_cuda, monkeypatch):
    """Each chunk cell's program requests the uncaptured decoder at the tier
    the option-off transaction replays for a step of the same CHUNK count,
    and the decoder entry the cell's warm-ups and capture run is that tier:
    observed at the decoder's entry calls, not read from the cell's label."""
    env, spy, runs = cell_and_option_off_runs(on_cuda, monkeypatch, n=N)
    for count, (cell, off) in runs.items():
        assert [d["mode"] for d in off.decoder] == [spy.graph_mode], (count, off)
        (tier,) = {d["tier"] for d in off.decoder}
        assert cell.requests == [tier], (count, cell.requests, tier)
        # Three warm-ups and the capture, one decoder call each.
        assert [d["tier"] for d in cell.decoder] == [tier] * 4, (count, cell.decoder)
        assert all(d["mode"] == spy.eager_mode for d in cell.decoder), count


@pytest.mark.parametrize(
    "n, max_num_seqs, overrides",
    [
        (N, None, {}),
        (N, None, {"encoder_capture_sizes": "exact"}),
        (25, 26, {}),
    ],
    ids=["default-sizes", "exact", "n25"],
)
# @spec TXG-CELL-007
def test_a_chunk_cell_runs_the_option_off_encoder_entry(
    on_cuda, monkeypatch, n, max_num_seqs, overrides
):
    """Each chunk cell's warm-ups and capture stage its ``K`` rows into the
    encoder entry the option-off transaction replays for a step of ``K``
    CHUNK rows: the same capture size and entry, with the same masked rows
    at each eager warm-up; observed at each leg's staging call, not read from
    the cell's label. Under the default sizes at ``max_num_seqs`` 8 the
    counts 3 and 5 to 7 pad; at 26 the counts 17 to 24 run 24 and 25 runs
    26."""
    env, spy, runs = cell_and_option_off_runs(
        on_cuda, monkeypatch, n=n, max_num_seqs=max_num_seqs, overrides=overrides
    )
    padded = 0
    for count, (cell, off) in runs.items():
        assert [r["mode"] for r in off.encoder] == [spy.graph_mode], (count, off)
        (replayed,) = off.encoder
        assert replayed["live"] == count, (count, replayed)
        if overrides:
            assert replayed["size"] == count, (count, replayed)
        padded += replayed["size"] > count
        assert len(cell.encoder) == 4, (count, cell.encoder)
        for record in cell.encoder:
            assert record["mode"] == spy.eager_mode, count
            assert (record["live"], record["size"]) == (count, replayed["size"])
            assert record["entry"] == replayed["entry"], count
            assert record["key"] == replayed["key"], count
        warm = [r for r in cell.encoder if r["masked"] is not None]
        assert len(warm) == 3, (count, len(warm))
        for record in (replayed, *warm):
            assert spy.masked_rows_hold_the_mask(record), (count, record["mode"])
    # The counts off the size list: 3 and 5 to 7 at 8; at 26, every count
    # from 1 to 25 but 1, 2, 4, 8, 16 and 24.
    assert padded == (0 if overrides else {8: 4, 26: 19}[env.max_num_seqs]), padded


# @spec TXG-CELL-005
def test_bindings_keep_the_callables_they_hand_out(on_cuda):
    """The dense decode binding returns the same callable per graph key, and
    the encoder binding the same transition per count, on every call."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import DecodeRequest

    env = on_cuda(startup=True, lookahead=0, n=N)
    resolver = env.model._decode_resolver
    for count in range(1, N + 1):
        request = DecodeRequest(
            geometry=env.geometry,
            execution_batch_size=count,
            graph_covers_decode=True,
            ready_decode_buckets=1,
            execution_tier_limit=env.model._decode_graph_binding.execution_tier(count),
        )
        assert resolver(request).decode_fn is resolver(request).decode_fn, count
    encoder = env.model._encoder_execution
    for count in range(1, N + 1):
        first = encoder.uncaptured_transition(geometry=env.geometry, count=count)
        again = encoder.uncaptured_transition(geometry=env.geometry, count=count)
        assert first is again, count
