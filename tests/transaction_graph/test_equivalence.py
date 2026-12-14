# SPDX-License-Identifier: Apache-2.0
"""Split equivalence of the option-off transaction and its exactness
obligations (TXG-EQ-002, TXG-EQ-006 to TXG-EQ-010), and the CPU part of
TXG-EQ-003.

These run the option-off transaction on composed steps
(``support.txg_transaction``): row fixtures from real steps of the runnable
synthetic card, each row on its own block. TXG-EQ-002 runs on CPU
(``engine``) and on CUDA (``gpu``). The covered-step equivalences
(TXG-EQ-001, TXG-EQ-003 to TXG-EQ-005) are in ``test_equivalence_gpu.py``;
TXG-EQ-003's sub-plans (``txg_transaction.replay_set``: fresh rows over
sentinel recycled pages, continuing rows over live pages distinct from the
null page, mixed rows at counts of 2 or more) also run here through each
cell's body on CPU (``support.txg_eager``), which is what a replay of the
captured cell computes; the graph itself is the ``gpu`` leg's.

Cost: the bounded enumeration of TXG-EQ-002 runs about 1,000 option-off
transactions per geometry and endpointing setting (a few minutes on CPU in
all). The exhaustive CPU cases (3- and 4-row plans, the random plans) are
marked ``slow``: a developer loop deselects them with ``-m "not slow"``; the
tier record requires them. The 1- and 2-row plans, the rejection plans and a
small random smoke run stay unmarked.

Seed policy (TXG-EQ-002's random plans): every run draws its plans from
``random.Random(seed)`` with ``seed`` taken unchanged from the preregistered
seed list ``SEED_LIST``, the same listed seed for each geometry and
endpointing setting. A run uses ``SEED_LIST[0]``; ``TXG_EQ002_SEED_INDEX``
selects the next listed seed for a rerun the preregistered record calls for.
A failing plan is reported with its seed and index.
"""

from __future__ import annotations

import itertools
import os
import random

import pytest
import torch
from support import txg_transaction as tx

CONFIGS = tx.CONFIGS

#: The preregistered seed list of TXG-EQ-002's random plans (see the module
#: docstring for the seed policy).
SEED_LIST = (20261114, 20261115, 20261116)
RANDOM_PLANS = 500
SMOKE_PLANS = 25
RANDOM_MAX_ROWS = 16


def run_seed() -> int:
    return SEED_LIST[int(os.environ.get("TXG_EQ002_SEED_INDEX", "0"))]


#: The exhaustive cases: slow on CPU (``engine``), ``gpu`` on CUDA.
EXHAUSTIVE = [
    pytest.param("cpu", marks=[pytest.mark.engine, pytest.mark.slow], id="cpu"),
    pytest.param("cuda", marks=[pytest.mark.engine, pytest.mark.gpu], id="cuda"),
]

DEVICES = [
    pytest.param("cpu", marks=pytest.mark.engine, id="cpu"),
    pytest.param("cuda", marks=[pytest.mark.engine, pytest.mark.gpu], id="cuda"),
]


@pytest.fixture
def env_for(txn_env, request):
    """``env_for(lookahead, device)``: the cached CPU environment, or a CUDA
    environment built for the test (its segment graphs need the test's
    distributed environment)."""
    built = {}

    def get(lookahead: int, device: str):
        if device == "cpu":
            return txn_env(lookahead)
        if (lookahead, device) not in built:
            request.getfixturevalue("single_process_dist")
            tmp = request.getfixturevalue("tmp_path")
            built[(lookahead, device)] = tx.build_env(
                tmp / f"cuda-{lookahead}", lookahead, device="cuda"
            )
        return built[(lookahead, device)]

    return get


def check(env, fixtures, endpoint, failures, label):
    problems = env.split_identity(env.compose(fixtures, endpoint=endpoint))
    if problems:
        failures.append((label, [f.name for f in fixtures], problems))


def report(failures, limit=10):
    lines = [f"{len(failures)} plans failed the split identity"]
    for label, names, problems in failures[:limit]:
        lines.append(f"  {label}: {names}: {problems}")
    return "\n".join(lines)


# @spec TXG-EQ-002
def test_the_enumeration_bound_is_340_plans():
    assert len(CONFIGS) == 4
    assert sum(len(CONFIGS) ** p for p in range(1, 5)) == 340


@pytest.mark.parametrize("device", DEVICES)
# @spec TXG-EQ-002
def test_accepted_fixtures_are_accepted(env_for, device):
    """Every configuration the planner produces has an accepted fixture; the
    non-CHUNK rows (failed at planning) are reported with their status."""
    for lookahead in (0, 1):
        env = env_for(lookahead, device)
        for config in CONFIGS:
            fixture = env.accepted(config)
            if config[0] == "chunk":
                assert fixture.status == 0, (lookahead, fixture.name, fixture.status)
            else:
                # A non-CHUNK row failed at planning: it reports its
                # planned-rejection bit.
                assert fixture.status is not None


@pytest.mark.parametrize(
    "rows, device",
    [
        *[
            pytest.param(r, d.values[0], marks=d.marks, id=f"rows{r}-{d.id}")
            for r in (1, 2)
            for d in DEVICES
        ],
        *[
            pytest.param(r, d.values[0], marks=d.marks, id=f"rows{r}-{d.id}")
            for r in (3, 4)
            for d in EXHAUSTIVE
        ],
    ],
)
@pytest.mark.parametrize("endpoint", [False, True], ids=["endpoint-off", "endpoint-on"])
@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
# @spec TXG-EQ-002
def test_split_identity_on_every_accepted_plan(
    env_for, device, endpoint, lookahead, rows
):
    """``T(R)`` equals the merge of ``T(R|C)`` and ``T(R|O)`` for every plan
    of ``rows`` rows over every assignment of kind and fresh bit (the four
    configurations: ``4 + 16 + 64 + 256 = 340`` plans of up to four rows)."""
    env = env_for(lookahead, device)
    failures = []
    for configs in itertools.product(CONFIGS, repeat=rows):
        check(
            env,
            [env.accepted(c) for c in configs],
            endpoint,
            failures,
            [tx.config_name(c) for c in configs],
        )
    assert not failures, report(failures)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("endpoint", [False, True], ids=["endpoint-off", "endpoint-on"])
@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
# @spec TXG-EQ-002
def test_split_identity_with_one_rejected_row(
    env_for, device, endpoint, lookahead, record_property
):
    """Every plan of one or two rows in which one row carries each rejection
    class reachable for its configuration; the excluded combinations are
    recorded."""
    env = env_for(lookahead, device)
    rejections = tx.rejection_fixtures(env)
    failures = []
    plans = 0
    for config, items in rejections.items():
        for name, rejected in items:
            assert env.status_of(rejected) == rejected.intended, rejected.name
            check(env, [rejected], endpoint, failures, name)
            plans += 1
            for other in CONFIGS:
                accepted = env.accepted(other)
                check(env, [rejected, accepted], endpoint, failures, name)
                check(env, [accepted, rejected], endpoint, failures, name)
                plans += 2
    excluded = sorted(set(env.excluded))
    record_property("txg_eq_002_rejection_plans", plans)
    record_property("txg_eq_002_excluded", excluded)
    for config, name, _ in tx.STRUCTURAL_EXCLUSIONS:
        assert (tx.config_name(config), name) in {(c, n) for c, n, _ in excluded}
    for config in CONFIGS:
        assert rejections[config], f"no rejection class for {tx.config_name(config)}"
    assert not failures, report(failures)


def random_plans(env, endpoint, plans):
    rejections = tx.rejection_fixtures(env)
    seed = run_seed()
    rng = random.Random(seed)
    failures = []
    for index in range(plans):
        population = rng.randint(1, RANDOM_MAX_ROWS)
        fixtures = []
        for _ in range(population):
            config = CONFIGS[rng.randrange(len(CONFIGS))]
            if rng.random() < 0.75 or not rejections[config]:
                fixtures.append(env.accepted(config))
            else:
                choices = rejections[config]
                fixtures.append(choices[rng.randrange(len(choices))][1])
        check(env, fixtures, endpoint, failures, f"seed {seed} plan {index}")
    return failures


@pytest.mark.parametrize("device", EXHAUSTIVE)
@pytest.mark.parametrize("endpoint", [False, True], ids=["endpoint-off", "endpoint-on"])
@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
# @spec TXG-EQ-002
def test_split_identity_on_random_plans(env_for, device, endpoint, lookahead):
    env = env_for(lookahead, device)
    failures = random_plans(env, endpoint, RANDOM_PLANS)
    assert not failures, report(failures)


@pytest.mark.engine
@pytest.mark.parametrize("endpoint", [False, True], ids=["endpoint-off", "endpoint-on"])
# @spec TXG-EQ-002
def test_split_identity_on_a_random_smoke_run(env_for, endpoint):
    """The first plans of the seeded run (a quick check; the full run is
    ``test_split_identity_on_random_plans``)."""
    failures = random_plans(env_for(0, "cpu"), endpoint, SMOKE_PLANS)
    assert not failures, report(failures)


# ---------------------------------------------------------------------------
# Recycled pages of fresh rows


SENTINELS = ["nan", "inf", "-inf", "random"]


@pytest.mark.engine
# @spec TXG-EQ-006, TXG-MASK-001
@pytest.mark.parametrize("pattern", SENTINELS)
@pytest.mark.parametrize("lookahead", [0, 1], ids=["80ms", "160ms"])
@pytest.mark.parametrize("endpoint", [False, True], ids=["endpoint-off", "on"])
def test_recycled_pages_of_fresh_rows_do_not_matter(
    txn_env, pattern, lookahead, endpoint
):
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import BOOK_FAILURE_MARK

    env = txn_env(lookahead)
    rejected = next(
        f
        for name, f in tx.rejection_fixtures(env)[("chunk", True)]
        if name == "ROW_STATUS_ROLE_MISMATCH"
    )
    rows = [
        env.accepted(("chunk", True)),
        env.accepted(("chunk", False)),
        env.accepted(("other", True)),
        env.accepted(("other", False)),
        rejected,
    ]
    fresh_blocks = [i + 1 for i, f in enumerate(rows) if f.fresh]
    zeroed = env.compose(rows, endpoint=endpoint)
    sentinel = env.compose(rows, endpoint=endpoint)
    for block in fresh_blocks:
        zeroed.pools.fill_page(block, "zero")
        sentinel.pools.fill_page(block, pattern, seed=block)
    a_before, b_before = zeroed.pools.clone(), sentinel.pools.clone()
    a, b = env.run(zeroed), env.run(sentinel)
    for field in tx.OUTPUTS:
        assert tx.same_bits(getattr(a, field), getattr(b, field)), field
    for i, fixture in enumerate(rows):
        block = [i + 1]
        if int(a.status[i]) == 0:
            # A page the row stored equals across the runs; a page it did not
            # store (a non-CHUNK row stores no encoder state) is unchanged.
            for name in a.pools.differences(b.pools, blocks=block):
                unchanged = name not in a.pools.differences(a_before, blocks=block)
                unchanged &= name not in b.pools.differences(b_before, blocks=block)
                assert unchanged, (fixture.name, name)
        else:
            for run, before in ((a, a_before), (b, b_before)):
                changed = run.pools.differences(before, blocks=block)
                if fixture.kind == "other":
                    # A row that failed at planning leaves its page alone.
                    assert not changed, fixture.name
                    continue
                # A row that failed on the device marks its stream failed in
                # its book page (``BOOK_FAILURE_MARK``) and stores no other
                # pool's state.
                assert set(changed) <= {"book_pool"}, (fixture.name, changed)
                book = run.pools.page(block[0])["book_pool"].view(-1)
                assert int(book[BOOK_FAILURE_MARK]) == int(run.status[i]), fixture.name
    assert int(a.status[-1]) != 0, "the rejected fresh row was accepted"


def _served_step(off_cpu, fill: str, rows: str):
    """One real step of the model (option off) admitting fresh streams at
    slots 1 to 3 whose recycled pages hold ``fill`` as the step starts: two
    accepted rows and, with ``rows == "with-rejected"``, a third whose chunk
    sequence the transaction rejects. Returns the step's output, statuses,
    the pages of every slot after it, each slot's pages as the step's
    transaction found them (after the fresh-page initialization,
    REG-STATE-010) and the failed requests."""
    from support import model_harness as h
    from support import txgcap_harness as t

    env = off_cpu(max_num_seqs=3)
    env.runner.profile_run(core_embeds=False)
    bindings = env.runner.bind_pool(
        h.real_bindings(h.model_spec(env.model), capacity=8)
    )
    for slot in (1, 2, 3):
        page = h.slot_bytes(bindings, slot)
        if fill == "nan":
            page.fill_(0xFF)  # every float32 is a NaN
        elif fill == "random":
            generator = torch.Generator().manual_seed(slot)
            page.copy_(
                torch.randint(0, 256, page.shape, generator=generator).to(page.dtype)
            )
    fails = t.FailSpy(env.state)
    start = t.slots_at_step_start(env, (1, 2, 3))
    new = [t.stream_unit(env, "a"), t.stream_unit(env, "b")]
    if rows == "with-rejected":
        # A row that fails at planning (its envelope version is not one the
        # model accepts): a stream's position is its page's input counter, so
        # no chunk sequence can be rejected any more.
        row = h.stream_envelope(geometry=env.geometry)
        row[0] = 7.0
        new.append(
            h.new_request(
                "c",
                int(env.config.audio_chunk_token_id),
                audio=row,
                identifier="uuid-c-version",
            )
        )
    hidden, _ = env.runner.real_step(
        h.scheduler_output(
            new=tuple(new), handles={r.req_id: i + 1 for i, r in enumerate(new)}
        )
    )
    statuses, _ = env.runner.commit_log[-1]
    pages = {slot: h.slot_bytes(bindings, slot).clone() for slot in (1, 2, 3)}
    return hidden, dict(statuses), pages, start, fails.failed


@pytest.mark.engine
# @spec TXG-EQ-006, TXG-MASK-001, TXG-MASK-006
@pytest.mark.parametrize("pattern", ["nan", "random"])
@pytest.mark.parametrize("rows", ["accepted", "with-rejected"])
def test_a_served_step_does_not_depend_on_recycled_fresh_pages(off_cpu, pattern, rows):
    """In a served step, a fresh row's recycled page is initialized
    (REG-STATE-010) before the transaction, so every output and status equals
    the same step over zeroed pages; accepted rows store equal pages, and a
    rejected row's pages equal that run's own snapshot as the transaction
    started, which is the page as the initialization left it."""
    zero = _served_step(off_cpu, "zero", rows)
    dirty = _served_step(off_cpu, pattern, rows)
    assert torch.equal(zero[0], dirty[0]), "an output depends on a recycled page"
    assert zero[1] == dirty[1], (zero[1], dirty[1])
    for slot in (1, 2):
        assert zero[1].get("ab"[slot - 1], 0) == 0, zero[1]
        assert torch.equal(zero[2][slot], dirty[2][slot]), f"slot {slot} differs"
    if rows == "with-rejected":
        for run in (zero, dirty):
            assert run[1].get("c", 0) != 0, run[1]
            assert torch.equal(run[2][3], run[3][3]), "the rejected row's page changed"
            assert run[4] == {"c"}, run[4]
        assert torch.equal(zero[3][3], dirty[3][3]), (
            "the fresh-page initialization depends on the recycled page"
        )


# ---------------------------------------------------------------------------
# 160 ms rows

L = 1
REGULAR_FRAMES = 16
REGULAR_SAMPLES = 2560


def frontend_calls(monkeypatch, perturb_final_targets: int = 0):
    """Spy on the frontend: each call's targets, finals and committed counts.
    ``perturb_final_targets`` adds that many frames to final rows' targets."""
    from vllm_nemotron_asr_streaming.nemotron_asr import frontend

    calls = []
    real = frontend.advance_frontend

    def spy(featurizer, samples, valid, final, targets, **kwargs):
        if perturb_final_targets:
            targets = torch.where(final, targets + perturb_final_targets, targets)
        out = real(featurizer, samples, valid, final, targets, **kwargs)
        calls.append(
            {
                "targets": targets.detach().cpu().clone(),
                "final": final.detach().cpu().clone(),
                "counts": out[1].detach().cpu().clone(),
            }
        )
        return out

    monkeypatch.setattr(frontend, "advance_frontend", spy)
    return calls


def encoder_inputs(monkeypatch):
    from vllm_nemotron_asr_streaming.nemotron_asr import advance

    calls = []
    real = advance.prepare_encoder_transition_inputs

    def spy(mel, caches, drop, enc_lengths, out_width, prompt_index, mel_len):
        calls.append(
            {
                "width": int(mel.shape[-1]),
                "drop": drop.detach().cpu().clone(),
                "enc_lengths": enc_lengths.detach().cpu().clone(),
                "mel_len": mel_len.detach().cpu().clone(),
            }
        )
        return real(mel, caches, drop, enc_lengths, out_width, prompt_index, mel_len)

    monkeypatch.setattr(advance, "prepare_encoder_transition_inputs", spy)
    return calls


def position_of(fixture) -> int:
    """The stream's position in its page: the input counter the transaction
    reads (a stream's position is not in the envelope)."""
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
        CTR_EXPECTED_CHUNK_SEQUENCE,
    )

    return int(
        fixture.page["frontend_counter_pool"].view(-1)[CTR_EXPECTED_CHUNK_SEQUENCE]
    )


def chunk_rows_160(env, lookahead: int = L):
    cont = env.accepted(("chunk", False))
    rows = [
        env.accepted(("chunk", True)),
        cont,
        tx.final_tail(cont, 900, lookahead),
        tx.final_tail(cont, 0, lookahead),
        # A fresh final tail under one hop commits no mel frame: the zero-frame
        # row TXG-EQ-009 needs (as does the empty continuing final above).
        tx.final_tail(env.accepted(("chunk", True)), 100, lookahead),
    ]
    for fixture in rows:
        # Each row is accepted on its own before any frame arithmetic is read.
        assert env.status_of(fixture) == 0, fixture.name
    for fixture in rows[-3:]:
        assert int(fixture.embed[tx.H_FINAL]) == 1
        assert int(fixture.embed[tx.H_SAMPLES]) < tx.chunk_samples(lookahead)
    return rows


@pytest.mark.engine
# @spec TXG-EQ-007
def test_160_ms_chunk_targets(txn_env, monkeypatch):
    env = txn_env(L)
    assert tx.chunk_samples(L) == REGULAR_SAMPLES
    rows = chunk_rows_160(env)
    calls = frontend_calls(monkeypatch)
    env.run(env.compose(rows + [env.accepted(("other", False))]))
    assert len(calls) == 1
    targets, final = calls[0]["targets"], calls[0]["final"]
    for j, fixture in enumerate(rows):
        if not bool(final[j]):
            seq = position_of(fixture)
            assert int(targets[j]) == REGULAR_FRAMES * (seq + 1) == 16 * (seq + 1)


@pytest.mark.engine
# @spec TXG-EQ-007
def test_160_ms_final_tail_ignores_its_target(txn_env, monkeypatch):
    env = txn_env(L)
    rows = chunk_rows_160(env)
    base = env.run(env.compose(rows))
    frontend_calls(monkeypatch, perturb_final_targets=5)
    moved = env.run(env.compose(rows))
    for field in tx.OUTPUTS:
        assert tx.same_bits(getattr(base, field), getattr(moved, field)), field
    assert not base.pools.differences(moved.pools)


@pytest.mark.engine
@pytest.mark.parametrize("lookahead", [0, L])
# @spec TXG-EQ-008
def test_mel_prefix_and_pre_encode_drop(txn_env, monkeypatch, lookahead):
    """80 and 160 ms: every row, a stream's first included, takes the
    geometry's prefix (8 frames at 80 ms, 9 at 160 ms; encoder input 16 and
    25 frames wide) and the drop."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import PRE_ENCODE_DROP
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        pre_encode_prefix_frames,
    )

    p = pre_encode_prefix_frames(lookahead)
    assert p == (8 if lookahead == 0 else 9)
    env = txn_env(lookahead)
    rows = chunk_rows_160(env, lookahead)
    fronts = frontend_calls(monkeypatch)
    encoders = encoder_inputs(monkeypatch)
    env.run(env.compose(rows))
    counts = fronts[0]["counts"]
    drop, mel_len = encoders[0]["drop"], encoders[0]["mel_len"]
    assert encoders[0]["width"] == p + 8 * (lookahead + 1)
    assert any(position_of(fixture) == 0 for fixture in rows)
    for j, fixture in enumerate(rows):
        assert int(mel_len[j]) == int(counts[j]) + p, fixture.name
        assert int(drop[j]) == PRE_ENCODE_DROP, fixture.name


@pytest.mark.engine
# @spec TXG-EQ-009
def test_160_ms_encoder_lengths_are_per_row_and_clamped(txn_env, monkeypatch):
    env = txn_env(L)
    rows = chunk_rows_160(env)
    fronts = frontend_calls(monkeypatch)
    encoders = encoder_inputs(monkeypatch)
    env.run(env.compose(rows))
    together = encoders[-1]["enc_lengths"]
    counts = fronts[-1]["counts"]
    assert bool((together >= 0).all())
    for j, fixture in enumerate(rows):
        if int(counts[j]) == 0:
            assert int(together[j]) == 0, fixture.name
        env.run(env.compose([fixture]))
        assert int(encoders[-1]["enc_lengths"][0]) == int(together[j]), fixture.name
    assert any(int(c) == 0 for c in counts), "no row produced zero new frames"


@pytest.mark.engine
# @spec TXG-EQ-010
def test_160_ms_decode_reads_at_most_two_encoder_frames(txn_env):
    env = txn_env(L)
    widths = []
    resolver = tx.wrap_decode_resolver(
        env, lambda request, args: widths.append(int(args[0].shape[1]))
    )
    env.run(env.compose(chunk_rows_160(env)), decode_resolver=resolver)
    assert widths and all(w <= L + 1 == 2 for w in widths), widths


# ---------------------------------------------------------------------------
# TXG-EQ-003's sub-plans on CPU

#: ``N`` of TXG-EQ-003's CPU leg: every count from 1 to ``N`` of the CHUNK cell.
EQ003_N = 3


@pytest.mark.engine
@pytest.mark.parametrize("count", range(1, EQ003_N + 2))
# @spec TXG-EQ-003
def test_the_replay_set_has_fresh_sentinel_continuing_live_and_mixed_rows(
    txn_env, count
):
    """At every count, one sub-plan of fresh rows whose recycled pages hold
    sentinel patterns, one of continuing rows whose pages hold nonzero state
    distinct from the null page, and, at counts of 2 or more, one that mixes
    them; every row's block and the row order differ from the capture rows (all
    on block 0, alternating fresh bits)."""
    env = txn_env(0)
    sub_plans = tx.replay_set(env, count, seed=count)
    expected = ["fresh", "continuing"] + (["mixed"] if count >= 2 else [])
    assert [label.rsplit("-", 1)[1] for label, _ in sub_plans] == expected
    for label, step in sub_plans:
        plan = step.plan
        blocks = plan.state_indices_p.tolist()
        assert 0 not in blocks and blocks == sorted(blocks, reverse=True), blocks
        assert bool(plan.is_chunk.all()), label
        fresh = (~plan.has_initial_states_p).tolist()
        if label.endswith("fresh"):
            assert all(fresh), label
        elif label.endswith("continuing"):
            assert not any(fresh), label
        else:
            assert any(fresh) and not all(fresh), label
        for is_fresh, block, fixture in zip(fresh, blocks, step.fixtures, strict=True):
            page = step.pools.page(block)
            if is_fresh:
                assert any(
                    not tx.same_bits(page[name], fixture.page[name]) for name in page
                ), (label, block, "the recycled page holds no sentinel")
            else:
                assert tx.holds_live_state(step.pools, block), (label, block)


#: ``(N, max_num_seqs, encoder_capture_sizes)`` of TXG-EQ-003's CPU cells:
#: ``None`` is the key absent (the default sizes). At (7, 9) the sizes are 1,
#: 2, 4, 8, 9, so 3 runs 4 and 5 to 7 run 8 (``S(7) = 8 > N``); at (6, 7) they
#: are 1, 2, 4, 7, so 5 and 6 run 7 (``S(K) > N``); ``"exact"`` runs every
#: count at itself.
EQ003_CELLS = ((EQ003_N, EQ003_N, None), (7, 9, None), (7, 9, "exact"), (6, 7, None))


def _capture_size_overrides(value):
    return {} if value is None else {"encoder_capture_sizes": value}


@pytest.fixture(
    params=EQ003_CELLS, ids=lambda p: f"N{p[0]}-seqs{p[1]}-{p[2] or 'absent'}"
)
def eq003_cells(on_cpu, monkeypatch, request):
    """An option-on CPU environment at ``(N, max_num_seqs)`` and encoder
    capture sizes of :data:`EQ003_CELLS` whose cells compute
    (``txg_eager.build_covered``); its pools hold at least ``max_num_seqs +
    1`` pages."""
    from support import txg_eager as eager
    from support import txgcap_harness as t

    n, max_num_seqs, value = request.param
    run = on_cpu(
        n=n,
        max_num_seqs=max_num_seqs,
        capacity=max(t.CAPACITY, max_num_seqs + 1),
        overrides=_capture_size_overrides(value),
    )
    return eager.build_covered(monkeypatch, run)


@pytest.mark.engine
# @spec TXG-EQ-003, TXG-MASK-001
def test_each_cell_equals_its_fresh_continuing_and_mixed_sub_plans(eq003_cells):
    """For the same cell at every count from 1 to ``N``, the replay (its
    body, run eagerly) of each sub-plan of TXG-EQ-003's replay set equals the
    option-off transaction of the same sub-plan bit for bit: outputs,
    statuses and every page."""
    steps = eq003_cells
    env = steps.env
    failures = []
    for count in range(1, steps.run_env.n + 1):
        before = len(steps.cells.runs)
        sub_plans = tx.replay_set(env, count, seed=count)
        for label, step in sub_plans:
            problems = steps.compare(step)
            if problems:
                failures.append((label, problems))
        ran = steps.cells.runs[before:]
        assert ran == [(env.geometry, "chunk", count)] * len(sub_plans), ran
    assert not failures, failures


#: ``S(K)`` of the default sizes at ``max_num_seqs`` 9 (1, 2, 4, 8, 9) and 7
#: (1, 2, 4, 7), written out independently of the implementation.
DEFAULT_SIZES = {
    9: {1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 6: 8, 7: 8, 8: 8, 9: 9},
    7: {1: 1, 2: 2, 3: 4, 4: 4, 5: 7, 6: 7, 7: 7},
}
#: The dense decoder's tiers for ``K`` CHUNK rows: the powers of two below
#: ``max_num_seqs`` and ``max_num_seqs`` itself, written out.
DECODER_TIERS = {
    9: {1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 6: 8, 7: 8, 8: 8, 9: 9},
    7: {1: 1, 2: 2, 3: 4, 4: 4, 5: 7, 6: 7, 7: 7},
}


@pytest.mark.engine
@pytest.mark.parametrize(
    "n, max_num_seqs, value",
    [(9, 9, None), (9, 9, "exact"), (7, 9, None), (7, 9, "exact"), (6, 7, None)],
    ids=lambda p: "absent" if p is None else str(p),
)
# @spec TXG-CELL-007, TXG-CELL-006
def test_a_chunk_cell_runs_the_option_off_encoder_entry_and_decoder_tier(
    on_cpu, monkeypatch, n, max_num_seqs, value
):
    """For every ``K`` from 1 to ``N``, one step of ``K`` continuing CHUNK rows
    runs covered (the chunk cell at ``K``, its body run eagerly) and as the
    option-off transaction: both legs stage the same encoder entry, of size
    ``S(K)``, with the same masked rows, and run the same decoder tier, as
    each leg's staging call shows (not the cell's labels); the covered step
    equals the option-off transaction bit for bit."""
    from support import txg_eager as eager
    from support import txgcap_harness as t

    run = on_cpu(
        n=n,
        max_num_seqs=max_num_seqs,
        capacity=max(t.CAPACITY, max_num_seqs + 1),
        overrides=_capture_size_overrides(value),
    )
    steps = eager.build_covered(monkeypatch, run)
    spy = eager.StagingSpy(run.env.model).install(monkeypatch)
    sizes = DEFAULT_SIZES[max_num_seqs]
    failures = []
    for count in range(1, n + 1):
        size = count if value == "exact" else sizes[count]
        tier = DECODER_TIERS[max_num_seqs][count]
        label, step = tx.replay_set(steps.env, count, seed=count)[1]
        assert label.endswith("continuing"), label
        encoder_mark, decoder_mark = len(spy.encoder), len(spy.decoder)
        problems = steps.compare(step)
        if problems:
            failures.append((count, problems))
        staged = spy.encoder[encoder_mark:]
        # The option-off leg replays the entry; the covered leg runs it
        # eagerly inside the cell's body.
        modes = sorted(
            ("graph" if r["mode"] == spy.graph_mode else "eager") for r in staged
        )
        assert modes == ["eager", "graph"], (count, modes)
        assert {(r["live"], r["size"]) for r in staged} == {(count, size)}, (
            count,
            staged,
        )
        assert len({r["entry"] for r in staged}) == 1, count
        assert {r["key"] for r in staged} == {(run.env.geometry, size)}, count
        for record in staged:
            assert spy.masked_rows_hold_the_mask(record), (count, record["mode"])
        off, on = staged if staged[0]["mode"] == spy.graph_mode else staged[::-1]
        for name in ("mel", "out_offsets", "out_lengths", "prompt_index"):
            assert torch.equal(off["masked"][name], on["masked"][name]), (count, name)
        decoded = spy.decoder[decoder_mark:]
        assert [d["tier"] for d in decoded] == [tier, tier], (count, decoded)
    assert not failures, failures
