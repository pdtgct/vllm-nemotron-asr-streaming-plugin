# SPDX-License-Identifier: Apache-2.0
"""The projected attention window through captured cells, on CUDA.

``gpu`` tier (an A40 suffices). The model and model state are built on CUDA
with transaction graphs on and ``experimental_encoder_window_state``
``"projections"`` (``on_cuda``, ``support.txg_gpu``); core's startup order
captures every cell, whose capture rows all name block 0 with a rejected
status. Steps then run through the cells' replays:

* every covered step equals the graphs-off transaction of the same row plan
  on a copy of the same pools, outputs and every page of every pool, the
  projected planes, heads and valid counts included (``GpuEnv.compare``);
* over more than 100 replays the null page of every pool stays zero;
* no slot-scatter specialization first compiles inside a capture: every
  launch made while a stream is capturing is a specialization warmed before
  it, and leaves the kernel's compile cache as it found it.

Each case runs on both storage layouts (``experimental_encoder_window_layout``
``"ring"`` and ``"shift"``; the shift layout commits its planes by the page
scatter and launches no slot scatter) and on both encoder arms transaction
graphs allow: ``eager-graphed`` (the native eager encoder captured) and
``dense-graphed`` (the encoder Inductor-compiled at startup, then captured; the
test asserts that its frames compiled). ``compiled-static`` and ``eager`` are
refused with transaction graphs (``test_config.py``), so ``"projections"`` has
no other compiled arm to qualify.
"""

from __future__ import annotations

import contextlib

import pytest
import torch
from support import txg_gpu as g
from support import txg_transaction as tx

from vllm_nemotron_asr_streaming.nemotron_asr import state_scatter
from vllm_nemotron_asr_streaming.nemotron_asr.frontend import CTR_FINALIZED

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

N = 8
#: The graph replays every compiled case runs at least (O6: 100 replays).
MIN_REPLAYS = 100
ENCODER_POOLS = (
    "channel_pools",
    "time_pools",
    "key_pools",
    "value_pools",
    "head_pools",
    "len_pools",
)
PROJECTIONS = {"experimental_encoder_window_state": "projections"}
LAYOUTS = ("ring", "shift")


def layout_overrides(layout: str) -> dict:
    return {**PROJECTIONS, "experimental_encoder_window_layout": layout}

NULL_PAGE_POOLS = (
    "key_pools",
    "value_pools",
    "head_pools",
    "len_pools",
    "time_pools",
    "channel_pools",
)


def _cache_size(kernel) -> int | None:
    """The number of binaries the Triton kernel has compiled, ``None`` when
    this Triton version does not expose its cache."""
    caches = getattr(kernel, "device_caches", None)
    if caches is None:
        return None
    return sum(len(entry[0]) for entry in caches.values())


class _KernelSpy:
    """Stands in for the slot-scatter kernel: records, for every launch, whether
    a stream is capturing, whether its specialization had been warmed, and
    whether the launch grew the kernel's compile cache."""

    def __init__(self, real, log: list, specialization, warmed) -> None:
        self.real = real
        self.log = log
        self.specialization = specialization
        self.warmed = warmed

    def __getitem__(self, grid):
        launcher = self.real[grid]

        def launch(pool, scratch, *args, **kwargs):
            capturing = torch.cuda.is_current_stream_capturing()
            warmed = self.specialization(pool, scratch) in self.warmed
            before = _cache_size(self.real)
            result = launcher(pool, scratch, *args, **kwargs)
            after = _cache_size(self.real)
            self.log.append(
                (capturing, warmed, before, after, int(pool.shape[1]))
            )
            return result

        return launch


@pytest.mark.parametrize("lookahead", [0, 1, 3], ids=["80ms", "160ms", "320ms"])
@pytest.mark.parametrize("arm", ["eager-graphed", "dense-graphed"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_captured_cells_equal_the_graphs_off_transaction_and_keep_the_null_page(
    on_cuda, monkeypatch, lookahead, arm, layout
):
    if _cache_size(state_scatter._masked_slot_scatter_kernel) is None:
        pytest.skip(
            "this Triton version does not expose the kernel's compile cache "
            "(device_caches), so the no-compile-in-capture check cannot run"
        )
    log: list = []
    page_log: list = []
    monkeypatch.setattr(
        state_scatter,
        "_masked_slot_scatter_kernel",
        _KernelSpy(
            state_scatter._masked_slot_scatter_kernel,
            log,
            state_scatter._cuda_slot_specialization,
            state_scatter._WARMED_SLOT_SPECIALIZATIONS,
        ),
    )
    # The page scatter commits every other pool, and under the shift layout
    # the key and value planes too: none may first compile in a capture.
    monkeypatch.setattr(
        state_scatter,
        "_masked_page_scatter_kernel",
        _KernelSpy(
            state_scatter._masked_page_scatter_kernel,
            page_log,
            state_scatter._cuda_specialization,
            state_scatter._WARMED_SPECIALIZATIONS,
        ),
    )
    env = on_cuda(
        startup=True,
        lookahead=lookahead,
        n=N,
        overrides={**layout_overrides(layout), "encoder_execution_arm": arm},
    )
    execution = env.model._encoder_execution
    assert execution.arm == arm
    if arm == "dense-graphed":
        # The encoder's frames compiled at startup (a singleton and a
        # batch-dynamic frame per geometry), and its graphs then captured
        # that compiled code.
        assert execution._compiled_frames, "the dense-graphed arm did not compile"
        assert execution.graphs_present
    else:
        assert not execution._compiled_frames
    events: list = []
    records = env.compare()
    env.spy_replays(events)
    driver = g.Driver(env)
    driver.add_stream("a", [{} for _ in range(130)])
    driver.add_stream("b", [{} for _ in range(60)] + [{"samples": 600, "final": True}])
    driver.add_stream("c", [{}, {}, {"samples": 0, "final": True}])
    driver.step()
    for i in range(1, 110):
        # Every few steps a planning-failed row rides beside the CHUNK rows.
        extra = [g.foreign_unit(env, f"x{i}")] if i % 17 == 0 else []
        driver.step(extra_new=extra)
    assert records, "no step reached execute"
    bad = [(i, r.problems) for i, r in enumerate(records) if r.problems]
    assert not bad, bad[:5]
    declined = [i for i, r in enumerate(records) if not r.covered]
    assert not declined, f"steps {declined} fell back"
    replays = [e for e in events if e[0] == "replay"]
    assert len(replays) > 100, len(replays)
    pools = env.pools()
    checked = 0
    for name in NULL_PAGE_POOLS:
        for pool in pools.tensors.get(name, []):
            assert not pool[0].any(), f"{name}: the null page was written"
            checked += 1
    assert checked
    assert pools.tensors["key_pools"], "the option-on page has no projected planes"
    # Launches inside a capture (the cells' capture rows name block 0).
    captured = [entry for entry in log if entry[0]]
    page_captured = [entry for entry in page_log if entry[0]]
    assert page_captured, "no page-scatter launch was captured"
    for _, warmed, before, after, _ in page_captured:
        assert warmed, "a page-scatter specialization first launched in a capture"
        assert before is not None and before == after, (
            "a page-scatter kernel compiled inside a capture"
        )
    if layout == "shift":
        assert not log, "the shift layout launched a slot scatter"
        assert not pools.tensors["head_pools"]
        # The key and value planes were among the captured page scatters.
        capacity = int(pools.tensors["key_pools"][0].shape[1])
        assert any(
            entry[0] and entry[4] == capacity for entry in page_log
        ), "no key or value plane page scatter was captured"
        return
    assert captured, "no slot-scatter launch was captured"
    for _, warmed, before, after, _ in captured:
        assert warmed, "a slot-scatter specialization first launched in a capture"
        assert before is not None and before == after, (
            "a slot-scatter kernel compiled inside a capture"
        )


# ---------------------------------------------------------------------------
# O4: the persistent-state profile on the device


def _plane_bytes(tensors) -> int:
    return sum(t.numel() * t.element_size() for t in (tensors or ()))


def _window_families(source) -> dict[str, int]:
    """Bytes of each window family a state batch (or a sealed cache storage)
    stages: ``channel`` (the published form) or ``key``/``value`` planes and
    ``new_key``/``new_value`` scratch (the projected form)."""
    return {
        name: _plane_bytes(getattr(source, name, None))
        for name in ("channel", "key", "value", "new_key", "new_value")
    }


@pytest.mark.parametrize("arm", ["eager-graphed", "dense-graphed"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_o4_the_persistent_state_profile_stages_two_planes(
    on_cuda, monkeypatch, arm, layout
):
    """O4 on the device: the production startup runs the persistent-state
    profile transaction (``run_persistent_state_profile``, at the largest
    population over the arm's sealed domain) over both window forms, and the
    bytes it stages are read from the transaction's own gathered state and
    from the sealed encoder's graph storage. ``"projections"`` stages two
    planes, the key and the value, each the size of the one ``"inputs"``
    plane the same run measured, plus the scratch of the step's new frames;
    nothing is compared with a constant."""
    from vllm_nemotron_asr_streaming.nemotron_asr import advance, profile_execution

    measured: dict[str, dict[str, dict[str, int]]] = {}
    for form, overrides in (("inputs", {}), ("projections", layout_overrides(layout))):
        env = on_cuda(
            startup=False,
            lookahead=0,
            n=N,
            overrides={**overrides, "encoder_execution_arm": arm},
        )
        profiled: list[dict[str, int]] = []
        active = [False]
        real_class = advance._GatheredCaches
        real_profile = profile_execution.run_persistent_state_profile

        class Recording(real_class):
            def __init__(self, state, log_=profiled, active_=active):
                super().__init__(state)
                if active_[0]:
                    log_.append(_window_families(state))

        def profile(model, real_=real_profile, active_=active, **kwargs):
            active_[0] = True
            try:
                return real_(model, **kwargs)
            finally:
                active_[0] = False

        with monkeypatch.context() as patch:
            patch.setattr(advance, "_GatheredCaches", Recording)
            patch.setattr(profile_execution, "run_persistent_state_profile", profile)
            env.core.startup(profiling=True, verify=True)
        assert profiled, "startup ran no persistent-state profile transaction"
        execution = env.model._encoder_execution
        assert execution.arm == arm
        entries = list(execution._graph_entries.values())
        assert entries, "no encoder graph entry holds staging buffers"
        sealed = {
            name: max(_window_families(e.cache_storage())[name] for e in entries)
            for name in ("channel", "key", "value", "new_key", "new_value")
        }
        measured[form] = {"profile": profiled[-1], "sealed": sealed}
        # The fixture undoes the patches at the end; release this model
        # state's pools and graphs before the next form builds its own.
        with contextlib.suppress(Exception):
            env.state.shutdown()

    for where in ("profile", "sealed"):
        inputs = measured["inputs"][where]
        projected = measured["projections"][where]
        assert inputs["channel"] > 0, (where, inputs)
        assert not any(inputs[n] for n in ("key", "value", "new_key", "new_value"))
        assert projected["channel"] == 0, (where, projected)
        # Two planes, each the one inputs plane's size.
        assert projected["key"] == projected["value"] == inputs["channel"], (
            where,
            projected,
            inputs,
        )
        assert projected["key"] + projected["value"] == 2 * inputs["channel"]
        if layout == "shift":
            # The planes are advanced in place: no scratch.
            assert projected["new_key"] == projected["new_value"] == 0, (
                where,
                projected,
            )
            continue
        # The scratch of the step's new frames: two planes of F <= C frames.
        assert projected["new_key"] == projected["new_value"] > 0, (where, projected)
        assert projected["new_key"] <= projected["key"], (where, projected)


# ---------------------------------------------------------------------------
# O1b and the invariant cases in compiled execution with graph capture


class _Run:
    """One env's driven steps through captured cells, each checked as it
    runs: the step reached ``execute`` and a cell covered it, every row
    succeeded, the cell replayed, the plan holds exactly the active streams,
    and the graphs-off transaction on a copy of the pools (``GpuEnv.compare``)
    agrees on outputs and on every page. ``record`` of a step carries its
    decoded outcome, and ``outputs`` the active rows of the encoder's output
    buffers (the sealed entry that ran) as the cell left them: read right
    after the real execution, before ``compare`` runs the graphs-off
    transaction through the same sealed encoder (which overwrites them)."""

    def __init__(self, env) -> None:
        self.env = env
        self.execution = env.model._encoder_execution
        self.observed = None
        self.records = env.compare(observe=self._observe)
        self.events: list = []
        env.spy_replays(self.events)
        self.driver = g.Driver(env)
        self.snapshot = {
            key: (entry.raw.clone(), entry.conditioned.clone())
            for key, entry in self.execution._graph_entries.items()
        }
        self.steps = 0
        self.sizes: list[int] = []
        self.outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.labels: list[tuple[torch.Tensor, torch.Tensor]] = []

    @property
    def replays(self) -> int:
        return sum(1 for event in self.events if event[0] == "replay")

    def _observe(self, plan) -> None:
        """The sealed entry's output buffers for the plan's rows, right after
        the cell's real execution."""
        count = len(plan.request_ids)
        entry = self.execution._graph_entries[self.entry_key(count)]
        self.observed = (entry.raw[:count].clone(), entry.conditioned[:count].clone())

    def entry_key(self, count: int):
        from vllm_nemotron_asr_streaming.nemotron_asr.encoder_execution import (
            capture_size_for,
        )

        size = capture_size_for(count, self.execution.warmup_populations)
        return self.execution.graph_key("cuda", (int(self.env.geometry), size))

    def step(self, active, rows: int | None = None, **kwargs):
        """One step over the streams ``active``; ``rows`` is the number of
        rows the plan holds (the streams that still have a unit)."""
        rows = len(active) if rows is None else rows
        before_records = len(self.records)
        before_replays = self.replays
        self.observed = None
        self.driver.step(only=active, **kwargs)
        self.steps += 1
        assert len(self.records) == before_records + 1, "the step did not execute"
        record = self.records[-1]
        label = f"step {self.steps}"
        assert record.covered, f"{label}: no cell covered it"
        assert not record.problems, (label, record.problems)
        assert len(record.plan.request_ids) == rows, label
        status = record.outcome.status
        assert not status.any(), f"{label}: a row failed, status {status.tolist()}"
        assert self.replays > before_replays, f"{label}: no captured replay ran"
        count = rows
        assert self.observed is not None, f"{label}: the cell's outputs were not read"
        raw, conditioned = self.observed
        initial_raw, initial_conditioned = self.snapshot[self.entry_key(count)]
        assert not torch.equal(raw, initial_raw[:count]), (
            f"{label}: the encoder output equals its post-startup snapshot"
        )
        assert not torch.equal(conditioned, initial_conditioned[:count]), label
        self.sizes.append(count)
        self.outputs.append((raw, conditioned))
        self.labels.append(
            (record.outcome.labels.clone(), record.outcome.num_sampled.clone())
        )
        return record

    def page(self, block: int) -> dict[str, list[torch.Tensor]]:
        tensors = self.env.pools().tensors
        return {
            name: [pool[block].clone() for pool in tensors.get(name, ())]
            for name in ENCODER_POOLS
        }

    def physical(self, block: int, layer: int):
        """Layer ``layer``'s key and value planes of ``block`` as stored."""
        tensors = self.env.pools().tensors
        return tuple(
            tensors[name][layer][block].clone()
            for name in ("key_pools", "value_pools")
        )

    def logical(self, block: int, layer: int):
        """Layer ``layer``'s key and value planes of ``block`` in logical
        order (oldest first, dead columns as stored)."""
        from vllm_nemotron_asr_streaming.nemotron_asr import advance

        tensors = self.env.pools().tensors
        planes = [tensors["key_pools"][layer], tensors["value_pools"][layer]]
        if not tensors["head_pools"]:
            return tuple(plane[block].clone() for plane in planes)
        pages = torch.tensor([block], device=planes[0].device)
        slot, live = advance._window_ring_index(
            tensors["head_pools"][0][pages].reshape(-1),
            tensors["len_pools"][0][pages].reshape(-1),
            int(planes[0].shape[1]),
        )
        return tuple(
            advance._gather_window_plane(plane, pages, slot, live)[0]
            for plane in planes
        )


def _build_run(on_cuda, arm: str, lookahead: int, overrides: dict) -> _Run:
    env = on_cuda(
        startup=True,
        lookahead=lookahead,
        n=N,
        populations=[1, 3, N],
        overrides={**overrides, "encoder_execution_arm": arm},
    )
    execution = env.model._encoder_execution
    assert execution.arm == arm
    if arm == "dense-graphed":
        assert execution._compiled_frames, "the dense-graphed arm did not compile"
    return _Run(env)


def _o1b_run(on_cuda, arm: str, lookahead: int, overrides: dict):
    """One window form over the O1b row plan through captured cells, ``max(3*C/F
    + 10, MIN_REPLAYS)`` steps long (more than ``3*C`` frames on the persistent
    anchor, and at least ``MIN_REPLAYS`` graph replays at every chunk size);
    returns the run."""
    run = _build_run(on_cuda, arm, lookahead, overrides)
    env = run.env
    assert run.execution._batch_invariant_mode.enabled
    capacity = int(env.config.att_context_left)
    frames = lookahead + 1
    steps = max(3 * capacity // frames + 10, MIN_REPLAYS)
    names = [f"s{i}" for i in range(N)]
    for name in names:
        run.driver.add_stream(name, [{} for _ in range(steps)])
    anchor_block = None
    anchor_valid: list[int] = []
    # s0 is active at every step; s7 is admitted mid-run (a fresh admission,
    # its first unit comes mid-way); the batch size cycles 8, 1, 3.
    for step in range(steps):
        pool = names if step >= steps // 2 else names[:-1]
        size = min((N, 1, 3)[step % 3], len(pool))
        if size == 1:
            active = [pool[0]]
        elif size == len(pool):
            active = list(pool)
        else:
            rest = pool[1:]
            active = [pool[0]] + [
                rest[(step + i) % len(rest)] for i in range(size - 1)
            ]
        run.step(active)
        anchor_block = run.driver.handles["s0"][0]
        anchor_valid.append(int(run.page(anchor_block)["len_pools"][0]))
        if step:
            # The anchor's row (always row 0) is a new step's output.
            assert not torch.equal(run.outputs[-1][0][0], run.outputs[-2][0][0]), step
    # The persistent anchor advanced and saturated: its valid count grew until
    # it held C, and it appended more than 3*C frames over its one admission.
    assert anchor_valid[-1] == capacity, anchor_valid[-5:]
    assert anchor_valid[0] < capacity and anchor_valid == sorted(anchor_valid)
    assert steps * frames >= 3 * capacity + 10 * frames
    assert run.replays >= MIN_REPLAYS, run.replays
    assert {1, 3, N} <= set(run.sizes), sorted(set(run.sizes))
    pools = env.pools()
    assert bool(pools.tensors.get("key_pools")) == (
        overrides.get("experimental_encoder_window_state") == "projections"
    )
    return run


@pytest.mark.parametrize("lookahead", [0, 1, 3], ids=["80ms", "160ms", "320ms"])
@pytest.mark.parametrize("arm", ["eager-graphed", "dense-graphed"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_o1b_compiled_projections_equal_inputs_bitwise_through_captured_cells(
    on_cuda, monkeypatch, lookahead, arm, layout
):
    """O1b in compiled execution with graph capture: the FP32 state (the
    default page; asserted on the planes), the explicit lane (no SDPA policy),
    ``VLLM_BATCH_INVARIANT=1`` (asserted on the sealed execution). The same
    rows (one stream active at every step, batches of 8, 1 and 3 rows, one
    stream admitted mid-run) are driven through captured cells, on the
    ``eager-graphed`` and ``dense-graphed`` encoder arms, with ``"inputs"``
    and with ``"projections"`` (the ring and the shift layout, each against
    ``"inputs"``) over ``max(3*C/F + 10, 100)`` steps (at least 100 graph
    replays), so the ring wraps. At every step
    of both forms every row succeeded, a captured replay ran, the plan held
    the batch the schedule names, the cell's pages equal the graphs-off
    transaction's, and the encoder's output buffers (read right after the
    cell's real execution, before the graphs-off transaction reuses the sealed
    encoder) for the active rows differ from their post-startup values and,
    for the persistent anchor, from the previous step's; the persistent
    anchor saturated and appended more than ``3*C`` frames. The encoder's
    outputs of the active rows (``torch.equal``) and the decoded labels and
    counts are bitwise equal between the forms at every step. The stale-page
    case runs in the invariant test below."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    from vllm_nemotron_asr_streaming.nemotron_asr import batch_invariance

    try:
        mode = batch_invariance.installed_batch_invariant_mode()
    except Exception as error:  # noqa: BLE001 - any install failure skips
        pytest.skip(f"batch-invariant mode cannot be enabled here: {error!r}")
    if not mode.enabled:
        pytest.skip("batch-invariant mode is not enabled in this process")
    reference_env = None
    results = {}
    for form, overrides in (("inputs", {}), ("projections", layout_overrides(layout))):
        if reference_env is not None:
            # Release the first form's pools and graphs before building the next.
            with contextlib.suppress(Exception):
                reference_env.state.shutdown()
        run = _o1b_run(on_cuda, arm, lookahead, overrides)
        # FP32 state: the window planes of the page are float32.
        tensors = run.env.pools().tensors
        planes = tensors["key_pools"] or tensors["channel_pools"]
        assert planes[0].dtype == torch.float32
        results[form] = run
        reference_env = run.env
    inputs, projections = results["inputs"], results["projections"]
    assert inputs.sizes == projections.sizes
    pairs = zip(inputs.outputs, projections.outputs, strict=True)
    for step, (a, b) in enumerate(pairs):
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            assert torch.equal(x, y), (step, index)
    pairs = zip(inputs.labels, projections.labels, strict=True)
    for step, (a, b) in enumerate(pairs):
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            assert torch.equal(x, y), (step, "labels", index)


@pytest.mark.parametrize("lookahead", [0, 3], ids=["80ms", "320ms"])
@pytest.mark.parametrize("arm", ["eager-graphed", "dense-graphed"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_compiled_invariant_cases_saturation_zero_count_partial_final_and_stale_page(
    on_cuda, lookahead, arm, layout
):
    """The ring and shift invariants through captured cells on both graphed
    arms (Inductor for the dense arm), over one schedule of at least 100
    graph replays, every step checked as in ``_Run.step``:

    * a persistent anchor saturates its page (valid reaches C) and keeps
      advancing for more than ``3*C`` frames;
    * a stream that saturated its page ends in a final tail of zero samples:
      a clean row with no new frame, whose planes, head and valid count (every
      layer) are bit-identical before and after;
    * a stream that saturated its page ends in a partial final tail, which
      advances it;
    * a stream admitted after both finished takes a reused page that holds
      another session's saturated planes: its first step restarts from zero
      (valid equal to the frames it appended, which is F; the ring's head
      equals F too), and its logical window has exactly that many live columns
      over zeros. The ring's physical page still holds the old session's data
      in its dead slots (stale and masked, not erased); the shift layout's
      committed planes hold zeros there.

    A zero-count row cannot be repeated on one page through serving (a final
    tail ends the stream); the sustained run of zero-count rows is
    ``test_compiled_zero_count_rows_keep_their_saturated_pages_over_replays``."""
    run = _build_run(on_cuda, arm, lookahead, layout_overrides(layout))
    env = run.env
    capacity = int(env.config.att_context_left)
    frames = lookahead + 1
    chunk = tx.chunk_samples(lookahead)
    fill = -(-capacity // frames) + 2
    total = max(3 * capacity // frames + 10, MIN_REPLAYS)
    anchor_steps = fill + 1 + 2 + total
    run.driver.add_stream("anchor", [{} for _ in range(anchor_steps)])
    run.driver.add_stream(
        "zero", [{} for _ in range(fill)] + [{"samples": 0, "final": True}]
    )
    run.driver.add_stream(
        "partial",
        [{} for _ in range(fill)] + [{"samples": chunk // 2, "final": True}],
    )
    both = ["anchor", "zero", "partial"]
    anchor_valid = []
    for _ in range(fill):
        run.step(both)
        anchor_valid.append(
            int(run.page(run.driver.handles["anchor"][0])["len_pools"][0])
        )
    layers = len(env.pools().tensors["key_pools"])
    zero_block = run.driver.handles["zero"][0]
    partial_block = run.driver.handles["partial"][0]
    for block in (zero_block, partial_block):
        assert int(run.page(block)["len_pools"][0]) == capacity, "page not saturated"
    # The zero-count row: the stream's page is unchanged by its final tail.
    before = run.page(zero_block)
    before_partial = run.page(partial_block)
    run.step(both)
    after = run.page(zero_block)
    for name in ("key_pools", "value_pools", "head_pools", "len_pools"):
        for layer in range(len(before[name])):
            assert torch.equal(before[name][layer], after[name][layer]), (
                name,
                layer,
                "a zero-count row changed its page",
            )
    # The partial final advanced its (saturated) window: the planes changed.
    after_partial = run.page(partial_block)
    assert any(
        not torch.equal(a, b)
        for a, b in zip(
            before_partial["key_pools"], after_partial["key_pools"], strict=True
        )
    ), "the partial final did not advance its page"
    stale = {
        block: [run.logical(block, layer) for layer in range(layers)]
        for block in (zero_block, partial_block)
    }
    assert all(planes[0][0].any() for planes in stale.values())
    # Both streams finish (the step after their last unit reports it); the
    # plan holds the anchor's row alone.
    run.step(["anchor", "zero", "partial"], rows=1)
    # A new stream takes a reused page.
    run.driver.add_stream("late", [{} for _ in range(3)])
    late_active = ["anchor", "late"]
    run.step(late_active)
    late_block = run.driver.handles["late"][0]
    assert late_block in (zero_block, partial_block), "the page was not reused"
    page = run.page(late_block)
    appended = int(page["len_pools"][0])
    # A fresh row (head 0, valid 0) appended the one step's F frames.
    assert appended == frames, (appended, frames)
    if layout == "ring":
        assert int(page["head_pools"][0]) == frames, page["head_pools"][0]
    for layer in range(layers):
        for plane, stored in zip(
            run.logical(late_block, layer), run.physical(late_block, layer), strict=True
        ):
            assert not plane[: capacity - appended].any(), "a stale column survived"
            assert plane[capacity - appended :].any()
            if layout == "ring":
                # The ring wrote only the new frames, at slots 0..F-1; the
                # old session's data is still in the dead slots (the gather
                # masks it: the logical plane above holds zeros there).
                assert stored[frames:].any(), "the ring's dead slots were erased"
                assert stored[:frames].any()
            else:
                # The shift layout commits whole planes, dead columns zero.
                assert not stored[: capacity - appended].any()
                assert torch.equal(stored, plane)
    # The anchor keeps advancing past saturation: more than 3*C frames.
    done = len(run.sizes)
    while run.driver.streams["anchor"].delivered < anchor_steps:
        run.step(["anchor"])
        anchor_valid.append(
            int(run.page(run.driver.handles["anchor"][0])["len_pools"][0])
        )
    assert anchor_valid[-1] == capacity
    assert run.driver.streams["anchor"].delivered * frames >= 3 * capacity
    assert len(run.sizes) > done
    assert run.replays >= MIN_REPLAYS, run.replays


#: The per-page state a zero-count row's final tail may touch besides the
#: encoder's window (frontend counters and tails, decoder state, books): the
#: sustained zero-count test puts these rows back each step so the same row
#: can repeat; only the encoder's pages are asserted unchanged.
RESTORED_POOLS = (
    "h_pool",
    "c_pool",
    "book_pool",
    "frontend_raw_pool",
    "frontend_mel_pool",
    "frontend_counter_pool",
    "endpoint_book_pool",
)


@pytest.mark.parametrize("lookahead", [0, 3], ids=["80ms", "320ms"])
@pytest.mark.parametrize("arm", ["eager-graphed", "dense-graphed"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_compiled_zero_count_rows_keep_their_saturated_pages_over_replays(
    on_cuda, lookahead, arm, layout
):
    """O6 through the compiled encoder and the production state-update path:
    three saturated pages (at different ring positions: they saturate after
    one, two and three further steps) take a zero-count row (an empty final
    tail, a clean row with no new frame) at every one of at least 100 graph
    replays, in the same replays as two advancing rows. At every replay each
    zero-count page's encoder state (planes, heads, valid counts, channel and
    time caches, every layer) is bit-identical to its saturated value, the
    advancing rows' planes change, every row succeeded, the null page of
    every pool is zero, and the replay equals the graphs-off transaction
    (``_Run.step``).

    A serving stream cannot repeat a final tail: the frontend marks it
    finalized and masks any later row. The test puts the rows' non-encoder
    state (frontend counters and tails, decoder state, books: ``RESTORED_POOLS``)
    back to its saturated value after each replay, as it was before the
    empty tail, so the same stream can be driven again; the encoder's state is
    never touched by the test. Before each restore the test asserts the row's
    finalized counter is 1, which shows the replay accepted the empty final tail.

    Two caveats. The route is crafted: serving yields one such row per page.
    And each replay repeats the identical zero-count input, which is what a
    long run of zero-count steps looks like."""
    run = _build_run(on_cuda, arm, lookahead, layout_overrides(layout))
    env = run.env
    capacity = int(env.config.att_context_left)
    frames = lookahead + 1
    fill = -(-capacity // frames) + 2
    repeats = MIN_REPLAYS + 5
    run.driver.add_stream("a1", [{} for _ in range(fill + 2 + repeats + 2)])
    run.driver.add_stream("a2", [{} for _ in range(fill + 2 + repeats + 2)])
    zeros = ("z1", "z2", "z3")
    for offset, name in enumerate(zeros):
        run.driver.add_stream(
            name,
            [{} for _ in range(fill + offset)]
            + [{"samples": 0, "final": True} for _ in range(repeats)],
        )
    anchors = ["a1", "a2"]
    for step in range(fill + 2):
        # z1 takes fill regular units, z2 one more, z3 two more: the pages
        # saturate at different ring positions.
        live = [name for offset, name in enumerate(zeros) if step < fill + offset]
        run.step(anchors + live)
    blocks = {name: run.driver.handles[name][0] for name in zeros}
    pools = env.pools()
    for name, block in blocks.items():
        assert int(run.page(block)["len_pools"][0]) == capacity, name
    if layout == "ring":
        heads = {int(run.page(block)["head_pools"][0]) for block in blocks.values()}
        assert len(heads) == len(zeros), f"the ring positions coincide: {heads}"
    saturated = {name: run.page(block) for name, block in blocks.items()}
    kept = {
        name: {
            pool: tensor[block].clone()
            for pool, tensor in pools.tensors.items()
            if pool in RESTORED_POOLS
        }
        for name, block in blocks.items()
    }
    before_replays = run.replays
    anchor_blocks = [run.driver.handles[name][0] for name in anchors]
    previous = [run.logical(block, 0) for block in anchor_blocks]
    for index in range(repeats):
        record = run.step(anchors + list(zeros))
        assert len(record.plan.request_ids) == len(anchors) + len(zeros)
        pools = env.pools()
        for name, block in blocks.items():
            now = run.page(block)
            for pool in ENCODER_POOLS:
                for layer, (was, is_) in enumerate(
                    zip(saturated[name][pool], now[pool], strict=True)
                ):
                    assert torch.equal(was, is_), (
                        index,
                        name,
                        pool,
                        layer,
                        "a zero-count row changed its saturated page",
                    )
            # The empty final tail was accepted at this replay: the row is
            # finalized (the frontend sets it only for a clean row).
            counters = pools.tensors["frontend_counter_pool"][block]
            assert int(counters[CTR_FINALIZED]) == 1, (
                index,
                name,
                "the replay did not accept the empty final tail",
            )
            for pool, value in kept[name].items():
                pools.tensors[pool][block].copy_(value)
        for pool, tensor in pools.flat():
            assert not tensor[record.plan.null_block_id].any(), (index, pool)
        for position, block in enumerate(anchor_blocks):
            current = run.logical(block, 0)
            assert any(
                not torch.equal(x, y)
                for x, y in zip(current, previous[position], strict=True)
            ), (index, anchors[position], "an advancing row's page did not change")
            previous[position] = current
    assert run.replays - before_replays >= MIN_REPLAYS, run.replays - before_replays
    # Every replay held the advancing rows and the zero-count rows together.
    assert set(run.sizes[-repeats:]) == {len(anchors) + len(zeros)}
