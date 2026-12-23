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

from vllm_nemotron_asr_streaming.nemotron_asr import state_scatter

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

N = 8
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

    def __init__(self, real, log: list) -> None:
        self.real = real
        self.log = log

    def __getitem__(self, grid):
        launcher = self.real[grid]

        def launch(pool, scratch, *args, **kwargs):
            capturing = torch.cuda.is_current_stream_capturing()
            warmed = (
                state_scatter._cuda_slot_specialization(pool, scratch)
                in state_scatter._WARMED_SLOT_SPECIALIZATIONS
            )
            before = _cache_size(self.real)
            result = launcher(pool, scratch, *args, **kwargs)
            after = _cache_size(self.real)
            self.log.append((capturing, warmed, before, after))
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
    monkeypatch.setattr(
        state_scatter,
        "_masked_slot_scatter_kernel",
        _KernelSpy(state_scatter._masked_slot_scatter_kernel, log),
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
    if layout == "shift":
        assert not log, "the shift layout launched a slot scatter"
        assert not pools.tensors["head_pools"]
        return
    assert captured, "no slot-scatter launch was captured"
    for _, warmed, before, after in captured:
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
# O1b in compiled execution with graph capture


def _encoder_outputs(execution) -> list[torch.Tensor]:
    """The encoder's output buffers of every sealed graph entry (the storage
    the captured cells' nested encoder transition writes), cloned."""
    outputs = []
    for key in sorted(execution._graph_entries, key=repr):
        entry = execution._graph_entries[key]
        outputs += [entry.raw.detach().clone(), entry.conditioned.detach().clone()]
    return outputs


def _o1b_run(on_cuda, arm: str, lookahead: int, overrides: dict):
    """One window form over the O1b row plan through captured cells, ``3*C/F +
    10`` steps long; returns the env, each step's encoder outputs and the
    batch sizes the steps ran."""
    env = on_cuda(
        startup=True,
        lookahead=lookahead,
        n=N,
        populations=[1, 3, N],
        overrides={**overrides, "encoder_execution_arm": arm},
    )
    execution = env.model._encoder_execution
    assert execution.arm == arm
    assert execution._batch_invariant_mode.enabled
    # The ring capacity C and the frames F one step appends.
    steps = 3 * int(env.config.att_context_left) // (lookahead + 1) + 10
    if arm == "dense-graphed":
        assert execution._compiled_frames, "the dense-graphed arm did not compile"
    driver = g.Driver(env)
    names = [f"s{i}" for i in range(N)]
    for name in names:
        driver.add_stream(name, [{} for _ in range(steps)])
    # s0 is active at every step; s7 is admitted mid-run (a fresh admission,
    # its first unit comes mid-way); the batch size cycles 8, 1, 3.
    outputs, sizes = [], []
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
        driver.step(only=active)
        sizes.append(len(active))
        outputs.append(_encoder_outputs(execution))
    pools = env.pools()
    assert bool(pools.tensors.get("key_pools")) == (
        overrides.get("experimental_encoder_window_state") == "projections"
    )
    return env, outputs, sizes


@pytest.mark.parametrize("lookahead", [0, 1, 3], ids=["80ms", "160ms", "320ms"])
@pytest.mark.parametrize("arm", ["eager-graphed", "dense-graphed"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_o1b_compiled_projections_equal_inputs_bitwise_through_captured_cells(
    on_cuda, monkeypatch, lookahead, arm, layout
):
    """O1b in compiled execution with graph capture: FP32 state, explicit lane,
    ``VLLM_BATCH_INVARIANT=1``. The same rows (one stream active at every
    step, batches of 8, 1 and 3 rows, one stream admitted mid-run on a reused
    slot) are driven through captured cells, on the ``eager-graphed`` and
    ``dense-graphed`` encoder arms, with ``"inputs"`` and with
    ``"projections"`` over ``3*C/F + 10`` steps, so the ring wraps; the
    encoder's outputs at every step are bitwise equal (``torch.equal``).
    Both storage layouts run: the ring and the shift layout, each against
    ``"inputs"``."""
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
        env, outputs, sizes = _o1b_run(on_cuda, arm, lookahead, overrides)
        assert {1, 3, N} <= set(sizes), sorted(set(sizes))
        assert any(t.any() for step in outputs for t in step), (
            "the encoder output buffers were never written"
        )
        results[form] = outputs
        reference_env = env
    inputs, projections = results["inputs"], results["projections"]
    assert len(inputs) == len(projections)
    for step, (a, b) in enumerate(zip(inputs, projections, strict=True)):
        assert len(a) == len(b)
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            assert torch.equal(x, y), (step, index)
