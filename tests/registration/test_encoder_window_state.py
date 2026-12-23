# SPDX-License-Identifier: Apache-2.0
"""The opt-in projected attention window (``experimental_encoder_window_state``).

Under ``"projections"`` each encoder layer stores the ``linear_k`` and
``linear_v`` projections of its window in a ring of ``C`` slots per page with
a per-session head, in place of the normed attention inputs. A step projects
only its new frames, the transaction gathers each ring in logical order
(oldest first, dead columns zero) and the commit stores only the step's new
valid frames through a predicated slot scatter.

These tests pin the selector and its startup refusal, the page it authors
(O4), the slot scatter, the ring invariants I1 to I4 (O6) and the encoder's
equality with ``"inputs"`` over long runs that fill and wrap the ring (O1).
The transitions of the design's table (O5) are driven through the same
gather and predicated commit around ``stream_step``.

``experimental_encoder_window_layout`` ``"shift"`` (the design's fallback
layout) keeps the same planes in logical order and advances them by the
per-row gather the inputs form uses, so there is no head and no slot scatter:
its O1 and O5 cases run beside the ring's, and its page has the ring's bytes.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch
from support.window_state import (
    LAYOUTS,
    PROJECTIONS,
    Arm,
    check_schedule,
    make_encoder,
    o1_runs,
)

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
    _gather_window_plane,
    _window_ring_index,
    tagged_resident_pool_sequence,
    window_frame_counts,
)
from vllm_nemotron_asr_streaming.nemotron_asr.configuration_nemotron_asr import (
    NemotronASRConfig,
)
from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
    author_state_manifest,
    encoder_window_layout_name,
    encoder_window_state_name,
)
from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
    allocate_state_scratch,
    build_nemotron_state_layout,
    project_nemotron_state_pools,
)
from vllm_nemotron_asr_streaming.nemotron_asr.state_scatter import (
    launch_rejected_row_slot_scatter,
    masked_page_scatter_,
    masked_slot_scatter_,
    validate_masked_slot_scatter,
)


def _config(window=None, compute=None, state=None, **values) -> NemotronASRConfig:
    config = NemotronASRConfig()
    if compute is not None:
        config.experimental_encoder_compute_dtype = compute
    if state is not None:
        config.experimental_encoder_state_dtype = state
    if window is not None:
        config.experimental_encoder_window_state = window
    for name, value in values.items():
        setattr(config, name, value)
    return config


# ---------------------------------------------------------------------------
# The selector


def test_selector_defaults_to_the_published_page():
    for config in (_config(), _config("inputs")):
        assert encoder_window_state_name(config) == "inputs"
    assert author_state_manifest(_config("inputs")) == author_state_manifest(
        _config()
    )
    assert encoder_window_state_name(_config(PROJECTIONS)) == PROJECTIONS
    # Valid with both encoder state dtypes.
    assert (
        encoder_window_state_name(_config(PROJECTIONS, "float16", "float16"))
        == PROJECTIONS
    )


def test_selector_refuses_other_values_and_f_above_c():
    with pytest.raises(ValueError, match="must be"):
        encoder_window_state_name(_config("ring"))
    # The widest geometry appends 14 valid frames per step: a window of fewer
    # slots cannot hold one step's frames in distinct slots.
    with pytest.raises(ValueError, match="at most att_context_left"):
        author_state_manifest(_config(PROJECTIONS, att_context_left=13))
    assert encoder_window_state_name(_config(PROJECTIONS, att_context_left=14))
    assert window_frame_counts() == (1, 2, 4, 7, 14)


def test_layout_selector_defaults_to_the_ring_and_refuses_unsupported_use():
    assert encoder_window_layout_name(_config()) == "ring"
    assert encoder_window_layout_name(_config(PROJECTIONS)) == "ring"
    for layout in LAYOUTS:
        config = _config(PROJECTIONS, experimental_encoder_window_layout=layout)
        assert encoder_window_layout_name(config) == layout
        author_state_manifest(config)
        # Valid with both encoder state dtypes.
        fp16 = _config(
            PROJECTIONS, "float16", "float16", experimental_encoder_window_layout=layout
        )
        assert encoder_window_layout_name(fp16) == layout
    # Not supported without the projected window ("inputs" or unset).
    for window in (None, "inputs"):
        config = _config(window, experimental_encoder_window_layout="shift")
        with pytest.raises(ValueError, match="window_layout is not"):
            encoder_window_layout_name(config)
        with pytest.raises(ValueError, match="is not supported without"):
            author_state_manifest(config)
    for bad in ("fifo", "", "Ring"):
        config = _config(PROJECTIONS, experimental_encoder_window_layout=bad)
        with pytest.raises(ValueError, match="window_layout is not"):
            author_state_manifest(config)


# ---------------------------------------------------------------------------
# O4: the page


@pytest.mark.parametrize(
    ("dtype", "total"),
    [(None, 11_812_840), ("float16", 5_914_600)],
    ids=["fp32", "fp16"],
)
def test_o4_manifest_bytes_and_order(dtype, total):
    inputs = author_state_manifest(_config(None, dtype, dtype))
    projected = author_state_manifest(_config(PROJECTIONS, dtype, dtype))
    config = _config()
    plane = 2 if dtype == "float16" else 4
    window = config.att_context_left * config.d_model * plane
    assert projected["total_page_bytes"] == total
    assert projected["total_page_bytes"] == sum(
        _entry_bytes(entry) for entry in projected["entries"]
    )
    # The window grows from C*d*s to 2*C*d*s + 4 bytes per layer.
    assert projected["total_page_bytes"] - inputs["total_page_bytes"] == (
        config.n_layers * (window + 4)
    )
    # key, value and head take channel's place; conv.time and valid follow.
    names = [entry["name"] for entry in projected["entries"]]
    for layer in range(config.n_layers):
        prefix = f"encoder.layers.{layer}."
        start = names.index(prefix + "window.key")
        assert names[start : start + 5] == [
            prefix + suffix
            for suffix in (
                "window.key",
                "window.value",
                "window.head",
                "conv.time",
                "window.valid",
            )
        ]
    assert not any(name.endswith(".window.channel") for name in names)
    entries = {entry["name"]: entry for entry in projected["entries"]}
    key = entries["encoder.layers.0.window.key"]
    assert key["shape"] == [config.att_context_left, config.d_model]
    assert key["dtype"] == (dtype or "float32")
    assert entries["encoder.layers.0.window.value"] == {
        **key,
        "name": "encoder.layers.0.window.value",
    }
    assert entries["encoder.layers.0.window.head"] == {
        "name": "encoder.layers.0.window.head",
        "shape": [1],
        "dtype": "int32",
        "init": "zeros",
    }
    # Every other entry is the inputs page's, in its order; the heads add a
    # multiple of 8 bytes, so the counters' alignment padding is unchanged.
    rest = [e for e in projected["entries"] if ".window." not in e["name"]]
    assert rest == [e for e in inputs["entries"] if ".window." not in e["name"]]
    layout = build_nemotron_state_layout(_config(PROJECTIONS, dtype, dtype))
    assert layout.page_size_bytes == total


@pytest.mark.parametrize("dtype", [None, "float16"], ids=["fp32", "fp16"])
def test_o4_shift_page_has_the_rings_bytes_and_planes(dtype):
    ring = author_state_manifest(_config(PROJECTIONS, dtype, dtype))
    shift = author_state_manifest(
        _config(PROJECTIONS, dtype, dtype, experimental_encoder_window_layout="shift")
    )
    assert shift["total_page_bytes"] == ring["total_page_bytes"]
    assert [
        (e["shape"], e["dtype"], e["init"]) for e in shift["entries"]
    ] == [(e["shape"], e["dtype"], e["init"]) for e in ring["entries"]]
    # The same planes; the head's bytes are a spare entry, never written.
    ring_names = [e["name"] for e in ring["entries"]]
    shift_names = [e["name"] for e in shift["entries"]]
    assert shift_names == [
        n.replace(".window.head", ".window.spare") for n in ring_names
    ]
    assert not any(n.endswith(".window.head") for n in shift_names)
    layout = build_nemotron_state_layout(
        _config(PROJECTIONS, dtype, dtype, experimental_encoder_window_layout="shift")
    )
    assert layout.page_size_bytes == ring["total_page_bytes"]


def _entry_bytes(entry) -> int:
    size = {"float32": 4, "float16": 2, "int32": 4, "int64": 8}[entry["dtype"]]
    count = 1
    for dimension in entry["shape"]:
        count *= dimension
    return count * size


def test_o4_page_views_project_key_value_and_head():
    config = _config(PROJECTIONS)
    layout = build_nemotron_state_layout(config)
    scratch = allocate_state_scratch(layout, 3, torch.device("cpu"))
    pools = project_nemotron_state_pools(
        scratch.views, layout, n_layers=config.n_layers
    )
    assert pools.channel == ()
    assert len(pools.key) == len(pools.value) == len(pools.head) == config.n_layers
    assert pools.key[0].shape == (3, config.att_context_left, config.d_model)
    assert pools.head[0].shape == (3, 1) and pools.head[0].dtype == torch.int32
    kwargs = pools.pool_kwargs()
    assert kwargs["channel_pools"] == []
    kinds = [kind for _, kind in tagged_resident_pool_sequence(**kwargs)]
    assert kinds.count("slot") == 2 * config.n_layers
    tagged = tagged_resident_pool_sequence(**kwargs)
    assert all(
        kind == "slot" for pool, kind in tagged[: 2 * config.n_layers]
    ), "key and value pools come first, in the channel pools' place"
    # The inputs page projects the channel family only.
    inputs = build_nemotron_state_layout(_config())
    scratch = allocate_state_scratch(inputs, 2, torch.device("cpu"))
    pools = project_nemotron_state_pools(
        scratch.views, inputs, n_layers=config.n_layers
    )
    assert len(pools.channel) == config.n_layers
    assert pools.key == pools.value == pools.head == ()


def test_o4_shift_page_views_project_planes_and_no_head():
    config = _config(PROJECTIONS, experimental_encoder_window_layout="shift")
    layout = build_nemotron_state_layout(config)
    scratch = allocate_state_scratch(layout, 3, torch.device("cpu"))
    pools = project_nemotron_state_pools(
        scratch.views, layout, n_layers=config.n_layers
    )
    assert pools.channel == () and pools.head == ()
    assert len(pools.key) == len(pools.value) == config.n_layers
    assert pools.key[0].shape == (3, config.att_context_left, config.d_model)
    kwargs = pools.pool_kwargs()
    assert kwargs["head_pools"] == [] and len(kwargs["key_pools"]) == config.n_layers
    tagged = tagged_resident_pool_sequence(**kwargs)
    # The planes are committed whole, by the page scatter.
    assert {kind for _, kind in tagged} == {"page"}
    keys = {id(pool) for pool in (*pools.key, *pools.value)}
    assert keys <= {id(pool) for pool, _ in tagged}


def test_o4_the_profile_invocation_stages_both_planes():
    """The memory profile runs the transaction over pools of the selected
    page, so its gather stages both planes of every layer."""
    from vllm_nemotron_asr_streaming.nemotron_asr.profile_execution import (
        build_profile_invocation,
    )

    config = _config(PROJECTIONS)
    config.hidden_size = 32_768
    config.audio_chunk_token_id = 7
    invocation = build_profile_invocation(
        config, num_rows=2, device=torch.device("cpu")
    )
    pools = invocation.pools
    assert len(pools.key) == len(pools.value) == config.n_layers
    assert pools.channel == ()


# ---------------------------------------------------------------------------
# The slot scatter


def _slot_descriptor(rows=3, frames=2, capacity=5, width=4, blocks=6):
    pool = torch.zeros(blocks, capacity, width)
    scratch = torch.arange(rows * frames * width, dtype=torch.float32).reshape(
        rows, frames, width
    ) + 1
    return SimpleNamespace(
        pool=pool,
        scratch=scratch,
        blocks=torch.arange(1, rows + 1, dtype=torch.int64),
        head=torch.tensor([4, 0, 2][:rows], dtype=torch.int32),
        count=torch.tensor([2, 1, 0][:rows], dtype=torch.int32),
        status=torch.zeros(rows, dtype=torch.int32),
    )


def test_slot_scatter_stores_only_clean_rows_valid_frames_mod_c():
    d = _slot_descriptor()
    d.status[1] = 4  # a failed row stores nothing
    masked_slot_scatter_(d.pool, d.scratch, d.blocks, d.head, d.count, d.status)
    expected = torch.zeros_like(d.pool)
    expected[1, 4] = d.scratch[0, 0]
    expected[1, 0] = d.scratch[0, 1]  # wraps
    assert torch.equal(d.pool, expected)


# @spec TXG-MASK-007
def test_several_rejected_rows_on_the_null_page_leave_it_zero():
    """Capture rows: all name block 0, all carry a nonzero status, all with a
    full count. Neither scatter stores; the null page stays zero."""
    rows, frames = 4, 2
    pool = torch.zeros(3, 5, 4)
    head_pool = torch.zeros(3, 1, dtype=torch.int32)
    masked_slot_scatter_(
        pool,
        torch.ones(rows, frames, 4),
        torch.zeros(rows, dtype=torch.int64),
        torch.arange(rows, dtype=torch.int32),
        torch.full((rows,), frames, dtype=torch.int32),
        torch.full((rows,), 1, dtype=torch.int32),
    )
    masked_page_scatter_(
        head_pool,
        torch.ones(rows, 1, dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int64),
        torch.full((rows,), 1, dtype=torch.int32),
    )
    launch_rejected_row_slot_scatter(pool, frames, page=0)
    assert not pool.any() and not head_pool.any()


@pytest.mark.parametrize(
    "defect",
    [
        "frames_above_capacity",
        "width",
        "dtype",
        "blocks_dtype",
        "head_dtype",
        "count_rows",
        "rank",
        "alias",
    ],
)
def test_slot_scatter_validation_refuses_bad_descriptors(defect):
    d = _slot_descriptor()
    args = [d.pool, d.scratch, d.blocks, d.head, d.count, d.status]
    if defect == "frames_above_capacity":
        args[1] = torch.zeros(3, 6, 4)
    elif defect == "width":
        args[1] = torch.zeros(3, 2, 5)
    elif defect == "dtype":
        args[1] = d.scratch.half()
    elif defect == "blocks_dtype":
        args[2] = d.blocks.to(torch.int32)
    elif defect == "head_dtype":
        args[3] = d.head.to(torch.int64)
    elif defect == "count_rows":
        args[4] = d.count[:2]
    elif defect == "rank":
        args[0] = d.pool.reshape(6, -1)
    elif defect == "alias":
        args[1] = d.pool[:3, :2]
    with pytest.raises(ValueError):
        validate_masked_slot_scatter(*args)


# ---------------------------------------------------------------------------
# O6: the ring invariants


@pytest.mark.parametrize("frames", [1, 2, 4, 14])
def test_o6_ring_invariants(frames):
    """Random valid counts per row over up to 3*C steps, one row appending F
    at every step, wrap at saturation and long zero runs after it, rows of
    different heads in one batch, and rejected capture rows on block 0: after
    every step each row's head, valid count, slots and logical gather follow
    I1 to I4, and the null page stays zero."""
    capacity, width, rows = 9 if frames < 9 else 14, 3, 4
    rng = random.Random(frames)
    pool = torch.zeros(rows + 1, capacity, width)
    head_pool = torch.zeros(rows + 1, 1, dtype=torch.int32)
    valid_pool = torch.zeros(rows + 1, 1, dtype=torch.int32)
    history: list[list[float]] = [[] for _ in range(rows)]
    blocks = torch.arange(1, rows + 1, dtype=torch.int64)
    clean = torch.zeros(rows, dtype=torch.int32)
    tag = 0.0
    for step in range(3 * capacity):
        counts = []
        for row in range(rows):
            if row == 0:
                count = frames  # n_b = F at every step
            elif row == 1 and step >= capacity:
                count = 0  # a long zero run after saturation
            else:
                count = rng.randint(0, frames)
            counts.append(count)
        head0 = head_pool[blocks].reshape(-1)
        valid0 = valid_pool[blocks].reshape(-1)
        before = pool.clone()
        scratch = torch.zeros(rows, frames, width)
        for row, count in enumerate(counts):
            for j in range(count):
                tag += 1.0
                scratch[row, j] = tag
                history[row].append(tag)
        count32 = torch.tensor(counts, dtype=torch.int32)
        masked_slot_scatter_(pool, scratch, blocks, head0, count32, clean)
        head_next = ((head0 + count32) % capacity).to(torch.int32).reshape(-1, 1)
        valid_next = torch.clamp(valid0 + count32, max=capacity).reshape(-1, 1)
        masked_page_scatter_(head_pool, head_next, blocks, clean)
        masked_page_scatter_(valid_pool, valid_next.to(torch.int32), blocks, clean)
        # Rejected capture rows on block 0 store nothing.
        masked_slot_scatter_(
            pool,
            torch.ones(2, frames, width),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int32),
            torch.full((2,), frames, dtype=torch.int32),
            torch.ones(2, dtype=torch.int32),
        )
        assert not pool[0].any() and not head_pool[0].any()
        for row, count in enumerate(counts):
            block = row + 1
            h0, v0 = int(head0[row]), int(valid0[row])
            # I1
            assert int(head_pool[block]) == (h0 + count) % capacity
            assert int(valid_pool[block]) == min(v0 + count, capacity)
            # I2: exactly the count's slots from the head changed
            written = {(h0 + j) % capacity for j in range(count)}
            for slot in range(capacity):
                same = torch.equal(pool[block, slot], before[block, slot])
                assert same == (slot not in written), (step, row, slot)
        # I3, I4: the logical gather holds the newest `valid` frames in order,
        # oldest first, and zeros before them.
        head1 = head_pool[blocks].reshape(-1)
        valid1 = valid_pool[blocks].reshape(-1)
        slot, live = _window_ring_index(head1, valid1, capacity)
        staged = _gather_window_plane(pool, blocks, slot, live)
        for row in range(rows):
            valid = int(valid1[row])
            expected = torch.zeros(capacity, width)
            if valid:
                newest = torch.tensor(history[row][-valid:])
                expected[capacity - valid :] = newest.reshape(-1, 1)
            assert torch.equal(staged[row], expected), (step, row)
            # I3: slot s is live iff its age (head - 1 - s) mod C < valid,
            # the same slots the logical gather reads as live columns.
            ages = (head1[row] - 1 - torch.arange(capacity)).remainder(capacity)
            assert set(slot[row][live[row]].tolist()) == set(
                torch.nonzero(ages < valid).reshape(-1).tolist()
            )


def test_ring_index_is_in_range_whatever_a_page_holds():
    head = torch.tensor([-7, 0, 123456, 2**31 - 1], dtype=torch.int32)
    valid = torch.tensor([0, 3, 56, 1], dtype=torch.int32)
    slot, live = _window_ring_index(head, valid, 56)
    assert int(slot.min()) >= 0 and int(slot.max()) < 56
    assert live.sum(dim=1).tolist() == [0, 3, 56, 1]


# ---------------------------------------------------------------------------
# O1: the encoder against "inputs"


def _assert_equal_runs(result, *, bitwise: bool):
    reference, projected = result.reference, result.projected
    assert reference.keys() == projected.keys()
    for key, value in reference.items():
        assert torch.equal(value, projected[key]), key


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("frames", [1, 2, 4], ids=["80ms", "160ms", "320ms"])
def test_o1_ring_bookkeeping_is_arithmetically_equivalent_to_inputs(
    frames, layout, monkeypatch
):
    """An arithmetic-equivalence check of the ring bookkeeping, not the O1
    oracle: the projection GEMM is replaced by a row-invariant FP64-accumulate
    product rounded once to FP32, so that the only difference between the
    forms is where the window's projections come from (the ring, written one
    step earlier, against the normed inputs projected again). Under it every
    output of every step is bitwise equal over ``3*C/F + 10`` steps, with
    batch sizes up to 8, regrouping between steps, rows of different heads,
    partial finals, long zero runs after saturation and fresh admissions on
    reused pages mid-run. The production kernel is the subject of the unpatched
    test below (CPU, expected failure) and of the CUDA test."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    from vllm_nemotron_asr_streaming.nemotron_asr import batch_invariance

    def row_invariant_gemm(operand, matrix, bias):
        result = operand.double() @ matrix.double()
        if bias is not None:
            result = result + bias.double()
        return result.float()

    monkeypatch.setattr(batch_invariance, "invariant_gemm", row_invariant_gemm)
    result = o1_runs(frames, fp16=False, bi=True, layout=layout)
    check_schedule(result, frames)
    _assert_equal_runs(result, bitwise=True)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the CPU batch-invariant matmul is not row-invariant at small M, so "
        "projecting B*W new rows (projections) differs bitwise from projecting "
        "B*(C+W) rows (inputs): measured at 4917450 plus the round-3 schedule "
        "(batches of 1, 3 and 8): 696 of 1329, 243 of 666 and 105 of 369 outputs "
        "differing at 80, 160 and 320 ms, max abs 1.19e-6, 1.43e-6 and 1.19e-6, "
        "the same figures in the ring and shift layouts. "
        "The CUDA kernel is the O1 oracle's subject; the difference is bounded "
        "by the test below."
    ),
)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("frames", [1, 2, 4], ids=["80ms", "160ms", "320ms"])
def test_o1_fp32_explicit_lane_batch_invariant_cpu_production_gemm(
    frames, layout, monkeypatch
):
    """The frozen O1 oracle on CPU, FP32 explicit lane, ``VLLM_BATCH_INVARIANT=1``
    and the unpatched production GEMM: every output bitwise equal. It cannot
    hold on CPU (see the reason); the bitwise claim is checked on CUDA."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    result = o1_runs(frames, fp16=False, bi=True, layout=layout)
    check_schedule(result, frames)
    _assert_equal_runs(result, bitwise=True)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("frames", [1, 2, 4], ids=["80ms", "160ms", "320ms"])
def test_o1a_batch_invariant_cpu_production_gemm_is_within_the_tolerance_rule(
    frames, layout, monkeypatch
):
    """O1a: FP32 explicit lane, ``VLLM_BATCH_INVARIANT=1``, the unpatched CPU
    GEMM. The bitwise case above cannot hold on CPU; here the max abs
    difference of ``"projections"`` from ``"inputs"`` is bounded by the
    larger of the difference between two ``"inputs"`` runs of the same rows
    grouped into different batches and 1e-5, at every cadence."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    result = o1_runs(frames, fp16=False, bi=True, layout=layout)
    check_schedule(result, frames)
    other = result.other()
    grouping = max(
        float((value - other[key]).abs().max())
        for key, value in result.reference.items()
    )
    difference = max(
        float((value - result.projected[key]).abs().max())
        for key, value in result.reference.items()
    )
    assert difference <= max(grouping, 1e-5), (difference, grouping)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    ("frames", "fp16"),
    [(1, False), (2, False), (4, False), (1, True), (2, True), (4, True)],
    ids=[
        "80ms-fp32",
        "160ms-fp32",
        "320ms-fp32",
        "80ms-fp16",
        "160ms-fp16",
        "320ms-fp16",
    ],
)
def test_o1_other_lanes_meet_the_tolerance_rule(frames, fp16, layout):
    """Batch-invariant mode off (FP32 explicit lane) or the FP16 state (SDPA
    lane): the max abs difference from ``"inputs"`` is at most the larger of
    the difference between two ``"inputs"`` runs of the same rows grouped
    into different batches and the floor (1e-5 at FP32, 2e-3 at FP16)."""
    result = o1_runs(frames, fp16=fp16, bi=False, layout=layout)
    check_schedule(result, frames)
    other = result.other()
    floor = 2e-3 if fp16 else 1e-5
    grouping = max(
        float((value.float() - other[key].float()).abs().max())
        for key, value in result.reference.items()
    )
    difference = max(
        float((value.float() - result.projected[key].float()).abs().max())
        for key, value in result.reference.items()
    )
    assert difference <= max(grouping, floor), (difference, grouping, floor)


# ---------------------------------------------------------------------------
# O5: the transitions at the encoder level (the gather and the predicated
# commit around stream_step); tests/transaction_graph/
# test_window_state_transaction.py drives them through the transaction.


def _o5_step(arm, encoder, sessions, fresh, counts, status=None, pages=None, width=4):
    mel_width = 8 * (width + 2) - 7
    gen = torch.Generator().manual_seed(len(sessions) * 7 + int(sum(counts)))
    mel = torch.randn(len(sessions), 128, mel_width, generator=gen)
    return arm.step(
        encoder,
        mel,
        torch.tensor(
            pages if pages is not None else [s + 1 for s in sessions],
            dtype=torch.int64,
        ),
        torch.tensor(fresh),
        torch.zeros(len(sessions), dtype=torch.int64),
        torch.tensor(counts),
        width,
        status=None if status is None else torch.tensor(status, dtype=torch.int32),
    )


def _snapshot(arm):
    return {
        name: [pool.clone() for pool in family] for name, family in arm.pools.items()
    }


def _page_equal(arm, before, page):
    return all(
        torch.equal(pool[page], before[name][index][page])
        for name, family in arm.pools.items()
        for index, pool in enumerate(family)
    )


def _planes(arm):
    """The families that hold the projected window (and the ring's head)."""
    return ("key", "value", "head", "valid") if "head" in arm.pools else (
        "key", "value", "valid",
    )


@pytest.mark.parametrize("layout", LAYOUTS)
def test_o5_failed_and_rejected_rows_keep_planes_head_and_valid_together(layout):
    encoder = make_encoder(False, False)
    arm = Arm(PROJECTIONS, 5, 2, 64, 56, 9, torch.float32, layout=layout)
    sessions = [0, 1, 2, 3]
    _o5_step(arm, encoder, sessions, [True] * 4, [2, 2, 2, 2])
    _o5_step(arm, encoder, sessions, [False] * 4, [2, 1, 2, 2])
    before = _snapshot(arm)
    # Row 1: a device failure; row 2: a planned rejection; rows 0 and 3 clean.
    _o5_step(arm, encoder, sessions, [False] * 4, [2, 2, 2, 0], status=[0, 5, 1, 0])
    assert not _page_equal(arm, before, 1)
    assert _page_equal(arm, before, 2) and _page_equal(arm, before, 3)
    # Row 3 (n_b = 0, a clean status) is bit-identical in the planes and
    # head, as is a failed row; the clean row 0 advanced head and valid
    # together.
    for layer in range(2):
        for name in _planes(arm):
            assert torch.equal(
                arm.pools[name][layer][4], before[name][layer][4]
            ), (name, layer)
    assert int(arm.pools["valid"][0][1]) == int(before["valid"][0][1]) + 2
    if layout == "ring":
        assert int(arm.pools["head"][0][1]) == int(before["head"][0][1]) + 2
    else:
        # No head: the planes stay in logical order, so the clean row's window
        # is its old window shifted by its two new frames.
        assert "head" not in arm.pools
        for name in ("key", "value"):
            assert torch.equal(
                arm.pools[name][0][1][:-2], before[name][0][1][2:]
            ), name
    for layer in range(2):
        if layout == "ring":
            assert int(arm.pools["head"][layer][1]) == int(arm.pools["head"][0][1])
        assert int(arm.pools["valid"][layer][1]) == int(arm.pools["valid"][0][1])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_o5_rejected_rows_naming_the_null_page_leave_it_zero(layout):
    encoder = make_encoder(False, False)
    arm = Arm(PROJECTIONS, 3, 2, 64, 56, 9, torch.float32, layout=layout)
    # Unused rows and capture rows: three rows all naming the null page.
    _o5_step(
        arm, encoder, [0, 1, 2], [False] * 3, [2, 2, 2],
        status=[1, 1, 1], pages=[0, 0, 0],
    )
    assert all(not pool[0].any() for family in arm.pools.values() for pool in family)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_o5_fresh_admission_on_a_reused_page_reads_only_its_new_frames(layout):
    encoder = make_encoder(False, False)
    arm = Arm(PROJECTIONS, 3, 2, 64, 56, 9, torch.float32, layout=layout)
    arm.stale(1, seed=11)
    arm.stale(2, seed=12)
    # A fresh row gathers the null page (zeros, valid 0) and keeps its n_b
    # new frames over zeros.
    _o5_step(arm, encoder, [0, 1], [True, True], [2, 1])
    assert int(arm.pools["valid"][0][1]) == 2 and int(arm.pools["valid"][0][2]) == 1
    if layout == "ring":
        assert int(arm.pools["head"][0][1]) == 2 and int(arm.pools["head"][0][2]) == 1
        head = arm.pools["head"][0][1:3].reshape(-1)
        valid = arm.pools["valid"][0][1:3].reshape(-1)
        slot, live = _window_ring_index(head, valid, 56)
        staged = _gather_window_plane(
            arm.pools["key"][0], torch.tensor([1, 2]), slot, live
        )
        assert live.sum(dim=1).tolist() == [2, 1]
    else:
        # In logical order already: no stale column survives.
        staged = arm.pools["key"][0][1:3]
    # Stale slots beyond the new frames are never read: the staged window
    # has exactly valid live columns, the rest zero.
    assert not staged[0, :54].any() and staged[0, 54:].any()
    assert not staged[1, :55].any() and staged[1, 55:].any()
    # Resume and an endpoint firing keep the encoder state: the same rows
    # continue from their own pages.
    _o5_step(arm, encoder, [0, 1], [False, False], [2, 2])
    assert int(arm.pools["valid"][0][2]) == 3
    if layout == "ring":
        assert int(arm.pools["head"][0][1]) == 4


@pytest.mark.parametrize("frames", [1, 2, 4])
def test_o6_shift_invariants_over_wrapping_runs(frames):
    """The shift layout through the encoder over ``3*C/F + 10`` steps with
    ``C = 14``: one row appending F at every step, a long zero run after
    saturation, rows of different counts in one batch, a failed row at some
    steps and rejected capture rows on the null page. After every step each
    clean row's valid count is the sum of its counts capped at C and its dead
    columns are zero, a zero-count or failed row's planes are bit-identical,
    the window of a clean row is its old window shifted by its count, and the
    null page stays zero."""
    capacity, rows = 14, 4
    encoder = make_encoder(False, False)
    arm = Arm(PROJECTIONS, rows, 2, 64, capacity, 9, torch.float32, layout="shift")
    rng = random.Random(frames)
    held = [0] * rows
    for step in range(3 * capacity // frames + 10):
        counts = [
            frames
            if row == 0
            else 0
            if row == 1 and step >= capacity // frames + 2
            else rng.randint(0, frames)
            for row in range(rows)
        ]
        status = [0, 0, 5 if step % 7 == 3 else 0, 0]
        before = _snapshot(arm)
        _o5_step(
            arm, encoder, list(range(rows)), [step == 0] * rows, counts,
            status=status, width=frames + 2,
        )
        # Rejected capture rows name the null page with a nonzero status.
        _o5_step(
            arm, encoder, [0, 1], [False, False], [frames, frames],
            status=[1, 1], pages=[0, 0], width=frames + 2,
        )
        for row, count in enumerate(counts):
            page = row + 1
            if status[row]:
                assert _page_equal(arm, before, page), (step, row)
                continue
            held[row] = min(held[row] + count, capacity)
            assert int(arm.pools["valid"][0][page]) == held[row], (step, row)
            for layer in range(2):
                for name in ("key", "value"):
                    plane = arm.pools[name][layer][page]
                    assert not plane[: capacity - held[row]].any(), (step, row)
                    old = before[name][layer][page]
                    if count == 0:
                        assert torch.equal(plane, old), (step, row, "n_b = 0")
                    elif held[row] < capacity or step:
                        assert torch.equal(
                            plane[: capacity - count], old[count:]
                        ), (step, row, "shifted")
        assert all(
            not pool[0].any() for family in arm.pools.values() for pool in family
        )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("frames", [1, 2, 4])
def test_a_count_above_the_stored_frames_advances_head_and_valid_together(
    layout, frames
):
    """The count clamp keeps I1: a row whose logical length exceeds the F
    frames the step stores (here F + 1, inside the padded width F + 2, which
    the convolution cache indexes without error) advances the valid count, and
    in the ring the head, by the same F, as the commit's own clamp does."""
    encoder = make_encoder(False, False)
    arm = Arm(PROJECTIONS, 2, 2, 64, 56, 9, torch.float32, layout=layout)
    _o5_step(arm, encoder, [0, 1], [True, True], [frames + 1, frames], width=frames + 2)
    for layer in range(2):
        assert arm.pools["valid"][layer][1:3].reshape(-1).tolist() == [frames, frames]
        if layout == "ring":
            assert arm.pools["head"][layer][1:3].reshape(-1).tolist() == [
                frames,
                frames,
            ]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_uniform_drop_extra_form_is_refused_with_the_projected_window(layout):
    """``drop_extra`` (the uniform legacy form) is not supported with the
    projected window state: the count clamp is the per-row padded form's."""
    encoder = make_encoder(False, False)
    arm = Arm(PROJECTIONS, 2, 2, 64, 56, 9, torch.float32, layout=layout)
    width = 4
    mel = torch.randn(1, 128, 8 * (width + 2) - 7)
    with pytest.raises(ValueError, match="drop_extra is not supported"):
        arm.step(
            encoder,
            mel,
            torch.tensor([1]),
            torch.tensor([True]),
            None,
            None,
            width,
            drop_extra=2,
        )
