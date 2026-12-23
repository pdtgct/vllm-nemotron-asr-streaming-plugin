# SPDX-License-Identifier: Apache-2.0
"""The projected attention window on CUDA (``experimental_encoder_window_state``).

``gpu`` tier: these tests need a CUDA device (an A40 suffices) and the stage 1
vLLM build, and collect and skip without them.

* O1: the encoder with the ring or the shift layout against ``"inputs"``,
  FP32 explicit lane, batch-invariant mode on, the production CUDA GEMM:
  every output of every step bitwise equal. The CPU batch-invariant matmul is
  not row-invariant at small M, which is why the CPU form of this test is an
  expected failure.
* O1 tolerance: the FP16 state (SDPA lane) and FP32 with batch-invariant mode
  off, against ``"inputs"`` under the frozen tolerance rule, at all cadences.
* The Triton slot scatter against its CPU path: random descriptors with
  wraparound, both state dtypes, ``d = 1024``, every admitted frame count,
  layer views at a pointer that is not 16-byte aligned, failed and rejected
  rows, several rejected rows on block 0.
* O6 through graph replay: the commit of a step (gather the head and valid
  count, slot scatter, head and valid page scatters) captured once with
  rejected capture rows on block 0, then replayed 100 times over random
  descriptors, with one block pinned to a full count at every replay (more
  than 3*C frames) and a second block that, once saturated, takes only
  explicit count-0 rows and stays bit-identical; the ring invariants hold
  after every replay and the null page stays zero.
* A specialization that was not warmed is refused, and a warmed one is not
  compiled again.
"""

from __future__ import annotations

import random

import pytest
import torch
from support.window_state import LAYOUTS, check_schedule, o1_runs

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
    _gather_window_plane,
    _window_ring_index,
    window_frame_counts,
)
from vllm_nemotron_asr_streaming.nemotron_asr.state_scatter import (
    execute_masked_slot_scatter_,
    masked_page_scatter_,
    masked_slot_scatter_,
    validate_masked_slot_scatter,
    warmup_masked_page_scatter,
    warmup_masked_slot_scatter,
)

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

CUDA = "cuda"


# ---------------------------------------------------------------------------
# O1 on CUDA


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("frames", [1, 2, 4], ids=["80ms", "160ms", "320ms"])
def test_o1_fp32_explicit_lane_batch_invariant_is_bitwise_on_cuda(
    frames, layout, monkeypatch
):
    """FP32 state, explicit lane, ``VLLM_BATCH_INVARIANT=1``, the production
    batch-invariant CUDA GEMM (no patch): every output of every step is
    bitwise equal to ``"inputs"`` over ``3*C/F + 10`` steps, with batches of
    up to 8 rows regrouped between steps, rows of different heads, partial
    finals, long zero runs after saturation, fresh admissions on reused
    pages mid-run, and one always-active session appending ``F`` frames at
    every step for more than ``3*C`` frames from its one admission.

    Scope (O1b): the eager encoder at the encoder level, ``d_model`` as the
    harness builds it (64), the production kernel's row invariance across
    the two forms' row counts, in eager execution. Compiled execution with
    graph capture (the ``eager-graphed`` and ``dense-graphed`` arms) is the
    subject of ``test_o1b_compiled_*`` in
    ``tests/transaction_graph/test_window_state_gpu.py``."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    result = o1_runs(frames, fp16=False, bi=True, device=CUDA, layout=layout)
    check_schedule(result, frames)
    assert result.reference.keys() == result.projected.keys()
    for key, value in result.reference.items():
        assert torch.equal(value, result.projected[key]), key


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("frames", [1, 2, 4], ids=["80ms", "160ms", "320ms"])
@pytest.mark.parametrize(
    "fp16", [True, False], ids=["fp16-state-sdpa", "fp32-batch-invariant-off"]
)
def test_o1_cuda_other_lanes_meet_the_tolerance_rule(
    frames, fp16, layout, monkeypatch
):
    """The FP16 state (SDPA lane) and FP32 with batch-invariant mode off, on
    CUDA, eager and encoder-level: the max abs difference of ``"projections"``
    from ``"inputs"`` is at most the larger of the difference between two
    ``"inputs"`` runs of the same rows grouped into different batches and the
    frozen floor (1e-5 at FP32, 2e-3 at FP16), at every cadence."""
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    # vLLM's batch-invariant install is process-sticky: once any test in this
    # process has installed it (the compiled O1b test does), these lanes would
    # run with the mode on and pass for the wrong reason.
    try:
        from vllm.model_executor.determinism import batch_invariant
    except ImportError:  # pragma: no cover - the gpu tier has vLLM
        batch_invariant = None
    if batch_invariant is not None and getattr(
        batch_invariant, "_batch_invariant_MODE", False
    ):
        pytest.skip(
            "vLLM's batch-invariant mode is installed in this process; the "
            "mode-off lane needs a process that has not installed it"
        )
    result = o1_runs(frames, fp16=fp16, bi=False, device=CUDA, layout=layout)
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
# The Triton slot scatter against the CPU path


def _layer_pools(dtype, layers, blocks, capacity, width, padding, device):
    """One flat buffer and ``layers`` pool views over it, ``[blocks, C, d]``
    with a page stride of ``C*d + padding``. Layer 0 starts at an aligned
    address; every later layer starts at an element offset that leaves its
    pointer off 16-byte alignment, as a layer view inside one allocation does."""
    stride = capacity * width + padding
    span = blocks * stride
    flat = torch.empty(layers * (span + 8) + 8, dtype=dtype, device=device)
    item = flat.element_size()
    offsets, offset = [], 0
    for layer in range(layers):
        if layer:
            offset += 1
            while (flat.data_ptr() + offset * item) % 16 == 0:
                offset += 1
        offsets.append(offset)
        offset += span
    assert flat.numel() >= offset
    views = [
        flat.as_strided((blocks, capacity, width), (stride, width, 1), off)
        for off in offsets
    ]
    for layer, view in enumerate(views):
        aligned = view.data_ptr() % 16 == 0
        assert aligned == (layer == 0), (layer, view.data_ptr() % 16)
    return flat, views, offsets


def _random_descriptor(gen, rows, blocks, capacity, frames, width, dtype):
    """Rows of clean, failed and rejected status: clean rows on distinct live
    blocks, failed rows on other live blocks, rejected rows (several) on the
    null page with a full count, heads anywhere including at the wrap."""
    live = (torch.randperm(blocks - 1, generator=gen) + 1).tolist()
    status = torch.zeros(rows, dtype=torch.int32)
    block_ids = torch.zeros(rows, dtype=torch.int64)
    for row in range(rows):
        kind = int(torch.randint(0, 4, (1,), generator=gen))
        if kind == 0:  # a rejected capture row: block 0, nonzero status
            status[row] = int(torch.randint(1, 1 << 19, (1,), generator=gen))
        elif kind == 1:  # a failed row on a live block
            status[row] = int(torch.randint(1, 1 << 19, (1,), generator=gen))
            block_ids[row] = live.pop()
        else:  # a clean row
            block_ids[row] = live.pop()
    head = torch.randint(0, capacity, (rows,), generator=gen, dtype=torch.int32)
    wrap = torch.randint(0, 2, (rows,), generator=gen).bool()
    head = torch.where(
        wrap,
        (capacity - torch.randint(1, frames + 1, (rows,), generator=gen)).to(
            torch.int32
        ),
        head,
    )
    count = torch.randint(0, frames + 1, (rows,), generator=gen, dtype=torch.int32)
    count = torch.where(status != 0, torch.full_like(count, frames), count)
    scratch = torch.randn(rows, frames, width, generator=gen).to(dtype)
    return block_ids, head, count, status, scratch


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32], ids=["fp16", "fp32"])
@pytest.mark.parametrize("frames", list(window_frame_counts()))
def test_triton_slot_scatter_equals_the_cpu_path(dtype, frames):
    capacity, width, blocks, layers, rows = 56, 1024, 9, 3, 7
    gen = torch.Generator().manual_seed(frames * 31 + (dtype == torch.float16))
    padding = 5  # the page stride exceeds the page: pool pages are padded
    flat, views, offsets = _layer_pools(
        dtype, layers, blocks, capacity, width, padding, CUDA
    )
    garbage = torch.randn(flat.numel(), generator=gen).to(dtype)
    flat.copy_(garbage)
    # The reference: the same layout over host memory, the CPU path.
    ref_flat = garbage.clone()
    stride = capacity * width + padding
    ref_views = [
        ref_flat.as_strided((blocks, capacity, width), (stride, width, 1), off)
        for off in offsets
    ]
    for view in views:
        warmup_masked_slot_scatter(view, frames)
    launches = 0
    for trial in range(6):
        for layer, (view, ref) in enumerate(zip(views, ref_views, strict=True)):
            block_ids, head, count, status, scratch = _random_descriptor(
                gen, rows, blocks, capacity, frames, width, dtype
            )
            masked_slot_scatter_(
                view,
                scratch.to(CUDA),
                block_ids.to(CUDA),
                head.to(CUDA),
                count.to(CUDA),
                status.to(CUDA),
            )
            execute_masked_slot_scatter_(ref, scratch, block_ids, head, count, status)
            launches += 1
            # Every element of the allocation, padding and null page included.
            assert torch.equal(flat.cpu(), ref_flat), (trial, layer)
    assert launches == 6 * layers


# ---------------------------------------------------------------------------
# O6 through graph replay


class _Ring:
    """The host model of every block's ring: what I1 to I4 require."""

    def __init__(self, blocks: int, capacity: int) -> None:
        self.capacity = capacity
        self.history: list[list[float]] = [[] for _ in range(blocks)]
        self.head = [0] * blocks
        self.valid = [0] * blocks

    def append(self, block: int, tags: list[float]) -> None:
        self.history[block].extend(tags)
        self.head[block] = (self.head[block] + len(tags)) % self.capacity
        self.valid[block] = min(self.valid[block] + len(tags), self.capacity)


def test_o6_graph_replays_keep_the_ring_invariants_and_the_null_page():
    capacity, width, frames, blocks, rows, replays = 56, 256, 14, 7, 5, 100
    device = torch.device(CUDA)
    rng = random.Random(2026)
    _, (_, pool), _ = _layer_pools(
        torch.float32, 2, blocks, capacity, width, 3, device
    )  # layer 1: a misaligned view
    assert pool.data_ptr() % 16 != 0
    pool.zero_()
    head_pool = torch.zeros(blocks, 1, dtype=torch.int32, device=device)
    valid_pool = torch.zeros(blocks, 1, dtype=torch.int32, device=device)
    scratch = torch.zeros(rows, frames, width, device=device)
    block_ids = torch.zeros(rows, dtype=torch.int64, device=device)
    status = torch.ones(rows, dtype=torch.int32, device=device)
    count = torch.full((rows,), frames, dtype=torch.int32, device=device)

    def commit() -> None:
        # The step's commit: the head and valid count are read from the pages
        # the rows name, the slot scatter stores the new frames and the page
        # scatters store the advanced head and valid count, all under one status.
        head = head_pool.index_select(0, block_ids).reshape(-1)
        valid = valid_pool.index_select(0, block_ids).reshape(-1)
        masked_slot_scatter_(pool, scratch, block_ids, head, count, status)
        head_next = ((head + count) % capacity).to(torch.int32).reshape(-1, 1)
        valid_next = torch.clamp(valid + count, max=capacity).reshape(-1, 1)
        masked_page_scatter_(head_pool, head_next, block_ids, status)
        masked_page_scatter_(valid_pool, valid_next, block_ids, status)

    # Warm every specialization before capture; the capture rows all name
    # block 0 with a nonzero status, so nothing is stored.
    warmup_masked_slot_scatter(pool, frames)
    column = torch.zeros(rows, 1, dtype=torch.int32, device=device)
    warmup_masked_page_scatter(head_pool, column)
    warmup_masked_page_scatter(valid_pool, column)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            commit()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit()
    torch.cuda.synchronize()
    assert not pool.any() and not head_pool.any() and not valid_pool.any()

    model = _Ring(blocks, capacity)
    tag = 0.0
    # Row 0 is pinned to one fixed block and appends a full count, F frames,
    # at every replay. Row 1 is pinned to a second fixed block that appends
    # full counts for the first ``fill`` replays, saturating its ring, and
    # then carries explicit clean rows with count 0 (and live scratch it
    # must not store) for the rest of the run. Every other row draws from
    # the remaining blocks.
    pinned, silent = 1, 2
    fill = -(-capacity // frames) + 1
    free = list(range(3, blocks))
    snapshot = None
    for replay in range(replays):
        order = list(free)
        rng.shuffle(order)
        new_scratch = torch.zeros(rows, frames, width)
        new_blocks = torch.zeros(rows, dtype=torch.int64)
        new_status = torch.zeros(rows, dtype=torch.int32)
        new_count = torch.zeros(rows, dtype=torch.int32)
        appended: list[tuple[int, list[float]]] = []
        for row in range(rows):
            if row == 0:
                kind, block = "clean", pinned  # n_b = F at every replay
            elif row == 1:
                kind, block = "clean", silent
            elif row == rows - 1 or (row == rows - 2 and replay % 3 == 0):
                kind = "capture"  # a rejected row on the null page
            else:
                kind = rng.choice(["clean", "clean", "failed", "short"])
            if kind == "capture":
                new_status[row], new_count[row] = 1, frames
                continue
            if row > 1:
                block = order.pop()
            new_blocks[row] = block
            if kind == "failed":
                new_status[row] = rng.randint(1, 1 << 17)
            n = frames if kind != "short" else rng.randint(0, frames)
            if row == 0 or (row == 1 and replay < fill):
                n = frames
            elif row == 1:
                n = 0
            new_count[row] = n
            tags = []
            for j in range(frames if row == 1 else n):
                tag += 1.0
                new_scratch[row, j] = tag
                tags.append(tag)
            if kind != "failed":
                appended.append((block, tags[:n]))
        scratch.copy_(new_scratch)
        block_ids.copy_(new_blocks)
        status.copy_(new_status)
        count.copy_(new_count)
        graph.replay()
        torch.cuda.synchronize()
        for block, tags in appended:
            model.append(block, tags)
        # The null page is zero after every replay: plane, head and valid.
        assert not pool[0].any() and not head_pool[0].any() and not valid_pool[0].any()
        head = head_pool.cpu().reshape(-1)
        valid = valid_pool.cpu().reshape(-1)
        assert head.tolist() == model.head, replay
        assert valid.tolist() == model.valid, replay
        slot, live = _window_ring_index(head, valid, capacity)
        staged = _gather_window_plane(pool.cpu(), torch.arange(blocks), slot, live)
        for block in range(1, blocks):
            n = model.valid[block]
            expected = torch.zeros(capacity)
            if n:
                expected[capacity - n :] = torch.tensor(model.history[block][-n:])
            assert torch.equal(staged[block][:, 0], expected), (replay, block)
            assert torch.equal(staged[block][:, -1], expected), (replay, block)
        if replay == fill - 1:
            assert model.valid[silent] == capacity, "the second block saturated"
            snapshot = (
                pool[silent].clone(),
                head[silent].clone(),
                valid[silent].clone(),
            )
        elif snapshot is not None:
            # A saturated block that only receives explicit count-0 clean rows
            # keeps its plane, head and valid count bit-identical.
            assert torch.equal(pool[silent], snapshot[0]), replay
            assert torch.equal(head[silent], snapshot[1]), replay
            assert torch.equal(valid[silent], snapshot[2]), replay
    # The pinned block took F frames at every replay: more than 3*C of them.
    assert len(model.history[pinned]) == replays * frames
    assert len(model.history[pinned]) >= 3 * capacity
    assert replays - fill >= 50, "a long count-0 run after saturation"


def test_o6_shift_graph_replays_keep_the_planes_and_the_null_page():
    """The shift layout's commit under graph replay: the step's advance (the
    encoder's per-row gather of ``[plane | new]``, into the plane) and the
    page scatters of the planes and the valid count under one status, captured
    once with rejected capture rows on block 0 and replayed 100 times. One
    block takes a full count at every replay (more than 3*C frames); a second
    block saturates and then takes explicit clean count-0 rows, which leave its
    planes and valid count bit-identical; the planes always hold the newest
    ``valid`` frames in order over zeros, and the null page stays zero."""
    from vllm_nemotron_asr_streaming.nemotron_asr.encoder import (
        _gather_into,
        _stream_cache_indices,
    )

    capacity, width, frames, blocks, rows, replays = 56, 256, 14, 7, 5, 100
    device = torch.device(CUDA)
    rng = random.Random(2026)
    pool = torch.zeros(blocks, capacity, width, device=device)
    valid_pool = torch.zeros(blocks, 1, dtype=torch.int32, device=device)
    scratch = torch.zeros(rows, frames, width, device=device)
    block_ids = torch.zeros(rows, dtype=torch.int64, device=device)
    status = torch.ones(rows, dtype=torch.int32, device=device)
    count = torch.full((rows,), frames, dtype=torch.int64, device=device)

    def commit() -> None:
        plane = pool.index_select(0, block_ids)
        valid = valid_pool.index_select(0, block_ids)
        indices = (
            _stream_cache_indices(count, capacity)
            .unsqueeze(-1)
            .expand(rows, capacity, width)
        )
        source = torch.cat([plane, scratch], dim=1)
        # As production does: the advance is written in place into the
        # gathered plane, which the page scatter then commits.
        _gather_into(source, 1, indices, plane)
        valid_next = torch.clamp(
            valid + count.to(torch.int32).reshape(-1, 1), max=capacity
        )
        masked_page_scatter_(pool, plane, block_ids, status)
        masked_page_scatter_(valid_pool, valid_next, block_ids, status)

    warmup_masked_page_scatter(
        pool, torch.zeros(rows, capacity, width, device=device)
    )
    column = torch.zeros(rows, 1, dtype=torch.int32, device=device)
    warmup_masked_page_scatter(valid_pool, column)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            commit()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit()
    torch.cuda.synchronize()
    assert not pool.any() and not valid_pool.any()

    history = [[] for _ in range(blocks)]
    tag = 0.0
    pinned, silent = 1, 2
    fill = -(-capacity // frames) + 1
    free = list(range(3, blocks))
    snapshot = None
    for replay in range(replays):
        order = list(free)
        rng.shuffle(order)
        new_scratch = torch.zeros(rows, frames, width)
        new_blocks = torch.zeros(rows, dtype=torch.int64)
        new_status = torch.zeros(rows, dtype=torch.int32)
        new_count = torch.zeros(rows, dtype=torch.int64)
        appended: list[tuple[int, list[float]]] = []
        for row in range(rows):
            if row == 0:
                kind, block = "clean", pinned
            elif row == 1:
                kind, block = "clean", silent
            elif row == rows - 1 or (row == rows - 2 and replay % 3 == 0):
                kind = "capture"
            else:
                kind = rng.choice(["clean", "clean", "failed", "short"])
            if kind == "capture":
                new_status[row], new_count[row] = 1, frames
                continue
            if row > 1:
                block = order.pop()
            new_blocks[row] = block
            if kind == "failed":
                new_status[row] = rng.randint(1, 1 << 17)
            n = frames if kind != "short" else rng.randint(0, frames)
            if row == 0 or (row == 1 and replay < fill):
                n = frames
            elif row == 1:
                n = 0
            new_count[row] = n
            tags = []
            for j in range(frames if row == 1 else n):
                tag += 1.0
                new_scratch[row, j] = tag
                tags.append(tag)
            if kind != "failed":
                appended.append((block, tags[:n]))
        scratch.copy_(new_scratch)
        block_ids.copy_(new_blocks)
        status.copy_(new_status)
        count.copy_(new_count)
        graph.replay()
        torch.cuda.synchronize()
        for block, tags in appended:
            history[block].extend(tags)
        assert not pool[0].any() and not valid_pool[0].any()
        valid = valid_pool.cpu().reshape(-1).tolist()
        for block in range(1, blocks):
            n = min(len(history[block]), capacity)
            assert valid[block] == n, (replay, block)
            expected = torch.zeros(capacity)
            if n:
                expected[capacity - n :] = torch.tensor(history[block][-n:])
            plane = pool[block].cpu()
            assert torch.equal(plane[:, 0], expected), (replay, block)
            assert torch.equal(plane[:, -1], expected), (replay, block)
        if replay == fill - 1:
            assert valid[silent] == capacity, "the second block saturated"
            snapshot = (pool[silent].clone(), valid[silent])
        elif snapshot is not None:
            assert torch.equal(pool[silent], snapshot[0]), replay
            assert valid[silent] == snapshot[1], replay
    assert len(history[pinned]) == replays * frames
    assert len(history[pinned]) >= 3 * capacity
    assert replays - fill >= 50, "a long count-0 run after saturation"


# ---------------------------------------------------------------------------
# Warm-up


def test_an_unwarmed_slot_scatter_specialization_is_refused_not_compiled():
    """A pool view at a pointer alignment that was never launched is another
    specialization: validation refuses it before any kernel is traced, and
    warming it makes the same descriptor valid."""
    capacity, width, frames, rows = 56, 192, 4, 2
    flat = torch.zeros(3 * capacity * width + 64, device=CUDA)
    aligned = flat[: capacity * width * 3].view(3, capacity, width)
    # One element in: off 16-byte alignment, a different specialization.
    shifted = flat[1 : 1 + 3 * capacity * width].view(3, capacity, width)
    assert aligned.data_ptr() % 16 == 0 and shifted.data_ptr() % 16 != 0
    scratch = torch.zeros(rows, frames, width, device=CUDA)
    ids = torch.zeros(rows, dtype=torch.int64, device=CUDA)
    zeros = torch.zeros(rows, dtype=torch.int32, device=CUDA)
    warmup_masked_slot_scatter(aligned, frames)
    validate_masked_slot_scatter(aligned, scratch, ids, zeros, zeros, zeros)
    with pytest.raises(ValueError, match="not warmed"):
        validate_masked_slot_scatter(shifted, scratch, ids, zeros, zeros, zeros)
    warmup_masked_slot_scatter(shifted, frames)
    validate_masked_slot_scatter(shifted, scratch, ids, zeros, zeros, zeros)
