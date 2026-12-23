# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Predicated resident-page commits for cache-aware streaming state.

The transaction validates every descriptor before its first resident write.
This module then performs one fixed-shape operation per state tensor: clean
rows write their unique live page and failed rows issue no store at all.  In
particular, failed rows are never redirected to vLLM's null block: block zero
is never a live session page and nothing stores to it, so it keeps the zeros
of core's pool allocation and fresh rows gather their zero-initial state from
it (TXG-MASK-001, TXG-MASK-007).
"""

from __future__ import annotations

import math
import threading
from typing import Final

import torch

try:
    import triton
    import triton.language as tl
except Exception as exc:  # pragma: no cover - optional on CPU development
    triton = None
    tl = None
    _TRITON_LOAD_ERROR: Exception | None = exc
else:
    _TRITON_LOAD_ERROR = None

_MAX_BLOCK_SIZE: Final = 1024
# The kernel copies elements without arithmetic, so it is dtype-generic; float16
# carries the opt-in FP16 encoder state (experimental_encoder_state_dtype).
_CUDA_DTYPES: Final = frozenset((torch.float32, torch.float16, torch.int32, torch.int64))
#: Compute capabilities the CUDA masked scatter is qualified on — the
#: complete SM8x (Ampere/Ada) set plus Turing SM75, each validated by a
#: live serving round (SM75 qualified 2026-08-05 on a T4: warmup
#: compile/execute at pool allocation, a full streaming session, and a
#: four-way concurrent cell, all green). Admission is keyed off this
#: declared set, never a code default: a capability joins only with a
#: green qualification round on real hardware (Hopper SM90 is a pending
#: lane), so an unqualified device fails closed at warmup with a named
#: error instead of surfacing a raw kernel fault mid-stream.
_QUALIFIED_CAPABILITIES: Final = frozenset(((7, 5), (8, 0), (8, 6), (8, 7), (8, 9)))
_OP_NAME: Final = "nemotron_asr_masked_page_scatter_"
_OP_REGISTERED = False
_REGISTRATION_LOCK = threading.Lock()
_WARMUP_LOCK = threading.Lock()
_WARMED_SPECIALIZATIONS: set[
    tuple[int, int, int, torch.dtype, int, int, int, int, int, bool, bool]
] = set()
#: The pointer alignment Triton specializes a tensor argument on.
_POINTER_ALIGNMENT: Final = 16
_SLOT_OP_NAME: Final = "nemotron_asr_masked_slot_scatter_"
_SLOT_OP_REGISTERED = False
_WARMED_SLOT_SPECIALIZATIONS: set[tuple[object, ...]] = set()


if triton is not None and tl is not None:

    @triton.jit  # type: ignore[untyped-decorator]
    def _masked_page_scatter_kernel(  # type: ignore[no-untyped-def]
        pool,
        scratch,
        block_ids,
        row_status,
        page_numel: tl.constexpr,
        pool_stride_0: tl.constexpr,
        scratch_stride_0: tl.constexpr,
        block_size: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1).to(tl.int64)
        status = tl.load(row_status + row)
        if status != 0:
            return
        block = tl.load(block_ids + row).to(tl.int64)
        offsets = tile * block_size + tl.arange(0, block_size).to(tl.int64)
        mask = offsets < page_numel
        source = tl.load(
            scratch + row * scratch_stride_0 + offsets,
            mask=mask,
        )
        tl.store(
            pool + block * pool_stride_0 + offsets,
            source,
            mask=mask,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _masked_slot_scatter_kernel(  # type: ignore[no-untyped-def]
        pool,
        scratch,
        block_ids,
        head,
        count,
        row_status,
        width: tl.constexpr,
        capacity: tl.constexpr,
        pool_stride_0: tl.constexpr,
        pool_stride_1: tl.constexpr,
        scratch_stride_0: tl.constexpr,
        scratch_stride_1: tl.constexpr,
        block_size: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        frame = tl.program_id(1)
        tile = tl.program_id(2).to(tl.int64)
        status = tl.load(row_status + row)
        if status != 0:
            return
        if frame >= tl.load(count + row):
            return
        block = tl.load(block_ids + row).to(tl.int64)
        slot = ((tl.load(head + row) + frame) % capacity).to(tl.int64)
        offsets = tile * block_size + tl.arange(0, block_size).to(tl.int64)
        mask = offsets < width
        source = tl.load(
            scratch + row * scratch_stride_0 + frame.to(tl.int64) * scratch_stride_1
            + offsets,
            mask=mask,
        )
        tl.store(
            pool + block * pool_stride_0 + slot * pool_stride_1 + offsets,
            source,
            mask=mask,
        )


def _canonical_inner_layout(tensor: torch.Tensor) -> bool:
    """Whether every page is dense row-major despite block padding."""
    expected = 1
    for size, stride in zip(
        reversed(tensor.shape[1:]), reversed(tensor.stride()[1:]), strict=True
    ):
        if size > 1 and stride != expected:
            return False
        expected *= size
    return tensor.stride(0) >= expected


def _page_numel(tensor: torch.Tensor) -> int:
    return math.prod(tensor.shape[1:]) if tensor.dim() > 1 else 1


def _launch_config(page_numel: int) -> tuple[int, int]:
    """Choose a bounded power-of-two tile without over-warping tiny pages."""
    block_size = max(
        32,
        1 << (min(page_numel, _MAX_BLOCK_SIZE) - 1).bit_length(),
    )
    if block_size <= 256:
        return block_size, 1
    if block_size <= 512:
        return block_size, 4
    return block_size, 8


def _pointer_aligned(tensor: torch.Tensor) -> bool:
    return tensor.data_ptr() % _POINTER_ALIGNMENT == 0


# @spec TXG-CAP-013
def _cuda_specialization(
    pool: torch.Tensor,
    scratch: torch.Tensor,
) -> tuple[int, int, int, torch.dtype, int, int, int, int, int, bool, bool]:
    """Return every value that can select a distinct Triton binary,
    including whether each argument's pointer is 16-byte aligned: a view at
    an alignment that was not launched is never taken as warmed."""
    device_index = pool.get_device()
    major, minor = torch.cuda.get_device_capability(pool.device)
    page_numel = _page_numel(pool)
    block_size, num_warps = _launch_config(page_numel)
    return (
        device_index,
        major,
        minor,
        pool.dtype,
        page_numel,
        pool.stride(0),
        scratch.stride(0),
        block_size,
        num_warps,
        _pointer_aligned(pool),
        _pointer_aligned(scratch),
    )


def _require_cuda_specialization_warmed(
    pool: torch.Tensor,
    scratch: torch.Tensor,
) -> None:
    signature = _cuda_specialization(pool, scratch)
    # Warmup is a pre-admission phase. CPython set membership is atomic under
    # the GIL; taking the compile lock for every state descriptor on every
    # streaming step would add needless host serialization.
    if signature not in _WARMED_SPECIALIZATIONS:
        raise ValueError(
            "masked scatter specialization was not warmed before serving; "
            "warm every resident page layout after pool allocation"
        )


def _validate_masked_page_scatter(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    row_status: torch.Tensor,
    *,
    require_cuda_warmup: bool,
) -> None:
    """Validate descriptor metadata, optionally requiring startup warmup."""
    if pool.dim() < 1 or scratch.dim() < 1:
        raise ValueError("pool and scratch must have rank >= 1")
    if tuple(pool.shape[1:]) != tuple(scratch.shape[1:]):
        raise ValueError("scratch page shape differs from the pool page shape")
    if pool.dtype != scratch.dtype:
        raise ValueError("scratch dtype differs from the pool dtype")
    rows = int(scratch.shape[0])
    if block_ids.dim() != 1 or row_status.dim() != 1:
        raise ValueError("block_ids and row_status must be rank-one")
    if int(block_ids.shape[0]) != rows or int(row_status.shape[0]) != rows:
        raise ValueError("scatter descriptor row count disagreement")
    if block_ids.dtype != torch.int64:
        raise ValueError("block_ids must have int64 dtype")
    if row_status.dtype != torch.int32:
        raise ValueError("row_status must have int32 dtype")
    devices = {pool.device, scratch.device, block_ids.device, row_status.device}
    if len(devices) != 1:
        raise ValueError("all scatter tensors must be on the same device")
    if _page_numel(pool) <= 0:
        raise ValueError("resident pages must not be empty")
    if not _canonical_inner_layout(pool) or not _canonical_inner_layout(scratch):
        raise ValueError("pool and scratch require contiguous row-major page interiors")
    if not block_ids.is_contiguous() or not row_status.is_contiguous():
        raise ValueError("block_ids and row_status must be contiguous")
    if pool.requires_grad or scratch.requires_grad:
        raise ValueError("resident scatter is inference-only")
    if pool.untyped_storage().data_ptr() == scratch.untyped_storage().data_ptr():
        raise ValueError("pool and scratch must not alias storage")
    if pool.device.type == "cuda":
        if pool.dtype not in _CUDA_DTYPES:
            raise ValueError(f"CUDA masked scatter dtype {pool.dtype} is not qualified")
        capability = torch.cuda.get_device_capability(pool.device)
        if capability not in _QUALIFIED_CAPABILITIES:
            qualified = ", ".join(
                f"SM{major}{minor}" for major, minor in sorted(_QUALIFIED_CAPABILITIES)
            )
            raise ValueError(
                "CUDA masked scatter is not qualified on "
                f"SM{capability[0]}{capability[1]}; "
                f"qualified capabilities: {qualified}. A capability joins the declared "
                "set only with a green qualification round on real hardware."
            )
        if _TRITON_LOAD_ERROR is not None:
            raise ValueError(
                "CUDA masked scatter requires Triton"
            ) from _TRITON_LOAD_ERROR
        _ensure_cuda_op_registered()
        if require_cuda_warmup:
            _require_cuda_specialization_warmed(pool, scratch)
    elif pool.device.type != "cpu":
        raise ValueError(
            f"masked page scatter does not support device {pool.device.type!r}"
        )


# @spec PORT-STATE-007, PORT-STATE-008
def validate_masked_page_scatter(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    """Validate one scatter descriptor without reading tensor values.

    Index range, liveness, non-nullness, and uniqueness remain the CPU
    :class:`RowPlan` preflight's responsibility.  This validator checks only
    shape/layout/device metadata and is safe on the synchronization-free path.
    """
    _validate_masked_page_scatter(
        pool,
        scratch,
        block_ids,
        row_status,
        require_cuda_warmup=True,
    )


def _cuda_scatter(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    assert triton is not None and tl is not None
    rows = int(scratch.shape[0])
    page_numel = _page_numel(pool)
    if rows == 0:
        return
    block_size, num_warps = _launch_config(page_numel)
    _masked_page_scatter_kernel[(rows, triton.cdiv(page_numel, block_size))](
        pool,
        scratch,
        block_ids,
        row_status,
        page_numel=page_numel,
        pool_stride_0=pool.stride(0),
        scratch_stride_0=scratch.stride(0),
        block_size=block_size,
        num_warps=num_warps,
    )


# @spec PORT-PERF-001, PORT-STATE-008
def warmup_masked_page_scatter(
    pool: torch.Tensor,
    scratch: torch.Tensor,
) -> None:
    """Compile one CUDA specialization before any session is admitted.

    The warmup launches a one-row all-dirty descriptor and synchronizes,
    proving both compilation and execution while the kernel's leading status
    predicate guarantees that no resident address is loaded or stored. Call
    this once for every distinct resident pool/scratch layout after cache
    allocation. Runtime validation fails closed on a specialization that was
    not warmed, preventing lazy JIT compilation inside the commit window.
    """
    if pool.device.type != "cuda" or scratch.device.type != "cuda":
        raise ValueError("masked scatter warmup requires CUDA tensors")
    if int(scratch.shape[0]) < 1:
        raise ValueError("masked scatter warmup requires one scratch row")
    one_scratch = scratch[:1]
    block_ids = torch.zeros(1, dtype=torch.int64, device=pool.device)
    row_status = torch.ones(1, dtype=torch.int32, device=pool.device)
    _validate_masked_page_scatter(
        pool,
        one_scratch,
        block_ids,
        row_status,
        require_cuda_warmup=False,
    )
    signature = _cuda_specialization(pool, one_scratch)
    with _WARMUP_LOCK:
        if signature in _WARMED_SPECIALIZATIONS:
            return
        _cuda_scatter(pool, one_scratch, block_ids, row_status)
        torch.accelerator.synchronize(pool.device)
        _WARMED_SPECIALIZATIONS.add(signature)


# @spec TXG-CAP-006, TXG-CAP-013
def launch_rejected_row_scatter(pool: torch.Tensor, page: int = 1) -> None:
    """Launch one scatter row with a rejected status that names ``page`` of
    ``pool``, and record the argument as warmed.

    The kernel's status predicate returns before it reads the page ID or any
    resident address, so nothing is loaded or stored. Unlike
    :func:`warmup_masked_page_scatter` this launches on every call and does
    not synchronize: a caller that warms a set of fixed views (component
    pools and projected resident-pool views) launches each one at its own
    address, shape, strides, dtype and alignment.
    """
    scratch = torch.empty((1, *pool.shape[1:]), dtype=pool.dtype, device=pool.device)
    block_ids = torch.full((1,), int(page), dtype=torch.int64, device=pool.device)
    row_status = torch.ones(1, dtype=torch.int32, device=pool.device)
    _validate_masked_page_scatter(
        pool, scratch, block_ids, row_status, require_cuda_warmup=False
    )
    execute_masked_page_scatter_(pool, scratch, block_ids, row_status)
    if pool.device.type == "cuda":
        signature = _cuda_specialization(pool, scratch)
        with _WARMUP_LOCK:
            _WARMED_SPECIALIZATIONS.add(signature)


def _fake_scatter(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    del pool, scratch, block_ids, row_status


def _cuda_op_is_registered() -> bool:
    """Read process-global registration state without stale narrowing."""
    return _OP_REGISTERED


def _ensure_cuda_op_registered() -> None:
    global _OP_REGISTERED
    if _cuda_op_is_registered():
        return
    # Pool allocation/warmup can be parallel across workers.  Registration is
    # process-global, so protect the first definition independently from the
    # specialization compile lock.
    with _REGISTRATION_LOCK:
        if _cuda_op_is_registered():
            return
        if not hasattr(torch.ops.vllm, _OP_NAME):
            from vllm.utils.torch_utils import direct_register_custom_op

            direct_register_custom_op(
                op_name=_OP_NAME,
                op_func=_cuda_scatter,
                mutates_args=["pool"],
                fake_impl=_fake_scatter,
            )
        _OP_REGISTERED = True


def execute_masked_page_scatter_(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    """Execute an already-validated descriptor without allocation."""
    rows = int(scratch.shape[0])
    if rows == 0:
        return
    if pool.device.type == "cpu":
        for row in range(rows):
            if int(row_status[row]) == 0:
                pool[int(block_ids[row])].copy_(scratch[row])
        return
    torch.ops.vllm.nemotron_asr_masked_page_scatter_(
        pool, scratch, block_ids, row_status
    )


# @spec PORT-ADV-004, PORT-STATE-008
def masked_page_scatter_(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    """Validate and execute one clean-row-only resident scatter.

    Transactions with several descriptors validate all of them first, then
    call the private prevalidated executor in their no-fail commit window.
    """
    validate_masked_page_scatter(pool, scratch, block_ids, row_status)
    execute_masked_page_scatter_(pool, scratch, block_ids, row_status)


# ---- the masked slot scatter -------------------------------------------
#
# The projected attention window (``experimental_encoder_window_state``
# ``"projections"``) keeps each layer's keys and values in a ring of C slots
# per page, ``pool[block, slot, :]``. A step stores only its new valid
# frames: row ``r``'s frame ``j < count[r]`` goes to slot ``(head[r] + j) mod
# C`` of its block. A row with a nonzero status, and every frame at or past
# the row's count, issues no store and reads no block ID, exactly as the page
# scatter's status predicate does, so nothing ever stores to the null page.
# One row's stores go to distinct slots (``count <= F <= C``), and rows that
# store hold distinct live pages, so no two programs share a destination.


def _slot_launch_config(width: int) -> tuple[int, int]:
    return _launch_config(width)


# @spec TXG-CAP-013
def _cuda_slot_specialization(
    pool: torch.Tensor,
    scratch: torch.Tensor,
) -> tuple[object, ...]:
    """Every value that can select a distinct slot-scatter binary, as
    :func:`_cuda_specialization` for the page scatter."""
    major, minor = torch.cuda.get_device_capability(pool.device)
    width = int(pool.shape[2])
    block_size, num_warps = _slot_launch_config(width)
    return (
        pool.get_device(),
        major,
        minor,
        pool.dtype,
        width,
        int(pool.shape[1]),
        int(scratch.shape[1]),
        pool.stride(0),
        pool.stride(1),
        scratch.stride(0),
        scratch.stride(1),
        block_size,
        num_warps,
        _pointer_aligned(pool),
        _pointer_aligned(scratch),
    )


def _validate_masked_slot_scatter(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    head: torch.Tensor,
    count: torch.Tensor,
    row_status: torch.Tensor,
    *,
    require_cuda_warmup: bool,
) -> None:
    """Validate slot-scatter descriptor metadata without reading values."""
    if pool.dim() != 3 or scratch.dim() != 3:
        raise ValueError("slot scatter pool and scratch must be rank three")
    capacity, width = int(pool.shape[1]), int(pool.shape[2])
    frames = int(scratch.shape[1])
    if int(scratch.shape[2]) != width:
        raise ValueError("slot scatter scratch rows differ from the pool's rows")
    if capacity <= 0 or width <= 0:
        raise ValueError("resident slots must not be empty")
    if frames > capacity:
        raise ValueError(
            f"slot scatter stores {frames} frames per row into {capacity} slots"
        )
    if pool.dtype != scratch.dtype:
        raise ValueError("scratch dtype differs from the pool dtype")
    rows = int(scratch.shape[0])
    for name, tensor in (
        ("block_ids", block_ids),
        ("head", head),
        ("count", count),
        ("row_status", row_status),
    ):
        if tensor.dim() != 1:
            raise ValueError(f"{name} must be rank-one")
        if int(tensor.shape[0]) != rows:
            raise ValueError("slot scatter descriptor row count disagreement")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        expected = torch.int64 if name == "block_ids" else torch.int32
        if tensor.dtype != expected:
            raise ValueError(f"{name} must have {expected} dtype")
    devices = {
        pool.device,
        scratch.device,
        block_ids.device,
        head.device,
        count.device,
        row_status.device,
    }
    if len(devices) != 1:
        raise ValueError("all scatter tensors must be on the same device")
    if not _canonical_inner_layout(pool):
        raise ValueError("slot scatter pool requires a contiguous row-major page")
    if scratch.stride(2) != 1 and width > 1:
        raise ValueError("slot scatter scratch rows must be contiguous")
    if pool.requires_grad or scratch.requires_grad:
        raise ValueError("resident scatter is inference-only")
    if pool.untyped_storage().data_ptr() == scratch.untyped_storage().data_ptr():
        raise ValueError("pool and scratch must not alias storage")
    if pool.device.type == "cuda":
        if pool.dtype not in _CUDA_DTYPES:
            raise ValueError(f"CUDA masked scatter dtype {pool.dtype} is not qualified")
        capability = torch.cuda.get_device_capability(pool.device)
        if capability not in _QUALIFIED_CAPABILITIES:
            qualified = ", ".join(
                f"SM{major}{minor}" for major, minor in sorted(_QUALIFIED_CAPABILITIES)
            )
            raise ValueError(
                "CUDA masked scatter is not qualified on "
                f"SM{capability[0]}{capability[1]}; "
                f"qualified capabilities: {qualified}. A capability joins the declared "
                "set only with a green qualification round on real hardware."
            )
        if _TRITON_LOAD_ERROR is not None:
            raise ValueError(
                "CUDA masked scatter requires Triton"
            ) from _TRITON_LOAD_ERROR
        _ensure_cuda_slot_op_registered()
        if (
            require_cuda_warmup
            and _cuda_slot_specialization(pool, scratch)
            not in _WARMED_SLOT_SPECIALIZATIONS
        ):
            raise ValueError(
                "masked slot scatter specialization was not warmed before "
                "serving; warm every resident window layout after pool allocation"
            )
    elif pool.device.type != "cpu":
        raise ValueError(
            f"masked slot scatter does not support device {pool.device.type!r}"
        )


# @spec PORT-STATE-007, PORT-STATE-008
def validate_masked_slot_scatter(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    head: torch.Tensor,
    count: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    """Validate one slot-scatter descriptor without reading tensor values:
    ``pool`` ``[blocks, C, d]``, ``scratch`` ``[rows, F, d]`` with ``F <=
    C``, ``block_ids`` int64 and ``head``, ``count`` and ``row_status``
    int32, each rank one with ``rows`` entries, all on one device."""
    _validate_masked_slot_scatter(
        pool,
        scratch,
        block_ids,
        head,
        count,
        row_status,
        require_cuda_warmup=True,
    )


def _cuda_slot_scatter(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    head: torch.Tensor,
    count: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    assert triton is not None and tl is not None
    rows, frames, width = (int(size) for size in scratch.shape)
    if rows == 0 or frames == 0:
        return
    block_size, num_warps = _slot_launch_config(width)
    _masked_slot_scatter_kernel[(rows, frames, triton.cdiv(width, block_size))](
        pool,
        scratch,
        block_ids,
        head,
        count,
        row_status,
        width=width,
        capacity=int(pool.shape[1]),
        pool_stride_0=pool.stride(0),
        pool_stride_1=pool.stride(1),
        scratch_stride_0=scratch.stride(0),
        scratch_stride_1=scratch.stride(1),
        block_size=block_size,
        num_warps=num_warps,
    )


def _fake_slot_scatter(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    head: torch.Tensor,
    count: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    del pool, scratch, block_ids, head, count, row_status


def _ensure_cuda_slot_op_registered() -> None:
    global _SLOT_OP_REGISTERED
    if _SLOT_OP_REGISTERED:
        return
    with _REGISTRATION_LOCK:
        if _SLOT_OP_REGISTERED:
            return
        if not hasattr(torch.ops.vllm, _SLOT_OP_NAME):
            from vllm.utils.torch_utils import direct_register_custom_op

            direct_register_custom_op(
                op_name=_SLOT_OP_NAME,
                op_func=_cuda_slot_scatter,
                mutates_args=["pool"],
                fake_impl=_fake_slot_scatter,
            )
        _SLOT_OP_REGISTERED = True


def _slot_warmup_arguments(
    pool: torch.Tensor, frames: int
) -> tuple[torch.Tensor, ...]:
    """A one-row rejected descriptor naming block 0, the scratch contiguous
    as a transaction's is."""
    device = pool.device
    scratch = torch.empty(
        (1, int(frames), int(pool.shape[2])), dtype=pool.dtype, device=device
    )
    block_ids = torch.zeros(1, dtype=torch.int64, device=device)
    head = torch.zeros(1, dtype=torch.int32, device=device)
    count = torch.zeros(1, dtype=torch.int32, device=device)
    row_status = torch.ones(1, dtype=torch.int32, device=device)
    return scratch, block_ids, head, count, row_status


# @spec PORT-PERF-001, PORT-STATE-008
def warmup_masked_slot_scatter(pool: torch.Tensor, frames: int) -> None:
    """Compile one CUDA slot-scatter specialization for ``pool`` and a
    contiguous ``[rows, frames, d]`` scratch before any session is admitted:
    one rejected row, then a synchronize, as
    :func:`warmup_masked_page_scatter` does. The status predicate returns
    before any resident address is read."""
    if pool.device.type != "cuda":
        raise ValueError("masked scatter warmup requires CUDA tensors")
    arguments = _slot_warmup_arguments(pool, frames)
    _validate_masked_slot_scatter(pool, *arguments, require_cuda_warmup=False)
    signature = _cuda_slot_specialization(pool, arguments[0])
    with _WARMUP_LOCK:
        if signature in _WARMED_SLOT_SPECIALIZATIONS:
            return
        _cuda_slot_scatter(pool, *arguments)
        torch.accelerator.synchronize(pool.device)
        _WARMED_SLOT_SPECIALIZATIONS.add(signature)


# @spec TXG-CAP-006, TXG-CAP-013
def launch_rejected_row_slot_scatter(
    pool: torch.Tensor, frames: int, page: int = 1
) -> None:
    """The slot form of :func:`launch_rejected_row_scatter`: one rejected
    row naming ``page``, launched on every call without a synchronize, and
    the argument recorded as warmed."""
    scratch, _, head, count, row_status = _slot_warmup_arguments(pool, frames)
    block_ids = torch.full((1,), int(page), dtype=torch.int64, device=pool.device)
    _validate_masked_slot_scatter(
        pool, scratch, block_ids, head, count, row_status, require_cuda_warmup=False
    )
    execute_masked_slot_scatter_(pool, scratch, block_ids, head, count, row_status)
    if pool.device.type == "cuda":
        signature = _cuda_slot_specialization(pool, scratch)
        with _WARMUP_LOCK:
            _WARMED_SLOT_SPECIALIZATIONS.add(signature)


def execute_masked_slot_scatter_(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    head: torch.Tensor,
    count: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    """Execute an already-validated slot-scatter descriptor without
    allocation. The CPU path (development and tests) loops over clean rows."""
    rows, frames = int(scratch.shape[0]), int(scratch.shape[1])
    if rows == 0 or frames == 0:
        return
    if pool.device.type == "cpu":
        capacity = int(pool.shape[1])
        for row in range(rows):
            if int(row_status[row]) != 0:
                continue
            block, start = int(block_ids[row]), int(head[row])
            for frame in range(min(int(count[row]), frames)):
                pool[block, (start + frame) % capacity].copy_(scratch[row, frame])
        return
    torch.ops.vllm.nemotron_asr_masked_slot_scatter_(
        pool, scratch, block_ids, head, count, row_status
    )


# @spec PORT-ADV-004, PORT-STATE-008
def masked_slot_scatter_(
    pool: torch.Tensor,
    scratch: torch.Tensor,
    block_ids: torch.Tensor,
    head: torch.Tensor,
    count: torch.Tensor,
    row_status: torch.Tensor,
) -> None:
    """Validate and execute one clean-row-only slot scatter."""
    validate_masked_slot_scatter(pool, scratch, block_ids, head, count, row_status)
    execute_masked_slot_scatter_(pool, scratch, block_ids, head, count, row_status)
