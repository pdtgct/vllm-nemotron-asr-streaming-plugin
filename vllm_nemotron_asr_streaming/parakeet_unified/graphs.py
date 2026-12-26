# SPDX-License-Identifier: Apache-2.0
"""CUDA graphs for the Parakeet Unified batched call.

One serving step is a set of *groups*, each a set of rows at one geometry, and
a single *commit*. A group function (:func:`group_call`) takes a group's raw
carrier rows from fixed *cell inputs*, runs the device checks and the
batched call's ``stage`` over them, and stores every staged field in a fixed
*step workspace*, in the rows named by a destination table. The commit
function (:func:`commit_call`) then writes the workspace's live rows to their
pages through predicated scatters and fills the step's outputs. The eager
path (``--enforce-eager``), the fallback for a geometry that is not captured
and the capture all run these same two functions; a captured graph records
them over the cell inputs and the workspace.

A cell input row is *live* when it holds one of the step's rows. A *pad* row
fills a cell up to its capture size: it reads the first step row, and
everything it stores goes to its own dump row of the workspace, which is
zeroed, so a replay at a capture size larger than the group is equal to the
eager call over the live rows.

The host reaches the device through one arena per step, uploaded from a
pinned buffer on the compute stream; a group's rows reach its cell inputs
through device gathers by the arena's source table.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vllm_nemotron_asr_streaming import capture_sizes
from vllm_nemotron_asr_streaming.nemotron_asr import graph_memory, state_scatter
from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
    ROW_STATUS_BURST_OVERFLOW,
    ROW_STATUS_DECODE_INVARIANT,
    ROW_STATUS_ENVELOPE,
    ROW_STATUS_PLANNED_REJECTION,
    ROW_STATUS_ROLE_MISMATCH,
    ROW_STATUS_STREAM_FAILED,
)
from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
    ROW_STATUS_CHUNK_SAMPLES,
    ROW_STATUS_FINALIZED,
    ROW_STATUS_GEOMETRY,
)
from vllm_nemotron_asr_streaming.nemotron_asr.label_values import (
    CONFIDENCE_COLUMN,
    FRAME_COLUMN,
    TOKEN_VALUE_NAMES,
)
from vllm_nemotron_asr_streaming.nemotron_asr.transaction_graph import (
    _all_fit,
    _describe_layouts,
    _views_layout,
)
from vllm_nemotron_asr_streaming.parakeet_unified import batched
from vllm_nemotron_asr_streaming.parakeet_unified.buffered import FLAGS, Geometry
from vllm_nemotron_asr_streaming.parakeet_unified.compiled_encoder import (
    CompiledEncoder,
    GeometryCore,
    disable_tf32,
)
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
    ENVELOPE_HEADER_VALUES,
)

logger = logging.getLogger(__name__)

#: The execution arms: the compiled default and the eager one for diagnosis.
ARM_COMPILED = "compiled-graphed"
ARM_EAGER = "eager-graphed"
ARMS = (ARM_COMPILED, ARM_EAGER)

#: The hf-config keys of the graphed configuration.
ARM_KEY = "parakeet_execution_arm"
GEOMETRIES_KEY = "captured_geometries"
SIZES_KEY = capture_sizes.KEY

PROFILING_CAPTURE = "profiling capture"
SERVING_CAPTURE = "serving capture"

#: Header columns of a row's screened envelope (``serving_model``).
_VALID, _GEOMETRY, _FINAL = 1, 2, 3

#: Each batched-call status bit as the shared row-status vocabulary names it.
STATUS_MAP = (
    (batched.STATUS_STREAM_FAILED, ROW_STATUS_STREAM_FAILED),
    (batched.STATUS_ENDED, ROW_STATUS_FINALIZED),
    (batched.STATUS_GEOMETRY, ROW_STATUS_GEOMETRY),
    (batched.STATUS_LENGTH, ROW_STATUS_CHUNK_SAMPLES),
    (batched.STATUS_OVERFLOW, ROW_STATUS_DECODE_INVARIANT),
    (batched.STATUS_NONFINITE, ROW_STATUS_DECODE_INVARIANT),
)

#: Values the arena holds per step row: the effective slot, the seven header
#: values and the confidence opt-in.
ROW_VALUES = 1 + ENVELOPE_HEADER_VALUES + 1

#: The most dispatch records kept (one per real step).
DISPATCH_RECORDS = 4096

#: Block 0 of every pool is the null page: no function here stores to it.
NULL_BLOCK = 0


# --------------------------------------------------------------------------
# Sizes


@dataclass(frozen=True)
class Dimensions:
    """What sizes the arena, the cell inputs and the workspace."""

    #: ``P``: the most rows of a step (``max_num_seqs``).
    rows: int
    #: ``n_max``: the largest capture size, the cell inputs' row count.
    group_rows: int
    #: ``W_max``: the page's window width, in samples.
    window: int
    #: ``K_max``: the widest staged label count.
    labels: int
    #: The step output's label slots per row.
    bound: int
    #: The carrier row width: the header and the widest first call.
    carrier: int
    #: The admitted geometries, the arena's group tables.
    geometries: int
    #: The decoder state's layers and hidden width.
    layers: int
    hidden: int

    @property
    def samples(self) -> int:
        """``S_max``: the widest first-call sample count."""
        return self.carrier - ENVELOPE_HEADER_VALUES

    @property
    def workspace_rows(self) -> int:
        """The step rows, then one dump row for each pad row of a cell."""
        return self.rows + self.group_rows

    @property
    def arena_values(self) -> int:
        return ROW_VALUES * self.rows + 2 * self.geometries * self.group_rows

    def table_base(self, geometry_index: int) -> int:
        return ROW_VALUES * self.rows + 2 * geometry_index * self.group_rows


def dimensions(
    *,
    rows: int,
    numerics: Any,
    geometries: tuple[Geometry, ...],
    bound: int,
    carrier: int,
    group_rows: int | None = None,
) -> Dimensions:
    """The dimensions for ``rows`` step rows of a model with ``numerics``."""
    return Dimensions(
        rows=int(rows),
        group_rows=int(rows if group_rows is None else group_rows),
        window=max(g.window_samples for g in geometries),
        labels=max((g.chunk + g.right + 1) * numerics.max_symbols for g in geometries),
        bound=int(bound),
        carrier=int(carrier),
        geometries=len(geometries),
        layers=int(numerics.pred_layers),
        hidden=int(numerics.pred_hidden),
    )


class Buffers:
    """Every long-lived device tensor of the graphed path, allocated once.

    ``hosts`` pinned arena copies (``B + 1`` for ``B`` batches in flight) and
    one completion event each, so the host rewrites a copy only after the
    upload that read it has finished."""

    def __init__(
        self,
        dims: Dimensions,
        device: torch.device,
        *,
        stamps: tuple[tuple[int, int, int], ...],
        hosts: int,
    ) -> None:
        self.dims = dims
        self.device = device
        d, n, rows = dims, dims.group_rows, dims.workspace_rows
        f32, i64, i32 = torch.float32, torch.int64, torch.int32

        def zeros(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        # The step arena and its pinned host copies.
        self.arena = zeros(d.arena_values, dtype=torch.float64)
        pin = device.type == "cuda"
        self.hosts = [
            torch.zeros(d.arena_values, dtype=torch.float64, pin_memory=pin)
            for _ in range(hosts)
        ]
        self.events: list[Any] = [None] * hosts
        self._next = 0
        # The cell inputs, shared by every cell: cells run one at a time on
        # one stream.
        self.in_slot = zeros(n, dtype=i64)
        self.in_header = zeros(n, ENVELOPE_HEADER_VALUES, dtype=f32)
        self.in_ids = zeros(n, dtype=i64)
        self.in_carrier = zeros(n, d.carrier, dtype=f32)
        self.in_live = zeros(n, dtype=torch.bool)
        self.in_dst = torch.arange(d.rows, d.rows + n, dtype=i64, device=device)
        # The step workspace.
        self.live = zeros(rows, dtype=torch.bool)
        self.slot = zeros(rows, dtype=i64)
        self.window = zeros(rows, d.window, dtype=f32)
        self.counters = zeros(rows, 4, dtype=i64)
        self.stamp = zeros(rows, 3, dtype=i64)
        self.h = zeros(rows, d.layers, d.hidden, dtype=f32)
        self.c = zeros(rows, d.layers, d.hidden, dtype=f32)
        self.last_label = zeros(rows, 1, dtype=i64)
        self.labels = zeros(rows, d.labels, dtype=i32)
        self.num_labels = zeros(rows, dtype=i32)
        self.confidence = zeros(rows, d.labels, dtype=f32)
        self.frames = zeros(rows, d.labels, dtype=i32)
        self.status = zeros(rows, dtype=i32)
        # The step outputs, one row per step row.
        self.out_labels = zeros(d.rows, d.bound, dtype=i64)
        self.out_values = zeros(d.rows, d.bound, len(TOKEN_VALUE_NAMES), dtype=f32)
        self.out_counts = zeros(d.rows, dtype=i32)
        self.out_failed = zeros(d.rows, dtype=torch.bool)
        self.out_status = zeros(d.rows, dtype=i32)
        # Each geometry's stamp vector.
        self.stamps = torch.tensor(stamps, dtype=i64, device=device)

    # -- accounting

    def tensors(self) -> dict[str, torch.Tensor]:
        names = (
            "arena in_slot in_header in_ids in_carrier in_live in_dst live slot "
            "window counters stamp h c last_label labels num_labels confidence "
            "frames status out_labels out_values out_counts out_failed "
            "out_status stamps"
        )
        return {name: getattr(self, name) for name in names.split()}

    def device_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors().values())

    def pinned_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.hosts)

    # -- the arena

    def next_host(self) -> tuple[int, torch.Tensor]:
        """The next pinned copy, once the upload that last read it is done."""
        index = self._next % len(self.hosts)
        self._next += 1
        event = self.events[index]
        if event is not None and not event.query():
            event.synchronize()
        return index, self.hosts[index]

    def upload(self, index: int) -> None:
        """Upload pinned copy ``index`` on the current stream and record the
        event behind it."""
        self.arena.copy_(self.hosts[index], non_blocking=True)
        if self.device.type == "cuda":
            event = self.events[index]
            if event is None:
                event = torch.cuda.Event()
                self.events[index] = event
            event.record()

    def row_view(self, host: torch.Tensor) -> tuple[Any, Any, Any, Any]:
        """The arena's per-row fields in ``host``: slots, the ``(7, P)``
        header values, the confidence opt-ins."""
        p = self.dims.rows
        a = host.numpy()
        header = ENVELOPE_HEADER_VALUES
        return (
            a[:p],
            a[p : (1 + header) * p].reshape(header, p),
            a[(1 + header) * p : ROW_VALUES * p],
            a,
        )

    def table(self, host: torch.Tensor, geometry_index: int) -> Any:
        """A group's ``(2, n_max)`` source and destination tables in ``host``."""
        base = self.dims.table_base(geometry_index)
        n = self.dims.group_rows
        return host.numpy()[base : base + 2 * n].reshape(2, n)

    def device_tables(self, geometry_index: int) -> torch.Tensor:
        base = self.dims.table_base(geometry_index)
        n = self.dims.group_rows
        return self.arena[base : base + 2 * n].view(2, n)

    def device_rows(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The step rows' slots (long), screened headers ``(P, 7)`` (float32)
        and confidence opt-ins, from the uploaded arena."""
        p = self.dims.rows
        header = ENVELOPE_HEADER_VALUES
        slots = self.arena[:p].to(torch.int64)
        headers = self.arena[p : (1 + header) * p].view(header, p).t().to(torch.float32)
        return slots, headers, self.arena[(1 + header) * p : ROW_VALUES * p]

    def opt_in(self) -> torch.Tensor:
        p = self.dims.rows
        header = ENVELOPE_HEADER_VALUES
        return self.arena[(1 + header) * p : ROW_VALUES * p]

    # -- initial values

    def idle(self, carrier_token_id: int) -> None:
        """Every cell input and workspace row idle: no live row, slot 0, each
        pad destination its own dump row, so that a warm-up, a capture or a
        replay stores no page and changes no workspace row below ``P``."""
        d = self.dims
        self.in_slot.zero_()
        self.in_header.zero_()
        self.in_ids.fill_(int(carrier_token_id))
        self.in_carrier.zero_()
        self.in_live.zero_()
        self.in_dst.copy_(
            torch.arange(d.rows, d.rows + d.group_rows, device=self.device)
        )
        self.live.zero_()
        self.slot.zero_()

    def fill_outputs(self) -> None:
        """Every step row reports a planned rejection, until the commit
        writes it: a row the step does not stage commits nothing."""
        self.live[: self.dims.rows].zero_()
        self.slot[: self.dims.rows].zero_()
        self.out_labels.zero_()
        self.out_values.zero_()
        self.out_counts.zero_()
        self.out_failed.fill_(True)
        self.out_status.fill_(ROW_STATUS_PLANNED_REJECTION)


# --------------------------------------------------------------------------
# The two functions the graphs record


def _masked(value: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """``value`` with the rows where ``keep`` is false zeroed."""
    return value.masked_fill(~keep.view(-1, *([1] * (value.dim() - 1))), 0)


def _padded(value: torch.Tensor, width: int) -> torch.Tensor:
    return (
        F.pad(value, (0, width - value.shape[1])) if value.shape[1] < width else value
    )


@torch.no_grad()
def group_call(
    core: Any,
    geometry: Geometry,
    geometry_index: int,
    pools: Mapping[str, torch.Tensor],
    buf: Buffers,
    n: int,
    *,
    carrier_token_id: int,
) -> None:
    """One group's call at size ``n``: the device checks over the cell
    inputs' first ``n`` rows, ``batched.stage``, and every staged field
    stored in the workspace row each input row's destination names.

    Reads no host value and builds no tensor from host data. A pad row is not
    live: it is read, and its dump row receives zeros. Every field is stored
    at its full workspace width, zero past the geometry's width, so no column
    keeps an earlier step's value."""
    d = buf.dims
    slots = buf.in_slot[:n]
    header = buf.in_header[:n]
    ids = buf.in_ids[:n]
    carrier = buf.in_carrier[:n]
    live = buf.in_live[:n]
    dst = buf.in_dst[:n]

    valid = header[:, _VALID].long()
    final = header[:, _FINAL] != 0
    # Device checks: the stream carrier, the header as screened, and nothing
    # past the valid samples.
    status = torch.zeros(n, dtype=torch.int32, device=carrier.device)
    status |= (ids != carrier_token_id).to(torch.int32) * ROW_STATUS_ROLE_MISMATCH
    header_moved = (carrier[:, :ENVELOPE_HEADER_VALUES] != header).any(dim=1)
    j = torch.arange(carrier.shape[1] - ENVELOPE_HEADER_VALUES, device=carrier.device)
    tail = (j.unsqueeze(0) >= valid.unsqueeze(1)) & (
        carrier[:, ENVELOPE_HEADER_VALUES:] != 0
    )
    status |= (header_moved | tail.any(dim=1)).to(torch.int32) * ROW_STATUS_ENVELOPE
    samples = carrier[
        :,
        ENVELOPE_HEADER_VALUES : ENVELOPE_HEADER_VALUES + geometry.first_call_samples,
    ]
    staged = batched.stage(
        core,
        geometry,
        pools,
        slots,
        samples,
        valid,
        final,
        buf.stamps[geometry_index],
    )
    for bit, shared in STATUS_MAP:
        status |= ((staged.status & bit) != 0).to(torch.int32) * shared
    status |= (staged.num_labels > d.bound).to(torch.int32) * ROW_STATUS_BURST_OVERFLOW

    buf.live.index_copy_(0, dst, live)
    buf.slot.index_copy_(0, dst, _masked(slots, live))
    buf.window.index_copy_(0, dst, _masked(_padded(staged.window, d.window), live))
    buf.counters.index_copy_(0, dst, _masked(staged.counters, live))
    buf.stamp.index_copy_(0, dst, _masked(staged.stamp.expand(n, 3), live))
    buf.h.index_copy_(0, dst, _masked(staged.h.transpose(0, 1), live))
    buf.c.index_copy_(0, dst, _masked(staged.c.transpose(0, 1), live))
    buf.last_label.index_copy_(0, dst, _masked(staged.last_label.view(-1, 1), live))
    buf.labels.index_copy_(0, dst, _masked(_padded(staged.labels, d.labels), live))
    buf.num_labels.index_copy_(0, dst, _masked(staged.num_labels.to(torch.int32), live))
    buf.confidence.index_copy_(
        0, dst, _masked(_padded(staged.confidence, d.labels), live)
    )
    buf.frames.index_copy_(0, dst, _masked(_padded(staged.frames, d.labels), live))
    buf.status.index_copy_(0, dst, _masked(status, live))


def commit_scatters(
    pools: Mapping[str, torch.Tensor], buf: Buffers, n: int
) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """The six page scatters of a commit over the workspace's first ``n``
    rows, each ``(pool name, scratch, row status)``. A row stores state only
    when it is live and clean; a live row that failed on the device stores
    its counters with ``FLAG_FAILED`` set and nothing else; a row that is not
    live stores nothing. Scratch rows are page-major and contiguous."""
    live = buf.live[:n]
    slots = buf.slot[:n]
    clean = live & (buf.status[:n] == 0)
    failed = pools["counters"][slots]
    failed[:, FLAGS] |= batched.FLAG_FAILED
    counters = torch.where(clean.view(-1, 1), buf.counters[:n], failed)
    skip_state = (~clean).to(torch.int32)
    skip_counters = (~live).to(torch.int32)
    return [
        ("audio_window", buf.window[:n], skip_state),
        ("counters", counters, skip_counters),
        ("geometry", buf.stamp[:n], skip_state),
        ("pred_h", buf.h[:n], skip_state),
        ("pred_c", buf.c[:n], skip_state),
        ("last_label", buf.last_label[:n], skip_state),
    ]


@torch.no_grad()
def commit_call(pools: Mapping[str, torch.Tensor], buf: Buffers, n: int) -> None:
    """The step's commit over the workspace's first ``n`` rows: the six
    predicated page scatters, then the rows' outputs.

    Every descriptor is validated before the first store. A row that is not
    live keeps its output as the step's fill left it. A failed row reports no
    label, except that an overflowed row keeps its count, above the bound, so
    core sees the overflow; confidence is reported only where the row opted
    in."""
    slots = buf.slot[:n]
    plan = commit_scatters(pools, buf, n)
    for name, scratch, skip in plan:
        state_scatter.validate_masked_page_scatter(pools[name], scratch, slots, skip)
    for name, scratch, skip in plan:
        state_scatter.execute_masked_page_scatter_(pools[name], scratch, slots, skip)

    bound = buf.out_labels.shape[1]
    k = min(buf.labels.shape[1], bound)
    live = buf.live[:n]
    status = buf.status[:n]
    labels = torch.zeros(n, bound, dtype=torch.int64, device=status.device)
    labels[:, :k] = buf.labels[:n, :k].to(torch.int64)
    values = torch.zeros(
        n, bound, len(TOKEN_VALUE_NAMES), dtype=torch.float32, device=status.device
    )
    values[:, :k, CONFIDENCE_COLUMN] = buf.confidence[:n, :k]
    values[:, :k, FRAME_COLUMN] = buf.frames[:n, :k].to(torch.float32)
    counts = buf.num_labels[:n]
    is_failed = status != 0
    overflowed = (status & ROW_STATUS_BURST_OVERFLOW) != 0
    counts = torch.where(is_failed & ~overflowed, torch.zeros_like(counts), counts)
    labels.masked_fill_(is_failed.unsqueeze(1), 0)
    values.masked_fill_(is_failed.view(-1, 1, 1), 0.0)
    opted = buf.opt_in()[:n] != 0
    values[:, :, CONFIDENCE_COLUMN] = torch.where(
        opted.unsqueeze(1),
        values[:, :, CONFIDENCE_COLUMN],
        torch.zeros_like(values[:, :, CONFIDENCE_COLUMN]),
    )
    keep = live.unsqueeze(1)
    buf.out_labels[:n].copy_(torch.where(keep, labels, buf.out_labels[:n]))
    buf.out_values[:n].copy_(
        torch.where(live.view(-1, 1, 1), values, buf.out_values[:n])
    )
    buf.out_counts[:n].copy_(torch.where(live, counts, buf.out_counts[:n]))
    buf.out_failed[:n].copy_(torch.where(live, is_failed, buf.out_failed[:n]))
    buf.out_status[:n].copy_(torch.where(live, status, buf.out_status[:n]))


def warm_scatters(pools: Mapping[str, torch.Tensor]) -> None:
    """Compile every pool layout's scatter specialization before any commit
    runs or is recorded (a no-op off CUDA). Each launch names a rejected row
    that stores nothing; the device is synchronized so that a failure shows
    here."""
    cuda = [pool for pool in pools.values() if pool.device.type == "cuda"]
    for pool in cuda:
        state_scatter.launch_rejected_row_scatter(pool, page=NULL_BLOCK)
    if cuda:
        torch.cuda.synchronize(cuda[0].device)


# --------------------------------------------------------------------------
# Graph drivers


class CudaGraphDriver:
    """Records and replays CUDA graphs in core's graph pool."""

    def capture(
        self, fn: Callable[[], None], *, stream: Any, graph_pool: Any, vllm_config: Any
    ) -> Any:
        import vllm.compilation.cudagraph_pool as cudagraph_pool

        graph = torch.cuda.CUDAGraph()
        with (
            cudagraph_pool.capture_pool(graph_pool, vllm_config) as pool,
            torch.cuda.graph(graph, pool=pool, stream=stream),
        ):
            fn()
        return graph

    def replay(self, graph: Any) -> None:
        graph.replay()

    def release(self, graph: Any) -> None:
        del graph


class StandInGraph:
    def __init__(self, fn: Callable[[], None]) -> None:
        self.fn: Callable[[], None] | None = fn


class StandInGraphDriver:
    """Where nothing is captured (CPU development): a graph is the function it
    would record, and a replay calls it, so every path that reaches a cell
    runs the recorded function over the same fixed buffers."""

    def capture(
        self, fn: Callable[[], None], *, stream: Any, graph_pool: Any, vllm_config: Any
    ) -> StandInGraph:
        del stream, graph_pool, vllm_config
        return StandInGraph(fn)

    def replay(self, graph: StandInGraph) -> None:
        assert graph.fn is not None, "a released graph was replayed"
        graph.fn()

    def release(self, graph: StandInGraph) -> None:
        graph.fn = None


@dataclass
class Cell:
    """One captured graph: its key, the graph and the pool layout it was
    recorded against, as plain values."""

    key: tuple[Any, ...]
    graph: Any
    layout: Mapping[str, Any]


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


class GraphError(RuntimeError):
    """A graphed-path failure the engine cannot continue past."""


class _Refusal(RuntimeError):
    """A capture refusal whose message is complete as raised."""


# --------------------------------------------------------------------------
# The binding


class ParakeetGraphs:
    """The graphed step: buffers, group and commit cells, and the capture.

    ``arm`` is ``None`` for ``--enforce-eager``, where every group and commit
    runs the same functions eagerly at their real size; otherwise it is one
    of :data:`ARMS`. ``captured`` are the table indices of the geometries
    whose cells are captured; a group at another geometry runs eagerly.
    """

    def __init__(
        self,
        core: Any,
        *,
        dims: Dimensions,
        geometries: tuple[Geometry, ...],
        layer: Any,
        vllm_config: Any,
        carrier_token_id: int,
        arm: str | None,
        captured: tuple[int, ...] = (),
        sizes: tuple[int, ...] | None = None,
        driver: Any = None,
        backend: Any = None,
    ) -> None:
        if arm is not None and arm not in ARMS:
            raise ValueError(f"unknown execution arm {arm!r}")
        self.core = core
        self.dims = dims
        self.geometries = geometries
        self.layer = layer
        self.vllm_config = vllm_config
        self.carrier_token_id = int(carrier_token_id)
        self.arm = arm
        self.captured = tuple(captured) if arm is not None else ()
        self.sizes = tuple(sizes or ()) if arm is not None else ()
        if arm is not None:
            if not self.sizes or self.sizes[-1] != dims.group_rows:
                raise ValueError(
                    f"the capture sizes {self.sizes} must end at the group "
                    f"row count {dims.group_rows}"
                )
            if not self.captured:
                raise ValueError("a graphed arm captures at least one geometry")
        self.driver = driver
        self._backend = backend
        self.buf: Buffers | None = None
        #: The model for each geometry: the base model, or with the compiled
        #: arm, the base with that geometry's compiled encoder.
        self._cores: dict[int, Any] = {}
        self._encoders: dict[int, CompiledEncoder] = {}
        self._cells: dict[tuple[Any, ...], Cell] = {}
        self._cells_capture: str | None = None
        self._serving_attempted = False
        self._profiling_figures: dict[str, Any] | None = None
        self._margin: Any = None
        #: What the serving capture retained, once it passed (bytes).
        self._serving_total: int | None = None
        self._serving_layout: dict[str, Any] | None = None
        #: ``(geometry index or "commit", size)`` to replay count.
        self.replays: dict[tuple[Any, int], int] = {}
        self.counters = {"uncaptured-geometry": 0, "eager-steps": 0, "steps": 0}
        self.dispatch: deque[dict[str, Any]] = deque(maxlen=DISPATCH_RECORDS)
        self._failed = False
        #: What a capture call is doing, for its failure message.
        self._phase: str | None = None

    # ------------------------------------------------------------ memory

    @property
    def graphed(self) -> bool:
        return self.arm is not None

    def allocate(self, device: torch.device, hosts: int) -> None:
        """Allocate the buffers, once. The compiled arm compiles its frames
        here, inside core's memory profile, and TF32 is off in a graphed arm."""
        if self.buf is not None:
            return
        stamps = tuple(g.as_context() for g in self.geometries)
        self.buf = Buffers(self.dims, device, stamps=stamps, hosts=hosts)
        self.buf.idle(self.carrier_token_id)
        self.buf.fill_outputs()
        if self.driver is None:
            self.driver = (
                CudaGraphDriver() if device.type == "cuda" else StandInGraphDriver()
            )
        for index in range(len(self.geometries)):
            self._cores[index] = self.core
        # Every arm, ``--enforce-eager`` included, runs the numerics the
        # default does: full fp32, whatever the environment says.
        disable_tf32()
        if self.arm == ARM_COMPILED:
            self.compile_encoders(device)

    def sizes_report(self) -> dict[str, int]:
        """The sizes the configuration implies, in elements and bytes."""
        assert self.buf is not None
        d = self.dims
        return {
            "rows": d.rows,
            "group_rows": d.group_rows,
            "window": d.window,
            "labels": d.labels,
            "carrier": d.carrier,
            "samples": d.samples,
            "workspace_rows": d.workspace_rows,
            "arena_values": d.arena_values,
            "pinned_buffers": len(self.buf.hosts),
            "pinned_bytes": self.buf.pinned_bytes(),
            "device_bytes": self.buf.device_bytes(),
        }

    def compile_encoders(self, device: torch.device) -> None:
        """Compile the encoder of every captured geometry, singleton and
        row-dynamic frames, and check each compiled what it should.

        Every frame of every geometry compiles the same wrapper code, and
        Dynamo caps the compilations of one code object at
        ``recompile_limit``; the cap is raised to the number of frames this
        configuration needs while they compile, so that a configuration with
        many captured geometries is not refused by a default sized for
        incidental recompilation."""
        import torch._dynamo.config as dynamo_config

        frames = 2 * len(self.captured) + 2
        # Raised for good, not only while compiling: a later recompilation of
        # a frame must reach the sealed encoder's backend, which refuses it
        # by name, not stop at Dynamo's cap with a message about the cap.
        dynamo_config.recompile_limit = max(dynamo_config.recompile_limit, frames)
        dynamo_config.accumulated_recompile_limit = max(
            dynamo_config.accumulated_recompile_limit, 2 * frames
        )
        self._compile_encoders(device)

    def _compile_encoders(self, device: torch.device) -> None:
        for index in self.captured:
            geometry = self.geometries[index]
            encoder = CompiledEncoder(
                self.core.encoder,
                geometry.as_context(),
                self.dims.rows,
                backend=self._backend,
            )
            window = geometry.window_samples

            def features(rows: int, window: int = window) -> tuple[Any, Any]:
                wave = torch.zeros(rows, window, device=device)
                lengths = torch.full((rows,), window, device=device)
                feats, n_mel = self.core.featurizer(wave, lengths)
                return feats, n_mel

            encoder.warm(features)
            encoder.verify()
            encoder.seal()
            self._encoders[index] = encoder
            self._cores[index] = GeometryCore(self.core, encoder)

    # -------------------------------------------------------------- steps

    def _fill_cell_inputs(
        self,
        index: int,
        n: int,
        slots: torch.Tensor,
        headers: torch.Tensor,
        row_ids: torch.Tensor,
        row_embeds: torch.Tensor,
    ) -> None:
        """The eager gathers of one group's cell inputs by the arena's source
        table (a pad row's source is step position 0)."""
        buf = self.buf
        assert buf is not None
        table = buf.device_tables(index)[:, :n]
        src, dst = table[0].to(torch.int64), table[1].to(torch.int64)
        buf.in_dst[:n].copy_(dst)
        buf.in_live[:n].copy_(dst < self.dims.rows)
        torch.index_select(slots, 0, src, out=buf.in_slot[:n])
        torch.index_select(headers, 0, src, out=buf.in_header[:n])
        torch.index_select(row_ids, 0, src, out=buf.in_ids[:n])
        torch.index_select(row_embeds, 0, src, out=buf.in_carrier[:n])

    def run_step(
        self,
        pools: Mapping[str, torch.Tensor],
        slot: Any,
        row_ids: torch.Tensor,
        row_embeds: torch.Tensor,
        *,
        slots: list[int],
        headers: list[tuple[float, ...] | None],
        opted: list[bool],
        requests: list[tuple[str, int]],
    ) -> None:
        """One real step. ``slots``, ``headers`` and ``opted`` hold each step
        row's effective slot, screened header and confidence opt-in, with slot
        0 and no header for a row that failed at planning; ``requests`` holds
        each row's request ID and admission generation."""
        buf = self.buf
        assert buf is not None
        d = self.dims
        rows = len(slots)
        if rows > d.rows:
            raise GraphError(f"a step of {rows} rows exceeds {d.rows}")
        groups: dict[int, list[int]] = {}
        for position, header in enumerate(headers):
            if header is not None:
                groups.setdefault(int(header[_GEOMETRY]), []).append(position)
        if self.graphed:
            self.check_fit(pools)
        sizes = {
            index: (
                capture_sizes.capture_size_for(len(positions), self.sizes)
                if self.graphed and index in self.captured
                else len(positions)
            )
            for index, positions in groups.items()
        }
        commit_size = (
            capture_sizes.capture_size_for(rows, self.sizes) if self.graphed else rows
        )
        # Pack the arena into the next pinned copy and upload it.
        which, host = buf.next_host()
        host_slots, host_header, host_opt, flat = buf.row_view(host)
        flat[:] = 0.0
        host_slots[:rows] = slots
        for position, header in enumerate(headers):
            if header is not None:
                host_header[:, position] = header
        host_opt[:rows] = [1.0 if o else 0.0 for o in opted]
        for index, positions in groups.items():
            n = sizes[index]
            table = buf.table(host, index)
            table[0, :n] = 0
            table[1, :n] = np.arange(d.rows, d.rows + n)
            table[0, : len(positions)] = positions
            table[1, : len(positions)] = positions
        buf.upload(which)
        buf.fill_outputs()
        arena_slots, arena_headers, _ = buf.device_rows()

        record: dict[str, Any] = {
            "step": self.counters["steps"],
            "ring_slot": getattr(slot, "index", None),
            "rows": rows,
            "groups": [],
        }
        for index, positions in groups.items():
            n = sizes[index]
            self._fill_cell_inputs(
                index, n, arena_slots, arena_headers, row_ids, row_embeds
            )
            cell = self._cells.get((index, n)) if self.graphed else None
            if cell is not None:
                self._replay(cell)
            else:
                if self.graphed:
                    if index in self.captured:
                        raise GraphError(
                            f"no captured cell for geometry {index} at size {n}"
                        )
                    self.counters["uncaptured-geometry"] += 1
                group_call(
                    self.core,
                    self.geometries[index],
                    index,
                    pools,
                    buf,
                    n,
                    carrier_token_id=self.carrier_token_id,
                )
            record["groups"].append(
                {
                    "geometry": index,
                    "rows": len(positions),
                    "size": n,
                    "replayed": cell is not None,
                    "requests": [requests[p] for p in positions],
                }
            )
        commit = self._cells.get(("commit", commit_size)) if self.graphed else None
        if commit is not None:
            self._replay(commit)
        else:
            if self.graphed:
                raise GraphError(f"no captured commit cell at size {commit_size}")
            self.counters["eager-steps"] += 1
            commit_call(pools, buf, commit_size)
        record["commit"] = commit_size
        record["commit_replayed"] = commit is not None
        self.counters["steps"] += 1
        self.dispatch.append(record)
        slot.labels[:rows].copy_(buf.out_labels[:rows])
        slot.values[:rows].copy_(buf.out_values[:rows])
        slot.num_sampled[:rows].copy_(buf.out_counts[:rows])
        slot.failed[:rows].copy_(buf.out_failed[:rows])
        slot.status[:rows].copy_(buf.out_status[:rows])

    def _replay(self, cell: Cell) -> None:
        assert self.driver is not None
        key = (cell.key[0], int(cell.key[1]))
        self.replays[key] = self.replays.get(key, 0) + 1
        self.driver.replay(cell.graph)

    def check_pools(self, views: Mapping[str, torch.Tensor]) -> None:
        """:meth:`check_fit` for a graphed arm; nothing under
        ``--enforce-eager``, which records no views."""
        if self.graphed:
            self.check_fit(views)

    def check_fit(self, views: Mapping[str, torch.Tensor]) -> None:
        """The step's pool views fit the captured ones: the same address, page
        shape, strides and dtype, and no more pages. Raises before any
        replay."""
        recorded = self._serving_layout
        if recorded is None:
            raise GraphError("the graphs are not captured on this worker")
        if not _all_fit(_views_layout(views), recorded):
            raise GraphError(
                "the state pool views of this step do not fit the views the "
                "graphs were captured against; core rebound them, and a "
                "replay would address the old memory"
            )

    # ------------------------------------------------------------ profile

    def profile_step(
        self, pools: Mapping[str, torch.Tensor], geometry_index: int
    ) -> None:
        """The widest call, ``P`` rows at ``geometry_index`` over scratch pools
        whose pages are pre-filled by the caller, through the group and commit
        functions and the workspace with eager kernels, each row a clean final
        call. Rows sit at slots ``1..P``."""
        buf = self.buf
        assert buf is not None
        d = self.dims
        geometry = self.geometries[geometry_index]
        warm_scatters(pools)
        n = d.rows
        device = buf.device
        buf.fill_outputs()
        header = torch.zeros(n, ENVELOPE_HEADER_VALUES)
        header[:, _VALID] = geometry.chunk_samples
        header[:, _GEOMETRY] = geometry_index
        header[:, _FINAL] = 1
        buf.in_header[:n].copy_(header)
        buf.in_slot[:n].copy_(torch.arange(1, n + 1))
        buf.in_ids[:n].fill_(self.carrier_token_id)
        buf.in_carrier.zero_()
        buf.in_carrier[:n, :ENVELOPE_HEADER_VALUES].copy_(header)
        buf.in_live[:n] = True
        buf.in_dst[:n].copy_(torch.arange(n))
        buf.opt_in().zero_()
        group_call(
            self.core,
            geometry,
            geometry_index,
            pools,
            buf,
            n,
            carrier_token_id=self.carrier_token_id,
        )
        commit_call(pools, buf, n)
        buf.idle(self.carrier_token_id)
        buf.fill_outputs()
        del device

    # ------------------------------------------------------------ capture

    def _check_capture_order(self, profile_only: bool) -> None:
        """Refuse a capture call that core's lifecycle does not make, at the
        call's entry, before capturing."""
        if not profile_only and self._serving_attempted:
            raise RuntimeError(
                "a serving capture after a serving capture was attempted in this "
                "worker, whether or not that attempt succeeded: recapture over "
                "live state pools is not supported; recover with an engine "
                "restart"
            )
        if profile_only and self._serving_attempted:
            raise RuntimeError(
                "a profiling capture after a serving capture was attempted in "
                "this worker is a lifecycle defect (core captures for its "
                "graph-memory estimate before it serves); recover with an "
                "engine restart"
            )
        if self._cells_capture == PROFILING_CAPTURE:
            raise RuntimeError(
                f"a {'profiling' if profile_only else 'serving'} capture while "
                "the profiling capture's graphs exist is a lifecycle defect: "
                "core releases them (clear_cudagraphs) before it captures again"
            )

    def capture(
        self,
        device: torch.device,
        *,
        graph_pool: Any,
        stream: Any,
        profile_only: bool,
        state_group_layouts: Any = None,
        output_ring: Any = None,
    ) -> None:
        """Core's ``capture_cudagraphs``: capture every group cell and commit
        cell into ``graph_pool`` on ``stream``, largest size first. A refused
        call captures nothing; a failure after the entry checks discards every
        cell, synchronizes ``stream`` and raises."""
        del output_ring
        if not self.graphed:
            raise RuntimeError(
                "core's capture hook was called, but this worker serves --enforce-eager"
            )
        if self.buf is None or self._failed:
            raise RuntimeError(
                "execution memory is not prepared on this worker (core's "
                "profiling step prepares it before the capture hook)"
            )
        self._check_capture_order(profile_only)
        requirement = None
        if not profile_only:
            if self._profiling_figures is None:
                requirement = graph_memory.profiling_requirement(self.vllm_config)
                if requirement.required:
                    raise RuntimeError(
                        "the serving capture found no profiling capture in this "
                        "worker although one was required: "
                        f"{requirement.reason}. Core's graph-memory estimate "
                        "(capture_cudagraphs(profile_only=True)) did not run, so "
                        "the graphs would not be charged to the budget; restart "
                        "the engine with the estimate enabled, or set a fixed "
                        "--kv-cache-memory-bytes that leaves room for them"
                    )
            self._serving_attempted = True
        capture = PROFILING_CAPTURE if profile_only else SERVING_CAPTURE
        started = time.perf_counter()
        free_before = graph_memory.free_memory(device, stream)
        try:
            self._phase = "pool access"
            pools = self._pool_access(state_group_layouts)
            self._record_cells(
                device, pools, stream=stream, graph_pool=graph_pool, capture=capture
            )
            self._cells_capture = capture
            seconds = time.perf_counter() - started
            free_after = graph_memory.free_memory(device, stream)
            total = graph_memory.retained(free_before, free_after)
            self._phase = "charged margin" if profile_only else "memory comparison"
            if profile_only:
                margin = graph_memory.allocate_margin(
                    device, stream=stream, free_before=free_after
                )
                self._margin = margin
                self._profiling_figures = {
                    "cells_total": total,
                    "call_total": graph_memory.retained(free_before, margin.free_after),
                    "margin_bytes": margin.margin_bytes,
                    "margin_charge": margin.charge,
                }
            else:
                self._serving_layout = _views_layout(pools)
                self._serving_total = total
                self._end_serving(total, requirement)
            logger.info(
                "Parakeet Unified graphs: %s captured %d cells (%s) over %d "
                "captured geometries at %d capture sizes; retained %s, capture "
                "time %.3f s",
                capture,
                len(self._cells),
                self.arm,
                len(self.captured),
                len(self.sizes),
                graph_memory.format_bytes(total),
                seconds,
            )
        except Exception as error:
            message = self._failure_message(
                capture, error, time.perf_counter() - started
            )
            self.discard(stream, error)
            raise RuntimeError(message) from error
        finally:
            self._phase = None

    def _failure_message(
        self, capture: str, error: BaseException, seconds: float
    ) -> str:
        """The message of a failed capture call: the arm, the geometries, the
        phase and cell that failed, the cells captured before, and the
        remedies. The capture-memory refusals carry their own remedies."""
        if isinstance(error, _Refusal):
            return str(error)
        return (
            f"Parakeet Unified graph capture failed ({self.arm}, {capture}, "
            f"captured_geometries {list(self.captured)}, capture sizes "
            f"{list(self.sizes)}, max_num_seqs {self.dims.rows}): the "
            f"{self._phase or 'capture'} failed ({type(error).__name__}: "
            f"{error}) after {len(self._cells)} captured cells in "
            f"{seconds:.3f} s. Remedies: fewer captured_geometries or a smaller "
            "--max-num-seqs, which shrink the capture; or --enforce-eager"
        )

    def memory_report(self) -> dict[str, Any]:
        """The graph memory this worker measured, as plain values: whether the
        profiling capture ran, its total (cells plus the charged margin), the
        margin and what was charged of it, the serving capture's total and its
        excess over the profiling total."""
        figures = self._profiling_figures
        serving = self._serving_total
        return {
            "profiling_ran": figures is not None,
            "profiling_cells_total": None
            if figures is None
            else figures["cells_total"],
            "profiling_call_total": None if figures is None else figures["call_total"],
            "margin_bytes": None if figures is None else figures["margin_bytes"],
            "margin_charge": None if figures is None else figures["margin_charge"],
            "serving_total": serving,
            "serving_excess": (
                None
                if figures is None or serving is None
                else graph_memory.serving_excess(serving, figures["call_total"])
            ),
        }

    def _end_serving(self, serving_total: int | None, requirement: Any) -> None:
        """Compare the serving capture with the profiling capture core charged
        to the budget, or, when none ran and none was required, report what
        the serving capture retains."""
        figures = self._profiling_figures
        if figures is None:
            reason = requirement.reason if requirement is not None else "unknown"
            if requirement is not None and requirement.measured:
                logger.info(
                    "Parakeet Unified graphs: core sizes the KV cache from the "
                    "device memory left after the captures, which includes the "
                    "graphs (%s). The serving capture retains %s.",
                    reason,
                    graph_memory.format_bytes(serving_total),
                )
                return
            logger.warning(
                "Parakeet Unified graphs were not charged to the budget: no "
                "profiling capture ran, and none was required (%s). The serving "
                "capture retains %s; the budget must leave room for it.",
                reason,
                graph_memory.format_bytes(serving_total),
            )
            return
        profiling_total = figures["call_total"]
        excess = graph_memory.serving_excess(serving_total, profiling_total)
        if excess:
            raise _Refusal(
                "the serving capture retains more graph memory than the "
                "profiling capture core charged to the budget: serving total "
                f"{graph_memory.format_bytes(serving_total)}, profiling total "
                f"{graph_memory.format_bytes(profiling_total)} (including the "
                "charged margin's charge "
                f"{graph_memory.format_bytes(figures['margin_charge'])} of a "
                f"{graph_memory.format_bytes(figures['margin_bytes'])} margin), "
                f"excess {graph_memory.format_bytes(excess)}. Remedies: a "
                "fixed --kv-cache-memory-bytes that leaves room for the "
                "serving total; fewer captured_geometries or a smaller "
                "--max-num-seqs; or --enforce-eager"
            )

    def _pool_access(self, read: Any) -> dict[str, torch.Tensor]:
        """The state pools through the state-group layout core's
        ``ModelState.state_group_layouts`` returns during this call, after
        checking core's layout contract: exactly one layout, holding exactly
        the state layer, each component the layer's bound view of that name."""
        layer = self.layer
        layouts = tuple(read()) if read is not None else ()
        received = _describe_layouts(layouts)
        if len(layouts) != 1:
            raise RuntimeError(
                "core's state-group layout accessor "
                f"(ModelState.state_group_layouts) returned {len(layouts)} "
                f"layouts, not exactly one; received {received}"
            )
        layers = dict(layouts[0].layers)
        if list(layers) != [layer.prefix]:
            raise RuntimeError(
                f"the state-group layout holds the layers {list(layers)}, not "
                f"exactly the state layer {layer.prefix!r}; received {received}"
            )
        components = tuple(layers[layer.prefix])
        names = tuple(layer.layout.names)
        if len(components) != len(names):
            raise RuntimeError(
                f"the state-group layout holds {len(components)} components of "
                f"the state layer, which has {len(names)}; received {received}"
            )
        views = layer.component_pools
        pools: dict[str, torch.Tensor] = {}
        for position, (name, component) in enumerate(
            zip(names, components, strict=True)
        ):
            tensor, view = component.tensor, views[name]
            if tensor.data_ptr() != view.data_ptr() or tuple(tensor.shape) != tuple(
                view.shape
            ):
                raise RuntimeError(
                    f"component {position} of the state-group layout is not the "
                    f"state layer's bound view {name!r}; received {received}"
                )
            pools[name] = tensor
        self._check_page_shapes(pools)
        return pools

    def _check_page_shapes(self, pools: Mapping[str, torch.Tensor]) -> None:
        d = self.dims
        expected = {
            "audio_window": (d.window,),
            "pred_h": (d.layers, d.hidden),
            "pred_c": (d.layers, d.hidden),
            "last_label": (1,),
            "counters": (4,),
            "geometry": (3,),
        }
        for name, shape in expected.items():
            if name not in pools or tuple(pools[name].shape[1:]) != shape:
                raise RuntimeError(
                    f"state pool {name!r} has page shape "
                    f"{None if name not in pools else tuple(pools[name].shape[1:])}"
                    f", not {shape}"
                )

    def _group_fn(self, index: int, n: int, pools: Mapping[str, torch.Tensor]):
        core, geometry = self._cores[index], self.geometries[index]
        buf = self.buf
        assert buf is not None

        def run() -> None:
            group_call(
                core,
                geometry,
                index,
                pools,
                buf,
                n,
                carrier_token_id=self.carrier_token_id,
            )

        return run

    def _commit_fn(self, n: int, pools: Mapping[str, torch.Tensor]):
        buf = self.buf
        assert buf is not None

        def run() -> None:
            commit_call(pools, buf, n)

        return run

    def check_capture_safety(self, pools: Mapping[str, torch.Tensor]) -> None:
        """Run every function a cell records once, eagerly, with a host
        synchronization an error (CUDA only), at the smallest and largest
        capture size: a host-to-device copy, ``.item()``, ``nonzero`` or a
        host branch on a device value inside a recording would raise here."""
        buf = self.buf
        assert buf is not None
        device = buf.device
        if device.type != "cuda":
            return
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for n in sorted({self.sizes[0], self.sizes[-1]}):
                for index in self.captured:
                    self._group_fn(index, n, pools)()
                self._commit_fn(n, pools)()
        finally:
            torch.cuda.set_sync_debug_mode(previous)
            torch.cuda.synchronize(device)

    def _record_cells(
        self,
        device: torch.device,
        pools: Mapping[str, torch.Tensor],
        *,
        stream: Any,
        graph_pool: Any,
        capture: str,
    ) -> None:
        buf = self.buf
        assert buf is not None and self.driver is not None
        # Block 0 of every pool, in host memory, before the scatter warm-up.
        snapshot = {name: pool[:1].to("cpu", copy=True) for name, pool in pools.items()}
        warm_scatters(pools)
        buf.idle(self.carrier_token_id)
        buf.fill_outputs()
        layout = _views_layout(pools)
        context = torch.cuda.stream(stream) if device.type == "cuda" else _nothing()
        with context:
            self._phase = "synchronization check"
            self.check_capture_safety(pools)
            for n in reversed(self.sizes):
                for index in self.captured:
                    self._capture_cell(
                        (index, n),
                        self._group_fn(index, n, pools),
                        pools,
                        snapshot,
                        layout,
                        stream=stream,
                        graph_pool=graph_pool,
                    )
                self._capture_cell(
                    ("commit", n),
                    self._commit_fn(n, pools),
                    pools,
                    snapshot,
                    layout,
                    stream=stream,
                    graph_pool=graph_pool,
                )
        del capture

    def _capture_cell(
        self,
        key: tuple[Any, ...],
        fn: Callable[[], None],
        pools: Mapping[str, torch.Tensor],
        snapshot: Mapping[str, torch.Tensor],
        layout: Mapping[str, Any],
        *,
        stream: Any,
        graph_pool: Any,
    ) -> None:
        """Warm up, capture and replay one cell. The cell inputs are idle, so
        it stores no page: block 0 of every pool must be bit-identical to its
        snapshot after the warm-ups, the capture and the validation replay."""
        buf = self.buf
        assert buf is not None and self.driver is not None
        self._phase = f"warm-up of the cell {key}"
        for _ in range(3):
            fn()
        self._phase = f"capture of the cell {key}"
        graph = self.driver.capture(
            fn, stream=stream, graph_pool=graph_pool, vllm_config=self.vllm_config
        )
        cell = Cell(key, graph, layout)
        self._cells[key] = cell
        self._phase = f"validation replay of the cell {key}"
        self.driver.replay(graph)
        if buf.device.type == "cuda":
            torch.cuda.current_stream(buf.device).synchronize()
        for name, pool in pools.items():
            if not _same_bits(pool[:1].to("cpu"), snapshot[name]):
                raise RuntimeError(
                    f"block 0 (the null page) of state pool {name!r} changed "
                    f"after the cell {key}: a recorded function stored to it"
                )

    def discard(self, stream: Any, error: BaseException | None = None) -> None:
        """Release every cell and the margin and synchronize the capture
        stream; the finished frames ``error`` holds are cleared first, so it
        keeps no reference to the call's tensors or graphs."""
        graph_memory.release_error_frames(error)
        self._release_cells()
        margin, self._margin = self._margin, None
        if margin is not None:
            margin.release()
        self._cells_capture = None
        if stream is not None:
            try:
                stream.synchronize()
            except Exception:  # noqa: BLE001 - the original error is reported
                pass
        elif self.buf is not None and self.buf.device.type == "cuda":
            torch.cuda.synchronize(self.buf.device)

    def _release_cells(self) -> None:
        driver = self.driver
        for cell in self._cells.values():
            if driver is not None:
                driver.release(cell.graph)
        self._cells.clear()
        self._serving_layout = None

    def release_profiling(self) -> None:
        """Core's ``clear_cudagraphs``: release what the profiling capture
        created (its cells and margin), keeping its figures as host values.
        Tolerates nothing captured."""
        if self._cells_capture == PROFILING_CAPTURE:
            self._release_cells()
            self._cells_capture = None
        margin, self._margin = self._margin, None
        if margin is not None:
            margin.release()

    def expected_cells(self) -> set[tuple[Any, ...]]:
        cells: set[tuple[Any, ...]] = {("commit", n) for n in self.sizes}
        cells.update((index, n) for index in self.captured for n in self.sizes)
        return cells

    def verify_post_warmup(self, views: Mapping[str, torch.Tensor]) -> None:
        """Every expected cell holds its graph, and the pool views the layer
        has bound now fit the views every cell was recorded against."""
        if self._failed:
            raise RuntimeError(
                "execution memory preparation failed; a fresh worker is required"
            )
        if self._cells_capture != SERVING_CAPTURE:
            raise RuntimeError(
                "post_warmup before core's serving capture: the graphs are not captured"
            )
        missing = sorted(self.expected_cells() - set(self._cells), key=str)
        extra = sorted(set(self._cells) - self.expected_cells(), key=str)
        empty = [k for k, c in self._cells.items() if c.graph is None]
        if missing or extra or empty:
            raise RuntimeError(
                "the serving capture's cell inventory is not the expected one: "
                f"missing {missing}, unexpected {extra}, without a graph {empty}"
            )
        current = _views_layout(views)
        for key, cell in self._cells.items():
            if not _all_fit(current, cell.layout):
                raise RuntimeError(
                    f"the state pool views no longer fit those the cell {key} "
                    "was recorded against"
                )

    def shutdown(self) -> None:
        """Release every graph and buffer; tolerates a partial setup."""
        try:
            self._release_cells()
        finally:
            margin, self._margin = self._margin, None
            if margin is not None:
                margin.release()
            self._cells_capture = None
            self.buf = None
            self._cores.clear()
            self._encoders.clear()


class _nothing:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        return None


__all__ = [
    "ARMS",
    "ARM_COMPILED",
    "ARM_EAGER",
    "ARM_KEY",
    "GEOMETRIES_KEY",
    "SIZES_KEY",
    "Buffers",
    "Dimensions",
    "GraphError",
    "ParakeetGraphs",
    "StandInGraphDriver",
    "commit_call",
    "dimensions",
    "group_call",
    "warm_scatters",
]
