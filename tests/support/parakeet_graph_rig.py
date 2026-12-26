# SPDX-License-Identifier: Apache-2.0
"""A rig for the graphed Parakeet Unified step on the CPU: a small model, a
pool of pages, the step's rows, and the batched call's reference.

``Rig`` runs a step through ``graphs.ParakeetGraphs.run_step`` over one pool
(with the stand-in graph driver, whose replay calls the function a cell
records), and :func:`reference_step` runs the same rows through the batched
call as step 3a ran them (``batched.stage`` per group, one commit after every
group, the output rules) over another pool; a test compares the pools and the
outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
    ROW_STATUS_BURST_OVERFLOW,
    ROW_STATUS_ENVELOPE,
    ROW_STATUS_PLANNED_REJECTION,
    ROW_STATUS_ROLE_MISMATCH,
)
from vllm_nemotron_asr_streaming.nemotron_asr.label_values import (
    CONFIDENCE_COLUMN,
    FRAME_COLUMN,
    TOKEN_VALUE_NAMES,
)
from vllm_nemotron_asr_streaming.parakeet_unified import batched, graphs
from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
    CARRIER_WIDTH,
    ENVELOPE_HEADER_VALUES,
    GEOMETRY_TABLE,
    OUTPUT_BOUND,
)

#: The carrier token of the tiny model's vocabulary (blank 1024, then park,
#: audio chunk).
CARRIER_ID = 1024 + 2
HEADER = ENVELOPE_HEADER_VALUES


@dataclass
class Row:
    """One step row: its slot, geometry index, audio and header flags."""

    req: str
    slot: int
    geometry: int
    samples: torch.Tensor
    final: bool = False
    #: The header's valid-sample count, when not the audio's length.
    valid: int | None = None
    planning_failed: bool = False
    opt: bool = False
    #: The scheduled token, when not the stream carrier.
    token: int | None = None
    #: Added to the carrier row's header after screening (a header that moved).
    header_shift: float = 0.0
    #: Set after the valid samples (a nonzero payload tail).
    tail: float = 0.0
    generation: int = 1
    header: tuple[float, ...] = field(init=False)

    def __post_init__(self) -> None:
        n = int(self.samples.numel()) if self.valid is None else self.valid
        self.header = (
            3.0,
            float(n),
            float(self.geometry),
            float(self.final),
            0.0,
            0.0,
            77.0,
        )


def carrier_rows(rows: list[Row], width: int = CARRIER_WIDTH) -> torch.Tensor:
    """Each row's carrier item: the header the device sees, then the audio."""
    out = torch.zeros(len(rows), width)
    for i, r in enumerate(rows):
        header = list(r.header)
        header[6] += r.header_shift
        out[i, :HEADER] = torch.tensor(header)
        n = int(r.samples.numel())
        out[i, HEADER : HEADER + n] = r.samples
        if r.tail:
            out[i, HEADER + (n if r.valid is None else r.valid)] = r.tail
    return out


def make_pools(cfg: Any, blocks: int) -> dict[str, torch.Tensor]:
    """``blocks`` initialized pages as typed ``(blocks, *shape)`` views."""
    layout = B.build_state_layout(cfg)
    pages = torch.zeros(blocks, layout.page_size_bytes, dtype=torch.uint8)
    for b in range(blocks):
        B.initialize_page(pages[b], layout)
    pools = {}
    for d in layout.descriptors:
        raw = pages[:, d.offset_bytes : d.offset_bytes + d.size_bytes]
        pools[d.name] = raw.view(d.dtype).view(blocks, *d.shape)
    return pools


def ring_slot(rows: int, index: int = 0) -> Any:
    return SimpleNamespace(
        index=index,
        labels=torch.zeros(rows + 1, OUTPUT_BOUND, dtype=torch.int64),
        values=torch.zeros(rows + 1, OUTPUT_BOUND, len(TOKEN_VALUE_NAMES)),
        num_sampled=torch.zeros(rows + 1, dtype=torch.int32),
        failed=torch.zeros(rows + 1, dtype=torch.bool),
        status=torch.zeros(rows + 1, dtype=torch.int32),
    )


def reference_step(
    core: Any, pools: dict[str, torch.Tensor], rows: list[Row]
) -> SimpleNamespace:
    """Step 3a's batched step over ``rows``: each geometry group staged by
    ``batched.stage`` (a group per geometry, in order of first appearance),
    one commit after every group, then the output rules."""
    geometries = tuple(B.Geometry(*g) for g in GEOMETRY_TABLE)
    carrier = carrier_rows(rows)
    row_ids = torch.tensor(
        [CARRIER_ID if r.token is None else r.token for r in rows], dtype=torch.long
    )
    n_rows = len(rows)
    bound = OUTPUT_BOUND
    groups: dict[int, list[int]] = {}
    for position, r in enumerate(rows):
        if not r.planning_failed:
            groups.setdefault(r.geometry, []).append(position)
    staged_groups = []
    for index, positions in groups.items():
        geometry = geometries[index]
        rows_dev = torch.tensor(positions, dtype=torch.long)
        screened = torch.tensor(
            [rows[p].header for p in positions], dtype=torch.float32
        )
        valid = screened[:, 1].long()
        final = screened[:, 3] != 0
        embeds = carrier.index_select(0, rows_dev)
        status = torch.zeros(len(positions), dtype=torch.int32)
        role = row_ids.index_select(0, rows_dev) != CARRIER_ID
        status |= role.to(torch.int32) * ROW_STATUS_ROLE_MISMATCH
        moved = (embeds[:, :HEADER] != screened).any(dim=1)
        j = torch.arange(embeds.shape[1] - HEADER)
        tail = (j.unsqueeze(0) >= valid.unsqueeze(1)) & (embeds[:, HEADER:] != 0)
        status |= (moved | tail.any(dim=1)).to(torch.int32) * ROW_STATUS_ENVELOPE
        samples = embeds[:, HEADER : HEADER + geometry.first_call_samples]
        slots = torch.tensor([rows[p].slot for p in positions], dtype=torch.long)
        staged = batched.stage(core, geometry, pools, slots, samples, valid, final)
        for bit, shared in graphs.STATUS_MAP:
            status |= ((staged.status & bit) != 0).to(torch.int32) * shared
        status |= (staged.num_labels > bound).to(
            torch.int32
        ) * ROW_STATUS_BURST_OVERFLOW
        staged.status = status
        staged_groups.append((rows_dev, staged))
    for _, staged in staged_groups:
        batched.commit(pools, staged)
    labels = torch.zeros(n_rows, bound, dtype=torch.int64)
    values = torch.zeros(n_rows, bound, len(TOKEN_VALUE_NAMES))
    counts = torch.zeros(n_rows, dtype=torch.int32)
    status = torch.full((n_rows,), ROW_STATUS_PLANNED_REJECTION, dtype=torch.int32)
    opted = torch.tensor([bool(not r.planning_failed and r.opt) for r in rows])
    for rows_dev, staged in staged_groups:
        k = min(int(staged.labels.shape[1]), bound)
        group_labels = torch.zeros(len(rows_dev), bound, dtype=torch.int64)
        group_labels[:, :k] = staged.labels[:, :k].to(torch.int64)
        group_values = torch.zeros(len(rows_dev), bound, len(TOKEN_VALUE_NAMES))
        group_values[:, :k, CONFIDENCE_COLUMN] = staged.confidence[:, :k]
        group_values[:, :k, FRAME_COLUMN] = staged.frames[:, :k].to(torch.float32)
        labels.index_copy_(0, rows_dev, group_labels)
        values.index_copy_(0, rows_dev, group_values)
        counts.index_copy_(0, rows_dev, staged.num_labels.to(torch.int32))
        status.index_copy_(0, rows_dev, staged.status)
    is_failed = status != 0
    overflowed = (status & ROW_STATUS_BURST_OVERFLOW) != 0
    counts = torch.where(is_failed & ~overflowed, torch.zeros_like(counts), counts)
    labels.masked_fill_(is_failed.unsqueeze(1), 0)
    values.masked_fill_(is_failed.view(-1, 1, 1), 0.0)
    values[:, :, CONFIDENCE_COLUMN] = torch.where(
        opted.unsqueeze(1),
        values[:, :, CONFIDENCE_COLUMN],
        torch.zeros_like(values[:, :, CONFIDENCE_COLUMN]),
    )
    return SimpleNamespace(
        labels=labels,
        values=values,
        num_sampled=counts,
        failed=is_failed,
        status=status,
        groups=groups,
    )


class Rig:
    """The graphed step over one pool and the reference over another."""

    def __init__(
        self,
        model: Any,
        *,
        rows: int = 4,
        sizes: tuple[int, ...] = (1, 2, 4),
        captured: tuple[int, ...] = (),
        arm: str | None = graphs.ARM_EAGER,
        blocks: int | None = None,
        backend: Any = None,
        hosts: int = 2,
    ) -> None:
        self.model = model
        self.rows = rows
        self.sizes = sizes
        self.captured = captured
        geometries = tuple(B.Geometry(*g) for g in GEOMETRY_TABLE)
        dims = graphs.dimensions(
            rows=rows,
            numerics=model.cfg,
            geometries=geometries,
            bound=OUTPUT_BOUND,
            carrier=CARRIER_WIDTH,
        )
        self.graphs = graphs.ParakeetGraphs(
            model,
            dims=dims,
            geometries=geometries,
            layer=None,
            vllm_config=None,
            carrier_token_id=CARRIER_ID,
            arm=arm,
            captured=captured,
            sizes=sizes if arm is not None else None,
            driver=graphs.StandInGraphDriver(),
            backend=backend,
        )
        self.graphs.allocate(torch.device("cpu"), hosts)
        blocks = blocks or rows + 2
        self.pools = make_pools(model.cfg, blocks)
        self.reference_pools = make_pools(model.cfg, blocks)
        self.ring = ring_slot(rows)
        self.steps = 0

    def install_cells(self) -> None:
        """Record every expected cell with the stand-in driver and mark the
        graphs serving-captured, as a serving capture leaves them."""
        g = self.graphs
        assert g.driver is not None
        layout = graphs._views_layout(self.pools)
        for n in reversed(self.sizes):
            for index in self.captured:
                key = (index, n)
                g._cells[key] = graphs.Cell(
                    key,
                    g.driver.capture(
                        g._group_fn(index, n, self.pools),
                        stream=None,
                        graph_pool=None,
                        vllm_config=None,
                    ),
                    layout,
                )
            key = ("commit", n)
            g._cells[key] = graphs.Cell(
                key,
                g.driver.capture(
                    g._commit_fn(n, self.pools),
                    stream=None,
                    graph_pool=None,
                    vllm_config=None,
                ),
                layout,
            )
        g._serving_layout = layout
        g._cells_capture = graphs.SERVING_CAPTURE

    def step(self, rows: list[Row]) -> SimpleNamespace:
        """Run ``rows`` through the graphed step, and through the reference,
        returning what the graphed step wrote to its ring slot (first
        ``len(rows)`` rows) and the reference outputs."""
        carrier = carrier_rows(rows)
        row_ids = torch.tensor(
            [CARRIER_ID if r.token is None else r.token for r in rows],
            dtype=torch.long,
        )
        self.ring = ring_slot(self.rows, index=self.steps % 2)
        self.steps += 1
        self.graphs.run_step(
            self.pools,
            self.ring,
            row_ids,
            carrier,
            slots=[0 if r.planning_failed else r.slot for r in rows],
            headers=[None if r.planning_failed else r.header for r in rows],
            opted=[bool(r.opt and not r.planning_failed) for r in rows],
            requests=[(r.req, r.generation) for r in rows],
        )
        n = len(rows)
        got = SimpleNamespace(
            labels=self.ring.labels[:n].clone(),
            values=self.ring.values[:n].clone(),
            num_sampled=self.ring.num_sampled[:n].clone(),
            failed=self.ring.failed[:n].clone(),
            status=self.ring.status[:n].clone(),
        )
        want = reference_step(self.model, self.reference_pools, rows)
        return SimpleNamespace(got=got, want=want)

    def assert_pages_equal(self, *, atol: float = 1e-6) -> None:
        """Every page of the graphed pool equals the reference pool's:
        integer state exactly, floating state within ``atol``."""
        for name, pool in self.pools.items():
            want = self.reference_pools[name]
            if pool.dtype.is_floating_point:
                torch.testing.assert_close(pool, want, rtol=0, atol=atol)
            else:
                assert torch.equal(pool, want), name

    def block_zero(self) -> dict[str, torch.Tensor]:
        return {name: pool[:1].clone() for name, pool in self.pools.items()}


def assert_outputs_equal(out: SimpleNamespace, *, atol: float = 1e-6) -> None:
    got, want = out.got, out.want
    assert torch.equal(got.status, want.status), (got.status, want.status)
    assert torch.equal(got.failed, want.failed)
    assert torch.equal(got.num_sampled, want.num_sampled)
    assert torch.equal(got.labels, want.labels)
    torch.testing.assert_close(got.values, want.values, rtol=0, atol=atol)
