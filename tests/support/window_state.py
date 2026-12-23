# SPDX-License-Identifier: Apache-2.0
"""The projected window's encoder-level harness (``experimental_encoder_window_state``).

One window form's pools, one page per session (block 0 the null page), with
the transaction's gather and predicated commit around one ``stream_step``,
and the long, regrouped schedules the encoder is compared over (O1). The
CPU tests and the CUDA tests share it: ``device`` selects where the pools,
the encoder and the inputs live, and a CUDA arm warms every scatter
specialization it uses before its first launch.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
    _gather_window_plane,
    _GatheredCaches,
    _initial_state_index,
    _window_ring_index,
)
from vllm_nemotron_asr_streaming.nemotron_asr.batch_invariance import (
    BatchInvariantExecution,
    bind_batch_invariant_mode,
)
from vllm_nemotron_asr_streaming.nemotron_asr.encoder import (
    FastConformerEncoder,
    stream_step,
)
from vllm_nemotron_asr_streaming.nemotron_asr.state_scatter import (
    masked_page_scatter_,
    masked_slot_scatter_,
    warmup_masked_page_scatter,
    warmup_masked_slot_scatter,
)

PROJECTIONS = "projections"
#: The projected window's storage layouts (``experimental_encoder_window_layout``).
LAYOUTS = ("ring", "shift")
CAPACITY = 56
SESSIONS = 9
#: The session that is active at every step, appends F valid frames each
#: time and never restarts.
ANCHOR = 0


@dataclass
class Arm:
    """One window form's pools and its step (see the module docstring);
    ``layout`` is the projected form's storage layout (``"ring"`` or
    ``"shift"``: logical-order planes advanced in place, no head)."""

    form: str
    sessions: int
    layers: int
    d: int
    capacity: int
    conv: int
    dtype: torch.dtype
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    pools: dict = field(default_factory=dict)
    layout: str = "ring"

    def __post_init__(self) -> None:
        blocks, L = self.sessions + 1, self.layers

        def zeros(*shape, dtype=self.dtype):
            return [
                torch.zeros(blocks, *shape, dtype=dtype, device=self.device)
                for _ in range(L)
            ]

        self.pools = {
            "time": zeros(self.d, self.conv - 1),
            "valid": zeros(1, dtype=torch.int32),
        }
        if self.form == "inputs":
            self.pools["channel"] = zeros(self.capacity, self.d)
        else:
            self.pools["key"] = zeros(self.capacity, self.d)
            self.pools["value"] = zeros(self.capacity, self.d)
            if self.layout == "ring":
                self.pools["head"] = zeros(1, dtype=torch.int32)

    def stale(self, page: int, seed: int) -> None:
        """Fill one page of every pool with garbage (a retired session)."""
        gen = torch.Generator().manual_seed(seed)
        for family in self.pools.values():
            for pool in family:
                if pool.is_floating_point():
                    noise = torch.randn(pool[page].shape, generator=gen)
                else:
                    noise = torch.randint(0, 50, pool[page].shape, generator=gen)
                pool[page] = noise.to(device=pool.device, dtype=pool.dtype)

    def _page(self, pool, plane, pages, status) -> None:
        if pool.device.type == "cuda":
            warmup_masked_page_scatter(pool, plane)
        masked_page_scatter_(pool, plane, pages, status)

    def _slots(self, pool, plane, pages, head, count, status) -> None:
        if pool.device.type == "cuda":
            warmup_masked_slot_scatter(pool, int(plane.shape[1]))
        masked_slot_scatter_(pool, plane, pages, head, count, status)

    def step(
        self, encoder, mel, pages, fresh, offsets, lengths, width, status=None, **kwargs
    ):
        p = self.pools
        g = _initial_state_index(pages, fresh, 0)
        rows = int(pages.shape[0])
        if status is None:
            status = torch.zeros(rows, dtype=torch.int32, device=self.device)
        tensors = dict(
            time=tuple(pool[g] for pool in p["time"]),
            valid=tuple(pool[g] for pool in p["valid"]),
            left_context=self.capacity,
        )
        if self.form == "inputs":
            caches = _GatheredCaches._from_tensors(
                channel=tuple(pool[g] for pool in p["channel"]), **tensors
            )
        elif self.layout == "shift":
            caches = _GatheredCaches._from_tensors(
                channel=(),
                key=tuple(pool[g] for pool in p["key"]),
                value=tuple(pool[g] for pool in p["value"]),
                **tensors,
            )
        else:
            head0 = p["head"][0][g].reshape(-1)
            slot, live = _window_ring_index(head0, p["valid"][0][g], self.capacity)
            frames = width - 2

            def scratch():
                return tuple(
                    torch.empty(
                        rows, frames, self.d, dtype=self.dtype, device=self.device
                    )
                    for _ in range(self.layers)
                )

            caches = _GatheredCaches._from_tensors(
                channel=(),
                key=tuple(_gather_window_plane(q, g, slot, live) for q in p["key"]),
                value=tuple(_gather_window_plane(q, g, slot, live) for q in p["value"]),
                new_key=scratch(),
                new_value=scratch(),
                count=(torch.zeros(rows, dtype=torch.int64, device=self.device),),
                **tensors,
            )
        with torch.inference_mode():
            out = stream_step(
                encoder,
                mel,
                caches,
                out_offsets=offsets,
                out_lengths=lengths,
                out_width=width,
                **kwargs,
            )
        storage = caches.graph_storage()
        for pool, plane in zip(p["time"], storage.time, strict=True):
            self._page(pool, plane, pages, status)
        for pool, plane in zip(p["valid"], storage.valid, strict=True):
            self._page(pool, plane, pages, status)
        if self.form == "inputs":
            for pool, plane in zip(p["channel"], storage.channel, strict=True):
                self._page(pool, plane, pages, status)
        elif self.layout == "shift":
            for name in ("key", "value"):
                for pool, plane in zip(p[name], getattr(storage, name), strict=True):
                    self._page(pool, plane, pages, status)
        else:
            stored = int(storage.new_key[0].shape[1])
            # As the transaction: the count is at most the stored frames.
            count32 = storage.count[0].to(torch.int32).clamp(min=0, max=stored)
            for pools, planes in (
                (p["key"], storage.new_key),
                (p["value"], storage.new_value),
            ):
                for pool, plane in zip(pools, planes, strict=True):
                    self._slots(pool, plane, pages, head0, count32, status)
            head_next = ((head0 + count32) % self.capacity).to(torch.int32)
            for pool in p["head"]:
                self._page(pool, head_next.reshape(-1, 1), pages, status)
        return out


def schedule(frames: int, capacity: int, sessions: int, seed: int):
    """Per step, the sessions that advance and how: valid count (F, a
    partial final, or a long zero run after saturation), pre-encode offset,
    and fresh admission (a session restarting on its reused page).

    Session :data:`ANCHOR` is always active with ``n_b = F`` at every step
    and is never restarted, so its ring takes more than ``3*C`` frames
    after its one admission. Every fourth step activates every session, so
    that a batch of eight rows occurs."""
    rng = random.Random(seed)
    steps = 3 * capacity // frames + 10
    silent = {1, 4}  # sessions with long zero runs once saturated
    filled = [0] * sessions
    admitted: set[int] = set()
    out = []
    for step in range(steps):
        if step % 4 == 0:
            active = list(range(sessions))
        else:
            active = sorted(
                {ANCHOR, *rng.sample(range(sessions), k=rng.randint(4, sessions))}
            )
        rows = []
        for session in active:
            # A session's first step is a fresh admission on its reused page,
            # and some sessions restart mid-run (never the anchor).
            fresh = session not in admitted or (
                session != ANCHOR
                and step in (steps // 3, 2 * steps // 3)
                and session % 3 == 0
            )
            admitted.add(session)
            if fresh:
                filled[session] = 0
            if session == ANCHOR:
                count = frames
            elif session in silent and filled[session] >= capacity and step % 9:
                count = 0
            elif frames > 1 and rng.random() < 0.2:
                count = rng.randint(0, frames - 1)  # a partial final
            else:
                count = frames
            filled[session] += count
            rows.append((session, count, rng.randint(0, 2), fresh))
        out.append(rows)
    return out


def groups(rows, sizes, rotate=0):
    """Partition one step's rows into batches of the cycling ``sizes``,
    starting ``rotate`` places into the cycle."""
    out, index, cycle = [], 0, rotate
    while index < len(rows):
        size = sizes[cycle % len(sizes)]
        out.append(rows[index : index + size])
        index += size
        cycle += 1
    return out


def run(arm, encoder, plan, sizes, frames, dtype, inputs, shift=0, **kwargs):
    """Every step of ``plan`` through ``arm`` in batches of ``sizes``, with
    fresh rows gathering from the null page; the cycle of ``sizes`` starts
    at a different place on each step (``step + shift``), so that the rows
    of one step, the always-active anchor among them, land in batches of
    every size. Returns each session's outputs per step, the batch sizes
    that ran and the sizes of the batches the anchor ran in."""
    width = frames + 2
    mel_width = 8 * (width + 2) - 7
    device = arm.device
    outputs, batches, anchor_batches = {}, [], []
    for step, rows in enumerate(plan):
        for group in groups(rows, sizes, rotate=step + shift):
            batches.append(len(group))
            sessions = [session for session, *_ in group]
            if ANCHOR in sessions:
                anchor_batches.append(len(group))
            mel = torch.stack(
                [inputs(session, step, mel_width) for session in sessions]
            ).to(device=device, dtype=dtype)
            out = arm.step(
                encoder,
                mel,
                torch.tensor(
                    [s + 1 for s in sessions], dtype=torch.int64, device=device
                ),
                torch.tensor([fresh for *_, fresh in group], device=device),
                torch.tensor([offset for _, _, offset, _ in group], device=device),
                torch.tensor([count for _, count, _, _ in group], device=device),
                width,
                **kwargs,
            )
            for row, session in enumerate(sessions):
                outputs[(step, session)] = out[row]
    return outputs, batches, anchor_batches


def make_encoder(fp16: bool, bi: bool, device=None):
    torch.manual_seed(0)
    encoder = FastConformerEncoder(
        feat_in=128,
        d_model=64,
        d_ff=128,
        n_layers=2,
        n_heads=4,
        subsampling_channels=16,
    ).eval()
    if fp16:
        encoder = encoder.half()
    if device is not None:
        encoder = encoder.to(device)
    if bi:
        bind_batch_invariant_mode(
            SimpleNamespace(encoder=encoder, lid=None), BatchInvariantExecution(True)
        )
    return encoder


def o1_runs(
    frames: int,
    *,
    fp16: bool,
    bi: bool,
    device=None,
    regrouped=(8, 1, 3),
    layout: str = "ring",
):
    """``"inputs"`` and ``"projections"`` (in ``layout``) over one schedule,
    regrouped into batches of ``regrouped``; returns the outputs of both, the
    schedule, the batch sizes of the projections run and a thunk of ``"inputs"``
    regrouped differently."""
    device = torch.device("cpu" if device is None else device)
    dtype = torch.float16 if fp16 else torch.float32
    kwargs = (
        dict(preserve_conv_cache_precision=True, sdpa_attention=True) if fp16 else {}
    )
    encoder = make_encoder(fp16, bi, device)
    plan = schedule(frames, CAPACITY, SESSIONS, seed=frames)
    cache = {}

    def inputs(session, step, width):
        key = (session, step)
        if key not in cache:
            gen = torch.Generator().manual_seed(1000 * session + step)
            cache[key] = torch.randn(128, width, generator=gen)
        return cache[key]

    def arm(form):
        built = Arm(
            form, SESSIONS, 2, 64, CAPACITY, 9, dtype, device, layout=layout
        )
        # Reused pages: every session's page starts with a retired
        # session's garbage, which fresh rows never read.
        for session in range(SESSIONS):
            built.stale(session + 1, seed=session)
        return built

    def go(form, sizes, shift=0):
        return run(
            arm(form), encoder, plan, sizes, frames, dtype, inputs, shift, **kwargs
        )

    reference, _, _ = go("inputs", regrouped)
    projected, batches, anchor_batches = go(PROJECTIONS, regrouped)
    return SimpleNamespace(
        reference=reference,
        projected=projected,
        plan=plan,
        batches=batches,
        anchor_batches=anchor_batches,
        other=lambda: go("inputs", (3, 8, 2, 1), shift=1)[0],
    )


def check_schedule(result, frames: int) -> None:
    """The O1 population: the anchor session appended at least ``3*C`` valid
    frames after its one admission, batches of one, three and eight rows ran
    (the anchor in batches of one and of three among them), and rows with
    ``n_b = 0`` and partial counts occurred."""
    anchor_frames = sum(
        count
        for rows in result.plan
        for session, count, _, _ in rows
        if session == ANCHOR
    )
    fresh_anchor = sum(
        1 for rows in result.plan for s, _, _, fresh in rows if s == ANCHOR and fresh
    )
    assert fresh_anchor == 1, fresh_anchor
    assert anchor_frames >= 3 * CAPACITY, (anchor_frames, 3 * CAPACITY)
    assert {1, 3, 8} <= set(result.batches), sorted(set(result.batches))
    assert max(result.batches) == 8, sorted(set(result.batches))
    assert {1, 3} <= set(result.anchor_batches), sorted(set(result.anchor_batches))
    counts = [count for rows in result.plan for _, count, _, _ in rows]
    assert 0 in counts, "no row had n_b = 0"
    assert frames in counts
    if frames > 1:
        assert any(0 < count < frames for count in counts), "no partial final"
