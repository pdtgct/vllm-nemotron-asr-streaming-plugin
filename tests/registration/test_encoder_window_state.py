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
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
    _gather_window_plane,
    _GatheredCaches,
    _initial_state_index,
    _window_ring_index,
    tagged_resident_pool_sequence,
    window_frame_counts,
)
from vllm_nemotron_asr_streaming.nemotron_asr.batch_invariance import (
    BatchInvariantExecution,
    bind_batch_invariant_mode,
)
from vllm_nemotron_asr_streaming.nemotron_asr.configuration_nemotron_asr import (
    NemotronASRConfig,
)
from vllm_nemotron_asr_streaming.nemotron_asr.encoder import (
    FastConformerEncoder,
    stream_step,
)
from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
    author_state_manifest,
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

PROJECTIONS = "projections"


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


@dataclass
class _Arm:
    """One window form's pools, one page per session (block 0 the null
    page), with the transaction's gather and predicated commit around one
    ``stream_step``: ``_initial_state_index``, the logical-order ring gather
    with ``where(live, ..., 0)``, and the page and slot scatters."""

    form: str
    sessions: int
    layers: int
    d: int
    capacity: int
    conv: int
    dtype: torch.dtype
    pools: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        blocks, L = self.sessions + 1, self.layers

        def zeros(*shape, dtype=self.dtype):
            return [torch.zeros(blocks, *shape, dtype=dtype) for _ in range(L)]

        self.pools = {
            "time": zeros(self.d, self.conv - 1),
            "valid": zeros(1, dtype=torch.int32),
        }
        if self.form == "inputs":
            self.pools["channel"] = zeros(self.capacity, self.d)
        else:
            self.pools["key"] = zeros(self.capacity, self.d)
            self.pools["value"] = zeros(self.capacity, self.d)
            self.pools["head"] = zeros(1, dtype=torch.int32)

    def stale(self, page: int, seed: int) -> None:
        """Fill one page of every pool with garbage (a retired session)."""
        gen = torch.Generator().manual_seed(seed)
        for family in self.pools.values():
            for pool in family:
                if pool.is_floating_point():
                    pool[page] = torch.randn(pool[page].shape, generator=gen).to(
                        pool.dtype
                    )
                else:
                    pool[page] = torch.randint(0, 50, pool[page].shape, generator=gen)

    def step(
        self, encoder, mel, pages, fresh, offsets, lengths, width, status=None, **kwargs
    ):
        p = self.pools
        g = _initial_state_index(pages, fresh, 0)
        rows = int(pages.shape[0])
        if status is None:
            status = torch.zeros(rows, dtype=torch.int32)
        tensors = dict(
            time=tuple(pool[g] for pool in p["time"]),
            valid=tuple(pool[g] for pool in p["valid"]),
            left_context=self.capacity,
        )
        if self.form == "inputs":
            caches = _GatheredCaches._from_tensors(
                channel=tuple(pool[g] for pool in p["channel"]), **tensors
            )
        else:
            head0 = p["head"][0][g].reshape(-1)
            slot, live = _window_ring_index(head0, p["valid"][0][g], self.capacity)
            frames = width - 2

            def scratch():
                return tuple(
                    torch.empty(rows, frames, self.d, dtype=self.dtype)
                    for _ in range(self.layers)
                )

            caches = _GatheredCaches._from_tensors(
                channel=(),
                key=tuple(_gather_window_plane(q, g, slot, live) for q in p["key"]),
                value=tuple(
                    _gather_window_plane(q, g, slot, live) for q in p["value"]
                ),
                new_key=scratch(),
                new_value=scratch(),
                count=(torch.zeros(rows, dtype=torch.int64),),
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
            masked_page_scatter_(pool, plane, pages, status)
        for pool, plane in zip(p["valid"], storage.valid, strict=True):
            masked_page_scatter_(pool, plane, pages, status)
        if self.form == "inputs":
            for pool, plane in zip(p["channel"], storage.channel, strict=True):
                masked_page_scatter_(pool, plane, pages, status)
        else:
            count32 = storage.count[0].to(torch.int32)
            for pools, planes in ((p["key"], storage.new_key), (p["value"], storage.new_value)):
                for pool, plane in zip(pools, planes, strict=True):
                    masked_slot_scatter_(pool, plane, pages, head0, count32, status)
            head_next = ((head0 + count32) % self.capacity).to(torch.int32)
            for pool in p["head"]:
                masked_page_scatter_(pool, head_next.reshape(-1, 1), pages, status)
        return out


def _schedule(frames: int, capacity: int, sessions: int, seed: int):
    """Per step, the sessions that advance and how: valid count (F, a
    partial final, or a long zero run after saturation), pre-encode offset,
    and fresh admission (a session restarting on its reused page)."""
    rng = random.Random(seed)
    steps = 3 * capacity // frames + 10
    silent = {1, 4}  # sessions with long zero runs once saturated
    filled = [0] * sessions
    admitted: set[int] = set()
    out = []
    for step in range(steps):
        active = sorted(rng.sample(range(sessions), k=rng.randint(4, sessions)))
        rows = []
        for session in active:
            # A session's first step is a fresh admission on its reused page,
            # and some sessions restart mid-run.
            fresh = session not in admitted or (
                step in (steps // 3, 2 * steps // 3) and session % 3 == 0
            )
            admitted.add(session)
            if fresh:
                filled[session] = 0
            if session in silent and filled[session] >= capacity and step % 9:
                count = 0
            elif frames > 1 and rng.random() < 0.2:
                count = rng.randint(0, frames - 1)  # a partial final
            else:
                count = frames
            filled[session] += count
            rows.append((session, count, rng.randint(0, 2), fresh))
        out.append(rows)
    return out


def _groups(rows, sizes):
    """Partition one step's rows into batches of the cycling ``sizes``."""
    out, index, cycle = [], 0, 0
    while index < len(rows):
        size = sizes[cycle % len(sizes)]
        out.append(rows[index : index + size])
        index += size
        cycle += 1
    return out


def _run(arm, encoder, schedule, sizes, frames, dtype, inputs, **kwargs):
    """Every step of ``schedule`` through ``arm`` in batches of ``sizes``,
    with fresh rows gathering from the null page; returns each session's
    outputs per step."""
    width = frames + 2
    mel_width = 8 * (width + 2) - 7
    outputs = {}
    for step, rows in enumerate(schedule):
        for group in _groups(rows, sizes):
            sessions = [session for session, *_ in group]
            mel = torch.stack(
                [inputs(session, step, mel_width) for session in sessions]
            ).to(dtype)
            out = arm.step(
                encoder,
                mel,
                torch.tensor([s + 1 for s in sessions], dtype=torch.int64),
                torch.tensor([fresh for *_, fresh in group]),
                torch.tensor([offset for _, _, offset, _ in group]),
                torch.tensor([count for _, count, _, _ in group]),
                width,
                **kwargs,
            )
            for row, session in enumerate(sessions):
                outputs[(step, session)] = out[row]
    return outputs


def _encoder(fp16: bool, bi: bool):
    torch.manual_seed(0)
    encoder = FastConformerEncoder(
        feat_in=128, d_model=64, d_ff=128, n_layers=2, n_heads=4,
        subsampling_channels=16,
    ).eval()
    if fp16:
        encoder = encoder.half()
    if bi:
        bind_batch_invariant_mode(
            SimpleNamespace(encoder=encoder, lid=None), BatchInvariantExecution(True)
        )
    return encoder


def _o1_runs(frames: int, *, fp16: bool, bi: bool):
    sessions, capacity = 9, 56
    dtype = torch.float16 if fp16 else torch.float32
    kwargs = (
        dict(preserve_conv_cache_precision=True, sdpa_attention=True) if fp16 else {}
    )
    encoder = _encoder(fp16, bi)
    schedule = _schedule(frames, capacity, sessions, seed=frames)
    cache = {}

    def inputs(session, step, width):
        key = (session, step)
        if key not in cache:
            gen = torch.Generator().manual_seed(1000 * session + step)
            cache[key] = torch.randn(128, width, generator=gen)
        return cache[key]

    def arm(form):
        built = _Arm(form, sessions, 2, 64, capacity, 9, dtype)
        # Reused pages: every session's page starts with a retired
        # session's garbage, which fresh rows never read.
        for session in range(sessions):
            built.stale(session + 1, seed=session)
        return built

    def run(form, sizes):
        return _run(arm(form), encoder, schedule, sizes, frames, dtype, inputs, **kwargs)

    regrouped = (1, 3, 8)
    reference = run("inputs", regrouped)
    projected = run(PROJECTIONS, regrouped)
    return reference, projected, lambda: run("inputs", (8, 1, 3, 2))


@pytest.mark.parametrize("frames", [1, 2, 4], ids=["80ms", "160ms", "320ms"])
def test_o1_fp32_explicit_lane_batch_invariant_is_bitwise(frames, monkeypatch):
    """FP32 state, explicit lane, batch-invariant mode on: every output of
    every step is bitwise equal to ``"inputs"`` over ``3*C/F + 10`` steps,
    with batch sizes 1, 3 and 8, regrouping between steps, rows of different
    heads, partial finals, long zero runs after saturation and fresh
    admissions on reused pages mid-run."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    # The design's bitwise claim holds where the projection kernel's result
    # for a row does not depend on the other rows (I5): the pinned CUDA GEMM
    # is row-invariant, but the CPU GEMM picks another kernel below about 12
    # rows (projecting B*W rows instead of B*(C+W)). The CPU oracle uses a
    # double-precision GEMM rounded once to FP32, which is row-invariant.
    from vllm_nemotron_asr_streaming.nemotron_asr import batch_invariance

    def row_invariant_gemm(operand, matrix, bias):
        result = operand.double() @ matrix.double()
        if bias is not None:
            result = result + bias.double()
        return result.float()

    monkeypatch.setattr(batch_invariance, "invariant_gemm", row_invariant_gemm)
    reference, projected, _ = _o1_runs(frames, fp16=False, bi=True)
    assert reference.keys() == projected.keys()
    for key, value in reference.items():
        assert torch.equal(value, projected[key]), key


@pytest.mark.parametrize(
    ("frames", "fp16"),
    [(1, False), (2, False), (4, False), (1, True), (2, True), (4, True)],
    ids=["80ms-fp32", "160ms-fp32", "320ms-fp32", "80ms-fp16", "160ms-fp16", "320ms-fp16"],
)
def test_o1_other_lanes_meet_the_tolerance_rule(frames, fp16):
    """Batch-invariant mode off (FP32 explicit lane) or the FP16 state (SDPA
    lane): the max abs difference from ``"inputs"`` is at most the larger of
    the difference between two ``"inputs"`` runs of the same rows grouped
    into different batches and the floor (1e-5 at FP32, 2e-3 at FP16)."""
    reference, projected, regrouped = _o1_runs(frames, fp16=fp16, bi=False)
    other = regrouped()
    floor = 2e-3 if fp16 else 1e-5
    grouping = max(
        float((value.float() - other[key].float()).abs().max())
        for key, value in reference.items()
    )
    difference = max(
        float((value.float() - projected[key].float()).abs().max())
        for key, value in reference.items()
    )
    assert difference <= max(grouping, floor), (difference, grouping, floor)


# ---------------------------------------------------------------------------
# O5: the transitions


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


def test_o5_failed_and_rejected_rows_keep_planes_head_and_valid_together():
    encoder = _encoder(False, False)
    arm = _Arm(PROJECTIONS, 5, 2, 64, 56, 9, torch.float32)
    sessions = [0, 1, 2, 3]
    _o5_step(arm, encoder, sessions, [True] * 4, [2, 2, 2, 2])
    _o5_step(arm, encoder, sessions, [False] * 4, [2, 1, 2, 2])
    before = _snapshot(arm)
    # Row 1: a device failure; row 2: a planned rejection; rows 0 and 3 clean.
    _o5_step(arm, encoder, sessions, [False] * 4, [2, 2, 2, 0], status=[0, 5, 1, 0])
    assert not _page_equal(arm, before, 1)
    assert _page_equal(arm, before, 2) and _page_equal(arm, before, 3)
    # Row 3 (n_b = 0) is bit-identical in the planes and head, as is a
    # failed row; the clean row 0 advanced head and valid together.
    assert int(arm.pools["head"][0][1]) == int(before["head"][0][1]) + 2
    assert int(arm.pools["valid"][0][1]) == int(before["valid"][0][1]) + 2
    for layer in range(2):
        assert int(arm.pools["head"][layer][1]) == int(arm.pools["head"][0][1])
        assert int(arm.pools["valid"][layer][1]) == int(arm.pools["valid"][0][1])


def test_o5_rejected_rows_naming_the_null_page_leave_it_zero():
    encoder = _encoder(False, False)
    arm = _Arm(PROJECTIONS, 3, 2, 64, 56, 9, torch.float32)
    # Unused rows and capture rows: three rows all naming the null page.
    _o5_step(
        arm, encoder, [0, 1, 2], [False] * 3, [2, 2, 2],
        status=[1, 1, 1], pages=[0, 0, 0],
    )
    assert all(not pool[0].any() for family in arm.pools.values() for pool in family)


def test_o5_fresh_admission_on_a_reused_page_reads_only_its_new_frames():
    encoder = _encoder(False, False)
    arm = _Arm(PROJECTIONS, 3, 2, 64, 56, 9, torch.float32)
    arm.stale(1, seed=11)
    arm.stale(2, seed=12)
    # A fresh row gathers the null page (head 0, valid 0), stores n_b slots.
    _o5_step(arm, encoder, [0, 1], [True, True], [2, 1])
    assert int(arm.pools["head"][0][1]) == 2 and int(arm.pools["valid"][0][1]) == 2
    assert int(arm.pools["head"][0][2]) == 1 and int(arm.pools["valid"][0][2]) == 1
    head = arm.pools["head"][0][1:3].reshape(-1)
    valid = arm.pools["valid"][0][1:3].reshape(-1)
    slot, live = _window_ring_index(head, valid, 56)
    staged = _gather_window_plane(
        arm.pools["key"][0], torch.tensor([1, 2]), slot, live
    )
    # Stale slots beyond the new frames are never read: the staged window
    # has exactly valid live columns, the rest zero.
    assert live.sum(dim=1).tolist() == [2, 1]
    assert not staged[0, :54].any() and staged[0, 54:].any()
    assert not staged[1, :55].any() and staged[1, 55:].any()
    # Resume and an endpoint firing keep the encoder state: the same rows
    # continue from their own pages.
    _o5_step(arm, encoder, [0, 1], [False, False], [2, 2])
    assert int(arm.pools["head"][0][1]) == 4 and int(arm.pools["valid"][0][2]) == 3
