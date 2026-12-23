# SPDX-License-Identifier: Apache-2.0
"""The gated dense decode returns the eager decode's outputs bit for bit.

``experimental_decode_gate`` serves :func:`decode_dense_masked_frames_gated`
in place of :func:`decode_dense_masked_frames`. Outside a CUDA graph capture
every trip runs, so the outputs must equal the eager decode's exactly. The
GPU test captures the gated decode and replays it on new inputs, where the
device skips the trips after a trip in which no row emitted.
"""

from __future__ import annotations

import pytest
import torch

from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
    DecodeState,
    FrameAlignedDecode,
    Joint,
    Predictor,
    compiled_gated_trip,
    decode_dense_masked_frames,
    decode_dense_masked_frames_gated,
    select_dense_decode,
)

V, ENC, PRED, JOINT, LAYERS = 64, 32, 24, 48, 2
CASES = ((1, 1), (1, 2), (2, 2), (4, 2), (8, 2), (3, 5), (16, 2), (5, 14))
#: (blank shift, predictor projection scale); the last gives every emission
#: count from 0 to the cap across CASES.
MODELS = ((-1.5, 1.0), (0.0, 1.0), (3.0, 1.0), (4.0, 40.0))
MIXED = MODELS[-1]


def _emission_counts(out: FrameAlignedDecode, lengths: torch.Tensor) -> set[int]:
    return {
        int(out.frame_emission_counts[r, t])
        for r in range(lengths.numel())
        for t in range(int(lengths[r]))
    }


def _assert_mixed(seen: set[int], cap: int = 10) -> None:
    """Frames that blank before the cap, at several counts, and at the cap."""
    assert 0 in seen and cap in seen, seen
    assert len(seen & set(range(1, cap))) >= 3, seen


def _model(
    seed: int, device: torch.device, blank_shift: float, pred_scale: float = 1.0
):
    torch.manual_seed(seed)
    predictor = Predictor(vocab_size=V, pred_hidden=PRED, pred_rnn_layers=LAYERS)
    joint = Joint(enc_hidden=ENC, pred_hidden=PRED, joint_hidden=JOINT, vocab_size=V)
    with torch.no_grad():
        # Shift blank so that most frames emit no label or the cap; a strong
        # predictor projection with blank shifted up (MIXED) makes rows blank
        # after different emission counts, so frames end before the cap.
        joint.joint_net[1].bias[V] += blank_shift
        joint.pred.weight.mul_(pred_scale)
    return predictor.to(device).eval(), joint.to(device).eval()


def _inputs(rows: int, frames: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    enc = torch.randn(rows, frames, ENC, generator=gen) * 2
    lengths = torch.randint(0, frames + 1, (rows,), generator=gen)
    h = torch.randn(LAYERS, rows, PRED, generator=gen)
    c = torch.randn(LAYERS, rows, PRED, generator=gen)
    last = torch.randint(0, V + 1, (rows,), generator=gen)
    return enc, lengths, h, c, last


def _assert_same(got: FrameAlignedDecode, want: FrameAlignedDecode) -> None:
    for name in (
        "token_ids",
        "token_lengths",
        "frame_emission_counts",
        "frame_final_labels",
        "token_confidence",
        "token_frames",
    ):
        assert torch.equal(getattr(got, name), getattr(want, name)), name
    for name in ("h", "c", "last_label"):
        assert torch.equal(getattr(got.state, name), getattr(want.state, name)), name


@pytest.mark.parametrize("model", MODELS)
def test_gated_decode_matches_eager_uncaptured(model: tuple[float, float]):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blank_shift, pred_scale = model
    predictor, joint = _model(0, device, blank_shift, pred_scale)
    emitted = 0
    seen: set[int] = set()
    for rows, frames in CASES:
        enc, lengths, h, c, last = (
            x.to(device) for x in _inputs(rows, frames, rows * 100 + frames)
        )
        state = DecodeState(h=h, c=c, last_label=last)
        with torch.no_grad():
            want = decode_dense_masked_frames(enc, lengths, predictor, joint, state)
            got = decode_dense_masked_frames_gated(
                enc, lengths, predictor, joint, state
            )
        _assert_same(got, want)
        emitted += int(want.token_lengths.sum())
        seen |= _emission_counts(want, lengths)
    assert emitted > 0 or blank_shift > 0
    if model == MIXED:
        _assert_mixed(seen)


@pytest.mark.gpu
@pytest.mark.parametrize("model", MODELS)
def test_gated_decode_replays_match_eager(model: tuple[float, float]):
    """Capture once per shape, replay on several inputs, compare each replay."""
    device = torch.device("cuda")
    predictor, joint = _model(0, device, *model)
    seen: set[int] = set()
    for rows, frames in CASES:
        enc, lengths, h, c, last = (
            x.to(device) for x in _inputs(rows, frames, 7 * rows + frames)
        )
        state = DecodeState(h=h, c=c, last_label=last)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(2):
                decode_dense_masked_frames_gated(enc, lengths, predictor, joint, state)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            out = decode_dense_masked_frames_gated(
                enc, lengths, predictor, joint, state
            )
        for seed in range(5):
            new = _inputs(rows, frames, 1000 * seed + rows * 10 + frames)
            for static, value in zip((enc, lengths, h, c, last), new, strict=True):
                static.copy_(value)
            graph.replay()
            torch.cuda.synchronize()
            with torch.no_grad():
                want = decode_dense_masked_frames(enc, lengths, predictor, joint, state)
            _assert_same(out, want)
            seen |= _emission_counts(want, lengths)
    if model == MIXED:
        _assert_mixed(seen)


@pytest.mark.gpu
def test_gated_decode_capture_memory_does_not_grow_with_chunk_width():
    """The gated decode's capture overhead per cell is bounded and flat in frames.

    The transaction graphs capture one decode per population, at the
    server's chunk width (1 frame at 80 ms to 14 at 1,120 ms). Memory a
    conditional body allocates is held per capture, so the gate captures
    one trip body per call, whatever the frame count. Over a sweep of
    populations, its extra reserved memory per captured cell (against the
    eager decode's) must stay under 64 MiB at both widths and must not grow
    by more than half (plus 8 MiB) from 1 to 14 frames.
    """
    device = torch.device("cuda")
    predictor, joint = _model(2, device, 0.0)
    populations = (1, 2, 8, 64, 128)

    def held(fn, frames: int) -> int:
        graphs = []
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved()
        for rows in populations:
            enc, lengths, h, c, last = (
                x.to(device) for x in _inputs(rows, frames, rows + frames)
            )
            state = DecodeState(h=h, c=c, last_label=last)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.no_grad(), torch.cuda.stream(stream):
                fn(enc, lengths, predictor, joint, state)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(graph):
                fn(enc, lengths, predictor, joint, state)
            graphs.append((graph, enc, lengths, state))
        torch.cuda.synchronize()
        grown = torch.cuda.memory_reserved() - before
        del graphs
        return grown

    overhead = {}
    for frames in (1, 14):
        eager = held(decode_dense_masked_frames, frames)
        gated = held(decode_dense_masked_frames_gated, frames)
        overhead[frames] = max(gated - eager, 0) / len(populations)
    assert overhead[1] <= 64 << 20, overhead
    assert overhead[14] <= 64 << 20, overhead
    assert overhead[14] <= 1.5 * overhead[1] + (8 << 20), overhead


@pytest.mark.gpu
@pytest.mark.parametrize("frames", [2, 14])
def test_gated_decode_shared_pool_replays_match_eager(frames: int):
    """Many captures in one shared pool replay correctly, as the cells do.

    The transaction graphs capture every cell into one graph pool, release
    the allocator's cache and allocate other tensors between captures and
    replays. Each replay, in mixed order, must equal the eager decode.
    """
    device = torch.device("cuda")
    predictor, joint = _model(3, device, *MIXED)
    pool = torch.cuda.graph_pool_handle()
    cells = []
    for rows in (1, 2, 4, 8, 16, 32, 64, 128):
        enc, lengths, h, c, last = (
            x.to(device) for x in _inputs(rows, frames, 3 * rows + frames)
        )
        state = DecodeState(h=h, c=c, last_label=last)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            decode_dense_masked_frames_gated(enc, lengths, predictor, joint, state)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, pool=pool):
            out = decode_dense_masked_frames_gated(
                enc, lengths, predictor, joint, state
            )
        cells.append((rows, graph, out, enc, lengths, h, c, last, state))
        torch.cuda.empty_cache()
    clutter = [torch.randn(1 << 20, device=device) for _ in range(8)]
    torch.cuda.empty_cache()
    order = [5, 0, 7, 2, 6, 1, 3, 4] * 3
    for n, i in enumerate(order):
        rows, graph, out, enc, lengths, h, c, last, state = cells[i]
        new = _inputs(rows, frames, 7919 * n + rows)
        for static, value in zip((enc, lengths, h, c, last), new, strict=True):
            static.copy_(value)
        graph.replay()
        torch.cuda.synchronize()
        with torch.no_grad():
            want = decode_dense_masked_frames(enc, lengths, predictor, joint, state)
        _assert_same(out, want)
    del clutter


class _CustomJoint(Joint):
    """A joint subclass: the decodes take its ``logits`` path, not the projection."""


def _greedy_model(device: torch.device):
    """Blank strongly suppressed, so that frames reach ``max_symbols`` emissions."""
    return _model(6, device, -50.0)


@pytest.mark.parametrize("max_symbols", [0, 1, 2, 3])
def test_gated_decode_matches_eager_at_the_emission_cap(max_symbols: int):
    """Frames that emit on every trip stop at ``max_symbols``, as eager ones do."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, joint = _greedy_model(device)
    for rows, frames in CASES:
        enc, lengths, h, c, last = (
            x.to(device) for x in _inputs(rows, frames, 17 * rows + frames)
        )
        state = DecodeState(h=h, c=c, last_label=last)
        with torch.no_grad():
            want = decode_dense_masked_frames(
                enc, lengths, predictor, joint, state, max_symbols=max_symbols
            )
            got = decode_dense_masked_frames_gated(
                enc, lengths, predictor, joint, state, max_symbols=max_symbols
            )
        _assert_same(got, want)
        if int(lengths.max()) > 0:
            assert int(want.frame_emission_counts.max()) == max_symbols


def test_gated_decode_matches_eager_without_frames():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, joint = _model(0, device, 0.0)
    enc, lengths, h, c, last = (x.to(device) for x in _inputs(3, 0, 5))
    state = DecodeState(h=h, c=c, last_label=last)
    with torch.no_grad():
        want = decode_dense_masked_frames(enc, lengths, predictor, joint, state)
        got = decode_dense_masked_frames_gated(enc, lengths, predictor, joint, state)
    _assert_same(got, want)


def test_gated_decode_matches_eager_with_a_custom_joint():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, joint = _model(7, device, 0.0)
    custom = _CustomJoint(
        enc_hidden=ENC, pred_hidden=PRED, joint_hidden=JOINT, vocab_size=V
    ).to(device)
    custom.load_state_dict(joint.state_dict())
    custom.eval()
    for rows, frames in CASES:
        enc, lengths, h, c, last = (
            x.to(device) for x in _inputs(rows, frames, 19 * rows + frames)
        )
        state = DecodeState(h=h, c=c, last_label=last)
        with torch.no_grad():
            want = decode_dense_masked_frames(enc, lengths, predictor, custom, state)
            got = decode_dense_masked_frames_gated(
                enc, lengths, predictor, custom, state
            )
        _assert_same(got, want)


def test_select_dense_decode(monkeypatch):
    assert (
        select_dense_decode(compile_decode=False, gate_decode=False)
        is decode_dense_masked_frames
    )
    compiled = select_dense_decode(compile_decode=True, gate_decode=False)
    assert compiled is not decode_dense_masked_frames
    assert callable(compiled)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    both = select_dense_decode(compile_decode=True, gate_decode=True)
    assert both.func is decode_dense_masked_frames_gated
    assert callable(both.keywords["trip"])


def test_select_dense_decode_gate_needs_conditional_nodes(monkeypatch):
    class _OldCUDAGraph:
        """A ``CUDAGraph`` without conditional nodes, as before PyTorch 2.14."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # The method is inherited from the C++ base class, so replace the class
    # rather than delete the attribute.
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _OldCUDAGraph)
    with pytest.raises(RuntimeError, match="PyTorch 2.14"):
        select_dense_decode(compile_decode=False, gate_decode=True)


def test_select_dense_decode_gate_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert (
        select_dense_decode(compile_decode=False, gate_decode=True)
        is decode_dense_masked_frames_gated
    )


@pytest.mark.gpu
@pytest.mark.parametrize("max_symbols", [1, 2])
def test_gated_decode_replays_match_eager_at_the_emission_cap(max_symbols: int):
    """Captured, the device's trip counter stops each frame at ``max_symbols``."""
    device = torch.device("cuda")
    predictor, joint = _greedy_model(device)
    for rows, frames in CASES:
        enc, lengths, h, c, last = (
            x.to(device) for x in _inputs(rows, frames, 23 * rows + frames)
        )
        state = DecodeState(h=h, c=c, last_label=last)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            decode_dense_masked_frames_gated(
                enc, lengths, predictor, joint, state, max_symbols=max_symbols
            )
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            out = decode_dense_masked_frames_gated(
                enc, lengths, predictor, joint, state, max_symbols=max_symbols
            )
        for seed in range(3):
            new = _inputs(rows, frames, 1000 * seed + rows * 29 + frames)
            for static, value in zip((enc, lengths, h, c, last), new, strict=True):
                static.copy_(value)
            graph.replay()
            torch.cuda.synchronize()
            with torch.no_grad():
                want = decode_dense_masked_frames(
                    enc, lengths, predictor, joint, state, max_symbols=max_symbols
                )
            _assert_same(out, want)
            if int(lengths.max()) > 0:
                assert int(out.frame_emission_counts.max()) == max_symbols


def _assert_close(got: FrameAlignedDecode, want: FrameAlignedDecode) -> None:
    """The compiled trip's contract: labels exact, values to rounding."""
    for name in (
        "token_ids",
        "token_lengths",
        "frame_emission_counts",
        "frame_final_labels",
        "token_frames",
    ):
        assert torch.equal(getattr(got, name), getattr(want, name)), name
    assert torch.equal(got.state.last_label, want.state.last_label)
    torch.testing.assert_close(got.state.h, want.state.h, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got.state.c, want.state.c, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        got.token_confidence, want.token_confidence, atol=1e-5, rtol=0
    )


@pytest.mark.gpu
@pytest.mark.parametrize("model", MODELS)
def test_gated_compiled_trip_replays_match_eager(model: tuple[float, float]):
    """The gate with the compiled trip, uncaptured and replayed, as the eager decode.

    One compiled trip serves every shape (``dynamic=None``); each shape runs
    uncaptured before its capture, as the binding does, so no compile
    happens inside a capture.
    """
    device = torch.device("cuda")
    predictor, joint = _model(0, device, *model)
    trip = compiled_gated_trip()
    seen: set[int] = set()
    for rows, frames in CASES:
        enc, lengths, h, c, last = (
            x.to(device) for x in _inputs(rows, frames, 11 * rows + frames)
        )
        state = DecodeState(h=h, c=c, last_label=last)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            got = decode_dense_masked_frames_gated(
                enc, lengths, predictor, joint, state, trip=trip
            )
            want = decode_dense_masked_frames(enc, lengths, predictor, joint, state)
            _assert_close(got, want)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            out = decode_dense_masked_frames_gated(
                enc, lengths, predictor, joint, state, trip=trip
            )
        for seed in range(5):
            new = _inputs(rows, frames, 1000 * seed + rows * 10 + frames)
            for static, value in zip((enc, lengths, h, c, last), new, strict=True):
                static.copy_(value)
            graph.replay()
            torch.cuda.synchronize()
            with torch.no_grad():
                want = decode_dense_masked_frames(enc, lengths, predictor, joint, state)
            _assert_close(out, want)
            seen |= _emission_counts(want, lengths)
    if model == MIXED:
        _assert_mixed(seen)


@pytest.mark.gpu
def test_gated_compiled_trip_capture_memory_is_flat_in_frames():
    """The compiled trip keeps the gate's capture overhead per cell bounded."""
    device = torch.device("cuda")
    predictor, joint = _model(5, device, 0.0)
    trip = compiled_gated_trip()
    populations = (1, 2, 8, 64, 128)

    def held(fn, frames: int) -> int:
        graphs = []
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved()
        for rows in populations:
            enc, lengths, h, c, last = (
                x.to(device) for x in _inputs(rows, frames, rows + frames)
            )
            state = DecodeState(h=h, c=c, last_label=last)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.no_grad(), torch.cuda.stream(stream):
                fn(enc, lengths, predictor, joint, state)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(graph):
                fn(enc, lengths, predictor, joint, state)
            graphs.append((graph, enc, lengths, state))
        torch.cuda.synchronize()
        grown = torch.cuda.memory_reserved() - before
        del graphs
        return grown

    def gated(*args):
        return decode_dense_masked_frames_gated(*args, trip=trip)

    overhead = {}
    for frames in (1, 14):
        eager = held(decode_dense_masked_frames, frames)
        overhead[frames] = max(held(gated, frames) - eager, 0) / len(populations)
    assert overhead[1] <= 64 << 20, overhead
    assert overhead[14] <= 64 << 20, overhead
    assert overhead[14] <= 1.5 * overhead[1] + (8 << 20), overhead
