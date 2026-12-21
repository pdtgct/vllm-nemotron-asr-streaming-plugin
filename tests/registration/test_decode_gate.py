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
    decode_dense_masked_frames,
    decode_dense_masked_frames_gated,
)

V, ENC, PRED, JOINT, LAYERS = 64, 32, 24, 48, 2
CASES = ((1, 1), (1, 2), (2, 2), (4, 2), (8, 2), (3, 5), (16, 2), (5, 14))


def _model(seed: int, device: torch.device, blank_shift: float):
    torch.manual_seed(seed)
    predictor = Predictor(vocab_size=V, pred_hidden=PRED, pred_rnn_layers=LAYERS)
    joint = Joint(enc_hidden=ENC, pred_hidden=PRED, joint_hidden=JOINT, vocab_size=V)
    with torch.no_grad():
        # Shift blank so that frames emit no label, one, or several.
        joint.joint_net[1].bias[V] += blank_shift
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


@pytest.mark.parametrize("blank_shift", [-1.5, 0.0, 3.0])
def test_gated_decode_matches_eager_uncaptured(blank_shift: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, joint = _model(0, device, blank_shift)
    emitted = 0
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
    assert emitted > 0 or blank_shift > 0


@pytest.mark.gpu
@pytest.mark.parametrize("blank_shift", [-1.5, 0.0, 3.0])
def test_gated_decode_replays_match_eager(blank_shift: float):
    """Capture once per shape, replay on several inputs, compare each replay."""
    device = torch.device("cuda")
    predictor, joint = _model(1, device, blank_shift)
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


@pytest.mark.gpu
@pytest.mark.parametrize("frames", [1, 2, 4, 7, 14])
def test_gated_decode_capture_memory_is_bounded(frames: int):
    """Over a sweep of captured cells, the gated decode holds at most twice the eager
    decode's memory.

    The transaction graphs capture one decode per population from 1 to the
    largest, so a capture that multiplies its temporaries (for example one
    conditional body per trip) runs out of memory at startup. Each function
    is captured once per population in the sweep, as the cells are.
    """
    device = torch.device("cuda")
    predictor, joint = _model(2, device, 0.0)
    populations = (1, 2, 8, 64, 128)

    def held(fn) -> int:
        graphs = []
        torch.cuda.synchronize()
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
        return torch.cuda.memory_reserved() - before

    eager = held(decode_dense_masked_frames)
    torch.cuda.empty_cache()
    gated = held(decode_dense_masked_frames_gated)
    assert gated <= 2 * eager + (32 << 20), (frames, gated, eager)
