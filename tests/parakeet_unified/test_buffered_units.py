# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests of buffered streaming (no checkpoint needed): geometry
admission, the page (OR-6), framing, the live packer, call refusals, the live
drain (OR-7b, frame counts) and the output bound (OR-7c)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified.config import (  # noqa: E402
    ParakeetUnifiedConfig,
)

F = B.SAMPLES_PER_FRAME


def _cfg(**overrides) -> ParakeetUnifiedConfig:
    fields = dict(
        sample_rate=16000,
        n_mels=8,
        n_fft=512,
        win_length=400,
        hop_length=160,
        d_model=32,
        n_layers=2,
        n_heads=4,
        ff_expansion=2,
        subsampling_factor=8,
        subsampling_channels=8,
        conv_kernel=9,
        causal_downsampling=False,
        xscaling=True,
        trained_left=(70,),
        trained_chunk=(1, 2, 7, 13),
        trained_right=(0, 1, 2, 3, 4, 7, 13),
        pred_hidden=640,
        pred_layers=2,
        joint_hidden=16,
        vocab_size=1024,
        max_symbols=10,
    )
    fields.update(overrides)
    return ParakeetUnifiedConfig(**fields)


def _model(**overrides):
    from vllm_nemotron_asr_streaming.parakeet_unified.model import (
        ParakeetUnifiedOffline,
    )

    torch.manual_seed(0)
    cfg = _cfg(**overrides)
    fb = torch.rand(cfg.n_mels, cfg.n_fft // 2 + 1) * 0.02
    window = torch.hann_window(cfg.win_length, periodic=False)
    return ParakeetUnifiedOffline(cfg, fb, window).eval()


def _page(cfg):
    layout = B.build_state_layout(cfg)
    page = torch.zeros(layout.page_size_bytes, dtype=torch.uint8)
    B.initialize_page(page, layout)
    return B.page_views(page, layout)


# ------------------------------------------------------------- geometry, page


def test_admits_trained_geometries_and_refuses_others() -> None:
    cfg = _cfg()
    assert B.admit_geometry(cfg, B.Geometry(70, 7, 7)) == B.Geometry(70, 7, 7)
    for bad in ((70, 3, 7), (60, 7, 7), (70, 7, 5), (70, 7, 0)):
        with pytest.raises(ValueError):
            B.admit_geometry(cfg, B.Geometry(*bad))


def test_page_size_matches_the_design() -> None:
    """OR-6: 501,824 bytes at the largest geometry, 440,384 at (70, 7, 7)."""
    layout = B.build_state_layout(_cfg())
    assert layout.names == (
        "audio_window",
        "pred_h",
        "pred_c",
        "last_label",
        "counters",
        "geometry",
    )
    assert [d.offset_bytes for d in layout.descriptors] == [
        0,
        491_520,
        496_640,
        501_760,
        501_768,
        501_800,
    ]
    assert layout.page_size_bytes == 501_824
    assert B.largest_geometry(_cfg()) == B.Geometry(70, 13, 13)
    default = B.build_state_layout(_cfg(trained_chunk=(7,), trained_right=(7,)))
    assert default.page_size_bytes == 440_384


def test_page_starts_with_blank_label_and_zero_state() -> None:
    views = _page(_cfg())
    assert int(views["last_label"][0]) == 1024
    assert not views["pred_h"].any() and not views["counters"].any()


def test_output_bound_is_271_slots() -> None:
    """OR-7c: one bound for every admitted geometry, 10 x (13 + 13 + 1) + 1."""
    assert B.output_bound(_cfg()) == 271


# --------------------------------------------------------------- framing


@pytest.mark.parametrize("n", [1, 17_919, 17_920, 17_921, 26_880, 26_881, 100_000])
def test_frame_file_follows_nemo(n) -> None:
    g = B.Geometry(70, 7, 7)
    calls = B.frame_file(n, g)
    assert calls[0][0] == 0 and calls[-1][1] == n
    assert all(prev[1] == nxt[0] for prev, nxt in zip(calls, calls[1:]))
    assert [final for *_, final in calls] == [False] * (len(calls) - 1) + [True]
    assert calls[0][1] == min(n, g.first_call_samples)
    assert all(e - s == g.chunk_samples for s, e, _ in calls[1:-1])


def test_live_packer_emits_first_c_plus_r_then_c_and_holds_the_rest() -> None:
    g = B.Geometry(70, 2, 2)
    packer = B.LivePacker(g)
    audio = torch.arange(4 * F + 2 * F + 300, dtype=torch.float32)
    out = []
    for piece in torch.split(audio, 777):
        out += packer.push(piece)
    assert [x.numel() for x in out] == [4 * F, 2 * F]
    tail = packer.finish()
    assert tail.numel() == 300
    assert torch.equal(torch.cat(out + [tail]), audio)
    with pytest.raises(ValueError):
        packer.push(torch.zeros(1))


# ---------------------------------------------------------------- calls


def test_call_refuses_a_short_non_final_call_and_calls_after_the_end() -> None:
    model = _model()
    g = B.Geometry(70, 2, 2)
    views = _page(model.cfg)
    with pytest.raises(ValueError):
        B.buffered_call(model, g, views, torch.zeros(3 * F), final=False)
    with pytest.raises(ValueError):
        B.buffered_call(model, g, views, torch.zeros(5 * F), final=True)
    B.buffered_call(model, g, views, torch.zeros(4 * F), final=True)
    with pytest.raises(ValueError):
        B.buffered_call(model, g, views, torch.zeros(F), final=True)


def _snapshot(views):
    return {name: view.clone() for name, view in views.items()}


def _unchanged(views, before) -> bool:
    return all(torch.equal(views[name], before[name]) for name in views)


def test_a_later_call_may_not_add_more_than_a_chunk() -> None:
    """After the first call, even a final call adds at most C frames: C + R
    would decode C + 2R frames and overflow the output bound."""
    model = _model()
    g = B.Geometry(70, 13, 13)
    views = _page(model.cfg)
    B.buffered_call(model, g, views, torch.zeros(26 * F), final=False)
    before = _snapshot(views)
    with pytest.raises(ValueError):
        B.buffered_call(model, g, views, torch.zeros(26 * F), final=True)
    with pytest.raises(ValueError):
        B.buffered_call(model, g, views, torch.zeros(13 * F + 1), final=True)
    assert _unchanged(views, before)
    record = B.buffered_call(model, g, views, torch.zeros(13 * F), final=True)
    assert record.n_decode == g.chunk + g.right


@pytest.mark.parametrize("bad", [(70, 3, 7), (70, 2, 0), (60, 7, 7), (70, 0, 7)])
def test_call_refuses_unadmitted_geometry(bad) -> None:
    model = _model()
    views = _page(model.cfg)
    g = B.Geometry(*bad)
    with pytest.raises(ValueError):
        B.buffered_call(
            model, g, views, torch.zeros(max(g.first_call_samples, 1)), final=True
        )
    assert not views["counters"].any()


def test_a_stream_keeps_its_geometry() -> None:
    model = _model()
    views = _page(model.cfg)
    B.buffered_call(
        model, B.Geometry(70, 7, 7), views, torch.zeros(14 * F), final=False
    )
    assert views["geometry"].tolist() == [70, 7, 7]
    before = _snapshot(views)
    with pytest.raises(ValueError):
        B.buffered_call(model, B.Geometry(70, 7, 2), views, torch.zeros(0), final=True)
    assert _unchanged(views, before)


def test_window_tail_past_the_valid_samples_is_zero() -> None:
    model = _model()
    g = B.Geometry(70, 2, 2)
    views = _page(model.cfg)
    views["audio_window"].fill_(7.0)
    B.buffered_call(model, g, views, torch.ones(4 * F), final=False)
    n = int(views["counters"][B.RING_SAMPLES])
    assert n == 4 * F
    assert not views["audio_window"][n:].any()


def _drain_matches_file(model, g, audio) -> None:
    views = _page(model.cfg)
    packer = B.LivePacker(g)
    live = []
    for call in packer.push(audio):
        live += B.buffered_call(model, g, views, call, final=False).labels
    decoded = int(views["counters"][B.DECODED_FRAMES])
    drain = B.buffered_call(model, g, views, packer.finish(), final=True)
    assert drain.added == 0 and drain.n_decode == g.right
    assert int(views["counters"][B.DECODED_FRAMES]) == decoded + g.right
    views = _page(model.cfg)
    whole = []
    for start, end, final in B.frame_file(audio.numel(), g):
        whole += B.buffered_call(model, g, views, audio[start:end], final=final).labels
    assert live + drain.labels == whole


@pytest.mark.parametrize("geometry", [(70, 2, 2), (70, 7, 7), (70, 13, 13)])
def test_live_drain_right_after_the_first_input(geometry) -> None:
    """OR-7b: end of stream right after the first full input."""
    model = _model()
    model.joint = _ByFrame(model.cfg.vocab_size + 1)
    g = B.Geometry(*geometry)
    gen = torch.Generator().manual_seed(1)
    _drain_matches_file(model, g, torch.randn(g.first_call_samples, generator=gen))


@pytest.mark.parametrize("geometry", [(70, 2, 2), (70, 7, 7), (70, 13, 13)])
def test_live_drain_after_the_window_fills(geometry) -> None:
    """OR-7b: end of stream on a call boundary after samples have started to
    leave the window on the left."""
    model = _model()
    model.joint = _ByFrame(model.cfg.vocab_size + 1)
    g = B.Geometry(*geometry)
    gen = torch.Generator().manual_seed(2)
    n = g.first_call_samples + 5 * g.window_samples // g.chunk_samples * g.chunk_samples
    assert n > 2 * g.window_samples
    _drain_matches_file(model, g, torch.randn(n, generator=gen))


def test_packers_refuse_a_zero_chunk() -> None:
    g = B.Geometry(70, 0, 7)
    with pytest.raises(ValueError):
        B.frame_file(10 * F, g)
    with pytest.raises(ValueError):
        B.LivePacker(g)


def test_live_drain_decodes_right_context_once() -> None:
    """OR-7b frame counts: an empty final call after an exact boundary decodes
    exactly R frames and advances the decoded frames by R."""
    model = _model()
    g = B.Geometry(70, 2, 2)
    views = _page(model.cfg)
    gen = torch.Generator().manual_seed(0)
    audio = torch.randn(4 * F + 3 * 2 * F, generator=gen) * 0.1
    packer = B.LivePacker(g)
    records = [
        B.buffered_call(model, g, views, x, final=False) for x in packer.push(audio)
    ]
    assert [r.n_decode for r in records] == [2] * 4
    decoded = int(views["counters"][B.DECODED_FRAMES])
    drain = B.buffered_call(model, g, views, packer.finish(), final=True)
    assert drain.added == 0 and drain.n_decode == g.right
    assert int(views["counters"][B.DECODED_FRAMES]) == decoded + g.right


class _ByFrame(torch.nn.Module):
    """Joint whose label follows the encoder frame: label 1 or 2 by the sign of
    the frame's first value, so the tokens depend on which frames a call
    decodes (each frame emits that label up to ``max_symbols`` times)."""

    def __init__(self, classes: int) -> None:
        super().__init__()
        self.classes = classes

    def logits(self, enc_frame, pred_out):
        out = torch.zeros(enc_frame.shape[0], self.classes)
        out[:, 1 + int(enc_frame[0, 0] > 0)] = 1.0
        return out


class _AlwaysLabel(torch.nn.Module):
    def __init__(self, label: int, classes: int) -> None:
        super().__init__()
        self.label, self.classes = label, classes

    def logits(self, enc_frame, pred_out):
        out = torch.zeros(enc_frame.shape[0], self.classes)
        out[:, self.label] = 1.0
        return out


def test_forced_maximum_emission_fits_the_output_bound() -> None:
    """OR-7c: the largest final call the refusals allow at (70, 13, 13), C + R
    frames with 10 labels each, fits the 271-slot bound."""
    model = _model()
    model.joint = _AlwaysLabel(3, model.cfg.vocab_size + 1)
    g = B.Geometry(70, 13, 13)
    views = _page(model.cfg)
    audio = torch.zeros(g.first_call_samples + g.chunk_samples)
    records = [
        B.buffered_call(model, g, views, audio[start:end], final=final)
        for start, end, final in B.frame_file(audio.numel(), g)
    ]
    assert [r.n_decode for r in records] == [13, 26]
    assert len(records[-1].labels) == 260
    assert len(records[-1].labels) + 1 <= B.output_bound(model.cfg) == 271
