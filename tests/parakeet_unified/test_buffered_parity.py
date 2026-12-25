# SPDX-License-Identifier: Apache-2.0
"""Buffered-streaming parity against saved NeMo references (OR-3 to OR-5, OR-7).

Skipped unless ``PARAKEET_UNIFIED_CKPT`` and ``PARAKEET_UNIFIED_BUFFERED`` are
set. ``PARAKEET_UNIFIED_BUFFERED`` lists ``CLIPS_DIR=REF_DIR`` pairs separated
by ``:``, each clip directory with ``manifest.json`` and each reference
directory written by ``make_nemo_buffered_reference.py`` (``meta.json`` and one
subdirectory per geometry). Every geometry with ``R > 0`` is checked; ``R = 0``
references are a recorded trace only, since the plugin refuses that geometry.

Per clip and geometry, framed as NeMo frames a file: the token ids, and per
call the samples added, the final flag, the encoder length, the frames trimmed
and decoded and the labels emitted are identical (OR-3, OR-4, OR-7). After every
call, the post-label decoder state rebuilt from the page (stored state before
the last label, then the last label consumed) and its joint projection match
NeMo's carried state within 1e-5, with the same last label and decoded length
(OR-5).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
soundfile = pytest.importorskip("soundfile")

CKPT = os.environ.get("PARAKEET_UNIFIED_CKPT")
SETS = os.environ.get("PARAKEET_UNIFIED_BUFFERED")
pytestmark = pytest.mark.skipif(
    not (CKPT and SETS),
    reason="PARAKEET_UNIFIED_CKPT and PARAKEET_UNIFIED_BUFFERED are not set",
)

NEMO_COMMIT = "fa60262c18fc7a41f70626ddc7c88ab05da1c644"
DECODING = {"strategy": "greedy_batch", "loop_labels": True, "max_symbols": 10}
REQUIRED_GEOMETRIES = {"70_7_7", "70_1_7", "70_2_7", "70_13_7", "70_13_13", "70_2_2"}
STATE_MAX_ABS = 1e-5


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sets() -> list[tuple[Path, Path]]:
    if not SETS:
        return []
    pairs = [item.split("=", 1) for item in SETS.split(":") if item]
    return [(Path(clips), Path(ref)) for clips, ref in pairs]


def _cases() -> list[tuple[Path, Path, str, dict]]:
    cases = []
    for clips, ref in _sets():
        if not (ref / "meta.json").is_file():
            continue
        meta = json.loads((ref / "meta.json").read_text())
        manifest = json.loads((clips / "manifest.json").read_text())["clips"]
        for geometry in meta["geometries"]:
            if geometry.endswith("_0"):
                continue
            cases += [(clips, ref, geometry, clip) for clip in manifest]
    return cases


def test_reference_sets_are_complete() -> None:
    sets = _sets()
    assert sets, "PARAKEET_UNIFIED_BUFFERED names no sets"
    checkpoint = _sha256(CKPT)
    for clips, ref in sets:
        meta = json.loads((ref / "meta.json").read_text())
        manifest = clips / "manifest.json"
        ids = [c["id"] for c in json.loads(manifest.read_text())["clips"]]
        assert meta["clip_ids"] == ids
        assert meta["manifest_sha256"] == _sha256(manifest)
        assert meta["checkpoint_sha256"] == checkpoint
        assert meta["nemo_commit"] == NEMO_COMMIT
        assert meta["decoding"] == DECODING
        assert (meta["device"], meta["dtype"], meta["batch_size"]) == (
            "cpu",
            "float32",
            1,
        )
        assert REQUIRED_GEOMETRIES <= set(meta["geometries"])
        for geometry in meta["geometries"]:
            assert sorted(p.stem for p in (ref / geometry).glob("*.pt")) == sorted(ids)


@pytest.fixture(scope="module")
def model():
    from vllm_nemotron_asr_streaming.parakeet_unified.model import (
        ParakeetUnifiedOffline,
    )

    return ParakeetUnifiedOffline.from_nemo(CKPT)


@pytest.mark.parametrize(
    "clips,ref,geometry,clip",
    _cases(),
    ids=lambda v: v["id"] if isinstance(v, dict) else str(v).rsplit("/", 1)[-1],
)
def test_buffered_parity(model, clips, ref, geometry, clip) -> None:
    from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B

    wav = clips / f"{clip['id']}.wav"
    assert _sha256(wav) == clip["sha256"]
    expected = torch.load(ref / geometry / f"{clip['id']}.pt", weights_only=True)
    samples, rate = soundfile.read(wav, dtype="float32")
    assert rate == 16000
    audio = torch.from_numpy(samples)
    g = B.admit_geometry(model.cfg, B.Geometry(*map(int, geometry.split("_"))))
    layout = B.build_state_layout(model.cfg)
    page = torch.zeros(layout.page_size_bytes, dtype=torch.uint8)
    B.initialize_page(page, layout)
    views = B.page_views(page, layout)

    frames = B.frame_file(audio.numel(), g)
    assert len(frames) == len(expected["calls"])
    ids, worst = [], 0.0
    for (start, end, final), want in zip(frames, expected["calls"], strict=True):
        got = B.buffered_call(model, g, views, audio[start:end], final=final)
        assert (got.added, got.final) == (want["added"], want["final"])
        assert (got.n_enc, got.trim, got.n_decode) == (
            want["n_enc"],
            want["trim"],
            want["n_decode"],
        )
        assert got.labels == want["labels"]
        # Window counters and length, sample-accurate (for R > 0 NeMo's scalar
        # and per-row counters agree).
        assert got.context == tuple(want["scalar_ctx"]) == tuple(want["row_ctx"])
        assert int(views["counters"][B.RING_SAMPLES]) == want["ring"]
        ids += got.labels

        # OR-5: rebuild NeMo's post-label state from the page.
        state = want["state"]
        last = views["last_label"].clone()
        pred_out, (h, c) = model.predictor.step(
            last, (views["pred_h"].unsqueeze(1), views["pred_c"].unsqueeze(1))
        )
        # NeMo carries the predictor output already projected into the joint.
        projection = model.joint.pred(pred_out).reshape(state["pred_out"].shape)
        assert int(last[0]) == state["label"]
        assert int(views["counters"][B.DECODED_FRAMES]) == state["decoded"]
        pairs = ((h, state["h"]), (c, state["c"]), (projection, state["pred_out"]))
        for mine, theirs in pairs:
            assert torch.isfinite(mine).all()
            torch.testing.assert_close(mine, theirs, rtol=0, atol=STATE_MAX_ABS)
            worst = max(worst, (mine - theirs).abs().max().item())
    print(
        f"BUFFERED {geometry} {clip['id']} calls={len(frames)} state_maxabs={worst:.2e}"
    )
    assert ids == expected["ids"]


def _exact_boundary_cases() -> list[tuple[Path, Path, dict]]:
    cases = []
    for clips, ref in _sets():
        if not (ref / "70_7_7").is_dir():
            continue
        manifest = json.loads((clips / "manifest.json").read_text())["clips"]
        cases += [(clips, ref, c) for c in manifest if c["id"] == "edge-exact-boundary"]
    return cases


@pytest.mark.parametrize("clips,ref,clip", _exact_boundary_cases())
def test_live_end_on_an_exact_boundary(model, clips, ref, clip) -> None:
    """OR-7b on the checkpoint at (70, 7, 7): a live stream that ends on a call
    boundary sends every full chunk non-final, then an empty final call. That
    call decodes exactly R frames, the same labels as decoding the stored
    window's last R frames from the stored decoder state, and the live tokens
    equal NeMo's file framing, which decodes the right context in the last full
    call. For R > 0 the two cannot differ: both decode the same window's
    encoder output, split at a frame boundary."""
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import DecodeState
    from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B

    samples, _ = soundfile.read(clips / f"{clip['id']}.wav", dtype="float32")
    audio = torch.from_numpy(samples)
    g = B.Geometry(70, 7, 7)
    assert (audio.numel() - g.first_call_samples) % g.chunk_samples == 0
    layout = B.build_state_layout(model.cfg)
    page = torch.zeros(layout.page_size_bytes, dtype=torch.uint8)
    B.initialize_page(page, layout)
    views = B.page_views(page, layout)
    packer = B.LivePacker(g)
    ids = []
    for piece in torch.split(audio, 5000):
        for call in packer.push(piece):
            ids += B.buffered_call(model, g, views, call, final=False).labels

    stored = {name: view.clone() for name, view in views.items()}
    n = int(stored["counters"][B.RING_SAMPLES])
    left = int(stored["counters"][B.LEFT_SAMPLES])
    feats, n_mel = model.featurizer(stored["audio_window"][:n][None], torch.tensor([n]))
    enc, n_enc = model.encoder(feats, n_mel, g.as_context())
    start = (left + g.chunk_samples) // B.SAMPLES_PER_FRAME
    continuation, _ = model.decode(
        enc[0, :, start : int(n_enc[0])].transpose(0, 1),
        DecodeState(
            h=stored["pred_h"].unsqueeze(1),
            c=stored["pred_c"].unsqueeze(1),
            last_label=stored["last_label"],
        ),
    )

    drain = B.buffered_call(model, g, views, packer.finish(), final=True)
    assert drain.added == 0 and drain.n_decode == g.right
    assert int(views["counters"][B.DECODED_FRAMES]) == (
        int(stored["counters"][B.DECODED_FRAMES]) + g.right
    )
    assert drain.labels == continuation
    expected = torch.load(ref / "70_7_7" / f"{clip['id']}.pt", weights_only=True)
    assert ids + drain.labels == expected["ids"]
