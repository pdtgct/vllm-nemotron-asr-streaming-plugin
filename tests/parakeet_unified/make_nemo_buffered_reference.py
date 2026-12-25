# SPDX-License-Identifier: Apache-2.0
"""Write NeMo buffered-streaming references (a dev tool, not a test).

Imports NeMo, which the plugin never does. For each geometry ``L_C_R`` (encoder
frames) and each clip of a manifest, it runs NeMo's buffered RNN-T streaming
loop on that clip alone, at batch 1 on CPU in fp32, as
``examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py``
does with ``att_context_size_as_chunk=true`` and ``simulated=false``: a fresh
model per geometry, the attention context set to ``[L, C, R]``, NeMo's
``StreamingBatchedAudioBuffer`` and its label-looping decoder carrying state
across calls. It saves ``<out>/<L>_<C>_<R>/<id>.pt``: the token ids and, per
call, the samples added, the final flags, both context counters (in samples),
the encoder length, the frames trimmed and decoded, the labels emitted and the
carried decoder state. ``<out>/meta.json`` records what the references depend
on.

    python make_nemo_buffered_reference.py CKPT MANIFEST OUT 70_7_7 70_13_13 ...
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import soundfile
import torch

DECODING = {"strategy": "greedy_batch", "loop_labels": True, "max_symbols": 10}
SAMPLES_PER_FRAME = 1280  # 10 ms hop x subsampling 8 at 16 kHz


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_dict(state) -> dict:
    h, c = state.predictor_states
    return {
        "h": h.clone(),
        "c": c.clone(),
        "pred_out": state.predictor_outputs.clone(),
        "label": int(state.labels[0]),
        "decoded": int(state.decoded_lengths[0]),
    }


def load_model(ckpt: str, geometry: tuple[int, int, int]):
    import nemo.collections.asr as nemo_asr
    from omegaconf import open_dict

    model = nemo_asr.models.ASRModel.restore_from(ckpt, map_location="cpu")
    decoding = copy.deepcopy(model.cfg.decoding)
    with open_dict(decoding):
        decoding.strategy = DECODING["strategy"]
        decoding.greedy.loop_labels = DECODING["loop_labels"]
        decoding.greedy.max_symbols = DECODING["max_symbols"]
        decoding.greedy.preserve_alignments = False
        decoding.fused_batch_size = -1
    model.change_decoding_strategy(decoding, verbose=False)
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    model.encoder.set_default_att_context_size(att_context_size=list(geometry))
    model.freeze()
    model.eval()
    assert next(model.parameters()).device.type == "cpu"
    return model


@torch.no_grad()
def stream_clip(model, samples: torch.Tensor, geometry: tuple[int, int, int]):
    from nemo.collections.asr.parts.utils.streaming_utils import (
        ContextSize,
        StreamingBatchedAudioBuffer,
    )

    left, chunk, right = (f * SAMPLES_PER_FRAME for f in geometry)
    context = ContextSize(left=left, chunk=chunk, right=right)
    computer = model.decoding.decoding.decoding_computer
    audio = samples[None]
    lengths = torch.tensor([audio.shape[1]])
    n = audio.shape[1]
    buffer = StreamingBatchedAudioBuffer(
        batch_size=1, context_samples=context, dtype=audio.dtype, device="cpu"
    )
    rest = lengths.clone()
    left_sample, right_sample = 0, min(chunk + right, n)
    hyps, state, calls = None, None, []
    while left_sample < n:
        chunk_length = min(right_sample, n) - left_sample
        last_batch = chunk_length >= rest
        last = right_sample >= n
        added = torch.where(last_batch, rest, torch.full_like(rest, chunk_length))
        buffer.add_audio_batch_(
            audio[:, left_sample:right_sample],
            audio_lengths=added,
            is_last_chunk=last,
            is_last_chunk_batch=last_batch,
        )
        enc, enc_len = model(
            input_signal=buffer.samples,
            input_signal_length=buffer.context_size_batch.total(),
        )
        enc = enc.transpose(1, 2)
        ctx = buffer.context_size.subsample(factor=SAMPLES_PER_FRAME)
        ctx_b = buffer.context_size_batch.subsample(factor=SAMPLES_PER_FRAME)
        enc = enc[:, ctx.left :]
        n_decode = torch.where(last_batch, enc_len - ctx_b.left, ctx_b.chunk)
        chunk_hyps, state = computer(x=enc, out_len=n_decode, prev_batched_state=state)
        count = int(chunk_hyps.current_lengths[0])
        emitted = chunk_hyps.transcript[0, :count]
        # Each label's frame, from the hypothesis' timestamps: relative to
        # the call's first decoded frame.
        emitted_frames = chunk_hyps.timestamps[0, :count]
        if hyps is None:
            hyps = chunk_hyps
        else:
            hyps.merge_(chunk_hyps)
        cs, cb = buffer.context_size, buffer.context_size_batch
        calls.append(
            {
                "added": int(added[0]),
                "final": bool(last),
                "final_row": bool(last_batch[0]),
                "ring": int(buffer.samples.shape[1]),
                "scalar_ctx": (cs.left, cs.chunk, cs.right),
                "row_ctx": (int(cb.left[0]), int(cb.chunk[0]), int(cb.right[0])),
                "n_enc": int(enc_len[0]),
                "trim": int(ctx.left),
                "n_decode": int(n_decode[0]),
                "labels": [int(t) for t in emitted],
                "frames": [int(t) for t in emitted_frames],
                "state": _state_dict(state),
            }
        )
        rest -= added
        left_sample = right_sample
        right_sample = min(right_sample + chunk, n)
    ids = [int(t) for t in hyps.transcript[0, : int(hyps.current_lengths[0])]]
    return ids, calls


def main(ckpt: str, manifest: str, out: str, *geometries: str) -> None:
    import nemo

    nemo_commit = subprocess.check_output(
        ["git", "-C", str(Path(nemo.__file__).parent), "rev-parse", "HEAD"], text=True
    ).strip()
    clips = json.loads(Path(manifest).read_text())["clips"]
    for name in geometries:
        geometry = tuple(int(v) for v in name.split("_"))
        model = load_model(ckpt, geometry)  # fresh per geometry: the context mutates
        target = Path(out) / name
        target.mkdir(parents=True, exist_ok=True)
        for clip in clips:
            assert sha256(clip["path"]) == clip["sha256"], f"{clip['id']} digest"
            samples, rate = soundfile.read(clip["path"], dtype="float32")
            assert rate == 16000
            ids, calls = stream_clip(model, torch.from_numpy(samples), geometry)
            torch.save({"ids": ids, "calls": calls}, target / f"{clip['id']}.pt")
            print(name, clip["id"], len(calls), len(ids), flush=True)
    meta = {
        "checkpoint_sha256": sha256(ckpt),
        "nemo_commit": nemo_commit,
        "decoding": DECODING,
        "device": "cpu",
        "dtype": "float32",
        "batch_size": 1,
        "manifest_sha256": sha256(manifest),
        "clip_ids": [clip["id"] for clip in clips],
        "geometries": list(geometries),
    }
    (Path(out) / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
