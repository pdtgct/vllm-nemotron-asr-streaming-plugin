# SPDX-License-Identifier: Apache-2.0
"""NeMo's cache-aware inference pipeline as the frontend's reference.

The reference is public NeMo's cache-aware streaming RNN-T inference pipeline
(``nemo.collections.asr.inference``, the defaults of
``examples/asr/conf/asr_streaming_inference/cache_aware_rnnt.yaml``) at NeMo
commit ``981fd4e0d2``. This module holds three things:

- the test streams: deterministic synthetic audio per geometry, built from
  integer arithmetic so every platform produces the same ``float32`` samples;
- :func:`plugin_steps`, which drives the plugin's frontend and encoder-input
  assembly over those streams the way the session packs them (regular units of
  one chunk, then one final tail, possibly empty), all streams of a geometry in
  one batch, each starting one step after the previous one so that steps mix
  first, continuing and final rows;
- :func:`capture`, NeMo only: it runs the pipeline over the same streams and
  records, per pipeline step, the signal the featurizer passes to
  ``torch.stft``, the encoder input the pipeline passes to the model (its
  feature buffer and valid length), the pre-encode drop, whether the step
  keeps all outputs, and the encoder's output length. ``python -m
  support.inference_pipeline`` writes the committed goldens from it, or with
  ``--check`` compares the plugin against it tensor by tensor. Nothing here
  imports NeMo unless :func:`capture` runs.

The pipeline builds its own preprocessor from the checkpoint configuration, so
its filterbank comes from librosa; the capture installs the plugin's
synthesized filterbank and window into that preprocessor instead, so that the
comparison covers the frontend's computation and not the provenance of those
buffers. The pipeline's language prompt does not reach the encoder input, so
the capture needs no prompt handling.

CPU ``torch.stft`` differs between torch releases in the last bits (2.14 and
2.15 differ by up to about 6e-6 on unit-variance input), so the encoder input is
bitwise reproducible only under the torch release that captured it. The
goldens therefore record that release and hold, per step, three things: the
digest of the ``torch.stft`` input, which every release reproduces bitwise
(it involves only the window gather, pre-emphasis and the time mask); the
digest of the encoder input, compared bitwise under the capturing release; and
three ``float64`` moments of the encoder input, compared within a relative
``1e-6`` under any other release. A live run compares tensors bitwise under the
running release.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

GEOMETRIES = (0, 1, 3, 6, 13)
HOP = 160
SUBSAMPLING = 8
#: NeMo's ``drop_extra_pre_encoded`` on every pipeline step.
DROP = 2
NEMO_COMMIT = "981fd4e0d2"
GOLDENS = (
    Path(__file__).resolve().parents[1]
    / "registration"
    / "data"
    / "frontend_inference_pipeline_goldens.json"
)
#: The real samples of the padded unit in the ``padded`` case.
PADDED_REAL = 700
#: Relative tolerance of the encoder-input moments across torch releases.
MOMENT_RTOL = 1e-6


def chunk_samples(lookahead: int) -> int:
    return HOP * SUBSAMPLING * (lookahead + 1)


def synthetic(n: int, seed: int, *, gaps: bool = False) -> np.ndarray:
    """``n`` deterministic samples: two integer triangle waves under a
    stepped envelope plus hashed noise, scaled by ``2**-17`` (every value is
    an integer below ``2**24`` before scaling, so the ``float32`` result is
    exact on every platform). With ``gaps``, every third 3,000-sample
    stretch is digital silence. The signal is loud from sample 0."""
    t = np.arange(n, dtype=np.int64)
    h = (t * 2654435761 + seed * 40503) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 2246822519) & 0xFFFFFFFF
    noise = (h >> 20) - 2048
    tri1 = np.abs(2 * (t % 146) - 146) - 73
    tri2 = np.abs(2 * ((t + seed) % 46) - 46) - 23
    envelope = 1 + ((t // 800 + seed) % 4)
    v = ((300 * tri1 + 400 * tri2) * envelope) // 4 + 2 * noise
    if gaps:
        v = np.where((t // 3000) % 3 == 2, 0, v)
    return (v.astype(np.float64) / 2**17).astype(np.float32)


def cases(lookahead: int) -> dict[str, np.ndarray]:
    """The streams of one geometry, by name (design T1's cases):

    - ``short``: shorter than one chunk;
    - ``boundary``: exactly two chunks, so the stream ends on a chunk
      boundary;
    - ``start_r{159,160,319,320}``: a final residual of that many samples at
      stream start (the whole stream);
    - ``after_r{159,160,319,320}``: the same residual after two chunks;
    - ``open_loud``: three chunks and 1,000 samples, loud from sample 0 (the
      prefix fill is visible only when the first window is not silent);
    - ``padded``: a chunk, then a unit of ``PADDED_REAL`` real samples padded
      with zeros to one chunk, as a forced end of utterance sends it, then a
      chunk and a 500-sample final;
    - ``gapped``: four chunks and 2,345 samples with stretches of digital
      silence.
    """
    u = chunk_samples(lookahead)
    seed = 17 + lookahead
    out = {
        "short": synthetic(u // 2 + 37, seed),
        "boundary": synthetic(2 * u, seed + 1),
    }
    for r in (159, 160, 319, 320):
        out[f"start_r{r}"] = synthetic(r, seed + r)
        out[f"after_r{r}"] = synthetic(2 * u + r, seed + 2 * r)
    out["open_loud"] = synthetic(3 * u + 1000, seed + 3)
    real = synthetic(u + PADDED_REAL + u + 500, seed + 4)
    padded = np.concatenate(
        [
            real[:u],
            real[u : u + PADDED_REAL],
            np.zeros(u - PADDED_REAL, dtype=np.float32),
            real[u + PADDED_REAL :],
        ]
    )
    out["padded"] = padded
    out["gapped"] = synthetic(4 * u + 2345, seed + 5, gaps=True)
    return out


def pipeline_step_count(n: int, lookahead: int) -> int:
    """The pipeline's steps for ``n`` samples: one per started chunk."""
    u = chunk_samples(lookahead)
    return -(-n // u)


def digest(t: Any) -> str:
    """``sha256`` of a tensor's contiguous ``float32`` bytes."""
    import torch

    data = t.detach().to(torch.float32).contiguous().numpy().tobytes()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def moments(t: Any) -> list[float]:
    """``float64`` sum of a ``(rows, cols)`` tensor, and its sums weighted by
    column and by row index (both from 1), which a moved column or row
    changes."""
    import torch

    x = t.detach().to(torch.float64)
    cols = torch.arange(1, x.shape[-1] + 1, dtype=torch.float64)
    rows = torch.arange(1, x.shape[-2] + 1, dtype=torch.float64).view(-1, 1)
    return [float(x.sum()), float((x * cols).sum()), float((x * rows).sum())]


class StftSpy:
    """Records the input of every ``torch.stft`` call while active."""

    def __init__(self) -> None:
        self.inputs: list[Any] = []

    def __enter__(self) -> StftSpy:
        import torch

        self._torch = torch
        self._real = torch.stft

        def stft(x, *args, **kwargs):
            self.inputs.append(x.detach().clone())
            return self._real(x, *args, **kwargs)

        torch.stft = stft
        return self

    def __exit__(self, *exc: object) -> None:
        self._torch.stft = self._real


# --------------------------------------------------------------------- plugin


def plugin_steps(
    lookahead: int,
    streams: dict[str, np.ndarray],
    *,
    featurizer: Any,
    output_lengths: Callable[[Any], Any],
) -> tuple[dict[str, list[dict[str, Any]]], list[list[str]]]:
    """Drive the plugin's frontend over ``streams`` in one staggered batch.

    Each stream is packed as the session packs it: ``n // U`` regular units of
    ``U`` samples, then one final tail of ``n % U`` samples (possibly none).
    Stream ``i`` starts at step ``i``. Returns, per stream, one record per
    unit (``stft``, the row's ``torch.stft`` input; ``mel`` ``(n_mels, P + C)``;
    ``mel_len``, ``drop``, ``final``, ``enc_len``, ``status``) and, per
    step, the phase of every row in it (``first``, ``continuing`` or
    ``final``).
    """
    import torch

    from vllm_nemotron_asr_streaming.nemotron_asr import frontend
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        pre_encode_prefix_frames,
    )

    cadence = SUBSAMPLING * (lookahead + 1)
    u = cadence * HOP
    prefix_frames = pre_encode_prefix_frames(lookahead)
    names = list(streams)
    units: dict[str, list[tuple[np.ndarray, bool]]] = {}
    for name in names:
        x = streams[name]
        k = len(x) // u
        seq = [(x[i * u : (i + 1) * u], False) for i in range(k)]
        seq.append((x[k * u :], True))
        units[name] = seq
    rows = len(names)
    n_mels = int(featurizer.fb.shape[0])
    raw_tail = torch.zeros(rows, HOP)
    mel_tail = torch.zeros(rows, n_mels, frontend.MEL_TAIL_FRAMES)
    counters = torch.zeros(rows, 8, dtype=torch.long)
    records: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    phases: list[list[str]] = []
    steps = max(i + len(units[name]) for i, name in enumerate(names))
    for step in range(steps):
        active = [b for b, name in enumerate(names) if 0 <= step - b < len(units[name])]
        if not active:
            continue
        idx = torch.tensor(active)
        samples = torch.zeros(len(active), u)
        valid = torch.zeros(len(active), dtype=torch.long)
        final = torch.zeros(len(active), dtype=torch.bool)
        seq = torch.zeros(len(active), dtype=torch.long)
        phase = []
        for r, b in enumerate(active):
            k = step - b
            chunk, is_final = units[names[b]][k]
            samples[r, : len(chunk)] = torch.from_numpy(chunk)
            valid[r] = len(chunk)
            final[r] = is_final
            seq[r] = k
            phase.append("final" if is_final else ("first" if k == 0 else "continuing"))
        phases.append(phase)
        st_raw = raw_tail.index_select(0, idx)
        st_mel = mel_tail.index_select(0, idx)
        st_ctr = counters.index_select(0, idx)
        prefix = st_mel.clone()
        prefix_len = st_ctr[:, frontend.CTR_MEL_TAIL_LENGTH].clone()
        with StftSpy() as spy:
            new, counts, status = frontend.advance_frontend(
                featurizer,
                samples,
                valid,
                final,
                (seq + 1) * cadence,
                raw_tail=st_raw,
                mel_tail=st_mel,
                counters=st_ctr,
                cadence_frames=cadence,
                pad_frames=cadence,
            )
        assert len(spy.inputs) == 1, "the frontend calls torch.stft once a step"
        stft_input = spy.inputs[0]
        mel, mel_len = frontend.assemble_encoder_input(
            prefix,
            prefix_len,
            new,
            counts,
            prefix_frames=prefix_frames,
            cadence_frames=cadence,
        )
        enc_len = torch.where(
            counts > 0,
            torch.clamp(output_lengths(mel_len) - DROP, min=0),
            torch.zeros_like(counts),
        )
        raw_tail.index_copy_(0, idx, st_raw)
        mel_tail.index_copy_(0, idx, st_mel)
        counters.index_copy_(0, idx, st_ctr)
        for r, b in enumerate(active):
            records[names[b]].append(
                {
                    "stft": stft_input[r].clone(),
                    "mel": mel[r].clone(),
                    "mel_len": int(mel_len[r]),
                    "drop": DROP,
                    "final": bool(final[r]),
                    "enc_len": int(enc_len[r]),
                    "status": int(status[r]),
                }
            )
    return records, phases


# ----------------------------------------------------------------------- NeMo


def _build_pipeline(nemo_root: Path, model: str, lookahead: int):
    from nemo.collections.asr.inference.factory.pipeline_builder import (
        PipelineBuilder,
    )
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(
        nemo_root / "examples/asr/conf/asr_streaming_inference/cache_aware_rnnt.yaml"
    )
    cfg.asr.model_name = model
    cfg.asr.device = "cpu"
    cfg.asr.compute_dtype = "float32"
    cfg.asr.use_amp = False
    cfg.asr.decoding.greedy.use_cuda_graph_decoder = False
    cfg.streaming.att_context_size = [56, lookahead]
    cfg.streaming.batch_size = 1
    cfg.streaming.num_slots = 1
    cfg.enable_itn = False
    cfg.enable_nmt = False
    cfg.matmul_precision = "highest"
    cfg.log_level = 30
    return PipelineBuilder.build_pipeline(cfg)


def capture(
    nemo_root: Path,
    model: str,
    lookaheads: tuple[int, ...] = GEOMETRIES,
) -> dict[int, dict[str, list[dict[str, Any]]]]:
    """Run the pipeline over every case; return, per geometry and case, one
    record per pipeline step (``stft``, the featurizer's ``torch.stft`` input;
    ``signal`` ``(n_mels, width)``; ``length``, ``drop``, ``keep_all``,
    ``enc_len``)."""
    import torch
    from nemo.collections.asr.inference.model_wrappers import (
        cache_aware_rnnt_inference_wrapper as wrapper,
    )
    from nemo.collections.asr.inference.streaming.framing import mono_stream
    from nemo.collections.asr.inference.streaming.framing.request_options import (
        ASRRequestOptions,
    )

    from vllm_nemotron_asr_streaming.nemotron_asr.featurizer import (
        synthesize_card_featurizer_buffers,
    )

    audio: dict[str, Any] = {}
    original_read = mono_stream.read_audio
    original_step = wrapper.CacheAwareRNNTInferenceWrapper.execute_step
    log: list[dict[str, Any]] = []
    spy = StftSpy()

    def read_audio(path, target_sr, mono=True):
        if path in audio:
            return audio[path]
        return original_read(path, target_sr, mono)

    def execute_step(self, processed_signal, processed_signal_length, *args, **kwargs):
        drop = kwargs.get("drop_extra_pre_encoded", args[2] if len(args) > 2 else None)
        keep_all = kwargs.get("keep_all_outputs", args[3] if len(args) > 3 else None)
        if len(spy.inputs) != 1 or spy.inputs[0].shape[0] != 1:
            raise RuntimeError("expected one single-row torch.stft call per step")
        rec = {
            "stft": spy.inputs[0][0],
            "signal": processed_signal[0].detach().clone(),
            "length": int(processed_signal_length[0]),
            "drop": int(drop),
            "keep_all": bool(keep_all),
        }
        encoder = self.asr_model.encoder
        inner = encoder.cache_aware_stream_step

        def stream_step(*a, **k):
            out = inner(*a, **k)
            rec["enc_len"] = int(out[1][0])
            return out

        encoder.cache_aware_stream_step = stream_step
        try:
            result = original_step(
                self, processed_signal, processed_signal_length, *args, **kwargs
            )
        finally:
            encoder.cache_aware_stream_step = inner
        log.append(rec)
        spy.inputs.clear()
        return result

    mono_stream.read_audio = read_audio
    wrapper.CacheAwareRNNTInferenceWrapper.execute_step = execute_step
    out: dict[int, dict[str, list[dict[str, Any]]]] = {}
    try:
        for la in lookaheads:
            pipe = _build_pipeline(nemo_root, model, la)
            fb, window = synthesize_card_featurizer_buffers(n_mels=128)
            feat = pipe.bufferer.preprocessor.featurizer
            with torch.no_grad():
                feat.fb.copy_(fb.view_as(feat.fb))
                feat.window.copy_(window)
            out[la] = {}
            for name, x in cases(la).items():
                key = f"synthetic://la{la}/{name}"
                audio[key] = torch.from_numpy(x.copy())
                log.clear()
                spy.inputs.clear()
                with spy:
                    pipe.run([key], options=[ASRRequestOptions(language_code="en-US")])
                out[la][name] = list(log)
    finally:
        mono_stream.read_audio = original_read
        wrapper.CacheAwareRNNTInferenceWrapper.execute_step = original_step
    return out


def golden_record(captured: dict[int, dict[str, list[dict[str, Any]]]]) -> dict:
    import torch

    geometries = {}
    for la, by_case in captured.items():
        width = None
        recs = {}
        for name, steps in by_case.items():
            recs[name] = [
                {
                    "stft_digest": digest(s["stft"]),
                    "digest": digest(s["signal"]),
                    "moments": moments(s["signal"]),
                    "length": s["length"],
                    "drop": s["drop"],
                    "keep_all": s["keep_all"],
                    "enc_len": s["enc_len"],
                }
                for s in steps
            ]
            width = int(steps[0]["signal"].shape[-1])
        geometries[str(la)] = {"width": width, "cases": recs}
    return {
        "reference": (
            "NeMo cache-aware RNN-T inference pipeline (cache_aware_rnnt.yaml, "
            "CPU fp32, batch 1)"
        ),
        "nemo_commit": NEMO_COMMIT,
        "torch": torch.__version__,
        "featurizer_buffers": (
            "the plugin's synthesize_card_featurizer_buffers(n_mels=128), "
            "installed into the pipeline's preprocessor"
        ),
        "streams": "tests/support/inference_pipeline.py cases()",
        "geometries": geometries,
    }


def _plugin(lookahead: int):
    import torch

    from vllm_nemotron_asr_streaming.nemotron_asr.featurizer import (
        MelFeaturizer,
        synthesize_card_featurizer_buffers,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        pre_encode_prefix_frames,
    )
    from vllm_nemotron_asr_streaming.session.timebase import FrameGeometry

    fb, window = synthesize_card_featurizer_buffers(n_mels=128)
    feat = MelFeaturizer(filterbank=fb, window=window)
    geometry = FrameGeometry(
        right_context=lookahead, prefix_frames=pre_encode_prefix_frames(lookahead)
    )

    def output_lengths(lengths):
        return torch.tensor([geometry.pre_encode_length(int(v)) for v in lengths])

    return plugin_steps(
        lookahead, cases(lookahead), featurizer=feat, output_lengths=output_lengths
    )[0]


def compare(
    lookahead: int,
    plugin: dict[str, list[dict[str, Any]]],
    reference: dict[str, list[dict[str, Any]]],
    *,
    tensors: bool,
    bitwise: bool = True,
) -> list[str]:
    """Differences between the plugin's units and the pipeline's steps of one
    geometry. ``reference`` holds captured records (``tensors``) or golden
    records. ``bitwise`` false compares golden encoder inputs by their moments
    (another torch release); ``torch.stft`` inputs are always compared
    bitwise. A stream that ends on a chunk boundary has one more plugin unit,
    an empty final tail, which must yield no encoder frame."""
    import torch

    problems = []
    u = chunk_samples(lookahead)
    for name, ref_steps in reference.items():
        got = plugin[name]
        n = len(cases(lookahead)[name])
        if n % u == 0:
            extra = got[-1]
            if not (extra["final"] and extra["enc_len"] == 0):
                problems.append(f"la{lookahead} {name}: empty final {extra}")
            got = got[:-1]
        if len(got) != len(ref_steps):
            problems.append(
                f"la{lookahead} {name}: {len(got)} units vs {len(ref_steps)} steps"
            )
            continue
        for k, (p, r) in enumerate(zip(got, ref_steps)):
            where = f"la{lookahead} {name} step {k}"
            if p["status"]:
                problems.append(f"{where}: status {p['status']}")
            if tensors:
                if not torch.equal(p["stft"], r["stft"]):
                    problems.append(f"{where}: torch.stft input differs")
                if p["mel"].shape != r["signal"].shape:
                    problems.append(
                        f"{where}: width {tuple(p['mel'].shape)} vs "
                        f"{tuple(r['signal'].shape)}"
                    )
                elif not torch.equal(p["mel"], r["signal"]):
                    diff = (p["mel"] - r["signal"]).abs()
                    cols = sorted({int(c) for c in diff.nonzero()[:, 1].tolist()})
                    problems.append(
                        f"{where}: encoder input differs, max {float(diff.max()):.3g} "
                        f"in columns {cols}"
                    )
            else:
                if digest(p["stft"]) != r["stft_digest"]:
                    problems.append(f"{where}: torch.stft input digest differs")
                if bitwise and digest(p["mel"]) != r["digest"]:
                    problems.append(f"{where}: encoder input digest differs")
                if not bitwise:
                    got_m = moments(p["mel"])
                    for a, b in zip(got_m, r["moments"]):
                        if abs(a - b) > MOMENT_RTOL * max(abs(b), 1.0):
                            problems.append(
                                f"{where}: encoder input moments {got_m} vs "
                                f"{r['moments']}"
                            )
                            break
            for key, ref_key in (("mel_len", "length"), ("drop", "drop")):
                if p[key] != r[ref_key]:
                    problems.append(f"{where}: {key} {p[key]} vs {r[ref_key]}")
            if p["enc_len"] != r["enc_len"]:
                problems.append(f"{where}: enc_len {p['enc_len']} vs {r['enc_len']}")
            last = k == len(ref_steps) - 1
            if r["keep_all"] != last:
                problems.append(f"{where}: pipeline keep_all {r['keep_all']}")
            if p["final"] != (last and n % u != 0):
                problems.append(f"{where}: plugin final {p['final']}")
    return problems


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nemo-root", required=True, type=Path)
    ap.add_argument("--model", required=True, help="the checkpoint's .nemo file")
    ap.add_argument("--lookaheads", default=",".join(map(str, GEOMETRIES)))
    ap.add_argument(
        "--check",
        action="store_true",
        help="compare the plugin with a live run instead of writing goldens",
    )
    args = ap.parse_args(argv)
    lookaheads = tuple(int(v) for v in args.lookaheads.split(","))
    captured = capture(args.nemo_root, args.model, lookaheads)
    if args.check:
        failures = []
        for la in lookaheads:
            failures += compare(la, _plugin(la), captured[la], tensors=True)
            steps = sum(len(v) for v in captured[la].values())
            print(f"la{la}: {len(captured[la])} cases, {steps} pipeline steps")
        print("\n".join(failures) or "plugin equals the pipeline bitwise")
        return 1 if failures else 0
    record = golden_record(captured)
    GOLDENS.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"wrote {GOLDENS}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
