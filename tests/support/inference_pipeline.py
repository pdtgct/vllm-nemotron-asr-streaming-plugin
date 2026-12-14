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
  support.inference_pipeline`` merges a capture into the committed goldens
  (``--tensors`` also writes the tensor fixture from it), or with ``--check``
  compares the plugin against it tensor by tensor. Nothing here imports NeMo
  unless :func:`capture` runs.

The pipeline runs unmodified: it builds its own preprocessor from the
checkpoint configuration (librosa's slaney filterbank and
``torch.hann_window(400, periodic=False)``), and the capture asserts that those
buffers equal the plugin's synthesized buffers bitwise. The pipeline's language
prompt does not reach the encoder input, so the capture needs no prompt
handling. The capture also verifies its provenance: the imported ``nemo``
package must come from the given checkout, whose ``HEAD`` must be
``NEMO_COMMIT``; the goldens record the full commit, the configuration and
checkpoint digests, and the torch, librosa and machine of each capture.

CPU ``torch.stft`` and ``torch.hann_window`` differ between torch releases in
the last bits, so the encoder input is bitwise reproducible only under the
release (and machine) that captured it. The goldens therefore hold:

- per step, release-independent: the digest of the ``torch.stft`` input (the
  window gather, pre-emphasis and time mask, before the window is applied),
  the valid length, the drop, the keep-all flag and the encoder output length;
- per capture, keyed ``"<torch>/<machine>"``: the digest of every step's
  encoder input, compared bitwise when the running release and machine match;
- the encoder-input tensors of one capture (``TENSORS``, valid columns only),
  compared elementwise under any release within the goldens' measured
  cross-release tolerance; columns past the valid length must be exactly 0
  and prefix columns the reference fills with ``log(2**-24)`` must hold
  exactly that value.

A live run compares whole tensors bitwise under the running release.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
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
CONFIG = "examples/asr/conf/asr_streaming_inference/cache_aware_rnnt.yaml"
DATA = Path(__file__).resolve().parents[1] / "registration" / "data"
GOLDENS = DATA / "frontend_inference_pipeline_goldens.json"
TENSORS = DATA / "frontend_inference_pipeline_tensors.npz"
#: The real samples of the padded unit in the ``padded`` case.
PADDED_REAL = 700
#: ``log(2**-24)``, the pipeline's feature-buffer fill.
LOG_MEL_ZERO = -16.635532333438686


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


def release_key() -> str:
    """The key of the running torch release and machine in the goldens."""
    import torch

    return f"{torch.__version__}/{platform.machine()}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def provenance(nemo_root: Path, model: str) -> dict[str, Any]:
    """Verify that the imported NeMo is the pinned checkout and describe the
    reference. Raises when the imported package or the checkout's commit is
    not the pinned one, or the checkout has changes to tracked files."""
    import librosa
    import nemo
    import torch

    root = nemo_root.resolve()
    source = Path(nemo.__file__).resolve()
    if root not in source.parents:
        raise RuntimeError(f"nemo imported from {source}, not from {root}")
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not head.startswith(NEMO_COMMIT):
        raise RuntimeError(f"NeMo checkout is at {head}, not {NEMO_COMMIT}")
    dirty = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise RuntimeError(f"NeMo checkout has changes to tracked files:\n{dirty}")
    checkpoint = Path(model)
    return {
        "nemo_commit": head,
        "config": CONFIG,
        "config_sha256": _sha256_file(root / CONFIG),
        "checkpoint": {
            "name": checkpoint.name,
            "sha256": _sha256_file(checkpoint),
        },
        "capture": {
            "torch": torch.__version__,
            "machine": platform.machine(),
            "librosa": librosa.__version__,
        },
    }


def capture(
    nemo_root: Path,
    model: str,
    lookaheads: tuple[int, ...] = GEOMETRIES,
) -> tuple[dict[int, dict[str, list[dict[str, Any]]]], dict[str, str]]:
    """Run the unmodified pipeline over every case. Returns, per geometry and
    case, one record per pipeline step (``stft``, the featurizer's
    ``torch.stft`` input; ``signal`` ``(n_mels, width)``; ``length``,
    ``drop``, ``keep_all``, ``enc_len``), and the digests of the pipeline's
    filterbank and window, which must equal the plugin's synthesized buffers
    bitwise."""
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
    buffers: dict[str, str] = {}
    try:
        for la in lookaheads:
            pipe = _build_pipeline(nemo_root, model, la)
            feat = pipe.bufferer.preprocessor.featurizer
            n_mels = int(feat.fb.shape[-2])
            fb, window = synthesize_card_featurizer_buffers(n_mels=n_mels)
            pipe_fb = feat.fb.detach().reshape(n_mels, -1)
            pipe_window = feat.window.detach()
            if not (torch.equal(pipe_fb, fb) and torch.equal(pipe_window, window)):
                raise RuntimeError(
                    "the pipeline's filterbank or window differs from the "
                    "plugin's synthesized buffers"
                )
            buffers = {
                "fb_sha256": digest(pipe_fb),
                "window_sha256": digest(pipe_window),
            }
            out[la] = {}
            for name, x in cases(la).items():
                key = f"synthetic://la{la}/{name}"
                audio[key] = torch.from_numpy(x.copy())
                log.clear()
                spy.inputs.clear()
                with spy:
                    pipe.run([key], options=[ASRRequestOptions(language_code="en-US")])
                for rec in log:
                    if bool((rec["signal"][:, rec["length"] :] != 0).any()):
                        raise RuntimeError(f"la{la} {name}: nonzero padding column")
                out[la][name] = list(log)
    finally:
        mono_stream.read_audio = original_read
        wrapper.CacheAwareRNNTInferenceWrapper.execute_step = original_step
    return out, buffers


def _steps_record(captured: dict[int, dict[str, list[dict[str, Any]]]]) -> dict:
    """The release-independent per-step records."""
    geometries = {}
    for la, by_case in captured.items():
        recs = {}
        width = None
        for name, steps in by_case.items():
            recs[name] = [
                {
                    "stft_digest": digest(s["stft"]),
                    "length": s["length"],
                    "drop": s["drop"],
                    "keep_all": s["keep_all"],
                    "enc_len": s["enc_len"],
                }
                for s in steps
            ]
            width = int(steps[0]["signal"].shape[-1])
        geometries[str(la)] = {"width": width, "cases": recs}
    return geometries


def merge_goldens(
    existing: dict | None,
    captured: dict[int, dict[str, list[dict[str, Any]]]],
    buffers: dict[str, str],
    prov: dict[str, Any],
) -> dict:
    """Add one capture to the goldens. Every release-independent field must
    equal the existing goldens'."""
    common = {
        "reference": (
            "NeMo cache-aware RNN-T inference pipeline, unmodified "
            f"({CONFIG}, CPU fp32, batch 1)"
        ),
        "nemo_commit": prov["nemo_commit"],
        "config": prov["config"],
        "config_sha256": prov["config_sha256"],
        "checkpoint": prov["checkpoint"],
        "fb_sha256": buffers["fb_sha256"],
        "streams": "tests/support/inference_pipeline.py cases()",
        "geometries": _steps_record(captured),
    }
    record = dict(existing or {})
    for key, value in common.items():
        if existing is not None and key in existing and existing[key] != value:
            raise RuntimeError(f"capture disagrees with the goldens on {key!r}")
        record[key] = value
    capture_key = f"{prov['capture']['torch']}/{prov['capture']['machine']}"
    record.setdefault("captures", {})[capture_key] = {
        **prov["capture"],
        "window_sha256": buffers["window_sha256"],
        "digests": {
            str(la): {
                name: [digest(s["signal"]) for s in steps]
                for name, steps in by_case.items()
            }
            for la, by_case in captured.items()
        },
    }
    return record


def write_tensors(
    path: Path, captured: dict[int, dict[str, list[dict[str, Any]]]]
) -> None:
    """Every step's encoder input, valid columns only (``la/case/step``)."""
    arrays = {
        f"{la}/{name}/{k}": s["signal"][:, : s["length"]].numpy()
        for la, by_case in captured.items()
        for name, steps in by_case.items()
        for k, s in enumerate(steps)
    }
    np.savez_compressed(path, **arrays)


def load_tensors(path: Path = TENSORS) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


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


def _align(
    lookahead: int,
    name: str,
    got: list[dict[str, Any]],
    n_ref: int,
    problems: list[str],
) -> list[dict[str, Any]] | None:
    """The plugin units that match the pipeline's steps: a stream that ends
    on a chunk boundary has one more plugin unit, an empty final tail, which
    must yield no encoder frame."""
    if len(cases(lookahead)[name]) % chunk_samples(lookahead) == 0:
        extra = got[-1]
        if not (extra["final"] and extra["enc_len"] == 0):
            problems.append(f"la{lookahead} {name}: empty final {extra['enc_len']}")
        got = got[:-1]
    if len(got) != n_ref:
        problems.append(f"la{lookahead} {name}: {len(got)} units vs {n_ref} steps")
        return None
    return got


def compare_steps(
    lookahead: int,
    plugin: dict[str, list[dict[str, Any]]],
    steps: dict[str, list[dict[str, Any]]],
) -> list[str]:
    """Release-independent checks against golden step records: the
    ``torch.stft`` input bitwise; lengths, drops, keep-all flags, encoder
    lengths and row status exactly."""
    problems: list[str] = []
    u = chunk_samples(lookahead)
    for name, ref_steps in steps.items():
        got = _align(lookahead, name, plugin[name], len(ref_steps), problems)
        if got is None:
            continue
        n = len(cases(lookahead)[name])
        for k, (p, r) in enumerate(zip(got, ref_steps)):
            where = f"la{lookahead} {name} step {k}"
            if p["status"]:
                problems.append(f"{where}: status {p['status']}")
            if digest(p["stft"]) != r["stft_digest"]:
                problems.append(f"{where}: torch.stft input digest differs")
            for key, ref_key in (
                ("mel_len", "length"),
                ("drop", "drop"),
                ("enc_len", "enc_len"),
            ):
                if p[key] != r[ref_key]:
                    problems.append(f"{where}: {key} {p[key]} vs {r[ref_key]}")
            last = k == len(ref_steps) - 1
            if r["keep_all"] != last:
                problems.append(f"{where}: pipeline keep_all {r['keep_all']}")
            if p["final"] != (last and n % u != 0):
                problems.append(f"{where}: plugin final {p['final']}")
    return problems


def compare_digests(
    lookahead: int,
    plugin: dict[str, list[dict[str, Any]]],
    digests: dict[str, list[str]],
) -> list[str]:
    """Every step's encoder input bitwise against one capture's digests."""
    problems: list[str] = []
    for name, ref in digests.items():
        got = _align(lookahead, name, plugin[name], len(ref), problems)
        if got is None:
            continue
        for k, (p, d) in enumerate(zip(got, ref)):
            if digest(p["mel"]) != d:
                problems.append(f"la{lookahead} {name} step {k}: digest differs")
    return problems


def compare_tensors(
    lookahead: int,
    plugin: dict[str, list[dict[str, Any]]],
    tensors: dict[str, np.ndarray],
    *,
    atol: float,
) -> tuple[list[str], float]:
    """Every step's encoder input elementwise against the reference tensors:
    valid columns within ``atol``, columns the reference fills with
    ``log(2**-24)`` exactly, columns past the valid length exactly 0, and no
    non-finite value anywhere (a NaN would otherwise compare as within
    ``atol``). Returns the problems and the largest difference seen."""
    problems: list[str] = []
    worst = 0.0
    by_case: dict[str, int] = {}
    for key in tensors:
        la, name, _ = key.split("/")
        if int(la) == lookahead:
            by_case[name] = by_case.get(name, 0) + 1
    for name, count in by_case.items():
        got = _align(lookahead, name, plugin[name], count, problems)
        if got is None:
            continue
        for k, p in enumerate(got):
            where = f"la{lookahead} {name} step {k}"
            ref = tensors[f"{lookahead}/{name}/{k}"]
            mel = p["mel"].numpy()
            n = ref.shape[1]
            if mel.shape[0] != ref.shape[0] or p["mel_len"] != n:
                problems.append(f"{where}: shape {mel.shape} vs valid {ref.shape}")
                continue
            if not np.isfinite(mel).all():
                problems.append(f"{where}: a non-finite value")
                continue
            if (mel[:, n:] != 0).any():
                problems.append(f"{where}: nonzero column past the valid length")
            filled = (ref == np.float32(LOG_MEL_ZERO)).all(axis=0)
            if (mel[:, :n][:, filled] != ref[:, filled]).any():
                problems.append(f"{where}: a log(2**-24) fill column differs")
            diff = float(np.abs(mel[:, :n].astype(np.float64) - ref).max())
            worst = max(worst, diff)
            if diff > atol:
                problems.append(f"{where}: max difference {diff:.3g} > {atol:.3g}")
    return problems, worst


def compare_live(
    lookahead: int,
    plugin: dict[str, list[dict[str, Any]]],
    captured: dict[str, list[dict[str, Any]]],
) -> list[str]:
    """Bitwise tensor comparison against a live capture, plus the step
    checks."""
    import torch

    problems = compare_steps(
        lookahead, plugin, _steps_record({lookahead: captured})[str(lookahead)]["cases"]
    )
    for name, ref_steps in captured.items():
        got = _align(lookahead, name, plugin[name], len(ref_steps), [])
        if got is None:
            continue
        for k, (p, r) in enumerate(zip(got, ref_steps)):
            where = f"la{lookahead} {name} step {k}"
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
    return problems


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nemo-root", required=True, type=Path)
    ap.add_argument("--model", required=True, help="the checkpoint's .nemo file")
    ap.add_argument("--lookaheads", default=",".join(map(str, GEOMETRIES)))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="compare the plugin with a live run instead of writing goldens",
    )
    mode.add_argument(
        "--tensors",
        type=Path,
        help="also write every step's encoder input to this .npz file",
    )
    args = ap.parse_args(argv)
    lookaheads = tuple(int(v) for v in args.lookaheads.split(","))
    prov = provenance(args.nemo_root, args.model)
    captured, buffers = capture(args.nemo_root, args.model, lookaheads)
    if args.check:
        failures = []
        for la in lookaheads:
            failures += compare_live(la, _plugin(la), captured[la])
            steps = sum(len(v) for v in captured[la].values())
            print(f"la{la}: {len(captured[la])} cases, {steps} pipeline steps")
        print(f"capture {release_key()}, NeMo {prov['nemo_commit']}")
        if TENSORS.exists() and GOLDENS.exists():
            # The goldens' measured_cross_release_max is this figure, taken
            # under the release the fixture was not captured under.
            fixture = load_tensors()
            atol = float(json.loads(GOLDENS.read_text())["tensors"]["atol"])
            worst = 0.0
            for la in lookaheads:
                found, diff = compare_tensors(la, _plugin(la), fixture, atol=atol)
                failures += found
                worst = max(worst, diff)
            print(f"worst difference from the committed tensors: {worst!r}")
        print("\n".join(failures) or "plugin equals the pipeline bitwise")
        return 1 if failures else 0
    if lookaheads != GEOMETRIES:
        raise SystemExit("goldens cover every geometry; drop --lookaheads")
    existing = json.loads(GOLDENS.read_text()) if GOLDENS.exists() else None
    record = merge_goldens(existing, captured, buffers, prov)
    if args.tensors is not None:
        write_tensors(args.tensors, captured)
        if args.tensors.resolve() == TENSORS:
            record.setdefault("tensors", {})["capture"] = release_key()
        print(f"wrote {args.tensors}")
    GOLDENS.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"wrote {GOLDENS} capture {release_key()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
