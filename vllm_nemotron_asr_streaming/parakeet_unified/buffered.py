# SPDX-License-Identifier: Apache-2.0
"""Buffered streaming: one call per chunk over a window of raw audio.

A stream keeps the last ``(L + C + R) x 1280`` samples it received (the window,
in encoder frames ``L``, ``C`` and ``R``) and, on every call, recomputes the
features and the encoder over the whole window, keeps the chunk's encoder
frames and decodes them from the carried RNN-T state. This follows NeMo's
buffered RNN-T streaming at ``fa60262c18``
(``examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py``
and ``StreamingBatchedAudioBuffer`` in
``nemo/collections/asr/parts/utils/streaming_utils.py``), at batch 1:

- samples are added on the right; the window's ``left``, ``chunk`` and
  ``right`` counts (in samples) move as NeMo's ``ContextSize`` moves them, and
  samples beyond the window leave on the left, sample by sample;
- a final call moves every retained right sample into the chunk;
- the attention context is ``[L, C, R]``, the chunk mask counted from the
  window's first frame;
- ``left // 1280`` encoder frames are trimmed; a non-final call decodes ``C``
  frames, a final call the rest of the valid encoder frames.

The page holds the window, the decoder state before its last label, the last
label and four counters; no sample remainder crosses a call. ``R = 0`` is
refused: NeMo's two context counters disagree there, and the behaviour to
follow is not settled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import DecodeState
from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
    StateDescriptor,
    StateLayout,
)
from vllm_nemotron_asr_streaming.parakeet_unified.config import (
    ParakeetUnifiedConfig,
)

#: Samples per encoder frame: a 10 ms hop at 16 kHz times subsampling 8.
SAMPLES_PER_FRAME = 1280


@dataclass(frozen=True)
class Geometry:
    """A stream's ``(left, chunk, right)`` context, in encoder frames."""

    left: int
    chunk: int
    right: int

    @property
    def window_samples(self) -> int:
        return (self.left + self.chunk + self.right) * SAMPLES_PER_FRAME

    @property
    def chunk_samples(self) -> int:
        return self.chunk * SAMPLES_PER_FRAME

    @property
    def right_samples(self) -> int:
        return self.right * SAMPLES_PER_FRAME

    @property
    def first_call_samples(self) -> int:
        return self.chunk_samples + self.right_samples

    @property
    def max_labels(self) -> int:
        """Labels one call can emit: at most ``C + R + 1`` frames, 10 labels each."""
        return 10 * (self.chunk + self.right + 1)

    def as_context(self) -> tuple[int, int, int]:
        return (self.left, self.chunk, self.right)


def admit_geometry(cfg: ParakeetUnifiedConfig, geometry: Geometry) -> Geometry:
    """Return ``geometry`` if the checkpoint was trained with it, else refuse."""
    if geometry.left not in cfg.trained_left:
        raise ValueError(
            f"left context {geometry.left} is not trained {cfg.trained_left}"
        )
    if geometry.chunk not in cfg.trained_chunk:
        raise ValueError(f"chunk {geometry.chunk} is not trained {cfg.trained_chunk}")
    if geometry.right not in cfg.trained_right:
        raise ValueError(
            f"right context {geometry.right} is not trained {cfg.trained_right}"
        )
    if geometry.right == 0:
        raise ValueError("right context 0 is not supported")
    return geometry


def largest_geometry(cfg: ParakeetUnifiedConfig) -> Geometry:
    """The admitted geometry with the widest window; pages are sized for it."""
    return Geometry(
        max(cfg.trained_left), max(cfg.trained_chunk), max(cfg.trained_right)
    )


def output_bound(cfg: ParakeetUnifiedConfig) -> int:
    """Output slots of one call at any admitted geometry: labels and a control token."""
    return largest_geometry(cfg).max_labels + 1


# ----------------------------------------------------------------- the page

#: Counter slots, in this order.
RING_SAMPLES, LEFT_SAMPLES, DECODED_FRAMES, FLAGS = range(4)
#: ``FLAGS`` bit: the stream has ended (a final call ran).
FLAG_ENDED = 1


def _zeros(shape, *, dtype, device) -> torch.Tensor:
    return torch.zeros(shape, dtype=dtype, device=device)


def _blank(value: int):
    def initialize(shape, *, dtype, device) -> torch.Tensor:
        return torch.full(shape, value, dtype=dtype, device=device)

    return initialize


def build_state_layout(cfg: ParakeetUnifiedConfig) -> StateLayout:
    """The page: audio window, decoder state before the last label, the last
    label (blank at the start), the counters and the stream's geometry, sized
    for the largest admitted geometry, fp32 state."""
    window = largest_geometry(cfg).window_samples
    hidden = (cfg.pred_layers, cfg.pred_hidden)
    entries = (
        ("audio_window", (window,), torch.float32, _zeros, True),
        ("pred_h", hidden, torch.float32, _zeros, True),
        ("pred_c", hidden, torch.float32, _zeros, True),
        ("last_label", (1,), torch.int64, _blank(cfg.blank_id), cfg.blank_id == 0),
        ("counters", (4,), torch.int64, _zeros, True),
        # (L, C, R) stamped by the first call; zero until then.
        ("geometry", (3,), torch.int64, _zeros, True),
    )
    descriptors, offset = [], 0
    for name, shape, dtype, init, zero in entries:
        descriptor = StateDescriptor(name, shape, dtype, offset, init, zero)
        if offset % descriptor.element_size_bytes:
            raise ValueError(f"{name} would need padding at byte {offset}")
        descriptors.append(descriptor)
        offset += descriptor.size_bytes
    return StateLayout(descriptors=tuple(descriptors), page_size_bytes=offset)


def page_views(page: torch.Tensor, layout: StateLayout) -> dict[str, torch.Tensor]:
    """Typed views of one page, a 1-D ``uint8`` or ``int8`` tensor of the page size."""
    if page.dim() != 1 or page.numel() != layout.page_size_bytes:
        raise ValueError(f"page must be ({layout.page_size_bytes},) bytes")
    views = {}
    for d in layout.descriptors:
        raw = page[d.offset_bytes : d.offset_bytes + d.size_bytes]
        views[d.name] = raw.view(d.dtype).view(d.shape)
    return views


def initialize_page(page: torch.Tensor, layout: StateLayout) -> None:
    """Write every state's initial value (zeros, the blank as the last label)."""
    views = page_views(page, layout)
    for d in layout.descriptors:
        views[d.name].copy_(d.initializer(d.shape, dtype=d.dtype, device=page.device))


# --------------------------------------------------------------------- calls


@dataclass
class CallRecord:
    """What one call did, for tests and traces."""

    added: int
    final: bool
    context: tuple[int, int, int]  # left, chunk, right in samples after the add
    n_enc: int
    trim: int
    n_decode: int
    labels: list[int]
    #: Each label's frame, relative to the call's first decoded frame.
    frames: list[int] = field(default_factory=list)


@torch.no_grad()
def buffered_call(
    model,
    geometry: Geometry,
    page: dict[str, torch.Tensor],
    samples: torch.Tensor,
    *,
    final: bool,
) -> CallRecord:
    """Advance one stream by one call, reading and writing its page views.

    ``samples`` is the call's new audio: ``C + R`` frames' worth on the first
    call, ``C`` frames' worth on later non-final calls, and at most that on a
    final call: up to ``C + R`` frames' worth if it is the first call, up to
    ``C`` after it, including none (a live end of stream that drains the
    retained right context). ``geometry`` must be admitted for the model and
    stays the stream's geometry: the first call stamps it on the page and later
    calls must name the same one. Every refusal leaves the page unchanged.
    """
    admit_geometry(model.cfg, geometry)
    counters = page["counters"]
    if int(counters[FLAGS]) & FLAG_ENDED:
        raise ValueError("the stream has ended")
    stamped = tuple(int(v) for v in page["geometry"])
    started = int(counters[RING_SAMPLES]) > 0
    if started and stamped != geometry.as_context():
        raise ValueError(f"the stream's geometry is {stamped}, not {geometry}")
    n_new = int(samples.numel())
    limit = geometry.chunk_samples if started else geometry.first_call_samples
    if n_new > limit:
        raise ValueError(f"{n_new} samples exceed this call's limit of {limit}")
    ring_samples = int(counters[RING_SAMPLES])
    left = int(counters[LEFT_SAMPLES])
    # After a non-final call the window ends with exactly R frames of right
    # context; before the first call it is empty.
    right = geometry.right_samples if ring_samples else 0
    chunk = ring_samples - left - right

    left += chunk
    right += n_new
    if final:
        chunk, right = right, 0
    elif right > geometry.chunk_samples:
        chunk, right = geometry.chunk_samples, right - geometry.chunk_samples
    else:
        chunk = 0
    if not final and (chunk, right) != (geometry.chunk_samples, geometry.right_samples):
        raise ValueError(
            f"a non-final call must bring the window to a full chunk and right "
            f"context; got {n_new} samples"
        )
    extra = max(left + chunk + right - geometry.window_samples, 0)
    left -= extra

    window = page["audio_window"]
    kept = torch.cat((window[extra:ring_samples], samples.to(window.dtype)))
    ring_samples = kept.numel()
    window[:ring_samples] = kept
    window[ring_samples:] = 0  # nothing stale past the valid samples
    page["geometry"].copy_(torch.tensor(geometry.as_context()))
    if ring_samples == 0:  # a stream that ended before any audio
        counters[FLAGS] |= FLAG_ENDED
        return CallRecord(n_new, final, (0, 0, 0), 0, 0, 0, [])

    wave = kept.reshape(1, -1)
    feats, n_mel = model.featurizer(wave, torch.tensor([ring_samples]))
    enc, n_enc = model.encoder(feats, n_mel, geometry.as_context())
    n_enc = int(n_enc[0])
    trim = left // SAMPLES_PER_FRAME
    n_decode = n_enc - trim if final else chunk // SAMPLES_PER_FRAME
    frames = enc[0, :, trim : trim + n_decode].transpose(0, 1)

    state = DecodeState(
        h=page["pred_h"].unsqueeze(1).clone(),
        c=page["pred_c"].unsqueeze(1).clone(),
        last_label=page["last_label"].clone(),
    )
    label_frames: list[int] = []
    labels, state = model.decode(frames, state, label_frames)
    page["pred_h"].copy_(state.h[:, 0])
    page["pred_c"].copy_(state.c[:, 0])
    page["last_label"].copy_(state.last_label)
    counters[RING_SAMPLES] = ring_samples
    counters[LEFT_SAMPLES] = left
    counters[DECODED_FRAMES] += n_decode
    if final:
        counters[FLAGS] |= FLAG_ENDED
    return CallRecord(
        added=n_new,
        final=final,
        context=(left, chunk, right),
        n_enc=n_enc,
        trim=trim,
        n_decode=n_decode,
        labels=labels,
        frames=label_frames,
    )


# ------------------------------------------------------------------- packing


def plan_call(
    geometry: Geometry,
    ring: int,
    left: int,
    n_new: int,
    final: bool,
    *,
    hop: int = 160,
    subsampling_factor: int = 8,
) -> tuple[int, int, int]:
    """``(ring, left, frames decoded)`` after one call, in integers: the
    counters as :func:`buffered_call` moves them, and the decoded frames from
    the mel and subsampling lengths the model uses. The session's packer uses
    this to time a unit's labels without reading the page."""
    right = geometry.right_samples if ring else 0
    chunk = ring - left - right
    left += chunk
    right += n_new
    if final:
        chunk, right = right, 0
    else:
        chunk, right = geometry.chunk_samples, right - geometry.chunk_samples
    extra = max(left + chunk + right - geometry.window_samples, 0)
    left -= extra
    ring = ring - extra + n_new
    if ring == 0:
        return 0, left, 0
    if not final:
        return ring, left, geometry.chunk
    n_enc = ring // hop
    stages = subsampling_factor.bit_length() - 1
    for _ in range(stages):
        n_enc = (n_enc - 1) // 2 + 1
    return ring, left, n_enc - left // SAMPLES_PER_FRAME


def _require_positive_chunk(geometry: Geometry) -> None:
    # A zero chunk would never advance; refuse it before packing any audio.
    if geometry.chunk <= 0:
        raise ValueError(f"chunk {geometry.chunk} is not positive")


def frame_file(n_samples: int, geometry: Geometry) -> list[tuple[int, int, bool]]:
    """``(start, end, final)`` sample ranges of a whole file's calls, as NeMo's
    script frames them: the first call ``C + R`` frames, then ``C`` each, the
    call that reaches the end of the file final (so a file that ends on a call
    boundary decodes its right context in that call)."""
    _require_positive_chunk(geometry)
    calls = []
    start, end = 0, min(geometry.first_call_samples, n_samples)
    while start < n_samples:
        calls.append((start, end, end >= n_samples))
        start, end = end, min(end + geometry.chunk_samples, n_samples)
    return calls


class LivePacker:
    """Turns audio arriving in pieces into call inputs for a live stream.

    It emits ``C + R`` frames' worth first, then ``C`` each, and holds the
    rest. ``finish`` returns the final call's input: whatever is held, which is
    empty when the stream ended on a call boundary; that call then drains the
    retained right context once.
    """

    def __init__(self, geometry: Geometry) -> None:
        _require_positive_chunk(geometry)
        self.geometry = geometry
        self._held = torch.zeros(0)
        self._started = False
        self._finished = False

    def push(self, samples: torch.Tensor) -> list[torch.Tensor]:
        if self._finished:
            raise ValueError("the stream has finished")
        self._held = torch.cat((self._held, samples.to(torch.float32).reshape(-1)))
        out = []
        while True:
            need = (
                self.geometry.chunk_samples
                if self._started
                else self.geometry.first_call_samples
            )
            if self._held.numel() < need:
                return out
            out.append(self._held[:need])
            self._held = self._held[need:]
            self._started = True

    def finish(self) -> torch.Tensor:
        if self._finished:
            raise ValueError("the stream has finished")
        self._finished = True
        held, self._held = self._held, torch.zeros(0)
        return held
