# SPDX-License-Identifier: Apache-2.0
"""The batched buffered call: one geometry, many streams, no host reads.

``stage`` advances every row of a group into a workspace without writing a
page: the new window (a masked gather from the page's window and the row's new
samples), the counters (``torch.where``), the features and encoder over the
geometry's fixed window width with per-row valid lengths, and the dense
greedy decode from the stored decoder state. ``commit`` then writes the clean
rows' staged state to their pages and sets ``FLAG_FAILED`` on the rows that
failed on the device. The host supplies only what the envelope header told it:
each row's slot, new-sample count and final flag.

Step 2's :func:`buffered_call` is this call's oracle: for every row they must
agree on labels, counters, window, stamp and flags, and on ``(h, c)`` within
1e-5.

``commit`` is step 3a's commit: the reference the graphed commit is tested
against, and the oracle of those tests. The served commit is
``graphs.commit_call``, which writes the same pages through predicated
scatters, so that one recorded function commits any number of live rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
    DecodeState,
    decode_dense_masked_frames,
)
from vllm_nemotron_asr_streaming.parakeet_unified.buffered import (
    DECODED_FRAMES,
    FLAG_ENDED,
    FLAGS,
    LEFT_SAMPLES,
    RING_SAMPLES,
    SAMPLES_PER_FRAME,
    Geometry,
)

#: ``FLAGS`` bit: a call of the stream failed on the device; every later call
#: fails too.
FLAG_FAILED = 2

#: Row status bits of one call (0 is clean).
STATUS_STREAM_FAILED = 1
STATUS_ENDED = 2
STATUS_GEOMETRY = 4
STATUS_LENGTH = 8
STATUS_OVERFLOW = 16
STATUS_NONFINITE = 32


@dataclass
class Staged:
    """One group's staged call, rows in the group's order."""

    slots: torch.Tensor  # (B,) long
    window: torch.Tensor  # (B, W) float32, the geometry's window width
    counters: torch.Tensor  # (B, 4) long
    stamp: torch.Tensor  # (B, 3) long
    h: torch.Tensor  # (layers, B, hidden)
    c: torch.Tensor
    last_label: torch.Tensor  # (B,) long
    labels: torch.Tensor  # (B, K) int32
    num_labels: torch.Tensor  # (B,) long
    confidence: torch.Tensor  # (B, K) float32
    frames: torch.Tensor  # (B, K) int32, within the call's decoded frames
    n_decode: torch.Tensor  # (B,) long
    status: torch.Tensor  # (B,) int32


def _gather_window(
    old: torch.Tensor,
    extra: torch.Tensor,
    keep: torch.Tensor,
    samples: torch.Tensor,
    n_new: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """``old[extra : extra + keep] ++ samples[:n_new]``, zero after, ``width`` wide."""
    j = torch.arange(width, device=old.device).unsqueeze(0)
    old_idx = (extra.unsqueeze(1) + j).clamp(min=0, max=old.shape[1] - 1)
    from_old = old.gather(1, old_idx)
    new_idx = (j - keep.unsqueeze(1)).clamp(min=0, max=max(samples.shape[1] - 1, 0))
    if samples.shape[1]:
        from_new = samples.gather(1, new_idx)
    else:
        from_new = torch.zeros_like(from_old)
    end = (keep + n_new).unsqueeze(1)
    out = torch.where(j < keep.unsqueeze(1), from_old, from_new)
    return torch.where(j < end, out, torch.zeros_like(out))


@torch.no_grad()
def stage(
    model,
    geometry: Geometry,
    pools: dict[str, torch.Tensor],
    slots: torch.Tensor,
    samples: torch.Tensor,
    n_new: torch.Tensor,
    final: torch.Tensor,
    stamp: torch.Tensor | None = None,
) -> Staged:
    """Advance the rows at ``slots`` by one call each, writing no page.

    ``pools`` are the state layer's views by name, each ``(blocks, *shape)``.
    ``samples`` is ``(B, S)``; row ``b``'s new audio is ``samples[b, :n_new[b]]``.
    ``final`` is ``(B,)`` bool. Every input is a device tensor; nothing here
    reads a value on the host. ``stamp`` is the geometry's stamp vector, a
    ``(3,)`` long device tensor equal to ``geometry.as_context()``; a caller
    that records this function in a CUDA graph passes it, so that nothing is
    built from host data inside the recording.
    """
    device = samples.device
    cs, rs = geometry.chunk_samples, geometry.right_samples
    width = geometry.window_samples
    counters = pools["counters"][slots]
    ring = counters[:, RING_SAMPLES]
    left = counters[:, LEFT_SAMPLES]
    flags = counters[:, FLAGS]
    stamp_old = pools["geometry"][slots]
    want = stamp
    if want is None:
        want = torch.tensor(geometry.as_context(), dtype=torch.long, device=device)
    started = ring > 0

    status = torch.zeros(slots.shape[0], dtype=torch.int32, device=device)
    status |= ((flags & FLAG_FAILED) != 0).to(torch.int32) * STATUS_STREAM_FAILED
    status |= ((flags & FLAG_ENDED) != 0).to(torch.int32) * STATUS_ENDED
    stamped = (stamp_old != 0).any(dim=1)
    status |= (stamped & (stamp_old != want).any(dim=1)).to(torch.int32) * (
        STATUS_GEOMETRY
    )
    limit = torch.where(started, cs, cs + rs)
    exact = torch.where(started, cs, cs + rs)
    bad_len = (n_new > limit) | (~final & (n_new != exact))
    status |= bad_len.to(torch.int32) * STATUS_LENGTH

    # The counters, as buffered_call moves them.
    right = torch.where(started, rs, 0)
    chunk = ring - left - right
    left = left + chunk
    right = right + n_new
    chunk = torch.where(final, right, torch.full_like(right, cs))
    right = torch.where(final, torch.zeros_like(right), right - cs)
    extra = (left + chunk + right - width).clamp(min=0)
    left = left - extra
    keep = (ring - extra).clamp(min=0)
    new_ring = keep + n_new

    old_window = pools["audio_window"][slots]
    window = _gather_window(
        old_window, extra, keep, samples.to(old_window.dtype), n_new, width
    )

    feats, n_mel = model.featurizer(window, new_ring)
    enc, n_enc = model.encoder(feats, n_mel, geometry.as_context())
    enc = enc.transpose(1, 2)  # (B, T, d)
    trim = left // SAMPLES_PER_FRAME
    n_decode = torch.where(final, n_enc - trim, torch.full_like(n_enc, geometry.chunk))
    n_decode = torch.where(new_ring > 0, n_decode, torch.zeros_like(n_decode))
    t_max = geometry.chunk + geometry.right + 1
    t = torch.arange(t_max, device=device).unsqueeze(0)
    idx = (trim.unsqueeze(1) + t).clamp(min=0, max=enc.shape[1] - 1)
    frames = enc.gather(1, idx.unsqueeze(-1).expand(-1, -1, enc.shape[2]))
    lengths = n_decode.clamp(min=0, max=t_max)
    status |= (n_decode > t_max).to(torch.int32) * STATUS_OVERFLOW

    state = DecodeState(
        h=pools["pred_h"][slots].transpose(0, 1).contiguous(),
        c=pools["pred_c"][slots].transpose(0, 1).contiguous(),
        last_label=pools["last_label"][slots].reshape(-1),
    )
    out = decode_dense_masked_frames(
        frames,
        lengths,
        model.predictor,
        model.joint,
        state,
        max_symbols=model.cfg.max_symbols,
    )
    # A row is non-finite when anything it would store or report is: its
    # window, the encoder frames it decodes, the decoder state, or the
    # confidence of a label it emits.
    finite = torch.isfinite(out.state.h).all(dim=(0, 2)) & torch.isfinite(
        out.state.c
    ).all(dim=(0, 2))
    finite &= torch.isfinite(window).all(dim=1)
    decoded = t < lengths.unsqueeze(1)
    finite &= (torch.isfinite(frames).all(dim=2) | ~decoded).all(dim=1)
    emitted = torch.arange(out.token_confidence.shape[1], device=device).unsqueeze(
        0
    ) < out.token_lengths.unsqueeze(1)
    finite &= (torch.isfinite(out.token_confidence) | ~emitted).all(dim=1)
    status |= (~finite).to(torch.int32) * STATUS_NONFINITE

    new_counters = counters.clone()
    new_counters[:, RING_SAMPLES] = new_ring
    new_counters[:, LEFT_SAMPLES] = torch.where(
        new_ring > 0, left, counters[:, LEFT_SAMPLES]
    )
    new_counters[:, DECODED_FRAMES] = counters[:, DECODED_FRAMES] + n_decode
    new_counters[:, FLAGS] = torch.where(final, flags | FLAG_ENDED, flags)
    return Staged(
        slots=slots,
        window=window,
        counters=new_counters,
        stamp=want.expand(slots.shape[0], 3),
        h=out.state.h,
        c=out.state.c,
        last_label=out.state.last_label,
        labels=out.token_ids,
        num_labels=out.token_lengths,
        confidence=out.token_confidence,
        frames=out.token_frames,
        n_decode=n_decode,
        status=status,
    )


@torch.no_grad()
def commit(pools: dict[str, torch.Tensor], staged: Staged) -> None:
    """Write the clean rows' staged state; mark the failed rows' pages."""
    clean = staged.status == 0
    slots = staged.slots
    width = staged.window.shape[1]
    window = pools["audio_window"][slots]
    window[:, :width] = staged.window
    window[:, width:] = 0
    keep = clean.unsqueeze(1)
    pools["audio_window"][slots] = torch.where(
        keep, window, pools["audio_window"][slots]
    )
    old_counters = pools["counters"][slots]
    failed_counters = old_counters.clone()
    failed_counters[:, FLAGS] |= FLAG_FAILED
    pools["counters"][slots] = torch.where(keep, staged.counters, failed_counters)
    pools["geometry"][slots] = torch.where(keep, staged.stamp, pools["geometry"][slots])
    gate = clean.view(-1, 1, 1)
    pools["pred_h"][slots] = torch.where(
        gate, staged.h.transpose(0, 1), pools["pred_h"][slots]
    )
    pools["pred_c"][slots] = torch.where(
        gate, staged.c.transpose(0, 1), pools["pred_c"][slots]
    )
    pools["last_label"][slots] = torch.where(
        keep, staged.last_label.view(-1, 1), pools["last_label"][slots]
    )
