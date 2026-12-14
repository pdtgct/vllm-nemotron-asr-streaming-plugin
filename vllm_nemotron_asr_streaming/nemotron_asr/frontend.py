# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The bounded incremental frontend: NeMo's cache-aware inference-pipeline
stream geometry.

The frontend reproduces the feature path of public NeMo's cache-aware
streaming inference pipeline (NeMo ``981fd4e``,
``nemo/collections/asr/inference``: ``BatchedCacheFeatureBufferer`` in
``streaming/buffering/cache_feature_bufferer.py`` and the pipeline in
``pipelines/cache_aware_rnnt_pipeline.py``), with the checkpoint's
``MelFeaturizer`` op order (pre-emphasis, centered constant-pad STFT,
power-2 magnitude, mel projection, ``log(x + guard)``).

Geometry, for a chunk of ``C = 8(r + 1)`` mel frames (``160C`` samples):

- Chunk ``k`` (0-based) commits mel frames ``[kC, (k + 1)C)``. It is
  featurized over the samples ``[160kC − 160, 160(k + 1)C)``, zeros before
  the stream starts, with pre-emphasis restarted at the window start
  (``y[0] = x[0]``); the centered STFT of that window has ``C + 2``
  columns, of which columns ``1..C`` are the chunk's frames. Frames are
  never recomputed, so the first frame of a later chunk and the last frame
  of every chunk see zeros where the whole-signal STFT would see samples
  (``cache_feature_bufferer.py`` lines 128-148, 199-219).
- The encoder input of every chunk, the first included, is a ``P``-frame
  prefix followed by the chunk's frames, with two pre-encode outputs
  dropped. The prefix is the last ``P`` committed frames; a prefix column
  with no committed frame behind it holds ``LOG_MEL_ZERO`` (``log(2**-24)``,
  ``inference/utils/constants.py`` line 21), the value NeMo's feature buffer
  is reset to. ``P`` is 9, or 8 at the 80 ms geometry
  (``manifests.PRE_ENCODE_PREFIX_FRAMES``).
- The final chunk of ``v < 160C`` valid samples is zero-padded to one
  chunk; pre-emphasised samples at and past the stream's end are zero (the
  featurizer's time mask, ``parts/preprocessing/features.py`` lines
  430-434); it commits ``floor(v / 160)`` frames, and every encoder output
  it yields is kept (``mono_stream.py`` lines 84-95,
  ``cache_aware_rnnt_pipeline.py`` lines 513-518 and 589).
- The retained raw tail is the one hop of samples before the next chunk.

Batching: one call serves one profile+geometry bucket and carries mixed
first / continuing / final / zero-frame rows; every row runs the same
computation, and the committed frame count is a per-row tensor, never a
batch-shape property. Every shape is host-derived (``pad_frames``, the
cadence, the raw-tail capacity); no tensor value determines a shape, so the
call issues NO host/device synchronization (PORT-PERF-001/PORT-ADV-004).

Every per-row failure — protocol (caller-set sequence/geometry/oversize
bits, the frontend's own finalization state) and design invariant (target,
chunk sample count, pad/retention overflow, negative samples) — resolves to
one bit of a device-resident int32 status; a row with any bit set mutates
nothing and commits nothing (a safe masked no-op), and the transaction
consumes the status at its commit readback (PORT-STATE-008 tiers). The
transition never raises on a device predicate and never uses a device-side
assertion: a fired CUDA assert corrupts the context, converting one row's
defect into the loss of every resident session.

The frontend counters live in the ``(B, 8)`` int64 tensor whose slot
names/order are pinned by ``manifests.FRONTEND_COUNTER_FIELDS``; the
``CTR_*`` indices below mirror that tuple (cross-pinned by test).
"""

from __future__ import annotations

import math
from typing import Any

import torch

#: Slot indices into the (B, 8) frontend counter tensor — MUST mirror
#: manifests.FRONTEND_COUNTER_FIELDS order (test-pinned).
(
    CTR_TOTAL_VALID_SAMPLES,
    CTR_COMMITTED_MEL_FRAMES,
    CTR_ENCODED_MEL_FRAMES,
    CTR_RAW_TAIL_ORIGIN,
    CTR_RAW_TAIL_LENGTH,
    CTR_MEL_TAIL_LENGTH,
    CTR_EXPECTED_CHUNK_SEQUENCE,
    CTR_FINALIZED,
) = range(8)

#: Per-row transition status bits (PORT-ADV-004): one int32 bitmask
#: per row, 0 == OK. The caller (``advance_session``) sets the
#: envelope-protocol bits it owns — GEOMETRY (envelope vs bucket),
#: SEQUENCE (vs the session's expected counter), FINAL_OVERSIZE (a
#: final residual of one cadence unit or more, illegal ingress per
#: PORT-SESS-001/003) — and ``advance_frontend`` sets FINALIZED plus
#: the design-invariant bits. Any set bit makes the row a masked
#: no-op; the transaction maps protocol bits to row-tier suppression
#: and invariant bits to port-defect escalation.
ROW_STATUS_GEOMETRY = 1
ROW_STATUS_SEQUENCE = 2
ROW_STATUS_FINALIZED = 4
ROW_STATUS_FINAL_OVERSIZE = 8
ROW_STATUS_NEGATIVE_SAMPLES = 16
#: A regular row whose target is not one chunk past its committed frames.
ROW_STATUS_TARGET_ORDER = 32
#: A regular row that does not carry exactly one chunk of samples.
ROW_STATUS_CHUNK_SAMPLES = 64
ROW_STATUS_PAD_OVERFLOW = 128
ROW_STATUS_RAW_TAIL_OVERFLOW = 256

#: Mel frames retained before the committed boundary: the capacity of the
#: mel tail, the widest prefix of any geometry
#: (``manifests.MEL_TAIL_CAPACITY``; cross-pinned by test).
MEL_TAIL_FRAMES = 9

#: The prefix value of a column with no committed frame behind it:
#: ``log(2**-24)``, the log-mel of digital silence (NeMo
#: ``inference/utils/constants.py`` line 21).
LOG_MEL_ZERO = math.log(2.0**-24)


def _gather_rows(
    idx: torch.Tensor,
    *,
    raw_tail: torch.Tensor,
    tail_origin: torch.Tensor,
    tail_length: torch.Tensor,
    samples: torch.Tensor,
    valid_samples: torch.Tensor,
    new_origin: torch.Tensor,
    valid_limit: torch.Tensor,
) -> torch.Tensor:
    """Batched absolute-index sample gather: ``out[b, j]`` is stream
    sample ``idx[b, j]``, sourced from the retained tail or the new
    samples, zero below 0 or at/past ``valid_limit[b]`` (the
    whole-signal mask + constant-pad semantics). The two sources are
    disjoint by construction (tail < new_origin <= new). Pure tensor
    ops — no per-row host work (PORT-PERF-001).
    """
    legal = (idx >= 0) & (idx < valid_limit.unsqueeze(1))
    out = torch.zeros_like(idx, dtype=raw_tail.dtype)
    tail_pos = idx - tail_origin.unsqueeze(1)
    in_tail = legal & (tail_pos >= 0) & (tail_pos < tail_length.unsqueeze(1))
    if raw_tail.shape[1] > 0:
        gathered = raw_tail.gather(1, tail_pos.clamp(0, raw_tail.shape[1] - 1))
        out = torch.where(in_tail, gathered, out)
    new_pos = idx - new_origin.unsqueeze(1)
    in_new = legal & (new_pos >= 0) & (new_pos < valid_samples.unsqueeze(1))
    if samples.shape[1] > 0:
        gathered = samples.gather(1, new_pos.clamp(0, samples.shape[1] - 1))
        out = torch.where(in_new, gathered, out)
    return out


def cadence_boundary(chunk_index: int, *, lookahead: int) -> int:
    """The cumulative committed mel frames after ``chunk_index`` regular
    chunks: ``kC`` with ``C = 8(L + 1)``. Zero before the first chunk."""
    if chunk_index <= 0:
        return 0
    return chunk_index * 8 * (lookahead + 1)


# @spec PORT-FEAT-004
def advance_frontend(
    featurizer: Any,
    samples: torch.Tensor,
    valid_samples: torch.Tensor,
    final_tail: torch.Tensor,
    target_frames: torch.Tensor,
    *,
    raw_tail: torch.Tensor,
    mel_tail: torch.Tensor,
    counters: torch.Tensor,
    cadence_frames: int,
    pad_frames: int,
    row_status: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance the bounded frontend for one profile+geometry bucket.

    Each row featurizes one chunk window, ``hop + C·hop`` samples starting
    one hop before the row's first new sample (module docstring). A regular
    row carries exactly ``C·hop`` samples and commits ``C`` frames, through
    its cumulative target ``(k + 1)C`` (``cadence_boundary``, derived by the
    caller from the stream's applied-input count). A final row ignores
    ``target_frames``; its window is zero past its valid samples, and it
    commits ``floor(total / hop) − committed`` frames, which is
    ``floor(v / hop)`` for ``v`` valid samples.

    Length-aware (PORT-ADV-004): rows commit PER-ROW counts, and mixed
    first / continuing / final / zero-frame rows share one call. The
    returned mel tensor has the fixed host-derived width ``pad_frames`` (one
    chunk ``C``); columns at or past a row's count are exactly zero, the
    featurizer's ``pad_value``. Failure handling is the ``ROW_STATUS_*``
    bitmask: the caller's incoming protocol bits are OR-composed with the
    frontend-owned FINALIZED predicate and the design-invariant predicates,
    and any row with a set bit mutates nothing and commits nothing — a safe
    masked no-op, never a raise or a device assertion. No tensor value
    determines a shape and no host/device synchronization occurs.

    Args:
        featurizer: the checkpoint ``MelFeaturizer`` (supplies
            ``n_fft``/``hop_length``/``win_length``/``preemph``/``fb``/
            ``window``/``log_zero_guard``; the op order below matches its
            ``forward``).
        samples: ``(B, S)`` padded raw FP32 rows, ``S >= C·hop``.
        valid_samples: ``(B,)`` true sample counts.
        final_tail: ``(B,)`` bool final-tail markers.
        target_frames: ``(B,)`` long cumulative chunk targets (ignored for
            final-tail rows).
        raw_tail: ``(B, R)`` retained-tail storage, updated in place.
        mel_tail: ``(B, n_mels, MEL_TAIL_FRAMES)`` committed-boundary mel
            tail, updated in place.
        counters: ``(B, 8)`` int64 counters, updated in place.
        cadence_frames: host-derived chunk ``C`` in mel frames.
        pad_frames: host-derived padded output width; a row whose commit
            would exceed it takes ROW_STATUS_PAD_OVERFLOW and masks.
        row_status: optional ``(B,)`` int32 incoming status carrying the
            caller-owned protocol bits; ``None`` means all rows arrive
            clean. Never mutated; the composed status is returned.

    Returns:
        The committed mel frames as ONE zero-padded
        ``(B, n_mels, pad_frames)`` tensor, the ``(B,)`` long per-row
        committed counts, and the ``(B,)`` int32 composed row status
        (0 == committed clean; any set ``ROW_STATUS_*`` bit == masked
        no-op).

    """
    hop = featurizer.hop_length
    preemph = featurizer.preemph
    batch = samples.shape[0]
    capacity = raw_tail.shape[1]
    if cadence_frames <= 0:
        raise ValueError(f"cadence_frames must be positive, got {cadence_frames}")
    chunk_samples = cadence_frames * hop
    window_samples = hop + chunk_samples

    device = counters.device
    valid_samples = valid_samples.to(device=device, dtype=torch.long)
    is_final = final_tail.to(device=device, dtype=torch.bool)
    target_frames = target_frames.to(device=device, dtype=torch.long)

    # Snapshot every counter read: the column writes below mutate
    # the underlying storage, and basic-slice reads are VIEWS.
    finalized = counters[:, CTR_FINALIZED].clone()
    tail_origin0 = counters[:, CTR_RAW_TAIL_ORIGIN].clone()
    tail_length0 = counters[:, CTR_RAW_TAIL_LENGTH].clone()
    total_before = counters[:, CTR_TOTAL_VALID_SAMPLES].clone()
    committed = counters[:, CTR_COMMITTED_MEL_FRAMES].clone()
    mel_len0 = counters[:, CTR_MEL_TAIL_LENGTH].clone()

    # Compose the row status (PORT-ADV-004): incoming caller protocol
    # bits, the frontend-owned finalization state, then the design
    # invariants evaluated on still-clean rows against tentative
    # full-consumption values. Pure tensor arithmetic — no raise, no
    # device assertion, no synchronization.
    if row_status is None:
        status = torch.zeros(batch, dtype=torch.int32, device=device)
    else:
        status = row_status.to(device=device, dtype=torch.int32).clone()
    status |= (finalized != 0).to(torch.int32) * ROW_STATUS_FINALIZED
    status |= (valid_samples < 0).to(torch.int32) * ROW_STATUS_NEGATIVE_SAMPLES
    clean = status == 0
    regular = ~is_final

    # Tentative pass: values as if every clean row consumes fully.
    eff0 = torch.where(clean, valid_samples, valid_samples.new_zeros(()))
    total0 = total_before + eff0
    # A final row commits every whole hop of its valid samples.
    final_count = torch.clamp(total0 // hop - committed, min=0)
    tgt0 = torch.where(is_final, committed + final_count, target_frames)
    chk = clean & regular
    status |= (chk & (target_frames != committed + cadence_frames)).to(
        torch.int32
    ) * ROW_STATUS_TARGET_ORDER
    status |= (chk & (valid_samples != chunk_samples)).to(
        torch.int32
    ) * ROW_STATUS_CHUNK_SAMPLES
    status |= (clean & (tgt0 - committed > pad_frames)).to(
        torch.int32
    ) * ROW_STATUS_PAD_OVERFLOW
    status |= (chk & (torch.clamp(total0, max=hop) > capacity)).to(
        torch.int32
    ) * ROW_STATUS_RAW_TAIL_OVERFLOW

    # Effective pass: rows with any bit set consume nothing and
    # commit nothing.
    ok = status == 0
    eff_samples = torch.where(ok, valid_samples, valid_samples.new_zeros(()))
    total = total_before + eff_samples
    target = torch.where(ok, tgt0, committed)
    counts = target - committed  # (B,) per-row commit, >= 0
    n_mels = featurizer.fb.shape[0]

    if pad_frames > 0:
        # The chunk window: stream samples [total_before - hop,
        # total_before + C·hop), zero before the stream and at or past the
        # row's valid limit (the final chunk's zero padding).
        start = total_before - hop
        idx = start.unsqueeze(1) + torch.arange(window_samples, device=device).unsqueeze(
            0
        )
        x = _gather_rows(
            idx,
            raw_tail=raw_tail,
            tail_origin=tail_origin0,
            tail_length=tail_length0,
            samples=samples,
            valid_samples=eff_samples,
            new_origin=total_before,
            valid_limit=total,
        )
        # Pre-emphasis restarted at the window start, then the time mask:
        # positions at or past the valid limit are exactly 0 (not
        # -p*x[limit-1]).
        y = torch.cat((x[:, :1], x[:, 1:] - preemph * x[:, :-1]), dim=1)
        y = y.masked_fill(~(idx < total.unsqueeze(1)), 0.0)
        spec = torch.stft(
            y,
            n_fft=featurizer.n_fft,
            hop_length=hop,
            win_length=featurizer.win_length,
            center=True,
            window=featurizer.window,
            return_complex=True,
            pad_mode="constant",
        )
        magnitude = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1))
        power = magnitude.pow(2.0)
        mel = torch.matmul(featurizer.fb, power)
        logmel = torch.log(mel + featurizer.log_zero_guard)
        # Window columns 1..C are the chunk's frames; column 0 belongs to
        # the previous chunk and column C + 1 lies past the window.
        new_frames = logmel[:, :, 1 : cadence_frames + 1]
        if pad_frames > cadence_frames:
            new_frames = torch.nn.functional.pad(
                new_frames, (0, pad_frames - cadence_frames)
            )
        new_frames = new_frames[:, :, :pad_frames]
        # Padded-column zeroing: columns at or past the row's commit
        # are exactly zero (PORT-ADV-004).
        col = torch.arange(pad_frames, device=device).view(1, 1, -1)
        new_frames = torch.where(
            col < counts.view(-1, 1, 1),
            new_frames,
            new_frames.new_zeros(()),
        )
        # Per-row mel-tail advance: the last MEL_TAIL_FRAMES of
        # [old tail | this row's committed frames] — one batched
        # gather at each row's own offset. Zero-commit rows gather
        # their old tail back bit-identically.
        combined = torch.cat([mel_tail, new_frames], dim=2)
        tidx = (
            counts.view(-1, 1, 1)
            + torch.arange(MEL_TAIL_FRAMES, device=device).view(1, 1, -1)
        ).expand(batch, n_mels, MEL_TAIL_FRAMES)
        mel_tail.copy_(combined.gather(2, tidx))
    else:
        new_frames = torch.zeros(batch, n_mels, 0, device=device)

    counters[:, CTR_TOTAL_VALID_SAMPLES] = total
    counters[:, CTR_COMMITTED_MEL_FRAMES] = target
    counters[:, CTR_MEL_TAIL_LENGTH] = torch.where(
        ok, torch.clamp(target, max=MEL_TAIL_FRAMES), mel_len0
    )

    # Raw-tail retention: nonfinal rows retain the last hop of samples, the
    # look-back of the next chunk's window; final rows clear. Fixed-width
    # gather (the capacity is the host constant); the per-row write mask is
    # the logical retention length. Masked rows are excluded from the
    # write — a bit-level no-op.
    keep_from = torch.clamp(total - hop, min=0)
    keep_len = total - keep_from
    retain_len = torch.where(regular, keep_len, keep_len.new_zeros(()))
    if batch and capacity:
        kidx = keep_from.unsqueeze(1) + torch.arange(capacity, device=device).unsqueeze(
            0
        )
        kept = _gather_rows(
            kidx,
            raw_tail=raw_tail.clone(),
            tail_origin=tail_origin0,
            tail_length=tail_length0,
            samples=samples,
            valid_samples=eff_samples,
            new_origin=total_before,
            valid_limit=total,
        )
        write = (ok & regular).unsqueeze(1) & (
            torch.arange(capacity, device=device).unsqueeze(0) < keep_len.unsqueeze(1)
        )
        raw_tail.copy_(torch.where(write, kept, raw_tail))
    counters[:, CTR_RAW_TAIL_ORIGIN] = torch.where(
        ok,
        torch.where(is_final, total, keep_from),
        tail_origin0,
    )
    counters[:, CTR_RAW_TAIL_LENGTH] = torch.where(ok, retain_len, tail_length0)
    counters[:, CTR_FINALIZED] = torch.where(
        ok & is_final, finalized.new_ones(()), finalized
    )
    return new_frames, counts, status


def assemble_encoder_input(
    prefix_tail: torch.Tensor,
    prefix_tail_length: torch.Tensor,
    new_frames: torch.Tensor,
    counts: torch.Tensor,
    *,
    prefix_frames: int,
    cadence_frames: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The encoder input of every row: the ``P``-frame prefix, then the
    chunk's committed frames.

    ``prefix_tail`` and ``prefix_tail_length`` are the mel tail and its
    valid-length counter read BEFORE this chunk's frontend update. The
    prefix is the last ``P = prefix_frames`` tail slots; column ``j`` holds
    ``LOG_MEL_ZERO`` when ``j < P − min(prefix_tail_length, P)``, the
    columns no committed frame stands behind (NeMo's feature buffer starts
    full of that value). Every row, a stream's first included, takes the
    same prefix width, so the computation is the same for every row.

    Returns:
        ``(B, n_mels, P + C)`` mel input, columns at or past the row's
        length exactly zero, and the ``(B,)`` long lengths ``P + count``.
    """
    if not 0 < prefix_frames <= prefix_tail.shape[2]:
        raise ValueError(
            f"prefix_frames {prefix_frames} outside the mel tail's "
            f"{prefix_tail.shape[2]} slots"
        )
    device = new_frames.device
    width = prefix_frames + cadence_frames
    prefix = prefix_tail[:, :, prefix_tail.shape[2] - prefix_frames :]
    fill = prefix_frames - torch.clamp(prefix_tail_length, max=prefix_frames)
    j = torch.arange(prefix_frames, device=device).view(1, 1, -1)
    prefix = torch.where(
        j < fill.view(-1, 1, 1),
        prefix.new_full((), LOG_MEL_ZERO),
        prefix,
    )
    mel = torch.cat([prefix, new_frames[:, :, :cadence_frames]], dim=2)
    mel_len = prefix_frames + counts
    col = torch.arange(width, device=device).view(1, 1, -1)
    mel = torch.where(col < mel_len.view(-1, 1, 1), mel, mel.new_zeros(()))
    return mel, mel_len
