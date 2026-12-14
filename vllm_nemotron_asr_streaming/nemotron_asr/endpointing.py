# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-derived end of utterance for cache-aware RNN-T streams.

The rule follows NeMo's greedy-blank endpointing on ``stop_history``
(public NVIDIA-NeMo/Speech ``inference/streaming/endpointing/greedy``), with
one deviation: the newest frame of the unit must itself be blank, so an
onset that lands on a unit's last frame is never split off as its own
segment.

At the end of a regular unit the detector fires when the stream's last
``T + 2`` encoder frames are blank and the segment holds a label, where ``T``
is the policy's ``threshold_frames``. Each row keeps two integers:

* ``run``: the count of trailing blank frames, 0 at stream start and after
  any label, saturating at ``T + 2``;
* ``has_label``: whether a label arrived since the last end of utterance.

An end of utterance clears ``has_label`` and appends the EOU token after the
unit's labels. Nothing else is reset: encoder caches and predictor state
continue. Work per row is constant, and the update needs no backward scan,
so it runs inside a captured graph.

A forced end of utterance is a serving-layer signal handled by the session
(it pads the remainder to an ordinary unit); the model has no forced path.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.label_values import (
    CONTROL_CONFIDENCE,
    CONTROL_FRAME,
)

#: Slots of the per-row endpoint book (``endpoint.book``), in order.
BOOK_RUN = 0
BOOK_HAS_LABEL = 1
ENDPOINT_BOOK_FIELDS: tuple[str, str] = ("run", "has_label")

#: Frames beyond ``T`` that must be blank: NeMo's ``T + 1`` silent frames
#: before the pivot, plus the pivot itself, which must be blank here.
TRAILING_BLANK_MARGIN = 2

#: The largest threshold the ``int32`` run count can reach. A policy may
#: name any non-negative ``int64`` threshold; one above this bound counts to
#: this bound instead, which at 80 ms per frame is over five years of blank
#: audio, so such a policy never fires on a real stream.
MAX_THRESHOLD_FRAMES = 2**31 - 1 - TRAILING_BLANK_MARGIN


@dataclass(frozen=True)
class EndpointPolicy:
    """Immutable endpoint policy resolved at session admission."""

    mode: Literal["disabled", "greedy_blank"]
    stop_history_ms: int | None
    threshold_frames: int
    frame_stride_ms: int

    # @spec PORT-SEG-001
    @classmethod
    def resolve(
        cls,
        *,
        mode: str,
        stop_history_ms: int | None,
        frame_stride_ms: int,
    ) -> EndpointPolicy:
        if frame_stride_ms <= 0:
            raise ValueError("frame stride must be positive")
        if mode == "disabled":
            if stop_history_ms is not None:
                raise ValueError("disabled endpoint mode has no history policy")
            return cls("disabled", None, 0, frame_stride_ms)
        if mode != "greedy_blank":
            raise ValueError(f"unsupported endpoint mode: {mode}")
        if stop_history_ms is None or stop_history_ms <= 0:
            raise ValueError("stop_history_ms must be positive")
        threshold = math.ceil(stop_history_ms / frame_stride_ms)
        return cls("greedy_blank", stop_history_ms, threshold, frame_stride_ms)

    @property
    def required_blanks(self) -> int:
        return min(self.threshold_frames, MAX_THRESHOLD_FRAMES) + TRAILING_BLANK_MARGIN


@dataclass(frozen=True)
class EndpointBook:
    """Host form of one row's endpoint book."""

    run: int = 0
    has_label: bool = False


@dataclass(frozen=True)
class EndpointTransition:
    """Post-unit endpoint state and whether the unit ends an utterance."""

    emitted_labels: tuple[int, ...]
    next_book: EndpointBook
    is_eou: bool


# @spec PORT-DEC-001, PORT-SEG-002, PORT-SEG-003, PORT-SEG-007
def observe_chunk(
    book: EndpointBook,
    frames: Sequence[Sequence[int]],
    *,
    policy: EndpointPolicy,
    final_tail: bool = False,
) -> EndpointTransition:
    """Host reference of the detector for one unit's per-frame labels.

    ``frames`` holds, for each valid encoder frame of the unit in order, the
    labels that frame's decode emitted (empty for a blank frame).
    """
    emitted = tuple(int(label) for labels in frames for label in labels)
    if final_tail:
        # A final tail ends the stream: it neither fires nor advances the book.
        return EndpointTransition(emitted_labels=emitted, next_book=book, is_eou=False)
    cap = policy.required_blanks
    run, has_label = min(max(book.run, 0), cap), book.has_label
    for labels in frames:
        if labels:
            run, has_label = 0, True
        else:
            run = min(run + 1, cap)
    is_eou = policy.mode == "greedy_blank" and bool(frames) and has_label and run >= cap
    if is_eou:
        has_label = False
    return EndpointTransition(
        emitted_labels=emitted,
        next_book=replace(book, run=run, has_label=has_label),
        is_eou=is_eou,
    )


@dataclass(frozen=True)
class TensorEndpointTransition:
    """GPU-resident post-unit state for one CHUNK bucket."""

    book: torch.Tensor
    token_ids: torch.Tensor
    token_lengths: torch.Tensor
    is_eou: torch.Tensor
    overflow: torch.Tensor
    token_values: torch.Tensor | None = None


# @spec PORT-SEG-002, PORT-SEG-003, PORT-SEG-007
def observe_chunk_tensors(
    *,
    book: torch.Tensor,
    frame_emission_counts: torch.Tensor,
    valid_frame_lengths: torch.Tensor,
    token_ids: torch.Tensor,
    token_lengths: torch.Tensor,
    final_tail: torch.Tensor,
    mode: torch.Tensor,
    threshold_frames: torch.Tensor,
    eou_token_id: int,
    row_clean: torch.Tensor,
    token_values: torch.Tensor | None = None,
) -> TensorEndpointTransition:
    """Tensor form of :func:`observe_chunk`: no host readback, no loop.

    ``book`` is ``[rows, 2]`` (``run``, ``has_label``). The book advances on
    every clean regular row whatever its mode, so a stream's state is the
    same function of its frames under every policy; only an enabled row
    fires. A final tail and an unclean row leave the book as it was.

    ``token_values`` ``(rows, K, 2)``, when given, gains the same extra
    column as ``token_ids``; the EOU token's row is ``(0.0, -1.0)``.
    """
    if book.dim() != 2 or book.shape[1] != len(ENDPOINT_BOOK_FIELDS):
        raise ValueError("endpoint book must match its two-slot manifest")
    rows = book.shape[0]
    frame_rows, width = frame_emission_counts.shape
    if frame_rows != rows or tuple(valid_frame_lengths.shape) != (rows,):
        raise ValueError("endpoint frame tensors have invalid shape")
    if tuple(token_lengths.shape) != (rows,) or token_ids.shape[0] != rows:
        raise ValueError("endpoint token tensors have invalid shape")
    if any(
        tuple(value.shape) != (rows,)
        for value in (final_tail, mode, threshold_frames, row_clean)
    ):
        raise ValueError("endpoint policy tensors have invalid shape")

    device = book.device
    valid_policy = ((mode == 0) | (mode == 1)) & (threshold_frames >= 0)
    active_row = row_clean & ~final_tail & valid_policy
    # int64 throughout; every stored value is at most MAX_THRESHOLD_FRAMES
    # plus the margin, the int32 maximum.
    cap = threshold_frames.long().clamp(min=0, max=MAX_THRESHOLD_FRAMES)
    cap = cap + TRAILING_BLANK_MARGIN
    stored_run = book[:, BOOK_RUN].long()
    run = torch.minimum(stored_run.clamp(min=0), cap)
    has_label = book[:, BOOK_HAS_LABEL] != 0

    n = valid_frame_lengths.long().clamp(min=0, max=width)
    cols = torch.arange(width, device=device).unsqueeze(0)
    nonblank = (frame_emission_counts > 0) & (cols < n.unsqueeze(1))
    last_label = torch.where(nonblank, cols, torch.full_like(cols, -1)).amax(dim=1)
    saw_label = last_label >= 0
    next_run = torch.where(
        saw_label, n - 1 - last_label, torch.minimum(run + n, cap)
    ).clamp(min=0)
    next_run = torch.minimum(next_run, cap)
    next_has_label = has_label | saw_label
    run = torch.where(active_row, next_run, stored_run)
    has_label = torch.where(active_row, next_has_label, has_label)

    is_eou = active_row & (mode == 1) & (n > 0) & has_label & (run >= cap)
    has_label &= ~is_eou

    label_width = int(token_ids.shape[1])
    # The row bound keeps one column beyond the complete label capacity, so
    # the EOU token never takes the last legal label slot.
    width_out = label_width + 1
    next_tokens = torch.zeros(
        rows, width_out, dtype=token_ids.dtype, device=token_ids.device
    )
    if label_width:
        next_tokens[:, :label_width] = token_ids
    overflow = is_eou & (token_lengths.long() >= width_out)
    safe_index = token_lengths.long().clamp(min=0, max=width_out - 1)
    previous = next_tokens.gather(1, safe_index.unsqueeze(1)).squeeze(1)
    next_tokens.scatter_(
        1,
        safe_index.unsqueeze(1),
        torch.where(
            is_eou & ~overflow, torch.full_like(previous, eou_token_id), previous
        ).unsqueeze(1),
    )
    next_lengths = token_lengths + (is_eou & ~overflow).to(token_lengths.dtype)
    next_values = None
    if token_values is not None:
        if tuple(token_values.shape) != (rows, label_width, 2):
            raise ValueError("endpoint token values disagree with the token ids")
        next_values = torch.zeros(
            rows, width_out, 2, dtype=token_values.dtype, device=token_values.device
        )
        next_values[:, :label_width] = token_values
        # Built by device fills, not from host data: this runs inside a
        # transaction-graph cell's capture, where a host-to-device copy of a
        # Python value is not allowed.
        control = torch.stack(
            (
                torch.full_like(token_values[:1, :1, 0], CONTROL_CONFIDENCE).view(()),
                torch.full_like(token_values[:1, :1, 0], float(CONTROL_FRAME)).view(()),
            )
        )
        index = safe_index.view(rows, 1, 1).expand(rows, 1, 2)
        next_values.scatter_(
            1,
            index,
            torch.where(
                (is_eou & ~overflow).view(rows, 1, 1),
                control.view(1, 1, 2).expand(rows, 1, 2),
                next_values.gather(1, index),
            ),
        )
    next_book = book.clone()
    next_book[:, BOOK_RUN] = run.to(book.dtype)
    next_book[:, BOOK_HAS_LABEL] = has_label.to(book.dtype)
    return TensorEndpointTransition(
        book=next_book,
        token_ids=next_tokens,
        token_lengths=next_lengths,
        is_eou=is_eou,
        overflow=overflow | ~valid_policy,
        token_values=next_values,
    )


def compose_chunk_output(
    *,
    labels: Sequence[int],
    is_eou: bool,
    eou_token_id: int,
    park_token_id: int,
) -> list[int]:
    output = [int(label) for label in labels]
    if is_eou:
        output.append(eou_token_id)
    output.append(park_token_id)
    return output


def max_emission_tokens(
    *,
    max_valid_frames: int,
    max_symbols_per_step: int,
) -> int:
    return max_valid_frames * max_symbols_per_step + 2


def validate_emission_budget(
    *,
    caller_max_tokens: int,
    max_valid_frames: int,
    max_symbols_per_step: int,
) -> int:
    required = max_emission_tokens(
        max_valid_frames=max_valid_frames,
        max_symbols_per_step=max_symbols_per_step,
    )
    if caller_max_tokens < required:
        raise ValueError(f"emission budget requires {required} tokens")
    return required
