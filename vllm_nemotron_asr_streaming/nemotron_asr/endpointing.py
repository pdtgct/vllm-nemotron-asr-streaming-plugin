# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-derived end of utterance for cache-aware RNN-T streams.

At the end of a regular unit the detector fires when a label arrived since the
last end of utterance and at least a fraction 0.98 of the encoder frames in the
trailing window of ``T`` frames emitted no label. The public Riva ASR proto
(``riva/proto/riva_asr.proto`` in the public ``nvidia-riva/common`` repository)
defines, for ``EndpointingConfig``, a window of ``stop_history`` milliseconds
and a fraction ``stop_threshold``; its comment states the end-of-utterance
condition as that fraction of the window's acoustic-model output having
non-blank tokens, says the decoder is then reset, and gives no value for either
field. This detector reads the condition as a blank fraction and uses 0.98:
both the reading and the value come from measured behaviour of the public
Speech NIM, whose finals the harness experiment
``experiments/2026-12-13-t6-nim-blackbox`` (``replay/rev12_replay.py``) matches
on 42 of 63 separating runs with them, where 0.5 mispredicts. On firing this
plugin resets only the detector's window state (``hist``, ``seen``,
``has_label``), never the decoder or encoder state; the final-tail rule is also
this plugin's choice. NeMo's cache-aware RNN-T streaming (public NVIDIA-NeMo)
supplies the model; the detector reads only which frames emitted a label.

A request names ``T`` (``window_frames``, 1 to 64); the model computes, on
the host at admission, ``K = ceil(0.98 T) = (98 T + 99) // 100`` and the window
mask ``(1 << T) - 1`` as an ``int64`` bit pattern (``T = 64`` gives all ones).
Each row keeps three integers, the book of schema v3:

* ``hist``: bit ``i`` is 1 iff the ``(i + 1)``-th newest encoder frame since
  the last reset emitted no label; 0 at stream start;
* ``seen``: encoder frames since the last reset, saturating at 64;
* ``has_label``: whether a label arrived since the last reset.

Per unit of ``n_u`` frames, after its labels, ``hist = (hist << n_u) | blank``
(the low 64 bits; ``hist`` is never shifted right), where bit ``j`` of
``blank`` is 1 iff frame ``n_u - 1 - j`` emitted no label, ``seen`` adds
``n_u`` and ``has_label`` records a label. A regular unit fires when
``has_label``, ``seen >= T`` and ``popcount(hist & mask) >= K``: the EOU token
follows the unit's labels and ``hist``, ``seen`` and ``has_label`` reset, so
the next end of utterance waits for ``T`` frames after this one. A final-tail
unit never fires. Encoder caches and predictor state continue. Every quantity
is a fixed-shape per-row integer, so the decision runs inside a captured
graph and depends only on its row.

A forced end of utterance is a serving-layer signal handled by the session
(it pads the remainder to an ordinary unit); the model has no forced path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.label_values import (
    CONTROL_CONFIDENCE,
    CONTROL_FRAME,
)

#: Slots of the per-row endpoint book (``endpoint.book``, schema v3), in
#: order. The page stores each as an ``int64``: ``hist`` needs 64 bits, and
#: ``seen`` (0 to 64) and ``has_label`` (0 or 1) share its dtype so the book
#: stays one write-through ``int64`` matrix.
BOOK_HIST = 0
BOOK_SEEN = 1
BOOK_HAS_LABEL = 2
ENDPOINT_BOOK_FIELDS: tuple[str, str, str] = ("hist", "seen", "has_label")
ENDPOINT_BOOK_SCHEMA = 3

#: The widest window: ``hist`` holds 64 frames.
MAX_WINDOW_FRAMES = 64
#: The blank fraction θ = 0.98 as a ratio of integers, so ``K`` is exact.
#: The value is measured from the public Speech NIM's behaviour (harness
#: experiment ``experiments/2026-12-13-t6-nim-blackbox``); the public proto
#: gives the window's fields but no value.
BLANK_FRACTION_NUMERATOR = 98
BLANK_FRACTION_DENOMINATOR = 100
#: The shift-safety bound on one unit's frame count: an ``int64`` left shift
#: by at most 63 keeps the low 64 bits defined. It is not the contract's unit
#: bound; the widest served unit has 14 encoder frames.
MAX_UNIT_FRAMES = 63

#: The ``extra_args["endpoint_policy"]`` modes and keys (REG-STATE-020).
WINDOW_MODE = "window"
DISABLED_MODE = "disabled"
WINDOW_FRAMES_KEY = "window_frames"

_UINT64 = (1 << 64) - 1


def _as_int64(value: int) -> int:
    """The signed ``int64`` with the low 64 bits of ``value``."""
    value &= _UINT64
    return value - (1 << 64) if value >> 63 else value


def min_blank_frames(window_frames: int) -> int:
    """``K = ceil(0.98 T)``, computed in integers."""
    return (
        BLANK_FRACTION_NUMERATOR * window_frames + BLANK_FRACTION_DENOMINATOR - 1
    ) // BLANK_FRACTION_DENOMINATOR


def window_mask(window_frames: int) -> int:
    """``(1 << T) - 1`` as a signed ``int64`` bit pattern; ``T = 64`` is -1."""
    return _as_int64((1 << window_frames) - 1)


#: The host tables of every policy admission produces, indexed by ``T`` in 0
#: to 64: ``K`` and the mask of the window policy of ``T``, and at ``T = 0``
#: the disabled policy's ``(0, 0)``.
MIN_BLANK_TABLE: tuple[int, ...] = (0,) + tuple(
    min_blank_frames(t) for t in range(1, MAX_WINDOW_FRAMES + 1)
)
MASK_TABLE: tuple[int, ...] = (0,) + tuple(
    window_mask(t) for t in range(1, MAX_WINDOW_FRAMES + 1)
)
POLICY_TABLE_COLUMNS = 2


def policy_table(device: torch.device | str | None = None) -> torch.Tensor:
    """``[65, 2]`` ``int64``: row ``T`` holds ``(K, mask)`` from
    :data:`MIN_BLANK_TABLE` and :data:`MASK_TABLE`. Built on the host once,
    at model initialization, and kept as a device buffer whose address a
    captured graph reads; the device checks each row's ``(T, K, mask)``
    against it and never computes ``K``. ``device`` ``None`` follows the
    default device, as a module's buffer built in its constructor does."""
    return torch.tensor(
        list(zip(MIN_BLANK_TABLE, MASK_TABLE, strict=True)),
        dtype=torch.int64,
        device=device,
    )


#: :func:`policy_table` on the host, for the prepare phase's check.
_HOST_POLICY_TABLE = policy_table("cpu")


def valid_policy_columns(
    window: torch.Tensor, min_blank: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Host check: which rows' ``(T, K, mask)`` is a policy admission
    produces, compared with :data:`MIN_BLANK_TABLE` and :data:`MASK_TABLE`
    (``int64`` CPU columns; one vectorized comparison, no per-row loop)."""
    in_range = (window >= 0) & (window <= MAX_WINDOW_FRAMES)
    index = window.clamp(min=0, max=MAX_WINDOW_FRAMES)
    expected = _HOST_POLICY_TABLE.index_select(0, index)
    return in_range & (min_blank == expected[:, 0]) & (mask == expected[:, 1])


@dataclass(frozen=True)
class EndpointPolicy:
    """A row's endpoint policy, fixed at admission: the window ``T`` and the
    host-computed ``K`` and mask. A disabled policy is ``(0, 0, 0)``."""

    mode: Literal["disabled", "window"]
    window_frames: int = 0
    min_blank_frames: int = 0
    mask: int = 0

    @classmethod
    def disabled(cls) -> EndpointPolicy:
        return cls(DISABLED_MODE)

    # @spec PORT-SEG-002, REG-STATE-020
    @classmethod
    def window(cls, window_frames: Any) -> EndpointPolicy:
        """The window policy of ``T`` frames: ``T`` must be an ``int`` (not a
        ``bool``) in 1 to 64."""
        if (
            isinstance(window_frames, bool)
            or not isinstance(window_frames, int)
            or not 1 <= window_frames <= MAX_WINDOW_FRAMES
        ):
            raise ValueError(
                f"endpoint policy {WINDOW_FRAMES_KEY} {window_frames!r} is not "
                f"an integer from 1 to {MAX_WINDOW_FRAMES}"
            )
        return cls(
            WINDOW_MODE,
            window_frames,
            MIN_BLANK_TABLE[window_frames],
            MASK_TABLE[window_frames],
        )

    # @spec REG-STATE-020
    @classmethod
    def from_request(cls, policy: Any) -> EndpointPolicy:
        """The policy of a present ``extra_args["endpoint_policy"]`` value:
        ``{"mode": "disabled"}`` disables endpointing; ``{"mode": "window",
        "window_frames": T}`` is the window rule. Anything else, ``None``
        included, raises ``ValueError``; only an absent key, which the caller
        checks, also disables endpointing."""
        if not isinstance(policy, Mapping):
            raise ValueError("endpoint policy is not a mapping")
        mode = policy.get("mode")
        if mode == DISABLED_MODE and set(policy) == {"mode"}:
            return cls.disabled()
        if mode == WINDOW_MODE and set(policy) == {"mode", WINDOW_FRAMES_KEY}:
            return cls.window(policy[WINDOW_FRAMES_KEY])
        if mode in (DISABLED_MODE, WINDOW_MODE):
            raise ValueError(
                f"endpoint policy of mode {mode!r} has the keys "
                f"{sorted(map(str, policy))}"
            )
        raise ValueError(f"unknown endpoint mode {mode!r}")

    @property
    def enabled(self) -> bool:
        return self.mode == WINDOW_MODE

    def columns(self) -> tuple[int, int, int]:
        """The row plan's ``(T, K, mask)`` columns."""
        return self.window_frames, self.min_blank_frames, self.mask


@dataclass(frozen=True)
class EndpointBook:
    """Host form of one row's endpoint book (schema v3); ``hist`` is the
    signed ``int64`` the page holds."""

    hist: int = 0
    seen: int = 0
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
    labels that frame's decode emitted (empty for a blank frame). A disabled
    policy never fires and leaves the book as it was.
    """
    emitted = tuple(int(label) for labels in frames for label in labels)
    if not policy.enabled:
        return EndpointTransition(emitted_labels=emitted, next_book=book, is_eou=False)
    n = len(frames)
    blank = 0
    for index, labels in enumerate(frames):
        if not labels:
            blank |= 1 << (n - 1 - index)
    hist = _as_int64((book.hist << n) | blank)
    seen = min(max(book.seen, 0) + n, MAX_WINDOW_FRAMES)
    has_label = book.has_label or bool(emitted)
    blanks = bin((hist & policy.mask) & _UINT64).count("1")
    is_eou = (
        not final_tail
        and has_label
        and seen >= policy.window_frames
        and blanks >= policy.min_blank_frames
    )
    if is_eou:
        hist, seen, has_label = 0, 0, False
    return EndpointTransition(
        emitted_labels=emitted,
        next_book=replace(book, hist=hist, seen=seen, has_label=has_label),
        is_eou=is_eou,
    )


# @spec PORT-SEG-002
def popcount64(x: torch.Tensor) -> torch.Tensor:
    """The number of set bits of each ``int64`` element, as ``int64``: the
    SWAR form, with each right shift masked to clear bit 63 and a wrapping
    multiply whose top byte is at most 64, so every arithmetic shift equals a
    logical one. Loop-free and fixed-shape, so it runs inside a capture."""
    if x.dtype != torch.int64:
        raise ValueError("popcount64 takes int64")
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (x * 0x0101010101010101) >> 56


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
    window_frames: torch.Tensor,
    min_blank_frames: torch.Tensor,
    mask: torch.Tensor,
    policy_table: torch.Tensor,
    eou_token_id: int,
    row_clean: torch.Tensor,
    token_values: torch.Tensor | None = None,
) -> TensorEndpointTransition:
    """Tensor form of :func:`observe_chunk`: no host readback, no loop.

    ``book`` is ``[rows, 3]`` ``int64`` (``hist``, ``seen``, ``has_label``);
    ``window_frames``, ``min_blank_frames`` and ``mask`` are the rows'
    admitted ``(T, K, mask)``. The book advances on every clean row whose
    policy is enabled, a final tail included; only a regular unit fires. A
    disabled row (``T = 0``) and an unclean row leave the book as it was.
    ``policy_table`` is :func:`policy_table` on the book's device: a row whose
    ``(T, K, mask)`` is not exactly the table's row ``T`` (``T`` outside 0 to
    64 included) is a policy admission cannot produce; it never fires and is
    flagged in ``overflow``. The device looks ``K`` up and never computes it.

    ``token_values`` ``(rows, L, 2)``, when given, gains the same extra
    column as ``token_ids``; the EOU token's row is ``(0.0, -1.0)``.
    """
    if book.dim() != 2 or book.shape[1] != len(ENDPOINT_BOOK_FIELDS):
        raise ValueError("endpoint book must match its three-slot manifest")
    if book.dtype != torch.int64:
        raise ValueError("endpoint book must be int64")
    rows = book.shape[0]
    frame_rows, width = frame_emission_counts.shape
    if frame_rows != rows or tuple(valid_frame_lengths.shape) != (rows,):
        raise ValueError("endpoint frame tensors have invalid shape")
    if width > MAX_UNIT_FRAMES:
        raise ValueError(f"a unit of {width} frames exceeds the detector's bound")
    if tuple(token_lengths.shape) != (rows,) or token_ids.shape[0] != rows:
        raise ValueError("endpoint token tensors have invalid shape")
    if any(
        tuple(value.shape) != (rows,)
        for value in (final_tail, window_frames, min_blank_frames, mask, row_clean)
    ):
        raise ValueError("endpoint policy tensors have invalid shape")
    if (
        tuple(policy_table.shape) != (MAX_WINDOW_FRAMES + 1, POLICY_TABLE_COLUMNS)
        or policy_table.dtype != torch.int64
        or policy_table.device != book.device
    ):
        raise ValueError("endpoint policy table disagrees with its host tables")

    device = book.device
    t = window_frames.long()
    k = min_blank_frames.long()
    m = mask.long()
    in_range = (t >= 0) & (t <= MAX_WINDOW_FRAMES)
    expected = policy_table.index_select(0, t.clamp(min=0, max=MAX_WINDOW_FRAMES))
    valid_policy = in_range & (k == expected[:, 0]) & (m == expected[:, 1])
    enabled = valid_policy & (t >= 1)
    active_row = row_clean & enabled

    stored_hist = book[:, BOOK_HIST]
    stored_seen = book[:, BOOK_SEEN]
    stored_has = book[:, BOOK_HAS_LABEL]

    # The unit's blank bits: bit j is 1 iff frame n - 1 - j emitted no label.
    n = valid_frame_lengths.long().clamp(min=0, max=width)
    cols = torch.arange(width, device=device).unsqueeze(0)
    valid = cols < n.unsqueeze(1)
    nonblank = (frame_emission_counts > 0) & valid
    shift = (n.unsqueeze(1) - 1 - cols).clamp(min=0)
    weight = torch.bitwise_left_shift(torch.ones_like(shift), shift)
    blank = torch.where(valid & ~nonblank, weight, torch.zeros_like(weight)).sum(1)

    hist = torch.bitwise_left_shift(stored_hist, n) | blank
    seen = torch.minimum(
        stored_seen.clamp(min=0) + n, torch.full_like(n, MAX_WINDOW_FRAMES)
    )
    has_label = (stored_has != 0) | nonblank.any(dim=1)

    blanks = popcount64(hist & m)
    is_eou = active_row & ~final_tail & has_label & (seen >= t) & (blanks >= k)
    hist = torch.where(is_eou, torch.zeros_like(hist), hist)
    seen = torch.where(is_eou, torch.zeros_like(seen), seen)
    has_label = has_label & ~is_eou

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
    next_book = torch.stack(
        (
            torch.where(active_row, hist, stored_hist),
            torch.where(active_row, seen, stored_seen),
            torch.where(active_row, has_label.long(), stored_has),
        ),
        dim=1,
    )
    return TensorEndpointTransition(
        book=next_book,
        token_ids=next_tokens,
        token_lengths=next_lengths,
        is_eou=is_eou,
        overflow=overflow | ~valid_policy,
        token_values=next_values,
    )
