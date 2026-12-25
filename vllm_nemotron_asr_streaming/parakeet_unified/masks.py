# SPDX-License-Identifier: Apache-2.0
"""Padding and attention masks for the windowed, non-causal encoder.

Follows ``ConformerEncoder._create_masks`` at NeMo ``fa60262c18``
(``nemo/collections/asr/modules/conformer_encoder.py:1320-1399``) for
``att_context_style: chunked_limited_with_rc``. Polarity is NeMo's: ``True``
means masked (may not attend / is padding).
"""

from __future__ import annotations

import torch

FULL_CONTEXT = (-1, -1, -1)


def chunked_limited_with_rc_allowed(
    length: int, att_context: tuple[int, int, int], device=None
) -> torch.Tensor:
    """``[length, length]`` bool, ``True`` where frame ``i`` may attend to ``j``.

    Frame ``i`` belongs to chunk ``c = i // C`` (counted from window frame 0,
    not from the decoded chunk); it sees ``[max(c*C - L, 0), min(c*C + C - 1 + R,
    length - 1)]``.
    """
    left, chunk, right = att_context
    if chunk < 1:
        raise ValueError("chunk size must be at least 1")
    frame = torch.arange(length, dtype=torch.int, device=device)
    chunk_idx = torch.div(frame, chunk, rounding_mode="trunc")
    start = torch.clamp(chunk_idx * chunk - left, min=0)
    end = torch.clamp(chunk_idx * chunk + chunk - 1 + right, max=length - 1)
    cols = frame.unsqueeze(0)
    return (cols >= start.unsqueeze(1)) & (cols <= end.unsqueeze(1))


def encoder_masks(
    valid_lengths: torch.Tensor,
    max_length: int,
    att_context: tuple[int, int, int] = FULL_CONTEXT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(pad_mask [B, T], att_mask [B, T, T])``, ``True`` = masked.

    ``att_context`` equal to ``(-1, -1, -1)`` is NeMo's full context (offline):
    only padding is masked.
    """
    device = valid_lengths.device
    steps = torch.arange(max_length, device=device).expand(valid_lengths.numel(), -1)
    keep = steps < valid_lengths.unsqueeze(-1)
    allowed = torch.ones(1, max_length, max_length, dtype=torch.bool, device=device)
    if sum(att_context) != -3:
        allowed = allowed & chunked_limited_with_rc_allowed(
            max_length, att_context, device
        ).unsqueeze(0)
    pair_keep = keep.unsqueeze(1) & keep.unsqueeze(2)
    return ~keep, ~(pair_keep & allowed)
