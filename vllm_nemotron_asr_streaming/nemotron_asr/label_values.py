# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-label values: the encoder frame and the entropy confidence of a label.

The model declares two value columns for core's ``token_values`` field
(``token_value_names``). Column ``confidence`` holds NeMo's entropy confidence
of the step that emitted the label; column ``frame`` holds the index, within
the unit, of the encoder frame that step decoded.

The confidence follows NeMo's ``entropy_tsallis_exp`` measure
(``nemo/collections/asr/parts/utils/asr_confidence_utils.py``, public
NVIDIA-NeMo/Speech): with ``p`` the output distribution of the emitting step
over ``N = V + 1`` classes (blank included), ``S = sum_i p_i ** alpha`` and
``e = exp((1 - N ** (1 - alpha)) / (1 - alpha))``,

    c = (exp((1 - S) / (1 - alpha)) - e) / (1 - e)

It is 1 for a one-hot ``p`` and 0 for a uniform ``p``, and it depends on the
distribution only, not on which label was emitted.

Numerics: the step casts the logits to FP32, whatever the model dtype, and
reduces each row in an order that depends only on the row width, never on
how many rows the step holds, so a row's value is the same in every batch
(batch invariance). On CUDA one Triton program reduces one row in fixed
blocks; elsewhere the FP32 adjacent-pair tree of ``bi_ops`` does.
"""

from __future__ import annotations

import math

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.bi_ops import _tree_max, _tree_sum

#: Column names of ``token_values``, in column order.
TOKEN_VALUE_NAMES: tuple[str, str] = ("confidence", "frame")
CONFIDENCE_COLUMN = 0
FRAME_COLUMN = 1

#: The values of a sampled token that is not a label (the EOU token, a
#: dummy step's token): no confidence, no frame.
CONTROL_CONFIDENCE = 0.0
CONTROL_FRAME = -1

#: Tsallis entropy order of NeMo's streaming confidence configuration.
CONFIDENCE_ALPHA = 0.5

#: ``extra_args`` key a stream sets to request label confidence.
LABEL_CONFIDENCE_KEY = "label_confidence"

#: Columns per Triton block. A row's reduction order depends only on this
#: and the row width.
_BLOCK = 1024


def entropy_floor(num_classes: int, alpha: float = CONFIDENCE_ALPHA) -> float:
    """``e``: the exponentiated negative maximum Tsallis entropy."""
    if num_classes < 2:
        raise ValueError("entropy confidence needs at least two classes")
    if not 0.0 < alpha < 1.0:
        raise ValueError("entropy confidence alpha must lie in (0, 1)")
    return math.exp((1.0 - math.pow(num_classes, 1.0 - alpha)) / (1.0 - alpha))


def _normalize(s: torch.Tensor, *, num_classes: int, alpha: float) -> torch.Tensor:
    e = entropy_floor(num_classes, alpha)
    return (((1.0 - s) / (1.0 - alpha)).exp() - e) / (1.0 - e)


def entropy_confidence_reference(
    logits: torch.Tensor, alpha: float = CONFIDENCE_ALPHA
) -> torch.Tensor:
    """FP32 confidence per row of ``logits`` ``[..., N]`` with fixed-tree sums.

    The tree's topology depends only on ``N``, so the value of a row does
    not depend on the other rows.
    """
    x = logits.float()
    num_classes = int(x.shape[-1])
    shifted = x - _tree_max(x).unsqueeze(-1)
    lse = _tree_sum(shifted.exp()).log().unsqueeze(-1)
    s = _tree_sum((alpha * (shifted - lse)).exp())
    return _normalize(s, num_classes=num_classes, alpha=alpha)


_triton_kernel = None


def _kernel():
    global _triton_kernel
    if _triton_kernel is not None:
        return _triton_kernel
    import triton
    import triton.language as tl

    @triton.jit
    def entropy_confidence_kernel(
        x_ptr,
        out_ptr,
        row_stride,
        n_cols,
        alpha,
        inv_one_minus_alpha,
        floor,
        BLOCK: tl.constexpr,
    ):
        # One program reduces one row in fixed blocks, so the order of
        # every sum depends only on n_cols and BLOCK.
        row = tl.program_id(0).to(tl.int64)
        base = x_ptr + row * row_stride
        cols = tl.arange(0, BLOCK)
        row_max = -float("inf")
        for start in range(0, n_cols, BLOCK):
            idx = start + cols
            v = tl.load(base + idx, mask=idx < n_cols, other=-float("inf")).to(
                tl.float32
            )
            row_max = tl.maximum(row_max, tl.max(v.to(tl.float32), axis=0))
        total = 0.0
        for start in range(0, n_cols, BLOCK):
            idx = start + cols
            mask = idx < n_cols
            v = tl.load(base + idx, mask=mask, other=-float("inf")).to(tl.float32)
            total += tl.sum(tl.where(mask, tl.exp(v - row_max), 0.0), axis=0)
        lse = tl.log(total)
        s = 0.0
        for start in range(0, n_cols, BLOCK):
            idx = start + cols
            mask = idx < n_cols
            v = tl.load(base + idx, mask=mask, other=-float("inf")).to(tl.float32)
            s += tl.sum(
                tl.where(mask, tl.exp(alpha * (v - row_max - lse)), 0.0), axis=0
            )
        c = (tl.exp((1.0 - s) * inv_one_minus_alpha) - floor) / (1.0 - floor)
        tl.store(out_ptr + row, c)

    _triton_kernel = entropy_confidence_kernel
    return _triton_kernel


@torch.library.custom_op("nemotron_bi::entropy_confidence", mutates_args=())
def entropy_confidence(logits: torch.Tensor, alpha: float) -> torch.Tensor:
    """FP32 confidence per row of a two-dimensional ``logits`` ``[R, N]``."""
    if logits.dim() != 2:
        raise ValueError("entropy confidence takes [rows, classes] logits")
    if not logits.is_cuda:
        return entropy_confidence_reference(logits, alpha)
    rows, num_classes = logits.shape
    # The kernel casts each loaded block to fp32 itself; it needs only unit
    # stride along the classes.
    x = logits if logits.stride(-1) == 1 else logits.contiguous()
    out = torch.empty(rows, dtype=torch.float32, device=logits.device)
    if rows:
        _kernel()[(rows,)](
            x,
            out,
            x.stride(0),
            num_classes,
            alpha,
            1.0 / (1.0 - alpha),
            entropy_floor(num_classes, alpha),
            BLOCK=_BLOCK,
        )
    return out


@entropy_confidence.register_fake
def _entropy_confidence_fake(logits: torch.Tensor, alpha: float) -> torch.Tensor:
    return logits.new_empty((logits.shape[0],), dtype=torch.float32)


def masked_confidence(
    logits: torch.Tensor, wanted: torch.Tensor, alpha: float = CONFIDENCE_ALPHA
) -> torch.Tensor:
    """Confidence for rows where ``wanted`` is set, ``0.0`` elsewhere.

    Every row is computed, so a step has one shape whatever its rows'
    opt-ins; the select keeps a row's value independent of its neighbours.
    """
    value = entropy_confidence(logits, alpha)
    return torch.where(wanted, value, torch.zeros_like(value))


def resolve_label_confidence(extra_args: object) -> bool:
    """Read ``extra_args["label_confidence"]``; absent means off.

    Only a ``bool`` is a valid value; anything else is a malformed request.
    """
    if extra_args is None:
        return False
    if not isinstance(extra_args, dict):
        raise ValueError("extra_args must be a mapping")
    value = extra_args.get(LABEL_CONFIDENCE_KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f"{LABEL_CONFIDENCE_KEY} must be a boolean")
    return value
