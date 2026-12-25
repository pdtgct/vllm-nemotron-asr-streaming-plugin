# SPDX-License-Identifier: Apache-2.0
"""Non-causal FastConformer encoder of Parakeet Unified, eager PyTorch.

Reads NeMo at ``fa60262c18``: ``ConformerEncoder.forward_internal``
(``modules/conformer_encoder.py:719-900``), dw-striding ``ConvSubsampling`` with
``MaskedConvSequential`` (``parts/submodules/subsampling.py:204-260,1219-1300``),
``ConformerLayer`` (``conformer_modules.py:273-330``), the convolution module
(``:520-610``), Transformer-XL attention (``multi_head_attention.py:158-180,
398-490``) and relative positions (``:1278-1290,1318-1368``). Differences from
the plugin's cache-aware encoder: symmetric (non-causal) padding in the
subsampling and the depthwise convolution, ``xscaling``, biases everywhere,
batch norm in the convolution module, and padding masks instead of caches.
Dropout is absent (inference).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from vllm_nemotron_asr_streaming.parakeet_unified.config import (
    ParakeetUnifiedConfig,
)
from vllm_nemotron_asr_streaming.parakeet_unified.masks import (
    FULL_CONTEXT,
    encoder_masks,
)

# Additive mask value and positional-encoding base of NeMo (INF_VAL,
# multi_head_attention.py:61).
_INF = 10000.0


def conv_output_length(lengths: torch.Tensor) -> torch.Tensor:
    """One 3x3 stride-2 pad-1 stage: ``(L + 2 - 3) // 2 + 1`` (calc_length)."""
    return torch.div(lengths - 1, 2, rounding_mode="floor") + 1


def subsampled_length(lengths: torch.Tensor, subsampling_factor: int) -> torch.Tensor:
    """Encoder valid length for a valid mel length, as NeMo ``calc_length``.

    One stride-2 stage per factor of two in ``subsampling_factor``.

    NeMo computes this in float32; every operand is an integer below 2**24 for
    the lengths served, so the integer form here is exact.
    """
    out = lengths.to(torch.long)
    for _ in range(int(math.log2(subsampling_factor))):
        out = conv_output_length(out)
    return out


class Subsampling(nn.Module):
    """dw-striding x8, symmetric padding, masked per stage."""

    def __init__(self, cfg: ParakeetUnifiedConfig) -> None:
        super().__init__()
        ch = cfg.subsampling_channels
        stages = int(math.log2(cfg.subsampling_factor))
        layers: list[nn.Module] = [nn.Conv2d(1, ch, 3, 2, 1), nn.ReLU()]
        for _ in range(stages - 1):
            layers += [
                nn.Conv2d(ch, ch, 3, 2, 1, groups=ch),
                nn.Conv2d(ch, ch, 1),
                nn.ReLU(),
            ]
        self.conv = nn.Sequential(*layers)
        freq = cfg.n_mels
        for _ in range(stages):
            freq = (freq - 1) // 2 + 1
        self.out = nn.Linear(ch * freq, cfg.d_model)

    @staticmethod
    def _time_mask(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        steps = torch.arange(x.shape[2], device=x.device)
        return (steps.unsqueeze(0) < lengths.unsqueeze(1)).to(x.dtype)[:, None, :, None]

    def forward(
        self, feats: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``feats`` ``[B, mels, T]`` to ``[B, T', d_model]`` and valid lengths."""
        x = feats.transpose(1, 2).unsqueeze(1)
        valid = lengths.to(torch.long)
        mask = self._time_mask(x, valid)
        for layer in self.conv:
            x = x * mask
            x = layer(x)
            if isinstance(layer, nn.Conv2d) and layer.stride != (1, 1):
                valid = conv_output_length(valid)
                mask = self._time_mask(x, valid)
        x = x * mask
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, c * f)), valid


def relative_positions(length: int, d_model: int, device=None) -> torch.Tensor:
    """``[1, 2*length - 1, d_model]`` sinusoids for offsets length-1 .. -(length-1)."""
    positions = torch.arange(
        length - 1, -length, -1, dtype=torch.float32, device=device
    ).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32, device=device)
        * -(math.log(_INF) / d_model)
    )
    pe = torch.zeros(positions.size(0), d_model, device=device)
    pe[:, 0::2] = torch.sin(positions * div)
    pe[:, 1::2] = torch.cos(positions * div)
    return pe.unsqueeze(0)


class RelPositionAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model, d_model)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(n_heads, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(n_heads, self.d_k))

    @staticmethod
    def _rel_shift(x: torch.Tensor) -> torch.Tensor:
        b, h, qlen, pos_len = x.shape
        x = nn.functional.pad(x, (1, 0)).view(b, h, -1, qlen)
        return x[:, :, 1:].view(b, h, qlen, pos_len)

    def forward(
        self, x: torch.Tensor, pos_emb: torch.Tensor, masked: torch.Tensor
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, self.h, self.d_k)
        k = self.linear_k(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(pos_emb.size(0), -1, self.h, self.d_k)
        p = p.transpose(1, 2)
        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)
        bd = self._rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))
        ac = torch.matmul(q_u, k.transpose(-2, -1))
        scores = (ac + bd[:, :, :, : ac.size(-1)]) / math.sqrt(self.d_k)
        mask = masked.unsqueeze(1)
        scores = scores.masked_fill(mask, -_INF)
        attn = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.h * self.d_k)
        return self.linear_out(out)


class ConvModule(nn.Module):
    """Pointwise, GLU, padding zeroed, depthwise (symmetric), batch norm, silu."""

    def __init__(self, d_model: int, kernel: int) -> None:
        super().__init__()
        if kernel % 2 != 1:
            raise ValueError("symmetric padding needs an odd kernel")
        self.pad = (kernel - 1) // 2
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel, padding=0, groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, 1)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        x = nn.functional.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
        x = self.depthwise_conv(nn.functional.pad(x, (self.pad, self.pad)))
        x = nn.functional.silu(self.batch_norm(x))
        return self.pointwise_conv2(x).transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(nn.functional.silu(self.linear1(x)))


class ConformerLayer(nn.Module):
    def __init__(self, cfg: ParakeetUnifiedConfig) -> None:
        super().__init__()
        d, ff = cfg.d_model, cfg.d_model * cfg.ff_expansion
        self.norm_feed_forward1 = nn.LayerNorm(d)
        self.feed_forward1 = FeedForward(d, ff)
        self.norm_self_att = nn.LayerNorm(d)
        self.self_attn = RelPositionAttention(d, cfg.n_heads)
        self.norm_conv = nn.LayerNorm(d)
        self.conv = ConvModule(d, cfg.conv_kernel)
        self.norm_feed_forward2 = nn.LayerNorm(d)
        self.feed_forward2 = FeedForward(d, ff)
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x, pos_emb, att_mask, pad_mask):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos_emb, att_mask)
        x = x + self.conv(self.norm_conv(x), pad_mask)
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class ParakeetUnifiedEncoder(nn.Module):
    def __init__(self, cfg: ParakeetUnifiedConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.pre_encode = Subsampling(cfg)
        self.layers = nn.ModuleList(ConformerLayer(cfg) for _ in range(cfg.n_layers))
        self.xscale = math.sqrt(cfg.d_model) if cfg.xscaling else 1.0

    def forward(
        self,
        feats: torch.Tensor,
        lengths: torch.Tensor,
        att_context: tuple[int, int, int] = FULL_CONTEXT,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``feats`` ``[B, mels, T]`` to ``[B, d_model, T']`` and valid lengths."""
        x, valid = self.pre_encode(feats, lengths)
        x = x * self.xscale
        pos_emb = relative_positions(x.size(1), self.cfg.d_model, x.device)
        pad_mask, att_mask = encoder_masks(valid, x.size(1), att_context)
        for layer in self.layers:
            x = layer(x, pos_emb, att_mask, pad_mask)
        return x.transpose(1, 2), valid
