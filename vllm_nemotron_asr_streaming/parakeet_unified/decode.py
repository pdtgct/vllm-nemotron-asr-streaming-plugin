# SPDX-License-Identifier: Apache-2.0
"""Prediction network, joint and greedy label-looping RNN-T decode.

Follows NeMo ``fa60262c18``: ``RNNTDecoder`` / ``RNNTJoint`` (``modules/rnnt.py``)
and the greedy label loop (``transducer_decoding/rnnt_label_looping.py``):
per encoder frame, take the joint's argmax over all classes; a label other than
blank is emitted and consumed by the predictor and the frame is scored again,
a blank (the last class) or ``max_symbols`` labels on one frame ends the frame.
The predictor starts from zero state with the blank as its first input.
"""

from __future__ import annotations

import torch
from torch import nn

from vllm_nemotron_asr_streaming.parakeet_unified.config import (
    ParakeetUnifiedConfig,
)


class PredictionNetwork(nn.Module):
    def __init__(self, cfg: ParakeetUnifiedConfig) -> None:
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size + 1, cfg.pred_hidden)
        self.lstm = nn.LSTM(cfg.pred_hidden, cfg.pred_hidden, cfg.pred_layers)

    def forward(self, label: torch.Tensor, state):
        """``label`` ``[B]`` to output ``[B, H]`` and the new ``(h, c)``."""
        out, state = self.lstm(self.embed(label).unsqueeze(0), state)
        return out[0], state


class Joint(nn.Module):
    def __init__(self, cfg: ParakeetUnifiedConfig) -> None:
        super().__init__()
        self.enc = nn.Linear(cfg.d_model, cfg.joint_hidden)
        self.pred = nn.Linear(cfg.pred_hidden, cfg.joint_hidden)
        self.out = nn.Linear(cfg.joint_hidden, cfg.vocab_size + 1)

    def forward(self, enc_proj: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(enc_proj + self.pred(pred)))


class GreedyRnnt(nn.Module):
    def __init__(self, cfg: ParakeetUnifiedConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.prediction = PredictionNetwork(cfg)
        self.joint = Joint(cfg)

    @torch.no_grad()
    def decode(self, enc: torch.Tensor) -> list[int]:
        """``enc`` ``[T, d_model]`` valid frames to the emitted label ids."""
        blank = self.cfg.blank_id
        proj = self.joint.enc(enc)
        label = torch.tensor([blank], dtype=torch.long)
        pred, state = self.prediction(label, None)
        tokens: list[int] = []
        for t in range(enc.shape[0]):
            for _ in range(self.cfg.max_symbols):
                k = int(self.joint(proj[t : t + 1], pred).argmax(-1))
                if k == blank:
                    break
                tokens.append(k)
                pred, state = self.prediction(torch.tensor([k]), state)
        return tokens
